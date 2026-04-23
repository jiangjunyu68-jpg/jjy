"""Lightweight nuScenes loader with zero external dependencies beyond numpy/torch/PIL.

Reads nuScenes JSON metadata directly (no nuscenes-devkit required).
Outputs the same dict format as PAI's load_physical_aiavdataset().
"""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp


def _quat_wxyz_to_scipy(quat_wxyz: list[float]) -> np.ndarray:
    """Convert [w, x, y, z] quaternion to scipy [x, y, z, w] format."""
    w, x, y, z = quat_wxyz
    return np.array([x, y, z, w], dtype=np.float64)


class NuScenesLoader:
    """Loads nuScenes data and outputs PAI-compatible format.

    Reads nuScenes JSON metadata directly, no nuscenes-devkit dependency.
    Output dict matches load_physical_aiavdataset() exactly.
    """

    PAI_CAMERA_MAP = {
        "CAM_FRONT_LEFT": 0,
        "CAM_FRONT": 1,
        "CAM_FRONT_RIGHT": 2,
    }

    def __init__(
        self,
        dataroot: str,
        version: str = "v1.0-mini",
        num_history_steps: int = 16,
        num_future_steps: int = 64,
        time_step: float = 0.1,
        camera_channels: list[str] | None = None,
        num_frames: int = 4,
    ):
        self.dataroot = Path(dataroot)
        self.version = version
        self.num_history_steps = num_history_steps
        self.num_future_steps = num_future_steps
        self.time_step = time_step
        self.num_frames = num_frames
        self.camera_channels = camera_channels or list(self.PAI_CAMERA_MAP.keys())

        meta_dir = self.dataroot / version

        # Load JSON tables
        with open(meta_dir / "sample.json") as f:
            self._samples = json.load(f)
        with open(meta_dir / "sample_data.json") as f:
            self._sample_data = json.load(f)
        with open(meta_dir / "ego_pose.json") as f:
            self._ego_poses = json.load(f)
        with open(meta_dir / "calibrated_sensor.json") as f:
            self._calibrated_sensors = json.load(f)
        with open(meta_dir / "sensor.json") as f:
            self._sensors = json.load(f)
        with open(meta_dir / "scene.json") as f:
            self._scenes = json.load(f)

        # Build lookup indices
        self._sd_by_token = {sd["token"]: sd for sd in self._sample_data}
        self._ep_by_token = {ep["token"]: ep for ep in self._ego_poses}
        self._cs_by_token = {cs["token"]: cs for cs in self._calibrated_sensors}
        self._sensor_by_token = {s["token"]: s for s in self._sensors}

        # Build per-channel sorted sweep lists (non-keyframe sample_data)
        self._channel_sweeps: dict[str, list[dict]] = {}
        for sd in self._sample_data:
            if sd["is_key_frame"] or not sd["filename"]:
                continue
            ch = self._channel_from_filename(sd["filename"])
            if ch not in self._channel_sweeps:
                self._channel_sweeps[ch] = []
            self._channel_sweeps[ch].append(sd)
        for ch in self._channel_sweeps:
            self._channel_sweeps[ch].sort(key=lambda x: x["timestamp"])

        # Build per-scene ego_pose lists for interpolation
        # Each scene has its own time range; using all ego_poses causes Slerp to fail
        # when query timestamps fall outside a scene's range.
        self._scene_ego_poses: dict[str, list[dict]] = {}
        for scene in self._scenes:
            st = scene["first_sample_token"]
            ego_tokens = set()
            while st:
                # Collect ego_pose tokens from all sample_data for this sample
                for sd in self._sample_data:
                    if sd.get("sample_token") == st:
                        ego_tokens.add(sd["ego_pose_token"])
                # Walk to next sample
                for s in self._samples:
                    if s["token"] == st:
                        st = s["next"]
                        break
                else:
                    break
            scene_poses = [self._ep_by_token[t] for t in ego_tokens if t in self._ep_by_token]
            # Deduplicate by timestamp and sort
            seen = set()
            deduped = []
            for p in sorted(scene_poses, key=lambda x: x["timestamp"]):
                if p["timestamp"] not in seen:
                    seen.add(p["timestamp"])
                    deduped.append(p)
            self._scene_ego_poses[scene["token"]] = deduped

        # Build sample -> scene mapping
        self._sample_to_scene: dict[str, str] = {}
        for scene in self._scenes:
            st = scene["first_sample_token"]
            while st:
                self._sample_to_scene[st] = scene["token"]
                for s in self._samples:
                    if s["token"] == st:
                        st = s["next"]
                        break
                else:
                    break

        # Build sample -> keyframe sample_data mapping
        self._sample_keyframes: dict[str, dict[str, str]] = {}
        for sd in self._sample_data:
            if sd["is_key_frame"] and sd.get("sample_token"):
                st = sd["sample_token"]
                ch = self._channel_from_filename(sd["filename"])
                if st not in self._sample_keyframes:
                    self._sample_keyframes[st] = {}
                self._sample_keyframes[st][ch] = sd["token"]

    @staticmethod
    def _channel_from_filename(filename: str) -> str:
        """Extract camera channel from nuScenes filename like 'samples/CAM_FRONT/xxx.jpg'."""
        parts = Path(filename).parts
        for p in parts:
            if p.startswith("CAM_"):
                return p
        return ""

    def _find_nearest_egopose(self, timestamp_us: int, scene_token: str) -> dict:
        """Binary search for the nearest ego_pose by timestamp within a scene."""
        poses = self._scene_ego_poses[scene_token]
        lo, hi = 0, len(poses) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if poses[mid]["timestamp"] < timestamp_us:
                lo = mid + 1
            else:
                hi = mid
        if lo > 0 and abs(poses[lo - 1]["timestamp"] - timestamp_us) < abs(
            poses[lo]["timestamp"] - timestamp_us
        ):
            return poses[lo - 1]
        return poses[lo]

    def _interpolate_egoposes(
        self, timestamps_us: np.ndarray, scene_token: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate ego poses at arbitrary timestamps within a scene.

        Args:
            timestamps_us: (T,) int64 array of timestamps in microseconds.
            scene_token: Scene token to scope ego poses.

        Returns:
            translations: (T, 3) float64 array.
            rotations: (T, 4) float64 array (scipy xyzw quaternion).
        """
        poses = self._scene_ego_poses[scene_token]
        pose_times = np.array([p["timestamp"] for p in poses], dtype=np.int64)

        # Clamp query timestamps to available range (Slerp requires within-range)
        t_min, t_max = pose_times[0], pose_times[-1]
        timestamps_us = np.clip(timestamps_us, t_min, t_max)

        # Translation: linear interpolation
        trans = np.array([p["translation"] for p in poses], dtype=np.float64)
        interp_x = np.interp(timestamps_us.astype(np.float64), pose_times.astype(np.float64), trans[:, 0])
        interp_y = np.interp(timestamps_us.astype(np.float64), pose_times.astype(np.float64), trans[:, 1])
        interp_z = np.interp(timestamps_us.astype(np.float64), pose_times.astype(np.float64), trans[:, 2])
        translations = np.stack([interp_x, interp_y, interp_z], axis=-1)

        # Rotation: SLERP
        quats_scipy = np.array([_quat_wxyz_to_scipy(p["rotation"]) for p in poses])
        rotations_scipy = Rotation.from_quat(quats_scipy)
        slerp = Slerp(pose_times, rotations_scipy)
        interp_rotations = slerp(timestamps_us)
        rotations = interp_rotations.as_quat()  # (T, 4) xyzw

        return translations, rotations

    def _load_camera_images(
        self, channel: str, t0_us: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load num_frames images closest to target timestamps for one camera.

        Target timestamps: [t0 - (num_frames-1)*dt, ..., t0 - dt, t0]
        where dt = time_step * 1e6 microseconds.

        Returns:
            frames: (num_frames, 3, H, W) uint8 tensor.
            timestamps: (num_frames,) int64 tensor in microseconds.
        """
        dt_us = int(self.time_step * 1_000_000)
        target_timestamps = np.array(
            [t0_us - (self.num_frames - 1 - i) * dt_us for i in range(self.num_frames)],
            dtype=np.int64,
        )

        # Get keyframe + sweeps for this channel
        sweeps = self._channel_sweeps.get(channel, [])
        all_sd = sweeps  # sweeps only (keyframe is included if it's in sweeps)

        # Binary search for closest sample_data to each target
        sd_timestamps = np.array([sd["timestamp"] for sd in all_sd], dtype=np.int64)

        frames_list = []
        actual_timestamps = []

        for target_ts in target_timestamps:
            idx = np.argmin(np.abs(sd_timestamps - target_ts))
            sd = all_sd[idx]
            img_path = self.dataroot / sd["filename"]
            img = Image.open(img_path).convert("RGB")
            img_np = np.array(img, dtype=np.uint8)  # (H, W, 3)
            frames_list.append(torch.from_numpy(img_np).permute(2, 0, 1))  # (3, H, W)
            actual_timestamps.append(sd["timestamp"])

        frames = torch.stack(frames_list, dim=0)  # (num_frames, 3, H, W)
        timestamps = torch.tensor(actual_timestamps, dtype=torch.int64)

        return frames, timestamps

    def load_sample(self, sample_token: str) -> dict:
        """Load one sample in PAI-compatible format.

        Args:
            sample_token: nuScenes sample token.

        Returns:
            Dict with same keys as load_physical_aiavdataset().
        """
        sample = None
        for s in self._samples:
            if s["token"] == sample_token:
                sample = s
                break
        if sample is None:
            raise ValueError(f"Sample token {sample_token} not found")

        t0_us = sample["timestamp"]
        scene_token = self._sample_to_scene[sample_token]

        # --- Trajectory ---
        history_dt_us = int(self.time_step * 1_000_000)
        history_timestamps = np.array(
            [
                t0_us + int(-(self.num_history_steps - 1 - i) * history_dt_us)
                for i in range(self.num_history_steps)
            ],
            dtype=np.int64,
        )
        future_timestamps = np.array(
            [t0_us + int((i + 1) * history_dt_us) for i in range(self.num_future_steps)],
            dtype=np.int64,
        )

        # Interpolate ego poses
        hist_trans, hist_quat = self._interpolate_egoposes(history_timestamps, scene_token)
        fut_trans, fut_quat = self._interpolate_egoposes(future_timestamps, scene_token)

        # Transform to ego@t0 local frame
        t0_pose = self._find_nearest_egopose(t0_us, scene_token)
        t0_xyz = np.array(t0_pose["translation"], dtype=np.float64)
        t0_rot = Rotation.from_quat(_quat_wxyz_to_scipy(t0_pose["rotation"]))
        t0_rot_inv = t0_rot.inv()

        ego_history_xyz_local = t0_rot_inv.apply(hist_trans - t0_xyz)  # (T, 3)
        ego_future_xyz_local = t0_rot_inv.apply(fut_trans - t0_xyz)

        ego_history_rot_local = (t0_rot_inv * Rotation.from_quat(hist_quat)).as_matrix()  # (T, 3, 3)
        ego_future_rot_local = (t0_rot_inv * Rotation.from_quat(fut_quat)).as_matrix()

        # Add batch dims: (1, 1, T, ...)
        ego_history_xyz_tensor = torch.from_numpy(ego_history_xyz_local).float().unsqueeze(0).unsqueeze(0)
        ego_history_rot_tensor = torch.from_numpy(ego_history_rot_local).float().unsqueeze(0).unsqueeze(0)
        ego_future_xyz_tensor = torch.from_numpy(ego_future_xyz_local).float().unsqueeze(0).unsqueeze(0)
        ego_future_rot_tensor = torch.from_numpy(ego_future_rot_local).float().unsqueeze(0).unsqueeze(0)

        # --- Camera images ---
        image_frames_list = []
        camera_indices_list = []
        timestamps_list = []

        for channel in self.camera_channels:
            frames, ts = self._load_camera_images(channel, t0_us)
            cam_idx = self.PAI_CAMERA_MAP[channel]
            image_frames_list.append(frames)
            camera_indices_list.append(cam_idx)
            timestamps_list.append(ts)

        image_frames = torch.stack(image_frames_list, dim=0)  # (N_cam, num_frames, 3, H, W)
        camera_indices = torch.tensor(camera_indices_list, dtype=torch.int64)  # (N_cam,)
        all_timestamps = torch.stack(timestamps_list, dim=0)  # (N_cam, num_frames)

        # Sort by camera index
        sort_order = torch.argsort(camera_indices)
        image_frames = image_frames[sort_order]
        camera_indices = camera_indices[sort_order]
        all_timestamps = all_timestamps[sort_order]

        # Relative timestamps
        camera_tmin = all_timestamps.min()
        relative_timestamps = (all_timestamps - camera_tmin).float() * 1e-6

        result = {
            "image_frames": image_frames,
            "camera_indices": camera_indices,
            "ego_history_xyz": ego_history_xyz_tensor,
            "ego_history_rot": ego_history_rot_tensor,
            "ego_future_xyz": ego_future_xyz_tensor,
            "ego_future_rot": ego_future_rot_tensor,
            "relative_timestamps": relative_timestamps,
            "absolute_timestamps": all_timestamps,
            "t0_us": t0_us,
            "clip_id": sample_token,
        }

        # Merge CoC annotation if available
        coc = self._get_coc_for_sample(sample_token)
        if coc:
            result["cot"] = coc["coc_trace"]
            result["meta_action_strings"] = (
                f"{coc['longitudinal_decision']} / {coc['lateral_decision']}"
            )
            result["label_components"] = ["cot", "traj_future"]

        return result

    def load_coc_events(self, coc_json_path: str) -> None:
        """Load CoC annotations from auto_annotate.py output.

        Builds an index: sample_token → event dict.
        """
        with open(coc_json_path) as f:
            raw = json.load(f)

        # Build (scene_name, frame_index) → event
        coc_by_frame: dict[tuple[str, int], dict] = {}
        for scene_name, info in raw.items():
            for event in info.get("events", []):
                if "error" not in event:
                    coc_by_frame[(scene_name, event["frame"])] = event

        # Build sample_token → (scene_name, frame_index) mapping
        self._coc_by_sample: dict[str, dict] = {}
        for scene in self._scenes:
            st = scene["first_sample_token"]
            idx = 0
            while st:
                ev = coc_by_frame.get((scene["name"], idx))
                if ev:
                    self._coc_by_sample[st] = ev
                st = next((s["next"] for s in self._samples if s["token"] == st), "")
                idx += 1

    def _get_coc_for_sample(self, sample_token: str) -> dict | None:
        """Look up CoC annotation for a sample token."""
        if not hasattr(self, "_coc_by_sample"):
            return None
        return self._coc_by_sample.get(sample_token)
