"""simple-folder → NCore V4 zarr.itar.

Reads the simple-folder layout produced by nuscenes_to_simple_folder.py and
writes one or more NCore V4 zarr.itar component stores per sequence using the
official nvidia-ncore writer API.

Output (per sequence_id under --output-dir):
    <sequence_id>.ncore4.zarr.itar  (single store containing poses + intrinsics
                                     + camera/lidar/radar sensor components)

Usage:
    python simple_folder_to_ncore_v4.py \
        --root-dir /home/august/workspace/CoC-nuScenes/ncore_convert/out_simple \
        --output-dir /home/august/workspace/CoC-nuScenes/ncore_convert/out_v4
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from upath import UPath

from ncore.data import (
    BBox3,
    CuboidTrackObservation,
    LabelSource,
    OpenCVPinholeCameraModelParameters,
    RowOffsetStructuredSpinningLidarModelParameters,
    ShutterType,
    v4,
)
from ncore.data_converter import FileBasedDataConverter, FileBasedDataConverterConfig
from ncore.impl.common.transformations import HalfClosedInterval


LIDAR_N_ROWS = 32
LIDAR_N_COLUMNS = 1800
LIDAR_ELEV_TOP_DEG = 10.67
LIDAR_ELEV_BOT_DEG = -30.67


def _velodyne_hdl32e_model() -> RowOffsetStructuredSpinningLidarModelParameters:
    """Synthetic Velodyne HDL-32E model (nuScenes LIDAR_TOP hardware).

    32 rows from +10.67° to -30.67° elevation, 1800 azimuth columns at 0.2° resolution, 20 Hz spin.
    Per-row azimuth offsets are zero (we don't model the precise firing pattern).
    """
    return RowOffsetStructuredSpinningLidarModelParameters(
        spinning_frequency_hz=20.0,
        spinning_direction="ccw",
        n_rows=LIDAR_N_ROWS,
        n_columns=LIDAR_N_COLUMNS,
        row_elevations_rad=np.deg2rad(np.linspace(LIDAR_ELEV_TOP_DEG, LIDAR_ELEV_BOT_DEG, LIDAR_N_ROWS)).astype(np.float32),
        column_azimuths_rad=np.linspace(0.0, 2.0 * np.pi, LIDAR_N_COLUMNS, endpoint=False).astype(np.float32),
        row_azimuth_offsets_rad=np.zeros(LIDAR_N_ROWS, dtype=np.float32),
    )


def _snap_to_lidar_grid(direction: np.ndarray) -> np.ndarray:
    """Map each ray's unit direction to (row_idx, column_idx) in the synthetic HDL-32E grid.

    direction: (N, 3) float32, unit vectors in lidar sensor frame (x forward, y left, z up).
    Returns (N, 2) uint16: [row, column].
    """
    elev_rad = np.arcsin(np.clip(direction[:, 2], -1.0, 1.0))
    azim_rad = np.mod(np.arctan2(direction[:, 1], direction[:, 0]), 2.0 * np.pi)

    row_edges = np.deg2rad(np.linspace(LIDAR_ELEV_TOP_DEG, LIDAR_ELEV_BOT_DEG, LIDAR_N_ROWS))
    # arg-nearest: 32 rows in descending order, find closest
    row_idx = np.argmin(np.abs(elev_rad[:, None] - row_edges[None, :]), axis=1).astype(np.uint16)

    col_idx = (azim_rad / (2.0 * np.pi) * LIDAR_N_COLUMNS).astype(np.int64)
    col_idx = np.mod(col_idx, LIDAR_N_COLUMNS).astype(np.uint16)

    return np.stack([row_idx, col_idx], axis=1)


def _nuscenes_cuboids_to_observations(records, interval: HalfClosedInterval):
    """Convert simple-folder cuboids.json records → NRE CuboidTrackObservation list.

    Coordinate-system mapping:
      - nuScenes annotations live in world frame at keyframe timestamps;
        we store them with reference_frame_id="world" and
        reference_frame_timestamp_us == observation timestamp.
      - nuScenes size = [width, length, height]; NRE BBox3.dim = [length, width, height]. Swap.
      - nuScenes rotation = quaternion [w, x, y, z] world→box; NRE expects XYZ Euler radians.
    """
    observations = []
    skipped = 0
    for r in records:
        ts = int(r["timestamp_us"])
        if ts not in interval:
            skipped += 1
            continue
        w_, l_, h_ = r["size_wlh"]
        cx, cy, cz = r["translation_world"]
        qw, qx, qy, qz = r["rotation_wxyz"]
        euler = Rotation.from_quat([qx, qy, qz, qw]).as_euler("xyz", degrees=False)
        observations.append(CuboidTrackObservation(
            track_id=str(r["instance_token"]),
            class_id=str(r["category_name"]),
            timestamp_us=ts,
            reference_frame_id="world",
            reference_frame_timestamp_us=ts,
            bbox3=BBox3(
                centroid=(float(cx), float(cy), float(cz)),
                dim=(float(l_), float(w_), float(h_)),
                rot=(float(euler[0]), float(euler[1]), float(euler[2])),
            ),
            source=LabelSource.GT_ANNOTATION,
            source_version="nuscenes-v1.0",
        ))
    return observations, skipped


CAMERA_SUBDIR_MAP = {
    "CAM_FRONT": "camera_front", "CAM_FRONT_LEFT": "camera_front_left",
    "CAM_FRONT_RIGHT": "camera_front_right", "CAM_BACK": "camera_back",
    "CAM_BACK_LEFT": "camera_back_left", "CAM_BACK_RIGHT": "camera_back_right",
}
LIDAR_SUBDIR_MAP = {"LIDAR_TOP": "lidar_top"}
RADAR_SUBDIR_MAP = {
    "RADAR_FRONT": "radar_front", "RADAR_FRONT_LEFT": "radar_front_left",
    "RADAR_FRONT_RIGHT": "radar_front_right", "RADAR_BACK_LEFT": "radar_back_left",
    "RADAR_BACK_RIGHT": "radar_back_right",
}


@dataclass(**({"slots": True, "kw_only": True} if sys.version_info >= (3, 10) else {}))
class NuScenesSimpleFolderConfig(FileBasedDataConverterConfig):
    """Config used by NuScenesSimpleFolderConverter (no extra fields beyond the base)."""
    pass


class NuScenesSimpleFolderConverter(FileBasedDataConverter):
    @staticmethod
    def get_sequence_ids(config) -> list[str]:
        root = Path(config.root_dir)
        return [p.name for p in sorted(root.iterdir())
                if p.is_dir() and (p / "meta.json").exists()]

    @staticmethod
    def from_config(config) -> "NuScenesSimpleFolderConverter":
        return NuScenesSimpleFolderConverter(config)

    def convert_sequence(self, sequence_id: str) -> None:
        seq_dir = self.root_dir / sequence_id
        meta = json.loads((seq_dir / "meta.json").read_text())
        calib = json.loads((seq_dir / "sensors_calib.json").read_text())
        per_sensor_ts = json.loads((seq_dir / "timestamps.json").read_text())
        ego_ts_list = json.loads((seq_dir / "ego_poses_timestamps.json").read_text())
        ego_T = np.load(seq_dir / "ego_poses.npy")

        # Sort + dedupe ego poses by timestamp (writer requires strict increase)
        ego_ts_arr = np.asarray(ego_ts_list, dtype=np.uint64)
        order = np.argsort(ego_ts_arr, kind="stable")
        ego_ts_arr = ego_ts_arr[order]
        ego_T = ego_T[order]
        _, uniq = np.unique(ego_ts_arr, return_index=True)
        ego_ts_arr = ego_ts_arr[uniq]
        ego_T = ego_T[uniq]

        if ego_ts_arr.size < 2:
            raise SystemExit(f"sequence {sequence_id}: need at least 2 ego poses")

        seq_start = int(ego_ts_arr[0])
        seq_stop = int(ego_ts_arr[-1]) + 1
        interval = HalfClosedInterval(start=seq_start, stop=seq_stop)

        all_camera_ids = [k for k, v in calib.items() if v["modality"] == "camera"]
        all_lidar_ids = [k for k, v in calib.items() if v["modality"] == "lidar"]
        all_radar_ids = [k for k, v in calib.items() if v["modality"] == "radar"]

        camera_ids = self.get_active_camera_ids(all_camera_ids)
        lidar_ids = self.get_active_lidar_ids(all_lidar_ids)
        radar_ids = self.get_active_radar_ids(all_radar_ids)

        self.logger.info(
            f"[{sequence_id}] interval={interval}, cams={camera_ids}, "
            f"lidars={lidar_ids}, radars={radar_ids}"
        )

        writer = v4.SequenceComponentGroupsWriter(
            output_dir_path=UPath(str(self.output_dir)),
            store_base_name=sequence_id,
            sequence_id=sequence_id,
            sequence_timestamp_interval_us=interval,
            generic_meta_data={
                "source": meta.get("source", "unknown"),
                "description": meta.get("description", ""),
                "scene_token": meta.get("scene_token", ""),
                "world_frame": meta.get("world_frame", "ENU"),
                "rig_frame": meta.get("rig_frame", "FLU"),
            },
            store_type="itar",
        )

        # === Poses ===
        # NVIDIA reconstruction code does mixed-precision matmul (rays float32 × pose); use float32 throughout.
        poses_writer = writer.register_component_writer(v4.PosesComponent.Writer, "main")
        for sid in camera_ids + lidar_ids + radar_ids:
            T_rig_sensor = np.asarray(calib[sid]["T_rig_sensor"], dtype=np.float32)
            poses_writer.store_static_pose(sid, "rig", T_rig_sensor)
        poses_writer.store_dynamic_pose(
            "rig", "world",
            poses=ego_T.astype(np.float32),
            timestamps_us=ego_ts_arr,
            require_sequence_time_coverage=True,
        )
        # world→world_global is consumed by artifact export which strictly wants float64.
        # (Training pipeline never reads it.)
        poses_writer.store_static_pose("world", "world_global", np.eye(4, dtype=np.float64))

        # === Empty placeholder Masks + Cuboids (SequenceLoaderV4 requires both exist) ===
        masks_writer = writer.register_component_writer(v4.MasksComponent.Writer, "main")
        # Materialize "cameras/<id>" subgroups so reader's get_camera_mask_names(id) doesn't KeyError
        for cid in camera_ids:
            masks_writer._cameras_group.create_group(cid).attrs.put({"mask_names": []})
        cub_writer = writer.register_component_writer(v4.CuboidsComponent.Writer, "main")
        cuboids_path = seq_dir / "cuboids.json"
        if cuboids_path.exists():
            cub_records = json.loads(cuboids_path.read_text())
            observations, n_skipped = _nuscenes_cuboids_to_observations(cub_records, interval)
            if observations:
                cub_writer.store_observations(observations)
                self.logger.info(
                    f"  cuboids: {len(observations)} observations stored ({n_skipped} dropped outside interval)"
                )
            else:
                # Reader requires the "cuboids" subgroup to exist even when empty.
                cub_writer._group.create_group("cuboids").attrs.put({"cuboid_track_observations": []})
                self.logger.warning(f"  cuboids: 0 observations in interval (records={len(cub_records)})")
        else:
            # Fallback: keep schema-compliant empty placeholder when no annotations were exported.
            cub_writer._group.create_group("cuboids").attrs.put({"cuboid_track_observations": []})
            self.logger.warning("  cuboids: cuboids.json missing — writing empty placeholder")

        # === Intrinsics (cameras only — lidar geometry is per-frame ray bundle) ===
        intr_writer = writer.register_component_writer(v4.IntrinsicsComponent.Writer, "main")
        for cid in camera_ids:
            c = calib[cid]
            assert c["model"] == "opencv_pinhole", f"unsupported camera model {c['model']}"
            intr = c["intrinsic"]
            cam_params = OpenCVPinholeCameraModelParameters(
                resolution=np.array([c["width"], c["height"]], dtype=np.uint64),
                shutter_type=ShutterType.GLOBAL,
                principal_point=np.array([intr["cx"], intr["cy"]], dtype=np.float32),
                focal_length=np.array([intr["fx"], intr["fy"]], dtype=np.float32),
                radial_coeffs=np.zeros(6, dtype=np.float32),
                tangential_coeffs=np.zeros(2, dtype=np.float32),
                thin_prism_coeffs=np.zeros(4, dtype=np.float32),
            )
            intr_writer.store_camera_intrinsics(cid, cam_params)

        # Synthetic Velodyne HDL-32E intrinsics — required by NVIDIA dataset loader.
        lidar_params = _velodyne_hdl32e_model()
        for lid in lidar_ids:
            intr_writer.store_lidar_intrinsics(lid, lidar_params)

        # === Cameras ===
        for cid in camera_ids:
            subdir = CAMERA_SUBDIR_MAP[cid]
            cam_writer = writer.register_component_writer(v4.CameraSensorComponent.Writer, cid)
            kept = 0
            for ts in per_sensor_ts.get(cid, []):
                if ts < seq_start or ts >= seq_stop:
                    continue
                img_path = seq_dir / subdir / f"{ts}.jpg"
                img_bytes = img_path.read_bytes()
                cam_writer.store_frame(
                    image_binary_data=img_bytes,
                    image_format="jpeg",
                    frame_timestamps_us=np.array([ts, ts], dtype=np.uint64),
                    generic_data={},
                    generic_meta_data={},
                )
                kept += 1
            self.logger.info(f"  {cid}: stored {kept} frames")

        # === Lidars ===
        for lid in lidar_ids:
            subdir = LIDAR_SUBDIR_MAP[lid]
            lidar_writer = writer.register_component_writer(v4.LidarSensorComponent.Writer, lid)
            kept = 0
            for ts in per_sensor_ts.get(lid, []):
                if ts < seq_start or ts >= seq_stop:
                    continue
                bin_path = seq_dir / subdir / f"{ts}.bin"
                pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
                if pts.size == 0:
                    continue
                xyz = pts[:, :3]
                intensity = pts[:, 3]
                norms = np.linalg.norm(xyz, axis=1)
                mask = norms > 1e-3
                if not mask.any():
                    continue
                xyz, intensity, norms = xyz[mask], intensity[mask], norms[mask]
                direction = (xyz / norms[:, None]).astype(np.float32)
                distance_m = norms.astype(np.float32).reshape(1, -1)
                intensity_norm = np.clip(intensity / 255.0, 0.0, 1.0).astype(np.float32).reshape(1, -1)
                lidar_writer.store_frame(
                    direction=direction,
                    timestamp_us=np.full(direction.shape[0], ts, dtype=np.uint64),
                    model_element=_snap_to_lidar_grid(direction),
                    distance_m=distance_m,
                    intensity=intensity_norm,
                    frame_timestamps_us=np.array([ts, ts], dtype=np.uint64),
                    generic_data={},
                    generic_meta_data={},
                )
                kept += 1
            self.logger.info(f"  {lid}: stored {kept} frames")

        # === Radars ===
        for rid in radar_ids:
            subdir = RADAR_SUBDIR_MAP[rid]
            radar_writer = writer.register_component_writer(v4.RadarSensorComponent.Writer, rid)
            kept = 0
            for ts in per_sensor_ts.get(rid, []):
                if ts < seq_start or ts >= seq_stop:
                    continue
                bin_path = seq_dir / subdir / f"{ts}.bin"
                pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 6)
                if pts.size == 0:
                    continue
                xyz = pts[:, :3]
                norms = np.linalg.norm(xyz, axis=1)
                mask = norms > 1e-3
                if not mask.any():
                    continue
                xyz, norms = xyz[mask], norms[mask]
                direction = (xyz / norms[:, None]).astype(np.float32)
                distance_m = norms.astype(np.float32).reshape(1, -1)
                radar_writer.store_frame(
                    direction=direction,
                    timestamp_us=np.full(direction.shape[0], ts, dtype=np.uint64),
                    distance_m=distance_m,
                    frame_timestamps_us=np.array([ts, ts], dtype=np.uint64),
                    generic_data={},
                    generic_meta_data={},
                )
                kept += 1
            self.logger.info(f"  {rid}: stored {kept} frames")

        store_paths = writer.finalize()
        self.logger.info(f"[{sequence_id}] finalized {len(store_paths)} store(s):")
        for p in store_paths:
            self.logger.info(f"  {p}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--camera-ids", nargs="*", default=None)
    parser.add_argument("--lidar-ids", nargs="*", default=None)
    parser.add_argument("--radar-ids", nargs="*", default=None)
    parser.add_argument("--no-cameras", action="store_true")
    parser.add_argument("--no-lidars", action="store_true")
    parser.add_argument("--no-radars", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    config = NuScenesSimpleFolderConfig(
        root_dir=args.root_dir,
        output_dir=args.output_dir,
        camera_ids=tuple(args.camera_ids) if args.camera_ids else None,
        lidar_ids=tuple(args.lidar_ids) if args.lidar_ids else None,
        radar_ids=tuple(args.radar_ids) if args.radar_ids else None,
        no_cameras=args.no_cameras,
        no_lidars=args.no_lidars,
        no_radars=args.no_radars,
        verbose=args.verbose,
        debug=False,
        debug_port=0,
    )

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )

    NuScenesSimpleFolderConverter.convert(config)


if __name__ == "__main__":
    main()
