"""nuScenes → simple-folder NCore-ish layout.

Output layout per scene (sequence):

    <out>/<sequence_id>/
        meta.json
        ego_poses.npy            # (N, 4, 4) T_world_rig, FLU rig in ENU world (m)
        ego_poses_timestamps.json
        sensors_calib.json
        timestamps.json          # per-sensor frame timestamps (us)
        cuboids.json             # 3D bbox track observations in world frame (one per
                                 # nuScenes sample_annotation; world translation +
                                 # quaternion + size + category + instance_token)
        vector_map.json          # scene-local subset of nuScenes vector map (lanes
                                 # via arcline_path_3 + road/lane dividers, in
                                 # nuScenes world frame, z dropped)
        camera_<chan>/<ts_us>.jpg
        lidar_top/<ts_us>.bin    # float32 [x,y,z,intensity] per point, rig frame
        radar_<chan>/<ts_us>.bin # float32 [x,y,z,vx_comp,vy_comp,rcs] per point, sensor frame

Conventions:
    - World frame: nuScenes global (ENU-like, meters)
    - Rig frame: nuScenes ego (FLU)
    - Camera frame: optical (x right, y down, z forward), matches nuScenes / OpenCV
    - Timestamps: microseconds since epoch (nuScenes native unit)

Usage:
    python nuscenes_to_simple_folder.py \
        --nuscenes-dir /home/august/workspace/nuScenes-mini/v1.0-mini \
        --version v1.0-mini \
        --scene scene-0061 \
        --out /home/august/workspace/CoC-nuScenes/ncore_convert/out_simple
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


CAMERA_CHANNELS = [
    "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT",
]
LIDAR_CHANNEL = "LIDAR_TOP"
RADAR_CHANNELS = [
    "RADAR_FRONT_LEFT", "RADAR_FRONT", "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT",
]


def quat_wxyz_to_R(q_wxyz):
    w, x, y, z = q_wxyz
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def make_T(translation, rotation_wxyz):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_wxyz_to_R(rotation_wxyz)
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


def load_tables(meta_dir: Path):
    tables = {}
    for name in ("scene", "sample", "sample_data", "ego_pose",
                 "calibrated_sensor", "sensor",
                 "sample_annotation", "instance", "category",
                 "log", "map"):
        with open(meta_dir / f"{name}.json") as f:
            tables[name] = json.load(f)
    return tables


def _discretize_arcline_path(path_nodes, step_m=1.0):
    """Sample a nuScenes arcline_path_3 entry into a dense (x, y) polyline.

    Each path node has start_pose=[x,y,yaw], shape (str over {'L','R','S'}), radius,
    and segment_length (one length per shape character). We integrate along each
    sub-segment by walking ds with curvature κ=+1/r (L), -1/r (R), or 0 (S).
    """
    polyline = []
    for node in path_nodes:
        x, y, yaw = node["start_pose"]
        radius = node["radius"]
        for shape_ch, seg_len in zip(node["shape"], node["segment_length"]):
            if seg_len <= 0:
                continue
            if shape_ch == "S":
                curvature = 0.0
            elif shape_ch == "L":
                curvature = 1.0 / radius
            elif shape_ch == "R":
                curvature = -1.0 / radius
            else:
                continue
            n_steps = max(int(np.ceil(seg_len / step_m)), 1)
            ds = seg_len / n_steps
            for _ in range(n_steps):
                polyline.append((x, y))
                if abs(curvature) < 1e-9:
                    x += ds * np.cos(yaw)
                    y += ds * np.sin(yaw)
                else:
                    r = 1.0 / curvature
                    cx = x - r * np.sin(yaw)
                    cy = y + r * np.cos(yaw)
                    yaw += ds * curvature
                    x = cx + r * np.sin(yaw)
                    y = cy - r * np.cos(yaw)
        polyline.append((x, y))  # final endpoint of this path node
    # Deduplicate consecutive equal points
    out = []
    for p in polyline:
        if not out or (p[0] - out[-1][0]) ** 2 + (p[1] - out[-1][1]) ** 2 > 1e-6:
            out.append(p)
    return out


def collect_vector_map(nuscenes_dir, version, tables, scene, ego_poses, radius_m=200.0):
    """Build a scene-local subset of the vector map.

    Returns a JSON-serializable dict with keys:
      location: str
      lanes: [{id, kind ("lane" or "lane_connector"), centerline_xy: [[x,y],...],
               next: [...], prev: [...]}]
      road_dividers: [{id, polyline_xy: [[x,y],...]}]
      lane_dividers: [{id, polyline_xy: [[x,y],...]}]

    All coordinates are nuScenes world meters; z is dropped (added back as 0 downstream).
    """
    log = next((l for l in tables["log"] if l["token"] == scene["log_token"]), None)
    if log is None:
        raise SystemExit(f"log {scene['log_token']!r} not found for scene {scene['name']}")
    location = log["location"]

    map_path = nuscenes_dir / "maps" / "expansion" / f"{location}.json"
    if not map_path.exists():
        raise SystemExit(f"expansion map not found: {map_path}")
    map_data = json.loads(map_path.read_text())

    ego_xy = np.array([e["translation"][:2] for e in ego_poses])  # (N, 2)
    ego_xy_min = ego_xy.min(axis=0) - radius_m
    ego_xy_max = ego_xy.max(axis=0) + radius_m

    def in_range(xy):
        if len(xy) == 0:
            return False
        a = np.asarray(xy)
        return bool(((a >= ego_xy_min) & (a <= ego_xy_max)).all(axis=1).any())

    node_by_tok = {n["token"]: (n["x"], n["y"]) for n in map_data["node"]}
    line_by_tok = {l["token"]: l for l in map_data["line"]}

    # 1. Discretize lanes + lane_connectors via arcline_path_3
    arcline = map_data["arcline_path_3"]
    connectivity = map_data["connectivity"]
    lane_kind = {l["token"]: "lane" for l in map_data["lane"]}
    for lc in map_data["lane_connector"]:
        lane_kind[lc["token"]] = "lane_connector"

    lanes_out = []
    kept = set()
    for lane_tok, path_nodes in arcline.items():
        polyline = _discretize_arcline_path(path_nodes, step_m=1.0)
        if len(polyline) < 2:
            continue
        if not in_range(polyline):
            continue
        kept.add(lane_tok)
        conn = connectivity.get(lane_tok, {})
        lanes_out.append({
            "id": lane_tok,
            "kind": lane_kind.get(lane_tok, "lane"),
            "centerline_xy": [[float(x), float(y)] for x, y in polyline],
            "next": list(conn.get("outgoing", [])),
            "prev": list(conn.get("incoming", [])),
        })
    # Filter next/prev to those we kept (avoid dangling refs that loaders may choke on)
    for ln in lanes_out:
        ln["next"] = [t for t in ln["next"] if t in kept]
        ln["prev"] = [t for t in ln["prev"] if t in kept]

    # 2. Road dividers (polylines from line + node lookup)
    road_dividers = []
    for rd in map_data["road_divider"]:
        line = line_by_tok.get(rd["line_token"])
        if line is None:
            continue
        xys = [node_by_tok[t] for t in line["node_tokens"] if t in node_by_tok]
        if len(xys) < 2 or not in_range(xys):
            continue
        road_dividers.append({
            "id": rd["token"],
            "polyline_xy": [[float(x), float(y)] for x, y in xys],
        })

    # 3. Lane dividers (lane_divider_segments are pairs of node tokens per segment;
    # combine segments by taking each segment's node sequence)
    lane_dividers = []
    for ld in map_data["lane_divider"]:
        line = line_by_tok.get(ld["line_token"])
        if line is None:
            continue
        xys = [node_by_tok[t] for t in line["node_tokens"] if t in node_by_tok]
        if len(xys) < 2 or not in_range(xys):
            continue
        lane_dividers.append({
            "id": ld["token"],
            "polyline_xy": [[float(x), float(y)] for x, y in xys],
        })

    return {
        "location": location,
        "ego_xy_bbox": [
            [float(ego_xy_min[0]), float(ego_xy_min[1])],
            [float(ego_xy_max[0]), float(ego_xy_max[1])],
        ],
        "lanes": lanes_out,
        "road_dividers": road_dividers,
        "lane_dividers": lane_dividers,
    }


def walk_samples(scene, sample_by_tok):
    out = []
    tok = scene["first_sample_token"]
    while tok:
        out.append(tok)
        tok = sample_by_tok[tok]["next"]
    return out


def parse_radar_pcd(path: Path) -> np.ndarray:
    """Parse nuScenes radar binary PCD. Returns (N, 6) float32 [x,y,z,vx_comp,vy_comp,rcs]."""
    with open(path, "rb") as f:
        raw = f.read()
    # Find end of text header
    sep = b"DATA binary\n"
    idx = raw.find(sep)
    if idx < 0:
        raise ValueError(f"unexpected PCD format: {path}")
    header = raw[:idx].decode("ascii", errors="replace")
    body = raw[idx + len(sep):]

    fields = sizes = types = counts = points = None
    for line in header.splitlines():
        if line.startswith("FIELDS"):
            fields = line.split()[1:]
        elif line.startswith("SIZE"):
            sizes = [int(x) for x in line.split()[1:]]
        elif line.startswith("TYPE"):
            types = line.split()[1:]
        elif line.startswith("COUNT"):
            counts = [int(x) for x in line.split()[1:]]
        elif line.startswith("POINTS"):
            points = int(line.split()[1])
    assert fields and sizes and types and counts and points is not None

    # Build numpy dtype
    type_map = {"F": "f", "I": "i", "U": "u"}
    dt_fields = []
    for f_, s, t, c in zip(fields, sizes, types, counts):
        assert c == 1, f"unsupported COUNT={c} for field {f_}"
        np_t = type_map[t]
        dt_fields.append((f_, f"<{np_t}{s}"))
    dt = np.dtype(dt_fields)
    arr = np.frombuffer(body, dtype=dt, count=points)

    out = np.zeros((points, 6), dtype=np.float32)
    out[:, 0] = arr["x"]
    out[:, 1] = arr["y"]
    out[:, 2] = arr["z"]
    out[:, 3] = arr["vx_comp"]
    out[:, 4] = arr["vy_comp"]
    out[:, 5] = arr["rcs"]
    return out


def load_lidar_bin(path: Path) -> np.ndarray:
    """nuScenes lidar .pcd.bin: 5 float32 per point [x,y,z,intensity,ring]. Return (N,4) [x,y,z,i]."""
    raw = np.fromfile(path, dtype=np.float32)
    raw = raw.reshape(-1, 5)
    return raw[:, :4].astype(np.float32)


def gather_sample_data_for_scene(tables, sample_set):
    """Group sample_data records by channel for the given scene."""
    sd_by_channel = defaultdict(list)
    cs_by_tok = {c["token"]: c for c in tables["calibrated_sensor"]}
    sens_by_tok = {s["token"]: s for s in tables["sensor"]}
    for sd in tables["sample_data"]:
        if sd["sample_token"] not in sample_set:
            continue
        if not sd["filename"]:
            continue
        cs = cs_by_tok[sd["calibrated_sensor_token"]]
        ch = sens_by_tok[cs["sensor_token"]]["channel"]
        sd_by_channel[ch].append(sd)
    for ch in sd_by_channel:
        sd_by_channel[ch].sort(key=lambda x: x["timestamp"])
    return sd_by_channel, cs_by_tok, sens_by_tok


def collect_cuboids_for_scene(tables, sample_tokens):
    """Build cuboid track observation records from sample_annotation.json.

    nuScenes annotations live in the *world* frame at keyframe (sample) timestamps.
    Fields preserved verbatim so the v4 writer can decide how to translate to NRE's
    BBox3 convention (which orders dims as [length, width, height] and uses XYZ
    Euler — not what nuScenes stores natively).
    """
    sample_by_tok = {s["token"]: s for s in tables["sample"]}
    inst_by_tok = {i["token"]: i for i in tables["instance"]}
    cat_by_tok = {c["token"]: c for c in tables["category"]}
    sample_set = set(sample_tokens)

    records = []
    for ann in tables["sample_annotation"]:
        if ann["sample_token"] not in sample_set:
            continue
        inst = inst_by_tok[ann["instance_token"]]
        cat = cat_by_tok[inst["category_token"]]
        sample = sample_by_tok[ann["sample_token"]]
        records.append({
            "annotation_token": ann["token"],
            "instance_token": ann["instance_token"],   # track id
            "category_name": cat["name"],              # class id (e.g. vehicle.car)
            "sample_token": ann["sample_token"],
            "timestamp_us": int(sample["timestamp"]),
            "translation_world": list(map(float, ann["translation"])),
            "size_wlh": list(map(float, ann["size"])),  # nuScenes order: [width, length, height]
            "rotation_wxyz": list(map(float, ann["rotation"])),
            "num_lidar_pts": int(ann.get("num_lidar_pts", 0)),
            "num_radar_pts": int(ann.get("num_radar_pts", 0)),
        })
    records.sort(key=lambda r: (r["timestamp_us"], r["instance_token"]))
    return records


def collect_ego_poses_for_scene(tables, sample_set):
    """Collect every ego_pose referenced by sample_data of this scene, sorted by timestamp."""
    ego_by_tok = {e["token"]: e for e in tables["ego_pose"]}
    used = {}
    for sd in tables["sample_data"]:
        if sd["sample_token"] not in sample_set:
            continue
        ep = ego_by_tok[sd["ego_pose_token"]]
        used[ep["token"]] = ep
    poses = sorted(used.values(), key=lambda e: e["timestamp"])
    return poses


def write_calib(out_dir, cs_by_tok, sens_by_tok, sd_by_channel, active_channels):
    calib = {}
    for ch in active_channels:
        if ch not in sd_by_channel:
            continue
        cs_token = sd_by_channel[ch][0]["calibrated_sensor_token"]
        cs = cs_by_tok[cs_token]
        sensor = sens_by_tok[cs["sensor_token"]]
        T_rig_sensor = make_T(cs["translation"], cs["rotation"])
        entry = {
            "modality": sensor["modality"],
            "channel": ch,
            "T_rig_sensor": T_rig_sensor.tolist(),
        }
        if cs.get("camera_intrinsic"):
            K = np.asarray(cs["camera_intrinsic"], dtype=np.float64)
            entry["model"] = "opencv_pinhole"
            entry["intrinsic"] = {
                "fx": float(K[0, 0]), "fy": float(K[1, 1]),
                "cx": float(K[0, 2]), "cy": float(K[1, 2]),
                "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],  # nuScenes provides no distortion
            }
            # width/height: read from first frame
            first_sd = sd_by_channel[ch][0]
            entry["width"] = int(first_sd.get("width") or 0)
            entry["height"] = int(first_sd.get("height") or 0)
        elif sensor["modality"] == "lidar":
            entry["model"] = "raw_xyzi"
        elif sensor["modality"] == "radar":
            entry["model"] = "raw_xyz_vxvy_rcs"
        calib[ch] = entry
    with open(out_dir / "sensors_calib.json", "w") as f:
        json.dump(calib, f, indent=2)


def convert_scene(nuscenes_dir: Path, version: str, scene_name: str, out_root: Path,
                  cameras: list[str], include_lidar: bool, include_radar: bool,
                  symlink_images: bool):
    meta_dir = nuscenes_dir / version
    tables = load_tables(meta_dir)
    scenes = tables["scene"]
    scene = next((s for s in scenes if s["name"] == scene_name), None)
    if scene is None:
        raise SystemExit(f"scene {scene_name!r} not found in {meta_dir}")

    sample_by_tok = {s["token"]: s for s in tables["sample"]}
    sample_tokens = walk_samples(scene, sample_by_tok)
    sample_set = set(sample_tokens)

    sd_by_channel, cs_by_tok, sens_by_tok = gather_sample_data_for_scene(tables, sample_set)
    ego_poses = collect_ego_poses_for_scene(tables, sample_set)
    cuboid_records = collect_cuboids_for_scene(tables, sample_tokens)
    vector_map = collect_vector_map(nuscenes_dir, version, tables, scene, ego_poses)

    out_dir = out_root / scene_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # meta.json
    ts_first = sample_by_tok[sample_tokens[0]]["timestamp"]
    ts_last = sample_by_tok[sample_tokens[-1]]["timestamp"]
    meta = {
        "sequence_id": scene_name,
        "source": f"nuscenes-{version}",
        "scene_token": scene["token"],
        "description": scene["description"],
        "num_keyframes": len(sample_tokens),
        "first_sample_timestamp_us": ts_first,
        "last_sample_timestamp_us": ts_last,
        "world_frame": "ENU (nuScenes global)",
        "rig_frame": "FLU (nuScenes ego)",
        "image_optical_frame": "x_right_y_down_z_forward",
        "active_cameras": cameras,
        "active_lidar": LIDAR_CHANNEL if include_lidar else None,
        "active_radars": RADAR_CHANNELS if include_radar else [],
        "timestamp_unit": "microseconds_since_epoch",
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # ego poses
    ego_ts = [int(e["timestamp"]) for e in ego_poses]
    ego_T = np.stack([make_T(e["translation"], e["rotation"]) for e in ego_poses], axis=0)
    np.save(out_dir / "ego_poses.npy", ego_T)
    with open(out_dir / "ego_poses_timestamps.json", "w") as f:
        json.dump(ego_ts, f)

    # cuboid track observations (nuScenes annotations, world frame, keyframe-rate)
    with open(out_dir / "cuboids.json", "w") as f:
        json.dump(cuboid_records, f)
    n_tracks = len({r["instance_token"] for r in cuboid_records})
    print(f"  cuboids: {len(cuboid_records)} observations across {n_tracks} tracks")

    # vector map (location → lanes / road dividers / lane dividers, nuScenes world)
    with open(out_dir / "vector_map.json", "w") as f:
        json.dump(vector_map, f)
    print(
        f"  vector_map: location={vector_map['location']}, "
        f"lanes={len(vector_map['lanes'])}, "
        f"road_dividers={len(vector_map['road_dividers'])}, "
        f"lane_dividers={len(vector_map['lane_dividers'])}"
    )

    # calibrations
    active_channels = list(cameras)
    if include_lidar:
        active_channels.append(LIDAR_CHANNEL)
    if include_radar:
        active_channels.extend(RADAR_CHANNELS)
    write_calib(out_dir, cs_by_tok, sens_by_tok, sd_by_channel, active_channels)

    # per-sensor timestamps + frames
    per_sensor_ts: dict[str, list[int]] = {}
    for ch in active_channels:
        if ch not in sd_by_channel:
            print(f"  WARN: no frames for {ch}")
            continue
        sd_list = sd_by_channel[ch]
        if ch.startswith("CAM_"):
            sub = "camera_" + ch[4:].lower()
        elif ch == LIDAR_CHANNEL:
            sub = "lidar_top"
        elif ch.startswith("RADAR_"):
            sub = "radar_" + ch[6:].lower()
        else:
            sub = ch.lower()
        sub_dir = out_dir / sub
        sub_dir.mkdir()
        timestamps = []
        for sd in sd_list:
            ts = int(sd["timestamp"])
            timestamps.append(ts)
            src = nuscenes_dir / sd["filename"]
            if ch.startswith("CAM_"):
                dst = sub_dir / f"{ts}.jpg"
                if symlink_images:
                    dst.symlink_to(src.resolve())
                else:
                    shutil.copy2(src, dst)
            elif ch == LIDAR_CHANNEL:
                pts = load_lidar_bin(src)
                pts.tofile(sub_dir / f"{ts}.bin")
            elif ch.startswith("RADAR_"):
                pts = parse_radar_pcd(src)
                pts.tofile(sub_dir / f"{ts}.bin")
        per_sensor_ts[ch] = timestamps
        print(f"  {ch}: {len(timestamps)} frames -> {sub}/")

    with open(out_dir / "timestamps.json", "w") as f:
        json.dump(per_sensor_ts, f, indent=2)

    print(f"Wrote {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nuscenes-dir", required=True, type=Path,
                    help="dir containing samples/, sweeps/, v1.0-mini/, ...")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--scene", required=True, help="scene name like scene-0061")
    ap.add_argument("--out", required=True, type=Path, help="output root dir")
    ap.add_argument("--cameras", nargs="+", default=CAMERA_CHANNELS)
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--no-radar", action="store_true")
    ap.add_argument("--symlink-images", action="store_true",
                    help="symlink jpg files instead of copying (saves disk)")
    args = ap.parse_args()

    convert_scene(
        nuscenes_dir=args.nuscenes_dir,
        version=args.version,
        scene_name=args.scene,
        out_root=args.out,
        cameras=args.cameras,
        include_lidar=not args.no_lidar,
        include_radar=not args.no_radar,
        symlink_images=args.symlink_images,
    )


if __name__ == "__main__":
    main()
