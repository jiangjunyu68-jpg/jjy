"""Inject nuScenes 3D bbox annotations into a nre-ga–trained USDZ artifact.

Reads cuboids.json from a simple-folder directory (output of nuscenes_to_simple_folder.py)
and replaces the empty sequence_tracks.json / sequence_tracks.usda inside the USDZ with
populated versions containing real per-track GT annotations.

Coordinate conversion:
  - Translation: world_pos − world_to_nre_offset  →  NRE frame
  - Rotation:    same as world frame (world_to_nre is a pure translation)
  - Quaternion:  nuScenes wxyz → xyzw (for JSON) / rotation matrix (for USDA)

USDA timecode: (timestamp_us − absoluteTimeOffsetMicroSec) / 1e6 * 24  [frames @ 24 fps]

Usage:
    python inject_3d_bbox_into_usdz.py \\
        --usdz path/to/scene-0061.with_map.usdz \\
        --simple-folder path/to/out_simple/scene-0061 \\
        --in-place
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

USDA_FPS = 24.0  # nre-ga timecode fps
FACE_VERTEX_COUNTS = [4, 4, 4, 4, 4, 4]
FACE_VERTEX_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 0, 3, 7, 4, 1, 2, 6, 5]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _read_rig_info(zip_path: Path) -> tuple[np.ndarray, int, float]:
    """Return (world_to_nre_offset (3,), absoluteTimeOffsetMicroSec, endTimeCode)."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        rj = json.loads(zf.read("rig_trajectories.json").decode())
        usda = zf.read("rig_trajectories.usda").decode()

    mat = np.asarray(rj["world_to_nre"]["matrix"], dtype=np.float64)
    offset_xyz = mat[:3, 3].copy()  # translation column

    m = re.search(r"absoluteTimeOffsetMicroSec\s*=\s*(\d+)", usda)
    if not m:
        raise RuntimeError("absoluteTimeOffsetMicroSec not found in rig_trajectories.usda")
    abs_t0 = int(m.group(1))

    m2 = re.search(r"endTimeCode\s*=\s*([\d.]+)", usda)
    end_tc = float(m2.group(1)) if m2 else 0.0

    return offset_xyz, abs_t0, end_tc


def _read_scene_id(zip_path: Path) -> str:
    """Return the scene_id key used inside datasource_summary.json's sequence_tracks dicts."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        ds = json.loads(zf.read("datasource_summary.json").decode())
    keys = list(ds.get("sequence_tracks_all", {}).keys())
    if not keys:
        raise RuntimeError("datasource_summary.json has no sequence_tracks_all entry")
    if len(keys) > 1:
        raise RuntimeError(f"datasource_summary.json has multiple scenes: {keys}")
    return keys[0]


def _us_to_timecode(ts_us: int, t0_us: int) -> float:
    return (ts_us - t0_us) / 1_000_000 * USDA_FPS


def _quat_wxyz_to_mat3(wxyz: list[float]) -> np.ndarray:
    """nuScenes wxyz → 3×3 rotation matrix."""
    w, x, y, z = wxyz
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _bbox_corners(l: float, w: float, h: float) -> list[tuple[float, float, float]]:
    """8 corners of an axis-aligned box of size (L×W×H) centred at origin."""
    hl, hw, hh = l / 2, w / 2, h / 2
    return [
        (-hl, -hw,  hh), ( hl, -hw,  hh), ( hl,  hw,  hh), (-hl,  hw,  hh),
        (-hl, -hw, -hh), ( hl, -hw, -hh), ( hl,  hw, -hh), (-hl,  hw, -hh),
    ]


def _fmt_mat4(R: np.ndarray, t: np.ndarray) -> str:
    """Format 4×4 USD transform (rotation + translation) as a USD matrix4d literal."""
    r = R  # 3x3
    return (
        f"( ({r[0,0]}, {r[0,1]}, {r[0,2]}, 0), "
        f"({r[1,0]}, {r[1,1]}, {r[1,2]}, 0), "
        f"({r[2,0]}, {r[2,1]}, {r[2,2]}, 0), "
        f"({t[0]}, {t[1]}, {t[2]}, 1) )"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Data grouping
# ──────────────────────────────────────────────────────────────────────────────

def _group_by_track(cuboids: list[dict], min_obs: int = 2) -> dict[str, list[dict]]:
    """Group annotation records by instance_token, sorted by timestamp_us.

    Tracks with fewer than `min_obs` observations are dropped — csaps
    CubicSmoothingSpline requires >= 2 data points.
    """
    tracks: dict[str, list[dict]] = defaultdict(list)
    for rec in cuboids:
        tracks[rec["instance_token"]].append(rec)
    result = {}
    for k, recs in tracks.items():
        if len(recs) < min_obs:
            continue
        result[k] = sorted(recs, key=lambda r: r["timestamp_us"])
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Build sequence_tracks.json
# ──────────────────────────────────────────────────────────────────────────────

def _build_json(tracks: dict[str, list[dict]], offset_xyz: np.ndarray) -> dict:
    tracks_id, tracks_poses, tracks_timestamps, tracks_class, tracks_flags, cuboids_dims = (
        [], [], [], [], [], []
    )

    for track_idx, (inst_token, recs) in enumerate(tracks.items()):
        # dims: median of all annotations (wlh → lwh)
        wlh_arr = np.array([r["size_wlh"] for r in recs])
        w_med, l_med, h_med = np.median(wlh_arr, axis=0)
        cuboids_dims.append([float(l_med), float(w_med), float(h_med)])

        poses_for_track, ts_for_track = [], []
        for r in recs:
            cx, cy, cz = r["translation_world"]
            tx = cx + offset_xyz[0]
            ty = cy + offset_xyz[1]
            tz = cz + offset_xyz[2]
            qw, qx, qy, qz = r["rotation_wxyz"]
            poses_for_track.append([float(tx), float(ty), float(tz),
                                     float(qx), float(qy), float(qz), float(qw)])
            ts_for_track.append(int(r["timestamp_us"]))

        tracks_id.append(str(track_idx))
        tracks_poses.append(poses_for_track)
        tracks_timestamps.append(ts_for_track)
        tracks_class.append(recs[0]["category_name"])
        tracks_flags.append("NONE")

    return {
        "dummy_chunk_id": {
            "tracks_data": {
                "tracks_id": tracks_id,
                "tracks_poses": tracks_poses,
                "tracks_timestamps_us": tracks_timestamps,
                "tracks_label_class": tracks_class,
                "tracks_flags": tracks_flags,
            },
            "cuboidtracks_data": {
                "cuboids_dims": cuboids_dims,
            },
        }
    }


# ──────────────────────────────────────────────────────────────────────────────
# Build sequence_tracks.usda
# ──────────────────────────────────────────────────────────────────────────────

def _build_usda(
    tracks: dict[str, list[dict]],
    offset_xyz: np.ndarray,
    abs_t0: int,
    end_tc: float,
) -> str:
    lines: list[str] = []
    lines.append("#usda 1.0")
    lines.append("(")
    lines.append("    customLayerData = {")
    lines.append(f"        int64 absoluteTimeOffsetMicroSec = {abs_t0}")
    lines.append("    }")
    lines.append('    defaultPrim = "World"')
    lines.append(f"    endTimeCode = {end_tc}")
    lines.append("    metersPerUnit = 1")
    lines.append("    startTimeCode = 0")
    lines.append('    upAxis = "Z"')
    lines.append(")")
    lines.append("")
    lines.append('def Xform "World"')
    lines.append("{")
    lines.append('    def Xform "bounding_boxes"')
    lines.append("    {")

    for track_idx, (inst_token, recs) in enumerate(tracks.items()):
        wlh_arr = np.array([r["size_wlh"] for r in recs])
        w_med, l_med, h_med = np.median(wlh_arr, axis=0)
        corners = _bbox_corners(float(l_med), float(w_med), float(h_med))
        pts_str = ", ".join(f"({x}, {y}, {z})" for x, y, z in corners)
        cat = recs[0]["category_name"]

        timecodes = [_us_to_timecode(r["timestamp_us"], abs_t0) for r in recs]
        start_tc = timecodes[0]
        end_track_tc = timecodes[-1]

        track_name = f"track_{track_idx:05d}_{track_idx}"
        lines.append(f'        def Xform "{track_name}"')
        lines.append("        {")
        lines.append('            def Mesh "cuboid" (')
        lines.append('                prepend apiSchemas = ["SemanticsAPI:Semantics"]')
        lines.append("            )")
        lines.append("            {")
        lines.append(f"                int[] faceVertexCounts = {FACE_VERTEX_COUNTS}")
        lines.append(f"                int[] faceVertexIndices = {FACE_VERTEX_INDICES}")
        lines.append(f"                point3f[] points = [{pts_str}]")
        lines.append("                custom bool primvars:doNotCastShadows = 1")
        lines.append(f"                double primvars:endTimeCode = {end_track_tc} (")
        lines.append('                    interpolation = "constant"')
        lines.append("                )")
        lines.append("                bool primvars:hideForCamera = 1 (")
        lines.append('                    interpolation = "constant"')
        lines.append("                )")
        lines.append(f"                double primvars:startTimeCode = {start_tc} (")
        lines.append('                    interpolation = "constant"')
        lines.append("                )")
        lines.append(f'                token primvars:trackUId = "{track_idx}" (')
        lines.append('                    interpolation = "constant"')
        lines.append("                )")
        lines.append(f'                string semantic:Semantics:params:semanticData = "{cat}"')
        lines.append('                string semantic:Semantics:params:semanticType = "class"')
        lines.append("                matrix4d xformOp:transform.timeSamples = {")
        for tc, rec in zip(timecodes, recs):
            R = _quat_wxyz_to_mat3(rec["rotation_wxyz"])
            cx, cy, cz = rec["translation_world"]
            t_nre = np.array([cx + offset_xyz[0], cy + offset_xyz[1], cz + offset_xyz[2]])
            mat_str = _fmt_mat4(R, t_nre)
            lines.append(f"                    {tc}: {mat_str},")
        lines.append("                }")
        lines.append('                uniform token[] xformOpOrder = ["xformOp:transform"]')
        lines.append("            }")
        lines.append("        }")

    lines.append("    }")
    lines.append("}")
    return "\n".join(lines) + "\n"


# ──────────────────────────────────────────────────────────────────────────────
# Camera rename (alpasim/vavam compatibility)
# ──────────────────────────────────────────────────────────────────────────────

# vavam's driver config (alpasim/src/wizard/configs/driver/vavam_configs.yaml) hardcodes
# logical_id `camera_front_wide_120fov`; sensorsim only exposes the camera logical names
# it finds in the USDZ. nuScenes-derived USDZs use `CAM_FRONT`, so vavam fails camera
# merge unless we rename the front camera to match. CAM_FRONT_LEFT / CAM_FRONT_RIGHT
# are left untouched.

NUSCENES_FRONT_CAM = "CAM_FRONT"
ALPASIM_FRONT_CAM = "camera_front_wide_120fov"
# Match CAM_FRONT not followed by `_LEFT`/`_RIGHT` (so left/right side cams stay intact).
_FRONT_CAM_RE = re.compile(rf"{re.escape(NUSCENES_FRONT_CAM)}(?!_LEFT|_RIGHT)")


def _rename_front_cam_in_text(text: str) -> tuple[str, int]:
    """Replace `CAM_FRONT` (not `_LEFT`/`_RIGHT`) with `camera_front_wide_120fov`."""
    return _FRONT_CAM_RE.subn(ALPASIM_FRONT_CAM, text)


def _rename_front_cam_in_rig_json(rig_json: dict, scene_id: str) -> dict:
    """Rename CAM_FRONT keys inside rig_trajectories.json (structured rewrite, not regex).

    Keys live under camera_calibrations and under each rig_trajectories[*] item's
    per-camera dicts. Also updates the camera_calibrations entry's logical_sensor_name.
    """
    old_key = f"{NUSCENES_FRONT_CAM}@{scene_id}"
    new_key = f"{ALPASIM_FRONT_CAM}@{scene_id}"

    cams = rig_json.get("camera_calibrations", {})
    if old_key in cams:
        cams[new_key] = cams.pop(old_key)
        cams[new_key]["logical_sensor_name"] = ALPASIM_FRONT_CAM

    for rig in rig_json.get("rig_trajectories", []):
        for field in (
            "cameras_linear_start_frame_indices",
            "cameras_frame_timestamps_us",
            "cameras_frame_T_rig_worlds",
        ):
            entries = rig.get(field)
            if isinstance(entries, dict) and old_key in entries:
                entries[new_key] = entries.pop(old_key)
    return rig_json


def _build_renamed_files(src_zip: Path, scene_id: str) -> dict[str, bytes]:
    """Read rig + metadata files from src_zip and return renamed bytes for repack."""
    targets = {
        "rig_trajectories.json": "json",
        "rig_trajectories.usda": "text",
        "metadata.yaml": "text",
        "data_info.json": "text",
    }
    out: dict[str, bytes] = {}
    with zipfile.ZipFile(src_zip, "r") as zf:
        for name, kind in targets.items():
            raw = zf.read(name).decode()
            if kind == "json":
                obj = json.loads(raw)
                _rename_front_cam_in_rig_json(obj, scene_id)
                out[name] = json.dumps(obj, indent=2).encode()
            else:
                renamed, n = _rename_front_cam_in_text(raw)
                print(f"  rename {name}: {n} occurrence(s)")
                out[name] = renamed.encode()
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Update datasource_summary.json
# ──────────────────────────────────────────────────────────────────────────────

def _build_datasource_summary(src_zip: Path, scene_id: str, st_json: dict) -> bytes:
    """Mirror sequence_tracks.json's chunk into datasource_summary's sequence_tracks_all.

    Sensorsim registers dynamic actors from datasource_summary.json. Without this update,
    rendering fails with `'<track_id>' is not in list` because the runtime sends track
    poses that sensorsim never registered.

    sequence_tracks_dynamic stays empty: it would only hold tracks flagged CONTROLLABLE,
    which the inject script does not produce.
    """
    with zipfile.ZipFile(src_zip, "r") as zf:
        ds = json.loads(zf.read("datasource_summary.json").decode())

    chunk = next(iter(st_json.values()))
    ds["sequence_tracks_all"][scene_id] = {
        "tracks_data": {k: list(v) for k, v in chunk["tracks_data"].items()},
        "cuboidtracks_data": {"cuboids_dims": list(chunk["cuboidtracks_data"]["cuboids_dims"])},
    }
    return json.dumps(ds).encode()


# ──────────────────────────────────────────────────────────────────────────────
# USDZ injection
# ──────────────────────────────────────────────────────────────────────────────

def _inject(src_usdz: Path, dst_usdz: Path, new_files: dict[str, bytes]) -> None:
    """Re-zip src_usdz replacing entries listed in new_files."""
    with zipfile.ZipFile(src_usdz, "r") as src:
        with zipfile.ZipFile(dst_usdz, "w", zipfile.ZIP_STORED) as dst:
            for info in src.infolist():
                if info.filename in new_files:
                    dst.writestr(info, new_files[info.filename])
                else:
                    dst.writestr(info, src.read(info.filename))
            # Add any new entries not yet in the archive
            for name, data in new_files.items():
                if name not in src.namelist():
                    dst.writestr(name, data)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def inject(usdz_path: Path, simple_folder: Path, in_place: bool, rename_front_cam: bool = False) -> Path:
    cuboids_path = simple_folder / "cuboids.json"
    if not cuboids_path.exists():
        raise SystemExit(f"cuboids.json not found in {simple_folder}")

    cuboids = json.loads(cuboids_path.read_text())
    print(f"loaded {len(cuboids)} annotations from cuboids.json")

    offset_xyz, abs_t0, end_tc = _read_rig_info(usdz_path)
    scene_id = _read_scene_id(usdz_path)
    print(f"world_to_nre offset: dx={offset_xyz[0]:.3f}, dy={offset_xyz[1]:.3f}, dz={offset_xyz[2]:.3f}")
    print(f"absoluteTimeOffsetMicroSec = {abs_t0}, endTimeCode = {end_tc}")
    print(f"scene_id = {scene_id}")

    tracks = _group_by_track(cuboids)
    print(f"grouped into {len(tracks)} tracks")

    st_json = _build_json(tracks, offset_xyz)
    st_usda = _build_usda(tracks, offset_xyz, abs_t0, end_tc)
    ds_bytes = _build_datasource_summary(usdz_path, scene_id, st_json)

    new_files = {
        "sequence_tracks.json": json.dumps(st_json, indent=4).encode(),
        "sequence_tracks.usda": st_usda.encode(),
        "datasource_summary.json": ds_bytes,
    }

    if rename_front_cam:
        print(f"renaming {NUSCENES_FRONT_CAM} -> {ALPASIM_FRONT_CAM} (alpasim/vavam compat)")
        new_files.update(_build_renamed_files(usdz_path, scene_id))
        # ds_bytes was just built from src zip's datasource_summary.json which still has
        # CAM_FRONT mentions; apply the same regex rewrite to keep everything consistent.
        renamed_ds, n_ds = _rename_front_cam_in_text(new_files["datasource_summary.json"].decode())
        print(f"  rename datasource_summary.json: {n_ds} occurrence(s)")
        new_files["datasource_summary.json"] = renamed_ds.encode()

    with tempfile.TemporaryDirectory() as td:
        tmp_out = Path(td) / "out.usdz"
        _inject(usdz_path, tmp_out, new_files)
        if in_place:
            shutil.move(str(tmp_out), str(usdz_path))
            out_path = usdz_path
        else:
            out_path = usdz_path.with_name(usdz_path.stem + ".with_bbox.usdz")
            shutil.move(str(tmp_out), str(out_path))

    chunk = st_json["dummy_chunk_id"]
    print(f"wrote {out_path}")
    print(f"  sequence_tracks.json    : {len(chunk['tracks_data']['tracks_id'])} tracks")
    print(f"  sequence_tracks.usda    : {len(tracks)} track prims")
    print(f"  datasource_summary.json : {len(tracks)} tracks mirrored into sequence_tracks_all['{scene_id}']")
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--usdz", required=True, type=Path)
    ap.add_argument("--simple-folder", required=True, type=Path,
                    help="directory containing cuboids.json (output of nuscenes_to_simple_folder.py)")
    ap.add_argument("--in-place", action="store_true",
                    help="overwrite the input USDZ (default: write <name>.with_bbox.usdz)")
    ap.add_argument("--rename-front-cam", action="store_true",
                    help=f"rename {NUSCENES_FRONT_CAM} → {ALPASIM_FRONT_CAM} so vavam can run "
                         "on nuScenes-derived USDZs (CAM_FRONT_LEFT/RIGHT unchanged)")
    args = ap.parse_args()
    inject(args.usdz, args.simple_folder, args.in_place, rename_front_cam=args.rename_front_cam)


if __name__ == "__main__":
    main()
