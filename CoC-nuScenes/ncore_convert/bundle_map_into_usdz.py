"""Inject a MADS map_data directory into a nre-ga–trained USDZ artifact.

The vector-map polylines live in nuScenes world frame, but nre-ga recenters
its rendering space — it stores a `world_to_nre` translation under
`rig_trajectories.json`. We must apply that same translation to every polyline
before writing, otherwise the map will be offset relative to the rig
trajectories baked into the USDZ.

Output layout inside the USDZ:

    clipgt/clip.parquet
    clipgt/lane.parquet
    clipgt/association.parquet
    clipgt/road_boundary.parquet
    clipgt/traffic_sign.parquet
    clipgt/wait_line.parquet

alpasim's UsdzArtifact.map preferentially loads `clipgt/` / `map_data/` over
`map.xodr`, so the existing artifact loader picks this up without changes.

Usage:
    python bundle_map_into_usdz.py \\
        --usdz path/to/scene-0061.usdz \\
        --map-data path/to/scene-0061_map_data \\
        --in-place
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


CLIPGT_DIR = "clipgt"
RIG_TRAJ_NAME = "rig_trajectories.json"


def _read_world_to_nre_translation(zip_path: Path) -> np.ndarray:
    """Pull the (3,) translation that nre-ga uses to recenter the scene.

    nre-ga stores `world_to_nre` as either {'matrix': [[...]]} (4x4 SE(3)) or
    a raw 4x4 nested list. We extract the translation column (axis-aligned
    recentering is the typical case).
    """
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(RIG_TRAJ_NAME) as f:
            data = json.loads(f.read().decode("utf-8"))
    w2n = data.get("world_to_nre")
    if w2n is None:
        raise RuntimeError(f"{RIG_TRAJ_NAME} has no world_to_nre — cannot align map")
    if isinstance(w2n, dict) and "matrix" in w2n:
        mat = np.asarray(w2n["matrix"], dtype=np.float64)
    else:
        mat = np.asarray(w2n, dtype=np.float64)
    if mat.shape != (4, 4):
        raise RuntimeError(f"world_to_nre matrix has shape {mat.shape}, expected (4,4)")
    return mat[:3, 3].copy()


def _shift_polyline_columns(df: pd.DataFrame, prefix: str, dxyz: np.ndarray) -> pd.DataFrame:
    """Add dxyz to columns {prefix}.x / .y / .z when they're per-row lists.

    Works equally for `Lane.left_rail`, `Lane.right_rail`, `RoadBoundary.location`,
    `WaitLine.location` (all use the *.x/.y/.z list-of-floats encoding).
    """
    out = df.copy()
    for axis, delta in zip("xyz", dxyz):
        col = f"{prefix}.{axis}"
        if col not in out.columns:
            continue
        out[col] = out[col].map(lambda lst: list(np.asarray(lst, dtype=np.float64) + delta))
    return out


def _shift_traffic_sign_centers(df: pd.DataFrame, dxyz: np.ndarray) -> pd.DataFrame:
    """Traffic-sign centers are scalar columns (one xyz per row), not lists."""
    out = df.copy()
    for axis, delta in zip("xyz", dxyz):
        col = f"TrafficSign.center.{axis}"
        if col in out.columns:
            out[col] = out[col].astype(float) + float(delta)
    return out


def _apply_shift_to_parquets(src_dir: Path, dst_dir: Path, dxyz: np.ndarray) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    shifts = {
        "lane.parquet":          [("Lane.left_rail", "list"), ("Lane.right_rail", "list")],
        "road_boundary.parquet": [("RoadBoundary.location", "list")],
        "wait_line.parquet":     [("WaitLine.location", "list")],
        "traffic_sign.parquet":  [("TrafficSign.center", "scalar")],
        "clip.parquet":          [],
        "association.parquet":   [],
    }
    for fname, ops in shifts.items():
        src = src_dir / fname
        if not src.exists():
            continue
        df = pd.read_parquet(src)
        for prefix, kind in ops:
            if kind == "list":
                df = _shift_polyline_columns(df, prefix, dxyz)
            elif kind == "scalar" and prefix == "TrafficSign.center":
                df = _shift_traffic_sign_centers(df, dxyz)
        df.to_parquet(dst_dir / fname, index=False)


def _inject_into_usdz(src_usdz: Path, dst_usdz: Path, shifted_dir: Path) -> None:
    """Re-zip src_usdz with the contents of shifted_dir added under CLIPGT_DIR/."""
    with zipfile.ZipFile(src_usdz, "r") as src_zf:
        existing = set(src_zf.namelist())
        with zipfile.ZipFile(dst_usdz, "w", zipfile.ZIP_STORED) as dst_zf:
            # Copy existing entries (drop any pre-existing CLIPGT_DIR contents)
            for info in src_zf.infolist():
                if info.filename.startswith(f"{CLIPGT_DIR}/"):
                    continue
                dst_zf.writestr(info, src_zf.read(info.filename))
            # Add shifted parquet files under clipgt/
            for p in sorted(shifted_dir.iterdir()):
                if not p.is_file():
                    continue
                arcname = f"{CLIPGT_DIR}/{p.name}"
                dst_zf.write(p, arcname=arcname)
                existing.add(arcname)


def bundle(usdz_path: Path, map_data_dir: Path, in_place: bool) -> Path:
    if not usdz_path.exists():
        raise SystemExit(f"USDZ not found: {usdz_path}")
    if not map_data_dir.is_dir():
        raise SystemExit(f"map_data directory not found: {map_data_dir}")

    dxyz = _read_world_to_nre_translation(usdz_path)
    print(f"world_to_nre translation (m): dx={dxyz[0]:.3f}, dy={dxyz[1]:.3f}, dz={dxyz[2]:.3f}")

    with tempfile.TemporaryDirectory() as td:
        shifted = Path(td) / "clipgt_shifted"
        _apply_shift_to_parquets(map_data_dir, shifted, dxyz)

        if in_place:
            tmp_out = Path(td) / "with_map.usdz"
            _inject_into_usdz(usdz_path, tmp_out, shifted)
            shutil.move(str(tmp_out), str(usdz_path))
            out_path = usdz_path
        else:
            out_path = usdz_path.with_name(usdz_path.stem + ".with_map.usdz")
            _inject_into_usdz(usdz_path, out_path, shifted)

    print(f"wrote {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--usdz", required=True, type=Path, help="path to the USDZ to modify")
    ap.add_argument("--map-data", required=True, type=Path,
                    help="path to the MADS parquet directory (output of simple_folder_to_map_data.py)")
    ap.add_argument("--in-place", action="store_true",
                    help="overwrite the input USDZ in place (default: write <name>.with_map.usdz)")
    args = ap.parse_args()
    bundle(args.usdz, args.map_data, args.in_place)


if __name__ == "__main__":
    main()
