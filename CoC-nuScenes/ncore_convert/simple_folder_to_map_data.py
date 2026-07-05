"""simple-folder vector_map.json → MADS-style map_data parquet directory.

Produces the parquet schema consumed by trajdata's `populate_vector_map`
(see trajdata/dataset_specific/mads/mads_utils.py). The output directory
can be zipped into a USDZ artifact under either `clipgt/` or `map_data/`
so alpasim's `UsdzArtifact.map` will load it.

Schema reproduced (one row per primitive, per clip):

  clip.parquet
    key.clip_id : str                                 (one row)
  lane.parquet
    key.clip_id, key.map_id : str
    Lane.left_rail.x  : list[float]                   (per-row polyline)
    Lane.left_rail.y  : list[float]
    Lane.left_rail.z  : list[float]
    Lane.right_rail.x/.y/.z : list[float]
  association.parquet
    key.clip_id, key.kind : str  (PREVIOUS_LANE | NEXT_LANE | LEFT_LANE | RIGHT_LANE)
    Association.subjects : str                        (single source lane id)
    Association.objects  : list[str]                  (target lane ids)
  road_boundary.parquet
    key.clip_id, key.map_id : str
    RoadBoundary.location.x/.y/.z : list[float]
  traffic_sign.parquet
    key.clip_id, key.map_id : str
    TrafficSign.center.x/.y/.z : float                (scalar per row)
    TrafficSign.category : str
  wait_line.parquet
    key.clip_id, key.map_id : str  (formatted "{wait_line_id}-{lane_id}")
    WaitLine.location.x/.y/.z : list[float]

Coordinates stay in nuScenes world meters; downstream
`bundle_map_into_usdz.py` applies the USDZ `world_to_nre` translation.

Usage:
    python simple_folder_to_map_data.py \\
        --vector-map out_simple/scene-0061/vector_map.json \\
        --clip-id scene-0061 \\
        --out out_v4/scene-0061_map_data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_LANE_WIDTH_M = 3.5  # US/SG urban lane width approximation
DEFAULT_CONNECTOR_WIDTH_M = 3.0  # junction connectors are usually narrower
GROUND_Z_M = 0.0  # nuScenes maps are 2D; bake a constant ground z


def _offset_polyline(centerline_xy: np.ndarray, half_width: float, side: int) -> np.ndarray:
    """Offset a 2D centerline by ±half_width along the local left-normal.

    side = +1 for left rail, -1 for right rail.
    Tangent at point i uses the i→i+1 vector (last point reuses previous tangent).
    """
    n = centerline_xy.shape[0]
    if n < 2:
        # degenerate — return centerline as-is
        return centerline_xy.copy()
    tangents = np.zeros_like(centerline_xy)
    tangents[:-1] = centerline_xy[1:] - centerline_xy[:-1]
    tangents[-1] = tangents[-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    norms = np.where(norms < 1e-9, 1.0, norms)
    unit = tangents / norms
    # left normal: rotate tangent by +90° (-y, x) → (-uy, ux)
    left = np.stack([-unit[:, 1], unit[:, 0]], axis=1)
    return centerline_xy + side * half_width * left


def _lane_rails(lane, half_width_lane, half_width_connector):
    """Return (left_polyline, right_polyline) as Nx3 float arrays (z=GROUND_Z_M)."""
    center_xy = np.asarray(lane["centerline_xy"], dtype=np.float64)  # (N, 2)
    half = half_width_connector if lane.get("kind") == "lane_connector" else half_width_lane
    left_xy = _offset_polyline(center_xy, half, +1)
    right_xy = _offset_polyline(center_xy, half, -1)
    z = np.full((center_xy.shape[0], 1), GROUND_Z_M, dtype=np.float64)
    return np.hstack([left_xy, z]), np.hstack([right_xy, z])


def _build_lane_df(clip_id, lanes, half_width_lane, half_width_connector):
    rows = []
    for ln in lanes:
        left_xyz, right_xyz = _lane_rails(ln, half_width_lane, half_width_connector)
        rows.append({
            "key.clip_id": clip_id,
            "key.map_id": ln["id"],
            "Lane.left_rail.x": left_xyz[:, 0].tolist(),
            "Lane.left_rail.y": left_xyz[:, 1].tolist(),
            "Lane.left_rail.z": left_xyz[:, 2].tolist(),
            "Lane.right_rail.x": right_xyz[:, 0].tolist(),
            "Lane.right_rail.y": right_xyz[:, 1].tolist(),
            "Lane.right_rail.z": right_xyz[:, 2].tolist(),
        })
    return pd.DataFrame(rows)


def _build_association_df(clip_id, lanes):
    """One row per (subject lane, association kind) carrying a list of object lanes."""
    rows = []
    for ln in lanes:
        if ln["next"]:
            rows.append({
                "key.clip_id": clip_id,
                "key.kind": "NEXT_LANE",
                "Association.subjects": ln["id"],
                "Association.objects": list(ln["next"]),
            })
        if ln["prev"]:
            rows.append({
                "key.clip_id": clip_id,
                "key.kind": "PREVIOUS_LANE",
                "Association.subjects": ln["id"],
                "Association.objects": list(ln["prev"]),
            })
    # nuScenes doesn't expose adjacent left/right lanes directly — leave empty
    return pd.DataFrame(rows, columns=[
        "key.clip_id", "key.kind", "Association.subjects", "Association.objects",
    ])


def _build_road_boundary_df(clip_id, road_dividers):
    rows = []
    for rd in road_dividers:
        xy = np.asarray(rd["polyline_xy"], dtype=np.float64)
        if xy.shape[0] < 2:
            continue
        z = np.full(xy.shape[0], GROUND_Z_M)
        rows.append({
            "key.clip_id": clip_id,
            "key.map_id": rd["id"],
            "RoadBoundary.location.x": xy[:, 0].tolist(),
            "RoadBoundary.location.y": xy[:, 1].tolist(),
            "RoadBoundary.location.z": z.tolist(),
        })
    return pd.DataFrame(rows, columns=[
        "key.clip_id", "key.map_id",
        "RoadBoundary.location.x", "RoadBoundary.location.y", "RoadBoundary.location.z",
    ])


def _build_traffic_sign_df(clip_id):
    """nuScenes mini has no extracted traffic-sign coords here — emit empty schema."""
    return pd.DataFrame(columns=[
        "key.clip_id", "key.map_id",
        "TrafficSign.center.x", "TrafficSign.center.y", "TrafficSign.center.z",
        "TrafficSign.category",
    ])


def _build_wait_line_df(clip_id):
    """No wait-line export from nuScenes for now — emit empty schema."""
    return pd.DataFrame(columns=[
        "key.clip_id", "key.map_id",
        "WaitLine.location.x", "WaitLine.location.y", "WaitLine.location.z",
    ])


def convert(vector_map_path: Path, clip_id: str, out_dir: Path,
            lane_width_m: float, connector_width_m: float) -> None:
    vmap = json.loads(vector_map_path.read_text())
    lanes = vmap["lanes"]
    road_dividers = vmap["road_dividers"]

    out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{"key.clip_id": clip_id}]).to_parquet(out_dir / "clip.parquet", index=False)

    lane_df = _build_lane_df(clip_id, lanes, lane_width_m / 2, connector_width_m / 2)
    lane_df.to_parquet(out_dir / "lane.parquet", index=False)

    assoc_df = _build_association_df(clip_id, lanes)
    assoc_df.to_parquet(out_dir / "association.parquet", index=False)

    road_df = _build_road_boundary_df(clip_id, road_dividers)
    road_df.to_parquet(out_dir / "road_boundary.parquet", index=False)

    _build_traffic_sign_df(clip_id).to_parquet(out_dir / "traffic_sign.parquet", index=False)
    _build_wait_line_df(clip_id).to_parquet(out_dir / "wait_line.parquet", index=False)

    print(f"wrote {out_dir}/")
    print(f"  clip.parquet           : 1 row (clip_id={clip_id})")
    print(f"  lane.parquet           : {len(lane_df)} lanes")
    print(f"  association.parquet    : {len(assoc_df)} associations")
    print(f"  road_boundary.parquet  : {len(road_df)} road edges")
    print(f"  traffic_sign.parquet   : 0 rows (not extracted)")
    print(f"  wait_line.parquet      : 0 rows (not extracted)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vector-map", required=True, type=Path,
                    help="path to vector_map.json emitted by nuscenes_to_simple_folder.py")
    ap.add_argument("--clip-id", required=True, type=str,
                    help="clip id (typically the sequence/scene id, e.g. scene-0061)")
    ap.add_argument("--out", required=True, type=Path,
                    help="output directory for the parquet files")
    ap.add_argument("--lane-width-m", type=float, default=DEFAULT_LANE_WIDTH_M)
    ap.add_argument("--connector-width-m", type=float, default=DEFAULT_CONNECTOR_WIDTH_M)
    args = ap.parse_args()

    convert(args.vector_map, args.clip_id, args.out, args.lane_width_m, args.connector_width_m)


if __name__ == "__main__":
    main()
