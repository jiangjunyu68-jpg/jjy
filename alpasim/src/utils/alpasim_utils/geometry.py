# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""几何基础类型及其 gRPC 转换工具。

本模块把工程里常用的空间类型与 protobuf 互转逻辑集中到一起。
核心类型 `Pose`、`Polyline`、`Trajectory` 直接复用 `utils_rs` Rust 扩展导出
的实现，Python 侧主要负责协议对象与 numpy 数据之间的桥接。

模块内部四元数遵循 scipy 使用的 `(x, y, z, w)` 语义约定。
"""

from __future__ import annotations

from typing import NamedTuple

try:
    import csaps
except ImportError:
    csaps = None

import numpy as np
from alpasim_grpc.v0 import common_pb2 as grpc_types
from alpasim_grpc.v0 import egodriver_pb2 as ego_grpc

# 直接重导出 Rust 扩展中的空间类型，避免再包一层 Python 封装。
from utils_rs import DynamicTrajectory, Polyline, Pose, Trajectory

__all__ = [
    # Pose
    "Pose",
    "pose_to_grpc",
    "pose_from_grpc",
    "pose_to_grpc_at_time",
    # Polyline
    "Polyline",
    "ProjectionResult",
    "polyline_from_grpc",
    "polyline_to_grpc_route",
    # Trajectory
    "Trajectory",
    "trajectory_from_grpc",
    "trajectory_to_grpc",
    "trajectory_velocities_cubic",
    "trajectory_accelerations_cubic",
    "trajectory_yaw_rates_cubic",
    # DynamicTrajectory
    "DynamicTrajectory",
    "dynamic_state_to_array",
    "dynamic_states_to_array",
    "array_to_dynamic_states",
]


# =============================================================================
# Pose
# =============================================================================


def pose_to_grpc(pose: Pose) -> grpc_types.Pose:
    """把 `Pose` 对象序列化为 gRPC `Pose` 消息。"""
    pos, quat = pose.to_proto()
    return grpc_types.Pose(
        vec=grpc_types.Vec3(x=pos[0], y=pos[1], z=pos[2]),
        quat=grpc_types.Quat(w=quat[0], x=quat[1], y=quat[2], z=quat[3]),
    )


def pose_from_grpc(grpc_pose: grpc_types.Pose) -> Pose:
    """从 gRPC `Pose` 消息重建 `Pose` 对象。"""
    q = grpc_pose.quat
    v = grpc_pose.vec
    quat_wxyz = np.array([q.w, q.x, q.y, q.z], dtype=np.float32)
    return Pose.from_proto(
        np.array([v.x, v.y, v.z], dtype=np.float32),
        quat_wxyz,
    )


def pose_to_grpc_at_time(pose: Pose, timestamp_us: int) -> grpc_types.PoseAtTime:
    """把位姿和时间戳打包成 gRPC `PoseAtTime` 消息。"""
    return grpc_types.PoseAtTime(
        pose=pose_to_grpc(pose),
        timestamp_us=timestamp_us,
    )


# =============================================================================
# Polyline
# =============================================================================


class ProjectionResult(NamedTuple):
    """保存点投影到折线后的结果，包括投影点、段索引和累计距离。"""

    point: np.ndarray
    segment_idx: int
    distance_along: float


def polyline_from_grpc(grpc_route: ego_grpc.Route) -> Polyline:
    """从 gRPC 路线消息构造 `Polyline`。"""
    waypoints = [[wp.x, wp.y, wp.z] for wp in grpc_route.waypoints]

    if not waypoints:
        return Polyline.create_empty(dimension=3)

    return Polyline(points=np.array(waypoints, dtype=float))


def polyline_to_grpc_route(polyline: Polyline, timestamp_us: int) -> ego_grpc.Route:
    """把三维 `Polyline` 转为 gRPC 路线消息。

    Raises:
        ValueError: 当折线不是三维点序列时抛出。
    """
    if polyline.dimension != 3:
        raise ValueError("polyline_to_grpc_route is only defined for 3D polylines")

    route = ego_grpc.Route(timestamp_us=timestamp_us)
    for wp in polyline.waypoints:
        route.waypoints.append(
            grpc_types.Vec3(x=float(wp[0]), y=float(wp[1]), z=float(wp[2]))
        )
    return route


# =============================================================================
# Trajectory
# =============================================================================


def trajectory_from_grpc(trajectory: grpc_types.Trajectory) -> Trajectory:
    """从 gRPC 轨迹消息重建 `Trajectory`。"""
    if len(trajectory.poses) == 0:
        return Trajectory.create_empty()

    timestamps_us = np.array(
        [p.timestamp_us for p in trajectory.poses], dtype=np.uint64
    )
    poses = [pose_from_grpc(p.pose) for p in trajectory.poses]

    return Trajectory.from_poses(timestamps_us, poses)


def trajectory_to_grpc(trajectory: Trajectory) -> grpc_types.Trajectory:
    """把 `Trajectory` 转成 gRPC 轨迹消息。"""
    timestamps = trajectory.timestamps_us
    poses_at_time = []
    for i, ts in enumerate(timestamps):
        pose = trajectory.get_pose(i)
        poses_at_time.append(
            grpc_types.PoseAtTime(
                timestamp_us=int(ts),
                pose=pose_to_grpc(pose),
            )
        )
    return grpc_types.Trajectory(poses=poses_at_time)


# =============================================================================
# 三次样条导数计算辅助函数（依赖 csaps，Rust 扩展中未实现）
# =============================================================================


def _cubic_spline_approximation(
    arr: np.ndarray,
    timestamps_us: np.ndarray,
    deriv: int = 1,
    smoothing_factor: float | None = None,
) -> np.ndarray:
    """使用三次平滑样条近似计算时间序列导数。

    Args:
        arr: 待求导的数值序列，形状为 `[N, D]` 或 `[N]`。
        timestamps_us: 每个采样点对应的微秒级时间戳。
        deriv: 要计算的导数阶数。
        smoothing_factor: 三次样条平滑系数。
    """
    assert arr.ndim <= 2
    assert arr.shape[0] == timestamps_us.shape[0]
    if csaps is None:
        raise ImportError(
            "csaps is not installed. Please install csaps to use cubic spline approximation."
        )

    if arr.ndim == 1:
        arr = arr[..., None]

    css = csaps.CubicSmoothingSpline(
        timestamps_us / 1e6,
        np.moveaxis(arr, 0, 1),
        normalizedsmooth=True,
        smooth=smoothing_factor,
    )

    return np.moveaxis(css(timestamps_us / 1e6, nu=deriv), 0, 1).squeeze()


def trajectory_velocities_cubic(
    trajectory: Trajectory,
    smoothing_factor: float | None = None,
) -> np.ndarray:
    """使用三次样条对轨迹位置求一阶导，得到速度 `m/s`。"""
    return _cubic_spline_approximation(
        trajectory.positions,
        trajectory.timestamps_us,
        deriv=1,
        smoothing_factor=smoothing_factor,
    )


def trajectory_accelerations_cubic(
    trajectory: Trajectory,
    smoothing_factor: float | None = None,
) -> np.ndarray:
    """使用三次样条对轨迹位置求二阶导，得到加速度 `m/s^2`。"""
    return _cubic_spline_approximation(
        trajectory.positions,
        trajectory.timestamps_us,
        deriv=2,
        smoothing_factor=smoothing_factor,
    )


def trajectory_yaw_rates_cubic(
    trajectory: Trajectory,
    smoothing_factor: float | None = None,
) -> np.ndarray:
    """先展开 yaw 角再求一阶导，得到航向角速度 `rad/s`。"""
    return _cubic_spline_approximation(
        np.unwrap(trajectory.yaws),
        trajectory.timestamps_us,
        deriv=1,
        smoothing_factor=smoothing_factor,
    )


# =============================================================================
# DynamicTrajectory 辅助转换函数
# =============================================================================

_DYNAMIC_STATE_FIELDS = (
    "linear_velocity",
    "angular_velocity",
    "linear_acceleration",
    "angular_acceleration",
)


def dynamic_state_to_array(state: grpc_types.DynamicState) -> np.ndarray:
    """把单个 `DynamicState` protobuf 展平成 `(12,)` 的 `float64` 数组。"""
    row = np.empty(12, dtype=np.float64)
    for i, fname in enumerate(_DYNAMIC_STATE_FIELDS):
        vec = getattr(state, fname)
        row[i * 3 : i * 3 + 3] = (vec.x, vec.y, vec.z)
    return row


def dynamic_states_to_array(states: list[grpc_types.DynamicState]) -> np.ndarray:
    """把一组 `DynamicState` protobuf 展平成 `(N, 12)` 数组。"""
    arr = np.empty((len(states), 12), dtype=np.float64)
    for j, state in enumerate(states):
        for i, fname in enumerate(_DYNAMIC_STATE_FIELDS):
            vec = getattr(state, fname)
            arr[j, i * 3 : i * 3 + 3] = (vec.x, vec.y, vec.z)
    return arr


def array_to_dynamic_states(arr: np.ndarray) -> list[grpc_types.DynamicState]:
    """把 `(N, 12)` 数组还原成 `DynamicState` protobuf 列表。"""
    results: list[grpc_types.DynamicState] = []
    for row in arr:
        results.append(
            grpc_types.DynamicState(
                **{
                    fname: grpc_types.Vec3(
                        x=row[i * 3],
                        y=row[i * 3 + 1],
                        z=row[i * 3 + 2],
                    )
                    for i, fname in enumerate(_DYNAMIC_STATE_FIELDS)
                }
            )
        )
    return results
