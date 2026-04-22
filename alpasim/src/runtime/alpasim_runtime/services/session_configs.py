# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""按服务划分的强类型 session 配置模型。

凡是需要会话级专属参数的服务，都在这里定义对应的不可变 dataclass，
用来替代过去挂在 `SessionInfo.additional_args` 里的无类型字典。
"""

from dataclasses import dataclass

from alpasim_grpc.v0.sensorsim_pb2 import AvailableCamerasReturn
from alpasim_utils.geometry import Trajectory
from alpasim_utils.scenario import AABB, TrafficObjects


@dataclass(frozen=True)
class DriverSessionConfig:
    """driver 服务初始化 session 时使用的强类型配置。"""

    sensorsim_cameras: list[AvailableCamerasReturn.AvailableCamera]
    scene_id: str | None = None


@dataclass(frozen=True)
class TrafficSessionConfig:
    """traffic 服务初始化 session 时使用的强类型配置。"""

    traffic_objs: TrafficObjects
    scene_id: str
    ego_aabb: AABB
    gt_ego_aabb_trajectory: Trajectory
    start_timestamp_us: int
