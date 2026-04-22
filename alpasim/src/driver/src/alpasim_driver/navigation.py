# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

"""根据路由几何形状确定驾驶指令的导航工具函数。"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from alpasim_grpc.v0.common_pb2 import Vec3
from alpasim_grpc.v0.egodriver_pb2 import Route

from .models.base import DriveCommand

logger = logging.getLogger(__name__)


def determine_command_from_route(
    route: Route,
    command_distance_threshold: float = 2.0,
    min_lookahead_distance: float = 5.0,
) -> DriveCommand:
    """根据路由几何形状确定语义驾驶指令。

    分析车身坐标系下的路由路径点，判断车辆应左转、直行还是右转。

    参数：
        route: 包含车身坐标系下路径点的路由对象。
        command_distance_threshold: 判断转向指令的横向距离阈值（米）。
            路径点横向偏移超过此阈值则触发 LEFT/RIGHT 指令。
        min_lookahead_distance: 用于推导指令的路径点最小前视距离（米）。

    返回：
        语义驾驶指令（LEFT、STRAIGHT、RIGHT 或 UNKNOWN）。
    """
    # 路由中没有路径点时，返回未知指令
    if len(route.waypoints) < 1:
        return DriveCommand.UNKNOWN

    # 找到第一个距离至少为 min_lookahead_distance 的路径点作为目标
    target_waypoint: Optional["Vec3"] = None
    for wp in route.waypoints:
        distance = np.hypot(wp.x, wp.y)
        if distance >= min_lookahead_distance:
            target_waypoint = wp
            break

    # 若所有路径点均在最小前视距离以内，则默认直行
    if target_waypoint is None:
        return DriveCommand.STRAIGHT

    # 在车身坐标系中，Y 轴正方向为左
    dy_rig = target_waypoint.y

    # 根据横向偏移量与阈值的关系确定转向指令
    if dy_rig > command_distance_threshold:
        command = DriveCommand.LEFT
    elif dy_rig < -command_distance_threshold:
        command = DriveCommand.RIGHT
    else:
        command = DriveCommand.STRAIGHT

    logger.debug(
        "Command: %s (lateral displacement: %.2fm at distance: %.2fm)",
        command.name,
        dy_rig,
        np.hypot(target_waypoint.x, target_waypoint.y),
    )

    return command
