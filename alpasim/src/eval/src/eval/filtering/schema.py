# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

"""
轨迹过滤配置模式定义模块。

本模块定义用于过滤评估轨迹的数据类，
支持基于指标条件移除整条轨迹或截断特定时间步之后的数据。
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class MetricFilter:
    """单条指标过滤规则配置，用于定义"优质"轨迹的判断条件。

    属性：
        column: 待过滤的指标列名。
        operator: 比较运算符，取值范围：>, <, >=, <=, ==, !=。
        value: 用于比较的阈值。
    """

    column: str
    operator: str  # 支持的运算符：>, <, >=, <=, ==, !=
    value: float


@dataclass
class TrajectoryFilterConfig:
    """轨迹过滤的总配置类。

    属性：
        remove_trajectories_with_event: 若轨迹中发生指定事件，则整条轨迹从评估中移除。
        remove_timesteps_after_event: 若某时间步满足指定条件，则移除该时间步之后的所有数据。
    """

    remove_trajectories_with_event: List[MetricFilter] = field(default_factory=list)
    remove_timesteps_after_event: List[MetricFilter] = field(default_factory=list)
