# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""
模型预测控制（MPC）控制器接口与共享数据类。

本模块定义了MPC控制器的抽象接口，允许在运行时选择不同的实现
（线性MPC、非线性MPC）。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from alpasim_utils.geometry import Trajectory


class MPCImplementation(StrEnum):
    """可用的MPC实现。

    使用 StrEnum 以支持 argparse choices 和字符串比较。
    """

    LINEAR = "linear"
    NONLINEAR = "nonlinear"


@dataclass
class MPCGains:
    """MPC代价函数权重 - 所有控制器类型共享。

    属性:
        long_position_weight: 纵向位置误差惩罚权重。
        lat_position_weight: 横向位置误差惩罚权重。
        heading_weight: 航向误差惩罚权重。
        acceleration_weight: 加速度状态惩罚权重。
        rel_front_steering_angle_weight: 转向指令变化的正则化权重。
        rel_acceleration_weight: 加速度指令变化的正则化权重。
        idx_start_penalty: 跟踪代价在此预测步索引之前被忽略。
    """

    long_position_weight: float = 2.0
    lat_position_weight: float = 1.0
    heading_weight: float = 1.0
    acceleration_weight: float = 0.1
    rel_front_steering_angle_weight: float = 5.0
    rel_acceleration_weight: float = 1.0
    idx_start_penalty: int = 10


@dataclass
class ControllerInput:
    """MPC控制器的输入。

    属性:
        state: 当前车辆状态向量 (8,)，包含:
            [x, y, yaw, vx, vy, yaw_rate, steering, accel]
        reference_trajectory: 待跟踪的参考轨迹（rig坐标系下）。
        timestamp_us: 当前时间戳（微秒）。
    """

    state: np.ndarray
    reference_trajectory: Trajectory
    timestamp_us: int


@dataclass
class ControllerOutput:
    """MPC控制器的输出。

    属性:
        control: 最优控制指令 [转向指令, 加速度指令]。
        solve_time_ms: 求解器耗时（毫秒）。
        status: 求解器状态字符串（"solved"、"max_iter" 等）。
    """

    control: np.ndarray
    solve_time_ms: float
    status: str


class MPCController(ABC):
    """MPC控制器的抽象接口。

    实现:
        - LinearMPC: 使用 OSQP 二次规划求解器和线性化动力学。
        - NonlinearMPC: 使用 do_mpc/CasADi 和完整非线性动力学。
    """

    DT_MPC: float = 0.1  # MPC 时间步长（秒）
    N_HORIZON: int = 20  # 预测时域长度

    @abstractmethod
    def compute_control(self, input: ControllerInput) -> ControllerOutput:
        """根据当前状态和参考轨迹计算最优控制。

        参数:
            input: 当前状态、参考轨迹和时间戳。

        返回:
            最优控制指令和求解器元数据。
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """控制器名称，用于日志记录和标识。"""
        ...
