# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""
Alpasim controller 包，对外暴露车辆动力学与 MPC 控制相关能力。

该包主要提供：
- `System`：封装仿真主循环与可插拔 MPC 控制器的系统对象
- `VehicleModel`：平面动态自行车模型
- `MPCController`：MPC 控制器抽象接口
- `LinearMPC`：基于 OSQP 的线性 MPC
- `NonlinearMPC`：基于 do_mpc/CasADi 的非线性 MPC
- `MPCGains`：MPC 代价函数权重配置

示例：
    from alpasim_controller import create_system, System, LinearMPC, MPCGains, MPCImplementation

    # 使用工厂函数创建系统（大多数场景推荐）
    system = create_system(log_file, initial_state, mpc_implementation=MPCImplementation.LINEAR)

    # 也可以显式注入控制器并自定义权重
    gains = MPCGains(heading_weight=2.0)
    controller = LinearMPC(gains=gains)
    system = System(log_file, initial_state, controller)
"""

from alpasim_controller.mpc_controller import (
    ControllerInput,
    ControllerOutput,
    MPCController,
    MPCGains,
    MPCImplementation,
)
from alpasim_controller.mpc_impl import LinearMPC, NonlinearMPC
from alpasim_controller.system import System, create_system
from alpasim_controller.vehicle_model import VehicleModel

__all__ = [
    "System",
    "VehicleModel",
    "create_system",
    "MPCController",
    "MPCGains",
    "MPCImplementation",
    "ControllerInput",
    "ControllerOutput",
    "LinearMPC",
    "NonlinearMPC",
]
