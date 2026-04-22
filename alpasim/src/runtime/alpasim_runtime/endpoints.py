# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""gRPC 服务 stub 的集中注册表及端点辅助工具。

本模块提供所有 gRPC 服务 stub 类型的统一映射，并提供从网络配置中
获取服务端点（stub 类型 + 地址列表）的辅助函数。
"""

from typing import Type

from alpasim_grpc.v0.controller_pb2_grpc import VDCServiceStub
from alpasim_grpc.v0.egodriver_pb2_grpc import EgodriverServiceStub
from alpasim_grpc.v0.physics_pb2_grpc import PhysicsServiceStub
from alpasim_grpc.v0.sensorsim_pb2_grpc import SensorsimServiceStub
from alpasim_grpc.v0.traffic_pb2_grpc import TrafficServiceStub
from alpasim_runtime.config import NetworkSimulatorConfig

# 服务名称到对应 gRPC stub 类的集中映射表。
# 键名与 NetworkSimulatorConfig 中的属性名一一对应。
SERVICE_STUBS: dict[str, Type] = {
    "driver": EgodriverServiceStub,       # 驾驶员（策略执行）服务 stub
    "sensorsim": SensorsimServiceStub,    # 传感器仿真服务 stub
    "physics": PhysicsServiceStub,        # 物理仿真服务 stub
    "trafficsim": TrafficServiceStub,     # 交通仿真服务 stub
    "controller": VDCServiceStub,         # 车辆控制器服务 stub
}


def get_service_endpoints(
    network_config: NetworkSimulatorConfig,
    services: list[str] | None = None,
) -> dict[str, tuple[Type, list[str]]]:
    """从网络配置中获取服务 stub 类型及其对应地址列表。

    参数：
        network_config: 包含各服务地址的网络配置对象。
        services: 可选的服务名称列表，指定需要包含的服务；
                  若为 None，则返回所有已知服务的端点信息。

    返回：
        字典，格式为 {服务名称: (stub 类, 地址列表)}。
    """
    # 未指定服务列表时，默认返回全部已知服务
    if services is None:
        services = list(SERVICE_STUBS.keys())

    # 从网络配置中读取对应服务的地址列表，与 stub 类型配对返回
    return {
        name: (SERVICE_STUBS[name], getattr(network_config, name).addresses)
        for name in services
    }
