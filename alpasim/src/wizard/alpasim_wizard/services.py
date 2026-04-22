# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""用于组织和构建服务定义的服务管理器。"""

from __future__ import annotations

import itertools
import logging
import os
import socket
from dataclasses import dataclass, field
from typing import Any, Iterator, List, Literal, Optional

from .context import WizardContext
from .schema import ServiceConfig

logger = logging.getLogger(__name__)


@dataclass
class Address:
    host: str
    port: int

    def __repr__(self) -> str:
        """
        功能: 返回便于调试的对象字符串表示。
        
        输入:
            无。
        输出:
            返回类型为 `str` 的处理结果。
        """
        return f"{self.host}:{self.port}"

    def is_open(self) -> bool:
        """
        功能: 尝试对当前 `host:port` 建立 TCP 连接，用于判断服务端口是否已经可访问。
        
        输入:
            无。
        输出:
            返回类型为 `bool` 的处理结果。
        """
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex((self.host, self.port)) == 0


@dataclass
class VolumeMount:
    host: str
    container: str

    @staticmethod
    def from_str(string: str) -> VolumeMount:
        """
        功能: 解析形如 `host:container` 的挂载字符串，并构造 `VolumeMount` 对象供部署配置复用。
        
        输入:
            string: 类型为 `str` 的输入参数。
        输出:
            返回类型为 `VolumeMount` 的处理结果。
        """
        try:
            host, container = string.split(":")
        except ValueError as e:
            raise ValueError(f"Failed to convert {string=} to VolumeMount") from e
        return VolumeMount(host, container)

    def to_str(self) -> str:
        """
        功能: 将挂载配置重新编码为 `host:container` 字符串，便于写回 docker/slurm 配置。
        
        输入:
            无。
        输出:
            返回类型为 `str` 的处理结果。
        """
        return f"{self.host}:{self.container}"

    def host_exists(self) -> bool:
        """
        功能: 检查宿主机挂载路径是否存在，用于部署前校验 volume 配置的有效性。
        
        输入:
            无。
        输出:
            返回类型为 `bool` 的处理结果。
        """
        return os.path.exists(self.host)


@dataclass
class ContainerDefinition:
    """
    统一的容器定义，同时支持单个或多个服务实例。
    """

    @dataclass
    class ServiceInstance:
        """表示容器内的单个服务实例。"""

        replica_idx: int
        command: str
        address: Optional[Address]
        parent_container_definition: Optional[ContainerDefinition] = field(default=None)

        @property
        def port(self) -> Optional[int]:
            """若地址存在则返回端口，否则返回 `None`。"""
            return self.address.port if self.address is not None else None

        @property
        def service_config(self) -> ServiceConfig:
            """从父容器定义中获取服务配置。"""
            if self.parent_container_definition is None:
                raise ValueError("Parent container definition is not set")
            return self.parent_container_definition.service_config

    uuid: str  # Format: {container_name == service_name}-{container_idx}
    name: str  # Name of the service
    service_config: ServiceConfig
    service_instances: list[ServiceInstance]
    gpu: Optional[int]
    context: WizardContext
    workdir: Optional[str]
    environments: list[str]
    volumes: list[VolumeMount]

    @property
    def command(self) -> str:
        """返回容器的启动命令字符串。"""
        if not self.service_instances:
            return ""
        if len(self.service_instances) == 1:
            return self.service_instances[0].command
        else:
            # 生成一个能收集退出码并向外传播失败状态的命令脚本
            # 每条命令都在后台运行；脚本会记录 PID、逐个 wait，
            # 只要任一命令失败，就以非零状态码退出
            commands = [inst.command for inst in self.service_instances]
            pid_vars = []

            # 构造 shell 脚本：
            # - 每条命令单独占一行，并以 `&` 结尾
            # - 下一行记录对应 PID
            # - 在 TERM/INT 时统一清理所有子进程
            # - 通过 wait 循环收集退出码
            script_lines = []
            for i, cmd in enumerate(commands):
                pid_var = f"PID{i}"
                pid_vars.append(pid_var)
                script_lines.append(f"{cmd} &")
                script_lines.append(f"{pid_var}=\\$!")
                script_lines.append("")

            # 添加 trap，在退出信号到来时清理所有进程
            pid_list = " ".join(f'"\\${pid}"' for pid in pid_vars)
            script_lines.append(f"trap 'kill {pid_list} 2>/dev/null' TERM INT")
            script_lines.append("")

            # 添加 wait 循环以收集退出状态
            script_lines.append("EXIT_CODE=0")
            pid_list_wait = " ".join(f'"\\${pid}"' for pid in pid_vars)
            script_lines.append(f"for pid in {pid_list_wait}; do")
            script_lines.append('    wait "\\$pid" || EXIT_CODE=\\$?')
            script_lines.append("done")
            script_lines.append('exit "\\$EXIT_CODE"')

            return "\n".join(script_lines)

    def get_all_addresses(self) -> list[Address]:
        """获取该容器中所有服务实例的地址。"""
        return [
            inst.address for inst in self.service_instances if inst.address is not None
        ]

    @staticmethod
    def create(
        name: str,
        service_instances: list[ServiceInstance],
        gpu: Optional[int],
        service_config: ServiceConfig,
        context: WizardContext,
    ) -> ContainerDefinition:
        """根据一个或多个服务实例创建容器定义。

        参数:
            name: 服务名称。
            service_instances: 要在该容器中运行的服务实例列表。
            gpu: 分配给该容器的 GPU 编号。
            service_config: 这些服务实例共享的 `ServiceConfig`。
            context: 携带运行配置的 `WizardContext`。

        返回:
            绑定好服务实例的 `ContainerDefinition`。
        """
        if not service_instances:
            raise ValueError("Must provide at least one service instance")

        # 注意：同一容器中的所有服务实例共享同一个 ServiceConfig、卷和环境变量
        first_instance = service_instances[0]

        workdir = getattr(service_config, "workdir", None)
        environments = list(service_config.environments)
        volumes: list[VolumeMount] = []
        for volume_str in service_config.volumes:
            volumes.append(VolumeMount.from_str(volume_str))

        if getattr(context.cfg.wizard, "validate_mount_points", False):
            for volume in volumes:
                if not volume.host_exists():
                    raise FileNotFoundError(
                        f"Mount point does not exist: {volume.host}"
                    )

        # 根据首个服务实例生成容器 UUID
        container_idx = (
            first_instance.replica_idx // service_config.replicas_per_container
        )
        uuid = f"{name}-{container_idx}"

        container_definition = ContainerDefinition(
            name=name,
            uuid=uuid,
            service_instances=service_instances,
            gpu=gpu,
            service_config=service_config,
            context=context,
            workdir=workdir,
            environments=environments,
            volumes=volumes,
        )
        for instance in service_instances:
            instance.parent_container_definition = container_definition
        return container_definition

    @staticmethod
    def _build_command(
        service_config: ServiceConfig,
        port: Optional[int],
        context: WizardContext,
        service_name: str,
    ) -> str:
        # 基于模板命令做占位符替换
        """
        功能: 根据服务模板、端口和运行上下文填充占位符，生成最终可执行的服务启动命令字符串。
        
        输入:
            service_config: 类型为 `ServiceConfig` 的输入参数。
            port: 类型为 `Optional[int]` 的输入参数。
            context: 类型为 `WizardContext` 的输入参数。
            service_name: 类型为 `str` 的输入参数。
        输出:
            返回类型为 `str` 的处理结果。
        """
        command = " ".join(service_config.command)

        assert (
            "{port}" not in command or port is not None
        ), f"Port is required for {service_name}"
        # 应用所有变量替换
        command = command.replace("{port}", str(port))
        command = command.replace("{sceneset}", context.sceneset_path or "None")

        # 替换 runtime 配置文件名
        runtime_config_name = f"generated-user-config-{int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))}.yaml"
        command = command.replace("{runtime_config_name}", runtime_config_name)

        return command

    @staticmethod
    def _build_address(
        port: Optional[int],
        uuid: str,
        use_address_string: Literal["localhost", "0.0.0.0", "uuid"],
    ) -> Optional[Address]:
        """构造容器地址。

        参数:
            use_address_string: 指定地址主机部分的生成方式。

        返回:
            容器地址对象。
        """
        if port is None:
            return None

        if use_address_string == "localhost":
            return Address(host="localhost", port=port)
        elif use_address_string == "0.0.0.0":
            return Address(host="0.0.0.0", port=port)
        elif use_address_string == "uuid":
            return Address(host=uuid, port=port)
        else:
            raise ValueError(f"Invalid address string: {use_address_string}")


@dataclass
class ContainerSet:
    """部署策略使用的容器组织结果。"""

    sim: list[ContainerDefinition] = field(default_factory=list)
    runtime: list[ContainerDefinition] = field(default_factory=list)


def create_gpu_assigner(gpu_ids: Optional[List[int]]) -> Iterator[Optional[int]]:
    """创建一个用于分配 GPU 的迭代器。"""

    def gpu_assigner() -> Iterator[Optional[int]]:
        """
        功能: 根据服务副本数量和可用 GPU 列表生成 GPU 分配迭代器，供容器定义按顺序领取 GPU 编号。
        
        输入:
            无。
        输出:
            返回类型为 `Iterator[Optional[int]]` 的处理结果。
        """
        if gpu_ids is None:
            yield from itertools.repeat(None)
        else:
            yield from itertools.cycle(gpu_ids)

    return gpu_assigner()


def build_container_set(
    context: WizardContext, use_address_string: Literal["localhost", "0.0.0.0", "uuid"]
) -> ContainerSet:
    """Build container set from configuration.

    Args:
        context: WizardContext containing configuration and state

    Returns:
        ContainerSet populated with containers for all configured services
    """
    cfg = context.cfg
    num_gpus = context.get_num_gpus()

    # Overwrite from config
    use_address_string = (
        "localhost"
        if context.cfg.wizard.debug_flags.use_localhost
        else use_address_string
    )

    def build_service_containers(
        service_name: str,
        service_config: ServiceConfig,
        runtime_cfg: Optional[Any] = None,
    ) -> List[ContainerDefinition]:
        """Build containers for a single service."""

        # Skip if not in services_to_run
        if service_name not in context.all_services_to_run:
            return []

        # Check if service should be skipped (skip: true in runtime config)
        if runtime_cfg:
            endpoints = getattr(runtime_cfg, "endpoints", {})
            service_endpoint = endpoints.get(service_name, {})
            if service_endpoint.get("skip", False):
                logger.debug(f"Skipping service {service_name} (marked as skip)")
                return []

        # Validate replicas_per_container
        replicas_per_container = service_config.replicas_per_container
        if replicas_per_container < 1:
            raise ValueError(
                f"replicas_per_container must be >= 1, got {replicas_per_container}"
            )

        # Validate GPU configuration
        if (
            service_config.gpus is not None
            and len(service_config.gpus) > 0
            and num_gpus > 0
            and not all(gpu_id < num_gpus for gpu_id in service_config.gpus)
        ):
            raise RuntimeError(
                f"Service {service_name} requested GPUs {service_config.gpus} "
                f"but only 0 .. {num_gpus - 1} are available."
            )

        # Determine number of containers
        # If no GPUs specified, create a single container
        # Otherwise, create one container per GPU
        if service_config.gpus is None or len(service_config.gpus) == 0:
            num_containers = 1
            gpu_assigner = create_gpu_assigner(None)  # No GPUs
        else:
            num_containers = len(service_config.gpus)
            gpu_assigner = create_gpu_assigner(service_config.gpus)

        containers: List[ContainerDefinition] = []
        replica_idx = 0

        for container_idx in range(num_containers):
            # Build service instances for this container
            service_instances = []
            gpu = next(gpu_assigner)
            uuid = service_name + "-" + str(container_idx)

            for _ in range(replicas_per_container):
                port = next(context.port_assigner)

                # Build command for this service instance
                command = ContainerDefinition._build_command(
                    service_config, port, context, service_name
                )

                # Build addresses for all service instances using the container UUID
                address = ContainerDefinition._build_address(
                    port, uuid, use_address_string
                )

                # Create service instance
                service_instance = ContainerDefinition.ServiceInstance(
                    replica_idx=replica_idx,
                    command=command,
                    address=address,
                )

                service_instances.append(service_instance)
                replica_idx += 1

            # Create container with service instances
            containers.append(
                ContainerDefinition.create(
                    name=service_name,
                    service_instances=service_instances,
                    gpu=gpu,
                    service_config=service_config,
                    context=context,
                )
            )

        return containers

    # Build containers for each service type
    sim_containers = []
    runtime_containers = []

    # Simulation services
    for name in cfg.wizard.run_sim_services or []:
        if name == "runtime":
            # Runtime handled separately
            runtime_config = cfg.services.runtime
            command = ContainerDefinition._build_command(
                runtime_config, None, context, "runtime"
            )
            runtime_instance = ContainerDefinition.ServiceInstance(
                replica_idx=0,
                command=command,
                address=None,  # Unused for runtime
            )
            runtime_containers = [
                ContainerDefinition.create(
                    name="runtime",
                    service_instances=[runtime_instance],
                    service_config=cfg.services.runtime,
                    gpu=None,
                    context=context,
                )
            ]
        else:
            if config := getattr(cfg.services, name, None):
                sim_containers.extend(
                    build_service_containers(name, config, cfg.runtime)
                )

    logger.info("Built %d simulation containers", len(sim_containers))

    return ContainerSet(
        sim=sim_containers,
        runtime=runtime_containers,
    )
