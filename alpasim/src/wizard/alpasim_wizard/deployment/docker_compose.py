# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""基于 Docker Compose 的部署策略实现。"""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Any

from alpasim_utils.paths import find_repo_root

from ..context import WizardContext
from ..services import ContainerDefinition, build_container_set
from ..utils import LiteralStr, write_yaml

logger = logging.getLogger(__name__)


class DockerComposeDeployment:
    """负责生成并启动 Docker Compose 部署配置。"""

    def __init__(self, context: WizardContext):
        """保存 wizard 上下文，并预先构造本次运行需要的容器集合。

        Args:
            context: 本次实验的 wizard 上下文，包含配置、输出目录与服务规划信息。
        """
        self.context = context
        self.container_set = build_container_set(context, use_address_string="uuid")

    def generate_docker_compose(self) -> None:
        """生成 `docker-compose.yaml` 文件，但不实际启动服务。"""
        self.docker_compose_filepath = self.generate_docker_compose_yaml(
            self.container_set
        )
        logger.info(
            "Docker Compose configuration generated in %s",
            self.context.cfg.wizard.log_dir,
        )

    def deploy_all_services(self) -> None:
        """调用 `docker compose up` 启动当前 compose 文件中的全部服务。"""
        log_dir = self.context.cfg.wizard.log_dir
        compose_file = Path(log_dir) / self.docker_compose_filepath
        logger.info("Running docker compose: %s", compose_file)

        try:
            subprocess.run(
                ["docker", "compose", "-f", str(compose_file), "up"],
                check=True,
                cwd=log_dir,
            )
            logger.info("Docker Compose deployment completed successfully")
        except subprocess.CalledProcessError as e:
            logger.error(
                "Docker Compose deployment failed with return code: %s", e.returncode
            )
            raise

    def _to_docker_compose_service(
        self, container: ContainerDefinition
    ) -> dict[str, Any]:
        """把内部 `ContainerDefinition` 转成 docker-compose 服务配置。

        Args:
            container: wizard 规划出的单个容器定义。

        Returns:
            可直接写入 docker-compose YAML 的服务配置字典。
        """
        ret: dict[str, Any] = {}
        use_host_network = self.context.cfg.wizard.debug_flags.use_localhost
        if use_host_network:
            # 调试模式下直接复用宿主机网络，便于容器和本机服务互通。
            ret["network_mode"] = "host"
        else:
            ret["networks"] = ["microservices_network"]
        ret["volumes"] = [v.to_str() for v in container.volumes]
        ret["pull_policy"] = "missing"
        ret["image"] = container.service_config.image

        repo_root = str(find_repo_root(__file__))

        if not container.service_config.external_image:
            build_config: dict[str, Any] = {
                "context": repo_root,
                "dockerfile": "Dockerfile",
                "tags": [container.service_config.image],
            }
            if Path.home().joinpath(".netrc").exists():
                build_config["secrets"] = ["netrc"]
            ret["build"] = build_config

        if container.command:
            ret["entrypoint"] = "bash"
            command = container.command
            # 这里的 `$` 既要避开上游 OmegaConf 提前展开，也要满足
            # docker-compose 对 `$` 的转义要求，因此统一转成 `$$`。
            command = command.replace(r"\$", "$$")
            # 容器通常以 root 写挂载目录，这里放宽 umask，避免宿主机后续无权读取输出。
            command = "umask 0000\n" + command
            # 多行命令使用 YAML 字面量块格式，生成的 compose 更直观。
            if "\n" in command:
                command = LiteralStr(command)
            ret["command"] = ["-c", command]
        if container.workdir:
            ret["working_dir"] = container.workdir
        if container.environments:
            ret["environment"] = container.environments

        addresses = container.get_all_addresses()
        if addresses and use_host_network:
            # 只有 host 网络模式才需要显式暴露端口。
            # 默认 bridge 网络下，容器之间通过共享网络内的服务名互访，
            # 不映射端口反而能减少与宿主机其他进程的冲突。
            ports = [f"{addr.port}:{addr.port}" for addr in addresses]
            ret["ports"] = ports

        if container.gpu is not None:
            ret["deploy"] = {
                "resources": {
                    "reservations": {
                        "devices": [
                            {
                                "driver": "nvidia",
                                "capabilities": ["gpu"],
                                "device_ids": [str(container.gpu)],
                            }
                        ]
                    }
                }
            }
        return ret

    def generate_docker_compose_yaml(self, container_set: Any) -> str:
        """按启动顺序生成 `docker-compose.yaml`。

        Args:
            container_set: 包含 sim 服务与 runtime 容器定义的容器集合。

        Returns:
            生成的 `docker-compose.yaml` 文件名。
        """
        # 按执行依赖顺序组织服务，保证 runtime 最后加入配置。
        services = {}

        # 先写入仿真服务；runtime 需要放到最后，便于其连接已启动的依赖服务。
        for c in container_set.sim or []:
            if c.command == "noop":
                # `noop` 容器用于兼容 sensorsim/physics 合并进程，这里不生成独立服务。
                continue
            service = self._to_docker_compose_service(c)
            services[c.uuid] = service

        # runtime 服务最后加入，并补上宿主机 PID/GPU 观测所需权限。
        for c in container_set.runtime or []:
            service = self._to_docker_compose_service(c)
            # runtime 需要读取宿主机进程信息做监控。
            service["pid"] = "host"
            # runtime 需要访问全部 GPU，以便采集资源与遥测指标。
            service["deploy"] = {
                "resources": {
                    "reservations": {
                        "devices": [
                            {
                                "driver": "nvidia",
                                "count": "all",
                                "capabilities": ["gpu"],
                            }
                        ]
                    }
                }
            }
            services[c.uuid] = service

        # 组装最终 compose 结构；Python 3.7+ 字典保序，因此 services 顺序可保留。
        compose: dict[str, Any] = {
            "networks": {"microservices_network": {"driver": "bridge"}},
            "services": services,  # Services maintain insertion order in Python 3.7+
        }
        if Path.home().joinpath(".netrc").exists():
            compose["secrets"] = {"netrc": {"file": "${HOME}/.netrc"}}

        # 写入日志目录下的 compose 文件，供后续 `docker compose up` 使用。
        filename = "docker-compose.yaml"
        log_dir = Path(self.context.cfg.wizard.log_dir)
        logger.info("Writing docker compose YAML to %s/%s", log_dir, filename)
        os.makedirs(log_dir, exist_ok=True)
        write_yaml(compose, str(log_dir / filename))
        return filename
