# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""基于 SLURM 的部署策略实现。"""

from __future__ import annotations

import logging
import os
import socket
import time
from pathlib import Path
from typing import Any, List, Optional

from ..context import WizardContext
from ..schema import RunMode
from ..services import ContainerDefinition, build_container_set
from ..utils import ensure_sqsh_path
from .dispatcher import dispatch_command

logger = logging.getLogger(__name__)


class SlurmDeployment:
    """使用 SLURM 启动和管理仿真服务。"""

    def __init__(self, context: WizardContext):
        """根据 wizard 上下文初始化部署器，并构建容器集合。

        参数:
            context: 当前 wizard 运行上下文。
        """
        self.context = context
        self.container_set = build_container_set(context, use_address_string="0.0.0.0")

    def deploy_all_services(self) -> None:
        """在 SLURM 上部署所有仿真服务，包括 runtime。"""
        logger.info("Running simulation services")
        containers_to_start_last = (
            self.container_set.runtime if self.container_set.runtime else []
        )
        self.deploy(
            containers=self.container_set.sim,
            containers_to_start_last=containers_to_start_last,
        )

    def deploy(
        self,
        containers: List[Any],
        containers_to_start_last: Optional[List[Any]] = None,
    ) -> None:
        """使用 SLURM 启动一组容器。"""
        if containers_to_start_last:
            assert (
                self.context.cfg.wizard.timeout is not None
            ), "Timeout must be set if container_to_start_last is set"

        def _wait_for_containers_running() -> bool:
            """
            功能: 根据当前函数中的条件判断与数据处理步骤，返回布尔判断结果。
            
            输入:
                无。
            输出:
                返回类型为 `bool` 的处理结果。
            """
            return (
                containers_to_start_last is not None
                and not self.context.cfg.wizard.dry_run
            )

        # 只有确实需要等待最后一批容器时，才启用重试逻辑。
        nr_retries = (
            (self.context.cfg.wizard.nr_retries or 1)
            if _wait_for_containers_running()
            else 1
        )

        logger.info(
            "Starting %d containers with %d retries and %d timeout",
            len(containers),
            nr_retries,
            self.context.cfg.wizard.timeout or -1,
        )

        # 带重试地启动容器。
        for retry in range(nr_retries):
            missing_containers = self.get_missing_containers(containers)
            if not missing_containers:
                break

            for c in missing_containers:
                dispatch_command(
                    self._get_slurm_dispatch_command(
                        c,
                        self.context.cfg.wizard.run_mode.name,
                    ),
                    log_dir=Path(self.context.cfg.wizard.log_dir),
                    dry_run=self.context.cfg.wizard.dry_run,
                    blocking=False,
                )

            # 若配置要求等待，则阻塞直到容器地址可用。
            if _wait_for_containers_running():
                self.wait_for_containers(
                    containers,
                    timeout=self.context.cfg.wizard.timeout,
                    raise_on_timeout=(retry == nr_retries - 1),
                )

        # 最后一批容器单独启动，通常用于依赖前置服务已经就绪的 runtime。
        if containers_to_start_last:
            for c in containers_to_start_last:
                dispatch_command(
                    self._get_slurm_dispatch_command(
                        c,
                        self.context.cfg.wizard.run_mode.name,
                    ),
                    log_dir=Path(self.context.cfg.wizard.log_dir),
                    dry_run=self.context.cfg.wizard.dry_run,
                    blocking=True,
                )

    def _to_slurm_run(
        self,
        container: ContainerDefinition,
        mode: RunMode,
    ) -> str:
        """为单个容器生成对应的 SLURM `srun` 命令。

        参数:
            container: 容器定义对象。
            mode: 运行模式，例如 `BATCH`、`ATTACH_BASH` 或 `ATTACH_VSCODE`。

        返回:
            完整的 `srun` 命令字符串。
        """
        assert (
            container.context.cfg.wizard.slurm_job_id is not None
        ), "SLURM environment not detected"
        slurm_job_id = container.context.cfg.wizard.slurm_job_id

        s_log = (
            f"{container.context.cfg.wizard.log_dir}/txt-logs/"
            f"out-{slurm_job_id}-{container.uuid}-log.txt"
        )

        sqsh = ensure_sqsh_path(
            container.service_config.image,
            list(container.context.cfg.wizard.sqshcaches),
        )

        # 不能通过 `--export=CUDA_VISIBLE_DEVICES=...` 向 `srun` 传 GPU 绑定，
        # 因为 SLURM 即便看到该环境变量也会覆盖它。
        # 因此这里把它直接拼进命令行，并用 `export` 形式支持后续 `&&` 串联。
        s_gpu = f"export CUDA_VISIBLE_DEVICES={container.gpu};" if container.gpu else ""

        # 环境变量分成两类：
        # - `VAR=value`：直接在 bash 中 export，值会出现在日志里，不适合密钥。
        # - `VAR`：从宿主环境透传，值不会被打印，更适合敏感变量。
        env_export_set = []  # VAR=value format
        env_passthrough_set = []  # VAR only format
        for e in container.environments or []:
            if "=" in e:
                env_export_set.append(e)
            else:
                env_passthrough_set.append(e)

        # 组装环境变量参数。
        # `VAR=value` 直接写进 bash 命令里，通常比 `--container-env` 更稳定。
        s_env_exports = (
            " ".join(f"export {e};" for e in env_export_set) + " "
            if env_export_set
            else ""
        )
        # 透传宿主环境变量时，使用 `--export`。
        s_env_passthrough = (
            f"--export={','.join(env_passthrough_set)} " if env_passthrough_set else ""
        )

        s_mnt = ",".join([v.to_str() for v in container.volumes])

        # 把子 `srun` 固定到 wizard 当前所在节点，确保各服务共置并能通过 localhost 通信。
        # 如果不传 `--nodelist`，SLURM 在多节点作业里可能把这些容器调度到其他节点上。
        # 优先使用 `SLURMD_NODENAME`，它最符合 SLURM 的节点命名；本地测试再退回 hostname。
        current_node = os.environ.get("SLURMD_NODENAME") or socket.gethostname()

        cmd = r"srun --verbose --overlap "
        cmd += f"--nodes=1 --ntasks=1 --nodelist={current_node} "
        cmd += f" --container-image={sqsh} "
        cmd += " --container-writable "
        cmd += f" --container-mounts={s_mnt} "

        if container.workdir is not None:
            cmd += f" --container-workdir={container.workdir} "

        if not container.service_config.remap_root:
            cmd += " --no-container-remap-root "

        escaped_command = container.command.replace("$$", r"\$")

        if mode == RunMode.BATCH:
            cmd += f"--output={s_log} --error={s_log} {s_env_passthrough}"
            cmd += f'bash -c "{s_gpu}{s_env_exports}{escaped_command}"'
        elif mode == RunMode.ATTACH_BASH:
            cmd += "--pty bash"
        elif mode == RunMode.ATTACH_VSCODE:
            cmd += "/mnt/helper/launch-vscode-auto-port.sh"
        else:
            raise ValueError(f"Unknown run mode: {mode}")
        return cmd

    def _get_slurm_dispatch_command(
        self,
        container: ContainerDefinition,
        mode: str,
    ) -> str:
        """生成完整的 SLURM 分发命令。

        参数:
            container: 容器定义对象。
            mode: 运行模式字符串。

        返回:
            完整的 SLURM 命令字符串。
        """
        # 把字符串模式转换成 `RunMode` 枚举。
        run_mode = RunMode[mode.upper()] if isinstance(mode, str) else mode

        logger.info(f"Launch {container.uuid} in {run_mode.name}")
        return self._to_slurm_run(container, mode=run_mode)

    def wait_for_containers(
        self,
        containers: List[ContainerDefinition],
        timeout: Optional[int] = None,
        raise_on_timeout: bool = True,
    ) -> bool:
        """等待容器对应的服务地址真正对外可用。"""
        logger.info("Waiting for addresses:")
        for container in containers:
            for service_instance in container.service_instances:
                logger.info(
                    "  %s:%s",
                    container.name,
                    service_instance.address,
                )

        s_waited = 0
        for container in containers:
            for service_instance in container.service_instances:
                if service_instance.address is None:
                    continue
                while not service_instance.address.is_open():
                    time.sleep(1)
                    s_waited += 1
                    if timeout is not None and s_waited > timeout:
                        if raise_on_timeout:
                            raise TimeoutError(
                                f"Address {service_instance.address} of {container.name} "
                                "did not open in time"
                            )
                        else:
                            logger.info(
                                "  %s of %s not open yet after %d seconds.",
                                service_instance.address,
                                container.name,
                                s_waited,
                            )
                            return False
                logger.info("  %s found.", service_instance.address)

        logger.info("  All addresses open.")
        return True

    def get_missing_containers(
        self, containers: List[ContainerDefinition]
    ) -> List[ContainerDefinition]:
        """返回当前仍未就绪的容器集合。"""
        missing: List[ContainerDefinition] = []
        for container in containers:
            # 只要该容器下有任意一个 service instance 未就绪，就视作整个容器仍缺失。
            for inst in container.service_instances:
                if inst.address is not None and not inst.address.is_open():
                    missing.append(container)
                    break
        return missing
