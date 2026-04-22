# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

# mypy: disable-error-code=no-untyped-def
"""Alpasim wizard 的主入口。"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import cast

import git

# 引入重构后的配置、上下文与部署组件。
from .configuration import ConfigurationManager
from .context import WizardContext
from .deployment import DockerComposeDeployment, SlurmDeployment
from .schema import AlpasimConfig, RunMethod

logger = logging.getLogger("alpasim_wizard")


@dataclass
class AlpasimWizard:
    """组织 wizard 主流程的入口类。

    该类负责串起配置解析、上下文创建、部署方式选择、配置文件生成以及可选的
    driver 代码拉取逻辑，是一次实验启动前的总控入口。
    """

    context: WizardContext

    @staticmethod
    def create(cfg: AlpasimConfig) -> AlpasimWizard:
        """根据配置创建 `AlpasimWizard` 实例并补齐上下文字段。"""

        if cfg.wizard.slurm_job_id is None:
            cfg.wizard.slurm_job_id = int(os.environ.get("SLURM_JOB_ID", "0"))

        context = WizardContext.create(cfg)
        # 用构造好的上下文创建 wizard 实例。
        return AlpasimWizard(
            context=context,
        )

    def maybe_clone_driver_code(self) -> None:
        """按配置把指定版本的 driver 代码拉到运行目录，供调试或挂载使用。"""
        if self.context.cfg.wizard.driver_code_hash is None:
            return
        code_repo = cast(str, self.context.cfg.wizard.driver_code_repo)

        logger.info(
            "Cloning driver code from %s to %s/driver_code",
            code_repo,
            self.context.cfg.wizard.log_dir,
        )
        repo = git.Repo.clone_from(
            code_repo,
            os.path.join(self.context.cfg.wizard.log_dir, "driver_code"),
        )
        logger.info(
            "Checking out driver code hash %s", self.context.cfg.wizard.driver_code_hash
        )
        repo.git.checkout(self.context.cfg.wizard.driver_code_hash)

    def cast(self) -> None:
        """执行 wizard 主流程：生成配置、选择部署策略并按需启动服务。"""

        # 常规启动路径下，先处理可选的 driver 代码拉取。
        self.maybe_clone_driver_code()

        # 无论最终采用哪种 run_method，都先生成 docker-compose 文件，方便复用。
        docker_compose_deployment = DockerComposeDeployment(self.context)
        docker_compose_deployment.generate_docker_compose()
        slurm_deployment = SlurmDeployment(self.context)
        # `DOCKER_COMPOSE` 和 `NONE` 都沿用 compose 方案产出的容器集合；
        # `NONE` 只生成文件，不自动执行。
        container_set = (
            docker_compose_deployment.container_set
            if self.context.cfg.wizard.run_method
            in (RunMethod.DOCKER_COMPOSE, RunMethod.NONE)
            else slurm_deployment.container_set
        )

        # 有了最终容器集合后，再统一生成 network/runtime 等配置文件。
        config_manager = ConfigurationManager(self.context.cfg.wizard.log_dir)
        config_manager.generate_all(container_set, self.context)

        # 根据部署方式决定是提交 SLURM、直接 `docker compose up`，还是只落文件。
        if self.context.cfg.wizard.run_method == RunMethod.SLURM:
            slurm_deployment.deploy_all_services()
        elif self.context.cfg.wizard.run_method == RunMethod.DOCKER_COMPOSE:
            docker_compose_deployment.deploy_all_services()
        elif self.context.cfg.wizard.run_method == RunMethod.NONE:
            logger.info(
                "Config generated but not executed. "
                "Run 'docker compose up' in %s to start the simulation",
                self.context.cfg.wizard.log_dir,
            )

        logger.info("Alpasim finished")
