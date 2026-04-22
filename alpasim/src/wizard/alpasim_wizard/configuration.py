# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""统一生成各类配置文件的配置管理器。"""

from __future__ import annotations

import datetime
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from alpasim_wizard.context import WizardContext
from alpasim_wizard.schema import AlpasimConfig
from omegaconf import OmegaConf

from .services import ContainerDefinition, ContainerSet
from .utils import save_loadable_wizard_config, write_yaml

logger = logging.getLogger(__name__)


class ConfigurationManager:
    """负责生成并写出 wizard 运行所需的全部配置文件。"""

    def __init__(self, log_dir: str):
        """
        功能: 记录配置输出目录并初始化已生成配置清单，供 wizard 统一写出 runtime、network 和 eval 配置。
        
        输入:
            log_dir: 日志与生成文件的输出目录。 类型为 `str`。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self.log_dir = Path(log_dir)
        self.generated_configs: Dict[str, Path] = {}

    def generate_all(
        self, container_set: ContainerSet, context: WizardContext
    ) -> Dict[str, Path]:
        """生成运行一次仿真所需的全部配置文件。

        参数:
            container_set: 包含所有服务定义的 `ContainerSet`。
            context: 持有配置与 artifact 的 `WizardContext`。
        """
        logger.info("Generating all configurations...")

        cfg = context.cfg
        artifact_list = context.get_artifacts()

        # 逐类生成配置文件。
        self._generate_runtime_config(cfg, artifact_list)

        # network 配置需要从仿真容器集合里提取服务地址。
        sim_containers = container_set.sim
        self._generate_network_config(sim_containers, cfg)

        self._generate_trafficsim_config(cfg)
        self._generate_eval_config(cfg)
        self._generate_run_metadata(cfg)
        self._generate_driver_config(cfg)

        # 最后再把完整 wizard 配置也一并落盘。
        self._save_wizard_config(cfg)

        logger.info(f"Generated {len(self.generated_configs)} configuration files")
        return self.generated_configs

    def _generate_runtime_config(
        self, cfg: Any, artifact_list: List[Any]
    ) -> Optional[str]:
        """生成 runtime 配置文件。"""
        runtime_config = OmegaConf.to_container(cfg.runtime, resolve=True)
        runtime_config = self._remove_none_values(runtime_config)

        # 直接写入统一的 simulation 参数，而不是像旧逻辑那样按场景拆开。
        simulation_config = runtime_config.pop("simulation_config", {})
        runtime_config["simulation_config"] = simulation_config

        # 把场景列表展开成扁平结构，供 runtime 顺序消费。
        runtime_config["scenes"] = [{"scene_id": s.scene_id} for s in artifact_list]

        runtime_config = self._maybe_split_user_config_for_slurm_array(runtime_config)

        task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        filename = f"generated-user-config-{task_id}.yaml"
        self._write_config(filename, runtime_config)

        logger.debug(f"Generated runtime config: {filename}")
        return filename

    def _generate_network_config(
        self,
        service_containers: List[ContainerDefinition],
        cfg: AlpasimConfig,
    ) -> None:
        """生成服务发现所需的 network 配置。

        参数:
            service_containers: 从中提取服务地址的容器定义列表。
            cfg: 包含 `external_services` 等配置的 `AlpasimConfig`。
        """

        network_config: Dict[str, Any] = {
            "driver": {"addresses": []},
            "physics": {"addresses": []},
            "sensorsim": {"addresses": []},
            "trafficsim": {"addresses": []},
            "controller": {"addresses": []},
        }

        for c in service_containers:
            for inst in c.service_instances:
                # 这里处理一种特殊部署：sensorsim 与 physics 共享同一进程和端口。
                # 当检测到该模式时，需要把 physics 的地址改映射到 sensorsim 的端口上。
                if c.name == "physics" and inst.service_config.image == "*sensorsim*":
                    logger.info("Mapping the physics service to sensorsim addresses")
                    # 找到 sensorsim 容器并读取它的实际地址。
                    sensorsim_containers = [
                        sc for sc in service_containers if sc.name == "sensorsim"
                    ]
                    if (len(sensorsim_containers) != 1) or (
                        len(sensorsim_containers[0].get_all_addresses()) != 1
                    ):
                        raise ValueError(
                            "Expected exactly one sensorsim container/address"
                        )
                    sensorsim_address = sensorsim_containers[0].get_all_addresses()[0]
                    if inst.address is None:
                        raise ValueError("Physics service must have an address defined")
                    inst.address.port = sensorsim_address.port
                    logger.info("Mapped physics to sensorsim at %s", inst.address)

                elif inst.address is None:
                    continue

                if c.name in network_config:
                    network_config[c.name]["addresses"].append(str(inst.address))

        # 把部署外运行的外部服务地址也并入 network 配置。
        external_services = cfg.wizard.external_services
        if external_services is not None:
            for service_name, addresses in external_services.items():
                if service_name in network_config:
                    network_config[service_name]["addresses"].extend(addresses)
                    logger.info(
                        "Added external %s addresses: %s", service_name, addresses
                    )
                else:
                    logger.warning(
                        "Unknown external service '%s', skipping", service_name
                    )

        self._write_config("generated-network-config.yaml", network_config)
        logger.debug("Generated network config")

    def _generate_trafficsim_config(self, cfg: Any) -> None:
        """生成 trafficsim 配置。"""
        if not hasattr(cfg, "trafficsim"):
            return

        trafficsim_config = OmegaConf.to_container(cfg.trafficsim, resolve=True)
        assert isinstance(trafficsim_config, dict)

        self._write_config("trafficsim-config.yaml", trafficsim_config)
        logger.debug("Generated trafficsim config")

    def _generate_eval_config(self, cfg: Any) -> None:
        """生成评估模块配置。"""
        if not hasattr(cfg, "eval"):
            return

        eval_config = OmegaConf.to_container(cfg.eval, resolve=True)
        assert isinstance(eval_config, dict)

        self._write_config("eval-config.yaml", eval_config)
        logger.debug("Generated eval config")

    def _generate_driver_config(self, cfg: Any) -> None:
        """生成 driver 配置。"""
        if not hasattr(cfg, "driver"):
            return

        driver_config = OmegaConf.to_container(cfg.driver, resolve=True)
        assert isinstance(driver_config, dict)

        self._write_config("driver-config.yaml", driver_config)
        logger.debug("Generated driver config")

    def _generate_run_metadata(self, cfg: Any) -> None:
        """生成本次运行的元数据文件。"""
        run_uuid = uuid.uuid4()
        run_name = (
            cfg.wizard.run_name
            or os.environ.get("SLURM_JOB_NAME", None)
            or f"LR-{run_uuid}"
        )

        run_metadata = {
            "run_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "run_name": run_name,
            "run_uuid": str(run_uuid),
            "slurm_job_id": cfg.wizard.slurm_job_id,
            "run_user": str(os.environ.get("USER", "unknownUser")),
            "run_dir": str(os.environ.get("PWD", "unknownDir")),
            "run_args": str(os.environ.get("SLURM_JOB_ARGS", "unknownArgs")),
            "submitter": (
                cfg.wizard.submitter if hasattr(cfg.wizard, "submitter") else None
            ),
            "description": (
                cfg.wizard.description if hasattr(cfg.wizard, "description") else None
            ),
            "test_suite_id": (
                cfg.scenes.test_suite_id
                if hasattr(cfg.scenes, "test_suite_id")
                else None
            ),
        }

        self._write_config("run_metadata.yaml", run_metadata)
        logger.debug("Generated run metadata")

    def _save_wizard_config(self, cfg: Any) -> None:
        """保存完整的 wizard 配置。"""
        # 保存 resolve 之后的完整配置。
        wizard_config_path = self.log_dir / "wizard-config.yaml"
        with open(wizard_config_path, "w") as cfg_file:
            OmegaConf.save(cfg, f=cfg_file, resolve=True)

        # 另外保存一份便于后续重新加载的配置。
        wizard_config_path_loadable = self.log_dir / "wizard-config-loadable.yaml"
        save_loadable_wizard_config(cfg, str(wizard_config_path_loadable))

        logger.debug("Saved wizard configurations")

    def _write_config(self, filename: str, data: Dict) -> Path:
        """把配置数据写入指定文件，并登记到生成结果索引中。"""
        filepath = self.log_dir / filename
        write_yaml(data, str(filepath))
        self.generated_configs[filename] = filepath
        return filepath

    def _remove_none_values(self, d: Any) -> Any:
        """递归移除字典中值为 `None` 的键。"""
        if not isinstance(d, dict):
            return d
        return {k: self._remove_none_values(v) for k, v in d.items() if v is not None}

    def _maybe_split_user_config_for_slurm_array(self, user_config: Any) -> Any:
        """在 SLURM array job 模式下，把场景列表拆分到不同任务。"""
        task_count = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 0))

        if task_count <= 1:
            return user_config

        logger.info(
            f"Detected SLURM_ARRAY_TASK_COUNT = {task_count}, splitting user-config"
        )
        user_config = user_config.copy()

        task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        min_task_id = int(os.environ.get("SLURM_ARRAY_TASK_MIN", 0))

        all_scenes = user_config["scenes"]
        # 先排序，保证不同机器和重复运行下的分配结果稳定一致。
        all_scenes = sorted(all_scenes, key=lambda x: (x.get("scene_id", ""), str(x)))

        # 采用 round-robin 的方式把场景分发到各个数组任务。
        split_scenes: List[List[Any]] = [[] for _ in range(task_count)]
        for idx, scene in enumerate(all_scenes):
            split_scenes[idx % task_count].append(scene)

        user_config["scenes"] = split_scenes[task_id - min_task_id]
        return user_config

    def get_runtime_config_name(self) -> str:
        """返回当前任务对应的 runtime 配置文件名。"""
        task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        return f"generated-user-config-{task_id}.yaml"
