# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from omegaconf import MISSING, DictConfig, OmegaConf


@dataclass
class DebugFlags:
    """保存仅供开发调试使用的可选开关。

    这些字段不能成为生产运行的必需项，因此 `debug_flags` 整个配置块本身
    也必须是可选的。
    """

    # 在 `generated-network-config.yaml` 中把服务地址写成 `localhost`，
    # 并在 docker-compose 中追加 `network_mode: host`。
    # 这样可以把宿主机上运行的服务与容器内服务混合接入同一次实验，便于调试。
    use_localhost: bool = False


@dataclass
class AlpasimConfig:
    defines: dict[str, str] = MISSING
    wizard: WizardConfig = MISSING
    scenes: ScenesConfig = MISSING
    services: ServicesConfig = MISSING
    runtime: DictConfig = field(default_factory=lambda: OmegaConf.create({}))
    trafficsim: DictConfig = field(default_factory=lambda: OmegaConf.create({}))
    eval: DictConfig = field(default_factory=lambda: OmegaConf.create({}))
    driver: DictConfig = field(default_factory=lambda: OmegaConf.create({}))


@dataclass
class ScenesConfig:
    # 场景选择方式，`scene_ids` 与 `test_suite_id` 必须二选一。
    scene_ids: Optional[list[str]] = None
    test_suite_id: Optional[str] = None

    # 限制本次运行选取的场景数量；小于等于 0 表示不截断。
    limit_to_first_n: int = 0

    # 场景缓存与元数据索引路径。
    scene_cache: str = MISSING
    scenes_csv: list[str] = MISSING
    suites_csv: list[str] = MISSING

    # 指向本次运行 sceneset 目录在 `scene_cache` 下的相对路径。
    # 该字段由 wizard 自动回填，reeval 会据此重新定位对应的 USDZ 资源。
    sceneset_path: Optional[str] = None

    # 可选的本地 USDZ 目录。设置后 wizard 会直接扫描目录生成内存中的
    # `sim_scenes` / `sim_suites` 数据，跳过 CSV 清单；同时自动创建名为
    # `local` 的测试集并包含扫描到的全部场景。
    # 如果设置了 `local_usdz_dir`，且 `scene_ids`/`test_suite_id` 都未指定，
    # 则默认仿真目录中的所有场景。
    local_usdz_dir: Optional[str] = None

    # 在未启用 NRE 时，用该字段覆盖 USDZ 数据库服务使用的 sensorsim 镜像版本。
    nre_version_string: Optional[str] = None


class RunMethod(Enum):
    SLURM = "slurm"
    DOCKER_COMPOSE = "docker_compose"
    NONE = "none"


class RunMode(Enum):
    # TODO: 后续改为统一使用 hydra override 做调试模式切换。
    BATCH = "batch"
    ATTACH_BASH = "attach_bash"
    ATTACH_VSCODE = "attach_vscode"


@dataclass
class WizardConfig:
    # 运行名称，会写入实验元数据并作为数据库中的识别键。
    run_name: Optional[str] = None
    run_method: RunMethod = MISSING
    run_mode: RunMode = MISSING

    # 全部 alpasim 服务共用的日志级别。
    log_level: str = "INFO"
    description: Optional[str] = None  # TODO(mwatson): is this redundant to run_name?
    submitter: Optional[str] = None

    latest_symlink: bool = MISSING
    log_dir: str = "."
    array_job_dir: Optional[str] = None
    dry_run: bool = MISSING
    baseport: int = MISSING
    validate_mount_points: bool = MISSING

    # 若设置该字段，wizard 会把指定提交版本的 driver 代码拉到
    # `${wizard.log_dir}/driver_code`，便于挂载进容器复现或调试。
    driver_code_hash: Optional[str] = None

    # 与 `driver_code_hash` 配套使用，可指向 GitLab 仓库或本地仓库路径。
    driver_code_repo: Optional[str] = None

    helper: str = MISSING
    vscode: str = MISSING

    sqshcaches: list[str] = MISSING

    slurm_job_id: Optional[int] = MISSING
    timeout: int = MISSING
    nr_retries: int = 3
    run_sim_services: Optional[list[str]] = MISSING
    debug_flags: DebugFlags = field(default_factory=DebugFlags)

    # 部署体系外部服务的地址映射。
    # 键为服务名，值为地址列表，例如 `{"driver": ["localhost:6789"]}`。
    # 这些地址会写入 `generated-network-config.yaml`，让 runtime 可以接入
    # 宿主机或其他外部环境中已启动的服务。
    external_services: Optional[dict[str, list[str]]] = None


@dataclass
class ServicesConfig:
    driver: Optional[ServiceConfig] = MISSING
    sensorsim: Optional[ServiceConfig] = MISSING
    physics: Optional[ServiceConfig] = MISSING
    trafficsim: Optional[ServiceConfig] = MISSING
    controller: Optional[ServiceConfig] = MISSING
    runtime: RuntimeServiceConfig = MISSING


@dataclass
class ServiceConfig:
    volumes: list[str] = field(default_factory=list)
    image: str = MISSING
    # 仓库内没有对应服务源码的镜像；生成 docker-compose 时不会补 Dockerfile 路径。
    external_image: bool = False
    command: list[str] = MISSING
    # 每个容器内启动多少个服务副本。
    # 若 `gpus` 为空，则只起一个容器并在其中放入这些副本；
    # 若指定了 `gpus`，则每张 GPU 启一个容器，每个容器内部再起对应数量的副本。
    replicas_per_container: int = MISSING
    gpus: Optional[list[int]] = MISSING

    environments: list[str] = field(default_factory=list)
    workdir: Optional[str] = None
    remap_root: bool = False


@dataclass
class RuntimeServiceConfig(ServiceConfig):
    depends_on: list[str] = MISSING
