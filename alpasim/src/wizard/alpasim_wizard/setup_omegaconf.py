# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
包含所有通过 Hydra 解析配置文件的入口所需代码
（目前包括 wizard 主入口和 `check_config`）。

负责为 wizard 设置日志器与配置 schema，并提供 `main_wrapper` 函数。
"""

import logging
import os
from typing import Callable

import hydra
from alpasim_utils.paths import find_repo_root
from hydra.core.config_store import ConfigStore
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, MissingMandatoryValue, OmegaConf

from .schema import AlpasimConfig, RunMode

logger = logging.getLogger("alpasim_wizard")

cs = ConfigStore.instance()
# 将配置类以 `config_schema` 的名字注册到 ConfigStore 中
cs.store(name="config_schema", node=AlpasimConfig)

REPO_ROOT = find_repo_root(__file__)


def _list_config_group_options(group: str) -> list[str]:
    """通过扫描搜索路径列出某个 Hydra 配置组的可选项。

    返回在所有 Hydra 搜索路径下 `group/` 目录中找到的配置名
    （不含扩展名），并按字母顺序排序。
    """

    gh = GlobalHydra.instance()
    if not gh.is_initialized():
        return []

    config_loader = gh.config_loader()
    try:
        options = config_loader.get_group_options(group)
    except (
        hydra.errors.HydraException,
        KeyError,
    ):  # Hydra 在配置组缺失或无效时可能抛出多种内部异常
        options = []
    # 过滤掉伴随配置（例如 driver 默认值使用的 vavam_configs、dino_configs）
    options = [o for o in options if not o.endswith("_configs")]
    return sorted(set(options))


def _is_missing_or_empty(cfg: AlpasimConfig, path: str) -> bool:
    """检查某个配置值是否为 `MISSING` 或空的 `DictConfig`。

    某些配置组（例如 `driver`）在 schema 中默认是空 `DictConfig`，
    因此 `MISSING` 不会在 merge 后保留下来；此时空字典意味着
    用户没有为该配置组显式选择配置。
    """
    try:
        val = OmegaConf.select(cfg, path, throw_on_missing=True)  # type: ignore[arg-type]
    except MissingMandatoryValue:
        return True
    if isinstance(val, DictConfig) and len(val) == 0:
        return True
    return False


def _check_required_config_groups(cfg: AlpasimConfig) -> None:
    """检查所有必需的 Hydra 配置组是否都已指定。

    当命令行未提供必需配置组（`deploy`、`topology`、`driver`）时，
    会检测残留的 `MISSING` 哨兵值，并一次性给出友好的缺失项列表。
    可选项会动态地从 Hydra 搜索路径中发现。
    """
    # 每项格式为：(要探测的点式配置路径, Hydra 配置组名, CLI 写法)
    required_checks = [
        ("defines.filesystem", "deploy", "deploy=<target>"),
        ("services.sensorsim.replicas_per_container", "topology", "topology=<layout>"),
        ("driver", "driver", "driver=<model>"),
    ]

    missing = []
    for path, group, arg in required_checks:
        if _is_missing_or_empty(cfg, path):
            options = _list_config_group_options(group)
            hint = f"  {arg:30s}"
            if options:
                hint += f"  (available: {', '.join(options)})"
            missing.append(hint)

    if missing:
        lines = ["", "Missing required configuration:"]
        lines.extend(missing)
        lines.append("")
        lines.append("Example:")
        lines.append(
            "  uv run alpasim_wizard deploy=local topology=1gpu"
            " driver=vavam wizard.log_dir=./out"
        )
        lines.append("")
        raise SystemExit("\n".join(lines))


def validate_config(cfg: AlpasimConfig) -> None:
    """校验配置的一致性与完整性。

    该函数执行所有“配置已加载但尚未使用”阶段应完成的校验。
    """
    _check_required_config_groups(cfg)

    # 校验 NRE 版本相关配置
    if cfg.scenes.nre_version_string is None and not cfg.services.sensorsim:
        raise RuntimeError(
            "Either `scenes.nre_version_string` or `services.sensorsim.image` must be set "
            "to determine the NRE version."
        )

    # 校验服务列表配置
    services_dict = OmegaConf.to_container(cfg.services) or {}
    if cfg.wizard.run_sim_services:
        undefined_services = [
            s for s in cfg.wizard.run_sim_services if s not in services_dict
        ]
        if undefined_services:
            raise RuntimeError(
                f"Services {undefined_services} in `wizard.run_sim_services` "
                f"are not defined in the `services` section."
            )

    if cfg.wizard.run_mode != RunMode.BATCH:
        total_services = len(cfg.wizard.run_sim_services or [])
        if total_services != 1:
            raise AssertionError(
                "When specifying a run mode other than BATCH, "
                "only one service may be run in run_sim_services."
            )


def update_scene_config(cfg: AlpasimConfig) -> None:
    """在多种场景来源冲突时移除 `scene_ids`，或按需要补齐本地场景配置。

    配置中理论上只能指定 `scene_ids` 或 `test_suite_id` 二者之一。
    但 `base_config.yaml` 中会带一个默认 `scene_ids`，这会导致用户在
    想使用 `test_suite_id` 时必须手动把 `scene_ids` 置空。

    本函数通过以下规则消除这个额外要求：
    - 命令行参数中恰好指定了 `scene_ids` 或 `test_suite_id` 其中之一；
    - 且 `scene_ids` 只有一个元素（默认认为这是默认值）。
    """
    scene_config = cfg.scenes

    # 数据库场景的处理逻辑
    scene_config_keys = ("scene_ids", "test_suite_id")
    if sum(getattr(scene_config, key) is not None for key in scene_config_keys) == 1:
        # 配置中恰好只指定了一个来源，一切正常，无需处理
        return

    hydra_cfg = HydraConfig.get()
    cmd_line_overrides = hydra_cfg.overrides.task
    cmd_line_overrides_str = " ".join(cmd_line_overrides)

    # 配置里会带一个默认 scene_id，方便仿真开箱即用。
    # 但当用户通过命令行指定 test_suite_id 时，需要清理默认的 scene_ids 以避免冲突。
    # 这里会检查：命令行是否只指定了一种场景来源，以及 scene_ids 是否仍只有默认的一个元素。
    if (
        sum(key in cmd_line_overrides_str for key in scene_config_keys) == 1
        and scene_config.scene_ids is not None
        and len(scene_config.scene_ids) == 1
    ):
        scene_config.scene_ids = None


def cmd_line_args(cfg: DictConfig) -> str:
    """把（可能嵌套的）配置转换成命令行参数字符串。"""

    def _convert_to_cmd_line_args_list(cfg: DictConfig, prefix: str = "") -> list[str]:
        """
        功能: 递归展开嵌套的 OmegaConf 配置，把层级键和值转换成命令行参数列表，供服务启动命令拼接使用。
        
        输入:
            cfg: 类型为 `DictConfig` 的输入参数。
            prefix: 类型为 `str` 的输入参数。
        输出:
            返回类型为 `list[str]` 的处理结果。
        """
        args = []
        for key, value in cfg.items():
            if isinstance(value, DictConfig):
                args.extend(
                    _convert_to_cmd_line_args_list(value, f"{prefix}{str(key)}.")
                )
            else:
                args.append(f"{prefix}{str(key)}='{str(value)}'")
        return args

    # 需要对 `$` 做转义，避免被 OmegaConf 当作插值表达式
    # 例如把 `${num_historical_waypoints}` 原样传给命令行参数
    return " ".join(_convert_to_cmd_line_args_list(cfg)).replace("$", r"\$")


def _read_repo_version() -> str:
    """从仓库根目录的 `pyproject.toml` 中读取项目版本号。"""
    import tomllib

    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        data = tomllib.load(f)
    return data["project"]["version"]


OmegaConf.register_new_resolver("repo-relative", lambda path: str(REPO_ROOT / path))
OmegaConf.register_new_resolver("cmd-line-args", lambda cfg: cmd_line_args(cfg))
OmegaConf.register_new_resolver("or", lambda a, b: a or b)
OmegaConf.register_new_resolver("repo-version", _read_repo_version)


def main_wrapper(main: Callable) -> None:
    """为主函数包上一层 Hydra 配置解析逻辑。"""
    config_path = REPO_ROOT / "src" / "wizard" / "configs"
    if not os.path.isdir(config_path):
        raise OSError(
            f"Wizard config dir not found at {config_path=}. "
            "Make sure you're invoking the wizard from the alpasim-docker repo root "
            f"or a directory below it (detected {os.getcwd()=})."
        )

    main_with_bound_config = hydra.main(
        config_name="base_config.yaml", version_base="1.3", config_path=str(config_path)
    )(main)

    main_with_bound_config()
