# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

import os

from .schema import AlpasimConfig
from .setup_omegaconf import main_wrapper, update_scene_config, validate_config
from .wizard import AlpasimWizard


def run_wizard(cfg: AlpasimConfig) -> None:
    """
    功能: 校验并补全 wizard 配置，然后创建 `AlpasimWizard` 实例启动实验编排流程。
    
    输入:
        cfg: 类型为 `AlpasimConfig` 的输入参数。
    输出:
        无显式返回值，结果通过状态更新、副作用或日志体现。
    """
    cfg.wizard.log_dir = os.path.abspath(cfg.wizard.log_dir)
    # First validate the configuration
    validate_config(cfg)
    # Then update scene config if needed
    update_scene_config(cfg)
    # Finally create and run the wizard
    AlpasimWizard.create(cfg).cast()


def main() -> None:
    """
    功能: 通过 Hydra 包装器启动 wizard CLI，把命令行配置交给 `run_wizard` 处理。
    
    输入:
        无。
    输出:
        无显式返回值，结果通过状态更新、副作用或日志体现。
    """
    main_wrapper(run_wizard)


if __name__ == "__main__":
    main()
