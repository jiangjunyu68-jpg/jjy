# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""运行配置文件的元数据读取工具函数模块。"""

import json
import logging
from glob import glob
from pathlib import Path
from typing import Any

from alpasim_utils.yaml_utils import load_yaml_dict

logger = logging.getLogger("alpasim_eval.metadata")


def get_metadata(config_dir: Path) -> dict[str, Any]:
    """从配置目录中加载运行元数据。

    读取 run_metadata.yaml，并将目录中其他所有 YAML 文件收集起来，
    以 JSON 字符串的形式存储在返回字典的 'yamls' 字段中。

    参数：
        config_dir: 包含配置文件的目录路径。

    返回：
        包含运行元数据及收集到的 YAML 配置的字典。
    """
    # 从与配置相同的目录中读取运行元数据
    run_metadata_path = config_dir / "run_metadata.yaml"
    run_metadata = load_yaml_dict(run_metadata_path, missing_ok=True)
    if not run_metadata_path.exists():
        logger.warning("File not found at %s", run_metadata_path)
    logger.debug("Loaded run metadata: %s", run_metadata)

    yamls_to_upload = glob(f"{config_dir}/*.yaml", recursive=True)
    # 将 glob 返回的字符串路径统一转换为 Path 对象，并排除 run_metadata.yaml 本身
    yaml_paths = [
        Path(path) for path in yamls_to_upload if Path(path) != run_metadata_path
    ]

    logger.debug("Yamls to collect: %s", yaml_paths)
    # 加载所有其他 YAML 文件的内容，构成以文件名为键的字典
    yaml_dict = {
        path.name: load_yaml_dict(path, missing_ok=True) for path in yaml_paths
    }

    # 将 YAML 配置字典序列化为 JSON 字符串后存入元数据
    run_metadata["yamls"] = json.dumps(yaml_dict)
    return run_metadata
