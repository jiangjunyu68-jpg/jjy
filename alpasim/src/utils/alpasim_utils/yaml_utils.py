# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from pathlib import Path
from typing import Any

import yaml


def load_yaml_dict(
    file_path: str | Path, *, missing_ok: bool = False
) -> dict[str, Any]:
    """将 YAML 文件加载为字典。

    参数:
        file_path: YAML 文件路径。
        missing_ok: 若为 True，文件不存在时返回空字典。

    返回:
        解析后的 YAML 映射字典。空文件返回 {}。

    异常:
        FileNotFoundError: 文件不存在且 missing_ok 为 False 时抛出。
        TypeError: YAML 顶层值不是映射类型时抛出。
    """
    path = Path(file_path)
    if not path.exists():
        if missing_ok:
            return {}
        raise FileNotFoundError(f"YAML file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected YAML mapping at {path}, got {type(loaded).__name__}")
    return loaded
