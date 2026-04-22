# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
处理 rollout 目录结构时共用的路径工具函数。

本模块集中放置 alpasim 多个组件都会用到的路径解析与命名辅助逻辑。
"""

from pathlib import Path


def find_repo_root(start_path: str | Path) -> Path:
    """从给定路径向上查找最近的 git 仓库根目录。

    查找会沿父目录逐级向上，直到遇到 `.git` 标记。
    该逻辑同时兼容普通仓库目录形式（`.git/`）和 git worktree 的文件形式
    （`.git` 文件）。
    """
    start = Path(start_path).resolve()
    probe = start if start.is_dir() else start.parent

    for candidate in (probe, *probe.parents):
        git_marker = candidate / ".git"
        if git_marker.exists():
            return candidate

    raise FileNotFoundError(f"Could not find git repository root from {start}")


def image_to_sqsh_basename(image: str) -> str:
    """把 docker 镜像地址转换成规范化的 `.sqsh` 基础文件名。"""
    return Path(image).name.replace(":", "_").replace("-", "_") + ".sqsh"


def extract_ids_from_path(file_path: str) -> tuple[str, str, str]:
    """
    从 rollout 文件路径中提取 `clipgt_id`、`batch_id` 和 `rollout_id`。

    该函数面向统一的 rollout 目录结构，既可解析 post-eval 产生的 ASL 文件，
    也可解析 runtime-eval 生成的指标文件。

    期望的路径格式：
        .../rollouts/<clipgt_id>/<batch_id>/<filename>.<ext>

    示例：
        >>> extract_ids_from_path("/data/rollouts/scene_001/0/rollout.asl")
        ('scene_001', '0', 'rollout')

        >>> extract_ids_from_path("/logs/rollouts/clip42/batch_1/metrics.parquet")
        ('clip42', 'batch_1', 'metrics')

    Args:
        file_path: rollout 目录结构中的文件路径，支持任意操作系统风格的字符串路径。

    Returns:
        `(clipgt_id, batch_id, rollout_id)` 三元组，其中：
        - `clipgt_id`：父目录的上一级目录名，对应场景或 GT 标识
        - `batch_id`：父目录名，对应 batch 标识
        - `rollout_id`：文件名去掉扩展名后的 stem

        当路径层级不足 3 段时，返回 `("unknown", "0", "unknown")`。
    """
    # 使用 pathlib 统一处理不同操作系统下的路径分隔符。
    path = Path(file_path)
    parts = path.parts

    if len(parts) >= 3:
        clipgt_id = parts[-3]
        batch_id = parts[-2]
        rollout_id = path.stem  # 文件名去掉扩展名后的 stem
        return clipgt_id, batch_id, rollout_id

    return "unknown", "0", "unknown"
