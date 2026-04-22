# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

"""
自动恢复模块：用于标识哪些 rollout 已成功完成、哪些未完成。

当一批 rollout 运行被中断后，可利用本模块的功能从上次中断处恢复，
跳过已完成的 rollout，仅重跑未完成的部分。
"""

from __future__ import annotations

import glob
import logging
import os
import shutil

logger = logging.getLogger(__name__)


# 用于标记 rollout 已完成的跟踪文件名
TRACKER_FILE_NAME = "_complete"


def mark_rollout_complete(save_path_root: str, batch_uuid: str) -> None:
    """通过在批次目录中创建标记文件，将该 rollout 标记为已完成。

    参数：
        save_path_root: ASL 场景目录路径（即 <wizard_log_dir>/<scene_id>/）。
        batch_uuid: 批次目录名称（唯一标识符）。
    """
    # 构造完整的标记文件路径
    marker_file = os.path.join(
        save_path_root,
        batch_uuid,
        TRACKER_FILE_NAME,
    )
    # 创建（或覆写）标记文件，表示该会话已完成
    with open(marker_file, "w"):
        pass


def find_num_complete_rollouts(log_dir_root: str, scene_id: str) -> int:
    """统计指定场景目录中已完成 rollout 的数量。

    通过检查各批次子目录中是否存在跟踪文件来判断完成情况。

    参数：
        log_dir_root: 日志根目录路径（即 wizard_log_dir）。
        scene_id: 场景 ID。

    返回：
        已完成 rollout 的数量（以跟踪文件是否存在为准）。
    """
    save_path_root = os.path.join(log_dir_root, scene_id)
    # 构造 glob 模式，匹配所有子目录中的跟踪文件
    tracker_file_glob = os.path.join(save_path_root, "*", TRACKER_FILE_NAME)
    tracker_files = glob.glob(tracker_file_glob)
    num_finished_rollouts = len(tracker_files)
    logger.info(
        f"Autoresume {scene_id}: found {num_finished_rollouts} completed rollouts with "
        f"{tracker_file_glob=}"
    )
    return num_finished_rollouts


def remove_incomplete_rollouts(log_dir_root: str, scene_id: str) -> None:
    """删除指定场景目录中所有未完成的 rollout（即不含跟踪文件的子目录）。

    参数：
        log_dir_root: 日志根目录路径（即 wizard_log_dir）。
        scene_id: 场景 ID。
    """
    save_path_root = os.path.join(log_dir_root, scene_id)
    if not os.path.isdir(save_path_root):  # 不存在结果目录，直接返回
        return
    for item in os.listdir(save_path_root):
        # 对每个子目录，检查是否缺少完成标记文件
        if os.path.isdir(os.path.join(save_path_root, item)) and not os.path.exists(
            os.path.join(save_path_root, item, TRACKER_FILE_NAME)
        ):
            logger.info(
                f"Removing incomplete results: {os.path.join(save_path_root, item)}"
            )
            # 递归删除未完成的 rollout 目录
            shutil.rmtree(os.path.join(save_path_root, item))
