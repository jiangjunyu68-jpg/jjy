# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

"""
评估后聚合工具函数模块。

本模块提供用于管理 SLURM 数组作业中评估后聚合流程的工具函数，
通过文件锁机制协调多个并发作业，确保聚合只由最后完成的作业触发。
"""

import json
import logging
import os
from pathlib import Path

from filelock import FileLock

logger = logging.getLogger("alpasim_eval.post_eval_aggregation")


def incr_counter_and_check_aggregation_start(log_dir: str) -> bool:
    """
    递增已完成作业计数，并判断是否应在本作业中启动 post_eval_aggregation。

    通过文件锁保证多个 SLURM 数组子任务并发写入计数文件时的线程安全性。
    若当前不是数组作业（SLURM_ARRAY_TASK_COUNT 未设置），则直接返回 True。

    参数：
        log_dir: 存放计数文件和锁文件的日志目录路径。

    返回：
        若当前作业是数组中的最后一个（或不存在数组作业），则返回 True；
        否则返回 False。
    """
    # 创建文件锁，防止多个进程同时修改计数文件
    lock = FileLock(Path(log_dir) / "post_eval_aggregation.lock")
    task_count = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 0))
    task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    if task_count == 0:
        # 非数组作业，无需检查计数器，直接启动聚合
        logger.info("No array job, don't need to check counter.")
        return True
    with lock:
        # 若计数文件存在则加载已完成作业数，否则初始化为 0
        if not (Path(log_dir) / "post_eval_aggregation.json").is_file():
            logger.info("No post_eval_aggregation.json file, starting one.")
            prev_finished_jobs = 0
            prev_finished_job_ids = []
        else:
            with open(Path(log_dir) / "post_eval_aggregation.json", "r") as f:
                data = json.load(f)
                prev_finished_jobs = data["finished_jobs"]
                prev_finished_job_ids = data["finished_job_ids"]
                logger.info(
                    "Loaded post_eval_aggregation.json file, prev_finished_jobs: %d, prev_finished_job_ids: %s",
                    prev_finished_jobs,
                    prev_finished_job_ids,
                )

        # 将计数器加一并写回文件（文件不存在时自动创建）
        with open(Path(log_dir) / "post_eval_aggregation.json", "w") as f:
            json.dump(
                {
                    "finished_jobs": prev_finished_jobs + 1,
                    "finished_job_ids": prev_finished_job_ids + [task_id],
                },
                f,
            )
        logger.info(
            "Wrote post_eval_aggregation.json file, prev_finished_jobs + 1: %d, prev_finished_job_ids: %s",
            prev_finished_jobs + 1,
            prev_finished_job_ids,
        )
        # 判断当前是否是最后一个完成的作业，以决定是否启动聚合
        if prev_finished_jobs < task_count - 1:
            # 尚未到最后一个作业，跳过聚合
            logger.info(
                "Not the last job, skipping post_eval_aggregation. "
                "prev_finished_jobs: %d, task_count: %d, prev_finished_job_ids: %s",
                prev_finished_jobs,
                task_count,
                prev_finished_job_ids,
            )
            return False
        elif prev_finished_jobs == task_count - 1:
            # 当前是最后一个作业，触发聚合
            logger.info("Last job, starting post_eval_aggregation")
            return True
        elif prev_finished_jobs > task_count - 1:
            # 已完成作业数超过预期，可能是手动重跑，发出警告
            logger.warning(
                "More jobs finished than expected, probably running manually?"
                " If not, this might be a bug?"
            )
            return True
    return False
