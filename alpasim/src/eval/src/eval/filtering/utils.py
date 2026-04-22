# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

from pathlib import Path
from typing import Sequence

import polars as pl
from omegaconf import OmegaConf

from eval.aggregation.modifiers import (
    MetricAggregationModifiers,
    RemoveTimestepsAfterEvent,
    RemoveTrajectoryWithEvent,
)
from eval.filtering.schema import TrajectoryFilterConfig

OPERATOR_MAP = {
    ">": lambda x, y: x > y,
    "<": lambda x, y: x < y,
    ">=": lambda x, y: x >= y,
    "<=": lambda x, y: x <= y,
    "==": lambda x, y: x == y,
    "!=": lambda x, y: x != y,
}


def read_filter_config(filter_path: Path | str) -> TrajectoryFilterConfig:

    """
    功能: 读取过滤配置文件并与 `TrajectoryFilterConfig` 结构化默认值合并，得到可直接用于轨迹筛选的配置对象。
    
    输入:
        filter_path: 类型为 `Path | str` 的输入参数。
    输出:
        返回类型为 `TrajectoryFilterConfig` 的处理结果。
    """
    filter_config = OmegaConf.merge(
        OmegaConf.structured(TrajectoryFilterConfig), OmegaConf.load(filter_path)
    )
    return filter_config


def get_modifiers_from_filter_config(
    filter_config: TrajectoryFilterConfig,
) -> Sequence[MetricAggregationModifiers]:
    """
    功能: 结合 `RemoveTrajectoryWithEvent, RemoveTimestepsAfterEvent, pl.col` 等步骤读取 `modifiers_from_filter_config` 相关数据，供后续流程继续处理。
    
    输入:
        filter_config: 类型为 `TrajectoryFilterConfig` 的输入参数。
    输出:
        返回类型为 `Sequence[MetricAggregationModifiers]` 的处理结果。
    """
    return [
        RemoveTrajectoryWithEvent(
            OPERATOR_MAP[filter.operator](pl.col(filter.column), filter.value)
        )
        for filter in filter_config.remove_trajectories_with_event
    ] + [
        RemoveTimestepsAfterEvent(
            OPERATOR_MAP[filter.operator](pl.col(filter.column), filter.value)
        )
        for filter in filter_config.remove_timesteps_after_event
    ]
