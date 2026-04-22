# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
场景评估器模块。

提供 ScenarioEvaluator 类，可由运行时外部调用，
对已完成的场景计算评估指标，无需从磁盘读取数据。
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Optional

import polars as pl

from eval.data import (
    MetricReturn,
    ScenarioEvalInput,
    SimulationResult,
    create_metrics_dataframe,
)
from eval.schema import EvalConfig
from eval.scorers import create_scorer_group

logger = logging.getLogger("alpasim_eval")


@dataclasses.dataclass
class ScenarioEvalResult:
    """
    场景评估的结果数据类。

    同时包含逐时间步的指标和聚合后的指标。

    属性：
        timestep_metrics: 每个时间步的指标列表。
        aggregated_metrics: 聚合指标字典，格式为 {指标名: 聚合值}。
        metrics_df: 包含所有指标数据的原始 polars DataFrame（可用于进一步处理）。
    """

    # 逐时间步的指标列表
    timestep_metrics: list[MetricReturn]

    # 聚合指标字典（指标名 -> 聚合值）
    aggregated_metrics: dict[str, float]

    # 包含所有指标数据的原始 polars DataFrame（可选，用于进一步处理）
    metrics_df: Optional[pl.DataFrame] = None


class ScenarioEvaluator:
    """
    对已完成的场景进行评估并返回指标结果。

    本类为运行时提供简洁的接口，无需从磁盘读取数据即可计算
    已完成场景的评估指标。

    使用示例：

        # 使用配置创建评估器
        evaluator = ScenarioEvaluator(eval_config)

        # 在场景完成后，由运行时调用：
        result = evaluator.evaluate(scenario_input)

        # 访问结果
        print(result.timestep_metrics)   # List[MetricReturn]
        print(result.aggregated_metrics)  # {"collision_any": 0.0, ...}
    """

    def __init__(self, cfg: EvalConfig) -> None:
        """
        使用配置初始化评估器。

        参数：
            cfg: 评估配置（控制计算哪些指标、车辆参数等）。
        """
        self.cfg = cfg
        # 根据配置创建评分器组
        self._scorer_group = create_scorer_group(cfg)

    def evaluate(self, scenario_input: ScenarioEvalInput) -> ScenarioEvalResult:
        """
        根据 ScenarioEvalInput 数据评估已完成的场景。

        参数：
            scenario_input: 包含轨迹、元数据等内容的输入数据。

        返回：
            包含逐时间步指标和聚合指标的 ScenarioEvalResult 对象。

        备注：
            若需要 SimulationResult（例如用于视频渲染），请直接调用
            SimulationResult.from_scenario_input(scenario_input, self.cfg)。
        """
        # 使用工厂方法将输入数据转换为 SimulationResult
        simulation_result = SimulationResult.from_scenario_input(
            scenario_input, self.cfg
        )

        # 使用评分器组计算逐时间步的指标
        timestep_metrics = self._scorer_group.calculate(simulation_result)

        # 对各指标进行时间维度上的聚合
        aggregated_metrics = {m.name: m.aggregate() for m in timestep_metrics}

        # 创建包含运行元数据的指标 DataFrame，供后续聚合使用
        clipgt_id = simulation_result.session_metadata.scene_id
        rollout_id = simulation_result.session_metadata.session_uuid
        metrics_df = create_metrics_dataframe(
            metric_results=timestep_metrics,
            clipgt_id=clipgt_id,
            batch_id=scenario_input.batch_id,
            rollout_id=rollout_id,
            run_uuid=scenario_input.run_uuid,
            run_name=scenario_input.run_name,
        )

        return ScenarioEvalResult(
            timestep_metrics=timestep_metrics,
            aggregated_metrics=aggregated_metrics,
            metrics_df=metrics_df,
        )
