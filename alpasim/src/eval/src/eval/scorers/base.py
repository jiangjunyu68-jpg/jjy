# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

import logging
from abc import ABC, abstractmethod

from eval.data import MetricReturn, SimulationResult
from eval.schema import EvalConfig

logger = logging.getLogger("alpasim_eval")


class Scorer(ABC):
    """Abstract base class for scoring metrics."""

    def __init__(self, cfg: EvalConfig) -> None:
        """
        功能: 保存单个 scorer 的配置对象，作为各类评估指标实现共享的基类状态。
        
        输入:
            cfg: 评估总配置，具体 scorer 会从中读取各自的参数和开关。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self.cfg = cfg

    @abstractmethod
    def calculate(self, simulation_result: SimulationResult) -> list[MetricReturn]:
        """Calculate metrics for entire trajectory."""
        pass


class ScorerGroup(Scorer):
    """Group of scorers."""

    def __init__(self, scorers: list[Scorer]) -> None:
        """
        功能: 保存一组 scorer 实例，以便对同一评估输入批量计算多个指标。
        
        输入:
            scorers: 需要串行执行的 scorer 列表，组对象会把同一批轨迹数据依次分发给这些指标计算器。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self.scorers = scorers

    def calculate(self, simulation_result: SimulationResult) -> list[MetricReturn]:
        """Calculate metrics for entire trajectory."""
        results = []
        for scorer in self.scorers:
            try:
                results.extend(scorer.calculate(simulation_result))
            except Exception as e:
                # We're not raising an error here because we want to continue
                # scoring other metrics even if one metric fails.
                logger.error(
                    "Error calculating metrics for %s: %s", scorer.__class__.__name__, e
                )
        return results
