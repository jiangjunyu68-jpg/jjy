# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

from eval.data import AggregationType, MetricReturn, SimulationResult
from eval.scorers.base import Scorer


class SafetyScorer(Scorer):
    """计算安全相关指标，目前主要依赖可选的 safety monitor 输出。

    当前会产出：
    * `safety_monitor_triggered`：该时刻是否触发了安全监控保护
    """

    def calculate(self, simulation_result: SimulationResult) -> list[MetricReturn]:
        """遍历整条轨迹，汇总每个时间步的 safety monitor 触发情况。"""

        triggers = []

        for ts_idx, ts in enumerate(simulation_result.timestamps_us):
            driver_response_at_time = (
                simulation_result.driver_responses.get_driver_response_for_time(
                    ts, "now"
                )
            )
            if (driver_response_at_time is None) or (
                driver_response_at_time.safety_monitor_safe is None
            ):
                triggers.append(False)
            else:
                triggers.append(not (driver_response_at_time.safety_monitor_safe))

        return [
            MetricReturn(
                name="safety_monitor_triggered",
                values=triggers,
                valid=[True] * len(triggers),
                timestamps_us=list(simulation_result.timestamps_us),
                time_aggregation=AggregationType.MAX,
            )
        ]
