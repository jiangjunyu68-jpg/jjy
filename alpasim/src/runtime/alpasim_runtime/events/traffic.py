# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Traffic event for the split policy pipeline.

Runs the traffic simulation service. Physics constraints on traffic objects
are handled by the subsequent PhysicsEvent(TRAFFIC).

Traffic events derive their own timing from self.timestamp_us rather than
reading ctx.target_time_us, enabling traffic to run at a different cadence
than the driver pipeline.
"""

from alpasim_runtime.events.base import EventPriority, EventQueue, RecurringEvent
from alpasim_runtime.events.state import RolloutState, ServiceBundle


class TrafficEvent(RecurringEvent):
    """Run traffic simulation, writing response to StepContext."""

    priority: int = EventPriority.TRAFFIC

    def __init__(
        self,
        timestamp_us: int,
        control_timestep_us: int,
        services: ServiceBundle,
    ):
        """
        功能: 记录 traffic 事件周期和服务集合，用于按控制步长推进非 ego 交通参与者。
        
        输入:
            timestamp_us: 当前 traffic 事件的触发时间戳。
            control_timestep_us: traffic 更新的控制步长。
            services: 调用 trafficsim 并同步上下文时要使用的服务集合。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        super().__init__(timestamp_us=timestamp_us)
        self.interval_us = control_timestep_us
        self.services = services

    async def run(self, state: RolloutState, queue: EventQueue) -> None:
        """
        功能: 使用经 physics 修正的 ego 位姿调用 trafficsim，并把本时间步的交通参与者响应写入 `StepContext`。
        
        输入:
            state: 类型为 `RolloutState` 的输入参数。
            queue: 类型为 `EventQueue` 的输入参数。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        ctx = state.step_context
        assert ctx is not None, "StepContext missing — driver cycle did not start"
        assert ctx.corrected_ego_trajectory is not None, "ego physics did not run"

        target_time_us = self.timestamp_us + self.interval_us

        # Interpolate ego pose at this traffic step's target time
        ego_pose_local_to_rig = ctx.corrected_ego_trajectory.interpolate_pose(
            target_time_us
        )
        ego_aabb_pose = (
            ego_pose_local_to_rig @ state.unbound.transform_ego_coords_ds_to_aabb
        )
        ctx.traffic_response = await self.services.trafficsim.simulate_traffic(
            ego_aabb_pose_future=ego_aabb_pose,
            future_us=target_time_us,
        )
