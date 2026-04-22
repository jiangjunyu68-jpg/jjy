# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""事件驱动仿真循环使用的共享状态与服务集合定义。

`RolloutState` 保存一次 rollout 中会被多个事件持续读写的世界状态，
例如 ego/traffic 轨迹、跨事件缓存和 step 上下文。
`ServiceBundle` 则把 driver、controller、physics、trafficsim 等服务句柄
打包到一起，避免每个事件构造函数都显式传一长串依赖。
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Coroutine, Optional

from alpasim_grpc.v0.traffic_pb2 import TrafficReturn
from alpasim_runtime.broadcaster import MessageBroadcaster
from alpasim_runtime.delay_buffer import DelayBuffer
from alpasim_runtime.services.controller_service import ControllerService
from alpasim_runtime.services.driver_service import DriverService
from alpasim_runtime.services.physics_service import PhysicsService
from alpasim_runtime.services.traffic_service import TrafficService
from alpasim_runtime.unbound_rollout import UnboundRollout
from alpasim_utils import geometry
from alpasim_utils.scenario import TrafficObjects

logger = logging.getLogger(__name__)


@dataclass
class ServiceBundle:
    """事件之间共享的只读服务句柄集合。"""

    driver: DriverService
    controller: ControllerService
    physics: PhysicsService
    trafficsim: TrafficService
    broadcaster: MessageBroadcaster
    planner_delay_buffer: DelayBuffer


@dataclass(slots=True)
class StepContext:
    """在单个 driver 周期内流转的中间数据。

    `StepEvent` 会在每轮结束时创建新的 `StepContext`，供下一轮的
    Policy/Controller/Physics/Traffic 等事件逐步填充。这样每个事件只负责
    写入自己阶段产生的数据，后续事件再基于这些字段继续处理。
    """

    # 时序与执行模式字段，由 PolicyEvent 写入，后续流水线事件读取。
    # 这里的默认值只是占位，真正执行前会被当前 step 的调度信息覆盖。
    step_start_us: int = 0
    target_time_us: int = 0
    force_gt: bool = False

    # PolicyEvent -> ControllerEvent
    # driver 输出的规划轨迹，已经转换到真实局部坐标系下。
    driver_trajectory: Optional[geometry.Trajectory] = None

    # ControllerEvent -> PhysicsEvent(EGO) + StepEvent
    # controller 生成的真实 ego 状态，包含位姿与动力学量。
    ego_true: Optional[geometry.DynamicTrajectory] = None
    # controller 生成的估计 ego 状态，包含位姿与动力学量。
    ego_estimated: Optional[geometry.DynamicTrajectory] = None

    # PhysicsEvent(EGO) -> TrafficEvent + PhysicsEvent(TRAFFIC) + StepEvent
    # 经 physics 修正后的 ego 位姿；这里只更新 pose，动力学量沿用 controller 输出。
    corrected_ego_trajectory: Optional[geometry.Trajectory] = None

    # TrafficEvent -> PhysicsEvent(TRAFFIC)
    # 当前轮 trafficsim 的原始返回值，每轮都会被覆盖。
    traffic_response: Optional[TrafficReturn] = None

    # PhysicsEvent(TRAFFIC) -> StepEvent
    # 每个交通参与者的修正后轨迹，会随着多轮 traffic 处理逐步累积。
    traffic_trajectories: dict[str, geometry.Trajectory] = field(default_factory=dict)

    # GroupedRenderEvent 派发的异步观测任务列表，PolicyEvent 前需要统一收敛。
    outstanding_tasks: list[asyncio.Task[None]] = field(default_factory=list)

    def track_task(self, coroutine: Coroutine[Any, Any, None]) -> None:
        """把协程挂到当前 step 的待完成任务列表中，并立即异步执行。"""
        self.outstanding_tasks.append(asyncio.create_task(coroutine))

    async def drain_outstanding_tasks(self) -> None:
        """等待本 step 尚未完成的异步任务结束，并清空任务列表。"""
        if not self.outstanding_tasks:
            return
        logger.info("Draining %d outstanding tasks", len(self.outstanding_tasks))
        tasks = self.outstanding_tasks
        self.outstanding_tasks = []
        await asyncio.gather(*tasks)


@dataclass
class RolloutState:
    """一次 rollout 中所有事件共享的可变世界状态。"""

    # === 不变配置引用 ===
    unbound: UnboundRollout

    # === 会随 step 推进不断更新的轨迹与交通状态 ===
    ego_trajectory: geometry.DynamicTrajectory
    ego_trajectory_estimate: geometry.DynamicTrajectory
    traffic_objs: TrafficObjects

    # === 断言辅助字段（用于检查零决策延迟假设） ===
    last_egopose_update_us: int = 0
    last_camera_frame_us: dict[str, int] = field(default_factory=dict)

    # === 事件之间直接传递的缓存数据 ===
    data_sensorsim_to_driver: Optional[bytes] = None

    # === 当前 step 的墙钟起始时间，用于 telemetry 统计 ===
    step_wall_start: float = 0.0

    # === 单步流水线中的中间态容器 ===
    step_context: Optional[StepContext] = None
