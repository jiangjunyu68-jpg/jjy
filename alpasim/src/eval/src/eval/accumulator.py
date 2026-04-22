# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""
EvalDataAccumulator - 评估数据的统一消息累积器。

本模块提供 EvalDataAccumulator 类，用于从 LogEntry 消息中累积所有
与评估相关的数据，为以下两种场景提供统一的代码路径：
- ASL 文件加载（事后评估）
- 运行时评估（仿真运行中）

累积器处理所有消息类型并构建 ScenarioEvalInput，
消除了 asl_loader.py 与 runtime_evaluator.py 之间的代码重复。
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from alpasim_grpc.v0.common_pb2 import AABB
from alpasim_grpc.v0.egodriver_pb2 import DriveResponse
from alpasim_grpc.v0.logging_pb2 import ActorPoses, LogEntry, RolloutMetadata
from alpasim_utils.geometry import (
    Pose,
    Trajectory,
    pose_from_grpc,
    trajectory_from_grpc,
)
from trajdata.maps import VectorMap

from eval.data import (
    RAABB,
    Cameras,
    DriverResponses,
    RenderableTrajectory,
    Routes,
    ScenarioEvalInput,
)
from eval.schema import EvalConfig

logger = logging.getLogger("alpasim_eval.accumulator")


@dataclass
class EvalDataAccumulator:
    """从 LogEntry 消息中累积所有与评估相关的数据。

    本类为以下两种场景提供统一的代码路径：
    - ASL 文件加载（事后评估）
    - 运行时评估（仿真运行中）

    使用示例：
        accumulator = EvalDataAccumulator(cfg=eval_config)

        # 逐条喂入消息（来自 ASL 文件或运行时广播器）
        for message in messages:
            accumulator.handle_message(message)

        # 构建最终输出
        scenario_input = accumulator.build_scenario_eval_input(
            run_uuid=..., run_name=..., batch_id=..., vec_map=...
        )
    """

    cfg: EvalConfig  # 评估配置对象

    # 内部状态 - 由 rollout_metadata 消息填充
    _session_metadata: Optional[RolloutMetadata.SessionMetadata] = field(
        default=None, init=False
    )
    # 自车 rig 坐标系到 AABB 中心的变换位姿
    _ego_coords_rig_to_aabb_center: Optional[Pose] = field(default=None, init=False)
    # 自车 AABB 包围盒尺寸 (x, y, z)
    _ego_aabb_dims: Optional[tuple[float, float, float]] = field(
        default=None, init=False
    )
    # 自车的真实轨迹（ground truth）
    _gt_ego_trajectory: Optional[Trajectory] = field(default=None, init=False)

    # 来自 rollout_metadata + actor_poses 的 Actor 数据
    _actor_aabb_dims: dict[str, tuple[float, float, float]] = field(
        default_factory=dict, init=False
    )
    # 每个 actor 的轨迹数据：actor_id -> [(时间戳, 位姿), ...]
    _actor_trajectory_data: dict[str, list[tuple[int, Pose]]] = field(
        default_factory=dict, init=False
    )

    # 驾驶请求/响应的配对状态
    _pending_request: Optional[tuple[int, int]] = field(default=None, init=False)
    _driver_responses: list[tuple[int, int, DriveResponse]] = field(
        default_factory=list, init=False
    )

    # 摄像头与路线数据
    _cameras: Cameras = field(default_factory=Cameras, init=False)
    _routes: Routes = field(default_factory=Routes, init=False)

    @property
    def session_metadata(self) -> Optional[RolloutMetadata.SessionMetadata]:
        """累积完成后访问会话元数据。"""
        return self._session_metadata

    def handle_message(self, message: LogEntry) -> None:
        """处理任意类型的 LogEntry 消息。

        本方法处理所有与评估相关的消息类型：
        - rollout_metadata：提取会话元数据、AABB 尺寸、坐标变换及真实轨迹
        - actor_poses：累积位姿数据以构建轨迹
        - driver_camera_image：添加到摄像头集合
        - route_request：添加路线数据
        - driver_request：保存时间戳，以便与 driver_return 配对
        - driver_return：与待匹配请求配对后累积
        - available_cameras_return：添加摄像头标定参数

        参数：
            message: 待处理的 LogEntry protobuf 消息。
        """
        msg_type = message.WhichOneof("log_entry")

        if msg_type == "rollout_metadata":
            self._handle_rollout_metadata(message.rollout_metadata)
        elif msg_type == "actor_poses":
            self._handle_actor_poses(message.actor_poses)
        elif msg_type == "driver_camera_image":
            self._cameras.add_camera_image(message.driver_camera_image.camera_image)
        elif msg_type == "route_request":
            self._routes.add_route(message.route_request.route)
        elif msg_type == "driver_request":
            self._pending_request = (
                message.driver_request.time_now_us,
                message.driver_request.time_query_us,
            )
        elif msg_type == "driver_return":
            if self._pending_request is not None:
                self._driver_responses.append(
                    (*self._pending_request, message.driver_return)
                )
                self._pending_request = None
        elif msg_type == "available_cameras_return":
            for available_camera in message.available_cameras_return.available_cameras:
                self._cameras.add_calibration(available_camera)

    def _handle_rollout_metadata(self, metadata: RolloutMetadata) -> None:
        """从 rollout_metadata 消息中提取所需数据。

        参数：
            metadata: RolloutMetadata protobuf 消息。
        """
        self._session_metadata = metadata.session_metadata

        # 提取各 actor 的 AABB 包围盒尺寸，并初始化轨迹数据容器
        for actor_aabb in metadata.actor_definitions.actor_aabb:
            actor_id = actor_aabb.actor_id
            aabb = actor_aabb.aabb
            self._actor_aabb_dims[actor_id] = (
                aabb.size_x,
                aabb.size_y,
                aabb.size_z,
            )
            self._actor_trajectory_data[actor_id] = []

        # 提取自车坐标系变换（rig -> AABB 中心）
        self._ego_coords_rig_to_aabb_center = pose_from_grpc(
            metadata.transform_ego_coords_rig_to_aabb
        )

        # 获取自车 AABB 尺寸（EGO 始终是 actor_definitions 中的第一个）
        ego_aabb = metadata.actor_definitions.actor_aabb[0].aabb
        self._ego_aabb_dims = (
            ego_aabb.size_x,
            ego_aabb.size_y,
            ego_aabb.size_z,
        )

        # 解析真实轨迹并将其变换到 AABB 坐标系
        self._gt_ego_trajectory = trajectory_from_grpc(
            metadata.ego_rig_recorded_ground_truth_trajectory
        ).transform(self._ego_coords_rig_to_aabb_center, is_relative=True)

    def _handle_actor_poses(self, poses_message: ActorPoses) -> None:
        """累积 actor 位姿数据，用于后续轨迹构建。

        参数：
            poses_message: ActorPoses protobuf 消息。
        """
        timestamp_us = poses_message.timestamp_us
        for pose in poses_message.actor_poses:
            actor_id = pose.actor_id
            if actor_id in self._actor_trajectory_data:
                self._actor_trajectory_data[actor_id].append(
                    (timestamp_us, pose_from_grpc(pose.actor_pose))
                )

    def _build_actor_trajectories(
        self,
    ) -> dict[str, tuple[Trajectory, tuple[float, float, float]]]:
        """根据累积的位姿数据构建各 actor 的轨迹。

        返回：
            字典，将 actor_id 映射到 (Trajectory, (aabb_x, aabb_y, aabb_z))。
        """
        actor_trajectories: dict[str, tuple[Trajectory, tuple[float, float, float]]] = (
            {}
        )

        for actor_id, pose_data in self._actor_trajectory_data.items():
            if not pose_data:
                continue

            # 按时间戳排序后构建轨迹对象
            pose_data.sort(key=lambda x: x[0])
            timestamps = np.array([p[0] for p in pose_data], dtype=np.uint64)
            poses = [p[1] for p in pose_data]
            trajectory = Trajectory.from_poses(timestamps=timestamps, poses=poses)

            # 获取该 actor 的 AABB 尺寸，若不存在则使用默认值
            aabb_dims = self._actor_aabb_dims.get(
                actor_id, (4.5, 2.0, 1.5)
            )  # 默认包围盒尺寸

            actor_trajectories[actor_id] = (trajectory, aabb_dims)

        return actor_trajectories

    def _build_ego_renderable_trajectory(
        self,
        actor_trajectories: dict[str, tuple[Trajectory, tuple[float, float, float]]],
    ) -> Optional[RenderableTrajectory]:
        """从 actor 轨迹字典中构建自车的 RenderableTrajectory。

        参数：
            actor_trajectories: 已构建的 actor 轨迹字典。

        返回：
            自车的 RenderableTrajectory；若未找到 EGO，则返回 None。
        """
        if "EGO" not in actor_trajectories or self._ego_aabb_dims is None:
            return None

        ego_traj, _ = actor_trajectories["EGO"]
        ego_raabb = RAABB.from_grpc(
            AABB(
                size_x=self._ego_aabb_dims[0],
                size_y=self._ego_aabb_dims[1],
                size_z=self._ego_aabb_dims[2],
            ),
            self.cfg.vehicle,
        )
        return RenderableTrajectory.from_trajectory(ego_traj, ego_raabb)

    def _build_driver_responses(
        self, ego_renderable: Optional[RenderableTrajectory]
    ) -> DriverResponses:
        """根据累积数据构建 DriverResponses 对象。

        参数：
            ego_renderable: 自车的 RenderableTrajectory（可以是占位符）。

        返回：
            包含所有累积驾驶响应的 DriverResponses 对象。
        """
        if self._ego_coords_rig_to_aabb_center is None or self._ego_aabb_dims is None:
            raise ValueError(
                "Cannot build DriverResponses without rollout_metadata. "
                "Ensure rollout_metadata message was processed first."
            )

        # 若自车轨迹不可用，则创建空的占位符轨迹
        if ego_renderable is None:
            ego_raabb = RAABB.from_grpc(
                AABB(
                    size_x=self._ego_aabb_dims[0],
                    size_y=self._ego_aabb_dims[1],
                    size_z=self._ego_aabb_dims[2],
                ),
                self.cfg.vehicle,
            )
            ego_renderable = RenderableTrajectory.create_empty_with_bbox(ego_raabb)

        driver_responses = DriverResponses(
            ego_coords_rig_to_aabb_center=self._ego_coords_rig_to_aabb_center,
            ego_trajectory_local=ego_renderable,
        )

        # 将所有累积的驾驶响应逐一添加到 DriverResponses 对象中
        for now_us, query_us, drive_response in self._driver_responses:
            driver_responses.add_drive_response(drive_response, now_us, query_us)

        return driver_responses

    def build_scenario_eval_input(
        self,
        run_uuid: str,
        run_name: str,
        batch_id: str,
        vec_map: Optional[VectorMap] = None,
    ) -> ScenarioEvalInput:
        """根据所有已累积的数据构建 ScenarioEvalInput。

        该方法应在所有消息处理完毕后调用。
        它会从累积的位姿数据构建 actor 轨迹，构造 DriverResponses，
        并最终组装 ScenarioEvalInput。

        参数：
            run_uuid: 本次评估运行的唯一标识符。
            run_name: 本次评估运行的可读名称。
            batch_id: 批次标识符（单批次运行时通常为 "0"）。
            vec_map: 可选的向量地图，用于离路检测。

        返回：
            可通过 ScenarioEvaluator 进行评估的 ScenarioEvalInput 对象。

        异常：
            ValueError: 若 rollout_metadata 未被处理，则抛出此异常。
        """
        # 校验 rollout_metadata 中必须存在的数据
        if self._session_metadata is None:
            raise ValueError(
                "Cannot build ScenarioEvalInput without session_metadata. "
                "Ensure rollout_metadata message was processed."
            )
        if self._ego_coords_rig_to_aabb_center is None:
            raise ValueError(
                "Cannot build ScenarioEvalInput without ego_coords_rig_to_aabb_center. "
                "Ensure rollout_metadata message was processed."
            )
        if self._ego_aabb_dims is None:
            raise ValueError(
                "Cannot build ScenarioEvalInput without ego_aabb_dims. "
                "Ensure rollout_metadata message was processed."
            )
        if self._gt_ego_trajectory is None:
            raise ValueError(
                "Cannot build ScenarioEvalInput without gt_ego_trajectory. "
                "Ensure rollout_metadata message was processed."
            )

        # 从累积的位姿数据构建各 actor 的轨迹
        actor_trajectories = self._build_actor_trajectories()

        # 构建自车的可渲染轨迹
        ego_renderable = self._build_ego_renderable_trajectory(actor_trajectories)

        # 构建 DriverResponses 对象
        driver_responses = self._build_driver_responses(ego_renderable)

        # 若自车轨迹可用，则更新 driver_responses 中的实际 EGO 轨迹
        if ego_renderable is not None:
            driver_responses.ego_trajectory_local = ego_renderable

        # 利用 EGO 轨迹将路线从 rig 坐标系转换到全局坐标系
        if ego_renderable is not None and self._routes.routes_in_rig_frame:
            self._routes.convert_routes_to_global_frame(
                ego_trajectory=ego_renderable,
                ego_coords_rig_to_aabb_center=self._ego_coords_rig_to_aabb_center,
            )

        return ScenarioEvalInput(
            session_metadata=self._session_metadata,
            ego_coords_rig_to_aabb_center=self._ego_coords_rig_to_aabb_center,
            ego_aabb_x_m=self._ego_aabb_dims[0],
            ego_aabb_y_m=self._ego_aabb_dims[1],
            ego_aabb_z_m=self._ego_aabb_dims[2],
            actor_trajectories=actor_trajectories,
            ego_recorded_ground_truth_trajectory=self._gt_ego_trajectory,
            driver_responses=driver_responses,
            vec_map=vec_map,
            cameras=self._cameras if self._cameras.camera_by_logical_id else None,
            routes=self._routes if self._routes.routes_in_rig_frame else None,
            run_uuid=run_uuid,
            run_name=run_name,
            batch_id=batch_id,
        )
