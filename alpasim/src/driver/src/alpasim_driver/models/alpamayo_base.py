# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Alpamayo 模型家族的共享基类，例如 Alpamayo 1、1.5 等版本。"""

from __future__ import annotations

import logging
from abc import abstractmethod
from typing import Any

import numpy as np
import torch
from alpasim_grpc.v0.common_pb2 import PoseAtTime
from alpasim_utils.geometry import Trajectory

from ..schema import ModelConfig
from .base import (
    BaseTrajectoryModel,
    CameraImages,
    DriveCommand,
    ModelPrediction,
    PredictionInput,
)

logger = logging.getLogger(__name__)

# 相机名称到索引的映射，必须与模型期望的输入顺序完全一致。
# 各个 Alpamayo 变体共享同一套传感器布局，因此这份映射可复用。
# 来源是 alpamayo1_5.load_physical_aiavdataset 中的本地变量 camera_name_to_index。
# 上游没有可直接导入的常量，因此在此处显式定义。
CAMERA_NAME_TO_INDEX = {
    "camera_cross_left_120fov": 0,
    "camera_front_wide_120fov": 1,
    "camera_cross_right_120fov": 2,
    "camera_rear_left_70fov": 3,
    "camera_rear_tele_30fov": 4,
    "camera_rear_right_70fov": 5,
    "camera_front_tele_30fov": 6,
    "CAM_FRONT": 1,
    "CAM_FRONT_LEFT": 0,
    "CAM_FRONT_RIGHT": 2,
}


def _format_trajs(pred_xyz: torch.Tensor) -> np.ndarray:
    """从 Alpamayo 输出中提取并整理轨迹。

    Args:
        pred_xyz: 预测轨迹张量，形状为
            `[batch=1, num_traj_sets=1, num_traj_samples, T, 3]`。

    返回:
        `(T, 2)` 形状的轨迹数组，只保留 `x, y` 坐标。
    """
    # 当前 driver 只消费第一批、第一组、第一条样本轨迹。
    # 张量形状由 [batch, traj_set, traj_sample, T, 3] 收缩到 [T, 3]。
    traj = pred_xyz[0, 0, 0, :, :].detach().cpu().numpy()

    # 仅返回规划位置，不在这里处理 z 坐标。
    return traj[:, :2]


def so3_to_yaw_torch(rot: torch.Tensor) -> torch.Tensor:
    """从 SO(3) 旋转矩阵中提取 yaw 航向角。

    使用标准的 ZYX 欧拉角分解，计算公式为 `yaw = atan2(R[1,0], R[0,0])`。

    Args:
        rot: 形状为 `(..., 3, 3)` 的旋转矩阵张量。

    返回:
        形状为 `(...)` 的 yaw 张量，单位为弧度。
    """
    return torch.atan2(rot[..., 1, 0], rot[..., 0, 0])


def build_ego_history(
    poses: list[PoseAtTime],
    current_timestamp_us: int,
    num_history_steps: int = 16,
    history_time_step: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """根据位姿历史构建 ego 历史轨迹张量。

    函数会把输入的离散位姿序列插值到固定历史时间点上，再统一转换到以当前时刻 `t0`
    为原点的 rig 坐标系下，生成模型需要的 `ego_history_xyz` 和 `ego_history_rot`。

    Args:
        poses: `PoseAtTime` 列表，包含局部坐标系下的位姿及其时间戳。
            每个元素需要提供 `.timestamp_us`、`.pose.vec.{x,y,z}` 与
            `.pose.quat.{x,y,z,w}`，四元数单位长度由 `Trajectory` 构造时校验。
        current_timestamp_us: 当前时刻 `t0` 的时间戳，单位微秒。
        num_history_steps: 需要生成的历史步数。
        history_time_step: 历史帧之间的时间间隔，单位秒。

    返回:
        rig 坐标系下的 `(ego_history_xyz, ego_history_rot)` 二元组：
        `ego_history_xyz` 的形状为 `(1, 1, num_history_steps, 3)`，
        `ego_history_rot` 的形状为 `(1, 1, num_history_steps, 3, 3)`。
    """
    # 1. 提取原始位姿并按时间戳排序，确保后续插值沿时间正序进行。
    pose_data = sorted([(p.timestamp_us, p.pose) for p in poses], key=lambda x: x[0])
    timestamps_us = np.array([t for t, _ in pose_data], dtype=np.uint64)
    ego_history_xyz_in_local = np.array(
        [[p.vec.x, p.vec.y, p.vec.z] for _, p in pose_data], dtype=np.float32
    )
    ego_history_quat_rig_to_local = np.array(
        [[p.quat.x, p.quat.y, p.quat.z, p.quat.w] for _, p in pose_data],
        dtype=np.float32,
    )

    # 2. 构造 Trajectory，并在目标历史时间戳上执行插值补齐。
    trajectory_of_rig_in_local = Trajectory(
        timestamps_us, ego_history_xyz_in_local, ego_history_quat_rig_to_local
    )

    history_timestamps_us = np.array(
        [
            current_timestamp_us - int(i * history_time_step * 1_000_000)
            for i in range(num_history_steps - 1, -1, -1)
        ],
        dtype=np.uint64,
    )

    interpolated_rig_in_local = trajectory_of_rig_in_local.interpolate(
        history_timestamps_us
    )

    # 3. 以最后一个历史时刻也就是当前时刻 t0 为参考，转换到相对 rig 坐标系。
    pose_local_to_rig_t0 = interpolated_rig_in_local.last_pose
    interpolated_rig_in_rig_t0 = interpolated_rig_in_local.transform(
        pose_local_to_rig_t0.inverse()
    )

    # 4. 抽取位置和旋转矩阵，供后续打包成 torch 张量。
    ego_history_xyz_in_rig_t0 = interpolated_rig_in_rig_t0.positions  # (N, 3)
    ego_history_rot_rig_to_rig_t0 = (
        interpolated_rig_in_rig_t0.rotation_matrices()  # (N, 3, 3)
    )

    # 5. 增加 batch 与轨迹组维度，整理成模型约定的输入形状。
    ego_history_xyz_tensor = (
        torch.from_numpy(ego_history_xyz_in_rig_t0).float().unsqueeze(0).unsqueeze(0)
    )
    ego_history_rot_tensor = (
        torch.from_numpy(ego_history_rot_rig_to_rig_t0)
        .float()
        .unsqueeze(0)
        .unsqueeze(0)
    )

    return ego_history_xyz_tensor, ego_history_rot_tensor


class AlpamayoBaseModel(BaseTrajectoryModel):
    """Alpamayo 模型家族的公共逻辑实现。

    子类需要实现 :meth:`_create_chat_message`，并在自身 `__init__` 中加载对应权重后，
    再调用 :meth:`_init_common` 完成通用初始化。
    """

    # Alpamayo 推理统一使用 bfloat16。
    DTYPE: torch.dtype = torch.bfloat16
    # ego 历史轨迹的采样步数。
    NUM_HISTORY_STEPS: int = 16
    # 相邻历史帧的时间间隔，单位秒。
    HISTORY_TIME_STEP: float = 0.1
    # 默认图像上下文长度。
    DEFAULT_CONTEXT_LENGTH: int = 4
    # 默认输出频率。
    OUTPUT_FREQUENCY_HZ: int = 10
    # 每路相机期望的输入帧率。
    IMAGE_INPUT_FREQUENCY_HZ: int = 10

    # ------------------------------------------------------------------
    # 初始化辅助逻辑
    # ------------------------------------------------------------------

    def _init_common(
        self,
        *,
        model: Any,
        processor: Any,
        helper_module: Any,
        device: torch.device,
        camera_ids: list[str],
        context_length: int,
        num_traj_samples: int = 1,
        top_p: float = 0.98,
        temperature: float = 0.6,
    ) -> None:
        """供各个子类 `__init__` 复用的通用初始化流程。"""
        self._model = model
        self._processor = processor
        self._helper = helper_module
        self._device = device
        self._camera_ids = camera_ids
        self._context_length = context_length
        self._num_traj_samples = num_traj_samples
        self._top_p = top_p
        self._temperature = temperature

        output_shape = self._model.action_space.get_action_space_dims()
        self._pred_num_waypoints, _ = output_shape

        missing_cameras = [
            cam_id for cam_id in camera_ids if cam_id not in CAMERA_NAME_TO_INDEX
        ]
        if missing_cameras:
            raise ValueError(
                f"Cameras {missing_cameras} not found in Alpamayo camera mapping."
            )

        logger.info(
            "Initialised %s with %d cameras, context_length=%d",
            self.__class__.__name__,
            len(camera_ids),
            context_length,
        )

    # ------------------------------------------------------------------
    # BaseTrajectoryModel 接口实现
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        model_cfg: ModelConfig,
        device: torch.device,
        camera_ids: list[str],
        context_length: int | None,
        output_frequency_hz: int,
    ) -> "AlpamayoBaseModel":
        """根据 driver 配置创建模型实例。

        子类可以覆写该方法，继续解析特定模型额外需要的配置项，
        例如 `use_classifier_free_guidance_nav`。
        """
        return cls(
            checkpoint_path=model_cfg.checkpoint_path,
            device=device,
            camera_ids=camera_ids,
            context_length=context_length or cls.DEFAULT_CONTEXT_LENGTH,
        )

    @property
    def camera_ids(self) -> list[str]:
        """
        功能: 返回当前模型实际消费的相机逻辑 ID 列表，供 driver 在建 session 与整理图像输入时对齐通道。
        
        输入:
            无。
        输出:
            返回类型为 `list[str]` 的处理结果。
        """
        return self._camera_ids

    @property
    def context_length(self) -> int:
        """
        功能: 返回模型推理所需的时序上下文长度，供 driver 判断何时具备完整输入窗口。
        
        输入:
            无。
        输出:
            返回类型为 `int` 的处理结果。
        """
        return self._context_length

    @property
    def output_frequency_hz(self) -> int:
        """
        功能: 返回模型产出规划结果的目标频率，供 driver/runtime 以固定时间步组织输出。
        
        输入:
            无。
        输出:
            返回类型为 `int` 的处理结果。
        """
        return self.OUTPUT_FREQUENCY_HZ

    def _encode_command(self, command: DriveCommand) -> Any:
        """Alpamayo 依赖视觉上下文隐式推断导航意图，不额外编码离散 command。"""
        return None

    # ------------------------------------------------------------------
    # 模板方法钩子，按需由子类覆写
    # ------------------------------------------------------------------

    @abstractmethod
    def _create_chat_message(self, image_frames: torch.Tensor) -> list:
        """根据预处理后的图像帧构造 chat message 列表。

        Alpamayo 1 传入拉平后的图像帧，Alpamayo 1.5 还会额外传入相机索引。
        """
        ...

    def _run_inference(
        self, model_inputs: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """执行轨迹推理。

        子类可以覆写该方法以接入不同的采样策略，例如 A1.5 中的
        classifier-free guidance navigation。
        """
        return self._model.sample_trajectories_from_data_with_vlm_rollout(
            data=model_inputs,
            top_p=self._top_p,
            temperature=self._temperature,
            num_traj_samples=self._num_traj_samples,
            return_extra=True,
        )

    # ------------------------------------------------------------------
    # 共享辅助函数
    # ------------------------------------------------------------------

    def _select_frames_at_target_rate(
        self,
        frames: list[tuple[int, np.ndarray]],
    ) -> list[tuple[int, np.ndarray]]:
        """从缓存帧中挑选最接近期望输入频率的一组图像。

        当可用帧数超过 `context_length` 时，会以最新一帧为锚点，按
        `IMAGE_INPUT_FREQUENCY_HZ` 计算等间隔目标时间，再从原始帧里选出
        与这些目标时间最接近的一组样本。
        """
        if len(frames) <= self._context_length:
            return frames

        sorted_frames = sorted(frames, key=lambda x: x[0])
        t0 = sorted_frames[-1][0]
        interval_us = int(1_000_000 / self.IMAGE_INPUT_FREQUENCY_HZ)

        # 从最旧到最新构造目标时间戳序列。
        targets = [
            t0 - (self._context_length - 1 - i) * interval_us
            for i in range(self._context_length)
        ]

        selected: list[tuple[int, np.ndarray]] = []
        used_indices: set[int] = set()

        for target_ts in targets:
            best_idx = -1
            best_dist = float("inf")
            for idx, (ts, _) in enumerate(sorted_frames):
                if idx in used_indices:
                    continue
                dist = abs(ts - target_ts)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            used_indices.add(best_idx)
            selected.append(sorted_frames[best_idx])

        return selected

    def _preprocess_images(self, camera_images: CameraImages) -> torch.Tensor:
        """把多路相机图像预处理并堆叠成统一张量。

        返回:
            形状为 `(N_cameras, num_frames, 3, H, W)` 的 `uint8` 图像张量，
            像素范围为 `[0, 255]`，相机顺序按索引排序。
        """
        frames_list = []

        # 按模型约定的索引顺序排列相机，保证不同 session 的输入通道一致。
        sorted_camera_ids = sorted(
            self._camera_ids, key=lambda cam_id: CAMERA_NAME_TO_INDEX[cam_id]
        )

        # 逐路相机处理图像序列。
        for cam_id in sorted_camera_ids:
            frames = camera_images[cam_id]
            images = [img for _, img in frames]

            # 转成 CHW 排布，并保留 uint8 类型。
            # 注意：这里不要预先归一化到 [0, 1]，因为上游 VL processor
            # 会自行完成归一化；若提前处理，会导致重复归一化，破坏视觉特征。
            camera_frames = [
                torch.from_numpy(img).permute(2, 0, 1)  # HWC uint8 -> CHW uint8
                for img in images
            ]

            # 当前相机的时间序列堆叠为 `(num_frames, C, H, W)`。
            camera_tensor = torch.stack(camera_frames, dim=0)
            frames_list.append(camera_tensor)

        # 所有相机再沿相机维堆叠，得到完整多视角输入。
        return torch.stack(frames_list, dim=0)

    # ------------------------------------------------------------------
    # 主推理流程
    # ------------------------------------------------------------------

    def predict(self, prediction_input: PredictionInput) -> ModelPrediction:
        """执行一次轨迹预测。

        主流程会消费相机图像和 ego 位姿历史；command、当前速度和加速度
        在该模型中不会直接参与推理。
        """
        self._validate_cameras(prediction_input.camera_images)

        # 把缓存帧降采样到接近期望输入帧率，避免时序密度与训练配置不一致。
        camera_images = {
            cam_id: self._select_frames_at_target_rate(frames)
            for cam_id, frames in prediction_input.camera_images.items()
        }

        # 检查每路相机是否都凑齐了要求的上下文长度。
        for cam_id in self._camera_ids:
            if len(camera_images[cam_id]) != self._context_length:
                logger.warning(
                    "%s expects %d frames per camera, got %d for %s",
                    self.__class__.__name__,
                    self._context_length,
                    len(camera_images[cam_id]),
                    cam_id,
                )
                return ModelPrediction(
                    trajectory_xy=np.zeros((0, 2)),
                    headings=np.zeros(0),
                )

        # 检查位姿历史是否覆盖了插值所需的完整时间范围。
        # 至少需要两帧位姿，并且时间跨度要覆盖
        # `(NUM_HISTORY_STEPS - 1) * HISTORY_TIME_STEP` 秒，
        # `build_ego_history()` 才能补出固定 16 个历史采样点。
        required_span_us = (self.NUM_HISTORY_STEPS - 1) * self.HISTORY_TIME_STEP * 1e6
        if (
            prediction_input.ego_pose_history is None
            or len(prediction_input.ego_pose_history) < 2
        ):
            num_poses = (
                0
                if prediction_input.ego_pose_history is None
                else len(prediction_input.ego_pose_history)
            )
            logger.warning(
                "Not enough pose history: %d < 2. Returning empty trajectory.",
                num_poses,
            )
            return ModelPrediction(
                trajectory_xy=np.zeros((0, 2)),
                headings=np.zeros(0),
            )

        # 以最新图像时间戳作为当前推理时刻。
        latest_timestamp = max(
            max(ts for ts, _ in frames) for frames in camera_images.values()
        )
        earliest_required_us = latest_timestamp - required_span_us
        earliest_available_us = min(
            p.timestamp_us for p in prediction_input.ego_pose_history
        )
        if earliest_available_us > earliest_required_us:
            logger.warning(
                "Pose history too short: available span %.1fms < required %.1fms. "
                "Returning empty trajectory.",
                (latest_timestamp - earliest_available_us) / 1e3,
                required_span_us / 1e3,
            )
            return ModelPrediction(
                trajectory_xy=np.zeros((0, 2)),
                headings=np.zeros(0),
            )

        ego_history_xyz, ego_history_rot = build_ego_history(
            prediction_input.ego_pose_history,
            latest_timestamp,
            self.NUM_HISTORY_STEPS,
            self.HISTORY_TIME_STEP,
        )

        # 先整理图像张量，再交给子类生成与具体模型匹配的 chat message。
        image_frames = self._preprocess_images(camera_images)
        messages = self._create_chat_message(image_frames)

        # 通过 processor 套用 chat template，生成模型可直接消费的 token 输入。
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            continue_final_message=True,
            return_dict=True,
            return_tensors="pt",
        )

        # 汇总视觉输入和 ego 历史状态，构造模型推理所需的数据字典。
        model_inputs = {
            "tokenized_data": inputs,
            "ego_history_xyz": ego_history_xyz,
            "ego_history_rot": ego_history_rot,
        }

        # 把输入搬运到推理设备上。
        model_inputs = self._helper.to_device(model_inputs, self._device)

        # 在自动混合精度上下文中执行前向推理。
        with torch.no_grad():
            with torch.autocast(str(self._device.type), dtype=self.DTYPE):
                pred_xyz, pred_rot, extra = self._run_inference(model_inputs)

        # 从模型输出中抽取平面轨迹坐标。
        trajectory_xy = _format_trajs(pred_xyz)

        # 从旋转矩阵中提取各 waypoint 的 yaw 航向角。
        rot_first = pred_rot[0, 0, 0, :, :, :]  # (T, 3, 3)
        headings = so3_to_yaw_torch(rot_first).detach().cpu().numpy()

        # 如果模型返回了解释性文本，则一并写入日志，便于排查推理行为。
        reasoning_text = None
        if "cot" in extra and len(extra["cot"]) > 0:
            reasoning_text = str(extra["cot"][0, 0])
            logger.info(
                "%s Chain-of-Causation: %s",
                self.__class__.__name__,
                reasoning_text,
            )

        return ModelPrediction(
            trajectory_xy=trajectory_xy,
            headings=headings,
            reasoning_text=reasoning_text,
        )
