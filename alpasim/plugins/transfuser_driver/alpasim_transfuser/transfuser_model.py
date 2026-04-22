# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""实现统一模型接口的 Transfuser 模型封装。"""

from __future__ import annotations

import logging

import numpy as np
import torch
from alpasim_driver.models.base import (
    BaseTrajectoryModel,
    DriveCommand,
    ModelPrediction,
    PredictionInput,
)
from alpasim_driver.schema import ModelConfig

from .transfuser_impl import load_tf

logger = logging.getLogger(__name__)


class TransfuserModel(BaseTrajectoryModel):
    """实现统一模型接口的 Transfuser 封装。

    Transfuser 是单帧模型，会将多路相机图像按水平方向拼接后再执行推理。
    """

    # 4 路相机版 Transfuser（NAVSIM 配置）
    NUM_CAMERAS = 4
    # 每路相机的预期分辨率（来自 NAVSIM 配置）
    EXPECTED_HEIGHT = 270
    EXPECTED_WIDTH_PER_CAM = 480

    @classmethod
    def from_config(
        cls,
        model_cfg: ModelConfig,
        device: torch.device,
        camera_ids: list[str],
        context_length: int | None,
        output_frequency_hz: int,
    ) -> "TransfuserModel":
        """根据 driver 配置创建 `TransfuserModel` 实例。"""
        return cls(
            checkpoint_path=model_cfg.checkpoint_path,
            device=device,
            camera_ids=camera_ids,
        )

    def __init__(
        self,
        checkpoint_path: str,
        device: torch.device,
        camera_ids: list[str],
    ):
        """初始化 Transfuser 模型。

        参数:
            checkpoint_path: 模型 checkpoint（`.pth`）文件路径；
                同目录下必须存在 `config.json`。
            device: 执行推理时使用的 Torch 设备。
            camera_ids: 按水平拼接顺序排列的相机 ID 列表；
                必须恰好包含 4 路相机。
        """
        if len(camera_ids) != self.NUM_CAMERAS:
            raise ValueError(
                f"Transfuser requires exactly {self.NUM_CAMERAS} cameras, "
                f"got {len(camera_ids)}"
            )

        self._model = load_tf(checkpoint_path, device)
        self._config = self._model.config
        self._device = device
        self._camera_ids = camera_ids

        # 每路相机的分辨率在该模型变体中是固定写死的
        self._per_cam_height = self.EXPECTED_HEIGHT
        self._per_cam_width = self.EXPECTED_WIDTH_PER_CAM

        logger.info(
            "Loaded Transfuser model from %s with %d cameras (%dx%d each)",
            checkpoint_path,
            len(camera_ids),
            self._per_cam_width,
            self._per_cam_height,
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
        return 1  # 单帧模型

    @property
    def output_frequency_hz(self) -> int:
        """
        功能: 返回模型产出规划结果的目标频率，供 driver/runtime 以固定时间步组织输出。
        
        输入:
            无。
        输出:
            返回类型为 `int` 的处理结果。
        """
        return 2  # NAVSIM 配置下：20fps 且 waypoints_spacing=10，对应 2Hz

    def _concatenate_cameras(self, camera_images: dict[str, np.ndarray]) -> np.ndarray:
        """按 `camera_ids` 顺序调整各相机图像尺寸并做水平拼接。

        参数:
            camera_images: `camera_id -> HWC uint8 图像` 的映射。

        返回:
            拼接后的 HWC uint8 图像数组。
        """
        resized_images = []
        for cam_id in self._camera_ids:
            resized = self._resize_and_center_crop(
                camera_images[cam_id], self._per_cam_height, self._per_cam_width
            )
            resized_images.append(resized)
        return np.concatenate(resized_images, axis=1)  # 水平方向拼接

    def _encode_command(self, command: DriveCommand) -> int:
        """将 `DriveCommand` 转换为 Transfuser 使用的指令编码。

        `DriveCommand`:       LEFT=0, STRAIGHT=1, RIGHT=2, UNKNOWN=3
        `Transfuser` 指令: LEFT=0, FORWARD=1, RIGHT=2, UNDEFINED=3
        """
        COMMAND_MAP = {
            DriveCommand.LEFT: 0,  # Transfuser 的 LEFT
            DriveCommand.STRAIGHT: 1,  # Transfuser 的 FORWARD
            DriveCommand.RIGHT: 2,  # Transfuser 的 RIGHT
            DriveCommand.UNKNOWN: 3,  # Transfuser 的 UNDEFINED
        }
        return COMMAND_MAP[command]

    def predict(self, prediction_input: PredictionInput) -> ModelPrediction:
        """生成单条轨迹预测。

        内部委托给 :meth:`predict_batch`，保证单样本和批量样本共用同一条推理路径。
        """
        return self.predict_batch([prediction_input])[0]

    def predict_batch(
        self, prediction_inputs: list[PredictionInput]
    ) -> list[ModelPrediction]:
        """为一批输入样本生成轨迹预测。

        每个样本的多路相机图像会先预处理并拼接，再堆叠成统一批张量执行一次前向推理。

        Transfuser 使用相机图像、指令、速度和加速度作为输入；
        ego 历史位姿在这里不会被使用。

        参数:
            prediction_inputs: 预测输入列表，每个并发会话对应一个元素。

        返回:
            `ModelPrediction` 列表，轨迹坐标位于 rig 坐标系下。
            由于 CARLA 采用 Y 轴向右、rig 坐标系采用 Y 轴向左，
            所以这里会对 Y 轴进行翻转。
        """
        if not prediction_inputs:
            return []

        batch_size = len(prediction_inputs)

        # --- 校验输入并收集每个样本对应的张量 ---
        rgb_tensors: list[torch.Tensor] = []
        encoded_commands: list[int] = []
        speeds: list[float] = []
        accelerations: list[float] = []

        for inp in prediction_inputs:
            self._validate_cameras(inp.camera_images)

            # 校验帧数（Transfuser 只使用单帧）
            for cam_id, frames in inp.camera_images.items():
                if len(frames) != 1:
                    raise ValueError(
                        f"Transfuser expects 1 frame per camera, "
                        f"got {len(frames)} for {cam_id}"
                    )

            # 从每路相机中取出唯一一帧
            current_images = {
                cam_id: frames[0][1] for cam_id, frames in inp.camera_images.items()
            }

            # 调整各相机尺寸后做水平拼接
            concatenated = self._concatenate_cameras(current_images)

            # 转成张量：HWC uint8 -> CHW uint8
            rgb = torch.from_numpy(concatenated).permute(2, 0, 1)
            rgb_tensors.append(rgb)

            encoded_commands.append(self._encode_command(inp.command))
            speeds.append(inp.speed)
            accelerations.append(inp.acceleration)

        # --- 堆叠成批量张量 ---
        # RGB: (B, 3, H, W)
        batched_rgb = torch.stack(rgb_tensors, dim=0).to(self._device)

        # 指令: (B, 4) 的 one-hot float 张量
        batched_command = torch.nn.functional.one_hot(
            torch.tensor(encoded_commands, device=self._device, dtype=torch.long),
            num_classes=4,
        ).float()

        # 速度和加速度: (B,)
        float_dtype = self._config.torch_float_type
        batched_speed = torch.tensor(speeds, device=self._device, dtype=float_dtype)
        batched_acceleration = torch.tensor(
            accelerations, device=self._device, dtype=float_dtype
        )

        data = {
            "rgb": batched_rgb,  # (B, 3, H, W) uint8，归一化由模型内部完成
            "command": batched_command,  # (B, 4) one-hot float 张量
            "speed": batched_speed,  # (B,)
            "acceleration": batched_acceleration,  # (B,)
        }

        # --- 执行一次批量前向推理 ---
        with torch.no_grad():
            prediction = self._model(data)

        # --- 转换到 rig 坐标系，并批量整理航向 ---
        # CARLA: X+ 向前、Y+ 向右；Rig: X+ 向前、Y+ 向左
        waypoints_batch = prediction.pred_future_waypoints.cpu().numpy()  # (B, N, 2)
        waypoints_batch[:, :, 1] *= -1  # 翻转 Y 轴

        if prediction.pred_headings is not None:
            headings_batch = prediction.pred_headings.cpu().numpy()  # (B, N)
            headings_batch = headings_batch * -1  # 为坐标系转换翻转航向
        else:
            headings_batch = self._compute_headings_from_trajectory_batch(
                waypoints_batch
            )

        # --- Unpack per-sample results ---
        results: list[ModelPrediction] = []
        for i in range(batch_size):
            results.append(
                ModelPrediction(
                    trajectory_xy=waypoints_batch[i].copy(),
                    headings=headings_batch[i].copy(),
                )
            )
        return results
