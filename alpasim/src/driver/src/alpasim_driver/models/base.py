# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""轨迹预测模型的抽象基类。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, NamedTuple

import numpy as np
import torch
from PIL import Image


class DriveCommand(IntEnum):
    """标准化的驾驶指令枚举。

    这是驾驶器从路由/导航数据中确定的"语义"指令。
    每个模型通过 _encode_command() 将其转换为自己的格式。
    """

    LEFT = 0
    STRAIGHT = 1
    RIGHT = 2
    UNKNOWN = 3


class CameraFrame(NamedTuple):
    """单帧相机图像及其时间戳。"""

    timestamp_us: int  # 时间戳（微秒）
    image: np.ndarray  # HWC uint8 RGB 格式的图像数组


CameraImages = dict[str, list[CameraFrame]]
"""从相机ID到时序帧列表的映射（列表长度等于上下文长度）。"""


@dataclass
class PredictionInput:
    """单次轨迹预测所需的全部输入数据。

    服务器端始终填充所有字段，各模型仅读取自身所需的字段。
    """

    camera_images: CameraImages  # 各相机的时序帧图像
    command: DriveCommand  # 语义驾驶指令（左转/直行/右转等）
    speed: float  # 当前车速（米/秒）
    acceleration: float  # 当前加速度（米/秒²）
    ego_pose_history: list[Any]  # 自车历史位姿序列（list[PoseAtTime]）


@dataclass
class ModelPrediction:
    """统一的模型输出格式。"""

    trajectory_xy: np.ndarray  # (T, 2) 车身坐标系下各时刻的 x,y 偏移量
    headings: np.ndarray  # (T,) 车身坐标系下各时刻的航向角（弧度）
    reasoning_text: str | None = (
        None  # 可选的文本输出（例如因果链推理文字）
    )


class BaseTrajectoryModel(ABC):
    """轨迹预测模型的抽象基类。

    各模型接收原始相机图像并在内部完成所有预处理操作，包括：
    - 验证接收到的图像（相机名称、尺寸）
    - 缩放/裁剪至模型指定的输入尺寸
    - 如有需要，将多相机图像拼接
    - 应用模型特定的归一化方式（NeuroNCAP、ImageNet 等）

    每个模型实现 _encode_command() 方法，将标准 DriveCommand
    转换为自身所需的格式（VAM 与 Transfuser 使用不同的编码方式）。
    """

    @staticmethod
    def _compute_headings_from_trajectory_batch(
        trajectory_xy: np.ndarray,
    ) -> np.ndarray:
        """根据批量轨迹位置（车身坐标系）计算航向角。

        对每个路径点，航向角为从上一位置到当前位置的行驶方向。
        对第一个路径点，由于轨迹是相对自车的，前一位置取原点 (0, 0)。

        参数：
            trajectory_xy: 形状为 (B, N, 2) 的数组，表示车身坐标系下的 x,y 位置。

        返回：
            形状为 (B, N) 的航向角数组（弧度）。
        """
        # 构造"前一时刻"位置：第一个点的前一位置为原点
        prev = np.zeros_like(trajectory_xy)
        prev[:, 1:, :] = trajectory_xy[:, :-1, :]
        # 计算位移向量
        deltas = trajectory_xy - prev
        # 用 arctan2 将 (dy, dx) 转换为航向角
        return np.arctan2(deltas[:, :, 1], deltas[:, :, 0])

    @staticmethod
    def _compute_headings_from_trajectory(trajectory_xy: np.ndarray) -> np.ndarray:
        """根据单条轨迹位置（车身坐标系）计算航向角。

        这是 :meth:`_compute_headings_from_trajectory_batch` 的单轨迹封装版本。

        参数：
            trajectory_xy: 形状为 (N, 2) 的数组，表示车身坐标系下的 x,y 位置。

        返回：
            形状为 (N,) 的航向角数组（弧度）。
        """
        # 增加批次维度后调用批处理版本，再去掉批次维度
        return BaseTrajectoryModel._compute_headings_from_trajectory_batch(
            trajectory_xy[np.newaxis, ...]
        )[0]

    @staticmethod
    def _resize_and_center_crop(
        image: np.ndarray,
        target_height: int,
        target_width: int,
    ) -> np.ndarray:
        """将图像缩放至目标高度，并中心裁剪至目标宽度。

        参数：
            image: HWC uint8 格式的 numpy 数组
            target_height: 目标高度（像素）
            target_width: 目标宽度（像素）

        返回：
            缩放并裁剪后的图像，格式为 HWC uint8 numpy 数组。

        异常：
            ValueError: 若图像缩放后宽度仍小于目标宽度。
        """
        h, w = image.shape[:2]
        # 若已满足目标尺寸，直接返回原图
        if h == target_height and w == target_width:
            return image

        # 按高度等比缩放，保持宽高比
        pil_img = Image.fromarray(image)
        scale = target_height / h
        new_w = int(w * scale)
        pil_img = pil_img.resize((new_w, target_height), Image.Resampling.BILINEAR)

        # 若缩放后宽度超出目标宽度，则进行中心裁剪
        if new_w > target_width:
            left = (new_w - target_width) // 2
            pil_img = pil_img.crop((left, 0, left + target_width, target_height))
        elif new_w < target_width:
            raise ValueError(
                f"Image width {new_w} too small after resize, need {target_width}"
            )

        return np.array(pil_img)

    def _validate_cameras(
        self,
        camera_images: CameraImages,
    ) -> None:
        """验证接收到的相机图像是否符合预期配置。

        参数：
            camera_images: 来自 predict() 的字典——仅检查键（相机ID）。

        异常：
            ValueError: 若相机名称与预期的 camera_ids 不匹配。
        """
        received = set(camera_images.keys())
        expected = set(self.camera_ids)
        if received != expected:
            raise ValueError(
                f"{self.__class__.__name__} expects cameras {expected}, got {received}"
            )

    @classmethod
    @abstractmethod
    def from_config(
        cls,
        model_cfg: Any,
        device: torch.device,
        camera_ids: list[str],
        context_length: int | None,
        output_frequency_hz: int,
    ) -> "BaseTrajectoryModel":
        """从驾驶器配置创建模型实例。

        每个模型实现从通用参数集中提取所需参数。这是插件注册表使用的
        标准工厂接口——驾驶器调用此方法而非直接调用 __init__，
        从而实现在不修改驾驶器代码的前提下添加新模型。

        参数：
            model_cfg: 包含 checkpoint_path、device、tokenizer_path 等字段的
                ModelConfig 数据类。
            device: 用于推理的 Torch 设备。
            camera_ids: 按顺序排列的相机逻辑 ID 列表。
            context_length: 时序帧数量（None 表示使用模型默认值）。
            output_frequency_hz: 轨迹输出频率（Hz）。

        返回：
            已配置好的模型实例。
        """
        ...

    @abstractmethod
    def _encode_command(self, command: DriveCommand) -> Any:
        """将标准 DriveCommand 转换为模型特定的格式。

        各模型实现此方法以产生期望的编码：
        - VAM：返回整数（RIGHT=0，LEFT=1，STRAIGHT=2）
        - Transfuser：返回整数（LEFT=0，FORWARD=1，RIGHT=2，UNDEFINED=3）
        """
        pass

    @abstractmethod
    def predict(self, prediction_input: PredictionInput) -> ModelPrediction:
        """对单个输入生成轨迹预测。

        参数：
            prediction_input: 预测所需的全部观测数据，
                字段说明见 :class:`PredictionInput`。

        返回：
            包含轨迹和航向角的 ModelPrediction，坐标系为车身坐标系
            （x 轴朝前，y 轴朝左）。航向角必须始终提供——若模型
            不直接输出航向角，请调用 _compute_headings_from_trajectory()。

        异常：
            ValueError: 若 camera_images 的键与预期相机不匹配，
                或列表长度有误。
        """
        pass

    def predict_batch(
        self, prediction_inputs: list[PredictionInput]
    ) -> list[ModelPrediction]:
        """对一批输入生成轨迹预测。

        默认实现为逐个调用 :meth:`predict`。
        支持 GPU 批处理的模型应重写此方法，将张量堆叠后执行单次前向传播。

        参数：
            prediction_inputs: 预测输入列表。

        返回：
            与输入列表等长的 ModelPrediction 列表。
        """
        return [
            self.predict(prediction_input) for prediction_input in prediction_inputs
        ]

    @property
    @abstractmethod
    def camera_ids(self) -> list[str]:
        """按顺序排列的预期相机逻辑 ID 列表。"""
        pass

    @property
    def num_cameras(self) -> int:
        """相机数量，由 camera_ids 推导得出。"""
        return len(self.camera_ids)

    @property
    @abstractmethod
    def context_length(self) -> int:
        """所需的时序帧数（单帧模型为 1）。"""
        pass

    @property
    @abstractmethod
    def output_frequency_hz(self) -> int:
        """轨迹输出频率（Hz），例如 2 表示路径点间隔 0.5 秒。"""
        pass
