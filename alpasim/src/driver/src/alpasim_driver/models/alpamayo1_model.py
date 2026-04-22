# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""实现通用 driver 接口的 Alpamayo 1 封装。"""

from __future__ import annotations

import logging

import torch
from alpamayo_r1 import helper
from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1

from ..schema import ModelConfig

# 为兼容旧测试导入路径，继续从这里重导出基础实现。
from .alpamayo_base import (  # noqa: F401
    CAMERA_NAME_TO_INDEX,
    AlpamayoBaseModel,
    build_ego_history,
)

logger = logging.getLogger(__name__)


class Alpamayo1Model(AlpamayoBaseModel):
    """封装 Alpamayo 1，并适配到统一的 driver 模型接口。"""

    @classmethod
    def from_config(
        cls,
        model_cfg: ModelConfig,
        device: torch.device,
        camera_ids: list[str],
        context_length: int | None,
        output_frequency_hz: int,
    ) -> "Alpamayo1Model":
        """根据 driver 配置构造 `Alpamayo1Model` 实例。"""
        return cls(
            checkpoint_path=model_cfg.checkpoint_path,
            device=device,
            camera_ids=camera_ids,
            context_length=context_length or cls.DEFAULT_CONTEXT_LENGTH,
        )

    def __init__(
        self,
        checkpoint_path: str,
        device: torch.device,
        camera_ids: list[str],
        context_length: int = AlpamayoBaseModel.DEFAULT_CONTEXT_LENGTH,
        num_traj_samples: int = 1,
        top_p: float = 0.98,
        temperature: float = 0.6,
    ):
        """加载 Alpamayo 1 权重并初始化推理参数。

        Args:
            checkpoint_path: Alpamayo 1 权重路径或 HuggingFace 模型 ID。
            device: 推理使用的 torch 设备。
            camera_ids: 输入相机 ID 列表，支持多相机。
            context_length: 每个相机保留的时间上下文帧数，默认 4。
            num_traj_samples: 每次采样生成的轨迹条数。
            top_p: VLM 采样时使用的 top-p 参数。
            temperature: VLM 采样温度。
        """
        logger.info("Loading Alpamayo 1 checkpoint from %s", checkpoint_path)

        model = AlpamayoR1.from_pretrained(checkpoint_path, dtype=self.DTYPE).to(device)
        processor = helper.get_processor(model.tokenizer)

        self._init_common(
            model=model,
            processor=processor,
            helper_module=helper,
            device=device,
            camera_ids=camera_ids,
            context_length=context_length,
            num_traj_samples=num_traj_samples,
            top_p=top_p,
            temperature=temperature,
        )

    def _create_chat_message(self, image_frames: torch.Tensor) -> list:
        """按 Alpamayo 1 的消息格式构造多模态输入，不附带相机索引。"""
        return self._helper.create_message(image_frames.flatten(0, 1))
