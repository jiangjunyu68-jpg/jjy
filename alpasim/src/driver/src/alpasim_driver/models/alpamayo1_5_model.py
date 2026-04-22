# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""实现通用 driver 接口的 Alpamayo 1.5 封装。"""

from __future__ import annotations

import logging
from typing import Any

import torch
from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

from ..schema import ModelConfig
from .alpamayo_base import CAMERA_NAME_TO_INDEX, AlpamayoBaseModel

logger = logging.getLogger(__name__)


class Alpamayo15Model(AlpamayoBaseModel):
    """封装 Alpamayo 1.5，并适配到统一的 driver 模型接口。

    相比 Alpamayo 1，这个版本额外支持：
    - 通过 ``helper.create_message(frames, camera_indices)`` 显式传入相机索引
    - 可选的 classifier-free guidance 导航采样
      （``sample_trajectories_from_data_with_vlm_rollout_cfg_nav``）
    """

    @classmethod
    def from_config(
        cls,
        model_cfg: ModelConfig,
        device: torch.device,
        camera_ids: list[str],
        context_length: int | None,
        output_frequency_hz: int,
    ) -> "Alpamayo15Model":
        """根据 driver 配置构造 `Alpamayo15Model` 实例。"""
        return cls(
            checkpoint_path=model_cfg.checkpoint_path,
            device=device,
            camera_ids=camera_ids,
            context_length=context_length or cls.DEFAULT_CONTEXT_LENGTH,
            use_classifier_free_guidance_nav=model_cfg.use_classifier_free_guidance_nav,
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
        use_classifier_free_guidance_nav: bool = False,
    ):
        """加载 Alpamayo 1.5 权重并初始化推理参数。

        Args:
            checkpoint_path: Alpamayo 1.5 权重路径或 HuggingFace 模型 ID。
            device: 推理使用的 torch 设备。
            camera_ids: 输入相机 ID 列表，支持多相机。
            context_length: 每个相机保留的时间上下文帧数，默认 4。
            num_traj_samples: 每次采样生成的轨迹条数。
            top_p: VLM 采样时使用的 top-p 参数。
            temperature: VLM 采样温度。
            use_classifier_free_guidance_nav: 为 `True` 时启用 classifier-free guidance
                导航采样，显存需求约 60 GB，高于标准模式的约 40 GB。
        """
        logger.info("Loading Alpamayo 1.5 checkpoint from %s", checkpoint_path)

        model = Alpamayo1_5.from_pretrained(checkpoint_path, dtype=self.DTYPE).to(
            device
        )
        processor = helper.get_processor(model.tokenizer)

        self._use_classifier_free_guidance_nav = use_classifier_free_guidance_nav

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

        if use_classifier_free_guidance_nav:
            logger.info("CFG nav sampling enabled (requires ~60 GB VRAM)")

    def _create_chat_message(self, image_frames: torch.Tensor) -> list:
        """按 Alpamayo 1.5 约定构造包含相机索引的多模态消息。"""
        # 先按相机索引排序，保证这里与图像预处理阶段使用同一相机顺序。
        sorted_camera_ids = sorted(
            self._camera_ids, key=lambda cam_id: CAMERA_NAME_TO_INDEX[cam_id]
        )
        camera_indices = torch.tensor(
            [CAMERA_NAME_TO_INDEX[cam_id] for cam_id in sorted_camera_ids]
        )

        return self._helper.create_message(image_frames.flatten(0, 1), camera_indices)

    def _run_inference(
        self, model_inputs: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """执行模型推理，并按配置决定是否走 CFG 导航采样分支。"""
        if self._use_classifier_free_guidance_nav:
            return self._model.sample_trajectories_from_data_with_vlm_rollout_cfg_nav(
                data=model_inputs,
                top_p=self._top_p,
                temperature=self._temperature,
                num_traj_samples=self._num_traj_samples,
                return_extra=True,
            )
        return super()._run_inference(model_inputs)
