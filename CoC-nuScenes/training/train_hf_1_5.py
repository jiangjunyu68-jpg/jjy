# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Alpamayo 1.5 SFT training entry point.

Requires PYTHONPATH to include:
  alpamayo/src          — alpamayo_r1.*
  alpamayo/finetune     — finetune.sft.trainer
  alpamayo1.5/src       — alpamayo1_5.*
  CoC-nuScenes          — trainable_1_5, processor_1_5, nuscenes_dataset, …

Example:
  PYTHONPATH=alpamayo/src:alpamayo/finetune:alpamayo1.5/src:CoC-nuScenes:$PYTHONPATH \\
  uv run CoC-nuScenes/train_hf_1_5.py \\
    --config-path=CoC-nuScenes/configs \\
    --config-name=sft_stage1_1_5 \\
    model.checkpoint_path=/path/to/Alpamayo-1.5-10B \\
    data.train_dataset.nuscenes_dir=/path/to/nuScenes-mini \\
    data.val_dataset.nuscenes_dir=/path/to/nuScenes-mini
"""

import os
from types import SimpleNamespace
from typing import Any

import hydra
import hydra.utils as hyu
import torch
from omegaconf import DictConfig, OmegaConf

from alpamayo_r1.common import logging, misc, config_utils, wandb_utils
from alpamayo_r1.common.logging import setup_logging
from finetune.sft.trainer import ReasoningVLA_Trainer, TrainingArguments

setup_logging()

logger = logging.RankedLogger("train_1_5", rank_zero_only=True)
logger.setLevel("INFO")


def _sanitize_config_dict(obj: Any) -> Any:
    """Recursively convert config values to plain Python types for OmegaConf compatibility."""
    if isinstance(obj, dict):
        return {k: _sanitize_config_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_config_dict(v) for v in obj]
    if isinstance(obj, torch.dtype):
        return str(obj)
    return obj


@hydra.main(version_base=None, config_path=None, config_name="config")
def train(cfg: DictConfig) -> None:
    """Main training entry point for Alpamayo 1.5 Stage 1 SFT."""
    misc.seed_everything(42)

    training_args = TrainingArguments(**OmegaConf.to_container(cfg.trainer, resolve=True))
    logger.info("Configs:\n" + misc.pformat(OmegaConf.to_container(cfg, resolve=True)))

    model = hyu.instantiate(cfg.model, _convert_="partial")

    # Convert PretrainedConfig to SimpleNamespace — Hydra can't recursively instantiate it,
    # and downstream code uses dot-notation (model_config.vlm_name_or_path, etc.)
    model_cfg = SimpleNamespace(**_sanitize_config_dict(model.config.to_dict()))
    # Merge Hydra model config fields (e.g. max_pixels) into model_cfg for processor use
    for k, v in OmegaConf.to_container(cfg.model, resolve=True).items():
        if k != "_target_" and not hasattr(model_cfg, k):
            setattr(model_cfg, k, v)

    train_dataset = hyu.instantiate(
        cfg.data.train_dataset, _convert_="partial", model_config=model_cfg
    )
    eval_dataset = hyu.instantiate(
        cfg.data.val_dataset, _convert_="partial", model_config=model_cfg
    )
    collate_fn = hyu.instantiate(
        cfg.data.collate_fn, _convert_="partial", model_config=model_cfg
    )

    callbacks = []
    for cb_name, cb_cfg in cfg.callbacks.items():
        logger.info(f"Initializing callback {cb_name}")
        callbacks.append(hyu.instantiate(cb_cfg, _convert_="partial"))

    trainer = ReasoningVLA_Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_fn,
        callbacks=callbacks,
    )

    if cfg.trainer.get("deepspeed") is not None:
        # Keep fp32 for trajectory encoder even under DeepSpeed bf16 training
        ds_config = trainer.accelerator.state.deepspeed_plugin.hf_ds_config
        ds_config._dtype = torch.float32

    if cfg.get("wandb") is not None:
        wandb_utils.init_wandb(**cfg.wandb)

    if trainer.is_world_process_zero():
        config_utils.save_config(
            cfg,
            os.path.join(cfg.paths.output_dir, "config.yaml"),
            resolve_paths=True,
            include_hydra_config=True,
        )

    trainer.train()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    train()
