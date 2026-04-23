"""Trainable Alpamayo 1.5 model — adds Stage 1 SFT forward() on top of the inference-only release."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import einops
import torch
from hydra.utils import instantiate
from safetensors.torch import load_file as load_safetensors_file
from transformers.utils import ModelOutput

from alpamayo1_5.models.base_model import (
    ReasoningVLA,
    TrajectoryFusionMixin,
    tokenize_history_trajectory,
    replace_pad_token,
    SPECIAL_TOKENS,
    IGNORE_INDEX,
)
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5, Alpamayo1_5Config


# ─── Future trajectory tokenization (same logic as R1) ──────────────

def tokenize_future_trajectory(tokenizer, traj_data: dict[str, Any], start_idx: int = 0) -> torch.Tensor:
    """Tokenize future trajectory.

    Args:
        tokenizer: DiscreteTrajectoryTokenizer
        traj_data: dict with ego_history_xyz/rot and ego_future_xyz/rot, each (B, n_traj, T, 3[or 3x3])
        start_idx: offset added to token indices

    Returns:
        (B, n_traj * tokens_per_future_traj)
    """
    assert "ego_future_xyz" in traj_data
    B = traj_data["ego_future_xyz"].shape[0]
    hist_xyz = traj_data["ego_history_xyz"].flatten(start_dim=0, end_dim=1)
    hist_rot = traj_data["ego_history_rot"].flatten(start_dim=0, end_dim=1)
    fut_xyz = traj_data["ego_future_xyz"].flatten(start_dim=0, end_dim=1)
    fut_rot = traj_data["ego_future_rot"].flatten(start_dim=0, end_dim=1)

    fut_idx = (
        tokenizer.encode(hist_xyz=hist_xyz, hist_rot=hist_rot, fut_xyz=fut_xyz, fut_rot=fut_rot)
        + start_idx
    )
    fut_idx = einops.rearrange(fut_idx, "(b n_traj) n -> b (n_traj n)", b=B)
    return fut_idx


# ─── Mixin that fuses both history and future tokens ─────────────────

class TrajectoryFusionWithFutureMixin(TrajectoryFusionMixin):
    def fuse_traj_tokens(
        self, input_ids: torch.Tensor, traj_data: dict[str, Any] | None = None
    ) -> torch.Tensor:
        if (
            traj_data is None
            or traj_data.get("ego_history_xyz") is None
            or traj_data.get("ego_history_rot") is None
        ):
            return input_ids

        has_future = "ego_future_xyz" in traj_data and traj_data["ego_future_xyz"] is not None
        attrs = self._validate_mixin_requirements(require_future=has_future)

        hist_idx = tokenize_history_trajectory(
            attrs["hist_traj_tokenizer"], traj_data, attrs["hist_token_start_idx"]
        )
        input_ids = replace_pad_token(input_ids, hist_idx, attrs["config"].traj_token_ids["history"])

        if has_future:
            future_idx = tokenize_future_trajectory(
                attrs["traj_tokenizer"], traj_data, attrs["future_token_start_idx"]
            )
            input_ids = replace_pad_token(
                input_ids, future_idx, attrs["config"].traj_token_ids["future"]
            )

        return input_ids


# ─── Checkpoint loader ──────────────────────────────────────────────

def _load_vlm_from_checkpoint(checkpoint_path: str, model: ReasoningVLA) -> ReasoningVLA:
    """Load vlm.* weights from an Alpamayo checkpoint directory."""
    checkpoint_dir = Path(checkpoint_path)
    index_path = checkpoint_dir / "model.safetensors.index.json"
    vlm_state_dict: dict[str, torch.Tensor] = {}

    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f).get("weight_map", {})

        shard_to_keys: defaultdict[str, list[str]] = defaultdict(list)
        for key, shard_name in weight_map.items():
            if key.startswith("vlm."):
                shard_to_keys[shard_name].append(key)

        for shard_name, keys in shard_to_keys.items():
            shard_sd = load_safetensors_file(str(checkpoint_dir / shard_name), device="cpu")
            for key in keys:
                if key in shard_sd:
                    vlm_state_dict[key] = shard_sd[key]

    if not vlm_state_dict:
        raise ValueError(f"No vlm.* tensors found in checkpoint: {checkpoint_dir}")

    # When DeepSpeed ZeRO-3 is active, model parameters are sharded as placeholders
    # with torch.Size([0]). We need to gather them before load_state_dict can work.
    sample_param = next(iter(model.parameters()))
    if hasattr(sample_param, "ds_tensor"):
        import deepspeed

        with deepspeed.zero.GatheredParameters(model.parameters(), modifier_rank=0):
            load_result = model.load_state_dict(vlm_state_dict, strict=False, assign=True)
    else:
        load_result = model.load_state_dict(vlm_state_dict, strict=False, assign=True)
    return model


# ─── Trainable model ────────────────────────────────────────────────

class TrainableAlpamayo1_5(Alpamayo1_5, TrajectoryFusionWithFutureMixin):
    """Alpamayo 1.5 with Stage 1 SFT training forward()."""

    def __init__(self, config, pretrained_modules=None, original_vocab_size=None, print_param_count=True):
        super().__init__(config, pretrained_modules, original_vocab_size)

    def _initialize_qwenvl3_vlm(self, config):
        """Override: create VLM with sdpa attention. Uses assign=True in load_state_dict to handle lazy-init params."""
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        vlm_config = Qwen3VLConfig.from_pretrained(
            config.vlm_name_or_path,
            attn_implementation="sdpa",
        )
        self.original_vocab_size = vlm_config.text_config.vocab_size
        vlm_config.text_config.vocab_size = config.vocab_size
        vlm_config.vocab_size = config.vocab_size
        self.vlm = Qwen3VLForConditionalGeneration(vlm_config)

    @classmethod
    def from_alpamayo_checkpoint(cls, checkpoint_path: str, vlm_name_or_path: str, **kwargs):
        """Load from Alpamayo 1.5 checkpoint directory."""
        checkpoint_config_path = Path(checkpoint_path) / "config.json"
        if not checkpoint_config_path.exists():
            raise FileNotFoundError(f"Missing config file: {checkpoint_config_path}")

        with checkpoint_config_path.open("r", encoding="utf-8") as f:
            checkpoint_config = json.load(f)

        config = instantiate(
            {
                "_target_": "alpamayo1_5.config.Alpamayo1_5Config",
                "_recursive_": False,
                "_convert_": "all",
                "vlm_name_or_path": vlm_name_or_path,
                "vlm_backend": checkpoint_config.get("vlm_backend", "qwenvl3"),
                "traj_tokenizer_cfg": checkpoint_config.get("traj_tokenizer_cfg"),
                "hist_traj_tokenizer_cfg": checkpoint_config.get("hist_traj_tokenizer_cfg"),
                "traj_vocab_size": checkpoint_config.get("traj_vocab_size"),
                "tokens_per_history_traj": checkpoint_config.get("tokens_per_history_traj"),
                "tokens_per_future_traj": checkpoint_config.get("tokens_per_future_traj"),
                "model_dtype": checkpoint_config.get("model_dtype", "bfloat16"),
                "attn_implementation": "sdpa",
                "min_pixels": checkpoint_config.get("min_pixels"),
                "max_pixels": checkpoint_config.get("max_pixels"),
                "add_special_tokens": checkpoint_config.get("add_special_tokens", True),
                "include_camera_ids": checkpoint_config.get("include_camera_ids", False),
                "include_frame_nums": checkpoint_config.get("include_frame_nums", False),
                "action_space_cfg": checkpoint_config.get("action_space_cfg"),
                "diffusion_cfg": checkpoint_config.get("diffusion_cfg"),
                "action_in_proj_cfg": checkpoint_config.get("action_in_proj_cfg"),
                "action_out_proj_cfg": checkpoint_config.get("action_out_proj_cfg"),
                "expert_cfg": checkpoint_config.get("expert_cfg"),
                "keep_same_dtype": checkpoint_config.get("keep_same_dtype", True),
                "expert_non_causal_attention": checkpoint_config.get("expert_non_causal_attention", True),
            }
        )

        pretrained_modules = {}
        if config.traj_tokenizer_cfg is not None:
            pretrained_modules["traj_tokenizer"] = instantiate(config.traj_tokenizer_cfg)

        model = cls(config, pretrained_modules=pretrained_modules or None)
        model = _load_vlm_from_checkpoint(checkpoint_path, model)
        return model

    def tie_weights(self, recompute_mapping=False, missing_keys=None, unexpected_keys=None):
        if hasattr(self.vlm, "tie_weights"):
            self.vlm.tie_weights()

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        if hasattr(self.vlm, "gradient_checkpointing_enable"):
            self.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs)
        else:
            raise ValueError(f"{self.vlm.__class__.__name__} does not support gradient checkpointing.")

    def gradient_checkpointing_disable(self):
        if hasattr(self.vlm, "gradient_checkpointing_disable"):
            self.vlm.gradient_checkpointing_disable()
        else:
            raise ValueError(f"{self.vlm.__class__.__name__} does not support gradient checkpointing.")

    @torch._dynamo.disable
    def _compute_next_token_loss(self, outputs, labels, labels_mask=None, token_mask=None):
        if labels_mask is None:
            labels_mask = torch.ones_like(labels, dtype=torch.bool)
        if labels_mask[:, 1:].sum() == 0:
            return torch.tensor(0.0, device=labels.device)

        shift_labels = labels[..., 1:]
        shift_logits = outputs.logits[..., :-1, :].clone()
        shift_labels = shift_labels[labels_mask[:, 1:]].contiguous()
        shift_logits = shift_logits[labels_mask[:, 1:]].contiguous().float()
        shift_labels = shift_labels.to(shift_logits.device)
        if token_mask is not None:
            shift_logits[..., ~token_mask] = torch.finfo(shift_logits.dtype).min
        loss = torch.nan_to_num(
            torch.nn.functional.cross_entropy(
                shift_logits, shift_labels, ignore_index=IGNORE_INDEX, reduction="mean"
            ),
            nan=0.0,
        )
        return loss

    def forward(
        self,
        tokenized_data: dict[str, Any],
        ego_history_xyz: torch.Tensor | None = None,
        ego_history_rot: torch.Tensor | None = None,
        ego_future_xyz: torch.Tensor | None = None,
        ego_future_rot: torch.Tensor | None = None,
        labels_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> ModelOutput:
        """Stage 1 SFT forward: discrete trajectory token prediction + CoC reasoning."""
        input_ids = tokenized_data.pop("input_ids")
        traj_data = {
            "ego_history_xyz": ego_history_xyz,
            "ego_history_rot": ego_history_rot,
            "ego_future_xyz": ego_future_xyz,
            "ego_future_rot": ego_future_rot,
        }
        input_ids = self.fuse_traj_tokens(input_ids, traj_data)

        labels = input_ids.clone()
        if labels_mask is not None:
            labels = torch.where(labels_mask, labels, IGNORE_INDEX)

        outputs = self.vlm(input_ids=input_ids, labels=labels, **tokenized_data)

        # Split loss: future trajectory tokens vs everything else
        losses = {}
        traj_mask = (
            (
                (labels >= self.future_token_start_idx)
                & (labels < self.future_token_start_idx + self.config.traj_vocab_size)
            )
            | (labels == self.special_token_ids["traj_future_start"])
            | (labels == self.special_token_ids["traj_future_end"])
        )
        losses["future_traj"] = self._compute_next_token_loss(outputs, labels, traj_mask)
        labels[traj_mask] = IGNORE_INDEX
        losses["others"] = self._compute_next_token_loss(outputs, labels, labels != IGNORE_INDEX)
        outputs.loss = sum(losses.values())

        return ModelOutput(loss=outputs.loss, logits=outputs.logits)
