"""Dataset class that wraps NuScenesLoader, compatible with PAIDataset interface."""

from types import SimpleNamespace
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from .nuscenes_loader import NuScenesLoader


class NuScenesDataset(Dataset):
    """Drop-in replacement for PAIDataset using nuScenes data.

    Output format matches PAIDataset exactly, so the SFT training pipeline
    (processor -> collation -> model forward) works without modification.
    """

    def __init__(
        self,
        nuscenes_dir: str,
        version: str = "v1.0-mini",
        camera_channels: list[str] | None = None,
        num_history_steps: int = 16,
        num_future_steps: int = 64,
        time_step: float = 0.1,
        num_frames: int = 4,
        coc_events_path: str | None = None,
        model_config: Any | None = None,
        vla_preprocess_args: dict | None = None,
    ):
        self.loader = NuScenesLoader(
            dataroot=nuscenes_dir,
            version=version,
            num_history_steps=num_history_steps,
            num_future_steps=num_future_steps,
            time_step=time_step,
            camera_channels=camera_channels,
            num_frames=num_frames,
        )

        if coc_events_path:
            self.loader.load_coc_events(coc_events_path)

        # Collect all sample tokens across all scenes
        self.sample_tokens: list[str] = []
        for scene in self.loader._scenes:
            token = scene["first_sample_token"]
            while token:
                self.sample_tokens.append(token)
                for s in self.loader._samples:
                    if s["token"] == token:
                        token = s["next"]
                        break
                else:
                    break

        # Wire up VLA preprocessor (same pattern as PAIDataset)
        self.vla_preprocess_func = None
        if vla_preprocess_args is not None:
            # Convert model_config dict to SimpleNamespace so Hydra won't recursively
            # instantiate nested configs (e.g. diffusion_cfg, action_space_cfg).
            mc = SimpleNamespace(**model_config) if isinstance(model_config, dict) else model_config
            self.vla_preprocess_func = instantiate(vla_preprocess_args, model_config=mc, _recursive_=False)

    def __len__(self) -> int:
        return len(self.sample_tokens)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample_token = self.sample_tokens[idx]
        sample_data = self.loader.load_sample(sample_token)

        # Squeeze leading batch dim on ego tensors, matching PAIDataset behavior
        for key in ("ego_history_xyz", "ego_history_rot", "ego_future_xyz", "ego_future_rot"):
            if sample_data[key].dim() > 2:
                sample_data[key] = sample_data[key].squeeze(0)

        # Default CoC fields for samples without annotations
        if "cot" not in sample_data:
            sample_data["cot"] = "Maintain current driving state."
            sample_data["meta_action_strings"] = "cruising / lane_keeping"
            sample_data["label_components"] = ["cot", "traj_future"]

        if self.vla_preprocess_func is not None:
            sample_data["tokenized_data"] = self.vla_preprocess_func(data=sample_data)

        return sample_data
