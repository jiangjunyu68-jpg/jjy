"""Tests for NuScenesLoader output format compatibility with PAI loader."""

import sys
from pathlib import Path

import pytest
import torch

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.nuscenes_loader import NuScenesLoader

WORKSPACE = Path(__file__).resolve().parent.parent.parent
NUSCENES_DIR = str(WORKSPACE / "nuScenes-mini")


@pytest.fixture(scope="module")
def loader():
    return NuScenesLoader(dataroot=NUSCENES_DIR, version="v1.0-mini")


@pytest.fixture(scope="module")
def sample_data(loader):
    scene = loader._scenes[0]
    first_token = scene["first_sample_token"]
    return loader.load_sample(first_token)


def test_required_keys(sample_data):
    expected_keys = {
        "image_frames",
        "camera_indices",
        "ego_history_xyz",
        "ego_history_rot",
        "ego_future_xyz",
        "ego_future_rot",
        "relative_timestamps",
        "absolute_timestamps",
        "t0_us",
        "clip_id",
    }
    assert set(sample_data.keys()) == expected_keys


def test_image_frames_shape_and_dtype(sample_data):
    imgs = sample_data["image_frames"]
    assert isinstance(imgs, torch.Tensor)
    assert imgs.dtype == torch.uint8
    # (N_cameras, num_frames, 3, H, W)
    assert imgs.dim() == 5
    assert imgs.shape[2] == 3  # RGB
    assert imgs.shape[0] == 3  # 3 cameras (CAM_FRONT_LEFT, CAM_FRONT, CAM_FRONT_RIGHT)
    assert imgs.shape[1] == 4  # 4 frames


def test_camera_indices_sorted(sample_data):
    ci = sample_data["camera_indices"]
    assert isinstance(ci, torch.Tensor)
    assert ci.dtype == torch.int64
    assert torch.all(ci == torch.sort(ci)[0]), f"Camera indices not sorted: {ci}"


def test_ego_shapes(sample_data):
    for key in ("ego_history_xyz", "ego_future_xyz"):
        t = sample_data[key]
        assert isinstance(t, torch.Tensor)
        assert t.dtype == torch.float32
        assert t.shape[-1] == 3
    for key in ("ego_history_rot", "ego_future_rot"):
        t = sample_data[key]
        assert isinstance(t, torch.Tensor)
        assert t.dtype == torch.float32
        assert t.shape[-2:] == (3, 3)


def test_ego_history_length(sample_data):
    assert sample_data["ego_history_xyz"].shape[-2] == 16


def test_ego_future_length(sample_data):
    assert sample_data["ego_future_xyz"].shape[-2] == 64


def test_timestamps_shape(sample_data):
    rt = sample_data["relative_timestamps"]
    at = sample_data["absolute_timestamps"]
    assert rt.dtype == torch.float32
    assert at.dtype == torch.int64
    assert rt.shape == at.shape
    assert rt.shape[0] == 3  # 3 cameras
    assert rt.shape[1] == 4  # 4 frames


def test_relative_timestamps_non_negative(sample_data):
    rt = sample_data["relative_timestamps"]
    assert torch.all(rt >= 0), "Relative timestamps should be non-negative"


def test_t0_us(sample_data):
    assert isinstance(sample_data["t0_us"], int)
    assert sample_data["t0_us"] > 0


def test_clip_id(sample_data):
    assert isinstance(sample_data["clip_id"], str)
    assert len(sample_data["clip_id"]) > 0


def test_trajectory_reasonable(loader):
    """Future trajectory displacement should be reasonable for driving speeds."""
    for scene in loader._scenes:
        token = scene["first_sample_token"]
        data = loader.load_sample(sample_token=token)
        fut = data["ego_future_xyz"]  # (1, 1, 64, 3) or (1, 64, 3) after squeeze
        # Total displacement over 6.4s
        total_disp = torch.norm(fut[..., -1, :] - fut[..., 0, :]).item()
        # At 5-25 m/s, 6.4s displacement is 30-160m
        assert total_disp < 300, f"Unreasonable displacement {total_disp:.1f}m for sample {token[:8]}"
        break  # just test one scene


def test_batch_of_samples(loader):
    """Load multiple samples without errors."""
    scene = loader._scenes[0]
    token = scene["first_sample_token"]
    count = 0
    while token and count < 5:
        data = loader.load_sample(sample_token=token)
        assert data["image_frames"].shape[0] == 3
        # Walk to next sample
        for s in loader._samples:
            if s["token"] == token:
                token = s["next"]
                break
        count += 1
    assert count == 5
