# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Workspace Structure

This workspace contains several related projects for autonomous driving research:

- **`alpasim/`** — Modular AV simulation platform (microservices, gRPC, Python). The main active codebase.
- **`alpamayo/`** — Alpamayo 1 (R1) VLA driving policy model: inference code, SFT fine-tuning, and RL post-training.
- **`alpamayo1.5/`** — Alpamayo 1.5 VLA model (inference only): adds RL post-training, navigation conditioning, VQA, and variable camera count support.
- **`Alpamayo-1.5-10B/`** — Pre-trained model weights only (safetensors). No source code.
- **`nuScenes-mini/`** — nuScenes v1.0-mini dataset (sensor data, CAN bus, maps). No code.
- **`readme/`** — Chinese documentation for AlpaSim architecture, pipeline, and reproduction tutorials.

## AlpaSim (`alpasim/`)

### Build & Run Commands

```bash
# Environment setup (must be sourced, not executed)
source setup_local_env.sh

# Run all tests
uv run pytest

# Run tests for a specific module
uv run --project src/runtime pytest src/runtime/tests

# Run a single test
uv run pytest src/runtime/tests/test_<name>.py::test_function_name

# Static checks (black, isort, flake8, mypy, license headers)
pre-commit run --all-files

# After changing .proto files
cd src/grpc && uv run compile-protos

# Run simulation locally (from repo root)
uv run alpasim_wizard deploy=local topology=1gpu driver=vavam wizard.log_dir=./my_run

# Rebuild Rust bindings after editing src/utils_rs/
uv pip install --force-reinstall -e src/utils_rs
```

### Architecture

AlpaSim is a collection of microservices communicating via gRPC. The **runtime** is the central orchestrator — it drives the simulation loop, issues calls to all other services, and produces logs. Services can be replicated for horizontal scaling.

**Data flow:** Wizard (config/launch) → Runtime (world state) → Trafficsim (non-ego actors) + NRE (camera frames) → Driver (ego policy → trajectory) → Controller (vehicle dynamics → egomotion) → Physics (ground constraints) → Runtime (log + repeat). Eval runs post-hoc on logs.

**Key modules under `src/`:**
- `runtime/` — Simulation loop orchestrator, world state management, logging
- `driver/` — Ego vehicle policy service (wraps Alpamayo, TransFuser, VaVAM, etc.)
- `controller/` — Vehicle controller and dynamics model
- `physics/` — Ground-mesh interaction constraints
- `eval/` — Post-simulation metric computation from logs
- `grpc/` — gRPC protocol definitions and generated code
- `wizard/` — Configuration and deployment orchestration (Hydra-based)
- `utils/` — Shared utilities (coordinate transforms, geometry)
- `utils_rs/` — Rust-based performance-critical utilities (compiled via maturin/uv)
- `plugins/` — Plugin system for extensibility

### Coordinate Frames

Four primary frames are used throughout. Variable names must indicate the frame:

- **`local`** — Inertial ENU frame, fixed per scenario
- **`rig`** — Body-fixed frame: x-forward, y-left, z-up, origin at rear axle ground projection
- **`aabb`** — Body-fixed frame at center of object bounding box (same orientation as rig)
- **`ecef`** — Earth-Centered, Earth-Fixed (WGS84)

Naming convention: `position_object_in_local`, `rotation_local_to_rig`, `pose_ego_rig_to_aabb`. Transforms follow active convention — "A to B" moves a quantity from frame A to frame B. See CONTRIBUTING.md for detailed examples.

### gRPC Service Frame Conventions

- **Driver**: receives noised trajectory in `local` frame; returns poses in (noisy) `local` frame
- **Controller**: expects `rig`-frame reference trajectory; returns future `local→rig` poses
- **Physics/Trafficsim**: all communication in `local→AABB` transforms
- **Sensorsim**: rig trajectory in `local` frame + per-camera `rig→sensor` calibration

### Coding Conventions

- Python formatting: black + isort (profile black) + flake8 (max line length 120)
- mypy type checking on `src/wizard/` (config in `mypy.ini`)
- License headers required on all `.py` files (auto-inserted by pre-commit)
- Each `src/` subdirectory is an independent uv workspace member with its own `pyproject.toml`
- Use `uv run` instead of activating virtualenvs directly
- Commits: imperative mood, rebase onto `main` before submitting, force-push after rebase is expected

## Alpamayo 1 (`alpamayo/`)

### Environment & Commands

```bash
# Setup
uv venv ar1_venv && source ar1_venv/bin/activate
uv sync --active

# Quick inference test (downloads ~22GB model weights)
python src/alpamayo_r1/test_inference.py
```

### Architecture

A Vision-Language-Action (VLA) model with Chain-of-Causation (CoC) reasoning. Built on a Cosmos-Reason backbone with a diffusion-based action decoder. Produces 6.4s trajectory (64 waypoints at 10Hz) + reasoning traces.

**Key source paths:** `src/alpamayo_r1/models/` (model components), `src/alpamayo_r1/diffusion/` (trajectory decoder), `src/alpamayo_r1/action_space/`, `src/alpamayo_r1/geometry/`. Fine-tuning in `finetune/sft/` (SFT) and `finetune/rl/` (RL post-training via Cosmos-RL).

- Requires Python 3.12, GPU with ≥24GB VRAM
- Uses Flash Attention 2 by default; fallback: `config.attn_implementation = "sdpa"`
- Code formatting: ruff (line length 100)

## Alpamayo 1.5 (`alpamayo1.5/`)

### Environment & Commands

```bash
uv venv a1_5_venv && source a1_5_venv/bin/activate
uv sync --active

# Quick inference test (downloads ~22GB model weights from HuggingFace)
python src/alpamayo1_5/test_inference.py
```

### Architecture

Inference-only release of the Alpamayo 1.5 VLA model. Upgraded from Alpamayo 1 with: RL post-training, navigation conditioning, general VQA, and flexible multi-camera support. Built on a Cosmos-Reason backbone with flow-matching action decoder.

**Key source paths:** `src/alpamayo1_5/models/` (model components), `src/alpamayo1_5/diffusion/` (trajectory decoder via flow matching), `src/alpamayo1_5/action_space/`, `src/alpamayo1_5/geometry/`.

**Notebooks:** `inference.ipynb`, `inference_cam_num.ipynb` (variable camera count), `inference_nav.ipynb` (navigation conditioning), `inference_vqa.ipynb` (visual Q&A).

- Requires Python 3.12, GPU with 24–60GB VRAM depending on sampling config
- Build system: `uv_build`; core deps: `torch==2.8.0`, `transformers==4.57.1`, `flash-attn`, `physical-ai-av==0.2.0`
- Model weights gated on HuggingFace: `nvidia/Alpamayo-1.5-10B`
- No training code (inference only); use Alpamayo 1 for SFT/RL training

### Integration with AlpaSim

Alpamayo 1.5 can be plugged into AlpaSim as a driver policy:
```bash
uv run alpasim_wizard deploy=local topology=1gpu driver=alpamayo1_5 ...
```
See `readme/命令.md` for full commands with scene IDs and HF offline config.

## nuScenes Mini → PAI-compatible CoC Dataset

**Goal:** Convert nuScenes v1.0-mini into a PAI (Physical AI AV)-compatible format with Chain-of-Causation labels, for use in Alpamayo SFT and RL fine-tuning.

### Background

- **Alpamayo SFT** expects data in PAI format (Physical AI AV's `local_dir + chunk_ids` structure). See `alpamayo/docs/FINETUNE_SFT.md`.
- **Alpamayo RL** requires a dataset in PAI format. See `alpamayo/finetune/rl/README.md`.
- **Current SFT recipe defaults to trajectory supervision only** — the default `vla_processor.yaml` has `label_components: ["traj_future"]` and does not expose CoC text. See [NVlabs/alpamayo#68](https://github.com/NVlabs/alpamayo/issues/68). CoC SFT requires modifying the processor and sequence construction.
- **RL reward** defaults to trajectory-only (ADE + comfort). CoC RL requires adding reasoning quality, reasoning-action consistency, and trajectory/safety rewards.
- Official SFT example uses **8x H100 80GB**; RL local config requires **>=5x 80GB GPUs**.

### Original nuScenes-mini Structure

- `samples/` — sensor data: 6 camera views, `LIDAR_TOP`, 5 radar channels
- `sweeps/` — denser temporal sampling of the same sensors
- `can_bus/` — CAN bus signals (IMU, pose, route, steering)
- `maps/` — map data layers
- `v1.0-mini/` — metadata JSONs (scenes, samples, categories, etc.)

### PAI SFT Minimum Required Fields

The official SFT example downloads these from PAI:
- 4 camera image sequences (mp4 + timestamp parquet)
- `camera_intrinsics`
- `sensor_extrinsics`
- `egomotion`

For each nuScenes sample, the converted data must include:
- `clip_id` / `sample_id`
- Multi-camera image sequences (at minimum 4 of 6 cameras)
- Per-frame timestamps
- Camera intrinsics
- Vehicle-to-camera extrinsics
- Ego motion history
- Ego future trajectory (6.4s, 64 waypoints at 10Hz, in ego frame)
- Vehicle dimensions (optional geometry info)

### CoC Label Structure (from paper)

Each sample should carry structured CoC labels:
- `longitudinal_decision` — e.g. "decelerate", "maintain speed"
- `lateral_decision` — e.g. "keep lane", "change lane left"
- `critical_components` — structured JSON of causal factors from the history window
- `coc_trace` — natural language reasoning trace

The CoC pipeline (from paper):
1. Select clips where a driving decision actually occurred
2. Select keyframe / keyframe range
3. Label critical components from history (must be observable, no future leakage)
4. Determine driving decision from history + future
5. Compose into CoC trace

For nuScenes mini, start with ~5 scene types: following deceleration, red-light stop, pedestrian yield, lane change preparation, obstacle detour.

### Implementation Plan

**Step 1: PAI-compatible nuScenes mini subset**
- Write a nuScenes loader that outputs fields matching the PAI loader's expected dictionary format
- Do NOT need to repackage into PAI's chunk/zip format — just match the field schema
- This lets official SFT code eat the data without modification

**Step 2: Add CoC labels**
- Apply paper's decision / critical components / trace structure
- Start with VLM-assisted auto-labeling, then human review
- Validate format with a small sample first

**Step 3: Modify SFT processor for CoC supervision**
- Update sequence construction to: `[observation, egomotion, CoC reasoning, trajectory]`
- Update loss mask so the model actually learns CoC text (not just trajectory)
- Code locations: `alpamayo/finetune/sft/`, `alpamayo/src/alpamayo_r1/processor/`

**Step 4: Extend RL reward**
- Add reasoning quality reward
- Add reasoning-action consistency reward
- Keep trajectory / safety reward
- Reasoning text is available in rollout completion before `<|cot_end|>` tag
- Code location: `alpamayo/finetune/rl/`

## Documentation (`readme/`)

Chinese documentation for the AlpaSim ecosystem:
- `功能说明.md` — Full module/feature documentation
- `alpasim_modules_explained_zh.md` — Architecture deep-dive (uv workspace, gRPC, plugins)
- `alpasim_pipeline_zh.md` — End-to-end pipeline walkthrough
- `alpasim_repro_tutorial_zh.md` — Local reproduction tutorial
- `deep-research-report.md` — CoC implementation, PhysicalAI dataset integration
- `命令.md` — Commands for running Alpamayo 1.5 as an AlpaSim driver
