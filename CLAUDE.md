# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Workspace Structure

This workspace contains three related projects for autonomous driving research:

- **`alpasim/`** — Modular AV simulation platform (microservices, gRPC, Python). The main active codebase.
- **`alpamayo/`** — Alpamayo 1 (R1) VLA driving policy model: inference code, SFT fine-tuning, and RL post-training.
- **`Alpamayo-1.5-10B/`** — Pre-trained model weights only (safetensors). No source code.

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
