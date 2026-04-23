# CLAUDE.md

## 项目概览

自动驾驶研究工作空间，核心项目：

| 目录 | 说明 |
|------|------|
| `alpasim/` | 模块化 AV 仿真平台（微服务、gRPC、Python） |
| `alpamayo/` | Alpamayo 1 (R1) VLA 模型：推理 + SFT + RL 训练 |
| `alpamayo1.5/` | Alpamayo 1.5 VLA 模型：仅推理，支持导航、VQA、可变相机数 |
| `Alpamayo-1.5-10B/` | 预训练权重（safetensors），无源码 |
| `nuScenes-mini/` | nuScenes v1.0-mini 数据集，无代码 |
| `CoC-nuScenes/` | nuScenes → PAI CoC 数据集转换项目（工作中） |
| `docs/` | 中文文档（架构、流水线、教程） |

## 文件查找约定

**查找文件时先读 `INDEX.md`，根据索引定位文件路径，不要直接全局搜索。** `INDEX.md` 记录各模块的关键文件路径及简要说明。

---

## Alpamayo 论文方法摘要

论文：*Alpamayo: Simulation-Augmented Generation, Annotation, and Benchmarking for Autonomous Driving* (v2, 2025.11)

### 模型架构

Cosmos-Reason1-10B（VLM backbone）+ 双头 action 输出：
- **离散动作头**（In-context Imitation Learning）：将连续轨迹（6.4s × 10Hz = 64 waypoints）编码为离散 token，与视觉/文本 token 自回归拼接。强化 diffusion action expert 的监督信号。
- **连续动作头**（Diffusion Action Expert）：基于 DiT 的 diffusion head，以 VLM 的 latent embedding 为条件，输出连续位姿序列。推理时用 `DPM++ 2M` karras（8 步），生成 512 条轨迹后选优。

推理阶段融合：轨迹相似度 43% + 物理可行性（碰撞、出界）57%。

### Chain-of-Causation (CoC) 标注流程

5 步因果推理标注，仅依赖 2s history 观测，不泄漏未来信息：

1. **策略选择** — 决定本窗口是否包含有意义的驾驶决策
2. **关键帧选择** — 定位决策发生的时间范围
3. **关键因果因素标注** — 从 history 中提取结构化因果因素（感知检测、ego 状态、场景背景）
4. **驾驶决策推断** — 基于 history + future 确定纵向（减速/加速/保持/停车）和横向（保持车道/换道）决策
5. **CoC trace 组合** — 拼接为自然语言推理链，格式：`{observation} -> {reasoning} -> {driving decision}`

支持 5 种策略子集 + 混合策略。在 AIM（reasoning accuracy）指标上：LLM 蒸馏 > GPT-4o 两阶段 > 人工标注（受标注者疲劳影响）。

### 训练流程

- **SFT Stage 1**：冻结视觉编码器 + diffusion action expert，训练 LLM backbone（离散轨迹 token 预测 + CoC reasoning）
- **SFT Stage 2**：冻结 Stage 1 权重，训练 diffusion action expert（连续轨迹回归）
- **RL（GRPO）**：512 条轨迹 rollout → 二值评分 → 标准化优势 → GRPO 更新 backbone 与 action expert
  - 奖励 = 0.41 × L2 轨迹 + 0.27 × 速度偏差 + 0.16 × 碰撞惩罚 + 0.16 × 舒适度（加速度/偏航/jerk）
  - 300 步内收敛，5×H100 80GB

### 评测

CARLA Leaderboard 2.0 Town05 Short/Long routes。CoC 蒸馏 SFT + RL 后训练：Town05-Long DRPS 从 14.83→31.05（+109%）。

---

## AlpaSim (`alpasim/`)

### 常用命令

```bash
source setup_local_env.sh         # 环境初始化（必须 source）
uv run pytest                     # 全量测试
uv run pytest src/runtime/tests/test_<name>.py::test_func  # 单测
pre-commit run --all-files        # 静态检查
cd src/grpc && uv run compile-protos  # 修改 .proto 后重新生成
uv run alpasim_wizard deploy=local topology=1gpu driver=vavam  # 本地仿真
```

### 架构

微服务 gRPC 通信，runtime 为中央编排器。

**数据流：** Wizard → Runtime → Trafficsim + NRE → Driver → Controller → Physics → Runtime（循环）

**坐标系：** `local`(ENU) / `rig`(车体) / `aabb`(包围盒) / `ecef`(WGS84)。变量命名格式：`position_object_in_local`。

### 编码规范

- Python：black + isort + flake8（行宽 120）+ mypy（`src/wizard/`）
- License header 必须
- `uv run` 代替手动激活 venv
- Commit 使用祈使语气，rebase 后 force-push

---

## Alpamayo 1 (`alpamayo/`)

**环境：** `uv venv ar1_venv && source ar1_venv/bin/activate && uv sync --active`

**推理测试：** `python src/alpamayo_r1/test_inference.py`（下载 ~22GB 权重）

**关键路径：**
- 模型：`src/alpamayo_r1/models/`
- Diffusion：`src/alpamayo_r1/diffusion/`
- 动作空间：`src/alpamayo_r1/action_space/`
- SFT：`finetune/sft/`
- RL：`finetune/rl/`
- Processor：`src/alpamayo_r1/processor/`

**要求：** Python 3.12，≥24GB VRAM，Flash Attention 2（fallback: sdpa），ruff 格式化

---

## Alpamayo 1.5 (`alpamayo1.5/`)

**环境：** `uv venv a1_5_venv && source a1_5_venv/bin/activate && uv sync --active`

**推理测试：** `python src/alpamayo1_5/test_inference.py`

**相比 1.0 升级：** RL 后训练、导航条件、VQA、可变相机数。使用 flow-matching（连续 rectified flow）替代离散 diffusion。

**集成到 AlpaSim：** `uv run alpasim_wizard deploy=local topology=1gpu driver=alpamayo1_5 ...`（详见 `docs/命令.md`）

**要求：** 24–60GB VRAM，torch==2.8.0，权重：`nvidia/Alpamayo-1.5-10B`（HuggingFace gated）

---

## nuScenes → PAI CoC 数据集

### 背景

- SFT/RL 训练代码期望 PAI（Physical AI AV）格式数据
- 当前公开 SFT 默认只做轨迹监督（`label_components: ["traj_future"]`），不暴露 CoC text（见 [alpamayo#68](https://github.com/NVlabs/alpamayo/issues/68)）
- RL 默认 reward 仅为轨迹 + 舒适度，无 reasoning 评分
- 硬件：SFT 需 8×H100 80GB，RL 需 ≥5×H100 80GB

### PAI 格式最小字段

每个样本需包含：多相机图像序列（≥4 个相机）+ `camera_intrinsics` + `sensor_extrinsics` + `egomotion` + 未来轨迹（6.4s/64 waypoints/10Hz, ego frame）+ `clip_id` + 时间戳

### CoC 标签结构

- `longitudinal_decision` / `lateral_decision`
- `critical_components`（结构化 JSON）
- `coc_trace`（自然语言推理链）

### 实施步骤

1. **PAI-compatible loader** — nuScenes loader 输出与 PAI loader 一致的字段字典，无需重打包为 chunk/zip
2. **CoC 标注** — 5 类场景（跟车减速、红灯停车、行人让行、变道准备、障碍绕行），VLM 辅助 + 人工复核
3. **修改 SFT processor** — 序列构造改为 `[observation, egomotion, CoC reasoning, trajectory]`，修改 loss mask 学习 CoC text
4. **扩展 RL reward** — 增加 reasoning quality + reasoning-action consistency reward

---

## CoC-nuScenes SFT 训练（工作中）

### 文件结构

```
CoC-nuScenes/
├── data/
│   ├── nuscenes_loader.py      # NuScenesLoader，PAI-compatible 格式输出
│   └── nuscenes_dataset.py     # NuScenesDataset，PAIDataset drop-in replacement
├── processor/
│   ├── constants.py             # 相机索引 → 显示名称映射
│   ├── conversation_1_5.py     # Conversation 模板，支持 cot
│   ├── get_label_mask_1_5.py   # Label mask for cot + traj_future
│   └── processor_1_5.py        # Processor，支持 cot + traj_future
├── model/
│   └── trainable_1_5.py        # TrainableAlpamayo1_5：Stage 1 SFT forward()
├── training/
│   └── train_hf_1_5.py         # 训练入口（Hydra + HF Trainer）
├── annotation/
│   └── auto_annotate.py        # CoC 自动标注（vLLM + Qwen3-VL）
├── configs/
│   ├── sft_stage1_1_5.yaml     # Stage 1 SFT 配置
│   ├── sft_base_1_5.yaml       # 基础训练配置
│   ├── models/a1_5_base.yaml   # 模型配置（vlm_name_or_path=nvidia/Cosmos-Reason2-8B）
│   └── vla_processor_1_5.yaml  # Processor 配置（label_components: [cot, traj_future]）
└── tests/
    └── test_loader.py           # NuScenesLoader 单元测试
```

### 环境安装

```bash
cd /home/august/workspace/CoC-nuScenes
uv sync --extra train
```

### 训练启动命令

```bash
cd /home/august/workspace

PYTHONPATH=/home/august/workspace/alpamayo/src:/home/august/workspace/alpamayo:/home/august/workspace/alpamayo1.5/src:/home/august/workspace/CoC-nuScenes \
HF_HUB_OFFLINE=1 \
/home/august/workspace/CoC-nuScenes/.venv/bin/torchrun --nproc_per_node 4 CoC-nuScenes/training/train_hf_1_5.py \
  --config-path=/home/august/workspace/CoC-nuScenes/configs \
  --config-name=sft_stage1_1_5 \
  model.checkpoint_path=/home/august/workspace/Alpamayo-1.5-10B \
  data.train_dataset.nuscenes_dir=/home/august/workspace/nuScenes-mini/v1.0-mini \
  data.val_dataset.nuscenes_dir=/home/august/workspace/nuScenes-mini/v1.0-mini \
  +data.train_dataset.coc_events_path=/home/august/workspace/CoC-nuScenes/coc_events.json \
  +data.val_dataset.coc_events_path=/home/august/workspace/CoC-nuScenes/coc_events.json \
  trainer.deepspeed=/home/august/workspace/alpamayo/finetune/sft/configs/deepspeed/zero3.json \
  trainer.gradient_accumulation_steps=4 \
  trainer.per_device_train_batch_size=1 \
  paths.output_dir=/home/august/workspace/CoC-nuScenes/output_stage1_1_5
```

**注意：**
- 必须从 `/home/august/workspace` 根目录运行（Hydra 的 `--config-path` 用绝对路径）
- `torchrun` 用 venv 内的绝对路径：`CoC-nuScenes/.venv/bin/torchrun`
- PYTHONPATH 需要 `alpamayo/`（不是 `alpamayo/finetune/`），因为 `import finetune.sft.trainer` 需要 finetune 的父目录
- DeepSpeed 配置必须用绝对路径（Hydra 会改 CWD）
- 使用 ZeRO-3 + CPU offload（模型 22GB + 优化器状态 ~40GB，单卡 48GB 放不下）
- `attn_implementation` 必须设为 `"sdpa"`，Flash Attention 2 会卡死
- ZeRO-3 下 `load_state_dict` 需要用 `deepspeed.zero.GatheredParameters` 包裹（`_load_vlm_from_checkpoint` 已处理）
- `model_config` 必须转为 `SimpleNamespace` 传入 Hydra（否则递归 instantiate 会炸）
- Qwen3VL 需要 `mm_token_type_ids`，由 `collate_fn` 中 `processor.create_mm_token_type_ids()` 生成

### 硬件

- 4×RTX 4090 (48GB each)
- 251GB 系统 RAM
- 模型：Alpamayo-1.5-10B（VLM backbone: Cosmos-Reason2-8B）
- CoC 标注：vLLM + Qwen3-VL-30B-A3B-Instruct-FP8
