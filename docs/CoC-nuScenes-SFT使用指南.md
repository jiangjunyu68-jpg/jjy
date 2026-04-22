# nuScenes CoC 数据集 + Alpamayo 1.5 SFT 使用指南

本文档介绍如何使用 nuScenes-mini 数据集，完成 CoC 自动标注、数据加载验证，并在 Alpamayo 1.5 上进行监督微调（SFT）。

---

## 目录

1. [硬件与软件要求](#1-硬件与软件要求)
2. [目录结构](#2-目录结构)
3. [环境配置](#3-环境配置)
4. [Step 1：验证 nuScenes 数据加载](#step-1验证-nuscenes-数据加载)
5. [Step 2：生成 CoC 标注](#step-2生成-coc-标注)
6. [Step 3：准备带 CoC 字段的 Dataset](#step-3准备带-coc-字段的-dataset)
7. [Step 4：运行 SFT 训练](#step-4运行-sft-训练)
8. [常见问题](#常见问题)

---

## 1. 硬件与软件要求

| 阶段 | 最低配置 | 推荐配置 |
|------|----------|----------|
| CoC 自动标注 | 1×A100 80GB（BF16 Qwen3-VL-30B-FP8） | 2×H100 80GB |
| SFT Stage 1 | 8×H100 80GB | 8×H100 80GB |

软件依赖：
- Python 3.12
- `uv`（包管理）
- CUDA 12.x + cuDNN
- Flash Attention 2

---

## 2. 目录结构

```
CoC/
├── nuScenes-mini/          # nuScenes v1.0-mini 数据集（约 4GB）
│   └── v1.0-mini/
│       ├── scene.json
│       ├── sample.json
│       ├── sample_data.json
│       ├── ego_pose.json
│       ├── calibrated_sensor.json
│       ├── sensor.json
│       └── samples/
│           ├── CAM_FRONT/
│           ├── CAM_FRONT_LEFT/
│           └── ...
├── Alpamayo-1.5-10B/       # 预训练权重（约 20GB）
│   ├── config.json
│   ├── model.safetensors.index.json
│   └── model-*.safetensors
├── CoC-nuScenes/           # 本项目
│   ├── coc_events.json     # CoC 标注输出（Step 2 生成）
│   └── ...
└── ...
```

---

## 3. 环境配置

### 3.1 创建 CoC-nuScenes 虚拟环境

```bash
cd CoC-nuScenes
uv venv coc_venv
source coc_venv/bin/activate
uv sync --active
```

标注阶段额外安装：

```bash
uv sync --active --extra annotate
```

### 3.2 配置 PYTHONPATH

SFT 训练复用 alpamayo 和 alpamayo1.5 的模块，运行前需设置环境变量：

```bash
export PYTHONPATH=\
$PWD/alpamayo/src:\
$PWD/alpamayo/finetune:\
$PWD/alpamayo1.5/src:\
$PWD/CoC-nuScenes:\
$PYTHONPATH
```

建议写入 `~/.bashrc` 或项目级 `.envrc`（direnv）。

---

## Step 1：验证 nuScenes 数据加载

首先运行单元测试，确认 loader 能正确读取数据并输出 PAI 兼容格式：

```bash
cd CoC-nuScenes
uv run pytest tests/test_loader.py -v
```

成功输出示例：

```
tests/test_loader.py::test_required_keys        PASSED
tests/test_loader.py::test_image_frames_shape_and_dtype  PASSED
tests/test_loader.py::test_ego_shapes           PASSED
tests/test_loader.py::test_trajectory_reasonable PASSED
...
```

如果失败，检查 `NUSCENES_DIR`（`tests/test_loader.py` 第 14 行）是否指向正确路径。

---

## Step 2：生成 CoC 标注

`auto_annotate.py` 使用本地 Qwen3-VL-30B-A3B-FP8 模型，对 nuScenes-mini 的 10 个 scene 进行批量推理，识别关键驾驶事件并生成 CoC 文本。

### 标注全部 scene

```bash
cd CoC-nuScenes
python auto_annotate.py
```

### 只标注指定 scene（调试用）

```bash
python auto_annotate.py scene-0048
```

### 输出格式

生成文件 `CoC-nuScenes/coc_events.json`，结构如下：

```json
{
  "scene-0048": {
    "scene_name": "scene-0048",
    "num_keyframes": 40,
    "events": [
      {
        "event_start_frame": 5,
        "event_start_timestamp_us": 2500000,
        "cot": "The ego vehicle decelerates as a lead vehicle brakes ahead."
      },
      {
        "event_start_frame": 12,
        "event_start_timestamp_us": 6000000,
        "cot": "Ego stops at a red traffic light with vehicles queued ahead."
      }
    ]
  },
  ...
}
```

- `event_start_frame`：该事件发生在 scene 内第几个 keyframe（0-based）
- `event_start_timestamp_us`：相对于 scene 第一帧的时间偏移（微秒），值 = `frame_index × 500000`（2Hz）
- `cot`：CoC 推理链文本（一句话因果描述）

> **提示**：标注完成后建议人工抽查 `coc_events.json`，对明显错误的描述手动修正。

---

## Step 3：准备带 CoC 字段的 Dataset

`NuScenesDataset` 的 `__getitem__` 默认不含 `cot` 字段。CoC 联合训练需要在每个样本中注入该字段。

在 `CoC-nuScenes/` 下新建 `nuscenes_dataset_coc.py`：

```python
"""NuScenesDataset 扩展：注入 coc_events.json 生成的 CoC 标注。"""

import json
from pathlib import Path
from typing import Any

from nuscenes_dataset import NuScenesDataset

# 未标注样本的默认 CoC 文本
_DEFAULT_COT = "The vehicle maintains normal driving behavior with no significant event."


class NuScenesDatasetWithCoC(NuScenesDataset):
    """在 NuScenesDataset 基础上，将 coc_events.json 的标注注入每个样本的 'cot' 字段。"""

    def __init__(self, coc_events_path: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        with open(coc_events_path, encoding="utf-8") as f:
            coc_events = json.load(f)

        # 构建 sample_token → cot_text 映射
        self._sample_cot: dict[str, str] = {}
        for scene_data in coc_events.values():
            scene_name = scene_data["scene_name"]

            # 找到该 scene 的 keyframe token 列表（按时间顺序）
            scene_obj = next((s for s in self.loader._scenes if s["name"] == scene_name), None)
            if scene_obj is None:
                continue

            keyframe_tokens: list[str] = []
            token = scene_obj["first_sample_token"]
            while token:
                keyframe_tokens.append(token)
                for s in self.loader._samples:
                    if s["token"] == token:
                        token = s["next"]
                        break
                else:
                    break

            # 将每个 event 映射到对应 keyframe token
            for event in scene_data.get("events", []):
                frame_idx = event["event_start_frame"]
                if 0 <= frame_idx < len(keyframe_tokens):
                    self._sample_cot[keyframe_tokens[frame_idx]] = event["cot"]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = super().__getitem__(idx)
        token = self.sample_tokens[idx]
        sample["cot"] = self._sample_cot.get(token, _DEFAULT_COT)
        return sample
```

### 更新 YAML 配置

将 `configs/sft_base_1_5.yaml`（或 `configs/sft_stage1_1_5.yaml`）中的 `_target_` 改为新的 Dataset 类，并补充 `coc_events_path`。

最简单的方式是通过 CLI 覆盖（无需修改 YAML 文件）：

```bash
# CLI 覆盖：使用带 CoC 的 Dataset
data.train_dataset._target_=nuscenes_dataset_coc.NuScenesDatasetWithCoC \
data.train_dataset.coc_events_path=CoC-nuScenes/coc_events.json \
data.val_dataset._target_=nuscenes_dataset_coc.NuScenesDatasetWithCoC \
data.val_dataset.coc_events_path=CoC-nuScenes/coc_events.json
```

---

## Step 4：运行 SFT 训练

### 4.1 仅轨迹监督（不含 CoC 文本）

如果只想训练轨迹预测，跳过 CoC 标注，直接覆盖 processor 配置去掉 `cot`：

```bash
cd CoC/

# 单卡调试（nuScenes-mini，无 deepspeed）
PYTHONPATH=alpamayo/src:alpamayo/finetune:alpamayo1.5/src:CoC-nuScenes:$PYTHONPATH \
python CoC-nuScenes/train_hf_1_5.py \
  --config-path=CoC-nuScenes/configs \
  --config-name=sft_stage1_1_5 \
  model.checkpoint_path=Alpamayo-1.5-10B \
  data.train_dataset.nuscenes_dir=nuScenes-mini \
  data.val_dataset.nuscenes_dir=nuScenes-mini \
  "data.train_dataset.vla_preprocess_args.components_order=[image,traj_history,prompt,traj_future]" \
  "data.train_dataset.vla_preprocess_args.label_components=[traj_future]" \
  "data.val_dataset.vla_preprocess_args.components_order=[image,traj_history,prompt,traj_future]" \
  "data.val_dataset.vla_preprocess_args.label_components=[traj_future]"
```

### 4.2 CoC 联合训练（推荐，含 CoC 文本 loss）

完成 Step 2 和 Step 3 后，运行：

```bash
cd CoC/

# 8 卡 H100，DeepSpeed ZeRO-2
PYTHONPATH=alpamayo/src:alpamayo/finetune:alpamayo1.5/src:CoC-nuScenes:$PYTHONPATH \
torchrun --nproc_per_node=8 CoC-nuScenes/train_hf_1_5.py \
  --config-path=CoC-nuScenes/configs \
  --config-name=sft_stage1_1_5 \
  model.checkpoint_path=Alpamayo-1.5-10B \
  data.train_dataset.nuscenes_dir=nuScenes-mini \
  data.val_dataset.nuscenes_dir=nuScenes-mini \
  "data.train_dataset._target_=nuscenes_dataset_coc.NuScenesDatasetWithCoC" \
  "data.train_dataset.coc_events_path=CoC-nuScenes/coc_events.json" \
  "data.val_dataset._target_=nuscenes_dataset_coc.NuScenesDatasetWithCoC" \
  "data.val_dataset.coc_events_path=CoC-nuScenes/coc_events.json" \
  trainer.deepspeed=alpamayo/finetune/sft/configs/deepspeed/zero2.json
```

### 4.3 关键参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `model.checkpoint_path` | `???`（必填） | Alpamayo-1.5-10B 权重目录 |
| `data.*.nuscenes_dir` | `???`（必填） | nuScenes-mini 数据集根目录 |
| `trainer.learning_rate` | `1e-5` | Stage 1 LR |
| `trainer.gradient_accumulation_steps` | `4` | 梯度累积步数 |
| `trainer.num_train_epochs` | `3` | 训练轮数 |
| `trainer.deepspeed` | `null` | ZeRO-2 配置路径，多卡训练时开启 |

### 4.4 输出目录

训练结果默认保存在 `output_stage1_1_5/`，内含：
- `config.yaml` — 完整 Hydra 配置快照
- `checkpoint-*/` — HuggingFace Trainer 检查点（含模型权重 + optimizer state）

---

## 常见问题

**Q: 训练报错 `AssertionError: cot not found in data`**

`components_order` 中包含 `cot`，但 dataset 没有提供该字段。确认使用了 `NuScenesDatasetWithCoC`（Step 3），或将 `components_order` 改为不含 `cot` 的版本（4.1 节）。

---

**Q: 运行 `auto_annotate.py` 时 OOM**

Qwen3-VL-30B-A3B-FP8 在单卡 80GB 显卡上以 BF16 加载时约需 60GB。若显存不足，可尝试：
1. 减少 `MAX_IMAGES_PER_SCENE`（降低每次推理的 token 数）
2. 改用更小的模型（如 `Qwen/Qwen3-VL-7B-Instruct`，但标注质量下降）

---

**Q: `sft_stage1_1_5.yaml` 找不到 deepspeed 配置**

`trainer.deepspeed` 默认为 `null`（禁用）。多卡训练时手动指定路径：

```bash
trainer.deepspeed=alpamayo/finetune/sft/configs/deepspeed/zero2.json
```

---

**Q: 如何扩展到 6 个相机**

默认只用 3 个前向相机（`CAM_FRONT_LEFT`、`CAM_FRONT`、`CAM_FRONT_RIGHT`，映射到 PAI slot 0/1/2）。若需接入后视相机，在 YAML 中添加：

```yaml
data.train_dataset.camera_channels:
  - CAM_FRONT_LEFT
  - CAM_FRONT
  - CAM_FRONT_RIGHT
  - CAM_BACK
```

同时需修改 `constants.py` 中 `CAMERA_INDICES_TO_DISPLAY_NAMES` 的映射，并在 `nuscenes_loader.py` 的 `PAI_CAMERA_MAP` 中加入 `CAM_BACK`。
