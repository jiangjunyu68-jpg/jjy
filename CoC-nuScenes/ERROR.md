# 错误记录

## Error 1: Slerp 要求严格递增时间戳

**现象：** `ValueError: Times must be in strictly increasing order.`

**原因：** `_sorted_ego_poses` 包含所有 scene 的 ego_pose，其中 5 个时间戳重复（nuScenes mini 数据本身的重复）。

**修复：** 按时间戳去重。

---

## Error 2: Slerp 插值时间超出范围

**现象：** `ValueError: Interpolation times must be within the range [1532402927604844.0, 1542801007452232.0], both inclusive.`

**原因：** 用全局 ego_pose 列表做插值。History 时间窗口向 t0 前推 1.5s，如果 sample 是某 scene 的第一个 keyframe，history 起始时间可能早于全局最早的 ego_pose 时间戳。

**修复：** 按 scene 构建独立的 ego_pose 列表，不再使用全局列表。每个 scene 只收集该 scene 内 sample_data 引用的 ego_pose。同时在 `_interpolate_egoposes` 中用 `np.clip` 将查询时间戳 clamp 到 scene 的 ego_pose 范围内（scene 首尾 sample 的 history/future 窗口会超出可用数据范围）。

---

## BUG (RESOLVED): Qwen3VL Vision Encoder `[0]` Shape on Multi-GPU

**Status:** RESOLVED — 根因是 DeepSpeed ZeRO-3 分片，用 `GatheredParameters` 修复

### 症状

在 `torchrun --nproc_per_node 4` 多 GPU 环境下，`Qwen3VLForConditionalGeneration` 的 vision encoder 参数形状全部变为 `torch.Size([0])`，导致 `load_state_dict` 时 size mismatch 失败。

```
size mismatch for vlm.model.visual.patch_embed.proj.weight:
  copying a param with shape torch.Size([1152, 3, 2, 16, 16]) from checkpoint,
  the shape in current model is torch.Size([0])
```

受影响参数：所有 `vlm.model.visual.*` 层（patch_embed, pos_embed, blocks, merger, deepstack_merger_list）。

### 根因

**这不是 Qwen3VL 权重损坏，而是 DeepSpeed ZeRO-3 参数分片的正常行为。**

调用链：
1. `TrainingArguments(deepspeed="...zero3.json")` → 创建 `HfTrainerDeepSpeedConfig` → 调用 `set_hf_deepspeed_config()` → 全局 `is_deepspeed_zero3_enabled()` 返回 `True`
2. `hyu.instantiate(cfg.model)` → `from_alpamayo_checkpoint` → `Qwen3VLModel.__init__` → `Qwen3VLVisionModel._from_config()`
3. `transformers/modeling_utils.py` `_from_config()` 第 1481 行检测到 ZeRO-3 已启用，自动包裹 `deepspeed.zero.Init()` context
4. Vision encoder 参数在 ZeRO-3 下创建为分片占位符，`param.shape` 显示 `torch.Size([0])`，实际数据在 `param.ds_tensor` 中
5. `_load_vlm_from_checkpoint` 中 `load_state_dict` 按 shape 比较 → mismatch

关键代码 (`transformers/modeling_utils.py:1481-1494`):
```python
needs_zero3_init = is_deepspeed_zero3_enabled() and not _is_quantized and not _is_ds_init_called
if needs_zero3_init:
    init_contexts.extend([
        init.no_init_weights(),
        deepspeed.zero.Init(config_dict_or_path=deepspeed_config()),
        set_zero3_state(),
    ])
```

`language_model.*` 正常而 `visual.*` 异常的原因：`Qwen3VLModel` 中 `self.visual = Qwen3VLVisionModel._from_config()` 走了 `_from_config` 路径（触发 ZeRO-3 init），而 `self.language_model = Qwen3VLTextModel._from_config()` 同样走了这条路。但视觉编码器参数更大且更集中，所以最先被观察到。实际上两者都会被 ZeRO-3 分片。

### 修复

在 `_load_vlm_from_checkpoint` 中，检测参数是否有 `ds_tensor` 属性（ZeRO-3 分片标志），如果有则用 `deepspeed.zero.GatheredParameters` 临时聚合参数再加载：

```python
sample_param = next(iter(model.parameters()))
if hasattr(sample_param, "ds_tensor"):
    import deepspeed
    with deepspeed.zero.GatheredParameters(model.parameters(), modifier_rank=0):
        model.load_state_dict(vlm_state_dict, strict=False, assign=True)
else:
    model.load_state_dict(vlm_state_dict, strict=False, assign=True)
```

见 `model/trainable_1_5.py` `_load_vlm_from_checkpoint`。

### 已验证的 Debug 过程

| 测试 | 结果 |
|------|------|
| 单进程 Python 直接创建 | ✅ `patch_embed shape=[1152, 3, 2, 16, 16]` |
| `torchrun --nproc_per_node 1` | ✅ 正常 |
| `torchrun --nproc_per_node 4`，通过 Hydra instantiate | ❌ `shape=[0]`, `device=cuda:N` |
| `torch.device("cpu")` context 包裹创建 | ❌ 仍然 `device=cuda:N`, `shape=[0]` |
| `assign=True` in `load_state_dict` | ❌ 仍然 size mismatch |
| `strict=False` without `assign` | ❌ 同样 size mismatch |

### 调试过程中的观察

1. **模型被创建在 CUDA 上**（`cuda:0`, `cuda:1`, `cuda:2`, `cuda:3`），即使使用了 `torch.device("cpu")` context — 这是因为 `deepspeed.zero.Init()` 会将参数直接放到各 GPU 上
2. **vision encoder 参数在 CUDA 上为 `[0]`** — ZeRO-3 分片占位符的正常表现，实际数据在 `param.ds_tensor` 中
3. `torch.device("cpu")` context 无效 — `deepspeed.zero.Init()` 的优先级高于 `torch.device` context
4. `assign=True` 无效 — 因为 shape check 在 assign 之前就失败了
5. 单 GPU 正常 — `is_deepspeed_zero3_enabled()` 依赖全局状态，单 GPU 时 ZeRO-3 不激活

---

## 其他已解决的问题（SFT 训练搭建过程）

### Flash Attention 2 卡死
- **问题**：使用 `attn_implementation="flash_attention_2"` 时模型加载卡死
- **解决**：改为 `attn_implementation="sdpa"`

### 单 GPU OOM
- **问题**：48GB RTX 4090 单卡装不下 10B 模型 + Adam 优化器
- **解决**：使用 DeepSpeed ZeRO-3 分片模型权重到 4 GPU

### finetune 模块导入失败
- **问题**：`No module named 'finetune'`
- **解决**：PYTHONPATH 需要包含 `alpamayo/`（finetune 的父目录），不是 `alpamayo/finetune/`

### DeepSpeed 配置路径
- **问题**：Hydra 将 CWD 改为 output_dir，相对路径找不到 deepspeed json
- **解决**：使用绝对路径 `trainer.deepspeed=/home/august/workspace/alpamayo/finetune/sft/configs/deepspeed/zero3.json`

### 无 CoC 标注的样本缺少 cot 字段
- **问题**：`AssertionError: cot not found in data`
- **解决**：在 `NuScenesDataset.__getitem__` 中为无标注样本添加默认值

### OmegaConf 不兼容 torch 类型
- **问题**：`NameError: name 'torch' is not defined` — Hydra 的 `OmegaConf.merge` 无法处理 `model.config.to_dict()` 中的 `torch.dtype` 对象
- **解决**：在 `training/train_hf_1_5.py` 中添加 `_sanitize_config_dict()` 递归过滤 torch 类型，转为字符串

### Hydra 递归 instantiate model_config 子配置
- **问题**：`TypeError("'NoneType' object is not iterable")` — Hydra 对传入的 `model_config` dict 中的子配置（如 `diffusion_cfg`）尝试递归 instantiate
- **解决**：将 `model_config` 转为 `SimpleNamespace` 传入，阻止 Hydra 递归处理；dataset 中用 `_recursive_=False`

### cosine_warmup_with_min_lr 不兼容 DeepSpeed
- **问题**：`AttributeError: 'DeepSpeedZeroOptimizer_Stage3' object has no attribute 'defaults'` — 自定义调度器访问 `optimizer.defaults["lr"]`，DS ZeRO-3 optimizer 无此属性
- **解决**：改用标准 `cosine` scheduler（`lr_scheduler_type: cosine`）

### 缺少 mm_token_type_ids
- **问题**：`ValueError: Multimodal data was passed but mm_token_type_ids is missing` — Qwen3VL 的 M-RoPE 需要此字段区分文本/图像/视频 token
- **原因**：processor 的 `image_processor` 和 `tokenizer` 分开调用，不会自动生成 `mm_token_type_ids`
- **解决**：在 `processor/processor_1_5.py` 的 `collate_fn` 中，tokenize 后调用 `processor.create_mm_token_type_ids()` 生成

### ZeRO-3 OOM（optimizer step）
- **问题**：forward pass 通过但 optimizer step 时 OOM（每卡 ~46GB/48GB）
- **原因**：Adam 优化器需要为每个参数维护 `exp_avg` 和 `exp_avg_sq` 两个状态，10B 模型的优化器状态约占额外 ~20GB/GPU
- **解决**：在 `zero3.json` 中添加 `offload_optimizer.device=cpu`，将优化器状态卸载到 CPU RAM（251GB 足够）
