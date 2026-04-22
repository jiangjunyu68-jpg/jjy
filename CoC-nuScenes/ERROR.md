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

## BUG (UNRESOLVED): Qwen3VL Vision Encoder `[0]` Shape on Multi-GPU

**Status:** UNRESOLVED — 阻塞 SFT 训练启动

### 症状

在 `torchrun --nproc_per_node 4` 多 GPU 环境下，`Qwen3VLForConditionalGeneration` 的 vision encoder 参数形状全部变为 `torch.Size([0])`，导致 `load_state_dict` 时 size mismatch 失败。

```
size mismatch for vlm.model.visual.patch_embed.proj.weight:
  copying a param with shape torch.Size([1152, 3, 2, 16, 16]) from checkpoint,
  the shape in current model is torch.Size([0])
```

受影响参数：所有 `vlm.model.visual.*` 层（patch_embed, pos_embed, blocks, merger, deepstack_merger_list）。

### 环境

- torch 2.8.0+cu128
- transformers 4.57.1
- 4×RTX 4090 (48GB each)
- Qwen3VL (Cosmos-Reason2-8B) vision encoder
- DeepSpeed ZeRO-3

### 复现条件

- `torchrun --nproc_per_node 4` + 任何调用 `Qwen3VLForConditionalGeneration(config)` 的代码
- 单进程 (`torchrun --nproc_per_node 1`) 正常
- 非 torchrun 环境正常

### 已验证的 Debug 过程

| 测试 | 结果 |
|------|------|
| 单进程 Python 直接创建 | ✅ `patch_embed shape=[1152, 3, 2, 16, 16]` |
| `torchrun --nproc_per_node 1` | ✅ 正常 |
| `torchrun --nproc_per_node 4`，通过 Hydra instantiate | ❌ `shape=[0]`, `device=cuda:N` |
| `torch.device("cpu")` context 包裹创建 | ❌ 仍然 `device=cuda:N`, `shape=[0]` |
| `assign=True` in `load_state_dict` | ❌ 仍然 size mismatch |
| `strict=False` without `assign` | ❌ 同样 size mismatch |

### 关键发现

1. **模型被创建在 CUDA 上**（`cuda:0`, `cuda:1`, `cuda:2`, `cuda:3`），即使使用了 `torch.device("cpu")` context
2. **vision encoder 参数在 CUDA 上为 `[0]`**，但在 CPU 上为正确形状
3. `PreTrainedModel.__init__` → `post_init()` 不做设备迁移
4. `Alpamayo1_5.__init__` 中 `AutoModel.from_config()` 创建 expert 在 VLM 之后，不应影响 VLM
5. `assign=True` 在 `PreTrainedModel.load_state_dict` 中通过 `local_metadata["assign_to_params_buffers"]` 传递，但仍报 size mismatch

### 可能原因

1. **Qwen3VL vision encoder 的 lazy initialization bug**：在多 GPU CUDA 环境下，`nn.Conv3d` 或其他层的参数初始化异常
2. **transformers 版本问题**：4.57.1 可能对 Qwen3VL 的 vision encoder 有初始化 bug
3. **torch 2.8.0 的 device context 问题**：`torch.device("cpu")` context 在多 GPU 环境下被覆盖

### 下一步尝试

1. **升级/降级 transformers 版本**，检查是否有相关 fix
2. **使用 `deepspeed.zero.Init()` context** 包裹模型创建，让 DeepSpeed 管理参数分片
3. **直接加载完整 checkpoint**（不只 vlm.*），避免 `load_state_dict` 的 shape check
4. **检查 Qwen3VL source code** 中 vision encoder 的 `_init_weights` 是否有 CUDA 特殊路径
5. **在 `from_alpamayo_checkpoint` 中先创建空模型，再用 `model.load_state_dict(full_ckpt, assign=True)` 加载全部权重**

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
