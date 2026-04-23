# CoC-nuScenes TODO

## 已完成

### 1. nuScenes 数据加载
- [x] `data/nuscenes_loader.py` — nuScenes JSON metadata 直读，输出 PAI 兼容格式
- [x] `data/nuscenes_dataset.py` — PyTorch Dataset 封装，兼容 PAIDataset 接口，支持 Hydra model_config 注入

### 2. CoC 自动标注
- [x] `annotation/auto_annotate.py` — 本地 Qwen3-VL-30B 模型推理，为 nuScenes 场景生成 CoC 事件标注

### 3. Alpamayo R1 SFT 集成
- [x] `configs/data/nuscenes_data.yaml` — nuScenes dataset Hydra 配置
- [x] `nuscenes_sft.yaml` — R1 SFT 入口配置（复用 alpamayo 的 sft_stage1）
- [x] 通过 PYTHONPATH 复用 alpamayo 已有 SFT 流水线

### 4. Alpamayo 1.5 可训练模型
- [x] `model/trainable_1_5.py` — TrainableAlpamayo1_5 类：
  - `from_alpamayo_checkpoint()` 类方法加载权重
  - `forward()` 支持 Stage 1 SFT（离散轨迹 token 预测 + CoC reasoning）
  - `TrajectoryFusionWithFutureMixin` 融合 history + future 轨迹 token
  - 梯度检查点支持
  - loss 拆分：`future_traj` + `others`

### 5. Alpamayo 1.5 对话模板
- [x] `processor/conversation_1_5.py` — 对话格式构建：
  - `build_conversation_1_5()` — system/user/assistant 消息组装（含 camera display names + frame nums）
  - `construct_cot()` / `construct_meta_action()` / `construct_traj_future()` / `construct_traj_history()` — 各组件构造函数
  - 支持 training mode 和 generation mode
- [x] `processor/constants.py` — nuScenes 相机显示名称映射（`CAMERA_INDICES_TO_DISPLAY_NAMES`）

### 6. 设计文档
- [x] `plan.md` — nuScenes loader 设计方案（PAI 格式兼容、相机映射、时间对齐、ego_pose 插值）

---

## 未完成

### 7. Alpamayo 1.5 SFT Processor 完整实现
- [x] `processor/processor_1_5.py` — `Processor1_5` 类：`build_processor()`（1.5 SPECIAL_TOKENS）、`_preprocess_data()`（build_conversation_1_5）、`collate_fn()`（get_label_mask_1_5）；含 `get_preprocess_data_fn_from_model_config` / `collate_fn_from_model_config` Hydra 工厂函数
- [x] `processor/get_label_mask_1_5.py` — 1.5 token 集的 label mask 生成

### 8. Alpamayo 1.5 SFT Hydra 配置
- [x] `configs/models/a1_5_base.yaml` — 模型配置，指向 `TrainableAlpamayo1_5.from_alpamayo_checkpoint`
- [x] `configs/vla_processor_1_5.yaml` — 1.5 processor 配置（components_order: image/traj_history/prompt/cot/traj_future，label_components: cot + traj_future）
- [x] `configs/sft_base_1_5.yaml` — 1.5 SFT 基础配置（trainer, nuScenes data, 1.5 processor defaults 合并）
- [x] `configs/sft_stage1_1_5.yaml` — Stage 1 SFT 配置（LR=1e-5, grad_accum=4, visual encoder LR×0.1）

### 9. Alpamayo 1.5 SFT 训练入口
- [x] `training/train_hf_1_5.py` — Hydra 训练脚本（复用 alpamayo `ReasoningVLA_Trainer`，运行命令见文件顶部注释）

### 10. 测试与验证
- [ ] 1.5 processor 单元测试（对话格式、label mask、collation）
- [ ] 端到端训练 smoke test（mini dataset，验证 loss 下降）

### 11. 文档
- [ ] 1.5 SFT 使用文档（环境配置、权重下载、运行命令）
- [ ] CoC 标注使用说明

### 12. 扩展（可选）
- [ ] CoC text 纳入 loss mask（label_components 增加 `cot`）
- [ ] RL reward 扩展（reasoning quality + reasoning-action consistency）
- [ ] 多相机扩展（支持 6~7 相机）
