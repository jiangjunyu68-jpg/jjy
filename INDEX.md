# INDEX.md

项目文件索引。查找文件时先查此表，再读取对应路径。

## 论文

| 文件 | 说明 |
|------|------|
| `docs/2511.00088v2.pdf` | Alpamayo 论文 v2（42 页） |

## 文档

| 文件 | 说明 |
|------|------|
| `docs/功能说明.md` | AlpaSim 全模块功能文档 |
| `docs/alpasim_modules_explained_zh.md` | 架构深度分析（uv workspace、gRPC、插件） |
| `docs/alpasim_pipeline_zh.md` | 端到端流水线 |
| `docs/alpasim_runtime_workflow_zh.md` | Runtime 事件驱动工作流详解（含每步函数位置） |
| `docs/alpasim_repro_tutorial_zh.md` | 本地复现教程 |
| `docs/alpasim_frequency_alignment_zh.md` | 仿真 4 层频率对齐经验（sensorsim/driver/runtime/physics）+ 调试速查表 |
| `docs/a1_5_nuscenes_ood_zh.md` | Alpamayo 1.5 跑 nuScenes 派生 USDZ 的 OOD 分析（7 维偏移 + hack 局限 + 指标骗人原因 + 修复方向）|
| `docs/usdz_file_contents_zh.md` | USDZ zip 包内每个文件的逐项解读（14 个文件 + clipgt/ 地图目录 + NVIDIA 原版差异）|
| `docs/deep-research-report.md` | CoC 实现 + PhysicalAI 数据集成研究报告 |
| `docs/命令.md` | Alpamayo 1.5 作为 AlpaSim driver 的运行命令 |
| `docs/alpasim_manual_drive_nuscenes_zh.md` | nuScenes USDZ + alpasim manual driver + noVNC 浏览器键盘驾驶全流程（含 13 个踩过的坑）|
| `docs/alpasim_manual_drive_nuscenes_cookbook_zh.md` | 纯命令复现版：A–I 9 段，从 USDZ 到浏览器一把跑通 |
| `docs/alpasim_manual_drive_physicalai_4gpu_zh.md` | PhysicalAI 原生 USDZ + 4 GPU 分卡 + noVNC 纯命令复现版（含首帧 135s 超时绕过技巧） |
| `alpamayo/docs/FINETUNE_SFT.md` | Alpamayo SFT 训练指南 |
| `alpamayo/finetune/rl/README.md` | Alpamayo RL 训练指南 |

## Alpamayo 1 (`alpamayo/`)

### 模型

| 文件 | 说明 |
|------|------|
| `src/alpamayo_r1/models/alpamayo_r1.py` | 主模型定义 |
| `src/alpamayo_r1/models/base_model.py` | 基础模型 |
| `src/alpamayo_r1/models/action_in_proj.py` | 动作输入投影 |
| `src/alpamayo_r1/models/delta_tokenizer.py` | 增量 tokenizer |
| `src/alpamayo_r1/models/token_utils.py` | token 工具 |
| `src/alpamayo_r1/diffusion/flow_matching.py` | Flow matching 轨迹解码 |
| `src/alpamayo_r1/diffusion/base.py` | Diffusion 基类 |
| `src/alpamayo_r1/action_space/action_space.py` | 动作空间定义 |
| `src/alpamayo_r1/action_space/discrete_action_space.py` | 离散动作空间 |
| `src/alpamayo_r1/action_space/unicycle_accel_curvature.py` | 单车模型 |
| `src/alpamayo_r1/processor/qwen_processor.py` | Processor（序列构造） |

### SFT 训练

| 文件 | 说明 |
|------|------|
| `finetune/sft/train_hf.py` | SFT 训练入口 |
| `finetune/sft/evaluate_hf.py` | SFT 评估入口 |
| `finetune/sft/trainer.py` | SFT trainer |
| `finetune/sft/models/sft_alpamayo_r1.py` | SFT 模型封装 |
| `finetune/sft/models/sft_base_model.py` | SFT 基础模型 |
| `finetune/sft/configs/sft_base.yaml` | SFT 基础配置 |
| `finetune/sft/configs/sft_stage1.yaml` | SFT Stage 1 配置 |
| `finetune/sft/configs/sft_stage2.yaml` | SFT Stage 2 配置 |
| `finetune/sft/configs/vla_processor.yaml` | Processor 配置（label_components 定义） |

### RL 训练

| 文件 | 说明 |
|------|------|
| `finetune/rl/README.md` | RL 文档 |
| `finetune/rl/base_trainer.py` | RL 基础 trainer |
| `finetune/rl/base_dataset.py` | RL 数据集 |
| `finetune/rl/base_data_packer.py` | RL 数据打包 |
| `finetune/rl/base_cosmos_wrapper.py` | Cosmos-RL 封装 |
| `finetune/rl/launcher.py` | RL 启动器 |
| `finetune/rl/state.py` | 训练状态管理 |
| `finetune/rl/models/reasoning_vla/trainer.py` | Reasoning VLA trainer |
| `finetune/rl/models/reasoning_vla/rollout.py` | Rollout 逻辑 |
| `finetune/rl/models/reasoning_vla/data_packer.py` | RL 数据打包器 |
| `finetune/rl/models/reasoning_vla/cosmos_wrapper.py` | Cosmos 包装 |
| `finetune/rl/rewards/traj_reward.py` | 轨迹奖励 |
| `finetune/rl/rewards/comfort_reward.py` | 舒适度奖励 |
| `finetune/rl/rewards/aggregated_reward.py` | 聚合奖励（组合总 reward） |
| `finetune/rl/hydra_configs/alpamayo1_rvla_rl_pai.yaml` | RL Hydra 配置 |
| `finetune/rl/toml/alpamayo_rvla_rl_local_test.toml` | 本地测试 RL 配置 |
| `finetune/rl/utils/trajectory_decode.py` | 轨迹解码工具 |
| `finetune/rl/utils/logit_processor.py` | Logit 处理 |
| `finetune/rl/prefetch/dataset.py` | 数据预取 |
| `finetune/rl/prefetch/server.py` | 预取服务 |

### 推理 Notebooks

| 文件 | 说明 |
|------|------|
| `notebooks/inference.ipynb` | 推理 notebook |
| `src/alpamayo_r1/test_inference.py` | 推理测试脚本 |

## Alpamayo 1.5 (`alpamayo1.5/`)

### 模型

| 文件 | 说明 |
|------|------|
| `src/alpamayo1_5/models/alpamayo1_5.py` | 主模型 |
| `src/alpamayo1_5/models/base_model.py` | 基础模型 |
| `src/alpamayo1_5/models/action_in_proj.py` | 动作输入投影 |
| `src/alpamayo1_5/models/delta_tokenizer.py` | 增量 tokenizer |
| `src/alpamayo1_5/diffusion/flow_matching.py` | Flow matching 解码 |
| `src/alpamayo1_5/diffusion/base.py` | Diffusion 基类 |
| `src/alpamayo1_5/test_inference.py` | 推理测试 |

### Notebooks

| 文件 | 说明 |
|------|------|
| `inference.ipynb` | 基础推理 |
| `inference_cam_num.ipynb` | 可变相机数推理 |
| `inference_nav.ipynb` | 导航条件推理 |
| `inference_vqa.ipynb` | 视觉问答推理 |

## AlpaSim (`alpasim/`)

### gRPC 定义

| 文件 | 说明 |
|------|------|
| `src/grpc/alpasim_grpc/v0/common.proto` | 通用类型 |
| `src/grpc/alpasim_grpc/v0/runtime.proto` | Runtime 服务 |
| `src/grpc/alpasim_grpc/v0/egodriver.proto` | Driver 服务 |
| `src/grpc/alpasim_grpc/v0/controller.proto` | Controller 服务 |
| `src/grpc/alpasim_grpc/v0/physics.proto` | Physics 服务 |
| `src/grpc/alpasim_grpc/v0/traffic.proto` | Trafficsim 服务 |
| `src/grpc/alpasim_grpc/v0/sensorsim.proto` | Sensorsim 服务 |
| `src/grpc/alpasim_grpc/v0/logging.proto` | 日志服务 |

### 核心模块

| 目录 | 说明 |
|------|------|
| `src/runtime/alpasim_runtime/` | 仿真主循环（event_loop.py, config.py, types.py 等） |
| `src/driver/src/alpasim_driver/` | Driver 服务 |
| `src/wizard/` | Hydra 配置和部署编排 |
| `src/controller/` | 车辆控制 + MPC |
| `src/physics/` | 地面网格约束 |
| `src/eval/` | 仿真后评估 |
| `src/utils/` | 坐标变换、几何工具 |
| `src/utils_rs/` | Rust 高性能工具（maturin 编译） |
| `src/plugins/` | 插件系统 |

## 数据

| 目录 | 说明 |
|------|------|
| `nuScenes-mini/v1.0-mini/` | 元数据 JSON |
| `nuScenes-mini/samples/` | 传感器数据（6 相机 + LiDAR + 5 雷达） |
| `nuScenes-mini/sweeps/` | 密集时序采样 |
| `nuScenes-mini/can_bus/` | CAN 总线信号 |
| `nuScenes-mini/maps/` | 地图数据 |
| `Alpamayo-1.5-10B/` | 预训练权重（safetensors） |
| `CoC-nuScenes/` | PAI CoC 数据集转换（工作中） |

## nuScenes → USDZ 转换链路 (`CoC-nuScenes/ncore_convert/`)

| 文件 | 说明 |
|------|------|
| `nuscenes_to_simple_folder.py` | ① nuScenes → simple-folder（含 cuboids.json + vector_map.json） |
| `simple_folder_to_ncore_v4.py` | ② simple-folder → NCore V4 zarr.itar（含真实 CuboidsComponent） |
| `simple_folder_to_map_data.py` | ②.5 vector_map.json → MADS parquet 目录 |
| `bundle_map_into_usdz.py` | ③.5 把 MADS parquet 注入 USDZ（应用 world_to_nre 平移） |
| `inject_3d_bbox_into_usdz.py` | ④ 把 cuboids.json 写入 USDZ 的 sequence_tracks（JSON + USDA） |
