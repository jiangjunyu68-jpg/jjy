# 运行 AlpaSim 与 Alpamayo-1.5-10B 的 CoC 实现与 PhysicalAI 数据集接入研究报告

## 执行摘要

本报告聚焦三个问题：在 entity["company","英伟达","gpu company"]（NVIDIA）开源仿真平台 AlpaSim 中，使用 Alpamayo-1.5-10B 时 **因果链（Chain-of-Causality, CoC）如何实现**；**CoC 是否需要数据集专门标注**；以及 **如何把 AlpaSim 接入 nvidia/PhysicalAI-Autonomous-Vehicles-NuRec 与 nvidia/PhysicalAI-Autonomous-Vehicles（原始数据集）**，并阐明二者差异与推荐方案。citeturn19view0turn28view0turn15view1turn16view2

核心结论如下：  
1) **CoC 在 AlpaSim+Alpamayo 1.5 的推理侧是“模型输出的一部分”，不是 AlpaSim 额外计算的后处理**。Alpamayo 1.5 的主推理接口 `sample_trajectories_from_data_with_vlm_rollout(..., return_extra=True)` 会返回 `extra` 字典，其中包含从 VLM 生成序列中抽取的文本字段；测试脚本明确打印了 `extra["cot"]` 作为 CoC。citeturn29view5turn29view2turn28view0 AlpaSim 的 Alpamayo 驱动封装在推理后检查 `extra` 中是否存在 `"cot"`，将其作为 `reasoning_text` 返回，并可通过 `REASONING_OVERLAY` 视频布局叠加展示。citeturn14view1turn19view2  

2) **是否需要 CoC 专门标注取决于目的**：  
- **仅做闭环仿真推理/评测**：不要求 NuRec 或原始数据集“自带 CoC 标注”，因为 CoC 由模型生成；AlpaSim 只需要满足渲染/历史轨迹等输入条件即可。citeturn14view1turn28view0turn15view4  
- **要复现或再训练/微调 CoC 能力、或做“有 GT 的解释质量评测”**：需要 CoC 监督信号。Alpamayo 1.5 模型卡公开了其训练数据包含 **约 3,000,000 条 CoC 推理轨迹**，并且标注方式为“人类结构化标注 + 自动标注 + 传感器轨迹”等混合。citeturn28view0 此外，PhysicalAI 原始数据集还提供了一个面向 OOD 场景的 **人审 CoC 标注子集**（`reasoning/ood_reasoning.parquet`），用于 VLA 模型评测。citeturn16view3  

3) **AlpaSim 与两个数据集的“可接入性”差异显著**：  
- **nvidia/PhysicalAI-Autonomous-Vehicles-NuRec**：是已完成 NuRec 重建的场景包（USDZ、USD、mesh、checkpoint、map.xodr 等），直接面向仿真渲染与闭环测试；AlpaSim 的 scene CSV 默认就指向该数据集作为场景工件仓库（artifact repo）。citeturn15view4turn6view0turn17view0  
- **nvidia/PhysicalAI-Autonomous-Vehicles（原始）**：是巨量多传感器日志的离线数据发布（分块 parquet、丰富元数据/自动标签/校准等），当前明确说明**不提供 open maps，暂不兼容 CARLA，未来可能补 XODR**，因此也**不直接仿真即用**；若要进入 AlpaSim，通常需要先走 **NCore 标准化 → NuRec 重建 → 生成 USDZ 场景工件 → 注册为 AlpaSim scenes** 的转换链路。citeturn16view2turn17view0  

## 关键假设与版本锚点

### 版本锚点与仓库来源

为便于复现，本报告以 2026-04-08（America/Los_Angeles）为时间点，并记录关键仓库在该日期附近的主分支提交哈希（可用于 `git checkout`）：citeturn30view0turn31view0turn31view1turn28view0  

```text
GitHub 仓库（建议在复现时固定到对应提交）
- NVlabs/alpasim @ a5767fd  (Commits on Apr 4, 2026: "Sync to public repo (03/04/2026) (#64)")
  https://github.com/NVlabs/alpasim

- NVlabs/alpamayo1.5 @ 2eff703  (Commits on Mar 21, 2026: merge PR #2)
  https://github.com/NVlabs/alpamayo1.5

- NVlabs/physical_ai_av @ f0e8811  (Commits on Mar 25, 2026)
  https://github.com/NVlabs/physical_ai_av

Hugging Face 模型/数据集（以其卡片“版本历史/更新时间”为准）
- nvidia/Alpamayo-1.5-10B（模型卡显示 HF 发布于 2026-03-19）
  https://huggingface.co/nvidia/Alpamayo-1.5-10B

- nvidia/PhysicalAI-Autonomous-Vehicles-NuRec（数据集卡含 25.05/25.07/26.02 版本说明）
  https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec

- nvidia/PhysicalAI-Autonomous-Vehicles（数据集卡含 25.10/26.03 版本说明）
  https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles
```

上述来源均来自官方仓库/卡片页与其“Commit History / Release Date / Version History”描述。citeturn30view0turn31view0turn31view1turn28view0turn15view1turn16view2  

### 未指定且必须显式声明的假设

以下假设在用户问题中未明确，后文步骤会标注哪些步骤依赖哪些假设（用 **[A#]** 标注）：

- **[A1] 操作系统**：按 Alpamayo 1.5 模型卡与 AlpaSim 生态常规做法，假设为 Linux（模型卡明确“未在其他 OS 测试”）。citeturn28view0  
- **[A2] GPU/显存**：假设至少 1 张可用 CUDA 的 NVIDIA GPU。Alpamayo 1.5 模型卡给出“最少 24GB VRAM”，并强调默认多相机+历史帧设置；AlpaSim 教程提示 Alpamayo 1/1.5 在其默认运行方式下约需 ~40GB VRAM，若启用 CFG navigation 则约需 ~60GB。citeturn28view0turn19view0turn13view0  
- **[A3] 驱动/容器栈**：假设你能使用 Docker + NVIDIA 容器运行时，并满足 AlpaSim Onboarding 对 CUDA/Driver 的约束（其 NuRec Engine 容器要求 CUDA 12.8 与 NVIDIA Driver ≥ 570.x）。citeturn5view0  
- **[A4] 访问权限**：假设你已在 entity["company","Hugging Face","ml platform company"]（HF）同意并获得模型与数据集 gated 访问（AlpaSim/Alpamayo 都明确需要 HF token/登录）。citeturn19view0turn27view0turn15view4turn28view0  
- **[A5] 是否可改权重**：默认假设你“可以下载并本地加载权重用于研究”，但不默认允许商业部署；模型卡写明权重为非商业许可。citeturn28view0turn27view0  
- **[A6] 是否拥有 NuRec 重建能力**：对“原始数据集 → NuRec 场景”链路，假设你能使用 NuRec（通常以容器/服务交付），否则只能使用官方 NuRec 预重建数据集。citeturn17view0turn17view1turn15view1  

## CoC 在 AlpaSim 与 Alpamayo 1.5 中的实现机制

本节回答“CoC 在运行 AlpaSim + Alpamayo-1.5-10B 时到底是怎么实现的”，并给出关键代码路径、函数与调用关系。

### 机制概览：CoC 是 VLM 生成文本字段，AlpaSim 负责采集与展示

Alpamayo 1.5 模型卡将输出明确分为两类：**文本（Chain-of-Causation reasoning traces 或问答文本）与轨迹（未来 6.4s、64×10Hz 的位置与旋转）**，并强调其架构是 “Cosmos-Reason2 VLM backbone + diffusion-based trajectory decoder”。citeturn28view0  

与之对应，AlpaSim 的 Alpamayo 驱动封装在推理阶段调用 Alpamayo 1.5 的轨迹采样函数，并把返回的 `extra["cot"]` 抽取为 `reasoning_text`：  
- Alpamayo 1.5 代码在 `sample_trajectories_from_data_with_vlm_rollout` 末尾检测 `kwargs["return_extra"]`，若为 True 则用 `extract_text_tokens(tokenizer, sequences)` 抽取文本字段，并与轨迹维度对齐后返回 `(pred_xyz, pred_rot, extra)`。citeturn29view2  
- 其官方测试脚本 `test_inference.py` 以 `return_extra=True` 调用该接口，并直接 `print(extra["cot"][0])`，明确把 `cot` 作为 “Chain-of-Causation”。citeturn29view5  
- AlpaSim 的 `AlpamayoBaseModel`（驱动侧通用封装）在拿到 `extra` 后检查 `"cot"` 字段，若存在则记录并把其写入 `ModelPrediction(reasoning_text=...)` 返回；同时该 reasoning 可被 `REASONING_OVERLAY` 视频布局叠加展示。citeturn14view1turn19view2  

因此：**CoC 的“生成”发生在 Alpamayo VLM 解码中；CoC 的“使用”发生在 AlpaSim 驱动封装输出结构与评估可视化中。**citeturn29view5turn14view1turn19view2turn28view0  

### 关键代码路径与函数调用关系

下列路径来自官方开源仓库，均可直接定位：

- AlpaSim（驱动封装，获取与回传 `cot`）：  
  - `src/driver/src/alpasim_driver/models/alpamayo_base.py`：构建模型输入、调用 `_run_inference`、解析 `extra["cot"]`。citeturn14view1  
  - `src/driver/src/alpasim_driver/models/alpamayo1_5_model.py`：加载 Alpamayo 1.5（`Alpamayo1_5.from_pretrained`）、创建带相机索引的 message、可选启用 CFG nav。citeturn13view0  

- Alpamayo 1.5（推理实现，返回 `extra` 包含 `cot`）：  
  - `src/alpamayo1_5/models/alpamayo1_5.py`：`sample_trajectories_from_data_with_vlm_rollout` 与 `..._cfg_nav` 在 `return_extra=True` 时返回抽取的文本 tokens。citeturn29view0turn29view2  
  - `src/alpamayo1_5/test_inference.py`：演示如何构造 `model_inputs`、调用推理方法与读取 `extra["cot"]`。citeturn29view4turn29view5  
  - `src/alpamayo1_5/load_physical_aiavdataset.py`：把 PhysicalAI 数据集接口读取到的多相机图像与 egomotion 轨迹转换成 Alpamayo 1.5 期望的输入格式（张量 shape、相机索引）。citeturn29view6  

#### Mermaid：AlpaSim + Alpamayo 1.5 的 CoC 生成与消费链路

```mermaid
flowchart TB
  subgraph Sim[AlpaSim 仿真侧]
    R[Runtime 渲染与状态推进] -->|多相机帧 + ego历史| D
    D[Driver Service: alpasim_driver] --> M
    M[MPC/Controller 跟踪轨迹] --> R
    D --> V[Eval: REASONING_OVERLAY 视频]
  end

  subgraph Driver[AlpaSim Driver 封装]
    B[AlpamayoBaseModel.predict] --> P[_preprocess_images + _create_chat_message]
    P --> T[processor.apply_chat_template -> tokenized_data]
    T --> I[组装 model_inputs\n{tokenized_data, ego_history_xyz, ego_history_rot}]
    I --> F[_run_inference]
    F -->|pred_xyz,pred_rot,extra| E[解析 extra 字段]
    E -->|extra["cot"]| O[ModelPrediction.reasoning_text]
    E -->|pred_xyz/pred_rot| X[ModelPrediction.trajectory/headings]
  end

  subgraph Model[Alpamayo 1.5 模型内部]
    F --> A1[sample_trajectories_from_data_with_vlm_rollout\n(return_extra=True)]
    A1 --> VLM[VLM 生成文本序列]
    VLM --> TXT[extract_text_tokens -> extra{...,"cot"...}]
    A1 --> Diff[Diffusion 轨迹解码器]
    Diff --> TRJ[pred_xyz/pred_rot]
  end
```

该流程图的关键节点都可在上述代码路径中找到：  
- `return_extra=True` 与 `extra["cot"]`：见 Alpamayo 1.5 推理与测试脚本。citeturn29view2turn29view5  
- `AlpamayoBaseModel` 对 `extra["cot"]` 的读取与 `reasoning_text` 输出：见 AlpaSim 驱动封装。citeturn14view1  
- Alpamayo 1.5 驱动封装对“相机索引”“CFG nav”的差异化处理：见 `alpamayo1_5_model.py` 的注释与分支。citeturn13view0  

### 输入与输出的硬约束：多相机、多帧历史、egomotion 与时间戳

Alpamayo 1.5 模型卡对默认设置非常具体：默认 4 个相机（front-wide、front-tele、cross-left、cross-right），历史窗口 0.4s（10Hz 下 4 帧/相机），输入图像分辨率 1080×1920（processor 会下采样到 320×576），并需要 egomotion 历史与时间戳。citeturn28view0  

Alpamayo 1.5 的 `load_physical_aiavdataset` 明确把数据转换为：  
- `image_frames`: `(N_cameras, num_frames, 3, H, W)`  
- `ego_history_xyz`: `(1, 1, num_history_steps, 3)`（默认 16 步=1.6s@10Hz）  
- `ego_history_rot`: `(1, 1, num_history_steps, 3, 3)`  
- 以及 future 轨迹与时间戳等字段，用于评测/对齐。citeturn29view6  

而 AlpaSim 的驱动封装把 `tokenized_data`（由 `processor.apply_chat_template` 得到）与 `ego_history_xyz/rot` 组装成 `model_inputs` 并送入 `_run_inference`，随后从 `extra["cot"]` 抽取 reasoning 文本。citeturn14view1turn13view0  

## CoC 标注需求与数据格式示例

本节专门回答“CoC 是否需要数据集有专门标注”，并给出可落地的数据格式与标注样例（用于训练/评测/对齐）。

### 是否必须专门标注：推理不需要，训练与“带 GT 的解释评测”需要

**推理阶段（Inference only）不需要数据集具备 CoC 标注**：  
AlpaSim 输出 reasoning 的依据是 Alpamayo 推理返回的 `extra["cot"]`，也即模型自行生成。只要输入满足模型卡要求的多相机帧与 egomotion 历史即可。citeturn14view1turn29view5turn28view0  

**训练/微调/严格评测阶段，需要 CoC 监督或可比较的“参考解释”**：  
- Alpamayo 1.5 模型卡披露，其训练数据包含 **约 3M 条 CoC reasoning traces**，并且标注/生成方式是混合：人类结构化 CoC 标注、VLM 自动标注、启发式规则、以及传感器轨迹/egomotion 等。citeturn28view0  
- Alpamayo-R1 论文摘要也强调 CoC 数据集是通过“自动标注 + human-in-the-loop”构建，并与驾驶行为对齐；并提到后续 RL 用于提升 reasoning 质量与 reasoning-action 一致性。citeturn7academia26  
- PhysicalAI 原始数据集卡明确提供“Reasoning Labels”目录：`reasoning/ood_reasoning.parquet`，包含一批人审 CoC，用于 VLA 模型评测，并给出 train/val 规模与字段类型（clip UUID、event cluster、人审 CoC、keyframes 等）。citeturn16view3  

结论：**如果你只是想“让模型在仿真里说出 CoC 并跑闭环”，无需额外标注；但若要“训练/对齐/比较解释质量”，必须有 CoC 标注或可自洽的替代监督信号。**citeturn28view0turn16view3turn7academia26  

### Alpamayo 1.5 推理所需数据格式示例

下面把“模型真正吃进去/吐出来”的最小必要结构抽象出来（与开源脚本一致）：

**输入（driver/model_inputs）**  
- `tokenized_data`: 由 processor 对“多相机多帧图像 + 文本 prompt（含驾驶/导航上下文）”做 chat-template 后得到的张量字典。citeturn14view1turn29view4turn28view0  
- `ego_history_xyz`: `(B=1, ns=1, T_hist=16, 3)` 默认 1.6s@10Hz。citeturn29view6turn29view4turn28view0  
- `ego_history_rot`: `(1,1,16,3,3)`。citeturn29view6turn29view4turn28view0  

**输出（pred_xyz / pred_rot / extra）**  
- `pred_xyz`, `pred_rot`: 未来 6.4s@10Hz 的轨迹（64 点），输出坐标系为 ego 车体坐标；模型卡与测试脚本都围绕该格式评测 minADE。citeturn28view0turn29view5  
- `extra`: `return_extra=True` 时返回，来自 VLM 输出序列的文本字段抽取；并与 `[B, ns, nj]` 维度对齐。citeturn29view2turn29view5  

在实际工程中，你可以将其固化为如下“接口规范”（示例为说明使用；字段名与 `"cot"` 来自官方代码）：

```python
# Alpamayo 1.5 推理接口（概念化）
model_inputs = {
  "tokenized_data": <dict of torch tensors>,  # processor.apply_chat_template(...)
  "ego_history_xyz": torch.Tensor[1,1,16,3],
  "ego_history_rot": torch.Tensor[1,1,16,3,3],
}

pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
  data=model_inputs,
  top_p=0.98,
  temperature=0.6,
  num_traj_samples=K,
  return_extra=True,
)

coc_text = extra["cot"][0, 0]   # 每条轨迹对应一条 CoC（示意）
```

该结构与官方测试脚本中 `extra["cot"]` 的读取一致。citeturn29view5turn29view2  

### CoC 标注示例：建议的最小结构与对齐方式

由于 gated 数据集文件本体不可在本报告中直接下载验证字段明细，以下给出**与公开说明一致**的“可用最小标注结构”，并标注哪些字段来源于官方描述，哪些是工程建议。citeturn16view3turn28view0turn7academia26  

**官方已说明（至少存在）**：  
- `ood_reasoning.parquet`：单 parquet，面向 OOD 场景；字段覆盖 clip UUID、event cluster、人审 CoC、keyframes（官方描述级别，并非列名）。citeturn16view3  

**工程上强烈建议补齐（便于训练/评测对齐）**：  
- 时间对齐：把 CoC 绑定到一个或多个关键帧/关键时间段（keyframes / interval）；否则“解释”难以与动作监督对齐。citeturn16view3turn7academia26  
- 决策对齐：显式编码“当前决策/动作意图”（例如减速/让行/变道），因为 Alpamayo 的 CoC 被定义为“action-grounded”。citeturn7academia26turn28view0  

下面给出一个 **JSON Lines** 形式的标注样例（示意），可用于从 parquet 转成训练样本或评测用例：

```json
{
  "clip_id": "026d... (uuid)",
  "t0_us": 5100000,
  "decision": "yield_and_slow_down",
  "keyframes_us": [5050000, 5150000, 5250000],
  "coc": [
    {"type": "observation", "text": "前方路口右侧有行人接近斑马线，左侧有来车遮挡。"},
    {"type": "prediction",   "text": "行人可能进入车道，若继续保持速度将产生近距离交互风险。"},
    {"type": "causal_link",  "text": "行人风险 -> 需要降低速度并准备停车让行。"},
    {"type": "action",       "text": "减速让行并保持车道居中，等待行人通过后再加速。"}
  ]
}
```

这类结构与模型卡对“结构化 CoC 注释”及“决策-因果链解释”的描述方向一致；实际字段可按你拿到的 `ood_reasoning.parquet` 列名映射。citeturn28view0turn16view3turn7academia26  

## 将 AlpaSim 接入 PhysicalAI 数据：NuRec 与原始数据

本节给出“接入流程（依赖、转换脚本、示例命令）”，并提供 NuRec vs 原始数据集的对比表与推荐做法。

### 直接接入 NuRec 重建数据集的流程

**适用场景**：你要快速获得可渲染、可闭环的真实日志重建场景，直接用 AlpaSim 跑 VaVAM / Alpamayo / Transfuser 等 driver，并输出 KPI 与可视化视频。citeturn6view0turn19view0turn7search3turn15view4  

**依赖与前置条件（依赖 [A1][A3][A4]）**  
- AlpaSim Onboarding 明确：其 NuRec Engine 容器要求 CUDA 12.8 与 NVIDIA Driver ≥ 570.x，并依赖 NVIDIA Container Toolkit。citeturn5view0  
- 你需要对 NuRec 数据集在 HF 同意许可证并具备访问权限（gated）。citeturn15view4turn19view0  

**数据准备（依赖 [A4]）**  
NuRec 数据集卡列出了典型场景包文件：`default.usda`、`mesh.usd`/`mesh.ply`、`checkpoint.ckpt`、`datasource_summary.json`、`data_info.json`、以及 `map.xodr`（OpenDRIVE 地图）等；并给出官方下载示例（使用 `huggingface_hub.snapshot_download` 按目录/文件下载）。citeturn15view4turn15view1  

**运行 AlpaSim + Alpamayo 1.5 的示例命令（依赖 [A2][A3][A4]）**  
AlpaSim 教程给出 Alpamayo 1.5 的准备与运行方式：  
- 需要在本机缓存或允许 driver 容器下载 `nvidia/Alpamayo-1.5-10B`，同时其 VLM backbone `nvidia/Cosmos-Reason2-8B` 也是 gated。citeturn19view0turn28view0  
- 运行命令使用 `uv run alpasim_wizard ... driver=alpamayo1_5`，并可通过 `driver.model.use_classifier_free_guidance_nav=true` 启用 CFG nav（显存需求更高）。citeturn19view0turn13view0  

```bash
# 1) 登录 HF（确保已同意模型与数据集许可）
huggingface-cli login

# 2)（可选）提前下载权重到本机 HF cache，减少容器内下载不确定性
huggingface-cli download nvidia/Alpamayo-1.5-10B
huggingface-cli download nvidia/Cosmos-Reason2-8B

# 3) 运行 AlpaSim（Alpamayo 1.5）
uv run alpasim_wizard deploy=local topology=1gpu \
  driver=alpamayo1_5 \
  wizard.log_dir=$PWD/run_alpamayo15

# 4)（可选）启用 CFG nav（更高显存）
uv run alpasim_wizard deploy=local topology=1gpu \
  driver=alpamayo1_5 \
  wizard.log_dir=$PWD/run_alpamayo15_cfg \
  driver.model.use_classifier_free_guidance_nav=true

# 5) 输出带 CoC 叠加的视频
uv run alpasim_wizard deploy=local topology=1gpu \
  driver=alpamayo1_5 \
  wizard.log_dir=$PWD/run_alpamayo15_reason \
  eval.video.video_layouts=[REASONING_OVERLAY]
```

其中 `REASONING_OVERLAY` 布局被文档定义为“第一视角相机 + reasoning 文本叠加 + 轨迹图”，用于可视化 CoC。citeturn19view2turn14view1turn29view5  

**场景与工件仓库的绑定（依赖 [A4]）**  
AlpaSim 默认场景清单（`data/scenes/sim_scenes.csv`）直接把每个 scene 的 `artifact_repo` 指向 `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`，并指定 `artifact_file` 为某个 `.usdz`；这体现了**AlpaSim 对 NuRec 数据集的“开箱即用”集成方式**。citeturn6view0turn17view0  

### 通过“原始数据集 → NuRec 场景工件 → AlpaSim”的接入流程

**适用场景**：你希望从更大规模的原始数据（133TB、306,152 clips）中挖掘场景、训练 open-loop 模型或生成特定分布的仿真场景集合，并最终在 AlpaSim 做闭环评测。citeturn16view2turn17view0turn28view0  

#### 关键事实：原始数据集不直接仿真即用

PhysicalAI 原始数据集卡明确：当前不包含 open maps 数据；场景暂不兼容 CARLA（除非用户自行生成 XODR）；并计划未来增加 XODR 以支持仿真平台。citeturn16view2 同时，它的数据组织是“按传感器分开存储 + 每 100 clips 分块 parquet”，更适合离线训练/检索/自动标注，而不是直接作为可渲染 3D 场景。citeturn16view2turn16view3  

#### 官方建议的转换链路：NCore → NuRec → USDZ → 仿真平台

NuRec 官方文档给出完整链路：  
- NuRec 要求输入数据为 **NCore 格式**；  
- 你可直接用 HF 上的 **NuRec 预重建场景数据集**进入 AlpaSim；  
- 若要自行重建，可用 HF 上的 **NCore-converted PhysicalAI 数据子集**，或把 raw dataset 用 Physical AI Data Converter 转为 NCore，然后生成辅助数据并用 NuRec 重建输出 USDZ。citeturn17view0turn17view1  
NuRec 概览还解释了 USDZ 内部通常包含 USD、checkpoint、轨迹 JSON，且可能包含 OpenDRIVE (XODR) 地图用于仿真任务。citeturn17view1  

#### 转换链路的可操作“最小闭环”方案（推荐）

如果你没有资源把 133TB 原始数据整体转换，可以先用官方 NCore 子集作为“从 raw 到 NuRec 的缩小版代表样本”。这也是 NuRec 文档推荐的做法之一。citeturn17view0turn18view0  

- **步骤一：下载 NCore 子集（依赖 [A4]）**  
NCore 数据集卡说明：该仓库包含约 1.1k clips，已转换为 NCore V4，并给出 per-clip 文件结构（`.ncore4.zarr.itar` 及各相机/激光雷达分文件）。citeturn18view0  

- **步骤二：生成 NuRec 所需 aux data 并重建为 USDZ（依赖 [A6]）**  
这是 NuRec 文档的“Generate Auxiliary Data / Use NuRec for AV”部分覆盖的内容；在本报告中我们以 NuRec 官方“流程定义”为准，但具体运行 NuRec 容器的命令细节应以你的 NuRec 安装版本为准。citeturn17view0turn18view4turn18view3turn17view1  

- **步骤三：把生成的 `.usdz` 注册为 AlpaSim scenes（依赖 [A3]）**  
你需要让 AlpaSim 的 scene CSV 指向这些 USDZ 工件（与其默认 `sim_scenes.csv` 结构一致：`scene_id / artifact_repo / artifact_file` 等），从而让 wizard 下载或读取本地工件并运行仿真。citeturn6view0turn15view4  

下面给出一个“注册 AlpaSim scene CSV”的最小脚本（示意）。它假设你已经把 NuRec 输出的 USDZ 放到了某个本地目录，并希望用“本地工件仓库”的方式喂给 AlpaSim（实现方式可能因你的 AlpaSim 配置而调整）。**这部分是工程实现建议，不是仓库现成脚本。**citeturn6view0turn17view0  

```python
# make_alpasim_scenes_csv.py
# 目的：把本地 NuRec 输出的 *.usdz 批量转成 AlpaSim 可用的 scenes CSV
# 依赖：Python 3.10+（示例）；不依赖 AlpaSim 源码，但字段应对齐 AlpaSim scenes 习惯

import csv
from pathlib import Path

def main(usdz_dir: str, out_csv: str, artifact_repo: str = "local/nurec"):
    usdz_dir = Path(usdz_dir)
    usdz_files = sorted(usdz_dir.glob("*.usdz"))

    # 参照 AlpaSim 默认 sim_scenes.csv（字段名可能随版本变化，需与你的 wizard/loader 对齐）
    fieldnames = ["scene_id", "artifact_repo", "artifact_file"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for p in usdz_files:
            scene_id = p.stem  # 以文件名作为 scene_id
            w.writerow({
                "scene_id": scene_id,
                "artifact_repo": artifact_repo,
                "artifact_file": p.name,
            })

if __name__ == "__main__":
    # 示例：python make_alpasim_scenes_csv.py /data/nurec_out scenes.csv
    import sys
    main(sys.argv[1], sys.argv[2])
```

#### 原始数据集的 CoC 标注如何进入你的训练/评测链路

如果你的目标是“训练/评测 CoC 解释质量”，原始数据集卡给出的 `reasoning/ood_reasoning.parquet` 是关键入口：它是人审 CoC 子集，可用于  
- 评测：对比模型生成的 `extra["cot"]` 与人审 CoC；  
- 微调：把人审 CoC 作为 SFT 监督；  
- 作为“高质量种子集”：再扩展自动标注生成更多 pseudo-CoC。citeturn16view3turn28view0turn7academia26  

### NuRec vs 原始数据集对比表

下表从“仿真接入”角度总结差异（条目均来自公开数据集卡与 NuRec 文档的描述；体量数值以卡片为准）。citeturn15view1turn15view4turn16view2turn16view3turn17view0  

| 维度 | PhysicalAI-Autonomous-Vehicles-NuRec | PhysicalAI-Autonomous-Vehicles（原始） |
|---|---|---|
| 面向用途 | 处理后的 NuRec 重建场景，用于 SFT/Eval/RL 工作流与仿真渲染 citeturn15view1 | 大规模多传感器日志，用于训练/检索/自动标注/离线评测 citeturn16view2turn16view3 |
| 典型文件 | `default.usda`、`mesh.usd/.ply`、`checkpoint.ckpt`、`data_info.json`、`map.xodr`、`labels.json`、前视视频等 citeturn15view4turn15view1 | 分传感器分块 parquet；metadata/labels/calibration；Reasoning labels 为单 parquet (`ood_reasoning.parquet`) citeturn16view3turn16view2 |
| 与 AlpaSim 的兼容性 | 直接兼容：AlpaSim scenes 默认指向该数据集作为工件仓库，NuRec 文档也点名 AlpaSim 可直接使用预重建数据 citeturn6view0turn17view0 | 不直接兼容：明确“不含 open maps”，暂不兼容 CARLA；要进 AlpaSim 通常需先 NuRec 重建生成 USDZ citeturn16view2turn17view0 |
| CoC/Reasoning 标注 | 提供 `labels.json` 用于按行为/道路/天气等过滤场景（用于检索/采样，不等同 CoC） citeturn15view1turn15view4 | 提供针对 OOD 的人审 CoC 子集 `reasoning/ood_reasoning.parquet`，用于 VLA 评测 citeturn16view3 |
| 版本信息 | 26.02（NuRec 26.01 构建、处理数缩减等）、25.07（新增 labels.json、前视视频等） citeturn15view1turn15view2 | 26.03（新增 offline 优化特征、改名 feature_presence 等）、25.10 初始发布 citeturn16view2 |
| 若你想“闭环跑起来” | 首选：直接用该数据集 | 必须先做转换/重建（或改用官方 NuRec 预重建） |

## 推荐接入方案与验证评估

### 推荐方案

综合可接入性、成本与可复现性，建议采用“两层数据策略”：

- **闭环仿真评测与可视化（首选 NuRec）**  
  直接以 NuRec 预重建数据集作为 AlpaSim scenes 工件源，使用 `driver=alpamayo1_5` 跑闭环，并用 `REASONING_OVERLAY` 输出 CoC 叠加视频。这条路径最短、最符合官方设计，也与 NuRec 文档“用预重建数据接入 AlpaSim”的建议一致。citeturn17view0turn6view0turn19view2  

- **大规模训练/挖掘/解释评测（原始数据 + CoC 子集）**  
  用原始数据集做 open-loop 训练与场景挖掘；用其 `ood_reasoning.parquet` 子集做 CoC 解释质量评测与/或微调种子；若需要闭环，则对筛选出的 clips 走 NCore→NuRec 重建链路，生成 USDZ 并注册为 AlpaSim scenes。citeturn16view3turn16view2turn17view0turn18view0  

这与 Alpamayo 1.5 模型卡给出的评测习惯一致：其公开指标包含 closed-loop（AlpaSim 上、NuRec 数据集的场景）与 open-loop（PhysicalAI 原始数据集样本上的 minADE）两类。citeturn28view0  

### 可执行的验证方法与评估建议

**单机快速健康检查（依赖 [A1][A2][A4]）**  
使用 Alpamayo 1.5 官方 `test_inference.py`：  
- 它会构造 `model_inputs`（tokenized_data + ego_history），调用 `sample_trajectories_from_data_with_vlm_rollout(..., return_extra=True)`，打印 `extra["cot"]` 并计算 `minADE`；若 `minADE >= 1.0m` 会给出提示，表明采样存在随机性。citeturn29view4turn29view5  

**AlpaSim 闭环验证（依赖 [A2][A3][A4]）**  
- 用 `eval.video.video_layouts=[REASONING_OVERLAY]` 生成带 CoC 文本叠加的视频，确认推理链路从 driver 输出进入评估渲染。citeturn19view2turn14view1  
- AlpaSim 输出日志可包含 ASL 记录（`rollout.asl` 等），用于离线分析与复盘（例如把 driver 输出、状态序列与 KPI 对齐）。citeturn4view1  

**量化指标建议（来源于官方公开口径与模型卡）**  
- 轨迹精度：open-loop `minADE_6`（模型卡示例在 PhysicalAI-AV 上给出 6.4s horizon 的 minADE 数值）。citeturn28view0  
- CoC 解释质量：模型卡提到可用 LingoQA/Lingo-Judge 类基准做 reasoning 评测；你也可用原始数据集的人审 CoC 子集作为参考解释进行对齐评测。citeturn28view0turn16view3  
- 闭环 KPI：模型卡披露其 closed-loop 在 AlpaSim（NuRec 场景）上有 “AlpaSim Score” 指标；论文摘要还讨论了 off-road rate、close encounter rate 等安全相关指标与 RL 后训练对 reasoning/action consistency 的影响（这些属于“官方论文口径”，具体实现以 AlpaSim/scorer 配置为准）。citeturn28view0turn7academia26  

### 额外说明：若你希望“自定义 CoC”但没有标注

如果你计划在自有数据或新域数据上引入 CoC，而暂时没有人审标注，可采用与论文/模型卡一致的思路：  
- 用强语言模型/规则/仿真事件提取生成“伪 CoC”（auto-labeling），再用小规模 human-in-the-loop 做 QC；  
- 或用“解释质量 critic + reasoning-action 一致性惩罚”做 RL 后训练（论文摘要明确提到这两类目标）。citeturn7academia26turn28view0  

在工程实现上，你至少需要保证：  
- CoC 与可观测事件/关键帧时间对齐；  
- CoC 与轨迹/动作决策一致（否则会出现“解释与行为矛盾”的模式崩坏）。citeturn16view3turn7academia26