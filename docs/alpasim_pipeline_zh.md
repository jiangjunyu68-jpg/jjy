# AlpaSim 完整 Pipeline 详解

## 1. 总览

AlpaSim 的整体 pipeline 可以分为三个阶段：

```
[配置与启动阶段]  →  [仿真执行阶段]  →  [评测与输出阶段]
      wizard              runtime                eval
                       driver / controller
                       physics / sensorsim
```

下图展示了数据在各服务之间的流转：

```
用户命令
  │
  ▼
wizard (配置组装 + 部署)
  │  生成 docker-compose.yaml + 各服务 YAML
  ▼
Docker Compose 拉起所有容器
  │
  ├──► sensorsim / NRE (渲染引擎，USD 场景)
  │
  ├──► driver (自车策略模型)
  │
  ├──► controller (MPC 轨迹跟踪)
  │
  ├──► physics (地面吸附 / 物理修正)
  │
  └──► runtime (仿真主循环调度)
         │  rollout 结束
         ▼
        eval (指标计算 + 视频生成)
         │
         ▼
        输出目录：rollouts/ aggregate/ telemetry/
```

---

## 2. 阶段一：配置与启动（wizard）

### 2.1 用户入口

用户通过 Hydra CLI 传入配置 group 组合：

```bash
uv run alpasim_wizard \
  deploy=local \
  topology=1gpu \
  driver=vavam \
  wizard.log_dir=$PWD/my_run
```

入口文件：`src/wizard/alpasim_wizard/__main__.py` → `main_wrapper()` → Hydra 解析。

### 2.2 wizard 内部执行步骤

```
1. validate_config(cfg)
   └─ 校验 deploy / driver / topology 三个必选 config group 是否齐全

2. update_scene_config(cfg)
   └─ 根据 scenes.test_suite_id / scenes.limit_to_first_n 等筛选场景列表

3. AlpasimWizard.create(cfg)
   └─ 构建 WizardContext
      ├─ 查询/下载 Hugging Face 场景工件（USDZ、USD、xodr 等）
      │  → USDZManager / fetch_artifacts()
      ├─ 分配 GPU、端口（PortAllocator）
      └─ 确定每个服务的挂载路径

4. wizard.cast()
   ├─ 生成 docker-compose.yaml
   ├─ 生成 runtime-config.yaml / driver-config.yaml
   ├─ 生成 generated-network-config.yaml
   ├─ 生成 generated-user-config-{i}.yaml（每个场景实例一份）
   ├─ 生成 eval-config.yaml
   └─ 执行 docker compose up（拉起所有容器）
```

### 2.3 配置文件体系（Hydra config groups）

| 配置 group | 说明 | 可选值 |
|---|---|---|
| `deploy` | 部署方式 | `local`（Docker Compose） |
| `topology` | GPU 拓扑 | `1gpu`、多 GPU 拓扑 |
| `driver` | 自车策略 | `vavam`、`alpamayo1`、`alpamayo1_5`、`manual`、`transfuser` |
| `physics` | 物理修正 | 默认启用、`disabled` |
| `scenes` | 场景配置 | `test_suite_id`、`limit_to_first_n`、自定义 CSV |

---

## 3. 阶段二：仿真执行（runtime 调度链路）

### 3.1 各服务职责

| 服务 | 职责 |
|---|---|
| **runtime** | 仿真主循环调度，向其他服务分发任务，记录 ASL 日志 |
| **sensorsim / NRE** | 渲染多路相机图像（USD 场景），以 gRPC 流回传给 runtime |
| **driver** | 接收图像 + ego 位姿 + 路线，输出未来轨迹（及 CoT 推理文本） |
| **controller** | 接收轨迹，通过 MPC 转换为车辆推进结果 |
| **physics** | 把 ego 和目标物体"压回地面"，消除穿模和离地 |

### 3.2 单步仿真循环（per-step）

每一个仿真时间步，runtime 按以下顺序串联各服务：

```
runtime 主循环（每步 ~100ms / 10Hz）
  │
  ├─1─► sensorsim/NRE
  │       输入：当前 ego 位姿 + 场景状态（USD）
  │       输出：多路相机图像帧（RGB/深度等）
  │       协议：gRPC streaming
  │
  ├─2─► driver
  │       输入：相机图像帧 + ego 历史轨迹 + 高精地图/路线 + 目标物状态
  │       输出：预测的未来轨迹（N 条候选轨迹 + 可选 CoT 推理文本）
  │       协议：gRPC
  │
  ├─3─► controller（MPC）
  │       输入：driver 输出的轨迹
  │       输出：车辆动力学推进结果（速度 + 方向盘等控制量）
  │       协议：gRPC / 进程内调用
  │
  ├─4─► physics
  │       输入：控制后的 ego 新位姿 + 目标物位姿
  │       输出：吸附地面后修正的位姿
  │       协议：gRPC
  │
  └─5─► runtime 状态更新
          ├─ 更新场景状态（ego + 目标物位姿）
          ├─ 写入 ASL 日志（rollout.asl）
          └─ 判断 rollout 是否结束（碰撞 / 超时 / 到达终点）
```

### 3.3 gRPC 通信协议

各服务之间使用 gRPC + protobuf 通信，proto 定义在 `src/grpc/`，通过 `setup_local_env.sh` 中的 `compile_grpc()` 编译。

主要消息类型：
- `SensorRequest` / `SensorResponse`：sensorsim 图像帧
- `PredictRequest` / `PredictResponse`：driver 轨迹预测
- `ControlRequest` / `ControlResponse`：controller 推进结果
- `PhysicsRequest` / `PhysicsResponse`：物理修正

### 3.4 ASL 日志格式

runtime 把每一步的所有消息都序列化到 `rollout.asl`（AlpaSim Log）文件。这是评测阶段的唯一输入来源。

---

## 4. Driver 内部流程（以 Alpamayo 1.5 为例）

```
driver 容器内部（每步）
  │
  ├─ 接收 runtime 下发的 PredictRequest
  │   └─ 多路相机图像 + ego 历史 + 路线 prompt
  │
  ├─ AlpamayoBaseModel.predict()
  │   ├─ _preprocess_images()：归一化、resize、堆叠时序帧
  │   ├─ _create_chat_message()：拼装 VLM 对话格式 prompt
  │   ├─ processor.apply_chat_template()：tokenize
  │   └─ _run_inference()
  │       └─ sample_trajectories_from_data_with_vlm_rollout(
  │             model_inputs, return_extra=True
  │          )
  │           ├─ VLM 解码：生成 Chain-of-Causation 文本
  │           └─ Diffusion decoder：生成未来 6.4s / 64 帧轨迹
  │
  ├─ 解析 extra["cot"] → reasoning_text
  │
  └─ 返回 ModelPrediction
      ├─ trajectories（N 条候选，每条 64 个位置点）
      └─ reasoning_text（CoT，用于 REASONING_OVERLAY 视频叠加）
```

---

## 5. 阶段三：评测与输出（eval）

### 5.1 eval 触发时机

每个 rollout 结束后（`_complete` 标记写入），runtime 触发 eval 服务对该 rollout 的 ASL 日志进行评测。

### 5.2 eval 内部流程

```
eval 容器（per rollout）
  │
  ├─ 读取 rollout.asl
  ├─ 解析所有步骤的 ego 轨迹 + 目标物状态 + 控制量
  │
  ├─ 计算仿真指标（metrics）
  │   ├─ 碰撞率
  │   ├─ 路线完成率
  │   ├─ 舒适度指标（jerk / 加速度）
  │   └─ 自定义插件指标
  │
  ├─ 输出 metrics.parquet（单 rollout）
  │
  ├─ 生成评测视频（*.mp4）
  │   └─ 可选布局：REASONING_OVERLAY（叠加 CoT 文本）
  │
  └─ 聚合阶段（所有 rollout 结束后）
      ├─ 输出 aggregate/metrics_results.txt
      ├─ 输出 aggregate/metrics_results.png
      ├─ 输出 aggregate/metrics_unprocessed.parquet
      └─ 输出 aggregate/videos/
```

### 5.3 输出目录结构

```
{wizard.log_dir}/
├── docker-compose.yaml
├── driver-config.yaml
├── eval-config.yaml
├── generated-network-config.yaml
├── generated-user-config-0.yaml
├── run_metadata.yaml
├── wizard-config.yaml
├── wizard-config-loadable.yaml
├── metrics_plot.png              ← runtime 生成的性能图
│
├── rollouts/
│   └── {scene_id}/
│       └── {rollout_uuid}/
│           ├── rollout.asl       ← 原始仿真日志
│           ├── metrics.parquet   ← 单 rollout 评测结果
│           ├── *.mp4             ← 评测视频
│           └── _complete         ← rollout 成功标记
│
├── aggregate/
│   ├── metrics_results.txt
│   ├── metrics_results.png
│   ├── metrics_unprocessed.parquet
│   └── videos/
│
└── telemetry/
    └── metrics.prom              ← runtime 性能遥测（Prometheus 格式）
```

---

## 6. 插件扩展机制

AlpaSim 各层均支持插件扩展，通过 Python entry_points 注册，`alpasim-info` 命令可查看当前已注册插件：

| 插件类型 | 注册位置 | 示例 |
|---|---|---|
| Driver 模型 | `alpasim.drivers` | `vavam`、`alpamayo1`、`alpamayo1_5`、`transfuser`、`manual` |
| Controller MPC | `alpasim.controllers` | `linear`、`nonlinear` |
| Hydra config | `alpasim.configs` | `transfuser` |
| Eval 指标 | `alpasim.metrics` | 自定义指标插件 |

插件安装方式：把插件目录加入 `uv workspace`（`plugins/*`），`setup_local_env.sh` 会自动识别并安装。

---

## 7. 完整 Pipeline 时序图

```
用户        wizard          runtime         NRE/sensorsim    driver        controller    physics       eval
 │            │                │                  │             │               │            │            │
 │ alpasim_  │                │                  │             │               │            │            │
 │ _wizard   │                │                  │             │               │            │            │
 ├──────────►│                │                  │             │               │            │            │
 │            │ validate+      │                  │             │               │            │            │
 │            │ download scene │                  │             │               │            │            │
 │            │ gen yamls      │                  │             │               │            │            │
 │            │ docker compose │                  │             │               │            │            │
 │            │ up ───────────►│ start            │             │               │            │            │
 │            │                │─────────────────►│ start       │               │            │            │
 │            │                │──────────────────────────────►│ start         │            │            │
 │            │                │─────────────────────────────────────────────►│ start      │            │
 │            │                │──────────────────────────────────────────────────────────►│ start      │
 │            │                │                  │             │               │            │            │
 │            │                │◄── for each rollout ─────────────────────────────────────────────────── │
 │            │                │                  │             │               │            │            │
 │            │                │ [每步仿真循环 10Hz]│             │               │            │            │
 │            │                │─────────────────►│ render req  │               │            │            │
 │            │                │◄─────────────────│ images      │               │            │            │
 │            │                │──────────────────────────────►│ predict req   │            │            │
 │            │                │◄──────────────────────────────│ trajectories  │            │            │
 │            │                │─────────────────────────────────────────────►│ control req│            │
 │            │                │◄─────────────────────────────────────────────│ new pose   │            │
 │            │                │──────────────────────────────────────────────────────────►│ physics req│
 │            │                │◄──────────────────────────────────────────────────────────│ fixed pose │
 │            │                │ write ASL        │             │               │            │            │
 │            │                │                  │             │               │            │            │
 │            │                │ [rollout 结束]    │             │               │            │            │
 │            │                │──────────────────────────────────────────────────────────────────────►│
 │            │                │                  │             │               │            │ eval ASL   │
 │            │                │                  │             │               │            │ metrics+   │
 │            │                │                  │             │               │            │ video      │
 │            │                │◄──────────────────────────────────────────────────────────────────────│
 │            │                │                  │             │               │            │            │
 │ 输出结果   │                │                  │             │               │            │            │
 │◄──────────│                │                  │             │               │            │            │
```

---

## 8. 关键设计原则

1. **微服务 + gRPC**：所有服务独立容器，协议统一，driver 可热插拔
2. **Hydra 配置组合**：deploy / driver / topology / physics 正交组合，无需改代码
3. **ASL 作为唯一日志源**：所有评测从 ASL 派生，仿真与评测解耦
4. **uv workspace + entry_points 插件**：新模型/新指标以插件形式接入，不修改核心
5. **NuRec 场景工件**：场景以 USDZ/USD 格式存储在 Hugging Face，wizard 按需下载
