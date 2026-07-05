# AlpaSim 仿真频率对齐经验

> 适用场景：用自定义 USDZ + 自选 driver 跑 AlpaSim 仿真，调时序参数前必读。
> 形成背景：scene-0061 跑 A1.5 时连续 2 次因 `Cameras not up to date` 失败。

## 1. 仿真链路的 4 层频率

```
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  ① sensorsim     │    │  ② driver        │    │  ③ runtime       │    │  ④ physics       │
│  渲染相机        │◀───│  推理            │◀───│  control 主循环  │───▶│  积分            │
│  frame_interval  │    │  每次返回        │    │  control_timestep│    │  内部 100+ Hz    │
│  shutter_duration│    │  6.4s 轨迹       │    │  n_sim_steps     │    │  (不暴露)        │
└──────────────────┘    └──────────────────┘    └──────────────────┘    └──────────────────┘
```

每层都有自己的频率，**只有第 1 和第 3 层之间是强约束**。

## 2. 强约束：相机 ≥ control（必须对齐）

| 项 | 来源 | 含义 |
|---|---|---|
| `runtime.simulation_config.cameras.N.frame_interval_us` | wizard | sensorsim 渲染节奏 |
| `runtime.simulation_config.control_timestep_us` | wizard | runtime 调用 driver 的间隔 |

**规则**：`frame_interval_us ≤ control_timestep_us`，**且最好相等或整数倍**。

错位时 runtime 在每个 control 步检查"最新相机帧是否够新"，过期就抛：

```
ValueError: Cameras not up to date at <timestamp>: ['<camera_logical_id>']
runtime/event_loop.py:<line>
```

## 3. 弱约束：可独立的频率

| 频率 | 默认/典型值 | 为什么不需要对齐 |
|---|---|---|
| nuScenes 原始相机 | 12 Hz | sensorsim **重新渲染 3DGS volume**，不复用源帧 |
| nuScenes LIDAR | 20 Hz | 仿真不把 LIDAR 作为 driver 输入 |
| nuScenes ego_pose | ~50 Hz | 训练时插值，运行时由 physics 接管 |
| physics 内部积分 | 100+ Hz | physics 容器自管，wizard 不暴露 |
| 视频导出 fps | 5 | 只给人看 |
| driver 输出轨迹 | 模型固定 | A1.5: 10 Hz × 6.4s = 64 waypoints |

## 4. 三个 driver 的默认配置

| Driver | control_timestep | frame_interval | force_gt | n_sim_steps | 用例 |
|---|---|---|---|---|---|
| `manual` | 200 ms (5 Hz) | 100 ms (10 Hz) | 3.0 s | 100 | 人在环或 dummy |
| `vavam` | 500 ms (2 Hz) | 500 ms (2 Hz) | 3.0 s | 100 | VAM 慢，相机也降到 2 Hz |
| `alpamayo1_5` | 100 ms (10 Hz)* | 100 ms (10 Hz) | 1.7 s | 200 | A1.5 模型 |

*A1.5 的 `control_timestep_us=100000` 是 alpasim 全局默认（不在 alpamayo_configs.yaml 里显式给），所以**复用 vavam 配置时只把 cameras 抄过去会错位**——这是踩过的坑。

## 5. 时间锚点：仿真起点的几个偏移

```
USDZ clip 起点 (t=0)
   │
   ├── time_start_offset_us  ──→  仿真开始（典型 300-500 ms）
   │
   ├── force_gt_duration_us   ──→  强制走录制 GT 轨迹的时长
   │                              (让 driver 先看到上下文，A1.5 需要 4 帧)
   │
   ├── n_sim_steps × control_timestep_us  ──→  仿真总时长
   │   例：200 × 100 ms = 20 s ≈ nuScenes scene 长度
   │
   └── 每 control_timestep_us:
         shutter 在 t - first_frame_offset_us 之前 30 ms 打开
         → sensorsim 渲染 → driver 推理 → 控制 → physics
```

**注意**：`n_sim_steps × control_timestep_us` 应略短于 USDZ clip 的 `sequence_timestamp_interval_us` 长度，否则末尾会"跑出 clip"。

## 6. 调试速查表

| 症状 | 根因 | 修法 |
|---|---|---|
| `Cameras not up to date at <ts>: [<cam>]` | camera frame_interval > control_timestep | 把 cameras.*.frame_interval_us 调到 ≤ control_timestep_us |
| `Camera '<cam>' is not defined for scene '<scene>'` | 默认 cameras 列表里有 USDZ 没 baked 的相机名 | 整体替换 `runtime.simulation_config.cameras=[{...}]`，只保留 USDZ 里有的 |
| 仿真跑完但车基本不动（progress < 0.4） | driver 是 manual 或失效 | 换 vavam / alpamayo1_5，并核对模型实际输出 |
| 仿真早结束 / clip 跑出末尾 | n_sim_steps × control_timestep_us > clip 长度 | 减小 n_sim_steps 或 control_timestep_us |
| Driver 推理 wall-clock > control_timestep | A1.5 在小 GPU 上太慢 | 增大 control_timestep_us 同时按比例增大 frame_interval_us |
| `planner_delay_us` 报错 | runtime 假定 0 延迟但 driver 实际更慢 | 把 driver 移到独立 GPU 加速，或在 wizard 里调 `planner_delay_us` |

## 7. Hydra override 模板

完全替换 cameras 列表（不要用 `.0.logical_id` 这种偏量改法，否则剩下的 entries 还在）：

```bash
'runtime.simulation_config.cameras=[{logical_id: CAM_FRONT, height: 1080, width: 1920, frame_interval_us: 100000, shutter_duration_us: 30000, first_frame_offset_us: -30000}]'
```

driver 订阅同名相机：

```bash
'driver.inference.use_cameras=[CAM_FRONT]'
eval.scorers.image.camera_logical_id=CAM_FRONT
eval.video.camera_id_to_render=CAM_FRONT
```

## 8. 实测记录（scene-0061，nuScenes-mini）

| Run | control_ts | frame_int | 结果 | dist_traveled | progress |
|---|---|---|---|---|---|
| manual | 100 ms | 100 ms | COMPLETED 18.6 s | 27.4 m | 34.7%（满刹后滑行）|
| vavam | 500 ms | 500 ms | COMPLETED 18.5 s | 122.6 m | 100% |
| A1.5 v1 | 100 ms | 100 ms (4 cam) | FAILED | — | tele 相机不存在于 USDZ |
| A1.5 v2 | 100 ms | **500 ms** | FAILED | — | Cameras not up to date |
| A1.5 v3 | 100 ms | 100 ms (1 cam) | COMPLETED 18.9 s（255 s wall, 0.07× real-time）| 56.7 m | 63.8%（**指标好但视频翻车**，OOD 严重） |

### 关于 A1.5 v3 指标的 caveat

- `collision_any=0` 不可信：USDZ 用空 CuboidsComponent，没有任何标注障碍物给 physics 当参照
- `progress` 是投影进度：ego 横向甩飞 + 拐回来 + 再甩飞，照样涨
- `dist_to_gt_trajectory` 是**全程平均**：前 1.7s 有 force_gt 兜底，后半段实际越来越偏
- A1.5 训练分布（NVIDIA 4 摄 1900×1080 120° f-theta + 30° tele）和 nuScenes CAM_FRONT（1600×900 ~70° pinhole）严重 OOD。`CAMERA_NAME_TO_INDEX["CAM_FRONT"]=1` 只解决了崩溃，没解决分布不匹配。
- **vavam 更适合 nuScenes 派生 USDZ**：vavam 内部 rectification target 就是 nuScenes pinhole 内参（focal=1545，1920×1080），同源分布

## 9. 一句话规则

> **改 driver 时不要只复制 cameras 块，还要复制（或显式覆盖）`control_timestep_us`、`n_sim_steps`、`force_gt_duration_us`。三者必须同源。**
