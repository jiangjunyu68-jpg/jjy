# AlpaSim Runtime 工作流详解

> 本文梳理 `alpasim/src/runtime/alpasim_runtime/` 的完整工作流：从 CLI 启动到事件驱动主循环，再到单步流水线的每一个事件及其调用的服务侧函数。
>
> 所有 runtime 侧路径均相对于 `alpasim/src/runtime/alpasim_runtime/`。

---

## 一、架构概述

Runtime 是一个**优先级事件堆驱动的闭环仿真器**。系统中每个组件都被建模成"可自我调度的事件"，放入一个按 `(timestamp_us, priority)` 排序的最小堆 `EventQueue`，主循环不断弹出最早、优先级最小的事件并执行。

每个控制步内，按以下因果顺序推进一次世界状态：

```
render → policy(driver) → controller → physics(ego) → traffic → physics(traffic) → step-commit
```

提交后的新 ego 位姿又驱动下一步的渲染，如此循环直到末帧。全程经 `MessageBroadcaster` 落 ASL 日志并在线评估。

---

## 二、顶层启动链路（进入仿真前）

`simulate/__main__.py` 是 CLI 入口：

```
run_simulation()                          # __main__.py:198
  └─ build_simulation_request()           # 按 scene 构造 RolloutSpec（含 autoresume 跳过已完成）
  └─ _run_one_shot_request()              # :270
       └─ DaemonEngine.startup()          # daemon/engine.py：连接各微服务
       └─ DaemonEngine.simulate(request)  # 把 rollout 分发给 worker 进程
  └─ 全部 rollout 完成 → merge telemetry → generate plot → 后处理 eval 聚合
```

- 支持两种模式：`--serve`（常驻 gRPC daemon）或 CLI 一次性运行
- `DaemonEngine` 持有到 sensorsim / driver / physics / trafficsim / controller 的连接，把每个 scene 的多个 rollout 分发到 `nr_workers` 个 worker
- 每个 rollout 最终构造一个 **`EventBasedRollout`**（`event_loop.py`），这是 runtime 工作流的核心

---

## 三、单次 rollout 的准备阶段

`EventBasedRollout.__post_init__`（`event_loop.py:108`）+ `run()` 开头：

1. **Prerun 预热窗口** — 裁出 `[t0, t1]` 一小段 GT 历史，给 ego/traffic 轨迹补上初始位姿和动力学量（速度/偏航率），确保首帧 sensorsim/driver 有上下文（`event_loop.py:115-145`）
2. **会话建立**（`run()` :411-475）— 为各服务开 rollout session：
   - sensorsim / physics / controller 先建会话
   - 拉取 sensorsim 可用相机，与本地 `camera_catalog` 合并，构造 `RuntimeCamera`
   - 把相机定义发给 driver 建 driver session
   - 用 ego AABB GT 轨迹建 trafficsim session
3. **初始 physics 修正** ego 轨迹（地面吸附）
4. **sensorsim 预热**（`_warmup_sensorsim`，:230）发一次空渲染请求
5. 构造 `RolloutState`（共享世界状态）+ 生成初始事件队列

---

## 四、事件驱动主循环

核心抽象在 `events/base.py`：

```python
while event_queue:                        # event_loop.py:509
    event = event_queue.pop()             # 取时间最早、优先级最小的事件
    await event.handle(state, event_queue)
```

- `RecurringEvent`（`events/base.py:192`）：`handle()` = 执行 `run()` → 把自己的 timestamp 推进一个 `interval_us` → 重新入队。每类事件按各自频率自动重复，**无需中央 tick 循环**
- `SimulationEndEvent` 在末尾时间戳抛 `EndSimulationException` 终止循环

### 事件优先级表（`events/base.py:21` `EventPriority`）

| Pri | 事件 | 角色 |
|----|------|------|
| 10 | GroupedRenderEvent | 渲染相机图像，派发给 driver |
| 20 | PolicyEvent | 收集观测，查询 driver |
| 30 | SimulationEndEvent | 终止循环（仅末帧） |
| 40 | ControllerEvent | 跑 controller + 车辆模型 |
| 50 | PhysicsEvent(EGO) | ego 位姿地面修正 |
| 60 | TrafficEvent | 交通仿真 |
| 70 | PhysicsEvent(TRAFFIC) | 交通位姿地面修正 |
| 80 | StepEvent | 提交状态，记录位姿，开下一步 |

---

## 五、主循环 & 启动函数位置

| 步骤 | 函数 | 位置 |
|------|------|------|
| 仿真主循环 | `EventBasedRollout.run()` | `event_loop.py:394` |
| └ 事件分发 | `while event_queue: event.handle(...)` | `event_loop.py:509-514` |
| rollout 准备（prerun/动力学初始化） | `EventBasedRollout.__post_init__` | `event_loop.py:108` |
| 初始事件投放 | `_create_initial_events` | `event_loop.py:313` |
| sensorsim 预热 | `_warmup_sensorsim` | `event_loop.py:230` |
| 事件基类（堆排序） | `Event.__lt__` | `events/base.py:162` |
| 自调度逻辑 | `RecurringEvent.handle` | `events/base.py:217` |

---

## 六、单步流水线（每一步的函数位置）

每一步以「runtime 侧 handler → 调用的服务侧函数」成对列出。
服务侧路径相对于 `alpasim/src/runtime/alpasim_runtime/services/`。

### Pri 10 — 渲染环境 `GroupedRenderEvent`

| 子步 | 函数 | 位置 |
|------|------|------|
| 入口 | `GroupedRenderEvent.run` | `events/camera.py:83` |
| 聚合渲染 | `_render_aggregated` | `events/camera.py:125` |
| 并行渲染 | `_render_parallel` | `events/camera.py:149` |
| → 调 sensorsim（聚合） | `SensorsimService.aggregated_render` | `services/sensorsim_service.py:281` |
| → 调 sensorsim（单相机） | `SensorsimService.render` | `services/sensorsim_service.py:338` |
| → 构造渲染请求 | `construct_rgb_render_request` | `services/sensorsim_service.py:199` |
| → 图像推给 driver | `DriverService.submit_image` | `services/driver_service.py:109` |

> 渲染请求的视点是 `state.ego_trajectory`（上一个 `StepEvent` 提交的最新 ego 位姿）。实际像素由外部 **NRE 服务**通过 gRPC 渲染，runtime 侧只有 `SensorsimService` 客户端代理。

### Pri 20 — 策略决策 `PolicyEvent`

| 子步 | 函数 | 位置 |
|------|------|------|
| 入口 | `PolicyEvent.run` | `events/policy.py:64` |
| → 提交 egopose | `DriverService.submit_trajectory` | `services/driver_service.py:134` |
| → 生成路线 | `RouteGenerator.generate_route` | `route_generator.py` |
| → 提交路线 | `DriverService.submit_route` | `services/driver_service.py:167` |
| → 提交录制 GT | `DriverService.submit_recording_ground_truth` | `services/driver_service.py:189` |
| → **查询 driver（核心）** | `DriverService.drive` | `services/driver_service.py:214` |
| → 噪声系→真值系变换 | `transform_trajectory_from_noisy_to_true_local_frame` | `events/policy.py:184` |
| 传感器对齐校验 | `assert_sensors_up_to_date` | `events/policy.py:159` |

### Pri 30 — 终止 `SimulationEndEvent`

| 子步 | 函数 | 位置 |
|------|------|------|
| 抛异常终止 | `SimulationEndEvent.handle` | `events/base.py:237` |

### Pri 40 — 控制器 `ControllerEvent`

| 子步 | 函数 | 位置 |
|------|------|------|
| 入口 | `ControllerEvent.run` | `events/controller.py:43` |
| 跑 controller+车辆模型 | `ControllerEvent._run_controller` | `events/controller.py:67` |
| → 调 controller 服务 | `ControllerService.run_controller_and_vehicle` | `services/controller_service.py:193` |
| → 构造请求 | `create_run_controller_and_vehicle_request` | `services/controller_service.py:63` |

### Pri 50 — ego 地面修正 `PhysicsEvent(EGO)`

| 子步 | 函数 | 位置 |
|------|------|------|
| 分发入口 | `PhysicsEvent.run` | `events/physics.py:59` |
| ego 分支 | `PhysicsEvent._run_ego` | `events/physics.py:80` |
| → 调 physics | `PhysicsService.ground_intersection` | `services/physics_service.py:43` |

### Pri 60 — 交通仿真 `TrafficEvent`

| 子步 | 函数 | 位置 |
|------|------|------|
| 入口 | `TrafficEvent.run` | `events/traffic.py:43` |
| → 调 trafficsim | `TrafficService.simulate_traffic` | `services/traffic_service.py:148` |

### Pri 70 — 交通地面修正 `PhysicsEvent(TRAFFIC)`

| 子步 | 函数 | 位置 |
|------|------|------|
| traffic 分支 | `PhysicsEvent._run_traffic` | `events/physics.py:113` |
| → 调 physics | `PhysicsService.ground_intersection` | `services/physics_service.py:43` |

### Pri 80 — 提交状态 `StepEvent`

| 子步 | 函数 | 位置 |
|------|------|------|
| 入口（提交+开下一轮） | `StepEvent.run` | `events/step.py:51` |
| → 写 ASL 日志 | `log_actor_poses` | `events/step.py:115` |

---

## 七、状态贯穿与扇出

- **`StepContext`**（`events/state.py:43`）：单步内的"接力棒"。每个事件只写自己阶段的字段，下游事件读取。`StepEvent` 是**唯一**真正提交（mutate）`RolloutState` 轨迹的地方
- **`RolloutState`**（`events/state.py:97`）：一次 rollout 中所有事件共享的可变世界状态（ego_trajectory 真值、ego_trajectory_estimate 估计、traffic_objs、step_context）
- **`MessageBroadcaster`**（`event_loop.py:165`）：扇出点，每次状态推进同时写 **ASL 日志** 和送给在线 **RuntimeEvaluator**
- **noisy vs true frame**：driver 在带噪声的估计 rig frame 工作，`policy.py:184` 负责把输出映射回 true local frame

---

## 八、结束与评估

主循环结束后（`event_loop.py:526`）：

1. drain 剩余异步任务
2. 跑 `RuntimeEvaluator.run_evaluation`
3. `mark_rollout_complete`
4. 打印 realtime ratio（仿真秒数 / 墙钟秒数）

所有 rollout 完成后回到 `__main__.py` 做跨 rollout 的 eval 聚合。

---

## 九、闭环示意

```
StepEvent(80) 提交新 ego 位姿
      │
      ▼
GroupedRenderEvent(10) 用新位姿渲染新画面 ──► PolicyEvent(20) 喂给 driver
      ▲                                              │
      │                                              ▼
      └──────── 下一控制步 ◄── StepEvent(80) ◄── Controller/Physics/Traffic(40~70)
```
