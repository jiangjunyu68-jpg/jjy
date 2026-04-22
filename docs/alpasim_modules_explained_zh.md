# AlpaSim 仓库模块构造与功能详解

## 1. 总体判断

AlpaSim 的核心不是某一个模型，而是一套“可替换组件 + 统一协议 + 统一调度”的自动驾驶研究仿真框架。它的三个设计目标在 `README.md` 和 `docs/DESIGN.md` 里写得很明确：

1. 传感器保真度
2. 横向扩展能力
3. 面向研究的可 hack 性

同时它也明确说明了一件事：**实时且极高精度的物理仿真不是主要目标**。这决定了它的实现方式更偏“研究型微服务平台”，而不是传统游戏引擎式单体仿真器。

---

## 2. 根目录和工作区层面的构造

### 2.1 根 `pyproject.toml`

仓库根目录不是单包，而是一个 `uv workspace`。

当前 workspace 成员包括：

- `src/plugins`
- `src/controller`
- `src/eval`
- `src/grpc`
- `src/runtime`
- `src/wizard`
- `src/utils`
- `src/utils_rs`
- `src/physics`
- `src/tools`
- `src/driver`
- `plugins/*`

这意味着：

- 所有核心模块共享同一套依赖解析
- 可以按 `extra` 安装某个子包，也可以整仓装全
- 插件可以像一等公民一样加入工作区

### 2.2 `setup_local_env.sh`

这是整个仓库最关键的开发环境引导脚本，负责：

1. 检查并准备 Rust toolchain
2. 在 `src/grpc` 编译 proto
3. 强制重装 `utils_rs`
4. 自动识别插件目录
5. 执行 `uv sync`

从工程角度看，它把“多包工作区 + Rust 扩展 + proto 编译 + 插件安装”的复杂度封装到了一个入口里。

---

## 3. 仓库顶层模块划分

从当前 `src/` 和 `plugins/` 看，核心模块可以分成三层：

### 3.1 基础设施层

- `src/grpc`
- `src/utils`
- `src/utils_rs`
- `src/plugins`

### 3.2 仿真执行层

- `src/wizard`
- `src/runtime`
- `src/controller`
- `src/physics`
- `src/driver`

### 3.3 结果处理层

- `src/eval`
- `src/tools`

插件目录：

- `plugins/transfuser_driver`

数据目录：

- `data/`
- `docs/`

---

## 4. 模块一：`src/wizard`，配置拼装与部署总入口

### 4.1 它解决什么问题

`wizard` 负责把“研究者想跑一次仿真”转成“系统可执行的一整套配置和部署动作”。

可以把它理解成：

- 配置组装器
- 场景下载器
- 端口/容器规划器
- 部署编排器

### 4.2 关键入口

- `src/wizard/alpasim_wizard/__main__.py`
- `src/wizard/alpasim_wizard/wizard.py`

入口通过 `main_wrapper()` 接上 Hydra，然后执行：

1. `validate_config(cfg)`
2. `update_scene_config(cfg)`
3. `AlpasimWizard.create(cfg).cast()`

### 4.3 关键子模块

#### `schema.py`

定义整个 wizard 的 typed config 数据结构，包括：

- `AlpasimConfig`
- `WizardConfig`
- `ScenesConfig`
- `ServiceConfig`

它相当于“整个系统配置的静态骨架”。

#### `setup_omegaconf.py`

负责：

- 把 schema 注册进 Hydra/OmegaConf
- 校验 `deploy`、`driver`、`topology` 这些必选 config group
- 处理 repo 版本号、命令行参数展开等

#### `context.py`

负责构建 `WizardContext`，包含：

- 选中的场景列表
- 场景集路径
- GPU 数量
- 端口分配器

这里还会调用 `fetch_artifacts()`，把场景查询/下载提前做好。

#### `scenes/sceneset.py`

这是 wizard 里很重要的一块，负责：

- 读取 `sim_scenes.csv` 和 `sim_suites.csv`
- 根据 `scene_ids` 或 `test_suite_id` 选场景
- 支持 Hugging Face 下载
- 支持本地 `local_usdz_dir`
- 生成 `sceneset` 目录，供 sensorsim/runtime/physics 统一挂载

#### `services.py`

把逻辑服务转换成容器定义：

- `ContainerDefinition`
- `ServiceInstance`
- `ContainerSet`

它会处理：

- 每个服务的副本数
- GPU 绑定
- 端口分配
- volume mount
- 容器内命令拼接

这是“配置世界”到“可部署容器世界”的桥梁。

#### `configuration.py`

负责把最终配置写盘，生成：

- `generated-user-config-0.yaml`
- `generated-network-config.yaml`
- `driver-config.yaml`
- `eval-config.yaml`
- `trafficsim-config.yaml`
- `run_metadata.yaml`
- `wizard-config.yaml`
- `wizard-config-loadable.yaml`

这是最直接的“产物输出器”。

#### `deployment/docker_compose.py`

把 `ContainerDefinition` 进一步翻译成 `docker-compose.yaml`。

#### `deployment/slurm.py`

提供集群/SLURM 部署能力。

### 4.4 设计价值

`wizard` 的真正价值是把复杂的部署参数从业务代码里拿掉，让用户通过 Hydra 配置轴来控制：

- `deploy=...`
- `topology=...`
- `driver=...`

这也是整个仓库“研究可 hack”特性的核心来源之一。

---

## 5. 模块二：`src/grpc`，所有微服务共享协议层

### 5.1 它解决什么问题

因为 AlpaSim 是微服务架构，所以所有服务之间必须通过统一协议通信。`src/grpc` 就是这个协议中心。

### 5.2 主要内容

当前 `alpasim_grpc/v0/` 下有这些 proto：

- `common.proto`
- `controller.proto`
- `egodriver.proto`
- `logging.proto`
- `physics.proto`
- `runtime.proto`
- `sensorsim.proto`
- `traffic.proto`

### 5.3 它在系统中的作用

- `driver` 和 `runtime` 通过 `egodriver.proto` 通信
- `controller` 和 `runtime` 通过 `controller.proto` 通信
- `physics` 和 `runtime` 通过 `physics.proto` 通信
- `runtime` 自己的守护进程接口由 `runtime.proto` 定义
- `ASL` 日志结构核心依赖 `logging.proto`

### 5.4 生成方式

`scripts/compile_protos.py` 负责清理旧的 `*_pb2.py` / `*_pb2_grpc.py`，再用 `grpc_tools` 重新生成。

所以这个模块不是“业务逻辑”，而是全仓库的**边界契约层**。

---

## 6. 模块三：`src/utils`，跨模块复用的数据与工具库

### 6.1 它解决什么问题

`utils` 是全仓库的公共基础库，主要负责：

- 几何与轨迹转换
- 场景 artifact 解析
- 日志读写
- YAML / 路径 / 类型辅助
- 一些 CLI 工具

### 6.2 核心文件

#### `artifact.py`

这是非常重要的底层模块，负责解析 `.usdz` 场景 artifact，并暴露：

- 元数据
- rig 配置
- traffic objects
- vector map
- mesh ply

`runtime`、`physics`、`eval` 都强依赖它。

#### `scenario.py`

定义更高层的场景对象：

- `VehicleConfig`
- `AABB`
- `Rig`
- `TrafficObject`
- `TrafficObjects`

它是场景结构化数据的 Python 表达。

#### `geometry.py`

定义大量几何/轨迹操作和 gRPC 转换函数，例如：

- `pose_to_grpc`
- `pose_from_grpc`
- `trajectory_to_grpc`
- `trajectory_from_grpc`
- 动态状态与 numpy 数组的互转

这基本是 runtime、controller、driver、eval 之间的数据中间层。

#### `logs.py`

负责 ASL 日志的 protobuf 流读写，包括：

- `LogWriter`
- `async_read_pb_log`

这是调试和后处理的关键工具。

#### `paths.py`

提供 repo 根路径查找、镜像名处理、路径解析等小工具。

#### `yaml_utils.py`

为多处配置加载提供统一 YAML 工具。

#### CLI 子工具

- `print-asl`
- `asl-to-frames`

这两个工具让 ASL 日志既能读文本，也能转成图像/视频。

### 6.3 设计价值

`utils` 把“场景解析、轨迹数学、日志格式”这些公共问题从业务模块里抽离了出去，避免每个服务都各写一套。

---

## 7. 模块四：`src/utils_rs`，Rust 加速层

### 7.1 它解决什么问题

有些轨迹计算和几何操作在 Python 中会成为瓶颈，所以仓库单独提供了 Rust 扩展 `utils_rs`。

### 7.2 主要特征

- 使用 `maturin` 构建
- 由 `src/utils_rs/src/*.rs` 提供底层实现
- 通过 `alpasim_utils[geometry]` 这个 extra 被带入 Python 世界

### 7.3 作用

它不是单独业务模块，而是 `utils` 的性能补丁层，主要提升轨迹插值与变换性能。

---

## 8. 模块五：`src/plugins`，插件发现与注册中心

### 8.1 它解决什么问题

AlpaSim 的一大特点是：**模型、MPC、Hydra 配置、评分器、工具都可以通过 entry points 扩展**。`src/plugins` 就是这个机制的核心。

### 8.2 核心文件

#### `alpasim_plugins/plugins.py`

提供通用 `PluginRegistry`，支持以下组：

- `alpasim.models`
- `alpasim.mpc`
- `alpasim.scorers`
- `alpasim.tools`
- `alpasim.configs`

#### `alpasim_plugins/info.py`

提供 CLI：

```bash
uv run alpasim-info
```

用来查看当前环境已经注册了哪些插件。

### 8.3 当前源码中能看到的已注册项

根据当前环境检查结果：

- models: `alpamayo1`, `alpamayo1_5`, `manual`, `transfuser`, `vam`
- mpc: `linear`, `nonlinear`
- configs: `transfuser`

### 8.4 设计价值

这让 `driver`、`controller`、`wizard` 都不需要硬编码插件，只依赖注册名即可。

---

## 9. 模块六：`src/driver`，ego policy 服务

### 9.1 它解决什么问题

`driver` 是“被仿真的主角”。它接收：

- 相机图像
- ego 位姿/动态状态
- 路线信息
- 可选的 ground truth

然后输出：

- 自车未来轨迹
- 可选的 reasoning 等附加信息

### 9.2 关键入口

- `src/driver/src/alpasim_driver/main.py`
- CLI：`alpasim_driver_main`

### 9.3 内部结构

#### `main.py`

这是 driver 服务主实现，包含：

- gRPC `EgoDriverService`
- `Session` 会话对象
- `DriveJob` 推理任务
- 模型创建 `_create_model()`
- 后台推理 worker 线程
- 图像准备、路线命令更新、预测结果转轨迹等逻辑

关键点在于：driver 不是同步“来一个请求跑一个模型”，而是维护 session、缓存帧，并支持 batch 推理。

#### `models/base.py`

定义所有轨迹模型必须遵守的抽象接口：

- `from_config`
- `predict`
- `predict_batch`
- `camera_ids`
- `context_length`
- `output_frequency_hz`

这是 driver 模型插件的统一协议。

#### `models/vam_model.py`

VaVAM 适配层。负责：

- 加载 tokenizer / 模型权重
- 相机帧预处理
- token 化
- 调用 VaVAM 推理
- 结果整理成轨迹

#### `models/alpamayo_base.py`

Alpamayo 家族公共逻辑，包括：

- 图像预处理
- ego history 构建
- 指令编码
- 多帧采样
- 推理输出格式整理

#### `models/alpamayo1_model.py` / `alpamayo1_5_model.py`

分别是 Alpamayo 1 与 1.5 的具体适配类。

#### `models/manual_model.py`

手动驾驶模型，给调试和交互控制使用。

#### 其他辅助模块

- `frame_cache.py`：按相机缓存时序帧
- `navigation.py`：把 route 转成离散驾驶命令
- `rectification.py`：做相机 rectification
- `trajectory_optimizer.py`：可选的轨迹后处理优化
- `schema.py`：driver 配置 schema

### 9.4 设计价值

`driver` 把“模型本体”和“仿真协议适配”分开了：

- 模型只管 `predict`
- 服务层负责会话、gRPC、帧缓存、轨迹格式

这使得接入新模型的成本明显降低。

---

## 10. 模块七：`src/controller`，车辆控制与动力学模型

### 10.1 它解决什么问题

driver 输出的是“想走的轨迹”，但车辆不可能瞬间严格贴着理想轨迹走。`controller` 的作用就是模拟：

- 控制器
- 车辆动力学
- 轨迹跟踪误差

### 10.2 关键入口

- `alpasim_controller/server.py`

服务名是 `VDCSimService`，通过 gRPC 暴露：

- `start_session`
- `close_session`
- `run_controller_and_vehicle`
- `shut_down`

### 10.3 关键子模块

#### `system_manager.py`

负责 session 生命周期和 `System` 实例管理。

#### `system.py`

这是控制与动力学的核心：

- 接收当前状态和参考轨迹
- 将参考轨迹变换到 rig frame
- 调用 MPC
- 推进车辆动力学
- 返回新的位姿和动态状态

#### `vehicle_model.py`

实现车辆模型，核心是平面动态自行车模型。

#### `mpc_controller.py`

封装 MPC 控制器公共行为。

#### `mpc_impl/linear_mpc.py`

线性 MPC，基于 OSQP，速度快。

#### `mpc_impl/nonlinear_mpc.py`

非线性 MPC，基于 `do_mpc/casadi`，精度更高但更重。

### 10.4 设计价值

controller 让仿真不是“模型直接瞬移”，而是带有控制和动力学约束，因此闭环行为更可信。

---

## 11. 模块八：`src/physics`，地面约束与网格相交

### 11.1 它解决什么问题

车辆或其他对象按理论轨迹推进后，可能会出现：

- 离地
- 穿地
- 与地面姿态不一致

`physics` 的任务就是利用场景 mesh 把姿态修正回合理地面上。

### 11.2 关键入口

- `alpasim_physics/server.py`
- CLI：`physics_server`

### 11.3 内部结构

#### `server.py`

gRPC 服务 `PhysicsSimService`，核心能力：

- `ground_intersection`
- `get_available_scenes`
- `get_version`
- `shut_down`

它内部通过 LRU cache 管理不同场景的 `PhysicsBackend`。

#### `backend.py`

这是物理修正的真正核心。

主要流程：

1. 读取场景 mesh
2. 从 AABB 底面随机采样点
3. 沿 z 轴做射线与 mesh 相交
4. 对交点拟合平面
5. 计算姿态平移/旋转修正
6. 返回修正后的 pose

这里用到了 `warp-lang` 做 GPU 加速。

#### `ply_io.py`

负责 PLY mesh 的读写。

#### `utils.py`

提供 SE3、bbox、姿态等数学工具。

### 11.4 设计价值

它不是高精度车辆动力学引擎，而是一个面向研究仿真的“地面约束修正器”，保证视觉和行为不会明显穿帮。

---

## 12. 模块九：`src/runtime`，仿真大脑

### 12.1 它解决什么问题

`runtime` 是 AlpaSim 的中心。它统一负责：

- 读取用户配置
- 感知可用微服务地址
- 校验版本与场景
- 调度 rollout
- 管理 worker
- 驱动事件循环
- 记录 ASL
- 触发评测与聚合

### 12.2 关键入口

- `alpasim_runtime/simulate/__main__.py`

它支持两种模式：

- one-shot 模式：启动后跑完一批 rollout 就退出
- daemon 模式：以 gRPC 服务形式长期运行

### 12.3 核心结构分层

#### `runtime_context.py`

负责组装 `RuntimeContext`，包括：

- `SimulatorConfig`
- `EvalConfig`
- 服务版本号
- 场景 `scene_id -> artifact_path`
- 地址池 `AddressPool`
- 最大并发能力 `max_in_flight`

这里是 runtime 的初始化阶段。

#### `daemon/`

守护进程层。

其中：

- `engine.py`：`DaemonEngine`，核心调度入口
- `scheduler.py`：作业调度
- `servicer.py` / `app.py`：gRPC server 封装

`DaemonEngine` 会：

1. build runtime context
2. 创建 worker runtime
3. 展开 `SimulationRequest`
4. 派发 rollout job
5. 汇总结果为 `SimulationReturn`

#### `worker/`

执行 rollout 的工作进程层。

- `runtime.py`：管理 worker 生命周期
- `main.py`：worker 主循环
- `ipc.py`：父子进程通信对象
- `artifact_cache.py`：worker 侧 artifact 缓存

设计上，worker 是“无状态执行器”：

- 父进程分配服务地址
- worker 拉取 job
- worker 创建轻量 service stub
- worker 跑完整个 rollout

#### `event_loop.py`

这是 runtime 最核心的“仿真循环”实现。

当前实现是**基于事件队列的离散事件驱动**，而不是简单的固定 for-loop。

核心类：

- `EventBasedRollout`

它管理：

- ego trajectory
- traffic objects
- planner delay buffer
- route generator
- message broadcaster
- runtime evaluator

同时调度多种事件：

- camera render
- driver policy
- controller propagation
- physics correction
- traffic simulation
- simulation step/end

#### `events/`

把不同类型的仿真动作拆成独立事件类：

- `camera.py`
- `controller.py`
- `physics.py`
- `policy.py`
- `traffic.py`
- `step.py`
- `state.py`

这是 runtime 从“线性脚本”升级到“可组合时序系统”的关键。

#### `services/`

每个外部微服务在 runtime 里都有一个客户端包装：

- `driver_service.py`
- `sensorsim_service.py`
- `controller_service.py`
- `physics_service.py`
- `traffic_service.py`

共同基类是 `service_base.py`。

这些类负责：

- 建立 gRPC channel
- 维护 session 生命周期
- 把内部数据结构转换成 proto
- 封装 retry / skip / cleanup

#### `camera_catalog.py`

管理 runtime 已知相机及其标定信息。

#### `validation.py`

负责：

- 服务版本探测
- scene/config 兼容性校验

#### `telemetry/`

负责：

- RPC 指标跟踪
- 系统资源指标
- `metrics.prom` 合并
- `metrics_plot.png` 生成

#### `replay_services/`

这是一个很有价值的调试层：它允许基于 ASL 日志重放某些服务行为，而不用重新启动整套仿真。

### 12.4 为什么 runtime 是全仓最核心的模块

因为它把系统从“多个服务并存”变成“一个真正闭环的仿真系统”。没有 runtime，其余服务只是松散组件；有了 runtime，才形成完整仿真。

---

## 13. 模块十：`src/eval`，评测与视频生成系统

### 13.1 它解决什么问题

仿真跑完之后，只得到轨迹和图像还不够，还需要统一指标与可视化。`eval` 就负责这部分。

### 13.2 两种工作模式

#### 运行时评测

`runtime` 内部的 `RuntimeEvaluator` 会在 rollout 过程中积累数据，结束后立刻评测。

#### 事后评测

CLI `alpasim-eval` 会扫描 `rollout.asl`，离线计算指标与视频。

### 13.3 关键模块

#### `main.py`

离线评测入口。它会：

1. 读取 ASL
2. 通过 `load_scenario_eval_input_from_asl()` 变成统一输入
3. 调用 `ScenarioEvaluator`
4. 写出 `metrics.parquet`
5. 视情况生成视频

#### `runtime_evaluator.py`

运行时评测桥接层：

- 接收 runtime 广播的 `LogEntry`
- 用 `EvalDataAccumulator` 持续积累
- rollout 结束后在子进程里计算评测

#### `scenario_evaluator.py`

统一评测入口。它把 `ScenarioEvalInput` 转成 `SimulationResult`，再调用 scorer group 计算：

- 时序指标
- 聚合指标
- `metrics_df`

#### `accumulator.py`

运行时消息累积器。它把离散的 `LogEntry` 消息整理成完整评测输入。

#### `asl_loader.py`

离线模式下的 ASL 加载器。

#### `data.py`

评测数据结构中心，定义：

- `ScenarioEvalInput`
- `SimulationResult`
- `MetricReturn`

#### `scorers/`

指标实现层。当前内置包括：

- `collision`
- `offroad`
- `plan_deviation`
- `minADE`
- `safety`
- `image`
- `ground_truth`

#### `video.py` / `video_data.py`

视频渲染层。

#### `aggregation/`

跨 rollout 聚合层：

- 汇总多个 `metrics.parquet`
- 生成聚合表格与图
- 组织违规类别视频

CLI 入口：

- `alpasim-aggregation`
- `alpasim-reeval`

### 13.4 设计价值

`eval` 的一个优点是：**运行时评测与离线评测共享同一套核心 evaluator/scorer 逻辑**。这避免了“两套评测逻辑结果不一致”的经典问题。

---

## 14. 模块十一：`plugins/transfuser_driver`，示范型外部模型插件

### 14.1 它解决什么问题

这是一个非常典型的“如何给 AlpaSim 扩展新 driver 模型”的示例插件。

### 14.2 结构

- `alpasim_transfuser/transfuser_model.py`
- `alpasim_transfuser/transfuser_impl.py`
- `alpasim_transfuser/configs/driver/transfuser.yaml`
- `alpasim_transfuser/configs/driver/transfuser_configs.yaml`

### 14.3 注册方式

在插件自己的 `pyproject.toml` 中注册：

- `alpasim.models`
- `alpasim.configs`

这意味着：

- driver 可以通过模型名 `transfuser` 找到实现
- wizard/Hydra 可以通过 `driver=transfuser` 找到配置

### 14.4 工程意义

这个插件几乎就是整个插件系统的参考实现。

---

## 15. 模块十二：`src/tools`，外围工具与辅助脚本

这个模块不是仿真主链路的一部分，但对工程使用很有帮助。

当前能看到的内容包括：

- `map_utils`
- `scripts`
- `run-on-slurm`

其角色更偏：

- 开发辅助
- 数据查看
- 集群运行脚本

---

## 16. `data/` 与 `docs/` 在系统中的位置

### 16.1 `data/`

并不是单纯示例目录，而是实际运行时的重要挂载根目录，主要包括：

- 场景 artifact
- driver 权重
- trafficsim 相关缓存
- 运行时输出目录

### 16.2 `docs/`

文档涵盖：

- 用户入门
- 设计说明
- 操作手册
- 插件系统
- 数据流水线

不过从当前源码看，有少数文档已经略微落后于实现细节，最明显的是：

- 性能指标目录现在是 `telemetry/`，旧文档部分地方仍写 `metrics/`
- 当前 VaVAM 资产路径以 `data/drivers/vavam` 为准
- 插件 extra 名称以根 `pyproject.toml` 为准，应看作 `transfuser`

---

## 17. 从“运行一次仿真”看模块调用链

把整个仓库串起来，主路径大致是这样：

### 第 1 步：用户执行 wizard

命令示例：

```bash
uv run alpasim_wizard deploy=local topology=1gpu driver=vavam ...
```

### 第 2 步：wizard 解析 Hydra 配置

它合并：

- `base_config.yaml`
- `deploy/*.yaml`
- `topology/*.yaml`
- `driver/*.yaml`
- 可选插件配置

### 第 3 步：wizard 查询/下载场景

通过 `USDZManager` 从 CSV 或 Hugging Face 解析 scene -> usdz。

### 第 4 步：wizard 生成配置和 docker-compose

输出：

- user config
- network config
- driver config
- eval config
- compose 文件

### 第 5 步：启动各微服务

启动：

- sensorsim
- driver
- physics
- controller
- runtime

### 第 6 步：runtime 构建上下文并探测服务

包括：

- 版本探测
- 地址池创建
- 场景 artifact 发现
- worker 初始化

### 第 7 步：worker 执行 rollout

每个 rollout 会：

1. 创建 `UnboundRollout`
2. 建立 driver/sensorsim/controller/physics/traffic 的轻量 client
3. 进入 `EventBasedRollout.run()`

### 第 8 步：事件循环推进仿真

事件序列大致是：

1. 渲染相机图像
2. 提交给 driver
3. driver 返回 ego 未来轨迹
4. controller 推进车辆状态
5. physics 修正地面接触
6. 更新 traffic
7. 记录 log entry
8. 继续下一时刻

### 第 9 步：生成 ASL 和指标

runtime 在过程中持续广播 `LogEntry`：

- 一份写入 `rollout.asl`
- 一份送到 `RuntimeEvaluator`

### 第 10 步：eval 聚合所有 rollout

输出：

- 单 rollout `metrics.parquet`
- 聚合 `aggregate/metrics_results.txt`
- 聚合图和违规视频

---

## 18. 配置系统的构造方式

这是整个仓库非常值得注意的一点。

### 18.1 配置分层

大体分为：

- `wizard.*`：部署和日志目录层
- `services.*`：容器镜像、挂载、命令层
- `runtime.*`：仿真参数层
- `eval.*`：指标与视频层
- `driver.*`：driver 服务自身配置

### 18.2 三个最关键的配置轴

- `deploy=...`
- `topology=...`
- `driver=...`

这三个轴把“在哪跑、怎么分配资源、用哪个模型”分离开了。

### 18.3 插件如何进入配置系统

通过 `hydra_plugins/alpasim_config_discovery/__init__.py` 自动发现所有 `alpasim.configs` entry point，并把它们加入 Hydra search path。

这使得插件不仅能扩模型，还能扩配置。

---

## 19. 这个仓库最重要的设计取舍

### 19.1 取舍一：微服务优先于单体执行

好处：

- 可横向扩展
- 各模块边界清晰
- 便于替换 driver / physics / controller

代价：

- 配置复杂
- 网络与部署问题更多
- 调试链条更长

### 19.2 取舍二：研究灵活性优先于极致实时性

好处：

- Python 可快速改
- 可插拔模型友好
- 评测和日志很完善

代价：

- 不是高实时工业仿真器
- 多进程/多容器开销更大

### 19.3 取舍三：统一日志与统一评测优先

ASL、RuntimeEvaluator、ScenarioEvaluator、Aggregation 形成了比较完整的“可复现实验闭环”，这对研究非常重要。

---

## 20. 我对各模块重要性的排序

如果从“理解系统必须读哪些模块”来排优先级，我会建议：

### 第一优先级

- `src/wizard`
- `src/runtime`
- `src/driver`

因为这三者决定了系统如何启动、如何闭环、如何产生 ego 行为。

### 第二优先级

- `src/controller`
- `src/physics`
- `src/eval`

它们决定闭环质量、物理合理性和结果解释能力。

### 第三优先级

- `src/utils`
- `src/grpc`
- `src/plugins`
- `src/utils_rs`

这是“基础设施层”，不一定最先读，但离不开。

---

## 21. 一句话总结每个模块

- `wizard`：把配置和部署拼起来
- `grpc`：定义所有服务说话的语言
- `utils`：给全仓提供场景、几何、日志公共能力
- `utils_rs`：给几何计算加速
- `plugins`：负责可插拔扩展
- `driver`：产生 ego 轨迹
- `controller`：把参考轨迹变成车辆可执行运动
- `physics`：把运动修正到地面 mesh 上
- `runtime`：驱动整个仿真闭环
- `eval`：把 rollout 变成指标、图和视频
- `tools`：外围辅助工具
- `transfuser plugin`：插件扩展样板

---

## 22. 结论

如果用一句更工程化的话概括这个仓库：

**AlpaSim 是一个以 runtime 为中心、以 gRPC 为协议、以 wizard 为入口、以 eval 为闭环的自动驾驶研究型微服务仿真平台。**

它最强的地方不在某一个模型实现，而在于：

- 统一配置
- 统一协议
- 统一日志
- 统一评测
- 模块可替换

这也是为什么它非常适合做：

- 新 driver 接入
- 闭环回归测试
- 指标分析
- 研究原型验证

而不只是“跑一段 demo”。
