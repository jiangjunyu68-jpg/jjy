# AlpaSim 仓库复现流程教程

## 1. 教程目标

这份文档的目标不是泛泛介绍 AlpaSim，而是基于当前仓库源码，给出一套可以真正落地的本地复现流程。默认场景是：

- 在单机上运行
- 使用 Docker Compose 作为部署方式
- 使用仓库默认的 `wizard + runtime + driver + controller + physics + eval` 链路
- 首先复现默认的 VaVAM 驾驶策略

如果你只想先把系统跑起来，优先看第 4 节到第 8 节。

---

## 2. 先理解这个仓库到底怎么跑

AlpaSim 不是“一个 Python 进程跑到底”的项目，而是一套微服务仿真系统：

- `wizard` 负责生成配置、准备场景、拼装容器编排文件，并启动整个系统
- `runtime` 是总调度中心，负责仿真主循环、分发任务、记录日志、触发评测
- `driver` 是自车策略服务，接收图像/位姿/路线，输出未来轨迹
- `controller` 负责把轨迹转换成车辆动力学上的推进结果
- `physics` 负责把 ego/目标物体“压回地面”，避免穿模和离地
- `sensorsim` 当前主要由外部 NRE 容器提供，负责渲染相机图像
- `eval` 在 rollout 结束后对日志做指标评估和视频生成

仓库根目录的 `pyproject.toml` 采用 `uv workspace` 管理多包；真正的核心包都在 `src/` 下，插件在 `plugins/` 下。

---

## 3. 复现前的环境要求

### 3.1 操作系统和硬件

源码和文档都默认你在 Linux 工作站上运行，且具备 NVIDIA GPU。

### 3.2 软件依赖

根据 `docs/ONBOARDING.md`、`setup_local_env.sh` 和当前配置，建议至少满足：

- Python: `3.11` 或 `3.12`
- `uv`
- Rust toolchain / `cargo`
- Docker
- Docker Compose Plugin
- NVIDIA Container Toolkit
- CUDA `12.8+`
- NVIDIA Driver `570.x+`

### 3.3 外部访问权限

你还需要准备：

- Hugging Face 账号
- Hugging Face 读权限 token
- 对数据集 `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec` 的访问授权

否则场景下载会失败，常见报错是 `GatedRepoError`。

---

## 4. 仓库获取与目录确认

假设仓库已经在 `workspace` 下：

```bash
cd /home/august/workspace/alpasim
```

先看一下关键目录：

```bash
README.md
setup_local_env.sh
docs/
data/
src/
plugins/
```

其中：

- `src/wizard` 是启动入口
- `src/runtime` 是仿真主循环
- `data/` 放场景、模型和输出目录挂载点

---

## 5. 配置基础环境变量

最少要准备 Hugging Face token：

```bash
export HF_TOKEN="<your_hf_token>"
```

推荐再补两个缓存目录变量，尤其是在受限环境、容器或远程工作站上：

```bash
export HF_HOME="$HOME/.cache/huggingface"
export UV_CACHE_DIR="/tmp/uv-cache"
export MPLCONFIGDIR="/tmp/matplotlib"
```

说明：

- `HF_HOME` 控制 Hugging Face 模型/数据缓存位置
- `UV_CACHE_DIR` 可以避免 `uv` 因为默认缓存目录不可写而失败
- `MPLCONFIGDIR` 可以避免 `matplotlib` 因默认配置目录不可写而报 warning

---

## 6. 初始化本地开发环境

在仓库根目录执行：

```bash
source setup_local_env.sh
```

这个脚本会做几件非常关键的事：

1. 检查 `cargo` 是否存在
2. 编译 gRPC proto
3. 提示你检查 `HF_TOKEN`
4. 强制重装 `src/utils_rs` 这个 Rust 扩展
5. 执行 `uv sync --extra all`，并自动检测插件目录
6. 如果检测到 `plugins/transfuser_driver`，会额外安装 `transfuser` 插件

如果你在非交互环境里执行，且机器没有 Rust，脚本不会自动帮你装，需要自己先安装：

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

---

## 7. 下载默认 VaVAM 驱动权重

默认教程路径使用 `driver=vavam`，所以必须先下载 VaVAM 资产：

```bash
bash data/download_vavam_assets.sh --model VaVAM-B
```

下载完成后，当前源码会把文件放到：

```bash
data/drivers/vavam/
```

这和当前 `src/wizard/configs/driver/vavam.yaml` 里的挂载方式是一致的，因为 driver 容器里挂载的是：

- 主机目录：`data/drivers`
- 容器目录：`/mnt/drivers`

而 checkpoint 路径是：

```bash
/mnt/drivers/vavam/VAM_width_1024_pretrained_139k.pt
```

---

## 8. 先做一次轻量验证

如果你想先确认环境和插件注册是否正常，可以执行：

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run alpasim-info
```

在当前仓库环境里，正常应能看到类似结果：

```text
Models: alpamayo1, alpamayo1_5, manual, transfuser, vam
MPC: linear, nonlinear
Configs: transfuser
```

这表示：

- driver 模型插件注册正常
- controller 的 MPC 插件注册正常
- transfuser 的 Hydra 配置插件也被发现了

---

## 9. 运行默认本地复现命令

### 9.1 最小可复现命令

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run alpasim_wizard \
  deploy=local \
  topology=1gpu \
  driver=vavam \
  wizard.log_dir=$PWD/tutorial_run
```

这条命令背后的含义是：

- `deploy=local`：使用本地 Docker Compose 部署
- `topology=1gpu`：所有服务共享 1 张 GPU
- `driver=vavam`：使用 VaVAM 作为 ego policy
- `wizard.log_dir=...`：把本次运行的所有配置和输出都写到这个目录

### 9.2 这条命令实际会做什么

按当前源码，`alpasim_wizard` 会依次完成：

1. 解析 Hydra 配置
2. 校验必须的 config group 是否齐全
3. 通过 `USDZManager` 查询/下载场景
4. 生成 `docker-compose.yaml`
5. 生成 runtime、network、driver、eval 等 YAML 配置
6. 执行 `docker compose up`
7. 由 runtime 启动仿真、记录 ASL、生成评测结果

如果是第一次运行：

- 可能需要下载 Hugging Face 场景
- 可能需要构建基础镜像
- NRE 预热会花一定时间

---

## 10. 运行完成后你应该看到什么

输出目录在：

```bash
$PWD/tutorial_run
```

当前源码视角下，比较重要的内容有：

- `docker-compose.yaml`
- `driver-config.yaml`
- `eval-config.yaml`
- `generated-network-config.yaml`
- `generated-user-config-0.yaml`
- `run_metadata.yaml`
- `wizard-config.yaml`
- `wizard-config-loadable.yaml`
- `rollouts/`
- `aggregate/`
- `telemetry/`
- `metrics_plot.png`

### 10.1 `rollouts/`

每个场景、每个 rollout 的原始结果都在这里，典型结构是：

```text
rollouts/<scene_id>/<rollout_uuid>/
```

常见文件：

- `rollout.asl`：仿真消息流日志
- `metrics.parquet`：单个 rollout 的评测结果
- `*.mp4`：该 rollout 的评测视频
- `_complete`：该 rollout 成功结束的标记文件

### 10.2 `aggregate/`

这是聚合后的跨 rollout 结果：

- `metrics_results.txt`
- `metrics_results.png`
- `metrics_unprocessed.parquet`
- `videos/`

### 10.3 `telemetry/`

这是当前 runtime 真正写性能指标的目录，而不是旧文档里出现的 `metrics/`：

- `telemetry/metrics.prom`

同时 runtime 会在输出根目录额外生成：

- `metrics_plot.png`

---

## 11. 最简单的复现成功判据

你可以按下面顺序检查：

1. `tutorial_run/docker-compose.yaml` 已生成
2. `tutorial_run/generated-user-config-0.yaml` 已生成
3. `tutorial_run/rollouts/` 下出现至少一个 rollout 目录
4. rollout 目录中存在 `_complete`
5. rollout 目录中存在 `metrics.parquet`
6. `tutorial_run/aggregate/metrics_results.txt` 已生成
7. `tutorial_run/aggregate/videos/` 或 rollout 目录下存在视频文件

只要上面几项都在，基本就说明主链路已经跑通了。

---

## 12. 常用变体复现方式

### 12.1 增加每个场景的 rollout 数

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run alpasim_wizard \
  deploy=local topology=1gpu driver=vavam \
  wizard.log_dir=$PWD/run_8rollouts \
  runtime.simulation_config.n_rollouts=8
```

### 12.2 指定测试集而不是单场景

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run alpasim_wizard \
  deploy=local topology=1gpu driver=vavam \
  wizard.log_dir=$PWD/run_public_2602 \
  scenes.test_suite_id=public_2602
```

### 12.3 只跑前 N 个场景

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run alpasim_wizard \
  deploy=local topology=1gpu driver=vavam \
  wizard.log_dir=$PWD/run_small \
  scenes.test_suite_id=public_2602 \
  scenes.limit_to_first_n=10
```

### 12.4 切换到 Alpamayo 1

先确保 Hugging Face 权重能被 driver 容器访问，然后执行：

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run alpasim_wizard \
  deploy=local topology=1gpu driver=alpamayo1 \
  wizard.log_dir=$PWD/run_alpamayo1
```

如果你使用本地缓存模型，重点保证：

- 模型在 `HF_HOME` 中可见，或
- 你自行改 `src/wizard/configs/driver/alpamayo1.yaml` 的 `checkpoint_path`

### 12.5 切换到手动驾驶

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run alpasim_wizard \
  deploy=local topology=1gpu driver=manual \
  wizard.log_dir=$PWD/run_manual
```

如果你要深入手动驾驶流程，再看仓库自带的 `docs/MANUAL_DRIVER.md`。

### 12.6 禁用物理或评测

禁用 physics：

```bash
... physics=disabled
```

禁用 eval：

```bash
... eval.enabled=false
```

---

## 13. 常用调试命令

### 13.1 只检查配置，不真正部署

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run alpasim_check_config \
  deploy=local topology=1gpu driver=vavam \
  wizard.log_dir=$PWD/check_only
```

### 13.2 运行测试

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run pytest
```

也可以只跑某个模块：

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run pytest src/runtime/tests
UV_CACHE_DIR=/tmp/uv-cache uv run pytest src/controller/tests
```

### 13.3 查看已注册插件

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run alpasim-info
```

### 13.4 把 ASL 日志转成帧或视频

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run print-asl <path/to/rollout.asl>
UV_CACHE_DIR=/tmp/uv-cache uv run asl-to-frames <path/to/rollout.asl>
```

---

## 14. 常见问题与排查建议

### 14.1 `GatedRepoError`

原因：

- 没有申请 Hugging Face gated dataset 权限

处理：

- 去数据集页面申请访问权限
- 确认 `HF_TOKEN` 已导出

### 14.2 Docker 权限错误

原因：

- 当前用户不能直接执行 Docker

处理：

```bash
sudo usermod -aG docker $USER
newgrp docker
```

### 14.3 NRE / CUDA 相关报错

重点排查：

- `nvidia-smi`
- 驱动版本是否 `>= 570.x`
- 主机 CUDA 和容器运行时是否匹配
- NVIDIA Container Toolkit 是否正确安装

### 14.4 `uv` 缓存目录不可写

处理：

```bash
export UV_CACHE_DIR=/tmp/uv-cache
```

### 14.5 `matplotlib` 配置目录不可写

处理：

```bash
export MPLCONFIGDIR=/tmp/matplotlib
```

### 14.6 场景目录正常但输出不完整

重点检查：

- 终端中的第一条异常日志
- `rollouts/**/_complete` 是否存在
- `driver/`、`txt-logs/` 中是否有服务级错误

---

## 15. 以当前源码为准时，需要特别注意的几个“坑”

这是我在读当前仓库时发现的几处“文档和代码不完全一致”的地方，建议直接按这里执行：

### 15.1 VaVAM 资产目录以源码为准

旧文档有时会提到：

```text
data/vavam-driver/
```

但当前脚本和配置实际使用的是：

```text
data/drivers/vavam/
```

### 15.2 `uv` 插件 extra 名称以根 `pyproject.toml` 为准

当前根工作区里插件 extra 名称是：

```text
transfuser
```

不是某些旧说明里写的 `transfuser_driver`。

### 15.3 当前 runtime 性能输出目录是 `telemetry/`

有些旧教程会提到 `metrics/` 目录，但当前源码的 `setup_directories()` 和 `simulate/__main__.py` 已明确使用：

```text
telemetry/
```

同时在输出根目录生成 `metrics_plot.png`。

### 15.4 当前 wizard 不再生成旧教程里展示的 `run.sh`

当前配置生成器会输出：

- `docker-compose.yaml`
- `generated-user-config-0.yaml`
- `generated-network-config.yaml`
- 其他 YAML

但没有看到源码里生成 `run.sh` 的逻辑。

---

## 16. 建议的最短复现命令清单

如果你只想“最短路径跑起来”，就按这几步：

```bash
cd /home/august/workspace/alpasim
export HF_TOKEN="<your_hf_token>"
export UV_CACHE_DIR=/tmp/uv-cache
export MPLCONFIGDIR=/tmp/matplotlib
source setup_local_env.sh
bash data/download_vavam_assets.sh --model VaVAM-B
UV_CACHE_DIR=/tmp/uv-cache uv run alpasim_wizard \
  deploy=local topology=1gpu driver=vavam \
  wizard.log_dir=$PWD/tutorial_run
```

跑完后检查：

```bash
ls tutorial_run
find tutorial_run/rollouts -name _complete
find tutorial_run -name metrics.parquet
find tutorial_run/aggregate -maxdepth 2 -type f
```

只要这些结果存在，说明复现链路已经打通。
