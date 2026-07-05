# Cookbook: PhysicalAI USDZ + 4 GPU + noVNC 手动驾驶（纯命令）

逐段复制运行。所有路径硬编码到 `panyao-ESC8000A-E11` 上的 august 用户，4 张 RTX 4090（GPU 0/1/2/3）。换机器自己改。

依赖前提：

- `alpasim-base:0.57.0` 镜像已经 build 过（首次跑 wizard 会自动 build；或手动 `cd alpasim && docker build -t alpasim-base:0.57.0 .`）
- `alpasim-base-novnc:0.57.0` 镜像已 build（见 nuScenes cookbook §B；这里复用同一个镜像）
- 至少一个 PhysicalAI 原生 USDZ 在 `data/nre-artifacts/all-usdzs/`（HF gated dataset `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec` 下载）
- 笔记本上跑着 `ssh -L 29001:localhost:6080 august@180.85.206.81` 给浏览器接 noVNC
- 4 张可用 GPU（其它显存被占会冲撞分卡）

本文以场景 UUID `97f00cb3-cd49-4693-8974-6bfb53f52407`（对应 `scene_id=clipgt-0e002edd-c307-437c-9b97-6a1f6d28ac91`）为例。换场景只改 §A 的 UUID。

---

## A. 准备本地 USDZ 数据目录（一次性）

PhysicalAI 原生 USDZ 已经躺在 `all-usdzs/` 里。wizard 的 `local_usdz_dir` 模式要求目录里既有 USDZ 又有 `sim_scenes.csv` / `sim_suites.csv`，所以建一个 staging 目录把 USDZ 硬链接进去，然后让 wizard 自动生成两个 CSV。

```bash
mkdir -p /home/august/workspace/alpasim/data/nre-artifacts/physicalai-97f00cb3

# 硬链接（不是软链接：docker 不跟符号链接进 mount）
ln /home/august/workspace/alpasim/data/nre-artifacts/all-usdzs/97f00cb3-cd49-4693-8974-6bfb53f52407.usdz \
   /home/august/workspace/alpasim/data/nre-artifacts/physicalai-97f00cb3/
```

CSV 不用自己写。wizard 跑的时候看到目录里没有就会扫描并生成 `sim_scenes.csv` + `sim_suites.csv`（带正确的 scene_id 和 nre_version_string）。

校验：

```bash
ls /home/august/workspace/alpasim/data/nre-artifacts/physicalai-97f00cb3/
# 应只看到一个 .usdz 文件，大小 ~1.4GB
```

---

## B. 写 4 GPU manual topology 配置（一次性）

仓库自带的 `1gpu/2gpu/8gpu*` topology 都不适合 manual + 多卡：1gpu 把所有重服务挤在一张卡，2gpu 给 driver 起 3 个 replica（manual 只要 1 个，replica 会抢 noVNC 端口），8gpu 要 8 张卡。

写一个新的 `4gpu_manual.yaml`：每个 GPU-heavy 服务独占一张卡，单 replica 单 rollout（匹配 manual 的一次开一回合的模型）。

```bash
cat > /home/august/workspace/alpasim/src/wizard/configs/topology/4gpu_manual.yaml <<'EOF'
# @package _global_
# 4-GPU manual driving topology: one rollout at a time, each heavy service on its own GPU.
# - driver (pygame + noVNC) on GPU 0
# - sensorsim (NRE Gaussian render) on GPU 1
# - physics (warp ground projection) on GPU 2
# - trafficsim on GPU 3 (skipped at runtime anyway)
# - controller on CPU

defines:
  nre_cache_size: 2  # sensorsim.n_concurrent_rollouts + 1

services:
  driver:
    replicas_per_container: 1
    gpus: [0]

  sensorsim:
    environments:
      - OMP_NUM_THREADS=1
    replicas_per_container: 1
    gpus: [1]

  physics:
    replicas_per_container: 1
    gpus: [2]

  trafficsim:
    replicas_per_container: 1
    gpus: [3]

  controller:
    replicas_per_container: 1
    gpus: null

runtime:
  nr_workers: 1
  endpoints:
    sensorsim:
      n_concurrent_rollouts: 1
    driver:
      n_concurrent_rollouts: 1
    physics:
      n_concurrent_rollouts: 1
      skip: false
    controller:
      n_concurrent_rollouts: 1
      skip: false
    trafficsim:
      n_concurrent_rollouts: 1
      skip: true
EOF
```

说明：
- `gpus: [N]` 是 wizard 视角的"逻辑 GPU 索引"，对应 host 上的物理 GPU 索引
- `nre_cache_size: 2` = `n_concurrent_rollouts(1) + 1`，是 sensorsim 容器内 LRU scene cache 大小
- `controller.gpus: null` = controller 不需要 CUDA（MPC 在 CPU 上跑）
- `trafficsim.skip: true` = runtime 不调用 trafficsim 服务（manual 模式不需要交通流），但容器还是要起，因为 docker-compose `depends_on` 引用了它

---

## C. Wizard 生成 compose + 配置

```bash
cd /home/august/workspace/alpasim
source setup_local_env.sh > /dev/null

uv run alpasim_wizard \
  deploy=local topology=4gpu_manual driver=manual +vehicle=custom \
  wizard.log_dir=/home/august/workspace/alpasim/run_manual_physicalai_4gpu \
  wizard.run_method=NONE \
  scenes.local_usdz_dir=/home/august/workspace/alpasim/data/nre-artifacts/physicalai-97f00cb3 \
  scenes.scene_ids=null \
  runtime.simulation_config.route_generator_type=RECORDED \
  'services.physics.command=["uv run physics_server","--host=0.0.0.0","--port={port}","--artifact-glob=/mnt/nre-data/{sceneset}/**/*.usdz","--cache-size=16","--log-level=INFO"]'
```

关键 flags 说明：
- `topology=4gpu_manual` → 用上一步写的配置
- `driver=manual` → 用 manual_model.py（pygame 键盘）作为 ego 策略
- `+vehicle=custom` → 必须，否则 wizard 用 PI vehicle 模板，不匹配本机 AABB
- `wizard.run_method=NONE` → 只生成配置不自动跑（我们要先 patch）
- `scenes.local_usdz_dir=...` → 走本地 USDZ 模式，跳过 HF 下载
- `scenes.scene_ids=null` → 不指定具体 scene_id，跑目录里全部场景（这里就 1 个）
- `runtime.simulation_config.route_generator_type=RECORDED` → 用录制的 ego 轨迹做 GT 回放（手动开的时候你可以偏离）
- `services.physics.command=...` → 覆盖 physics 启动命令，把 `--artifact-glob` 指向真实 USDZ 位置

跑完后 `run_manual_physicalai_4gpu/` 里会出现 `docker-compose.yaml` + `generated-user-config-0.yaml` 等。

---

## D. Patch 生成的文件

### D.1 Patch user-config（控制时序 + 防自动关停）

```bash
cd /home/august/workspace/alpasim/run_manual_physicalai_4gpu

sed -i 's/^  do_shutdown: true$/  do_shutdown: false/' generated-user-config-0.yaml
sed -i 's/^  force_gt_duration_us: 3000000$/  force_gt_duration_us: 400000/' generated-user-config-0.yaml
sed -i 's/^  n_sim_steps: 100$/  n_sim_steps: 250/' generated-user-config-0.yaml
sed -i 's/^  control_timestep_us: 200000$/  control_timestep_us: 100000/' generated-user-config-0.yaml

# 校验
grep -E "do_shutdown|force_gt|n_sim_steps|control_timestep_us" generated-user-config-0.yaml
```

应输出：

```
  do_shutdown: false
  control_timestep_us: 100000
  force_gt_duration_us: 400000
  n_sim_steps: 250
```

各项含义：

| 字段 | 改前 | 改后 | 为什么 |
|---|---|---|---|
| `do_shutdown` | true | **false** | 默认 driver 跑完会自杀，noVNC 就没了，必须改 |
| `control_timestep_us` | 200000 | **100000** | 控制循环 5Hz → 10Hz，操作手感差一倍。必须 ≤ `frame_interval_us`（默认 100000） |
| `force_gt_duration_us` | 3000000 | **400000** | GT 回放窗口缩到 0.4s。**必须是 `control_timestep_us` 整数倍** |
| `n_sim_steps` | 100 | 250 | 单回合最长 250 步，到达自动停。改不改差别不大，录制结尾自然结束 |

### D.2 Patch docker-compose.yaml（CDI 多卡映射 + noVNC）

wizard 生成的 `docker-compose.yaml` 用旧式 `deploy.resources.reservations.devices` 表达 GPU。本机 Docker（27.x+）+ NVIDIA Container Toolkit (CDI) 下要用 `devices: ["nvidia.com/gpu=N"]`。同时给 driver 服务装上 noVNC 启动序，暴露 6080 端口。

```bash
cd /home/august/workspace/alpasim/run_manual_physicalai_4gpu

/home/august/workspace/alpasim/.venv/bin/python <<'PY'
import yaml

with open("docker-compose.yaml") as f:
    cfg = yaml.safe_load(f)

# 每个服务对应的物理 GPU（与 4gpu_manual.yaml 一致）
gpu_map = {
    "driver-0":    [0],
    "sensorsim-0": [1],
    "physics-0":   [2],
    "runtime-0":   [0],   # runtime 只需任意一卡跑 nvml 句柄，借用 driver 那张
    # trafficsim-0 服务被 skip，不用动；但若 wizard 把它也生成进 compose，按需补
}
for svc, gpus in gpu_map.items():
    if svc not in cfg["services"]:
        continue
    cfg["services"][svc].pop("deploy", None)
    cfg["services"][svc]["devices"] = [f"nvidia.com/gpu={g}" for g in gpus]

# driver-0：换镜像 + 加 noVNC 启动序 + 暴露 6080
drv = cfg["services"]["driver-0"]
drv.pop("build", None)
drv["image"] = "alpasim-base-novnc:0.57.0"
drv["environment"] = [
    "DISPLAY=:99",
    "SDL_VIDEODRIVER=x11",
    "QT_X11_NO_MITSHM=1",
]
drv["ports"] = ["6080:6080"]
drv["command"] = [
    "-c",
    """umask 0000
set -e
rm -f /tmp/.X99-lock
Xvfb :99 -screen 0 1280x720x24 -ac +extension GLX +render -noreset &
sleep 1
DISPLAY=:99 matchbox-window-manager -use_titlebar no -use_cursor no &
sleep 0.3
x11vnc -display :99 -nopw -forever -shared -quiet -rfbport 5900 &
websockify --web=/opt/novnc 6080 localhost:5900 >/tmp/websockify.log 2>&1 &
sleep 2
DISPLAY=:99 uv run -m alpasim_driver.main --config-path=/mnt/output --config-name=driver-config.yaml host=0.0.0.0 port=6000
"""
]

with open("docker-compose.yaml", "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
print("patched OK")
PY

# 校验
grep -nE "devices:|nvidia.com/gpu|ports:|6080" docker-compose.yaml
```

预期输出（行号会随版本变）：
```
45:      websockify --web=/opt/novnc 6080 localhost:5900 >/tmp/websockify.log 2>&1 &
64:    devices:
65:    - nvidia.com/gpu=0      ← driver
70:    ports:
71:    - 6080:6080
95:    devices:
96:    - nvidia.com/gpu=2      ← physics
122:    devices:
123:    - nvidia.com/gpu=0     ← runtime
142:    devices:
143:    - nvidia.com/gpu=1     ← sensorsim
```

---

## E. 启动（含首帧防超时技巧）

### E.1 第一次冷启动

```bash
cd /home/august/workspace/alpasim/run_manual_physicalai_4gpu
docker compose up -d
```

5 个容器一起起来。等 driver pygame 就绪：

```bash
docker logs -f run_manual_physicalai_4gpu-driver-0-1 2>&1 \
  | grep --line-buffered -E "GUI main loop started|Starting manual session|GUI main loop ended"
```

期望顺序：

```
[XX:XX:XX] ManualModel GUI main loop started     ← pygame 已起，可以连 noVNC
[XX:XX:XX] Starting manual session ...           ← 第一次 session 启动
（约 2 分钟无日志）
[XX:XX:XX] ManualModel GUI main loop ended       ← ⚠️ driver 自杀了，首帧超时
```

**已知问题**：sensorsim 首次 render（NRE CUDA graph 编译 + Gaussian 模型 lazy init）在 CDI 单卡环境耗时 ~135s，超过 driver 内置的首帧超时 ~100s。driver 会自动退出 pygame loop，浏览器看到画面突然黑。

### E.2 暖启动救场（关键）

虽然 driver 死了，但 sensorsim **已经把 NRE 模型预热好了**（GPU 1 上有 ~2.6GB 占用）。这时只重启 driver + runtime + controller + physics，**保留 sensorsim 不动**，第二次 session 几秒就拉起来了。

```bash
docker compose up -d --force-recreate driver-0 runtime-0 controller-0 physics-0
```

观察日志：

```bash
docker logs -f --since 5s run_manual_physicalai_4gpu-driver-0-1 2>&1 \
  | grep --line-buffered -E "Starting manual session|GUI main loop ended"
```

应该 ~30s 内（physics 重载场景 + sensorsim 预热命中）看到：

```
[XX:XX:XX] ManualModel GUI main loop started
[XX:XX:XX] Starting manual session XXX
```

这次 driver 不会再死，可以正常开车。

---

## F. 浏览器接入（**在你笔记本上跑**）

```bash
ssh -L 29001:localhost:6080 august@180.85.206.81
```

保持这个 SSH 会话开着。浏览器打开：

```
http://localhost:29001/vnc.html?autoconnect=true&resize=remote
```

进去**点一下 pygame 窗口**抓焦点，开始 WSAD。

| 键 | 作用 |
|---|---|
| W / ↑ | 加速 |
| S / ↓ | 减速 / 倒车 |
| A / ← | 左转 |
| D / → | 右转 |
| Space | 急停 |
| ESC / Q | 退出 |

驾驶窗口长度 ≈ 录制本身长度（scene-0061 ~20s）。

---

## G. 再来一轮（推荐：driver + sensorsim 保暖）

20s 跑完后 driver 仍在 pygame loop 里待命，sensorsim 模型也热着。只需重启控制循环：

```bash
cd /home/august/workspace/alpasim/run_manual_physicalai_4gpu && \
docker compose rm -fsv controller-0 physics-0 runtime-0 && \
docker compose up -d controller-0 physics-0 runtime-0
```

新一轮约 60~90s 就绪（physics 要重新载入 32GB 场景到 GPU 2）。**driver 容器不动**，所以 noVNC 不断，浏览器不用刷新。

看到 driver 日志再次出现 `Starting manual session` 就开始。

**不要 force-recreate sensorsim**——它的 NRE 模型缓存暖着，重建后又要 ~2 分钟首帧。

---

## H. 收尾

```bash
cd /home/august/workspace/alpasim/run_manual_physicalai_4gpu
docker compose down --remove-orphans
```

笔记本本地的 SSH tunnel `Ctrl+C` 关掉。

---

## I. 验证 GPU 分卡是否生效

跑起来后任意时刻：

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
```

期望（数值大致量级）：

| GPU | 显存 | 服务 |
|---|---|---|
| 0 | 几 GB | driver（pygame + uv venv） |
| 1 | 2.6~5 GB | sensorsim（NRE Gaussian 模型） |
| 2 | 32 GB | physics（warp mesh 全场景） |
| 3 | 15 MiB | trafficsim（容器起着但 skip，无负载） |

如果 GPU 2 没数据，说明 physics 的 CDI 映射没生效，回 §D.2 重查 `nvidia.com/gpu=2`。

---

## J. 调参速查

文件：`/home/august/workspace/alpasim/run_manual_physicalai_4gpu/generated-user-config-0.yaml`

| 字段 | 当前 | 含义 / 调法 |
|---|---|---|
| `do_shutdown` | false | **必须 false**，否则 driver 跑完就死 |
| `control_timestep_us` | 100000 | 控制循环周期。10Hz。降到 50000 = 20Hz 更跟手，但 NRE 单帧渲染要 ~50ms 跟得上才不丢帧 |
| `frame_interval_us` (camera) | 100000 | 相机渲染周期 10Hz，跟 `control_timestep_us` 对齐 |
| `force_gt_duration_us` | 400000 | GT 回放每段时长，必须 `control_timestep_us` 整数倍 |
| `n_sim_steps` | 250 | 单回合最大步数，到达自然结束 |
| `n_rollouts` | 1 | 调大可跑多轮，每轮 ego 重置到起点 |

车辆物理上限（`alpasim/src/driver/src/alpasim_driver/models/manual_model.py:57-59`）：

| 常量 | 默认 | PhysicalAI 防侧翻建议 |
|---|---|---|
| `MAX_SPEED` | 15 m/s (54 km/h) | **8 m/s** |
| `MAX_STEERING` | 0.4 rad (~23°) | **0.25 rad** |
| `WHEELBASE` | 2.85 m | 不改 |

改物理上限要重启 driver 容器，noVNC 会断。

---

## K. 已知问题与排查

### K.1 driver 启动后 ~100s 自动退出（"GUI main loop ended"）

**原因**：sensorsim 在 CDI 单卡分配下首次 `render_rgb` 调用要 ~135s（NRE CUDA graph + Gaussian 编译），driver 内置首帧超时 ~100s 就先放弃。

**修复**：见 §E.2 暖启动救场。只重启 driver/runtime/controller/physics，保留 sensorsim。

### K.2 PhysicalAI 场景"车直行也会侧翻"

**原因**：ego 是运动学自行车模型（无侧倾物理），但 physics 服务把车体 AABB（1.5m 高）压到 NRE 重建的真实路面网格上，地面起伏 → AABB 跟着旋转 → 视角翻转。PhysicalAI 是真实 3DGS 重建，地面比 nuScenes 派生 USDZ 颠簸得多。

**缓解**：见 §J 把 `MAX_SPEED` 降到 8 m/s。根治需要换平面地面（参考 nuScenes USDZ 注入 MADS parquet 的做法）。

### K.3 noVNC 连接显示空白

**原因 1**：driver 容器内 pygame 进程已退出（参考 K.1）。`docker compose ps` 看不到 `driver-0` 就是这个。  
**原因 2**：sensorsim 还没出第一帧。pygame HUD 应该已经在画，但相机区域是黑的。等 ~30s。

### K.4 GPU 0/3 显示 0 MiB

driver/trafficsim 启动后不占 GPU（pygame 在 X11 上软渲染，trafficsim 被 skip）。这是正常的。重 GPU 负载只在 1（sensorsim）和 2（physics）。

### K.5 ALSA error 日志刷屏

pygame 找声卡找不着，无害，忽略。

---

## L. 4 GPU vs 1 GPU 的实际收益（实测）

| 维度 | 1gpu (10Hz) | 4gpu_manual (10Hz) |
|---|---|---|
| 控制响应延迟 | 100ms | 100ms（同样被 `control_timestep_us` 锁死） |
| sensorsim 单帧渲染 | ~50ms | ~50ms（同款 4090，单帧没区别） |
| 首帧时间 | ~70s | ~135s（CDI 单卡 NRE 编译变慢） |
| GPU 互相抢资源 | 有（driver/physics/sensorsim 都在 GPU 0） | 无 |
| 适合场景 | 单回合短开，快速迭代 | 长时间多回合 stress test |

**结论**：操作手感差异不大，4 GPU 主要是消除 GPU 0 的 OOM 风险。短时使用直接用 1 GPU 配置（`docs/alpasim_manual_drive_nuscenes_cookbook_zh.md`）更省事。
