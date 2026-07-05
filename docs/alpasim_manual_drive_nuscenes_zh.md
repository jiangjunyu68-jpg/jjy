# 在 nuScenes 场景上用 noVNC 手动驾驶 AlpaSim 全流程

## 0. 目标

把 nuScenes `scene-0061` 烤成 USDZ，在 AlpaSim 里用 `driver=manual`（pygame 键盘控制）跑起来，通过浏览器开个 noVNC 标签页用 WSAD 驾驶。

最终效果：

- Windows / macOS 笔记本 → SSH 端口转发 → 服务器 docker 容器里的 Xvfb + x11vnc + noVNC → 浏览器渲染 pygame 控制窗口
- 一次 50 秒驾驶窗口，结束后 noVNC 保连，重启 4 个 sim 服务即可再来一轮

适用前提：场景 USDZ 已带 map + bbox，driver 模型不需要 GPU 推理（manual 模型 CPU 即可）。

---

## 1. 关键路径与最终配置

### 1.1 目录结构

```
/home/august/workspace/alpasim/
├── data/nre-artifacts/scene-0061-with-bbox/
│   ├── scene-0061.with_map.with_bbox.usdz   # 输入 USDZ
│   ├── sim_scenes.csv                       # wizard 用的本地清单
│   └── sim_suites.csv
└── run_manual_nuscenes_bbox/                # wizard.log_dir
    ├── docker-compose.yaml                  # patch 过的（X 服务 + CDI GPU）
    ├── driver-config.yaml
    ├── generated-user-config-0.yaml         # patch 过的（do_shutdown=false 等）
    ├── eval-config.yaml
    └── ...
```

### 1.2 Driver 容器镜像（自烤）

`/tmp/alpasim-novnc-build/Dockerfile`：

```dockerfile
FROM alpasim-base:0.57.0
RUN sed -i 's|http://archive.ubuntu.com|http://mirrors.ustc.edu.cn|g; \
            s|http://security.ubuntu.com|http://mirrors.ustc.edu.cn|g' \
        /etc/apt/sources.list \
 && apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        xvfb x11vnc novnc websockify net-tools \
        matchbox-window-manager x11-utils \
 && rm -rf /var/lib/apt/lists/*
COPY novnc /opt/novnc          # 从 GitHub 拉的 noVNC 1.5.0 源码（不是 apt 那版 1.0）
```

构建：

```bash
# 先在 host 上下载新版 noVNC（apt 那版 1.0 是 2018 年的，渲染崩）
cd /tmp && curl -sL https://github.com/novnc/noVNC/archive/refs/tags/v1.5.0.tar.gz \
  | tar xz && mv noVNC-1.5.0 alpasim-novnc-build/novnc

# 必须 --network=host：bridge 网络下 apt 源会被本地网关劫持（见第 3 节）
docker build --network=host -t alpasim-base-novnc:0.57.0 /tmp/alpasim-novnc-build/
```

### 1.3 docker-compose.yaml 的 driver-0 段

```yaml
driver-0:
  image: alpasim-base-novnc:0.57.0
  devices: [nvidia.com/gpu=0]           # CDI 形式，不要 deploy.resources（见 3.3）
  entrypoint: bash
  command:
    - -c
    - |-
      umask 0000
      set -e
      rm -f /tmp/.X99-lock
      Xvfb :99 -screen 0 1280x720x24 -ac +extension GLX +render -noreset &
      sleep 1
      DISPLAY=:99 matchbox-window-manager -use_titlebar no -use_cursor no &
      sleep 0.3
      x11vnc -display :99 -nopw -forever -shared -quiet -rfbport 5900 &
      websockify --web=/opt/novnc 6080 localhost:5900 >/tmp/websockify.log 2>&1 &
      sleep 2
      DISPLAY=:99 uv run -m alpasim_driver.main \
        --config-path=/mnt/output --config-name=driver-config.yaml \
        host=0.0.0.0 port=6000
  environment:
    - DISPLAY=:99
    - SDL_VIDEODRIVER=x11
    - QT_X11_NO_MITSHM=1
  ports:
    - "6080:6080"                       # noVNC web 暴露
  networks: [microservices_network]
  volumes:
    - /home/august/workspace/alpasim/data/drivers:/mnt/drivers
    - /home/august/workspace/alpasim/run_manual_nuscenes_bbox:/mnt/output
    - /home/august/workspace/alpasim/src:/repo/src
    - /home/august/workspace/alpasim/plugins:/repo/plugins
    - /home/august/.cache/huggingface:/root/.cache/huggingface
```

其余 4 个服务（controller / physics / runtime / sensorsim）保持 wizard 默认生成的，但 **`devices: [nvidia.com/gpu=0]` 必须改成 CDI 形式**（见 3.3）；并把 physics `command` 里 `--use-ground-mesh=true` 那行去掉（nuScenes USDZ 没有 `mesh_ground.ply`）。

### 1.4 generated-user-config-0.yaml 的关键改动

```yaml
endpoints:
  do_shutdown: false                    # 改：sim 结束后 driver 不退出，noVNC 保连
simulation_config:
  route_generator_type: RECORDED        # 必须：避开 nuScenes 905m off-map
  force_gt_duration_us: 400000          # 0.4s GT 回放（必须是 control_timestep 整数倍）
  control_timestep_us: 200000
  n_sim_steps: 250                      # 50s 驾驶窗口
```

---

## 2. 完整启动流程

### 2.1 一次性准备（已做过可跳过）

#### 2.1.1 USDZ 注入 bbox + 改相机名

nuScenes USDZ 默认只有 `CAM_FRONT`，而 alpasim manual driver 用 `camera_front_wide_120fov`。同时 USDZ 自带的 `sequence_tracks.json` 是空的，传感器仿真器需要 `datasource_summary.json` 里有动态 actor 注册。用 `inject_3d_bbox_into_usdz.py` 一把搞定：

```bash
cd /home/august/workspace/CoC-nuScenes/ncore_convert
python inject_3d_bbox_into_usdz.py \
  --usdz usdz_scenes/scene-0061.with_map.usdz \
  --simple-folder simple_dataset/scene-0061 \
  --rename-front-cam
```

产物：`usdz_scenes/scene-0061.with_map.with_bbox.usdz`，含：
- `sequence_tracks.json` / `sequence_tracks.usda`（212 tracks → 189 通过最小持续时间过滤）
- `datasource_summary.json` 的 `sequence_tracks_all[scene-0061]` 镜像了 chunk
- `CAM_FRONT` → `camera_front_wide_120fov` 改名（_LEFT/_RIGHT 不动）

#### 2.1.2 把 USDZ stage 到 alpasim 数据目录

```bash
mkdir -p /home/august/workspace/alpasim/data/nre-artifacts/scene-0061-with-bbox/
ln /home/august/workspace/CoC-nuScenes/ncore_convert/usdz_scenes/scene-0061.with_map.with_bbox.usdz \
   /home/august/workspace/alpasim/data/nre-artifacts/scene-0061-with-bbox/
```

（用硬链接，docker 不能跨 mount 跟符号链接）

写 `sim_scenes.csv`：

```csv
uuid,scene_id,nre_version_string,path,last_modified,artifact_repository,hf_revision
57d16ad0-f740-4e59-9e6f-b1b1b8d2877d,scene-0061,26.2.158-2b8da993,/home/august/workspace/alpasim/data/nre-artifacts/scene-0061-with-bbox/scene-0061.with_map.with_bbox.usdz,2026-06-22 10:01:46,local,""
```

#### 2.1.3 烤 driver 镜像

见 1.2 节。

### 2.2 Wizard 生成 compose & 配置

```bash
cd /home/august/workspace/alpasim
source setup_local_env.sh > /dev/null

CUDA_VISIBLE_DEVICES=0 uv run alpasim_wizard \
  deploy=local topology=1gpu driver=manual +vehicle=custom \
  wizard.log_dir=/home/august/workspace/alpasim/run_manual_nuscenes_bbox \
  wizard.run_method=NONE \
  scenes.local_usdz_dir=/home/august/workspace/alpasim/data/nre-artifacts/scene-0061-with-bbox \
  scenes.scene_ids=null \
  runtime.simulation_config.route_generator_type=RECORDED \
  'services.physics.command=["uv run physics_server","--host=0.0.0.0","--port={port}","--artifact-glob=/mnt/nre-data/{sceneset}/**/*.usdz","--cache-size=16","--log-level=INFO"]'
```

要点：

- `wizard.run_method=NONE`：只生成 compose 和 config 文件，**不** `docker compose up`
- `CUDA_VISIBLE_DEVICES=0`：屏蔽出错的 GPU（这台机器 GPU 1 在 `nvml error: gpu requires reset` 状态，否则 plugin discovery 阶段就崩）
- `scenes.scene_ids=null`：让 wizard 用 `local_usdz_dir` 里 csv 里所有场景，而不要再做 GT subset 过滤
- `topology=1gpu`：所有服务挤在 GPU 0
- `services.physics.command=[...]`：拆掉默认的 `--use-ground-mesh=true`

跑完会在 `run_manual_nuscenes_bbox/` 写出 `docker-compose.yaml` / `driver-config.yaml` / `generated-user-config-0.yaml` 等。

### 2.3 Patch 生成的文件

按 1.3 / 1.4 节改两个文件。整段 `driver-0` 替换成 1.3 节的版本；其他 3 个 GPU 容器把 `deploy.resources` 整段替换成：

```yaml
devices:
  - nvidia.com/gpu=0
```

`generated-user-config-0.yaml` 改 4 个值（见 1.4 节）。

### 2.4 启动

```bash
cd /home/august/workspace/alpasim/run_manual_nuscenes_bbox
docker compose up
```

观察 driver-0 直到看到：

```
[INFO] ManualModel GUI main loop started
[INFO] Starting manual driver on 0.0.0.0:6000
```

### 2.5 浏览器接入

笔记本本地（**不是在服务器内部**）：

```powershell
ssh -L 27001:localhost:6080 august@180.85.206.81
```

留着这个窗口别关。浏览器打开：

```
http://localhost:27001/vnc.html?autoconnect=true&resize=remote
```

进去后**点一下 pygame 窗口**抓焦点（matchbox WM 会自动焦点，但浏览器侧 noVNC 也需要点一下抓键盘），然后 WSAD 驾驶。

### 2.6 再来一轮（driver/noVNC 不动）

**不要重建 sensorsim**——它首次启动需要 ~70 秒把 USDZ 场景烤进 NRE 缓存，重建后这 70 秒还得再吃一遍。只重启 controller / physics / runtime 三个轻服务，sensorsim 的缓存保留：

```bash
cd /home/august/workspace/alpasim/run_manual_nuscenes_bbox
docker compose rm -fsv controller-0 physics-0 runtime-0
docker compose up -d controller-0 physics-0 runtime-0
```

driver 容器原状不动，noVNC 的 websocket 不掉。新一轮 sim 几秒内就开跑。

**判断 "可以开了"**：盯 driver 日志，看到 `Starting manual session` 这行就立刻去浏览器：

```bash
docker logs -f run_manual_nuscenes_bbox-driver-0-1 2>&1 \
  | grep --line-buffered "Starting manual session"
```

### 2.7 驾驶时长就是场景录制长度

`n_sim_steps` 配多大都没用，runtime 走完录制最后一帧会立刻发 `SimulationEndEvent` 结束 rollout。对 nuScenes scene-0061 来说大概是 **18.6 秒**（减去 `time_start_offset_us=500_000` 的 0.5s 和录制内部的 buffer）。

想跑更长的连续驾驶段，要么换一个录制更长的场景，要么把 `n_rollouts` 调大重复跑——但每次 rollout 之间 ego 位置会重置回起点，不是真的"连续驾驶"。

---

## 3. 踩过的坑（按发现顺序）

### 3.1 nuScenes 路线超出 map（905m off-map）

第一次跑直接报：

```
ValueError: Waypoint 0 does not pass sanity check:
route too far from original trajectory offset=905.95m > OFF_MAP_THRESHOLD_M=10.0
```

**原因**：默认 `route_generator_type=MAP` 会把路线投到 HD map 车道中心。nuScenes 的 USDZ 自带的车道结构跟原始轨迹位置差 905m。

**修法**：`runtime.simulation_config.route_generator_type=RECORDED`，直接拿录制轨迹作为路线。

### 3.2 physics 找不到 `mesh_ground.ply`

```
KeyError: "There is no item named 'mesh_ground.ply' in the archive"
```

**原因**：默认 physics_server 用 `--use-ground-mesh=true` 时去 USDZ 里找 `mesh_ground.ply`。nuScenes 转出来的 USDZ 只有 `mesh.ply`。

**修法**：覆盖 physics `command`，整个 flag 拿掉。**注意**：写成 `--use-ground-mesh=false` 没用，`argparse` 的 `type=bool` 把任何非空字符串当 True（`bool("false")==True`）。

### 3.3 CDI 形式 vs 新版 compose `deploy.resources`

wizard 生成的 compose 默认用：

```yaml
deploy:
  resources:
    reservations:
      devices:
        - capabilities: [gpu]
          device_ids: ['0']
          driver: nvidia
```

启容器时报：

```
nvidia-container-cli: detection error: nvml error: gpu requires reset
```

**原因**：上面这种语法 docker 会回退到 "legacy" 模式，nvidia-container-cli 启动时 enum 全部 GPU。机器上 GPU 1 处在挂死状态（别人的训练把它锁住了），enum 直接炸。

**修法**：改成 CDI 形式：

```yaml
devices:
  - nvidia.com/gpu=0
```

CDI 模式只注入指定设备，跳过 NVML 全枚举。

### 3.4 Wizard plugin discovery 阶段 torch CUDA 失败

```
torch.cuda.DeferredCudaCallError: CUDA call failed lazily at initialization
device=3, num_gpus=3
```

**原因**：alpasim 的 hydra plugin discovery 会 import 所有 `plugins/` 下的子包，里面有个 `transfuser_driver` 一加载就 import torch，torch CUDA init 撞到坏 GPU。

**修法**：跑 wizard 时加 `CUDA_VISIBLE_DEVICES=0`（manual driver 跑 CPU，wizard 本身也不需要 GPU）。

### 3.5 nuScenes USDZ 的 sequence_tracks_all 是空的

跑起来后 sensorsim 报 `'30' is not in list`——runtime 给 sensorsim 发动态 actor pose，sensorsim 找不到这个 track_id。

**原因**：sensorsim 注册动态 actor 是从 `datasource_summary.json` 的 `sequence_tracks_all` / `sequence_tracks_dynamic` 读的。nuScenes USDZ 转出来 `sequence_tracks.json` 是空的（或只有 top-level chunk 但没 mirror 到 summary）。

**修法**：`inject_3d_bbox_into_usdz.py` 把 cuboids.json 解析后既写 `sequence_tracks.json/usda`，**也** mirror 到 `datasource_summary.json['sequence_tracks_all'][scene_id]`。

### 3.6 nuScenes 相机叫 CAM_FRONT，driver 期望 camera_front_wide_120fov

manual / vavam / alpamayo1_5 的 `extra_cameras` 都是写 `camera_front_wide_120fov`。sensorsim 启动时校验本地相机定义和 USDZ 里的相机名 union，对不上就：

```
Local camera definitions {'camera_front_wide_120fov'} are not available in sensorsim for scene 'scene-0061'.
```

**修法**：`inject_3d_bbox_into_usdz.py --rename-front-cam` 在以下文件里把 `CAM_FRONT` 改名为 `camera_front_wide_120fov`（`_LEFT` / `_RIGHT` 保留）：

- `rig_trajectories.json`（结构化重写 calibrations + per-rig dicts + `logical_sensor_name`）
- `rig_trajectories.usda` / `metadata.yaml` / `data_info.json` / `datasource_summary.json`（正则 + negative lookahead）

### 3.7 容器里 apt 装包被本地网关劫持

driver 容器要装 Xvfb / x11vnc / noVNC，结果：

```
E: Failed to fetch http://archive.ubuntu.com/.../InRelease
   Clearsigned file isn't valid, got 'NOSPLIT' (does the network require authentication?)
```

换 USTC、Aliyun、TUNA 都一样。

**原因**：这台机器没直连外网，host 上靠用户从笔记本反向 SSH tunnel 出来的 HTTP 代理（`HTTP_PROXY=http://127.0.0.1:1989`）。Docker bridge 网络的容器够不到 host 的 `127.0.0.1`，HTTP 流量走默认网关被本地 LAN 网关拦截返回 captive portal。

**修法**：构建镜像时用 `docker build --network=host`，build 容器共享 host 的 loopback，能用 host 的代理装包。Runtime 容器不需要外网（依赖都在镜像里 + venv 通过 bind mount），所以 runtime 还用 bridge 没事。

详见记忆：`project_workspace_network.md`。

### 3.8 Ubuntu apt 装的 noVNC 是 1.0（2018 年版），渲染崩

apt 装的 `novnc` 是 `1:1.0.0-5`。浏览器打开 `vnc.html` 不渲染或卡第一帧，只有 `vnc_lite.html` 能看到第一帧但不更新。

**修法**：从 GitHub 拉 noVNC 1.5.0 release tarball，COPY 到镜像里 `/opt/novnc`，让 websockify 用 `--web=/opt/novnc`。

**坑中坑**：浏览器会把旧 noVNC 1.0 的 `vnc.html` 缓存住，新版 `ui.js` 在新 HTML 里有的 DOM id 老 HTML 里没有，报：

```
Uncaught TypeError: Cannot read properties of null (reading 'addEventListener')
http://localhost:27001/app/ui.js:236:13
```

`Ctrl+Shift+R` 清缓存刷新就行。

### 3.9 Xvfb 没有窗口管理器 → 键盘焦点为 0

浏览器里能看到 pygame 窗口，按 W 没反应。诊断：

```python
import ctypes; X=ctypes.CDLL('libX11.so.6')
dpy=X.XOpenDisplay(b':99')
focused=ctypes.c_ulong(0); rev=ctypes.c_int(0)
X.XGetInputFocus(dpy, ctypes.byref(focused), ctypes.byref(rev))
# focused = 0x0 ← 没有 window 拿到键盘焦点
```

**原因**：Xvfb 默认不带窗口管理器。X11 协议里键盘事件靠 WM 维护焦点。pygame 自己 `XSetInputFocus` 一下没用（被覆盖或时序错）。

**修法**：装 `matchbox-window-manager`，在启 x11vnc / pygame 前先 `matchbox-window-manager -use_titlebar no -use_cursor no &`。它会自动给新 map 的窗口分配焦点。

### 3.10 force_gt_duration_us 必须是 control_timestep_us 的整数倍

把 GT 回放从默认 3s 缩到 0.5s（500_000us），结果：

```
ValueError: force_gt_duration_us (500000) must be a multiple of control_timestep_us (200000).
Non-divisible durations cause ambiguous policy start timing.
```

**修法**：用 200000 的整数倍。400000（0.4s）/ 600000（0.6s）都行。

### 3.11 sim 结束后 driver 被 SIGTERM，noVNC 失效

每次 sim 跑完，runtime 给 driver 发 shut_down，driver 进入 deferred shutdown，gRPC 服务挂掉，pygame GUI 还在但只是空转——下次再起 runtime 时连不上 driver，noVNC 标签也跟着废。

**原因**：`endpoints.do_shutdown=true`（wizard 默认）。

**修法**：`generated-user-config-0.yaml` 改 `do_shutdown: false`。这样 sim 跑完只有 controller/physics/runtime/sensorsim 退出，driver / Xvfb / x11vnc / websockify 都保留。重新 `docker compose up -d controller-0 physics-0 runtime-0 sensorsim-0` 就能起下一轮。

### 3.12 SSH 端口转发本地端口已占

用户笔记本上：

```
ssh -L 6080:localhost:6080 august@180.85.206.81
bind [127.0.0.1]:6080: Address already in use
```

**原因**：本地 6080 被之前残留的 SSH session 占着。

**修法**：换本地端口（`-L 27001:localhost:6080`），或本地 `lsof -iTCP:6080 -sTCP:LISTEN` 找占用者杀掉。

### 3.13 物理：满速 + 满打方向 → 侧翻

`MAX_SPEED=15 m/s (54 km/h)`，`MAX_STEERING=0.4 rad (~23°)`，`WHEELBASE=2.85`。满速满转角时横向加速度：

```
a_y = v² · tan(δ) / L = 225 · 0.424 / 2.85 ≈ 33.5 m/s² ≈ 3.4g
```

普通轿车静态翻车阈值 ~1.5g，必然翻。

**驾驶规避**：转向前先松 W 减速到 5–7 m/s 再打方向，不要长按 A/D。

**源头修改**（要重启 driver，会断 noVNC）：编辑 `alpasim/src/driver/src/alpasim_driver/models/manual_model.py:57-59`，把 `MAX_SPEED` 降到 10、`MAX_STEERING` 降到 0.25。

---

## 4. 控制键速查（来自 `manual_model.py:9-16`）

| 键 | 作用 |
|---|---|
| `W` / ↑ | 加速 |
| `S` / ↓ | 减速 / 倒车 |
| `A` / ← | 左转 |
| `D` / → | 右转 |
| `Space` | 紧急停车，速度直接置零 |
| `ESC` / `Q` | 退出 |

加速/减速速率：`ACCEL_RATE=3.0 m/s²`；松开油门自然减速：`COAST_DECELERATION_RATE=0.9 m/s²`；转角速率：`STEER_RATE=0.8 rad/s`；回正速率：`STEER_RETURN_RATE=1.5 rad/s`。

---

## 5. 故障排查清单

| 症状 | 检查 | 修复 |
|---|---|---|
| docker compose 起容器报 `gpu requires reset` | `nvidia-smi`，看哪张卡 N/A | compose 用 `devices: [nvidia.com/gpu=0]` |
| Wizard 报 `device=3, num_gpus=3` | 同上 | wizard 加 `CUDA_VISIBLE_DEVICES=0` |
| runtime 报 `Waypoint 0 ... offset=...` | nuScenes 场景 | `route_generator_type=RECORDED` |
| `KeyError: 'mesh_ground.ply'` | physics command | 去掉 `--use-ground-mesh=true` |
| sensorsim `'30' is not in list` | datasource_summary | 跑 `inject_3d_bbox_into_usdz.py` |
| `Camera ... not available in sensorsim` | USDZ 相机名 | `--rename-front-cam` |
| 容器 apt 装包 `NOSPLIT` | host 走代理 | 镜像构建用 `--network=host` |
| noVNC 标签 vnc.html 黑屏 | noVNC 1.0 + 新浏览器 | 换 noVNC 1.5+，`Ctrl+Shift+R` 清缓存 |
| pygame 显示但 WSAD 没反应 | 没 WM 焦点 | 装 matchbox-window-manager |
| `force_gt_duration_us must be multiple` | 配置非整数倍 | 用 200000 倍数 |
| sim 跑完一次后 noVNC 死 | do_shutdown=true | 改 `do_shutdown: false` |
| `bind ...:6080: Address already in use` | 本地端口占用 | 换本地端口 |
| 转弯侧翻 | 物理：3.4g 横向 | 减速再打方向，或改 manual_model.py 上限 |
| 重启完很久看不到新帧 | sensorsim 在重新 warmup | 重启时不要带 sensorsim，看 driver 日志 `Starting manual session` 再去浏览器 |
| `n_sim_steps` 调大但 sim 还是 18 秒就结束 | 录制末尾触发 `SimulationEndEvent` | 跟 `n_sim_steps` 无关，是录制本身长度上限 |

---

## 6. 相关文件

- 修改后的 USDZ 注入脚本：`CoC-nuScenes/ncore_convert/inject_3d_bbox_into_usdz.py`（支持 `--rename-front-cam`）
- 手动 driver 实现：`alpasim/src/driver/src/alpasim_driver/models/manual_model.py`
- 已 patch 的 compose / config：`alpasim/run_manual_nuscenes_bbox/`
- noVNC 镜像 Dockerfile：`/tmp/alpasim-novnc-build/Dockerfile`（一次性产物，没进 git）
- 主机网络说明（memory）：`~/.claude/projects/-home-august-workspace/memory/project_workspace_network.md`
