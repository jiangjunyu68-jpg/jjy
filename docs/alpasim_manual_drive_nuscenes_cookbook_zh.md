# Cookbook: nuScenes 手动驾驶 noVNC（纯命令）

逐段复制运行。所有路径硬编码到 `panyao-ESC8000A-E11` 上的 august 用户。换机器自己改。

依赖前提：

- `alpasim-base:0.57.0` 镜像已经 build 过（`cd /home/august/workspace/alpasim && docker build -t alpasim-base:0.57.0 .` 或 wizard 第一次跑时会自动 build）
- 源 USDZ：`/home/august/workspace/CoC-nuScenes/ncore_convert/usdz_scenes/scene-0061.with_map.usdz`
- 你笔记本上跑着 `ssh -R 1989:localhost:26001 august@180.85.206.81` 给服务器提供 HTTP 代理

---

## A. USDZ 准备（一次性）

```bash
# 1. 注入 bbox + 改相机名
cd /home/august/workspace/CoC-nuScenes/ncore_convert
python inject_3d_bbox_into_usdz.py \
  --usdz usdz_scenes/scene-0061.with_map.usdz \
  --simple-folder simple_dataset/scene-0061 \
  --rename-front-cam

# 2. stage 到 alpasim 数据目录（硬链接，docker 不能跟符号链接）
mkdir -p /home/august/workspace/alpasim/data/nre-artifacts/scene-0061-with-bbox
ln /home/august/workspace/CoC-nuScenes/ncore_convert/usdz_scenes/scene-0061.with_map.with_bbox.usdz \
   /home/august/workspace/alpasim/data/nre-artifacts/scene-0061-with-bbox/

# 3. 写场景清单
cat > /home/august/workspace/alpasim/data/nre-artifacts/scene-0061-with-bbox/sim_scenes.csv <<'EOF'
uuid,scene_id,nre_version_string,path,last_modified,artifact_repository,hf_revision
57d16ad0-f740-4e59-9e6f-b1b1b8d2877d,scene-0061,26.2.158-2b8da993,/home/august/workspace/alpasim/data/nre-artifacts/scene-0061-with-bbox/scene-0061.with_map.with_bbox.usdz,2026-06-22 10:01:46,local,""
EOF

cat > /home/august/workspace/alpasim/data/nre-artifacts/scene-0061-with-bbox/sim_suites.csv <<'EOF'
uuid,name,scene_ids
EOF
```

---

## B. 烤 manual driver 镜像（一次性）

```bash
mkdir -p /tmp/alpasim-novnc-build
cd /tmp/alpasim-novnc-build

# 拉 noVNC 1.5.0（apt 的 1.0 在新浏览器渲染崩）
curl -sL https://github.com/novnc/noVNC/archive/refs/tags/v1.5.0.tar.gz | tar xz
rm -rf novnc && mv noVNC-1.5.0 novnc

cat > Dockerfile <<'EOF'
FROM alpasim-base:0.57.0
RUN sed -i 's|http://archive.ubuntu.com|http://mirrors.ustc.edu.cn|g; s|http://security.ubuntu.com|http://mirrors.ustc.edu.cn|g' /etc/apt/sources.list \
 && apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      xvfb x11vnc novnc websockify net-tools \
      matchbox-window-manager x11-utils \
 && rm -rf /var/lib/apt/lists/*
COPY novnc /opt/novnc
EOF

# 必须 --network=host：bridge 网络下 apt 被劫持
docker build --network=host -t alpasim-base-novnc:0.57.0 .
```

---

## C. Wizard 生成 compose + 配置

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

---

## D. Patch 生成的文件

### D.1 patch user-config

```bash
cd /home/august/workspace/alpasim/run_manual_nuscenes_bbox

sed -i 's/^  do_shutdown: true$/  do_shutdown: false/' generated-user-config-0.yaml
sed -i 's/^  force_gt_duration_us: 3000000$/  force_gt_duration_us: 400000/' generated-user-config-0.yaml
sed -i 's/^  n_sim_steps: 100$/  n_sim_steps: 250/' generated-user-config-0.yaml

# 校验
grep -E "do_shutdown|force_gt|n_sim_steps" generated-user-config-0.yaml
```

应输出：
```
  do_shutdown: false
  force_gt_duration_us: 400000
  n_sim_steps: 250
```

### D.2 patch docker-compose.yaml

用 Python + ruamel.yaml 改写（保留注释和 key 顺序）。如果 venv 没有 ruamel.yaml，用 PyYAML 也行：

```bash
cd /home/august/workspace/alpasim/run_manual_nuscenes_bbox

python3 <<'PY'
import yaml

with open("docker-compose.yaml") as f:
    cfg = yaml.safe_load(f)

# 4 个 GPU 服务：把 deploy.resources 换成 CDI 形式
for svc in ("driver-0", "physics-0", "runtime-0", "sensorsim-0"):
    cfg["services"][svc].pop("deploy", None)
    cfg["services"][svc]["devices"] = ["nvidia.com/gpu=0"]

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
grep -nE "devices:|nvidia.com/gpu|6080|matchbox" docker-compose.yaml | head
```

---

## E. 启动

```bash
cd /home/august/workspace/alpasim/run_manual_nuscenes_bbox
docker compose up
```

新开一个终端等 driver 起来：

```bash
docker logs -f run_manual_nuscenes_bbox-driver-0-1 2>&1 \
  | grep --line-buffered -E "GUI main loop started|Starting manual session"
```

看到 `GUI main loop started` → driver 起来了。
看到 `Starting manual session` → sim 正在跑，立刻去浏览器开。

---

## F. 浏览器接入（**在你笔记本上跑**）

```bash
ssh -L 27001:localhost:6080 august@180.85.206.81
```

保持这个 SSH 会话开着。浏览器打开：

```
http://localhost:27001/vnc.html?autoconnect=true&resize=remote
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

驾驶窗口长度 ≈ 录制本身长度（scene-0061 ~18.6s）。

---

## G. 再来一轮（driver/noVNC 不动）

```bash
cd /home/august/workspace/alpasim/run_manual_nuscenes_bbox && \
docker compose rm -fsv controller-0 physics-0 runtime-0 && \
docker compose up -d controller-0 physics-0 runtime-0
```

**不要重建 sensorsim**——它的场景缓存暖着，重建后又要 ~70 秒。

看到 driver 日志再出现 `Starting manual session` 就开始。

---

## H. 收尾

```bash
cd /home/august/workspace/alpasim/run_manual_nuscenes_bbox
docker compose down --remove-orphans
```

笔记本本地的 SSH tunnel `Ctrl+C` 关掉。

---

## I. 调参速查

文件：`/home/august/workspace/alpasim/run_manual_nuscenes_bbox/generated-user-config-0.yaml`

| 字段 | 默认 | 推荐 | 说明 |
|---|---|---|---|
| `do_shutdown` | true | **false** | 必须改，否则 driver 跑完就死 |
| `force_gt_duration_us` | 3000000 | 400000 | GT 回放时长（**必须 control_timestep_us 整数倍**）|
| `control_timestep_us` | 200000 | 200000 | 5Hz 控制循环 |
| `n_sim_steps` | 100 | 250 | 无用——录制末尾会强制结束 |
| `n_rollouts` | 1 | 1 | 调大会跑多轮，但每轮 ego 重置位置 |

车辆物理上限（`alpasim/src/driver/src/alpasim_driver/models/manual_model.py:57-59`）：

| 常量 | 当前 | 防侧翻建议 |
|---|---|---|
| `MAX_SPEED` | 15 m/s (54 km/h) | 10 m/s |
| `MAX_STEERING` | 0.4 rad (~23°) | 0.25 rad |
| `WHEELBASE` | 2.85 m | 不改 |

改物理上限要重启 driver 容器（noVNC 会断）。
