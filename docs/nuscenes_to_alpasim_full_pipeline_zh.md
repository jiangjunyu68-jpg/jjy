# nuScenes → AlpaSim 全链路复现教程

把一段 **nuScenes 录制片段**重建成 3D 场景（USDZ），注册进 **AlpaSim** 当成可仿真场景跑闭环——本文按实际踩坑顺序给出每一步的命令、产物路径、验证方法、所有 workaround。

---

## 0. 总览

```
nuScenes-mini scene-0061
        │  ① nuscenes_to_simple_folder.py
        ▼
simple-folder (214 MB, 人读)
   • images / lidar / radar / ego_poses
   • cuboids.json ✨ (3D bbox tracks)
   • vector_map.json ✨ (lanes / dividers / arcline)
        │  ② simple_folder_to_ncore_v4.py + simple_folder_to_map_data.py
        ▼
NCore V4 zarr.itar (cuboids 真实写入)
        + out_v4/<scene>_map_data/ (MADS parquet)
        │  ③ nre-ga 26.02 3DGUT_dynamic 训练 + 导出
        ▼
scene-0061.usdz (无地图)
        │  ③.5 bundle_map_into_usdz.py ✨ 注入 clipgt/ + world_to_nre 平移
        ▼
scene-0061.usdz (with clipgt/ 矢量地图)
        │  ④ AlpaSim local_usdz_dir 自动扫描
        ▼
sim_scenes.csv / sim_suites.csv
        │  ⑤ alpasim_wizard 起 docker compose
        ▼
controller + driver + physics + runtime + sensorsim(nre-ga) 5 服务
        │  ⑥ 18.6 秒闭环仿真 (route_generator_type=MAP)
        ▼
metrics.parquet + rollout.asl + 视频 mp4
```

5 个产物 / 4 个工具链阶段。预计耗时：

| 阶段 | 时间 | 主要产物 |
|---|---|---|
| ① nuScenes → simple-folder | < 1 min | 214 MB 目录 + cuboids.json + vector_map.json |
| ② simple-folder → V4 zarr.itar + map_data parquet | < 30 s | 487 MB itar + JSON + map_data/ |
| ③ V4 → USDZ（500 步 smoke test） | ~10 min | 703 MB USDZ（**用 3dgut_dynamic**） |
| ③ V4 → USDZ（30000 步生产级） | ~1.8 h | 同上但视觉清晰 |
| ③.5 USDZ 注入矢量地图 | < 10 s | USDZ 多出 `clipgt/` |
| ④ USDZ 注册 | 自动 | CSV 生成 |
| ⑤ AlpaSim 仿真一次 | ~2 min | 视频 + metrics |

---

## 1. 硬件 / 软件前提

### 1.1 GPU

- 至少 **1 张可用 NVIDIA GPU**（推荐 24GB+ VRAM）
- 多卡机器要先**摸清哪张卡能用**：

```bash
nvidia-smi
# 逐张测试 PyTorch 能否真用上：
for i in 0 1 2 3; do
  echo "--- GPU $i ---"
  CUDA_VISIBLE_DEVICES=$i python3 -c "import torch; torch.randn(100,100).cuda(); print('OK')" 2>&1 | tail -1
done
```

我的机器上 GPU 1 和 GPU 3 都坏了（`nvml error: gpu requires reset`），只有 GPU 0 和 GPU 2 能用。后面所有命令统一用 `NVIDIA_VISIBLE_DEVICES=0,2`。

### 1.2 Docker + nvidia-container-runtime

```bash
docker --version          # ≥ 20.x
docker info | grep -i runtime  # 应该看到 "Runtimes: ... nvidia ..."
```

如果 docker daemon 访问 nvcr.io 失败（TLS 证书错误），看 `docs/nurec_availability_and_pull_zh.md` §2 配 docker daemon 代理。

### 1.3 拉 nre-ga 镜像

```bash
docker pull nvcr.io/nvidia/nre/nre-ga:26.02
docker images nvcr.io/nvidia/nre/nre-ga      # 应该看到 ~43 GB 的镜像
```

第一次拉需要 `docker login nvcr.io`（NGC API key）。我们用的是这个版本：

```
nvcr.io/nvidia/nre/nre-ga:26.02
IMAGE ID: dbb6be50cabc
SIZE: 43.2 GB
```

### 1.4 nuScenes-mini 数据

布局必须是：

```
/home/august/workspace/nuScenes-mini/
└── v1.0-mini/                         ← 这是外层目录
    ├── samples/                        ← 关键帧二进制
    ├── sweeps/                         ← 非关键帧二进制
    ├── maps/
    ├── can_bus/
    └── v1.0-mini/                      ← 内层是元数据 JSON
        ├── scene.json
        ├── sample.json
        ├── sample_data.json
        ├── ego_pose.json
        ├── calibrated_sensor.json
        └── sensor.json
```

下载: https://www.nuscenes.org/nuscenes (v1.0-mini，约 4.4 GB)

### 1.5 nvidia-ncore Python 包

我们用专门的 venv（py3.13）避免污染其他工程：

```bash
mkdir -p /home/august/workspace/CoC-nuScenes/ncore_convert
cd /home/august/workspace/CoC-nuScenes/ncore_convert
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install nvidia-ncore         # 会拉 torch 2.12 + cu13 全家桶，~3GB
```

验证：

```bash
.venv/bin/python3 -c "
from ncore.data.v4 import SequenceComponentGroupsWriter
from ncore.data_converter import FileBasedDataConverter
print('OK')
"
```

### 1.6 alpasim 仓库

```bash
cd /home/august/workspace/alpasim
source setup_local_env.sh    # 会用 uv sync 装 ~400 个包
```

---

## 2. 阶段 ① — nuScenes → simple-folder

### 2.1 转换脚本

`nuscenes_to_simple_folder.py`（CoC-nuScenes/ncore_convert/）。逐段逻辑：

1. **加载 6 个 JSON 表**：scene / sample / sample_data / ego_pose / calibrated_sensor / sensor
2. **选 scene**：按 `name=scene-0061` 找；沿 `first_sample_token` → `next` 走出 sample 链
3. **聚合 sample_data**：按 channel（CAM_FRONT / LIDAR_TOP / ...）分桶，时间戳排序
4. **算 ego 轨迹**：每条 sample_data 引用的 ego_pose 收集去重，按时间戳排序
5. **写 meta.json**：sequence_id / 描述 / 坐标系约定 / 时间戳单位
6. **写 ego_poses.npy**：`(N, 4, 4) float64` T_world_rig 矩阵（nuScenes wxyz 四元数 → scipy xyzw → 旋转矩阵，叠平移）
7. **写 sensors_calib.json**：每个 channel 的 T_rig_sensor + 相机内参 fx/fy/cx/cy
8. **逐帧写二进制**：相机 jpg symlink 或 copy；lidar `.pcd.bin` 5 列 float32 取前 4 列 `[x,y,z,intensity]`；radar binary PCD 解头部 → 结构化 dtype → 提 `[x,y,z,vx_comp,vy_comp,rcs]` 6 列 float32
9. **写 timestamps.json**：`{channel: [ts_us, ts_us, ...]}` 索引

### 2.2 跑

```bash
cd /home/august/workspace/CoC-nuScenes/ncore_convert

.venv/bin/python3 nuscenes_to_simple_folder.py \
  --nuscenes-dir /home/august/workspace/nuScenes-mini/v1.0-mini \
  --version v1.0-mini \
  --scene scene-0061 \
  --out ./out_simple \
  --symlink-images           # 图像 symlink 而非 copy，省 15 GB
```

预期输出：

```
  CAM_FRONT_LEFT: 224 frames -> camera_front_left/
  CAM_FRONT: 224 frames -> camera_front/
  CAM_FRONT_RIGHT: 217 frames -> camera_front_right/
  CAM_BACK_LEFT: 219 frames -> camera_back_left/
  CAM_BACK: 216 frames -> camera_back/
  CAM_BACK_RIGHT: 218 frames -> camera_back_right/
  LIDAR_TOP: 382 frames -> lidar_top/
  RADAR_FRONT_LEFT: 262 frames -> radar_front_left/
  ... (5 个 radar)
Wrote out_simple/scene-0061
```

### 2.3 验证

```bash
du -sh out_simple/scene-0061      # 应该 ~214 MB
cat out_simple/scene-0061/meta.json
```

Python 检查矩阵 + 数据合法性：

```bash
.venv/bin/python3 << 'EOF'
import json, numpy as np, os
d = 'out_simple/scene-0061'
T = np.load(f'{d}/ego_poses.npy')
ts = json.load(open(f'{d}/ego_poses_timestamps.json'))
assert T.shape == (len(ts), 4, 4), T.shape
print(f'ego: {T.shape}, span={(ts[-1]-ts[0])/1e6:.2f}s')

pts = np.fromfile(f'{d}/lidar_top/{sorted(os.listdir(d+"/lidar_top"))[0]}', dtype=np.float32).reshape(-1,4)
print(f'lidar f0: {pts.shape}, xyz range x[{pts[:,0].min():.1f},{pts[:,0].max():.1f}]')
print('OK')
EOF
```

---

## 3. 阶段 ② — simple-folder → NCore V4 zarr.itar

### 3.1 转换脚本

`simple_folder_to_ncore_v4.py`。关键点：

1. **subclass `FileBasedDataConverter`**：实现 `get_sequence_ids` / `from_config` / `convert_sequence`
2. **sequence interval**：`[min(ego_ts), max(ego_ts)+1)` 半闭区间，**动态 pose 必须严格覆盖**首尾
3. **PosesComponent**：
   - 每个 sensor 一条 `store_static_pose(sid, "rig", T_rig_sensor)`，**float32**（不是 float64！）
   - 一条 `store_dynamic_pose("rig", "world", ego_T, ego_ts)` 也 float32
   - **关键**: 加一条 `store_static_pose("world", "world_global", eye(4), dtype=float64)` —— NVIDIA dataset loader 必须的 frame，**这条必须 float64**，否则 USDZ 导出阶段会断言失败
4. **IntrinsicsComponent**：
   - `OpenCVPinholeCameraModelParameters` 包相机内参
   - `RowOffsetStructuredSpinningLidarModelParameters` 合成 Velodyne HDL-32E（32 行 × 1800 列 × 20Hz **CCW**，CW 方向会断言失败）
5. **MasksComponent + CuboidsComponent** 必须存在但可空：
   - register 一个 "main" instance
   - masks 给每个 camera 写空 `mask_names: []`
   - cuboids 写空 `cuboid_track_observations: []`
6. **CameraSensorComponent**：每帧存原始 jpg 字节 + `image_format="jpeg"`（**不是 "jpg"**，PIL 不认 "jpg"）
7. **LidarSensorComponent**：xyz → ray-bundle
   - `direction = xyz/norm`（float32, N×3）
   - `distance_m = norm`（float32, 1×N）
   - `intensity = raw_intensity / 255.0`（float32, 1×N, 归一到 [0,1]）
   - **`model_element` 不能为 None**：必须给每条 ray snap 到合成 lidar 网格的 `(row, col) uint16`
   - per-ray timestamp = frame end timestamp（nuScenes 无精细 timing）
8. **RadarSensorComponent**：同 lidar 但无 intensity

### 3.2 跑

```bash
.venv/bin/python3 simple_folder_to_ncore_v4.py \
  --root-dir ./out_simple \
  --output-dir ./out_v4
```

预期：

```
[scene-0061] interval=HalfClosedInterval(start=..., stop=...), cams=[6 个], lidars=['LIDAR_TOP'], radars=[5 个]
  CAM_FRONT_LEFT: stored 224 frames
  ... (各 sensor)
[scene-0061] finalized 1 store(s):
  out_v4/scene-0061.ncore4.zarr.itar
```

### 3.3 生成 SequenceMeta JSON（nre-ga 入口要它）

`.itar` 自己不够，nre-ga dataset 配置吃 `--config dataset.path=*.json`：

```bash
.venv/bin/python3 << 'EOF'
import hashlib, json
from pathlib import Path
from ncore.data.v4 import SequenceComponentGroupsReader

itar = Path("out_v4/scene-0061.ncore4.zarr.itar").resolve()
h = hashlib.md5()
with open(itar,'rb') as f:
    while c := f.read(1<<20): h.update(c)
md5 = h.hexdigest()

reader = SequenceComponentGroupsReader([itar])
grp, _ = next(iter(reader._component_stores.values()))
components = {"": {}}
for cb in grp.group_keys():
    for inst in grp[cb].group_keys():
        components[""][f"{cb}:{inst}"] = {
            "version": grp[cb][inst].attrs.get("component_version", "v1"),
            "generic_meta_data": grp[cb][inst].attrs.get("generic_meta_data", {}),
        }
seq_meta = {
    "sequence_id": grp.attrs["sequence_id"],
    "sequence_timestamp_interval_us": grp.attrs["sequence_timestamp_interval_us"],
    "generic_meta_data": grp.attrs["generic_meta_data"],
    "version": grp.attrs["version"],
    "component_stores": [{
        "path": itar.name,             # 相对 JSON 所在目录
        "md5": md5,
        "components": components,
    }],
}
Path("out_v4/scene-0061.json").write_text(json.dumps(seq_meta, indent=2))
print("wrote out_v4/scene-0061.json")
EOF
```

### 3.4 验证 round-trip

```bash
.venv/bin/python3 << 'EOF'
from ncore.data.v4 import SequenceLoaderV4, SequenceComponentGroupsReader
from pathlib import Path
import numpy as np

reader = SequenceComponentGroupsReader([Path("out_v4/scene-0061.json")])
loader = SequenceLoaderV4(reader,
    poses_component_group_name="main",
    intrinsics_component_group_name="main",
    masks_component_group_name=None,
    cuboids_component_group_name=None)

print(f"sequence_id: {loader.sequence_id}")
print(f"cameras: {loader.camera_ids}")
print(f"lidars: {loader.lidar_ids}")

cam = loader.get_camera_sensor("CAM_FRONT")
print(f"CAM_FRONT: {cam.frames_count} frames")
img = cam.get_frame_image(0)
print(f"  frame[0] image: {img.size}, mode={img.mode}")

lid = loader.get_lidar_sensor("LIDAR_TOP")
pc = lid.get_frame_point_cloud(0, motion_compensation=False, with_start_points=False)
print(f"LIDAR_TOP frame[0]: {pc.xyz_m_end.shape[0]} points")
print(">>> ROUND-TRIP OK <<<")
EOF
```

---

## 4. 阶段 ③ — V4 → USDZ via nre-ga

### 4.1 GPU 绕坑：用 `--runtime=nvidia` 不用 `--gpus`

如果机器有坏 GPU（`nvml error: gpu requires reset`），用 `--gpus all` 会让 nvidia-container-cli 探所有 GPU 直接挂掉。改用：

```bash
docker run --rm \
  -e NVIDIA_VISIBLE_DEVICES=0,2,3 \
  --runtime=nvidia \
  ...
```

`NVIDIA_VISIBLE_DEVICES` 在 nvidia-container 启动前就抠掉了坏 GPU。

### 4.2 一次性下载 AlexNet 权重（LPIPS loss 依赖）

nre-ga 训练用 LPIPS loss，启动时去 `download.pytorch.org` 下 AlexNet。如果代理 SSL 不行就先在 host 下：

```bash
mkdir -p /tmp/nre_torch_cache/hub/checkpoints
curl -sSL -o /tmp/nre_torch_cache/hub/checkpoints/alexnet-owt-7be5be79.pth \
  https://download.pytorch.org/models/alexnet-owt-7be5be79.pth
```

容器跑时 mount `/tmp/nre_torch_cache:/home/.cache/torch`。

### 4.3 跑训练（500 步 smoke test 版）

```bash
mkdir -p /tmp/nre_results

docker run --rm --shm-size=8g \
  -e NVIDIA_VISIBLE_DEVICES=0,2,3 --runtime=nvidia \
  -v /home/august/workspace/CoC-nuScenes/ncore_convert/out_v4:/data:ro \
  -v /tmp/nre_results:/results \
  -v /tmp/nre_torch_cache:/home/.cache/torch \
  nvcr.io/nvidia/nre/nre-ga:26.02 \
    --config-name=apps/AV/Waymo/3dgut_dynamic \
    logger=dummy \
    out_dir=/results \
    dataset.path=/data/scene-0061.json \
    'dataset.camera_ids=[CAM_FRONT,CAM_FRONT_LEFT,CAM_FRONT_RIGHT]' \
    'dataset.lidar_ids=[LIDAR_TOP]' \
    dataset.poses_component_group=main \
    dataset.intrinsics_component_group=main \
    dataset.masks_component_group=main \
    dataset.cuboids_component_group=main \
    dataset.aux_data=false \
    'dataset.camera_point_cloud_ignore_classes=[]' \
    'dataset.camera_point_cloud_dynamic_classes=[]' \
    trainer.max_epochs=1 \
    +trainer.limit_val_batches=0 \
    trainer.check_val_every_n_epoch=9999 \
    dataset.n_samples_per_epoch=500 \
    checkpoint.artifact.enabled=true \
    checkpoint.artifact.nrend.enabled=true \
    checkpoint.artifact.mesh.generic.enabled=true \
    'checkpoint.artifact.mesh.generic.formats=[ply,usd]'
```

### 4.4 关键 override 解释

| Override | 为什么 |
|---|---|
| `logger=dummy` | 关掉 wandb（不然需要 NGC wandb key） |
| `dataset.camera_ids=[CAM_FRONT,...]` | 选我们 V4 里有的相机 ID（不是 NVIDIA 内部的 camera_front_wide_120fov） |
| `dataset.poses_component_group=main` | 因为我们 writer 用 instance_name="main" 注册了 PosesComponent |
| `dataset.masks_component_group=main` | masks 写空占位但要可寻址 |
| `dataset.cuboids_component_group=main` | **CuboidsComponent 现在有真实数据**（4699 条 obs），动态模式需要它 |
| `--config-name=apps/AV/Waymo/3dgut_dynamic` | 切到动态模式，配合真实 cuboids 让动态前景（车/人）单独建模而不冻进 Gaussian |
| `dataset.aux_data=false` | 关掉语义分割 / 深度图 / egomask 要求（我们没这些数据） |
| ~~`dataset.valid_measurements_method=EGO`~~ | 已删除，用默认 `EGO_CUBOIDTRACKS`（cuboid tracks 真实数据可用了） |
| `dataset.camera_point_cloud_*=[]` | 关掉用 semantic class 过滤点云 |
| `+trainer.limit_val_batches=0` + `check_val_every_n_epoch=9999` | 关掉验证阶段（验证需要 aux_data） |
| `dataset.n_samples_per_epoch=500` | smoke test。**真正想看清晰**改成 `30000` |
| `checkpoint.artifact.*` | 开 USDZ + mesh PLY/USD 导出 |
| `--shm-size=8g` | docker 默认 /dev/shm 64MB 不够 dataloader worker |

### 4.5 产物

```
/tmp/nre_results/<RANDOM_RUN_ID>/
├── artifacts/
│   ├── 000500.usdz       (703 MB, 第 500 步)
│   └── last.usdz         (703 MB, 最终)
├── checkpoints/
│   └── last.ckpt         (1.1 GB)
└── config/
    └── parsed.yaml
```

USDZ 内部 `unzip -l last.usdz`：

```
default.usda                  # USD 入口
checkpoint.ckpt                # 模型权重
parsed_config.yaml             # 训练配置
data_info.json                 # 数据集元信息
metadata.yaml                  # ★ AlpaSim 扫描读这个：uuid / scene_id / version_string
datasource_summary.json
mesh.ply                       # ★ physics 服务用这个当地面碰撞 mesh
mesh.usd
rig_trajectories.json/usda     # ego 轨迹
sequence_tracks.json/usda
volume.nurec                   # ★ NRE 渲染用的 Gaussian 体积
volume.usda
```

---

## 5. 阶段 ④ — USDZ 注册进 AlpaSim

### 5.1 复制到 `local_usdz_dir`

```bash
USDZ_DIR=/home/august/workspace/CoC-nuScenes/ncore_convert/usdz_scenes
mkdir -p $USDZ_DIR
cp /tmp/nre_results/<RUN_ID>/artifacts/last.usdz $USDZ_DIR/scene-0061.usdz
```

### 5.1.1 ✨注入矢量地图（仿真闭环必备）

nre-ga 训练不知道 nuScenes 矢量地图存在，所以 USDZ 出厂时没有 `clipgt/`。AlpaSim
`route_generator_type=MAP` 需要这个目录才能做真路由决策。我们在 step ② 已经导出
`out_v4/<scene>_map_data/` MADS parquet，现在把它塞进 USDZ：

```bash
cd /home/august/workspace/CoC-nuScenes/ncore_convert

.venv/bin/python bundle_map_into_usdz.py \
  --usdz $USDZ_DIR/scene-0061.usdz \
  --map-data out_v4/scene-0061_map_data \
  --in-place
```

工具行为：
1. 读 USDZ 里的 `rig_trajectories.json` 拿 `world_to_nre` 平移（约 -405, -1129, 0 m）
2. 对 map_data parquet 里所有 polyline 应用同一平移（nuScenes 全局坐标 → nre 居中坐标）
3. 把翻译过的 parquet 写到 USDZ 内的 `clipgt/` 目录
4. `--in-place` 直接覆盖原 USDZ（默认会写到 `<usdz>.with_map.usdz` 旁路文件）

验证：

```bash
unzip -l $USDZ_DIR/scene-0061.usdz | grep clipgt
# 期望输出：
#  clipgt/clip.parquet
#  clipgt/lane.parquet
#  clipgt/association.parquet
#  clipgt/road_boundary.parquet
#  clipgt/traffic_sign.parquet
#  clipgt/wait_line.parquet
```

### 5.2 让 alpasim 自动扫描（生成 sim_scenes.csv / sim_suites.csv）

```bash
cd /home/august/workspace/alpasim
source setup_local_env.sh    # 第一次必须

uv run python -c "
from alpasim_wizard.scenes.sceneset import scan_local_usdz_directory
sim_scenes, sim_suites = scan_local_usdz_directory('$USDZ_DIR')
print(sim_scenes)
print(sim_suites)
"
```

预期输出：1 条 scene（来自 USDZ 内 `metadata.yaml`），1 条 suite "local"。

CSV 自动写入 `$USDZ_DIR/sim_scenes.csv` 和 `$USDZ_DIR/sim_suites.csv`：

```csv
uuid,scene_id,nre_version_string,path,last_modified,artifact_repository,hf_revision
07326352-...,scene-0061,26.2.158-2b8da993,/abs/path/scene-0061.usdz,2026-06-04 10:08:12,local,""
```

---

## 6. 阶段 ⑤ — 跑 AlpaSim 仿真

### 6.1 因为坏 GPU，必须 export `CUDA_VISIBLE_DEVICES`

否则 wizard 自己 import torch 时会 lazy init 全部 GPU 然后崩。

```bash
export CUDA_VISIBLE_DEVICES=0,2     # 我机器上 GPU 1, 3 坏
```

### 6.2 用 `run_method=NONE` 只生成 compose 不执行

我们需要手动 patch docker-compose 后再跑：

```bash
cd /home/august/workspace/alpasim
rm -rf /tmp/alpasim_run && mkdir -p /tmp/alpasim_run

uv run alpasim_wizard \
  deploy=local topology=1gpu driver=manual +cameras=1cam \
  +vehicle=custom \
  runtime.simulation_config.route_generator_type=MAP \
  runtime.simulation_config.cameras.0.logical_id=CAM_FRONT \
  'driver.inference.use_cameras=[CAM_FRONT]' \
  eval.scorers.image.camera_logical_id=CAM_FRONT \
  eval.video.camera_id_to_render=CAM_FRONT \
  wizard.run_method=NONE wizard.run_mode=BATCH \
  scenes.local_usdz_dir=$USDZ_DIR \
  'scenes.scene_ids=null' \
  wizard.log_dir=/tmp/alpasim_run \
  'services.sensorsim.gpus=[2]' 'services.driver.gpus=[2]' \
  'services.physics.gpus=[2]' 'services.trafficsim.gpus=[2]'
```

### 6.3 关键 override 清单

| Override | 为什么 |
|---|---|
| `driver=manual` | 不需要 GPU/模型/权重，最轻 |
| `+cameras=1cam` | 默认 driver 自带相机配置，append 我们的 |
| `+vehicle=custom` | 我们 USDZ 没带 `rig_bbox`（NRE 训练时不写），custom 给一组默认尺寸 |
| `runtime.simulation_config.route_generator_type=RECORDED` | 默认是 MAP，要矢量地图（我们没）；RECORDED 只用 ego 录制轨迹 |
| `runtime.simulation_config.cameras.0.logical_id=CAM_FRONT` | 让 sensorsim 发布 CAM_FRONT 流而不是默认 NVIDIA 名 |
| `driver.inference.use_cameras=[CAM_FRONT]` | 让 driver 订阅对的相机 |
| **`eval.scorers.image.camera_logical_id=CAM_FRONT`** | **不改这个，img_is_black 指标算不出，视频渲染挂** |
| **`eval.video.camera_id_to_render=CAM_FRONT`** | **同上** |
| `scenes.local_usdz_dir=...` | 走本地 USDZ 而不是 HuggingFace 下载 |
| `scenes.scene_ids=null` | 关掉默认的 `clipgt-01d503d4...` HF scene |
| `wizard.run_method=NONE` | 只生成 compose，不直接 up（我们要 patch） |
| `services.*.gpus=[2]` | 全部绑到主机 GPU 2（避开坏卡） |

### 6.4 Patch docker-compose（必须的两个修改）

```bash
/home/august/workspace/alpasim/.venv/bin/python << 'EOF'
import yaml, re
cfg = yaml.safe_load(open('/tmp/alpasim_run/docker-compose.yaml'))
for name, svc in cfg.get('services', {}).items():
    # Patch 1: deploy.resources → runtime: nvidia + NVIDIA_VISIBLE_DEVICES env
    # (避开坏 GPU 触发 nvml init)
    deploy = svc.get('deploy', {})
    if deploy and 'resources' in deploy:
        devs = deploy['resources'].get('reservations', {}).get('devices', [])
        ids = next((d.get('device_ids', ['0']) for d in devs if d.get('driver')=='nvidia'), None)
        if ids:
            svc['runtime'] = 'nvidia'
            env = svc.setdefault('environment', [])
            if isinstance(env, list):
                env = [e for e in env if not (isinstance(e, str) and e.startswith('NVIDIA_VISIBLE_DEVICES'))]
                env.append(f'NVIDIA_VISIBLE_DEVICES={",".join(ids)}')
                svc['environment'] = env
            else:
                env['NVIDIA_VISIBLE_DEVICES'] = ','.join(ids)
            del svc['deploy']
    # Patch 2: 从 physics 命令移除 --use-ground-mesh=true
    # (argparse type=bool bug; --use-ground-mesh=false 仍解析为 True；
    #  我们 USDZ 没有 mesh_ground.ply，让 physics 默认读 mesh.ply)
    cmd = svc.get('command')
    if isinstance(cmd, list):
        svc['command'] = [
            re.sub(r'\s*--use-ground-mesh=\S+', '', x) if isinstance(x, str) else x
            for x in cmd
        ]
yaml.safe_dump(cfg, open('/tmp/alpasim_run/docker-compose.yaml','w'),
               default_flow_style=False, sort_keys=False)
print("patched")
EOF
```

### 6.5 起仿真

```bash
cd /tmp/alpasim_run
nohup docker compose up --no-build > /tmp/alpasim_sim.log 2>&1 &
disown
```

后台等结束：

```bash
until grep -q "Alpasim finished\|jobs failed" /tmp/alpasim_sim.log; do sleep 5; done
echo "done"
grep -E "Session COMPLETED|Video saved|Aggregated metrics" /tmp/alpasim_sim.log | head -5
```

### 6.6 验证

成功的话日志里有：

```
runtime-0-1 | Session COMPLETED: ...scene=scene-0061 simulated 18.60 sim seconds in ...
runtime-0-1 | Video saved to /mnt/log_dir/rollouts/scene-0061/.../videos/
runtime-0-1 | Aggregated metrics: {collision_any: 0, progress: 0.35, ...}
runtime-0-1 | Alpasim finished.
```

---

## 7. 产物

```
/tmp/alpasim_run/
├── metrics_plot.png                              ← 一图速览所有指标
├── rollouts/scene-0061/<UUID>/
│   ├── _complete                                  ← 标记
│   ├── rollout.asl                                ← 11 MB 二进制完整轨迹
│   ├── metrics.parquet                            ← 21 列逐帧指标 polars 表
│   └── clipgt-scene-0061_0_<UUID>_CAM_FRONT_default.mp4   ← ★ 视频，900x1000 5fps
├── aggregate/videos/all/                          ← 视频 symlink
├── controller/alpasim_controller_<UUID>.csv       ← 72 KB 控制器逐帧 trace
├── telemetry/metrics.prom                         ← Prometheus 聚合指标
├── txt-logs/runtime_worker_0.log                  ← runtime 完整文本日志
├── docker-compose.yaml                            ← 这次跑的 compose（含 patch）
├── eval-config.yaml                               ← eval 实际配置
├── driver-config.yaml                             ← driver 实际配置
└── wizard-config.yaml                             ← wizard 主配置
```

### 7.1 视频里有什么

900×1000 matplotlib 复合图，3 块：

```
┌────────────┬────┐
│ BEV map    │ 表格 │
│ (轨迹/route)│ (指标)│
├────────────┴────┤
│  CAM_FRONT 渲染图像（nre-ga 用 USDZ 实时渲染）│
└─────────────────┘
```

**底部 panel 就是我们 scene-0061 的 3DGS 渲染**。500 步训练时画面糊得看不出，30000 步训练后才能识别街景。

---

## 8. 常见坑速查表

| 现象 | 原因 | 解决 |
|---|---|---|
| `nvml error: gpu requires reset` | 某张 GPU 坏 + 用了 `--gpus` | 用 `--runtime=nvidia` + `NVIDIA_VISIBLE_DEVICES=可用列表` |
| `MasksComponent group 'main' not found` | V4 里没 MasksComponent 实例 | 在 converter 加空占位 |
| `World-to-world_global poses are currently required` | 缺 world↔world_global 静态 pose | 加 `store_static_pose("world","world_global",eye(4,float64))` |
| `expected mat1 and mat2 to have the same dtype, but got double != float` | pose 是 float64 训练时撞 float32 ray | pose 改 float32（**world_global 那条除外**） |
| `Provided tensor ... is not of expected dtype torch.float64` | world_global pose 是 float32 但 USDZ 导出阶段要 float64 | 只把 world_global 那条改回 float64 |
| `api_key not configured (wandb)` | 默认 logger=wandb 但无 key | `logger=dummy` |
| `SSL CERTIFICATE_VERIFY_FAILED ... alexnet` | LPIPS 要 AlexNet 权重 + 代理 SSL 烂 | host 下载 + mount `/home/.cache/torch` |
| `Lidar sensor must provide model elements` | LidarSensorComponent 缺 model_element | snap 每条 ray 到合成网格 (row, col) uint16 |
| `lidar model parameters are mandatory` | LidarIntrinsics 缺 | 用 `RowOffsetStructuredSpinningLidarModelParameters` 合成 HDL-32E |
| `Column azimuth angles must be sorted in the spinning direction` | 自定义 lidar CW 方向 + 升序 azimuth | 改 `spinning_direction="ccw"` |
| `'NoneType' object has no attribute 'get_current_lane'` | route_generator_type=MAP 但 USDZ 无矢量地图 | `runtime.simulation_config.route_generator_type=RECORDED` |
| `No vehicle config provided/found` | USDZ 没带 rig_bbox（nre-ga 训练不写） | `+vehicle=custom` |
| `Camera 'camera_front_wide_120fov' is not defined for scene` | sensorsim 找不到那个相机 | `runtime.simulation_config.cameras.0.logical_id=CAM_FRONT` |
| `Requested cameras [...] are missing from the rollout spec` | driver 还在订阅 NVIDIA 默认相机名 | `driver.inference.use_cameras=[CAM_FRONT]` |
| `There is no item named 'mesh_ground.ply' in the archive` | USDZ 没含 ground mesh + physics 仍要它 | 移除 docker-compose 里 `--use-ground-mesh=true` flag |
| `ColumnNotFoundError: img_is_black` | eval image scorer 找不到目标相机的帧 → 没产 img_is_black 列 | `eval.scorers.image.camera_logical_id=CAM_FRONT` + `eval.video.camera_id_to_render=CAM_FRONT` |
| 视频生成但是糊得不认识 | 500 步训练远不够 | `dataset.n_samples_per_epoch=30000` |
| `Too few road points (0) to mesh`（mesh.ground 重训失败） | nuScenes lidar 数据上分割参数太严 | 放宽 `checkpoint.artifact.mesh.ground.ground_compat_max_distance=5.0` 等参数，或直接不开 ground mesh（用 mesh.ply） |

---

## 9. 关键脚本清单

| 文件 | 作用 |
|---|---|
| `CoC-nuScenes/ncore_convert/nuscenes_to_simple_folder.py` | nuScenes → simple-folder |
| `CoC-nuScenes/ncore_convert/simple_folder_to_ncore_v4.py` | simple-folder → V4 zarr.itar |
| 本文 §3.3 内联脚本 | 生成 SequenceMeta JSON |
| 本文 §6.4 内联脚本 | patch docker-compose |
| 本文 §6.2 alpasim_wizard 命令 | 生成 alpasim 配置 |

---

## 10. 扩展方向

### 10.1 训出能看清的 USDZ

把阶段 ③ 里 `dataset.n_samples_per_epoch=500` 改成 `30000`，按 4.6 it/s 估算约 1:48 小时。

### 10.2 换 driver

- `driver=vavam`：需要 `/home/august/workspace/alpasim/data/drivers/vavam/VAM_width_1024_pretrained_139k.pt`
- `driver=alpamayo1_5`：需要 HuggingFace gated 权重 `nvidia/Alpamayo-1.5-10B`

### 10.3 多 scene 批量

循环 nuscenes 10 个 mini scenes：

```bash
for SCENE in scene-0061 scene-0103 scene-0553 scene-0655 scene-0757 \
             scene-0796 scene-0916 scene-1077 scene-1094 scene-1100; do
  .venv/bin/python3 nuscenes_to_simple_folder.py --scene $SCENE \
    --nuscenes-dir ... --out ./out_simple --symlink-images
done

.venv/bin/python3 simple_folder_to_ncore_v4.py --root-dir ./out_simple --output-dir ./out_v4
# 每个 scene 生成 SequenceMeta JSON + 训练 + 注册（脚本化）
```

### 10.4 用真 lidar model

我们合成的 HDL-32E 参数粗糙。要更精确可以：

- 从 nuScenes devkit 读真实激光雷达 ring number 和 firing pattern
- 把 lidar 点 xyz 反推 ring 索引（而不是按 elevation snap）
- 写进 model_element 让 NRE 渲染更准

### 10.5 用真矢量地图

nuScenes 在 `maps/` 下有矢量地图 JSON / PNG。要让 AlpaSim 用 `MAP` route_generator：

- 把 nuScenes vector map 转成 NRE 期望的 XODR 格式
- 嵌入 USDZ（参考 NRE 训练时 `cuboids` 和 `vector_map` 的写入方式）
