# USDZ 内部文件逐项解读

> 适用版本：NCore V4 / nre-ga 26.x。以 `scene-0061.usdz`（nuScenes 派生）和 `5c4e7d14-*.usdz`（NVIDIA 原版）为参考。
>
> 配合阅读：[`nuscenes_to_usdz_data_provenance_zh.md`](nuscenes_to_usdz_data_provenance_zh.md)（字段来源）、[`nuscenes_to_alpasim_full_pipeline_zh.md`](nuscenes_to_alpasim_full_pipeline_zh.md)（转换流程）。

USDZ 是一个 **zip 包**，不是苹果 AR 格式。nre-ga 训练结束后把所有产物打包进去，AlpaSim 仿真时直接从中读取。

---

## 一、nuScenes 派生 USDZ 文件清单

```
scene-0061.usdz（14 个文件，~467 MB）
├── default.usda            1 KB
├── checkpoint.ckpt       233 MB
├── parsed_config.yaml    190 KB
├── data_info.json          3 KB
├── metadata.yaml           0.4 KB
├── datasource_summary.json 4.8 MB
├── mesh.ply               80 MB
├── mesh.usd               49 MB
├── rig_trajectories.json   4.3 MB
├── rig_trajectories.usda   836 KB
├── sequence_tracks.json    311 B
├── sequence_tracks.usda    236 B
├── volume.nurec          117 MB
└── volume.usda             2.5 KB
```

注入地图后额外增加：
```
clipgt/
├── lane.parquet          452 KB
├── association.parquet    33 KB
├── road_boundary.parquet   7 KB
├── traffic_sign.parquet    3.5 KB
├── wait_line.parquet       3 KB
└── clip.parquet            1.2 KB
```

NVIDIA 原版 USDZ 额外含有：`mesh_ground.ply`、`mesh_ground.usd`、`pose_record.json`、`dome_light.usda`、`map.xodr`（共 19 个文件）。

---

## 二、每个文件详解

### `default.usda` — 场景图根节点

USD 格式文本，整个场景的入口文件。内容是一个 `World` Xform，用 `prepend references` 把其余三个 `.usda` 拼在一起：

```usda
def Xform "World" {
    over "rig_trajectories" ( prepend references = @rig_trajectories.usda@ ) {}
    over "sequence_tracks"  ( prepend references = @sequence_tracks.usda@  ) {}
    over "volume"           ( prepend references = @volume.usda@           ) {}
}
```

同时记录：
- `absoluteTimeOffsetMicroSec`：场景起始绝对时间戳（微秒）
- `endTimeCode`：时间轴终点（浮点帧数，对应场景时长约 19 s）
- RTX 渲染参数（光追模式、色调映射、折射开关等）

---

### `volume.nurec` — 3DGS 神经渲染体积（最大、最核心）

NuREC 专有格式，本质是训练好的 **3D Gaussian Splatting** 模型参数：

- 每个 Gaussian 的位置、协方差椭球、不透明度
- 球谐系数（颜色随视角变化）
- density 通道 + emissive color 通道

渲染时 nre-ga / OmniVerse NuREC 插件读取它，按相机位姿光栅化生成合成图像。**这是仿真视觉保真度的核心**。

---

### `volume.usda` — volume 的 USD 封装

把 `volume.nurec` 包装为 USD `Volume` prim，关键字段：

| 字段 | 含义 |
|------|------|
| `omni:nurec:offset` | 坐标系平移（nuScenes ENU → NRE 本地坐标），值约 `(-405.38, -1128.90, 0)` |
| `density_field` | 指向 `volume.nurec` 的密度通道（float） |
| `emissive_color_field` | 指向 `volume.nurec` 的颜色通道（float3） |
| `proxy = </World/mesh/mesh>` | 渲染降级时用 `mesh.usd` 代替体积显示 |

---

### `checkpoint.ckpt` — nre-ga 训练检查点

PyTorch checkpoint，保存：
- 3DGS 模型权重（与 `volume.nurec` 内容重叠，但包含额外优化器状态）
- 训练步数、PSNR 等指标
- 用于断点续训；`volume.nurec` 是从这里导出的推理专用格式

---

### `mesh.ply` — 场景静态几何网格（PLY）

从 3DGS 点云重建的静态场景三角网格，保存顶点坐标、法线、颜色。

**用途**：AlpaSim physics 模块用它做 ego 车辆的地形约束（防止车轮穿地）。NVIDIA 原版 USDZ 还有单独的 `mesh_ground.ply`（地面专用网格，用于 `--use-ground-mesh` 模式）。

---

### `mesh.usd` — 同一网格的 USD 格式

`mesh.ply` 的 USD 版本，供 OmniVerse 可视化及 `volume.usda` 的 proxy 引用。二者内容相同，格式不同。

---

### `rig_trajectories.usda` — ego 位姿序列（USD 时间采样）

每一帧记录一个 `matrix4d xformOp:transform.timeSamples` 条目：

```
key = 时间码（浮点帧）
value = 4×4 变换矩阵（旋转 + 平移，世界坐标系）
```

scene-0061 共约 460 个时刻，覆盖 19 s 录制。nre-ga 渲染时按时间插值这里的矩阵来定位 ego rig。

---

### `rig_trajectories.json` — ego 位姿序列（JSON）

`rig_trajectories.usda` 的 JSON 镜像，供 AlpaSim runtime 和 Python 脚本读取。每条记录含：
- 时间戳（微秒）
- 4×4 变换矩阵（float32）

---

### `sequence_tracks.usda` — 动态物体轨迹（USD）

存储场景内动态物体（车辆、行人）随时间运动的 3D bbox 轨迹，结构为 `bounding_boxes` Xform 下的 per-track prim。

**nuScenes 派生版当前为空**：只有空 `bounding_boxes` 节点。真实 bbox 数据存在外部 zarr store 的 `CuboidsComponent`，不在 USDZ 内。

---

### `sequence_tracks.json` — 动态物体轨迹（JSON）

`sequence_tracks.usda` 的 JSON 镜像，字段：

```json
{
  "tracks_id": [],
  "tracks_poses": [],
  "tracks_timestamps_us": [],
  "tracks_label_class": [],
  "tracks_flags": [],
  "cuboids_dims": []
}
```

nuScenes 派生版全为空数组（同上原因）。

---

### `data_info.json` — NCore 组件目录

声明外部 zarr store 文件（`*.ncore4.zarr.itar`）的 MD5 和组件列表。**USDZ 本身不含传感器原始数据**（图像、点云），这些都在外部 zarr 里，`data_info.json` 是索引指针。

包含的组件：

| 组件 key | 内容 |
|----------|------|
| `cameras:CAM_FRONT` 等 | 6 路相机图像帧 |
| `lidars:LIDAR_TOP` | LiDAR 点云 |
| `radars:RADAR_*` | 5 路毫米波雷达点云 |
| `cuboids:main` | 3D bbox 标注（scene-0061: 4699 obs / 227 tracks） |
| `intrinsics:main` | 相机内参（fx/fy/cx/cy）+ 传感器外参 |
| `masks:main` | 相机遮罩（nuScenes 版为空占位） |
| `poses:main` | ego 位姿序列 |

---

### `metadata.yaml` — 训练元信息

```yaml
scene_id: scene-0061
sensors:
  camera_ids: [CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT]
  lidar_ids: [LIDAR_TOP]
time_range:
  start: 1532402927604844   # 微秒时间戳
  end:   1532402946826797
training_date: '2026-06-06'
uuid: 57d16ad0-f740-4e59-9e6f-b1b1b8d2877d
version_string: 26.2.158-2b8da993
```

AlpaSim 启动仿真时读这里来校验 `scene_id` 和传感器列表。

---

### `parsed_config.yaml` — nre-ga 完整训练配置快照

训练时 Hydra 解析后的全量配置，记录所有超参：
- checkpoint 策略、监控指标
- mesh 导出参数（格式、平滑、地面网格开关）
- 相机 ID 列表、NuREC 渲染器设置
- difix 模型 URL（训练后处理）
- logger、seed 等

用于复现训练或追溯数据来源。

---

### `datasource_summary.json` — 数据统计摘要

8 个顶层 key：

| Key | 含义 |
|-----|------|
| `n_frames_per_camera` | 每路相机的帧数统计 |
| `n_frames_per_lidar` | 每路 LiDAR 的帧数统计 |
| `sequence_tracks_all` | 场景内所有物体轨迹统计 |
| `sequence_tracks_dynamic` | 动态物体轨迹统计 |
| `rig_trajectories` | ego 位姿列表 |
| `xform_matrices` | 传感器变换矩阵集合 |
| `aabb_blb` | 场景 AABB 包围盒底-左-后角点 |
| `aabb_trf` | 场景 AABB 包围盒顶-右-前角点 |

---

## 三、注入地图后的 `clipgt/` 目录

由 `bundle_map_into_usdz.py` 在打完基础 USDZ 后注入，来源为 nuScenes `maps/expansion/<location>.json`。AlpaSim 的 `artifact.map` loader 优先读此目录（MADS parquet 格式），有了它才能启用 `route_generator_type=MAP`。

| 文件 | 内容 | 来源 |
|------|------|------|
| `lane.parquet` | 车道中心线 + 左右边轨（采样点序列），默认 3.5 m 车道宽 | nuScenes `arcline_path_3` |
| `association.parquet` | 车道邻接关系（`PREVIOUS_LANE` / `NEXT_LANE`） | nuScenes `connectivity` |
| `road_boundary.parquet` | 道路边界 polyline | nuScenes `road_divider` |
| `traffic_sign.parquet` | 交通标志（nuScenes 无此数据，最小 schema 占位） | — |
| `wait_line.parquet` | 停车线（同上，占位） | — |
| `clip.parquet` | 场景空间范围，供 map loader 裁剪用 | 由转换脚本生成 |

所有坐标已应用 `world_to_nre` 平移，与 `volume.usda` 的 `omni:nurec:offset` 对齐。

---

## 四、NVIDIA 原版 USDZ 额外文件

| 文件 | 含义 |
|------|------|
| `mesh_ground.ply` / `mesh_ground.usd` | 地面专用网格，比 `mesh.ply` 更精确，启用 `--use-ground-mesh` 时使用 |
| `pose_record.json` | 更详细的传感器位姿记录（含每路相机的逐帧位姿） |
| `dome_light.usda` | 环境光 DomeLight 定义，用于 OmniVerse 渲染时的环境照明 |
| `map.xodr` | OpenDRIVE 格式矢量地图（fallback，AlpaSim 优先读 `clipgt/` parquet） |

nuScenes 派生版缺 `mesh_ground`（"Too few road points to mesh" 报错）、`dome_light`（渲染用，暂不影响功能）、`pose_record`（已由 `rig_trajectories` 覆盖）。

---

## 五、文件依赖关系

```
default.usda
├── rig_trajectories.usda   ← ego 位姿（渲染定位相机）
├── sequence_tracks.usda    ← 动态物体轨迹（当前为空）
└── volume.usda
    ├── volume.nurec         ← 3DGS 神经渲染核心
    └── mesh.usd (proxy)    ← 降级/物理用网格

data_info.json              ← 指向外部 zarr（传感器原始数据）
checkpoint.ckpt             ← 续训用，volume.nurec 的来源
metadata.yaml               ← AlpaSim 启动校验
clipgt/*.parquet            ← 地图（注入后才有）
```
