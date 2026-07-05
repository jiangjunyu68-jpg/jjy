# nuScenes → USDZ 数据来源溯源

把一段 nuScenes 录制转成 NCore V4 / USDZ 时，最终送进 nre-ga 训练的数据**不全是 nuScenes 原物**——有些是真数据、有些是我们合成的、有些是空占位、有些直接跳过。本文一项一项列清楚：每个字段是哪里来的、为什么这么处理、会对结果有什么影响。

配合阅读 [`nuscenes_to_alpasim_full_pipeline_zh.md`](nuscenes_to_alpasim_full_pipeline_zh.md)（流程层面）。

---

## 速览：4 个来源类别

| 类别 | 含义 | 数量 |
|---|---|---|
| **A. nuScenes 直供** | 真数据原样搬运（顶多换格式） | 11 项 |
| **B. 我们合成** | nuScenes 没提供，按物理常识猜默认值 | 6 项 |
| **C. 空占位** | NRE 接口必填但内容写空，仅为 schema 合规 | 1 项 |
| **D. 跳过 / 禁用** | 配置 override 让训练/仿真不要这部分 | 8 项 |

> 变更日志（2026-06-06）：
> - **3D bbox** 从 C 升到 A —— `simple_folder_to_ncore_v4.py` 现在把 `sample_annotation.json` 真实写入 NRE `CuboidsComponent`（scene-0061 实测 4699 条观测 / 227 条 track）
> - **矢量地图** 从 D 升到 A —— 新增 `simple_folder_to_map_data.py` 把 nuScenes `maps/expansion/*.json` 转成 MADS parquet（`clipgt/` 路径，alpasim `VectorMap` 直接读得懂），由 `bundle_map_into_usdz.py` 注入 USDZ

---

## A. nuScenes 直供（真数据原样）

| 项 | 来自 nuScenes 哪里 | 体量 / 处理 |
|---|---|---|
| **6 相机图像** | `samples/CAM_*/*.jpg` + `sweeps/CAM_*/*.jpg`（路径来自 `sample_data.filename`） | 1600×900，每相机 ~220 帧；symlink 不重压缩 |
| **LIDAR_TOP 点云** | `samples/LIDAR_TOP/*.pcd.bin` | 原 5 float32/点 `[x,y,z,intensity,ring]`，丢 ring 列保留 4 列 |
| **5 个 RADAR 点云** | `samples/RADAR_*/*.pcd`（二进制 PCD） | 原 18 字段 → 抽 6 列 `[x,y,z,vx_comp,vy_comp,rcs]` |
| **ego 位姿轨迹** | `ego_pose.json` 中被 sample_data 引用的全部记录 | 2963 条 T_world_rig，wxyz 四元数 + translation → 4×4 矩阵 |
| **传感器外参** T_rig_sensor | `calibrated_sensor.json` 每 channel 一条 | 12 个静态变换矩阵 |
| **相机内参** fx/fy/cx/cy | `calibrated_sensor.camera_intrinsic` 3×3 | 6 相机原值 |
| **图像分辨率** | `sample_data.width/height` 首帧 | 1600×900 |
| **时间戳** | `sample_data.timestamp` (microseconds) | 所有 sensor 帧 + ego 轨迹一共 2963 时刻 |
| **scene 元信息** | `scene.json` (token / description / nbr_samples / first_sample_token) | 写进 meta.json，注入 USDZ.metadata.yaml |
| **3D bbox 标注** | `sample_annotation.json` + `instance.json` + `category.json` | 每 keyframe 全部物体 → NRE `CuboidTrackObservation`（reference_frame=`world`）。nuScenes size [w,l,h] 转 NRE dim [l,w,h]，quat wxyz 转 XYZ Euler |
| **矢量地图** | `log.json` 定 scene 所属城市 → `maps/expansion/<location>.json` 的 `lane`/`arcline_path_3`/`lane_divider`/`road_divider`/`connectivity` | 中心线 (arcline_path_3) + 默认 3.5m 车道宽 → MADS `lane.parquet` + 邻接关系 `association.parquet`；road_divider polyline → `road_boundary.parquet` |

---

## B. 我们合成的（凭物理常识猜默认值）

| 项 | 怎么造的 | 为什么必须造 | 影响 |
|---|---|---|---|
| **Velodyne HDL-32E lidar 几何模型** (`RowOffsetStructuredSpinningLidarModelParameters`) | • n_rows=32, n_columns=1800<br>• row_elevations: +10.67° → -30.67°（真 HDL-32E 规格）<br>• column_azimuths: 0→2π 均匀<br>• row_azimuth_offsets: **全 0**（真实硬件有微小偏移，我们没有这数据）<br>• spinning_frequency_hz=20.0（真 nuScenes 频率）<br>• spinning_direction="ccw"（CW 方向会触发 writer 断言失败） | NVIDIA dataset loader 强制要求结构化 lidar 模型，否则 `lidar model parameters are mandatory` | 真 ray 几何粗略对，但不精确；3DGUT 训练里其实只用 ray-bundle 数据（direction+distance），不用此模型，因此对最终视觉无明显影响 |
| **per-ray `model_element`** uint16 (row, col) | 每条真 lidar ray 按 `elev=asin(dz)` / `azim=atan2(dy,dx)` 反算 → snap 到上述 32×1800 网格 | dataset 校验 "Lidar sensor must provide model elements" | 多条真 ray 可能 snap 到同一格子（碰撞，丢失精确度），但下游训练不用此索引 |
| **`world → world_global` 静态 pose** | 单位矩阵 4×4 (**float64**，与其他 pose 不同) | NRE dataset loader 要算 "scene extent"，没此条 → `World-to-world_global poses are currently required` | 因为我们 world 就是世界全局，identity 是**正确语义**；float64 是 USDZ artifact 导出阶段的硬要求 |
| **相机畸变系数** | 6 相机的 radial_coeffs(6×0), tangential_coeffs(2×0), thin_prism_coeffs(4×0) 全 0 | `OpenCVPinholeCameraModelParameters` 字段必填 | **nuScenes 数据集相机预先做过校正**，0 畸变恰恰是正确选择 |
| **相机 shutter_type** | `ShutterType.GLOBAL` | `CameraModelParameters` 必填 | nuScenes 真实是 rolling shutter，但 timing 不暴露；按 global 近似无副作用 |
| **车体 AABB 尺寸** (alpasim `+vehicle=custom`) | 5.393 × 2.109 × 1.503 m（一个标准 SUV） | USDZ 不含 `rig_bbox`（nre-ga 训练时不写）；alpasim 仿真需要碰撞检测 | nuScenes 真车（Renault Zoe Electric）尺寸约 4.08×1.73×1.56，我们的偏大 → 碰撞检测会更"敏感" |

---

## C. 空占位（注册了 component 但内容为空）

| 项 | 为什么注册 | 怎么写空 | 真实数据是否存在 |
|---|---|---|---|
| **MasksComponent** "main" | `SequenceLoaderV4` 强制查找此 component group，缺则 `MasksComponent group 'main' not found` | 每个 camera 写 `mask_names: []` | nuScenes 不带 camera mask |

> ~~CuboidsComponent~~ 已从此列表移除：见 A 节"3D bbox 标注"，实测 scene-0061 写入 4699 条真实 track 观测。

---

## D. 跳过 / 禁用（配置 override 让训练/仿真不要这部分）

### D.1 NRE 训练阶段

| 项 | override | nuScenes 有数据吗？ |
|---|---|---|
| **语义分割** (semantic_segmentation per camera) | `dataset.aux_data=false` | nuScenes-lidarseg 是付费扩展包，mini 没有 |
| **深度图** (depth per camera) | `dataset.aux_data=false` | 没有；得用 lidar 反推 |
| **ego car 自身遮罩** (egomask) | `dataset.aux_data=false` | 没有 |
| ~~基于 cuboid track 的有效像素判定~~ | 改回默认 `EGO_CUBOIDTRACKS`（CuboidsComponent 已写真实数据） | 有，已转 |
| **`camera_point_cloud_ignore_classes`** (egocar/sky) | 改成 `[]` | 这是语义类别过滤，没 semseg 用不了 |
| **预训练 GSLRM 权重** | 选 `apps/AV/Waymo/3dgut_static`（per-scene 从零训练）而不是 `nrm/apps/celsius_*`（需要 init weights） | N/A，是模型 checkpoint |
| **wandb 日志** | `logger=dummy` | N/A，是基础设施 |

### D.2 AlpaSim 仿真阶段

| 项 | override | nuScenes 有数据吗？ |
|---|---|---|
| ~~矢量地图~~ | 已实现：经 `simple_folder_to_map_data.py` 转 MADS parquet，由 `bundle_map_into_usdz.py` 注入 USDZ；alpasim `artifact.map` 走 `clipgt/` 加载路径 | **是**，nuScenes `maps/expansion/<location>.json` 提供 lane / arcline / divider / connectivity |
| **ground mesh** | `mesh.ground.enabled=true` 重训失败（"Too few road points to mesh"），改在 docker-compose 移除 `--use-ground-mesh=true` flag → physics 退到通用 `mesh.ply` | N/A，是重建产物不是输入 |

---

## E. 质量影响分析（按影响大小排）

| 影响等级 | 缺失项 | 后果 |
|---|---|---|
| **🔴 严重** | 没语义分割 | 训练把**天空、自身车体、动态物体全当静态 Gaussian** → 渲染时远处天空鬼影，自身车前盖"凝固"在场景里 |
| ~~🔴 严重~~ → **✅ 已解决** | ~~没 3D bbox 标注~~ | CuboidsComponent 现在写真实 nuScenes `sample_annotation`（scene-0061: 4699 obs / 227 tracks），可启用 `_base_3dgut_dynamic` 训练动态前景 |
| ~~🟡 中等~~ → **✅ 已解决** | ~~没真实矢量地图~~ | nuScenes `maps/expansion/<location>.json` → MADS parquet 注入 USDZ `clipgt/`，AlpaSim `route_generator_type=MAP` 可直接闭环；车道几何精度受 nuScenes 自带 arcline 精度限制 |
| **🟢 轻微** | 合成 HDL-32E 参数不精确 | ray 几何小偏差，但训练里不用此模型，3DGUT 只用 ray-bundle 数据本身 |
| **🟢 轻微** | 空 Masks 占位 | 0 影响，只是接口层面满足 schema |
| **🟢 轻微** | 车体尺寸偏大 5.4 vs 真 4.1 | 物理碰撞检测半径稍大，`collision_*` metric 会更"敏感" |
| **🟢 轻微** | 相机畸变=0、shutter=GLOBAL | 对 nuScenes 这个数据集恰好是正确的（已校正 + 不模拟 rolling shutter timing） |

---

## F. 升级路线（按 ROI 排）

### F.1 ⭐⭐⭐ 高 ROI（✅ 已完成）

**(1) `nuScenes maps/expansion/*.json` → MADS parquet（不是 XODR）**

> ✅ 已实现（2026-06-06）。详见 `ncore_convert/simple_folder_to_map_data.py` 与 `bundle_map_into_usdz.py`。

- 选择 MADS parquet 而不是 OpenDRIVE：alpasim `artifact.map` loader 实际优先尝试 `clipgt/` / `map_data/` 目录里的 trajdata MADS parquet 格式（`lane.parquet` + `association.parquet` + `road_boundary.parquet` + `clip.parquet`），仅在缺失时才 fallback 到 `map.xodr`。MADS 仅用 polyline，省去 OpenDRIVE 参数化曲线拟合
- nuScenes `arcline_path_3` 给出 lane 中心线采样点 → 默认 3.5m 车道宽离散为左右 rail
- `connectivity` 字段填 `PREVIOUS_LANE`/`NEXT_LANE` 关联
- `road_divider.line_token` polyline 进 `road_boundary.parquet`
- 经 `bundle_map_into_usdz.py` 注入 USDZ：读 `world_to_nre` 平移后写到 `clipgt/`
- 收益：alpasim `route_generator_type=MAP` 真闭环

**(2) `nuScenes sample_annotation.json` → CuboidsComponent**

> ✅ 已实现（2026-06-06）。详见 `simple_folder_to_ncore_v4.py:_nuscenes_cuboids_to_observations`。

- 转换：nuScenes size [w,l,h] → NRE BBox3.dim [l,w,h]（顺序换）；quat wxyz → XYZ Euler；参考系 = `world`
- `source=LabelSource.GT_ANNOTATION`，`source_version="nuscenes-v1.0"`
- 训练时 config 切到 `apps/AV/Waymo/3dgut_dynamic`，且不再需要 `dataset.valid_measurements_method=EGO`

### F.2 ⭐⭐ 中 ROI

**(3) 用 nuScenes-lidarseg 扩展包做 semantic seg**

- 付费数据，但 mini 版有简化标注
- 给每帧 lidar 点云挂 23 类语义标签
- 让 nre-ga 区分天空 / 车体 / 道路 / 行人 → 鬼影 + 自身车冻结问题解决

**(4) 真车体 AABB**

- 改 `+vehicle=custom` 的 `aabb_x_m=4.08 / aabb_y_m=1.73 / aabb_z_m=1.56`
- 收益小，仅影响碰撞 metric 灵敏度

### F.3 ⭐ 低 ROI

**(5) 真实 HDL-32E firing pattern**

- 从 Velodyne 手册抄 row_azimuth_offsets（每行约 0.1° 微偏移）
- 让 model_element 准确
- 3DGUT 训练用不上，仅对 ray-based sensor sim 有价值

**(6) 真相机 timing（rolling shutter）**

- nuScenes 不公开 per-row exposure timing
- 影响仅在高速运动场景才显现

---

## G. 一图概括

```
                                    nuScenes
                                       │
            ┌──────────────────────────┼──────────────────────────┐
            ▼                          ▼                          ▼
       ✅ 直供 (A)                  ❌ 没有                     ❌ 有但没转
   ────────────────                                            ────────────
   • 6 相机 jpg                                                • lidarseg (扩展包) ⭐⭐
   • lidar 点云
   • 5 雷达点云
   • ego 轨迹             ┌──────── ❓ 怎么办 ─────────┐
   • 相机内参 + 外参        ▼                            ▼
   • 时间戳            ✋ 合成 (B)                  📦 空占位 (C)
   • scene 元信息       ──────────                  ──────────────
   • 3D bbox ✨NEW      • HDL-32E 几何参             • MasksComponent
   • 矢量地图 ✨NEW      • per-ray (row,col)
                       • world_global pose
                       • 0 畸变 / global shutter
                       • 车体 5.4×2.1×1.5m
                                       │
                                       ▼
                              ❌ 阶段性不要 (D)
                            ──────────────────
                            训练侧:
                            • semseg / depth / egomask
                            • 预训练 GSLRM 权重
                            • wandb 日志
                            仿真侧:
                            • ground mesh
```

---

## H. 检查清单

复现时按这个清单核对你处理了每个数据来源：

- [ ] nuScenes 路径正确（`v1.0-mini/{samples,sweeps,maps/expansion,v1.0-mini/*.json}`）
- [ ] 6 相机 jpg 路径可读
- [ ] lidar `.pcd.bin` 解析得到正确点数
- [ ] radar `.pcd` 头解析得到正确字段
- [ ] ego_pose wxyz → scipy xyzw 顺序正确（混淆这个旋转会完全错）
- [ ] 时间戳保留微秒原值（不要除 1e6）
- [ ] HDL-32E lidar model: ccw 方向（不是 cw）
- [ ] world_global pose: float64（其他 pose: float32）
- [ ] Masks 注册 "main" 空实例；Cuboids 注册 "main" 并写真实 observations
- [ ] cuboids size [w,l,h] → dim [l,w,h] 顺序换；quat wxyz → XYZ Euler
- [ ] aux_data / camera_point_cloud_ignore_classes 都 disable
- [ ] valid_measurements_method 用默认 `EGO_CUBOIDTRACKS`（cuboids 已真实写入）
- [ ] vector_map.json 由 simple-folder 导出 → MADS parquet 落 `out_v4/<scene>_map_data/`
- [ ] `bundle_map_into_usdz.py` 在打 USDZ 后调用，注入 `clipgt/` 目录（应用 `world_to_nre` 平移）
- [ ] route_generator_type=MAP（已有真实地图后）
- [ ] use-ground-mesh flag 从 physics 命令移除
