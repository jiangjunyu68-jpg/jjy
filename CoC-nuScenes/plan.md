# nuScenes Loader 设计方案

目标：写一个 nuScenes loader，输出与 PAI loader（`load_physical_aiavdataset()`）完全一致的字典格式，
使下游 SFT 流程（`PAIDataset` → `QwenProcessor` → collation → training）零修改即可使用。

---

## 1. PAI loader 输出格式（目标）

每个 sample 返回 dict，字段如下：

| 字段 | Shape | 类型 | 说明 |
|------|-------|------|------|
| `image_frames` | `(N_cam, num_frames, 3, H, W)` | uint8 tensor | 相机图像 |
| `camera_indices` | `(N_cam,)` | int64 tensor | 相机 ID（0-6） |
| `ego_history_xyz` | `(1, 1, 16, 3)` | float32 | 历史轨迹位置（ego@t0 坐标系） |
| `ego_history_rot` | `(1, 1, 16, 3, 3)` | float32 | 历史轨迹旋转矩阵 |
| `ego_future_xyz` | `(1, 1, 64, 3)` | float32 | 未来轨迹位置 |
| `ego_future_rot` | `(1, 1, 64, 3, 3)` | float32 | 未来轨迹旋转矩阵 |
| `relative_timestamps` | `(N_cam, num_frames)` | float32 | 相对时间戳（秒） |
| `absolute_timestamps` | `(N_cam, num_frames)` | int64 | 绝对时间戳（微秒） |
| `t0_us` | scalar | int64 | 关键帧时间戳 |
| `clip_id` | str | - | 片段标识 |

PAI 默认使用 4 个相机（camera_indices=[0,1,2,6]），`num_frames=4`，10Hz 采样。

---

## 2. nuScenes 数据现状

### 可用资源

- **10 个 scene**，每个 ~40 个 keyframe（2Hz，0.5s 间隔），共 404 个 sample
- **6 个相机**：CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT
- **ego_pose**：每帧一个位姿（translation + quaternion），全局坐标系
- **calibrated_sensor**：每个相机有 camera_intrinsic（3×3）和 extrinsic（translation + rotation quaternion）
- **sweeps**：非关键帧的密集采样数据（12Hz 相机 + LiDAR + radar），共 11584 条

### 关键差异

| 维度 | PAI | nuScenes |
|------|-----|----------|
| 相机数 | 7（0-6） | 6 |
| 时间分辨率 | 10Hz 连续 | 2Hz keyframe + 12Hz sweep |
| 坐标系 | ego@t0 为原点 | 全局坐标（需转换） |
| egomotion | 连续插值 API | 离散 ego_pose JSON（需插值） |
| 图像格式 | mp4 视频 | 单帧 .jpg |

---

## 3. 相机映射策略

### 方案 A：4 相机子集（推荐起步）

将 nuScenes 的 4 个前向/侧向相机映射到 PAI 的 0/1/2/6 槽位：

| nuScenes 相机 | PAI camera_index | PAI camera_name |
|---------------|------------------|-----------------|
| CAM_FRONT_LEFT | 0 | camera_cross_left_120fov |
| CAM_FRONT | 1 | camera_front_wide_120fov |
| CAM_FRONT_RIGHT | 2 | camera_cross_right_120fov |
| _(无对应)_ | 3 | camera_rear_left_70fov |
| _(无对应)_ | 4 | camera_rear_tele_30fov |
| _(无对应)_ | 5 | camera_rear_right_70fov |
| _(无对应)_ | 6 | camera_front_tele_30fov |

问题：只有 3 个相机有数据，PAI 默认 4 个。方案：
- **方案 A1**：只用 [0, 1, 2] 三个相机，修改 processor 的 `components_order` 配置
- **方案 A2**：用 CAM_BACK 填充 slot 6（front_tele）

### 方案 B：6 相机全用

自定义 camera_index 映射，但需要修改 processor 以处理不同的相机数量和 embedding 位置。

**推荐：方案 A1**，只用 3 个前向相机。后续按需扩展。

---

## 4. 时间对齐策略

### 关键帧方案（推荐起步）

PAI 的 `t0_us = 5_100_000` 表示 keyframe 时刻（clip 开始后 5.1s）。nuScenes 的 sample 就是 keyframe。

- **t0** = nuScenes sample 的 timestamp
- **图像**：对每个相机，取 t0 时刻 ±若干 sweep 帧（类似 PAI 的 `[t0-0.3s, t0-0.2s, t0-0.1s, t0]`）
  - nuScenes keyframe 恰好在 t0，最近的 sweep 在 ~±0.083s
  - 取最近的 4 个 sweep 时间戳（含 keyframe）
- **轨迹**：对 t0 ± 历史/未来时间点，线性插值 ego_pose

### Sweep 密集采样方案（进阶）

从 12Hz sweep 中选取最接近目标 10Hz 时间点的帧，实现更连续的轨迹。

**推荐：关键帧方案**，简单可靠，与 PAI 的 `use_default_keyframe=True` 模式一致。

---

## 5. ego_pose 插值

nuScenes ego_pose 是 2Hz（keyframe）或 12Hz（sweep），需要插值到任意时间点：

```python
def interpolate_ego_pose(ego_poses, t_query_us):
    """
    ego_poses: list of {timestamp, translation[x,y,z], rotation[qw,qx,qy,qz]}
    t_query_us: query timestamp in microseconds

    返回: interpolated translation (3,) 和 rotation quaternion (4,)
    """
    # 找到左右两个最近的 pose
    # translation: 线性插值
    # rotation: slerp 插值 (scipy.spatial.transform.Slerp)
```

PAI 的坐标变换逻辑（从 `load_physical_aiavdataset.py` 复用）：

```python
# 以 t0 位姿为原点
t0_xyz = ego_at_t0.translation
t0_rot = Rotation.from_quat(ego_at_t0.rotation)

# 任意时刻的轨迹点变换到 ego@t0 坐标系
xyz_local = t0_rot_inv @ (xyz_world - t0_xyz)
rot_local = t0_rot_inv @ rot_world  # 相对旋转矩阵
```

---

## 6. 文件结构

```
CoC-nuScenes/
├── data/
│   ├── nuscenes_loader.py           # 核心 loader（输出 PAI 格式）
│   └── nuscenes_dataset.py          # Dataset 类（替代 PAIDataset）
├── processor/
│   ├── constants.py                 # 相机索引 → 显示名称映射
│   ├── conversation_1_5.py          # 1.5 对话模板
│   ├── get_label_mask_1_5.py        # 1.5 label mask 生成
│   └── processor_1_5.py             # 1.5 Processor
├── model/
│   └── trainable_1_5.py             # TrainableAlpamayo1_5
├── training/
│   └── train_hf_1_5.py              # Hydra 训练入口
├── annotation/
│   └── auto_annotate.py             # CoC 自动标注
├── configs/
│   └── nuscenes_sft.yaml            # SFT 配置（覆盖 data 部分）
└── tests/
    └── test_loader.py               # 验证输出格式一致性
```

---

## 7. 实现步骤

### Step 1: `data/nuscenes_loader.py`

核心函数 `load_nuscenes_sample()`，签名与 `load_physical_aiavdataset()` 对齐：

```python
def load_nuscenes_sample(
    sample_token: str,         # nuScenes sample token（替代 clip_id）
    nusc: NuScenes,            # nuScenes 数据库对象
    t0_us: int | None = None,  # 默认从 sample timestamp 取
    num_history_steps: int = 16,
    num_future_steps: int = 64,
    time_step: float = 0.1,    # 10Hz
    camera_channels: list[str] | None = None,
    num_frames: int = 4,
) -> dict[str, Any]:
```

内部逻辑：

1. **从 sample_token 获取 t0 timestamp**
2. **计算 history/future 时间点**：`t0 ± n × 0.1s`（微秒）
3. **插值 ego_pose**：对每个时间点，线性插值 translation + slerp rotation
4. **变换到 ego@t0 坐标系**：复用 PAI 的 `R_t0_inv @ (xyz - xyz_t0)` 逻辑
5. **加载相机图像**：
   - 对每个相机，找 t0 附近最近的 `num_frames` 张图像
   - 优先使用 sweep（12Hz 提供足够密度），fallback 到 keyframe
   - resize 到模型输入尺寸（processor 会处理，loader 保持原始分辨率）
6. **读取 camera intrinsics/extrinsics**（用于后续 CoC 标注，当前不传给 processor）
7. **组装 output dict**，shape 和 dtype 与 PAI 一致

### Step 2: `data/nuscenes_dataset.py`

```python
class NuScenesDataset(Dataset):
    """替代 PAIDataset，使用 nuScenes 数据。"""

    def __init__(self, nuscenes_dir, version="v1.0-mini", ...):
        # 初始化 NuScenes 对象
        # 收集所有 sample_tokens
        # 初始化 VLA processor

    def __getitem__(self, idx):
        sample = load_nuscenes_sample(...)
        sample = self._squeeze_ego_dims(sample)  # 与 PAIDataset 一致
        sample["tokenized_data"] = self.vla_preprocess_func(data=sample)
        return sample
```

### Step 3: 验证

用 `test_loader.py` 验证：
- 输出 dict 包含所有 10 个必需字段
- tensor shape 和 dtype 正确
- `camera_indices` 已排序
- ego 轨迹在合理范围内（nuScenes ego 速度 ~5-15 m/s，6.4s 未来位移应在 30-100m 内）
- `QwenProcessor._preprocess_data()` 能正常处理输出

---

## 8. 注意事项

- **nuScenes 没有 7 个相机**，不能无修改地复用 PAI 的全部相机 embedding。3 相机子集是最小改动方案。
- **nuScenes ego_pose 不保证 10Hz**，插值质量取决于 sweep 数据密度。keyframe 2Hz 时线性插值到 10Hz 可能引入平滑误差。
- **坐标系差异**：nuScenes ego_pose 的 translation 在全局坐标系（Singapore/Philadelphia），需以 t0 为原点做相对变换。
- **图像分辨率**：nuScenes 为 1600×900，PAI 也是类似。processor 会 resize，loader 不需要。
- **当前 `components_order` 不含 `cot`**，所以 loader 不需要输出 `cot` 字段。后续加 CoC 时再扩展。
