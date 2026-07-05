# Alpamayo 1.5 跑 nuScenes 派生 USDZ 的 OOD 问题

> 适用场景：scene-0061（或任意 nuScenes 派生 USDZ）+ `driver=alpamayo1_5`。
> 形成背景：30k 步训练的 USDZ 接 A1.5，链路打通但视频里车翻倒/出路面。

---

## 1. TL;DR

**A1.5 不是不能跑，是会跑但跑得很糟**。`Session COMPLETED` + `collision_any=0` + `progress=63.8%` 这套指标看起来还行，但视频里车明显冲出车道。原因是 nuScenes 派生 USDZ 输入对 A1.5 来说是严重 OOD（out-of-distribution），10B 模型容量被分布偏移全部消耗掉。

**结论**：
- vavam 是 nuScenes 派生 USDZ 上**实际能用**的 driver（同源分布）
- A1.5 跑成功只代表**链路打通**，不代表**驾驶质量**
- 真要用 A1.5 → 换 NVIDIA 自家 4 摄数据源（HuggingFace `clipgt-*` 场景）

---

## 2. A1.5 期望的输入分布

来源：`alpasim/src/wizard/configs/driver/alpamayo_configs.yaml` + `alpamayo1_5.yaml`

```yaml
cameras:
  - camera_front_wide_120fov   # 1900×1080, ~120° f-theta wide
  - camera_front_tele_30fov    # 1900×1080, ~30°  f-theta tele (长焦)
  - camera_cross_left_120fov   # 1900×1080, ~120° 侧向左
  - camera_cross_right_120fov  # 1900×1080, ~120° 侧向右

frame_interval: 100 ms (10 Hz)
context_length: 4 (400 ms 时间窗)
```

模型权重训练分布（推断自 vavam 的对照 rectification 内参 + NVIDIA AV 数据集惯例）：
- 4 路同步 1900×1080 图像
- f-theta 鱼眼型相机模型（不是 pinhole）
- 物理安装位置：NVIDIA AV 平台车顶 rig
- 帧率 10 Hz，4 帧时间上下文 → 0.4 s 历史

---

## 3. nuScenes 派生 USDZ 实际能给的

来源：scene-0061 V4 baked + 我们的训练命令

```yaml
USDZ 内 baked 相机（30k 训练后）：
  - CAM_FRONT          # 1600×900, ~70° OpenCV pinhole
  - CAM_FRONT_LEFT     # 1600×900, ~70° OpenCV pinhole（偏前 55°）
  - CAM_FRONT_RIGHT    # 1600×900, ~70° OpenCV pinhole（偏前 55°）

物理安装位置：nuScenes Renault Zoe 车顶（约 1.5m 高，不同型号车）
帧率（数据源）：12 Hz，仿真时重渲到 10 Hz
```

> 注：V4 里**还有** CAM_BACK*、5 个雷达，但 3DGS 训练命令 `dataset.camera_ids` 只选了前 3 路，所以 USDZ 里只 baked 这 3 路。补后视相机重训也不会改善 A1.5（它没用 rear 通道）。

---

## 4. 七个维度的分布偏移

| 维度 | A1.5 训练分布 | nuScenes 派生 | 偏移程度 | 影响 |
|---|---|---|---|---|
| 相机数量 | 4 路 | 1 路（CAM_FRONT，A1.5 内部 4 路视觉编码器其他 3 路无输入） | ★★★★★ | 模型缺少 75% 的视觉上下文 |
| FOV | 120° wide | ~70° pinhole | ★★★★☆ | 远距离车道几何视角不一致 |
| 长焦头 | 30° tele 独立通道 | 无 | ★★★★☆ | 远距离物体（红绿灯、远车）无监督信号 |
| 分辨率 | 1900×1080 | 1600×900 | ★★☆☆☆ | 缩放可恢复但细节降一档 |
| 焦距 | f≈1545 (1920 上 120°) | f≈1266 (1600 上 70°) | ★★★☆☆ | 同一物体像素大小不一致 |
| 相机模型 | f-theta 鱼眼 | OpenCV pinhole（无畸变） | ★★★★☆ | 投影曲率假设完全不同 |
| 安装位姿 | NVIDIA rig 车顶 | nuScenes Renault Zoe 车顶 | ★★★☆☆ | 视线角、地面平面位置不同 |
| 侧向相机角度 | cross_left/right 是真侧向 90° | FRONT_LEFT/RIGHT 偏前 55° | ★★★★☆ | 即使我们补齐侧视，朝向也不对 |

**没一个维度对齐**。

---

## 5. 我们做的 hack 和它为什么不够

### 5.1 第一道关：camera 名白名单

`alpamayo_base.py` 有硬编码字典：

```python
CAMERA_NAME_TO_INDEX = {
    "camera_cross_left_120fov": 0,
    "camera_front_wide_120fov": 1,
    "camera_cross_right_120fov": 2,
    ...
    "camera_front_tele_30fov": 6,
}
missing = [c for c in camera_ids if c not in CAMERA_NAME_TO_INDEX]
if missing: raise ValueError(...)
```

不在表里 → 立刻 `raise ValueError`。

**我们的 hack**：

```python
CAMERA_NAME_TO_INDEX = {
    ...
    "CAM_FRONT": 1,          # 走 wide_120 槽位
    "CAM_FRONT_LEFT": 0,     # 走 cross_left 槽位
    "CAM_FRONT_RIGHT": 2,    # 走 cross_right 槽位
}
```

效果：**只解决了 ValueError，没解决分布偏移**。

模型看到的 token sequence：`[wide_120 嵌入 token] + [我们的 70° pinhole 图像]`。模型以为这是个 120° 鱼眼，可输入是窄角 pinhole → 完全错位的几何先验。

### 5.2 第二道关：runtime camera_catalog 校验

`event_loop.py:432: camera_catalog.ensure_camera_defined(...)` 会遍历 `simulation_config.cameras` 检查 USDZ 里都存在。

默认 4 路 → tele 不存在 → `KeyError: Camera 'camera_front_tele_30fov' is not defined for scene 'scene-0061'`。

**我们的 hack**：整体替换 cameras 列表为单路 CAM_FRONT。

效果：**只解决了启动校验，没解决 A1.5 内部 4 路视觉编码器架构**。模型其他 3 路视觉分支收到的是空/默认值，相当于 3/4 视觉信息缺失。

### 5.3 第三道关：频率对齐

vavam 默认 2 Hz 相机 vs A1.5 默认 10 Hz control → 我们抄错配置导致 `Cameras not up to date`。

**我们的修复**：相机改回 10 Hz。

效果：**解决了运行时错误，和 OOD 无关**。

---

## 6. 实际症状

| 表象 | 真相 |
|---|---|
| `collision_any=0` | 我们 USDZ 用空 `CuboidsComponent`（V4 converter 只放占位），没有任何标注障碍物。Physics 永远找不到东西撞 → 永远 0 |
| `progress=63.8%` | progress 是 ego 在 GT 折线上的**投影进度**。车横向甩飞 + 拐回 + 再甩飞，progress 照样涨 |
| `dist_to_gt_trajectory=2.75 m` | 全程**平均**值。前 1.7 s 有 `force_gt_duration` 强制走 GT 兜底，后半段越偏越远 |
| `Session COMPLETED` | 跑完 n_sim_steps × control_timestep（200×100ms=20s），不代表跑得好 |
| 视频翻车/出路面 | OOD 输入 → 模型规划的轨迹离 ego 录制路径越来越远 → 3DGS volume 在未训练视角下渲染塌陷（floater、雾化）→ 视觉上像翻车 |

### 6.1 性能数据

| 指标 | manual | vavam | **A1.5** |
|---|---|---|---|
| progress | 34.7% | 100% | 63.8% |
| dist_traveled | 27.4 m | 122.6 m | 56.7 m |
| dist_to_gt_trajectory | 5.8 mm | 34.9 m | 2.75 m |
| plan_deviation | 0.28 | 1.98 | 0.38 |
| collision_any | 0 | 0 | 0 |
| real-time 比 | 0.80× | 0.99× | **0.07×** (14× wall) |
| 视频质量 | 滑行 → 停 | 跑完全程 | 翻车 + 偏离 |

---

## 7. 为什么 vavam 反而好

vavam (`vavam.yaml` 的 rectification 段落)：

```yaml
rectification:
  camera_front_wide_120fov:
    focal_length: [1545.0, 1545.0]   # ≈ nuScenes CAM_FRONT 焦距区间
    principal_point: [960.0, 560.0]
    resolution_hw: [1080, 1920]
```

注释直接写明 **"Rectify camera_front_wide_120fov renders back to the NuScenes pinhole model"**。

也就是说 **vavam 的训练分布就是 nuScenes-like pinhole**（很可能是 nuPlan 数据集）。我们喂 nuScenes 派生 USDZ 时：
- 同源分布 → 没有 OOD 损失
- 1 路相机就够 → 不缺视觉信息
- 焦距/分辨率接近 → 几何先验对齐

容量小（数百 M）但**输入对**，结果远好于 10B 但**输入错**的 A1.5。

---

## 8. 旁证：为什么 physicalai-nurec 能同时跑 vavam 和 A1.5

### 8.1 核心：physicalai-nurec 就是 A1.5 的训练分布

HuggingFace 上 NVIDIA 自家 `clipgt-01d503d4-...`、`clipgt-02eadd92-...` 等 USDZ 里 baked 的相机就是：

```
camera_front_wide_120fov   (1900×1080, 120° f-theta)
camera_front_tele_30fov    (1900×1080,  30° f-theta)
camera_cross_left_120fov   (1900×1080, 120° f-theta)
camera_cross_right_120fov  (1900×1080, 120° f-theta)
```

NVIDIA AV 车队自己采的数据。A1.5 训练分布 = physicalai-nurec 渲染分布 → **零 OOD**。

### 8.2 vavam 怎么也能用？——它内建了 f-theta → pinhole 矫正

vavam 的 `vavam.yaml` rectification 段（我们这次禁用了，但官方默认开启）：

```yaml
rectification:
  camera_front_wide_120fov:               # ← 假设输入是 NVIDIA wide_120
    focal_length: [1545.0, 1545.0]        # ← 目标焦距 = nuScenes pinhole
    principal_point: [960.0, 560.0]
    resolution_hw: [1080, 1920]
    radial: [-0.356123, ...]              # ← 输入 f-theta 畸变参数
```

注释明确写明 "Rectify back to NuScenes pinhole model"。也就是：

```
physicalai-nurec USDZ (NVIDIA wide_120 f-theta)
         │
         ▼  sensorsim 渲染
NVIDIA 120° f-theta 图像
         │
         ▼  vavam rectification (f-theta → pinhole, focal=1545)
nuScenes pinhole-like 图像  ← vavam 实际训练分布
         │
         ▼  VAM 推理
轨迹
```

vavam **是为吃 NVIDIA 渲染做了专门适配**，不是天生兼容 nuScenes。我们这次禁用 rectification 还能跑（甚至跑得更好），是因为我们直接喂了真 nuScenes pinhole（管线巧合）。

### 8.3 单向兼容的根因

| 方向 | 可行 | 数学原因 |
|---|---|---|
| **NVIDIA rig → nuScenes-like** | ✓ | f-theta → pinhole 是**降信息量**的矫正。NVIDIA wide 120° 视场覆盖 nuScenes 70° pinhole，反畸变 + 裁剪即可 |
| **nuScenes rig → NVIDIA-like** | ✗ | pinhole → f-theta 是**升信息量**。70° 要扩到 120°、长焦图像没有、侧视角度不对——**无法凭空造像素和视角** |

NVIDIA 端策略：
- A1.5：训练分布 = 自家 rig，自家场景直接用
- vavam：训练分布 = nuScenes-like，自家场景接 rectification 转换后用
- **两个模型在 physicalai-nurec 上都能跑**

我们的反方向（nuScenes 派生 USDZ）：
- vavam：训练分布本就是 nuScenes-like，直接喂 ✓
- A1.5：训练分布 = NVIDIA rig，**无法把 nuScenes rig "升级"成 NVIDIA rig** ✗

### 8.4 想从 nuScenes 数据合成 NVIDIA-like 输入需要做的

| 缺什么 | 怎么补 | 质量 |
|---|---|---|
| 真侧向 90° 相机 | 从 CAM_FRONT_LEFT/RIGHT (55° 偏前) 用 NeRF/3DGS 合成 view | 边缘塌陷严重 |
| 30° 长焦 | CAM_FRONT 中心 crop + 上采样到 1900×1080 | 细节糊 |
| 120° FOV | 70° pinhole 边缘 hallucinate 扩张 | 边缘内容是猜的 |
| f-theta 畸变 | pinhole 反伪装成 f-theta（加假畸变） | 数学正确，分布偏移仍在 |

约等于"用轿车零件搭 SUV"——能搭，但每一步都引入误差，叠加后比直接 OOD 输入还糟。**这条路实际不可行**。

### 8.5 结论的对称视角

> NVIDIA 端有 **能力下兼容**（rectification 把高级数据降级给小模型）。
> 我们端没有 **能力上兼容**（没法把简单数据升级给挑食的大模型）。
> 所以 physicalai-nurec 双 driver 兼容是设计出来的，不是巧合；nuScenes 派生 USDZ 单 driver 兼容也不是质量问题，是物理事实。

---

## 9. 修复方向（按可行性排序）

### A. 接受现状（推荐）

- nuScenes 派生 USDZ + vavam，作为快速迭代/管线验证用途
- A1.5 用 NVIDIA 自家 `clipgt-*` 场景（HuggingFace），分布同源

### B. 部分缓解

- 把 CAM_BACK* 也加进训练（`dataset.camera_ids` 补 3 路），不影响 A1.5 但 vavam 的回头镜/侧视渲染会更稳
- 调高 USDZ 训练步数到 60k+，3DGS 收敛更好 → 至少渲染塌陷少一点

### C. 让 A1.5 能用（成本高）

- **采集**：用 NVIDIA AV rig 重新采集场景，再 V4→USDZ。需要 NVIDIA 硬件 + 数据
- **伪装**：在 V4 converter 里把 CAM_FRONT 重命名为 `camera_front_wide_120fov`，并 fake intrinsics 为 focal=1545，再训 USDZ。模型不会再嫌名字错，但分布偏移依旧

### D. 不推荐

- 在 model wrapper 里加 image augmentation（resize、crop 模拟 FOV 扩展）。容量足但 distribution-aware 的训练不是 inference-time augmentation 能补的

---

## 10. 一句话总结

> **A1.5 是个挑食的 10B 模型，喂错食材就拉垃圾。nuScenes 派生 USDZ 对它来说就是错的食材，纯粹的分辨率/焦距/相机数差距比 10B 容量大得多。这是 driver 选型问题，不是 USDZ 质量问题，也不是训练步数问题。**
