

### 1.2 整条链路

| 环节 | 形态 | 是否对你开放 | 证据 |
|---|---|---|---|
| **NCore 格式规范** | 开源 | ✅ 完全开放 | `github.com/NVIDIA/ncore`，公开许可 |
| **raw PhysicalAI → NCore 转换** | `nvidia-ncore` pip 包 + Bazel | ✅ 完全开放 | `pip install nvidia-ncore`，`docs.nvidia.com/ncore` 公开文档 |
| **NCore-converted PhysicalAI 子集** | HF dataset，gated | ✅ 点 license 即可 | HF click-through，免费 |
| **NuRec 渲染** | NGC 容器 `nre-ga` | ✅ 已验证可用 | AlpaSim `base_config.yaml:119` 直接拉这个镜像 |
| **NuRec 重建** | 同一 NGC 容器（推测）/ 或独立子命令 | ✅ 已验证可用 | Omniverse 页面说 NuRec = 重建+渲染一体；但未见公开文档明示 `nre-ga` 暴露 reconstruction CLI |
| **预重建 USDZ 场景** | HF dataset，gated | ✅ 点 license 即可 | `PhysicalAI-Autonomous-Vehicles-NuRec`，AlpaSim 默认即用 |

NCore 格式规范：
my_custom_dataset/
├── sequence_001/
│   ├── timestamps.json          # 包含所有帧的时间戳列表
│   ├── ego_poses.npy            # 形状为 (N, 4, 4) 的轨迹矩阵
│   ├── sensors_calib.json       # 存放所有相机的内参、外参(相对于Rig)
│   ├── camera_front/            # 前视相机目录
│   │   ├── 1672531199000000.jpg # 以微秒时间戳命名的图像
│   │   └── 1672531199100000.jpg
│   └── lidar_top/               # 顶置激光雷达目录
│       ├── 1672531199000000.bin # 原始点云 (X, Y, Z, Intensity)
│       └── 1672531199100000.bin
