# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
定义 Alpasim 运行时的 omegaconf .yaml 配置格式。

本模块包含运行时所有配置类的数据类定义，对应 YAML 文件的各个配置节，
通过 omegaconf 进行类型安全的解析与合并。
"""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Type, TypeVar, cast

from alpasim_utils.scenario import VehicleConfig
from alpasim_utils.yaml_utils import load_yaml_dict
from omegaconf import MISSING, OmegaConf

C = TypeVar("C")


def typed_parse_config(path: str | Path, config_type: Type[C]) -> C:
    """从 `path` 读取 YAML 文件，并使用 omegaconf 将其解析为指定的配置类型。

    参数：
        path: YAML 配置文件路径。
        config_type: 目标配置类型（dataclass）。

    返回：
        解析并合并后的类型化配置对象。
    """
    # 加载 YAML 为 omegaconf DictConfig
    yaml_config = OmegaConf.create(load_yaml_dict(path))
    # 构造结构化 schema（提供默认值和类型约束）
    schema = OmegaConf.structured(config_type)
    # 将 YAML 内容合并到 schema 中，得到最终配置
    config: C = cast(C, OmegaConf.merge(schema, yaml_config))
    return config


@dataclass
class SingleUserEndpointConfig:
    """单个端点的用户侧配置参数。

    与通常由 wizard 自动生成的地址配置不同，此配置由用户手动设置。
    """

    skip: bool = False                      # 若为 True，则跳过该服务（不建立连接）
    n_concurrent_rollouts: int = MISSING    # 该端点允许的最大并发 rollout 数量


@dataclass
class EndpointAddresses:
    """单个端点的 URL 列表，通常由 wizard 自动生成。"""

    addresses: list[str] = MISSING  # 服务地址列表（如 gRPC 地址）


@dataclass
class NetworkSimulatorConfig:
    """仿真中所有端点的地址配置。

    此配置节通常由 wizard 部署系统自动生成。
    """

    sensorsim: EndpointAddresses = MISSING    # 传感器仿真服务地址
    driver: EndpointAddresses = MISSING       # 驾驶员（策略）服务地址
    physics: EndpointAddresses = MISSING      # 物理仿真服务地址
    trafficsim: EndpointAddresses = MISSING   # 交通仿真服务地址
    controller: EndpointAddresses = MISSING   # 车辆控制器服务地址


@dataclass
class RuntimeCameraConfig:
    """运行时相机的配置。详见 `RuntimeCamera` 类的说明。"""

    logical_id: str = "camera_front_wide_120fov"  # 相机逻辑 ID
    height: int = 160                              # 渲染图像高度（像素）
    width: int = 256                               # 渲染图像宽度（像素）
    frame_interval_us: int = 33_000               # 帧间隔，约 30fps（微秒）
    shutter_duration_us: int = 17_000             # 快门持续时间（微秒）
    first_frame_offset_us: int = 0                # 第一帧的时间偏移（微秒）


@dataclass
class PoseConfig:
    """位姿配置：平移向量（米）和旋转四元数（xyzw 格式）。"""

    translation_m: tuple[float, float, float]
    rotation_xyzw: tuple[float, float, float, float]


@dataclass
class OpenCVPinholeConfig:
    """OpenCV 针孔相机内参配置（对应 sensorsim 的 OpenCVPinholeCameraParam）。"""

    focal_length: tuple[float, float]           # 焦距 (fx, fy)
    principal_point: tuple[float, float]        # 主点 (cx, cy)
    radial: tuple[float, ...] = ()              # 径向畸变系数 k1..k6
    tangential: tuple[float, ...] = ()          # 切向畸变系数 p1, p2
    thin_prism: tuple[float, ...] = ()          # 薄棱镜畸变系数 s1..s4


@dataclass
class OpenCVFisheyeConfig:
    """OpenCV 鱼眼相机内参配置。"""

    focal_length: tuple[float, float]           # 焦距 (fx, fy)
    principal_point: tuple[float, float]        # 主点 (cx, cy)
    radial: tuple[float, ...] = ()              # 径向畸变系数 k1..k4
    max_angle: Optional[float] = None           # 最大入射角（可选）


@dataclass
class LinearCdeConfig:
    """f-theta 相机的线性 CDE 校正系数。"""

    linear_c: float  # 线性缩放系数 c
    linear_d: float  # 线性缩放系数 d
    linear_e: float  # 线性缩放系数 e


@dataclass
class FthetaConfig:
    """f-theta 相机内参配置。"""

    principal_point: tuple[float, float]            # 主点 (cx, cy)
    reference_poly: str                             # 参考多项式方向："pixel_to_angle" 或 "angle_to_pixel"
    pixeldist_to_angle: list[float] = field(default_factory=list)  # 像素距离→入射角多项式系数
    angle_to_pixeldist: list[float] = field(default_factory=list)  # 入射角→像素距离多项式系数
    max_angle: Optional[float] = None               # 最大入射角（可选）
    linear_cde: Optional[LinearCdeConfig] = None    # 线性 CDE 校正（可选）


@dataclass
class CameraIntrinsicsConfig:
    """相机内参模型配置，通过 `model` 字段选择内参类型。"""

    model: str  # 内参模型类型："opencv_pinhole"、"opencv_fisheye" 或 "ftheta"
    opencv_pinhole: Optional[OpenCVPinholeConfig] = None   # 针孔相机内参（model=opencv_pinhole 时使用）
    opencv_fisheye: Optional[OpenCVFisheyeConfig] = None   # 鱼眼相机内参（model=opencv_fisheye 时使用）
    ftheta: Optional[FthetaConfig] = None                  # f-theta 相机内参（model=ftheta 时使用）


@dataclass
class CameraDefinitionConfig:
    """用于覆盖 sensorsim 相机定义的本地配置。

    只有 `logical_id` 是必填项，用于标识要覆盖的目标相机。
    其余字段均为可选，若未提供则保留 sensorsim 中的对应值。
    """

    logical_id: str
    # 对于 NRE sensorsim，logical_id 必须是以下已有相机之一：
    #     - 'camera_cross_left_120fov'
    #     - 'camera_cross_right_120fov'
    #     - 'camera_front_tele_30fov'
    #     - 'camera_front_wide_120fov'
    rig_to_camera: Optional[PoseConfig] = None             # rig→相机 位姿覆盖（可选）
    intrinsics: Optional[CameraIntrinsicsConfig] = None    # 内参覆盖（可选）
    resolution_hw: Optional[tuple[int, int]] = None        # 分辨率覆盖（可选）
    # ShutterType 取值范围：[
    #     "ROLLING_TOP_TO_BOTTOM",   # 从上到下滚动快门
    #     "ROLLING_LEFT_TO_RIGHT",   # 从左到右滚动快门
    #     "ROLLING_BOTTOM_TO_TOP",   # 从下到上滚动快门
    #     "ROLLING_RIGHT_TO_LEFT",   # 从右到左滚动快门
    #     "GLOBAL"                   # 全局快门
    # ]
    shutter_type: Optional[str] = None                     # 快门类型覆盖（可选）


class PhysicsUpdateMode(Enum):
    """物理仿真更新模式枚举。"""

    NONE = 0          # 不进行物理更新
    EGO_ONLY = 1      # 仅更新自车物理状态
    ALL_ACTORS = 2    # 更新所有参与者的物理状态


class RouteGeneratorType(Enum):
    """路线生成器类型枚举。"""

    MAP = 0       # 基于地图动态生成路线
    RECORDED = 1  # 使用录制的轨迹路线


@dataclass
class SimulationConfig:
    """仿真共享参数配置，适用于所有场景。"""

    n_sim_steps: int = MISSING      # 每次 rollout 的仿真步数
    n_rollouts: int = MISSING       # 默认每个场景的 rollout 数量

    control_timestep_us: int = 100_000         # 控制时间步长（微秒）
    pose_reporting_interval_us: int = 0        # 中间位姿上报间隔，0 表示不上报
    force_gt_duration_us: int = 500_000        # 强制使用真实轨迹的时长（0.5 秒）
    time_start_offset_us: int = (
        250_000  # 场景起始偏移（0.25 秒），避免场景开头的异常渲染伪影
    )

    # 若为 True，则断言每次调用策略时，所有相机帧和最新自车运动更新均已就绪。
    # 此标志不修改任何参数，仅验证配置是否满足零决策延迟条件。
    assert_zero_decision_delay: bool = False

    cameras: list[RuntimeCameraConfig] = field(
        default_factory=lambda: [RuntimeCameraConfig()]
    )

    # 车辆配置；若为 None，则从 .usdz 文件中读取
    vehicle: Optional[VehicleConfig] = None

    physics_update_mode: PhysicsUpdateMode = PhysicsUpdateMode.NONE  # 物理更新模式

    image_format: str = "jpeg"  # 图像格式："jpeg" 或 "png"
    # 用于自车遮罩的 rig/目录配置 ID；若为 None，则不进行自车遮罩
    ego_mask_rig_config_id: Optional[str] = None
    planner_delay_us: int = (
        0  # 建模从图像采集到规划器输出再到控制器的时间延迟（微秒）
    )

    route_generator_type: RouteGeneratorType = RouteGeneratorType.MAP  # 路线生成器类型

    # 是否向驾驶员发送可选的录制真值消息
    send_recording_ground_truth: bool = False

    # 出现时长少于此值的交通参与者将在仿真开始前被过滤掉；0 表示禁用过滤
    min_traffic_duration_us: int = 3_000_000  # 3 秒

    # 是否开启渲染请求分组（批量发送渲染请求）
    group_render_requests: bool = False


@dataclass
class SceneConfig:
    """待仿真的场景及其 rollout 数量配置。"""

    scene_id: str = MISSING                    # 场景唯一标识符
    n_rollouts: Optional[int] = None           # 该场景的 rollout 数量；None 表示使用 SimulationConfig.n_rollouts


@dataclass
class UserEndpointConfig:
    """用户提供的各服务端点配置。"""

    sensorsim: SingleUserEndpointConfig = MISSING    # 传感器仿真端点用户配置
    driver: SingleUserEndpointConfig = MISSING       # 驾驶员端点用户配置
    physics: SingleUserEndpointConfig = MISSING      # 物理仿真端点用户配置
    trafficsim: SingleUserEndpointConfig = MISSING   # 交通仿真端点用户配置
    controller: SingleUserEndpointConfig = MISSING   # 控制器端点用户配置

    sensorsim_cache_size: Optional[int] = None  # sensorsim 的场景缓存大小
    startup_timeout_s: int = 2 * 60            # 服务启动超时时间（默认 2 分钟）
    do_shutdown: bool = True                    # 仿真结束后是否关闭服务


@dataclass
class UserSimulatorConfig:
    """用户手动创建的仿真器配置节。"""

    simulation_config: SimulationConfig = MISSING    # 仿真参数配置
    scenes: list[SceneConfig] = MISSING              # 待仿真的场景列表
    enable_autoresume: bool = False                  # 是否启用自动恢复功能
    endpoints: UserEndpointConfig = MISSING          # 端点配置

    smooth_trajectories: bool = True  # 是否用三次样条对轨迹进行平滑处理
    # Worker 本地制品缓存大小上限；None 表示无限制，0 表示禁用缓存（每次重新加载）
    artifact_cache_size: Optional[int] = None
    extra_cameras: list[CameraDefinitionConfig] = field(default_factory=list)  # 额外相机定义列表

    # Worker 进程数量（并行执行 rollout）：
    # 1 = 内联模式（单进程，适合调试）
    # >1 = 多 worker 模式（基于子进程的并行处理）
    nr_workers: int = MISSING


@dataclass
class SimulatorConfig:
    """完整的仿真器配置，由用户配置（`user`）和网络配置（`network`）两部分组成。

    `user` 由用户手动编写；`network` 通常由 wizard 等部署系统自动生成。
    """

    user: UserSimulatorConfig = MISSING          # 用户配置部分
    network: NetworkSimulatorConfig = MISSING    # 网络/地址配置部分
