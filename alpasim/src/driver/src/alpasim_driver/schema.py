# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""驱动服务配置 Schema，支持多种模型后端。"""

from dataclasses import dataclass, field
from typing import Optional

from omegaconf import MISSING


@dataclass
class ModelConfig:
    """所有模型类型的统一配置。

    ``model_type`` 是注册在 ``alpasim.models`` 组下的入口点名称
    （例如 ``"alpamayo1"``、``"alpamayo1_5"``、``"vam"``、
    ``"transfuser"``、``"manual"``）。驾驶器在运行时通过插件注册表
    解析该名称，因此可在不修改驾驶器代码的情况下添加新模型。

    注意：dtype 不在配置中暴露——每个模型硬编码其所需的数据类型。
    VAM 使用 float16，Transfuser 使用其 TrainingConfig 中的 torch_float_type。
    """

    model_type: str = MISSING  # alpasim.models 注册表中的入口点名称
    checkpoint_path: str = MISSING  # 模型检查点路径（.pt/.pth）
    device: str = MISSING  # 推理设备（cuda/cpu）
    tokenizer_path: Optional[str] = None  # 仅 VAM 需要
    use_classifier_free_guidance_nav: bool = False  # 仅 A1.5 使用


@dataclass
class InferenceConfig:
    """推理配置。"""

    use_cameras: list[str] = MISSING  # 参与推理的相机 ID 列表
    max_batch_size: int = MISSING  # 推理最大批大小
    subsample_factor: int = 1  # 帧采样间隔因子
    context_length: Optional[int] = None  # 覆盖模型默认上下文长度
    output_frequency_hz: int = 10  # 轨迹决策输出频率（Hz）


@dataclass
class RouteConfig:
    """路由与指令配置。"""

    default_command: int = 2  # 默认指令：0=右转，1=左转，2=直行
    use_waypoint_commands: bool = True  # 是否将路径点解析为驾驶指令
    command_distance_threshold: float = (
        2.0  # 确定转向指令的横向偏移阈值（米）
    )
    min_lookahead_distance: float = (
        5.0  # 路径点前视的最小距离（米）
    )


@dataclass
class TrajectoryOptimizerConfig:
    """轨迹优化配置。（VaVam-Eco）"""

    enabled: bool = False  # 是否启用轨迹优化

    # 优化权重
    smoothness_weight: float = 1.0  # 轨迹平滑性权重
    deviation_weight: float = 0.1  # 偏离原始轨迹的惩罚权重
    comfort_weight: float = 2.0  # 舒适性约束惩罚权重

    max_iterations: int = 100  # 最大优化迭代次数

    # Frenet 重新定时选项
    retime_in_frenet: bool = True  # 是否沿路径重新分配路径点
    retime_alpha: float = 0.25  # 重新定时强度 [0,1]；值越大越靠前集中

    # 车辆约束
    max_deviation: float = 2.0  # 偏离原始轨迹的最大距离（米）
    max_heading_change: float = 0.5236  # 最大航向角变化量（约 30 度）
    max_speed: float = 15.0  # 最大车速（米/秒）
    max_accel: float = 5.0  # 最大加速度（米/秒²）

    # 舒适性限制（来自 PDMS 规范）
    max_abs_yaw_rate: float = 0.95  # 最大绝对偏航率（弧度/秒）
    max_abs_yaw_acc: float = 1.93  # 最大绝对偏航加速度（弧度/秒²）
    max_lon_acc_pos: float = 4.89  # 最大纵向正加速度（米/秒²）
    max_lon_acc_neg: float = -4.05  # 最大纵向负加速度（米/秒²）
    max_abs_lon_jerk: float = 8.37  # 最大绝对纵向冲击（米/秒³）


@dataclass
class RectificationTargetConfig:
    """对渲染相机进行畸变校正的目标针孔相机参数。"""

    focal_length: tuple[float, float]  # 焦距 (fx, fy)（像素）
    principal_point: tuple[float, float]  # 主点坐标 (cx, cy)（像素）
    resolution_hw: tuple[int, int]  # 目标分辨率 (高, 宽)（像素）
    radial: tuple[float, ...] = ()  # 径向畸变系数
    tangential: tuple[float, ...] = ()  # 切向畸变系数
    thin_prism: tuple[float, ...] = ()  # 薄棱镜畸变系数

    # 为了在引入针孔相机畸变时保留足够的图像内容，
    # 我们先对更大的画布进行校正，最后再裁剪至目标尺寸。
    max_overscan_scale: float = 2.0  # 最大过扫描比例
    safety_margin_px: int = 10  # 安全边距（像素）


@dataclass
class DriverConfig:
    """主驱动器配置，支持多种模型后端。"""

    # 日志级别（DEBUG、INFO、WARNING、ERROR）
    log_level: str = "INFO"

    # 模型配置
    model: ModelConfig = MISSING

    # 服务器配置
    host: str = MISSING  # 服务监听地址
    port: int = MISSING  # 服务监听端口

    # 推理配置
    inference: InferenceConfig = MISSING

    route: RouteConfig = field(default_factory=RouteConfig)  # 路由与指令配置

    trajectory_optimizer: TrajectoryOptimizerConfig = field(
        default_factory=TrajectoryOptimizerConfig  # 轨迹优化配置
    )

    # 输出配置
    output_dir: str = MISSING  # 输出目录路径

    # 若为 True，则在 `output_dir` 中生成调试图像
    plot_debug_images: bool = False

    # 可选的逐相机畸变校正定义
    rectification: Optional[dict[str, RectificationTargetConfig]] = None
