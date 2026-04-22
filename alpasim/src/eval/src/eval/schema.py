# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
评估配置 Schema 定义模块。

本模块定义评估系统所使用的所有配置数据类，
包括数据库配置、视频渲染配置、评分器配置及整体评估配置等。
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Optional

from omegaconf import MISSING


@dataclass
class DatabaseConfig:
    """数据库上传配置。

    属性：
        upload_metadata: 是否上传运行元数据。
        upload_leaderboard: 是否上传排行榜数据。
        upload_full_metrics: 是否上传完整指标数据。
        metrics_table_name: 存储未聚合指标的数据库表名。
        sim_execution_table_name: 存储仿真执行元数据的数据库表名。
        leaderboard_table_name: 存储排行榜数据的数据库表名。
    """

    upload_metadata: bool = MISSING
    upload_leaderboard: bool = MISSING
    upload_full_metrics: bool = MISSING
    # 存储未聚合指标的数据库表名
    metrics_table_name: Optional[str] = None
    # 存储仿真执行元数据的数据库表名
    sim_execution_table_name: Optional[str] = None
    leaderboard_table_name: Optional[str] = None


class EgoLoc(StrEnum):
    """自车在 BEV 视图中的位置枚举。"""

    # 自车在 BEV 视图中的中心位置
    CENTER = "center"
    # 自车位于 BEV 视图底部中央。
    # 若选择此项，请确保将 `rotate_map_to_ego` 设置为 True。
    BOTTOM_CENTER = "bottom_center"


class MapElements(StrEnum):
    """地图元素类型枚举，用于控制 BEV 视频中的渲染内容。"""

    ROAD_LANE_CENTER = "road_lane_center"         # 车道中心线
    ROAD_LANE_LEFT_EDGE = "road_lane_left_edge"   # 车道左边缘
    ROAD_LANE_RIGHT_EDGE = "road_lane_right_edge" # 车道右边缘
    ROAD_EDGE = "road_edge"                        # 道路边缘
    STOP_LINE = "stop_line"                        # 停止线
    OTHER_LINE = "other_line"                      # 其他线条
    # 真实轨迹在道路上的折线表示
    GT_LINESTRING = "gt_linestring"
    # 沿真实轨迹行驶的"幽灵车"多边形
    EGO_GT_GHOST_POLYGON = "ego_gt_ghost_polygon"
    # 已选择和采样的规划轨迹
    DRIVER_RESPONSES = "driver_responses"
    # 传递给自车的导航路线
    ROUTE = "route"
    # 场景中的其他所有智能体
    AGENTS = "agents"


class VideoLayout(StrEnum):
    """视频布局类型枚举。"""

    # 默认调试视图：BEV 地图 + 摄像头画面 + 指标表格
    DEFAULT = "default"
    # 推理叠加视图：第一人称摄像头 + 推理文本叠加 + 右侧轨迹图表
    REASONING_OVERLAY = "reasoning_overlay"


@dataclass
class MapVideoConfig:
    """BEV 地图视频渲染配置。

    属性：
        map_radius_m: 地图以自车为中心的显示半径（米）。
        ego_loc: 自车在地图视图中的位置。
        rotate_map_to_ego: 是否将地图旋转至自车朝向（前方朝上）。
        map_elements_to_plot: 要绘制的地图元素列表；为 None 时绘制所有元素。
    """

    # 以自车为中心的地图显示半径（米）
    map_radius_m: float = MISSING
    # 自车在地图视图中的位置
    ego_loc: EgoLoc = MISSING
    # 是否将地图旋转至自车朝向（前方朝上）
    rotate_map_to_ego: bool = MISSING
    # 要绘制的地图元素列表；为 None 时绘制所有元素
    map_elements_to_plot: list[MapElements] | None = None


@dataclass
class VideoRendererConfig:
    """视频渲染器配置。

    属性：
        render_video: 是否渲染视频。
        video_layouts: 要渲染的视频布局列表。
        camera_id_to_render: 用于渲染的摄像头逻辑 ID。
        overlay_plans_on_camera: 是否在摄像头画面上叠加规划轨迹。
        metrics_table_entries: 渲染表格中指标的顺序和包含项；为 None 时显示所有指标。
        map_video: BEV 地图渲染选项。
        render_every_nth_frame: 每隔 n 帧渲染一帧。
        generate_combined_video: 是否生成所有视频的合并视频。
        combined_video_speed_factor: ffmpeg 合并视频的速度倍率（如 0.5 = 两倍速）。
        reasoning_text_refresh_interval_s: 推理文本刷新间隔（秒）；为 None 时每帧刷新。
    """

    # 是否渲染视频
    render_video: bool = MISSING
    # 要渲染的视频布局列表
    video_layouts: list[VideoLayout] = MISSING
    # 用于渲染的摄像头逻辑 ID
    camera_id_to_render: str = MISSING
    # 是否在摄像头画面上叠加规划轨迹
    overlay_plans_on_camera: bool = True
    # 渲染表格中指标的顺序和包含项；为 None 时显示所有指标
    metrics_table_entries: list[str] | None = None
    # BEV 地图渲染选项
    map_video: MapVideoConfig = MISSING
    # 每隔 n 帧渲染一帧
    render_every_nth_frame: int = MISSING
    # 是否生成所有视频的合并视频
    generate_combined_video: bool = MISSING
    # ffmpeg 合并视频的速度倍率（如 0.5 = 两倍速）
    combined_video_speed_factor: float = MISSING
    # 推理文本刷新间隔（秒）；为 None 时每帧刷新
    reasoning_text_refresh_interval_s: float = MISSING


class MinADEScorerTarget(StrEnum):
    """minADE 评分器的比较目标枚举。"""

    # 与仿真期间实际执行的轨迹比较。
    # 适用于非日志跟踪的自车，可衡量模型对规划的执行程度。
    SELF = "self"
    # 与真实轨迹（ground truth）比较。
    # 仅在自车进行日志跟踪时有意义。
    GT = "gt"


@dataclass
class MinADEScorerConfig:
    """minADE（最小平均位移误差）评分器配置。

    属性：
        time_deltas: 计算 minADE 的时间差列表。
        incl_z: 是否在计算中包含 z 坐标。
        target: minADE 的比较目标（与自身轨迹或真实轨迹比较）。
    """

    # 计算 minADE 的时间差列表
    time_deltas: list[float] = MISSING
    # 是否在计算中包含 z 坐标
    incl_z: bool = MISSING
    # minADE 的比较目标（与自身轨迹或真实轨迹比较）
    target: MinADEScorerTarget = MISSING


@dataclass
class PlanDeviationScorerConfig:
    """规划偏差评分器配置。

    属性：
        incl_z: 是否在计算中包含 z 坐标。
        avg_decay_rate: 聚合单条规划时使用指数衰减对更早时间步赋予更高权重的衰减率。
        min_timesteps: 计算规划一致性所需的最少重叠时间步数。若重叠时间步数不足，则不计算规划一致性。
    """

    incl_z: bool = MISSING
    # 聚合单条规划时，使用指数衰减对更早时间步赋予更高权重
    avg_decay_rate: float = MISSING
    # 计算规划一致性所需的最少重叠时间步数；低于此值时不计算规划一致性
    min_timesteps: int = MISSING


@dataclass
class ImageScorerConfig:
    """图像评分器配置。

    属性：
        camera_logical_id: 用于图像评分的摄像头逻辑 ID。
    """

    camera_logical_id: str = MISSING


@dataclass
class ScorersConfig:
    """所有评分器的汇总配置。

    属性：
        min_ade: minADE 评分器配置。
        plan_deviation: 规划偏差评分器配置。
        image: 图像评分器配置。
    """

    min_ade: MinADEScorerConfig = MISSING
    plan_deviation: PlanDeviationScorerConfig = MISSING
    image: ImageScorerConfig = MISSING


@dataclass
class MetricVehicleConfig:
    """评估指标中使用的车辆几何参数配置。

    属性：
        vehicle_corner_roundness: shapely 车辆角点的圆滑程度，影响视频和指标计算。
            0.0 表示不圆滑，1.0 表示角半径为车辆最短边长的一半。
        vehicle_shrink_factor: 车辆包围盒的收缩因子。
            0.0 表示不收缩，1.0 表示收缩为一个点。
    """

    # shapely 车辆角点的圆滑程度，影响视频和指标计算。
    # 0.0 = 不圆滑，1.0 = 角半径为 vehicle_corner_roundness * min_vehicle_side_length / 2
    vehicle_corner_roundness: float = MISSING
    # 车辆包围盒的收缩因子。0.0 = 不收缩，1.0 = 收缩为一个点
    vehicle_shrink_factor: float = MISSING


@dataclass
class MetricAggregationModifiersConfig:
    """指标聚合修饰符配置。

    属性：
        max_dist_to_gt_trajectory: 纳入指标计算的最大与真实轨迹距离（米）。
    """

    # 纳入指标计算的最大与真实轨迹距离（米）
    max_dist_to_gt_trajectory: float = MISSING


@dataclass
class EvalConfig:
    """评估系统总配置。

    属性：
        enabled: 是否启用评估；设为 False 则在仿真期间跳过评估。
        scorers: 具有自由参数的评分器配置。
        aggregation_modifiers: 指标聚合修饰符配置。
        num_processes: 并行处理 ASL 文件读取和指标计算所使用的进程数。
        database: 数据库上传配置。
        video: 视频渲染配置（是否渲染、渲染内容及方式）。
        vec_map: 向量地图参数，传递给 trajdata。
        vehicle: 指标计算中使用的车辆参数配置。
    """

    # 是否启用评估；设为 False 则在仿真期间跳过评估
    enabled: bool = True
    # 具有自由参数的评分器配置
    scorers: ScorersConfig = MISSING
    aggregation_modifiers: MetricAggregationModifiersConfig = MISSING
    # 并行处理 ASL 文件读取和指标计算所使用的进程数
    num_processes: int = MISSING
    database: DatabaseConfig = MISSING
    # 是否渲染视频、渲染内容及方式
    video: VideoRendererConfig = MISSING
    # 向量地图参数，传递给 trajdata
    vec_map: dict[str, Any] = MISSING
    vehicle: MetricVehicleConfig = MISSING
