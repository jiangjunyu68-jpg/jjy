# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

import dataclasses
import io
import logging
import pickle
from enum import StrEnum
from typing import Callable, Iterable, Literal, Optional

import matplotlib.image as mpimg
import matplotlib.transforms as transforms
import numpy as np
import polars as pl
import shapely
from alpasim_grpc.v0 import common_pb2
from alpasim_grpc.v0.egodriver_pb2 import DriveResponse, RolloutCameraImage, Route
from alpasim_grpc.v0.logging_pb2 import RolloutMetadata
from alpasim_grpc.v0.sensorsim_pb2 import AvailableCamerasReturn, CameraSpec
from alpasim_utils import geometry
from matplotlib import pyplot as plt
from PIL import Image, UnidentifiedImageError
from scipy.spatial.transform import Rotation as R
from trajdata.maps import VectorMap

from eval.schema import EvalConfig, MetricVehicleConfig
from eval.video_data import RenderableLineString

logger = logging.getLogger("eval.data")

BOTTOM_CENTER_EGO_LOC_FACTOR = 0.25


@dataclasses.dataclass
class RAABB:
    """表示一个支持收缩与圆角处理的 AABB。"""

    size_x: float
    size_y: float
    size_z: float
    corner_radius_m: float

    @staticmethod
    def from_grpc(
        aabb: common_pb2.AABB, metric_vehicle_config: MetricVehicleConfig
    ) -> "RAABB":
        """根据 grpc AABB 和车辆指标配置构造 `RAABB`。

        参数:
            aabb: grpc 形式的 AABB。
            metric_vehicle_config: 指标计算中车辆相关的配置。
                这里会使用 `vehicle_shrink_factor` 和 `vehicle_corner_roundness`
                对 AABB 做收缩和圆角化处理。
                这两个值都必须位于 `0.0` 到 `1.0` 之间；
                `0.0` 表示不收缩/不圆角，`1.0` 表示最大收缩/最大圆角。

        返回:
            构造好的 `RAABB`。
        """
        assert 0.0 <= metric_vehicle_config.vehicle_shrink_factor <= 1.0
        assert 0.0 <= metric_vehicle_config.vehicle_corner_roundness <= 1.0
        # 确保不会对同一个包围盒重复应用收缩因子
        assert isinstance(aabb, common_pb2.AABB) and not isinstance(aabb, RAABB)

        size_factor = 1.0 - metric_vehicle_config.vehicle_shrink_factor
        min_side_length = min(aabb.size_x, aabb.size_y) * size_factor

        corner_radius_m = (
            metric_vehicle_config.vehicle_corner_roundness * min_side_length / 2
        )
        return RAABB(
            size_x=aabb.size_x * size_factor,
            size_y=aabb.size_y * size_factor,
            size_z=aabb.size_z,
            corner_radius_m=corner_radius_m,
        )


class RenderableTrajectory:
    """表示一个带包围盒信息、可直接渲染的轨迹对象。

    该类除了保存轨迹几何，还负责维护自身的可视化外观与 matplotlib artist。

    由于 Rust 导出的类型不能被继承，这里通过组合方式包裹 `Trajectory` 实例。
    """

    def __init__(
        self,
        timestamps_us: np.ndarray,
        positions: np.ndarray,
        quaternions: np.ndarray,
        raabb: RAABB | None = None,
        polygon_artists: dict[str, list[plt.Artist]] | None = None,
        renderable_linestring: RenderableLineString | None = None,
        fill_color: str = "black",
        fill_alpha: float = 0.1,
    ):
        """
        功能: 封装底层 `Trajectory` 并补充包围框、artist 和渲染属性，使其既能参与评估也能直接用于可视化。
        
        输入:
            timestamps_us: 当前步骤处理的 numpy 数组数据。 类型为 `np.ndarray`。
            positions: 当前步骤处理的 numpy 数组数据。 类型为 `np.ndarray`。
            quaternions: 当前步骤处理的 numpy 数组数据。 类型为 `np.ndarray`。
            raabb: 轨迹对应的旋转包围盒，用于碰撞、占道或可视化判定；为空时表示暂不附带几何外形。
            polygon_artists: 已创建的多边形 artist 缓存，便于在动画或交互绘图中复用绘制对象。
            renderable_linestring: 轨迹中心线的可渲染对象，用于地图叠加显示。
            fill_color: 多边形填充颜色，用于可视化轨迹占据区域。
            fill_alpha: 多边形填充透明度，用于控制绘图时的遮挡强度。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        positions = np.asarray(positions, dtype=np.float32)
        quaternions = np.asarray(quaternions, dtype=np.float32)

        # 保证输入数组是二维形状
        if positions.ndim == 1 and len(positions) == 3:
            positions = positions.reshape(1, 3)
        if quaternions.ndim == 1 and len(quaternions) == 4:
            quaternions = quaternions.reshape(1, 4)

        # 保存被包装的 `Trajectory` 实例（使用组合而非继承）
        self._trajectory = geometry.Trajectory(
            np.asarray(timestamps_us, dtype=np.uint64),
            positions,
            quaternions,
        )

        self.raabb = raabb
        self.polygon_artists = polygon_artists
        self.renderable_linestring = renderable_linestring
        self.fill_color = fill_color
        self.fill_alpha = fill_alpha

    # 将属性访问委托给内部包装的 `Trajectory`
    @property
    def timestamps_us(self) -> np.ndarray:
        """
        功能: 返回底层轨迹对象的时间戳数组，使 `RenderableTrajectory` 在评估和渲染流程中保持与 `Trajectory` 一致的访问接口。
        
        输入:
            无。
        输出:
            返回类型为 `np.ndarray` 的处理结果。
        """
        return self._trajectory.timestamps_us

    @property
    def positions(self) -> np.ndarray:
        """
        功能: 返回底层轨迹对象的位置数组，供渲染与指标计算直接读取轨迹坐标。
        
        输入:
            无。
        输出:
            返回类型为 `np.ndarray` 的处理结果。
        """
        return self._trajectory.positions

    @property
    def quaternions(self) -> np.ndarray:
        """
        功能: 返回底层轨迹对象的姿态四元数数组，供后续姿态插值和可视化使用。
        
        输入:
            无。
        输出:
            返回类型为 `np.ndarray` 的处理结果。
        """
        return self._trajectory.quaternions

    @property
    def yaws(self) -> np.ndarray:
        """
        功能: 返回底层轨迹推导出的偏航角序列，供碰撞、偏航和渲染逻辑复用。
        
        输入:
            无。
        输出:
            返回类型为 `np.ndarray` 的处理结果。
        """
        return self._trajectory.yaws

    @property
    def time_range_us(self) -> range:
        """
        功能: 返回底层轨迹覆盖的时间范围，供评估模块裁剪和对齐时序数据。
        
        输入:
            无。
        输出:
            返回类型为 `range` 的处理结果。
        """
        return self._trajectory.time_range_us

    def __len__(self) -> int:
        """
        功能: 返回底层轨迹中包含的时间步数量，便于评估和渲染逻辑按长度遍历。
        
        输入:
            无。
        输出:
            返回整型结果。
        """
        return len(self._trajectory)

    def is_empty(self) -> bool:
        """
        功能: 检查底层轨迹是否为空，供渲染和评估逻辑跳过无效对象。
        
        输入:
            无。
        输出:
            返回类型为 `bool` 的处理结果。
        """
        return self._trajectory.is_empty()

    def get_pose(self, idx: int) -> geometry.Pose:
        """
        功能: 读取底层轨迹在指定索引处的位姿，供指标计算和绘图逻辑按帧访问轨迹状态。
        
        输入:
            idx: 类型为 `int` 的输入参数。
        输出:
            返回类型为 `geometry.Pose` 的处理结果。
        """
        return self._trajectory.get_pose(idx)

    def interpolate_pose(self, at_us: int) -> geometry.Pose:
        """
        功能: 在指定时间戳上对底层轨迹做单点插值，返回该时刻的位姿供评估或可视化使用。
        
        输入:
            at_us: 类型为 `int` 的输入参数。
        输出:
            返回类型为 `geometry.Pose` 的处理结果。
        """
        return self._trajectory.interpolate_pose(at_us)

    def interpolate_poses_list(
        self, target_timestamps: np.ndarray
    ) -> list[geometry.Pose]:
        """
        功能: 针对一组目标时间戳批量插值底层轨迹，返回按时间顺序排列的位姿列表。
        
        输入:
            target_timestamps: 类型为 `np.ndarray` 的输入参数。
        输出:
            返回类型为 `list[geometry.Pose]` 的处理结果。
        """
        return self._trajectory.interpolate_poses_list(
            np.asarray(target_timestamps, dtype=np.uint64)
        )

    def interpolate(self, target_timestamps: np.ndarray) -> "RenderableTrajectory":
        """将轨迹插值到目标时间戳序列上。"""
        interp = self._trajectory.interpolate(
            np.asarray(target_timestamps, dtype=np.uint64)
        )
        return RenderableTrajectory.from_trajectory(interp, self.raabb)

    @staticmethod
    def from_grpc_with_aabb(
        traj: common_pb2.Trajectory, raabb: RAABB
    ) -> "RenderableTrajectory":
        """根据 grpc 轨迹和 AABB 创建带包围盒的可渲染轨迹。"""
        return RenderableTrajectory.from_trajectory(
            geometry.trajectory_from_grpc(traj), raabb
        )

    @staticmethod
    def from_trajectory(
        traj: geometry.Trajectory, raabb: RAABB
    ) -> "RenderableTrajectory":
        """根据普通轨迹和 AABB 创建带包围盒的可渲染轨迹。"""
        return RenderableTrajectory(
            timestamps_us=traj.timestamps_us,
            positions=traj.positions,
            quaternions=traj.quaternions,
            raabb=raabb,
        )

    @staticmethod
    def create_empty_with_bbox(raabb: RAABB) -> "RenderableTrajectory":
        """根据给定 AABB 创建一条空轨迹。"""
        return RenderableTrajectory.from_trajectory(
            geometry.Trajectory.create_empty(), raabb
        )

    def update_absolute(self, timestamp_us: int, pose: geometry.Pose) -> None:
        """以绝对坐标形式向轨迹追加一个新的位姿点。"""
        self._trajectory.update_absolute(timestamp_us, pose)

    def transform(
        self, transform: geometry.Pose, is_relative: bool = False
    ) -> "RenderableTrajectory":
        """使用给定位姿对轨迹及其包围盒做坐标变换。"""
        transformed = self._trajectory.transform(transform, is_relative)
        return RenderableTrajectory.from_trajectory(transformed, self.raabb)

    def interpolate_to_timestamps(
        self, ts_target: np.ndarray
    ) -> "RenderableTrajectory":
        """把轨迹插值到指定时间戳序列上。"""
        return self.interpolate(ts_target)

    @property
    def corners(self) -> np.ndarray:
        """根据位置、AABB 和 yaw 计算包围盒四个角点，形状为 `(T, 4, 2)`。"""
        positions = self.positions
        yaws = self.yaws
        cx = positions[..., 0]
        cy = positions[..., 1]
        cos = np.cos(yaws)
        sin = np.sin(yaws)
        length = self.raabb.size_x
        width = self.raabb.size_y
        dx = length / 2
        dy = width / 2

        assert cx.shape == cy.shape == cos.shape == sin.shape
        assert cx.ndim == 1

        corners = np.array(
            [
                # 从右上角开始，按顺时针顺序排列
                (cx + dx * cos - dy * sin, cy + dx * sin + dy * cos),
                (cx + dx * cos + dy * sin, cy + dx * sin - dy * cos),
                (cx - dx * cos + dy * sin, cy - dx * sin - dy * cos),
                (cx - dx * cos - dy * sin, cy - dx * sin + dy * cos),
            ]
        )

        return np.moveaxis(corners, -1, 0)  # 输出形状为 (T, 4, 2)

    def to_linestring(self) -> shapely.LineString:
        """把轨迹转换为 shapely `LineString`。"""
        if self.is_empty():
            return shapely.LineString()
        return shapely.LineString(self.positions[:, 0:2])

    def to_polygons(self) -> list[shapely.Polygon]:
        """根据包围盒角点生成 shapely 多边形列表。"""
        if self.is_empty():
            return [shapely.Polygon()]
        polygons = shapely.creation.polygons(self.corners)
        # 必须先做收缩，否则后续处理会破坏圆角效果
        if self.raabb.corner_radius_m > 0.0:
            polygons = [
                polygon.buffer(-self.raabb.corner_radius_m).buffer(
                    self.raabb.corner_radius_m
                )
                for polygon in polygons
            ]
        return polygons  # type: ignore

    def to_point(self) -> shapely.Point:
        """把轨迹转换为 shapely 点对象。

        该轨迹必须只包含一个时间戳。
        """
        if self.is_empty():
            return shapely.Point()
        positions = self.positions
        assert len(positions) == 1
        return shapely.Point(positions[0, 0], positions[0, 1])

    def _maybe_rounded_bumper_lines(
        self, lines: list[shapely.LineString]
    ) -> list[shapely.geometry.base.BaseGeometry] | list[shapely.LineString]:
        """
        功能: 根据包围盒圆角半径决定是否对 bumper 线段做圆角 buffer 处理，以匹配车辆前后保险杠的真实几何外形。
        
        输入:
            lines: 类型为 `list[shapely.LineString]` 的输入参数。
        输出:
            返回类型为 `list[shapely.geometry.base.BaseGeometry] | list[shapely.LineString]` 的处理结果。
        """
        if self.raabb.corner_radius_m == 0.0:
            return lines
        polygons = self.to_polygons()
        bumper_geom = [
            line.buffer(self.raabb.corner_radius_m).intersection(polygon)
            for line, polygon in zip(lines, polygons, strict=True)
        ]
        return bumper_geom

    def to_front_bumper_lines(
        self,
    ) -> list[shapely.geometry.base.BaseGeometry] | list[shapely.LineString]:
        """根据前保险杠两端角点生成 shapely 线段列表。"""
        if self.is_empty():
            return [shapely.LineString()]
        lines = shapely.creation.linestrings(self.corners[:, 0:2])
        return self._maybe_rounded_bumper_lines(lines)  # type: ignore

    def to_rear_bumper_lines(self) -> list[shapely.LineString | shapely.Polygon]:
        """根据后保险杠两端角点生成 shapely 线段列表。"""
        if self.is_empty():
            return [shapely.LineString()]
        lines = shapely.creation.linestrings(self.corners[:, 2:4])
        return self._maybe_rounded_bumper_lines(lines)  # type: ignore

    def get_polygon_at_time(self, time: int) -> shapely.Polygon:
        """
        功能: 根据给定时间戳插值轨迹姿态并生成对应的包围框 polygon，供碰撞和可视化逻辑按时刻取形状。
        
        输入:
            time: 类型为 `int` 的输入参数。
        输出:
            返回类型为 `shapely.Polygon` 的处理结果。
        """
        return self.interpolate_to_timestamps(np.array([time])).to_polygons()[0]

    def set_polygon_plot_style(
        self, fill_color: str | None = None, fill_alpha: float | None = None
    ) -> "RenderableTrajectory":
        """仅在需要绘制 polygon 时调用，用于设置 polygon 的绘图样式。"""
        if fill_color is not None:
            self.fill_color = fill_color
        if fill_alpha is not None:
            self.fill_alpha = fill_alpha
        return self

    def set_linestring_plot_style(
        self,
        name: str,
        linewidth: float,
        style: str,
        alpha: float,
        color: str | None = None,
        zorder: float | None = None,
    ) -> "RenderableTrajectory":
        """仅在需要绘制 linestring 时调用，用于设置线条绘图样式。"""
        if self.renderable_linestring is None:
            self.renderable_linestring = RenderableLineString(
                linestring=self.to_linestring(),
                name=name,
                linewidth=linewidth,
                style=style,
                alpha=alpha,
                color=color,
                zorder=zorder,
            )
        else:
            self.renderable_linestring.set_plot_style(
                name, linewidth, style, alpha, color, zorder
            )
        return self

    def remove_artists(self) -> None:
        """从坐标轴上移除已有 artist，供快速视频渲染反复复用。"""
        if self.polygon_artists is not None:
            for artist_list in self.polygon_artists.values():
                for artist in artist_list:
                    artist.remove()
            self.polygon_artists = None

    def render_linestring(self, ax: plt.Axes) -> dict[str, list[plt.Artist]]:
        """将轨迹渲染为线条；通常只应调用一次。"""
        assert (
            self.renderable_linestring is not None
        ), "Before rendering, you must call set_linestring_plot_style"
        return {self.renderable_linestring.name: self.renderable_linestring.render(ax)}

    def render_polygon_at_time(
        self,
        ax: plt.Axes,
        time: int,
    ) -> dict[str, list[plt.Artist]]:
        """将轨迹在指定时刻渲染为 polygon。

        可以被重复调用，以便把 polygon 更新到当前时间。
        """
        polygon = self.get_polygon_at_time(time)
        if self.polygon_artists is not None:
            self.polygon_artists["border"][0].set_data(
                polygon.exterior.xy[0],
                polygon.exterior.xy[1],
            )
            self.polygon_artists["fill"][0].set_xy(polygon.exterior.coords)
            return self.polygon_artists

        current_artists = {}
        current_artists["border"] = ax.plot(
            polygon.exterior.xy[0],
            polygon.exterior.xy[1],
            "k-",
            linewidth=1,
            alpha=0.5,
        )
        current_artists["fill"] = ax.fill(
            polygon.exterior.xy[0],
            polygon.exterior.xy[1],
            color=self.fill_color,
            alpha=self.fill_alpha,
        )
        self.polygon_artists = current_artists
        return current_artists


@dataclasses.dataclass
class DriverResponseAtTime:
    """表示某个时刻的 driver 响应。

    `now_time_us` 表示响应产生时的时间；
    `time_query_us` 表示该响应所预测对应的目标时间。
    """

    now_time_us: int
    time_query_us: int
    # `driver_responses` 和 `sampled_driver_trajectories` 已经转换到 AABB 坐标系；
    # 外层列表按时间步展开。
    selected_trajectory: RenderableTrajectory
    # 外层列表按时间步展开，每个元素内部是一组采样轨迹
    sampled_trajectories: list[RenderableTrajectory]
    # 安全监控是否处于安全状态（未触发）
    safety_monitor_safe: Optional[bool] = None
    # driver debug 信息中的指令名称（例如 "LEFT"、"RIGHT"、"STRAIGHT"）
    command_name: Optional[str] = None
    # driver debug 信息中的可选 reasoning 文本
    reasoning_text: Optional[str] = None

    @staticmethod
    def _extract_debug_extra(driver_response: DriveResponse) -> dict | None:
        """从 driver 响应中提取并反序列化 debug `extra` 字典。

        参数:
            driver_response: 包含 `unstructured_debug_info` 字节串的 `DriveResponse`。

        返回:
            若存在且格式合法，则返回反序列化后的字典；否则返回 `None`。
        """
        try:
            dbg_bytes = driver_response.debug_info.unstructured_debug_info
            if not dbg_bytes:
                # 这里只记 info，因为这个分支触发频率很高
                logger.info("No unstructured debug info found")
                return None
            extra = pickle.loads(dbg_bytes)
            if isinstance(extra, dict):
                return extra
            logger.warning(
                "Expected dict in unstructured_debug_info, got %s", type(extra)
            )
            return None
        except Exception as exc:  # pragma: no cover - 防御性处理，理论上很少触发
            logger.warning(
                "Failed to parse unstructured debug info for driver: %s", exc
            )
            return None

    @staticmethod
    def _parse_recovery_info(
        extra: dict | None, num_sampled: int
    ) -> tuple[bool, int | None]:
        """解析恢复策略是否激活，以及被选中的采样轨迹索引。

        参数:
            extra: debug 字典（即 `_extract_debug_extra` 的输出）。
            num_sampled: 采样轨迹数量，用于校验 `select_ix` 是否有效。

        返回:
            二元组 `(recovery_active, select_ix_when_recovery_active)`：
            如果存在 recovery 轨迹，则 `recovery_active` 为 `True`；
            `select_ix_when_recovery_active` 则是校验后的索引，或 `None`。
        """

        if extra is None or extra.get("recovery_trajectory") is None:
            return False, None

        sel_ix = extra.get("select_ix")
        if isinstance(sel_ix, int) and 0 <= sel_ix < num_sampled:
            return True, sel_ix
        logger.warning("Recovery active but invalid index")
        return True, None

    @staticmethod
    def _apply_plot_styles(
        selected_traj: "RenderableTrajectory",
        sampled_trajs: list["RenderableTrajectory"],
        recovery_active: bool,
        sel_ix_when_recovery_active: int | None,
    ) -> None:
        """根据 recovery 状态为轨迹分配颜色、线宽、透明度和 z-order。"""

        selected_traj.set_linestring_plot_style(
            name="selected_trajectory",
            linewidth=3.5 if recovery_active else 3.0,
            style="-",
            alpha=1.0,
            color="red" if recovery_active else "orange",
            zorder=12 if recovery_active else 11,
        )

        for idx, st in enumerate(sampled_trajs):
            if recovery_active and idx == sel_ix_when_recovery_active:
                color, linewidth, alpha, z = "orange", 3.0, 1.0, 11
            else:
                color, linewidth, alpha, z = "blue", 2.0, 0.5, 5

            st.set_linestring_plot_style(
                name=f"sampled_trajectory_{idx}",
                linewidth=linewidth,
                style="-",
                alpha=alpha,
                color=color,
                zorder=z,
            )

    @staticmethod
    def from_drive_response(
        driver_response: DriveResponse,
        now_time_us: int,
        query_time_us: int,
        ego_raabb: RAABB,
        ego_coords_rig_to_aabb_center: geometry.Pose,
    ) -> "DriverResponseAtTime":
        """辅助函数：根据 `DriveResponse` 构造 `DriverResponseAtTime`。"""
        safety_monitor_safe = None
        command_name = None
        reasoning_text = None
        extra = DriverResponseAtTime._extract_debug_extra(driver_response)
        if extra is not None:
            if "safe_trajectory" in extra:
                safety_monitor_safe = extra["safe_trajectory"]
            if "command_name" in extra:
                command_name = extra["command_name"]
            if "reasoning_text" in extra:
                reasoning_text = extra["reasoning_text"]

        # 被选中的主轨迹
        selected_traj = RenderableTrajectory.from_grpc_with_aabb(
            driver_response.trajectory, ego_raabb
        ).transform(ego_coords_rig_to_aabb_center, is_relative=True)

        # 采样轨迹集合
        sampled_trajs = [
            RenderableTrajectory.from_grpc_with_aabb(t, ego_raabb).transform(
                ego_coords_rig_to_aabb_center, is_relative=True
            )
            for t in driver_response.debug_info.sampled_trajectories
        ]

        recovery_active, sel_ix_when_recovery_active = (
            DriverResponseAtTime._parse_recovery_info(extra, len(sampled_trajs))
        )

        # 应用颜色和 z-order 样式
        DriverResponseAtTime._apply_plot_styles(
            selected_traj,
            sampled_trajs,
            recovery_active,
            sel_ix_when_recovery_active,
        )

        return DriverResponseAtTime(
            now_time_us=now_time_us,
            time_query_us=query_time_us,
            selected_trajectory=selected_traj,
            sampled_trajectories=sampled_trajs,
            safety_monitor_safe=safety_monitor_safe,
            command_name=command_name,
            reasoning_text=reasoning_text,
        )


@dataclasses.dataclass
class DriverResponses:
    """表示全时间轴上的 driver 响应集合。

    成员说明：
        * `ego_coords_rig_to_aabb_center`: AABB 中心在 rig 坐标系下的位姿。
            构造 `DriverResponseAtTime` 时会用到。
        * `ego_trajectory_local`: 局部坐标系下的 ego 轨迹，包含 RAABB。
        * `timestamps_us`: 响应被预测出来时的时间戳列表。
        * `query_times_us`: 响应对应预测目标时刻的时间戳列表。
        * `per_timestep_driver_responses`: `DriverResponseAtTime` 列表。
        * `artists`: driver 响应对应的 artist。用于视频时会反复更新这些 artist，
            以捕获最新的 driver 响应画面。
    """

    ego_coords_rig_to_aabb_center: geometry.Pose
    ego_trajectory_local: RenderableTrajectory

    @property
    def ego_raabb(self) -> RAABB:
        """从 `ego_trajectory_local` 派生得到的 EGO RAABB。"""
        return self.ego_trajectory_local.raabb

    timestamps_us: list[int] = dataclasses.field(default_factory=list)
    query_times_us: list[int] = dataclasses.field(default_factory=list)
    per_timestep_driver_responses: list[DriverResponseAtTime] = dataclasses.field(
        default_factory=list
    )
    artists: dict[str, list[plt.Artist]] | None = None
    camera_artists_by_ax: dict[int, dict[str, list[plt.Artist] | plt.Artist | None]] = (
        dataclasses.field(default_factory=dict)
    )

    def add_drive_response(
        self, driver_response: DriveResponse, now_time_us: int, query_time_us: int
    ) -> None:
        """在解析 ASL 时向集合中追加一条 driver 响应。"""
        assert (
            len(self.timestamps_us) == 0 or query_time_us > self.timestamps_us[-1]
        ), "Driver responses must be added in chronological order"
        if len(driver_response.trajectory.poses) == 0:
            # 前几个时间步里出现空轨迹是正常现象
            return
        self.timestamps_us.append(now_time_us)
        self.query_times_us.append(query_time_us)
        self.per_timestep_driver_responses.append(
            DriverResponseAtTime.from_drive_response(
                driver_response,
                now_time_us,
                query_time_us,
                self.ego_raabb,
                self.ego_coords_rig_to_aabb_center,
            )
        )

    def render_at_time(
        self,
        ax: plt.Axes,
        time: int,
        which_time: Literal["now", "query"] = "now",
    ) -> dict[str, list[plt.Artist]]:
        """在指定时刻渲染 driver 响应。

        该函数可以被重复调用，以便把 driver 响应更新到当前时间。
        `which_time` 用来声明传入的 `time` 是 query 时间还是预测生成时间。
        """
        driver_response_at_time = self.get_driver_response_for_time(time, which_time)
        if driver_response_at_time is None:
            return {}
        # 样式信息已经编码在各个 `RenderableTrajectory` 内部
        if self.artists is not None:
            # 更新几何形状；如果 recovery 状态发生切换，也同步更新样式
            sel_artist = self.artists["selected_trajectory_artist"][0]
            sel_ls = driver_response_at_time.selected_trajectory.renderable_linestring
            sel_positions = np.asarray(
                driver_response_at_time.selected_trajectory.positions
            )
            sel_artist.set_data(
                sel_positions[:, 0],
                sel_positions[:, 1],
            )
            sel_artist.set_color(sel_ls.color)
            sel_artist.set_linewidth(sel_ls.linewidth)
            sel_artist.set_alpha(sel_ls.alpha)
            if sel_ls.zorder is not None:
                sel_artist.set_zorder(sel_ls.zorder)

            for sampled_trajectory, artist in zip(
                driver_response_at_time.sampled_trajectories,
                self.artists["sampled_trajectory_artists"],
                strict=True,
            ):
                samp_positions = sampled_trajectory.positions
                artist.set_data(
                    samp_positions[:, 0],
                    samp_positions[:, 1],
                )
                samp_ls = sampled_trajectory.renderable_linestring
                artist.set_color(samp_ls.color)
                artist.set_linewidth(samp_ls.linewidth)
                artist.set_alpha(samp_ls.alpha)
                if samp_ls.zorder is not None:
                    artist.set_zorder(samp_ls.zorder)

            return self.artists

        # 首次渲染时直接调用各条轨迹自己的 render 方法创建 artist。
        current_artists: dict[str, list[plt.Artist]] = {}

        # 渲染当前被选中的主轨迹。
        current_artists["selected_trajectory_artist"] = (
            driver_response_at_time.selected_trajectory.render_linestring(ax)[
                "selected_trajectory"
            ]
        )

        # 渲染采样得到的候选轨迹集合。
        current_artists["sampled_trajectory_artists"] = []
        for st in driver_response_at_time.sampled_trajectories:
            art = st.render_linestring(ax)[st.renderable_linestring.name]
            current_artists["sampled_trajectory_artists"].extend(art)

        self.artists = current_artists
        return self.artists

    def render_on_camera(
        self,
        ax: plt.Axes,
        projector: "CameraProjector",
        time: int,
        which_time: Literal["now", "query"] = "now",
    ) -> list[plt.Artist]:
        """把 planner 轨迹投影并绘制到相机视角坐标轴上。"""
        driver_response_at_time = self.get_driver_response_for_time(
            time, which_time=which_time
        )
        artists = self.camera_artists_by_ax.setdefault(
            id(ax), {"selected": None, "sampled": []}
        )

        overlay_artists: list[plt.Artist] = []

        def _to_rig(traj: RenderableTrajectory) -> RenderableTrajectory:
            """把存储在 AABB 坐标系下的轨迹还原到当前 rig 坐标系。"""
            # 日志里保存的响应轨迹是 local->aabb，需要先去掉 AABB 中心平移，恢复成 local->rig。
            traj_rig = traj.transform(
                self.ego_coords_rig_to_aabb_center.inverse(), is_relative=True
            )
            # ego 位姿同样按 local->aabb 记录，因此也要先转回 local->rig，
            # 再左乘其逆，把规划点表达成当前 ego rig 坐标系。
            ego_pose_local_aabb = self.ego_trajectory_local.interpolate_pose(time)
            ego_pose_local_rig = (
                ego_pose_local_aabb @ self.ego_coords_rig_to_aabb_center.inverse()
            )
            rig_traj = traj_rig.transform(
                ego_pose_local_rig.inverse(), is_relative=False
            )
            rig_traj.renderable_linestring = traj.renderable_linestring
            return rig_traj

        def _upsert_line(
            artist: plt.Artist | None,
            pixels: np.ndarray,
            color: str,
            linewidth: float,
            alpha: float,
        ) -> plt.Artist | None:
            """
            功能: 更新已有折线 artist 的数据与样式；如果目标 artist 不存在，则创建新折线并加入渲染列表。
            
            输入:
                artist: 类型为 `plt.Artist | None` 的输入参数。
                pixels: 类型为 `np.ndarray` 的输入参数。
                color: 类型为 `str` 的输入参数。
                linewidth: 类型为 `float` 的输入参数。
                alpha: 类型为 `float` 的输入参数。
            输出:
                返回类型为 `plt.Artist | None` 的处理结果。
            """
            if pixels.shape[0] < 2:
                if artist is not None:
                    artist.set_data([], [])
                    artist.set_alpha(0.0)
                return artist
            if artist is None:
                artist = ax.plot(
                    pixels[:, 0],
                    pixels[:, 1],
                    "-",
                    color=color,
                    linewidth=linewidth,
                    alpha=alpha,
                )[0]
            else:
                artist.set_data(pixels[:, 0], pixels[:, 1])
                artist.set_color(color)
                artist.set_linewidth(linewidth)
                artist.set_alpha(alpha)
            return artist

        if driver_response_at_time is None:
            if artists["selected"] is not None:
                artists["selected"].set_data([], [])
                artists["selected"].set_alpha(0.0)
                overlay_artists.append(artists["selected"])
            for art in artists["sampled"]:
                art.set_data([], [])
                art.set_alpha(0.0)
                overlay_artists.append(art)
            return overlay_artists

        sel_ls = driver_response_at_time.selected_trajectory.renderable_linestring
        sel_rig = _to_rig(driver_response_at_time.selected_trajectory)
        sel_pixels, _ = projector.project_points(sel_rig.positions[:, :3])
        artists["selected"] = _upsert_line(
            artists["selected"],
            sel_pixels,
            sel_ls.color,
            sel_ls.linewidth,
            sel_ls.alpha,
        )
        if artists["selected"] is not None:
            overlay_artists.append(artists["selected"])

        needed = len(driver_response_at_time.sampled_trajectories)
        while len(artists["sampled"]) < needed:
            artists["sampled"].append(ax.plot([], [], "-")[0])
        while len(artists["sampled"]) > needed:
            extra = artists["sampled"].pop()
            extra.remove()

        for traj, artist in zip(
            driver_response_at_time.sampled_trajectories,
            artists["sampled"],
            strict=True,
        ):
            ls = traj.renderable_linestring
            rig_traj = _to_rig(traj)
            pixels, _ = projector.project_points(rig_traj.positions[:, :3])
            updated = _upsert_line(
                artist,
                pixels,
                ls.color,
                ls.linewidth,
                ls.alpha,
            )
            if updated is not None:
                overlay_artists.append(updated)

        return overlay_artists

    def get_driver_response_for_time(
        self, time: int, which_time: Literal["now", "query"] = "now"
    ) -> DriverResponseAtTime | None:
        """返回指定查询时刻对应的 driver 响应。

        注意这里返回的是“查询时间对应的响应内容”，而不是“该响应实际被预测出来的时刻”。
        """
        timestamps_to_search = (
            self.timestamps_us if which_time == "now" else self.query_times_us
        )
        idx = np.searchsorted(timestamps_to_search, time)
        # 边界情况：最后一个时间戳可能还没有对应的响应。
        if (
            which_time == "now"
            and idx == len(timestamps_to_search)
            and time == self.query_times_us[-1]
        ):
            return None
        # 查询时间过早，此时还没有收到对应响应。
        if (
            timestamps_to_search[idx] != time
            and not timestamps_to_search[0] < time < timestamps_to_search[-1]
        ):
            return None
        assert (
            timestamps_to_search[idx] == time
        ), f"{time=} not {timestamps_to_search=}, interpolation is not supported."
        return self.per_timestep_driver_responses[idx]


@dataclasses.dataclass
class ActorPolygonsAtTime:
    """保存某个时间点上所有 actor 的多边形表示，并附带 STRtree 索引。

    包含的核心字段有：
        * `bbox_polygons`: 每个 agent 的包围盒多边形
        * `yaws`: 每个 agent 的航向角
        * `front_bumper_lines`: 每个 agent 的前保险杠线段
        * `rear_bumper_lines`: 每个 agent 的后保险杠线段
        * `agent_ids`: agent 标识列表
        * `str_tree`: 面向包围盒多边形构建的 STRtree 空间索引
        * `timestamp_us`: 当前快照对应的微秒时间戳
    """

    # 当前时刻所有 agent 的包围盒多边形列表。
    bbox_polygons: list[shapely.Polygon]
    yaws: list[float]
    front_bumper_lines: list[shapely.LineString] | list[shapely.Polygon]
    rear_bumper_lines: list[shapely.LineString] | list[shapely.Polygon]
    agent_ids: list[str]
    str_tree: shapely.STRtree
    timestamp_us: int

    @staticmethod
    def from_actor_trajectories(
        actor_trajectories: dict[str, RenderableTrajectory],
        time: int,
    ) -> "ActorPolygonsAtTime":
        """根据各 actor 轨迹在指定时刻生成 `ActorPolygonsAtTime`。"""
        bbox_polygons = []
        front_bumper_lines = []
        rear_bumper_lines = []
        agent_ids = []
        yaws = []
        for agent_id, agent_traj in actor_trajectories.items():
            if int(time) in agent_traj.time_range_us:
                agent_ids.append(agent_id)
                interpolated_trajectory = agent_traj.interpolate_to_timestamps(
                    np.array([time])
                )
                bbox_polygons.append(interpolated_trajectory.to_polygons()[0])
                front_bumper_lines.append(
                    interpolated_trajectory.to_front_bumper_lines()[0]
                )
                rear_bumper_lines.append(
                    interpolated_trajectory.to_rear_bumper_lines()[0]
                )
                yaws.append(float(interpolated_trajectory.yaws[0]))
        return ActorPolygonsAtTime(
            bbox_polygons=bbox_polygons,
            yaws=yaws,
            front_bumper_lines=front_bumper_lines,
            rear_bumper_lines=rear_bumper_lines,
            agent_ids=agent_ids,
            str_tree=shapely.STRtree(bbox_polygons),
            timestamp_us=time,
        )

    def get_agent_for_idx(self, idx: int) -> str:
        """根据索引返回对应的 agent_id。"""
        return self.agent_ids[idx]

    def get_idx_for_agent(self, agent_id: str) -> int:
        """根据 agent_id 返回其在内部列表中的索引。"""
        return self.agent_ids.index(agent_id)

    def get_polygon_for_agent(self, agent_id: str) -> shapely.Polygon:
        """返回指定 agent 的包围盒多边形。"""
        return self.bbox_polygons[self.get_idx_for_agent(agent_id)]

    def get_yaw_for_agent(self, agent_id: str) -> float:
        """返回指定 agent 的航向角。"""
        return self.yaws[self.get_idx_for_agent(agent_id)]

    def get_front_bumper_line_for_agent(self, agent_id: str) -> shapely.LineString:
        """返回指定 agent 的前保险杠线段。"""
        return self.front_bumper_lines[self.get_idx_for_agent(agent_id)]

    def get_rear_bumper_line_for_agent(self, agent_id: str) -> shapely.LineString:
        """返回指定 agent 的后保险杠线段。"""
        return self.rear_bumper_lines[self.get_idx_for_agent(agent_id)]

    def get_polygons_in_radius(
        self, center: shapely.Point, radius: float
    ) -> tuple[list[shapely.Polygon], list[str]]:
        """查询指定半径范围内的多边形及其 agent_id。"""
        indices = self.str_tree.query(center.buffer(radius), "intersects")
        return [self.bbox_polygons[i] for i in indices], [
            self.agent_ids[i] for i in indices
        ]

    def render(
        self,
        ax: plt.Axes,
        old_agent_artists: dict[str, list[plt.Artist]],
        center: shapely.Point | None = None,
        max_dist: float | None = None,
        only_agents: list[str] | None = None,
    ) -> dict[str, list[plt.Artist]]:
        """渲染当前时刻的 actor 多边形。

        该方法可以被反复调用，用于随着时间推进更新多边形 artist。

        参数:
            `ax`: 绘图坐标轴。
            `old_agent_artists`: 上一时刻已渲染的 artist 字典。
            `center`: 查询中心点；若提供，则配合 `max_dist` 使用 STRtree 做局部绘制。
            `max_dist`: 最大渲染半径，仅在提供 `center` 时有效。
            `only_agents`: 若提供，则只渲染指定 agent；此时不能再同时传入
                `center` 和 `max_dist`。

        返回:
            每个 agent 对应的新 artist 字典。
        """
        new_agent_artists = {}
        assert (
            only_agents is None or max_dist is None
        ), "only_agents and max_dist cannot both be provided."
        assert (
            max_dist is None or center is not None
        ), "center must be provided if max_dist is provided"
        if only_agents is not None:
            polygons, agent_ids = zip(
                *(
                    (polygon, agent_id)
                    for polygon, agent_id in zip(self.bbox_polygons, self.agent_ids)
                    if agent_id in only_agents
                )
            )
        else:
            polygons, agent_ids = (
                (self.bbox_polygons, self.agent_ids)
                if max_dist is None
                else self.get_polygons_in_radius(center, max_dist)
            )

        for polygon, agent_id in zip(polygons, agent_ids, strict=True):
            if agent_id in old_agent_artists:
                old_agent_artists[agent_id][0].set_data(
                    polygon.exterior.xy[0], polygon.exterior.xy[1]
                )
                old_agent_artists[agent_id][1].set_xy(polygon.exterior.coords)
                new_agent_artists[agent_id] = old_agent_artists[agent_id]
            else:
                new_artists = []
                new_artists.extend(
                    ax.plot(
                        polygon.exterior.xy[0],
                        polygon.exterior.xy[1],
                        "k-",
                        linewidth=1,
                    )
                )
                new_artists.extend(
                    ax.fill(
                        polygon.exterior.xy[0],
                        polygon.exterior.xy[1],
                        color="k" if agent_id != "EGO" else "limegreen",
                        alpha=0.1 if agent_id != "EGO" else 0.3,
                    )
                )
                new_agent_artists[agent_id] = new_artists

        # 把本帧不再使用的旧 artist 从坐标轴上移除。
        for agent_artist in list(
            set(old_agent_artists.keys()) - set(new_agent_artists.keys())
        ):
            for artist in old_agent_artists[agent_artist]:
                artist.remove()
        return new_agent_artists


@dataclasses.dataclass
class ActorPolygons:
    """保存全时间轴上的 actor 多边形快照。

    同时负责在渲染过程中复用和更新 artist。
    """

    # 所有时间点对应的 actor 多边形快照列表。
    timestamps_us: np.ndarray
    per_timestep_polygons: list[ActorPolygonsAtTime]
    currently_rendered_agent_ids: np.ndarray = dataclasses.field(
        default_factory=lambda: np.array([])
    )
    artists: dict[str, list[plt.Artist]] = dataclasses.field(default_factory=dict)

    @staticmethod
    def from_actor_trajectories(
        actor_trajectories: dict[str, RenderableTrajectory],
    ) -> "ActorPolygons":
        """根据 actor 轨迹构建全时间轴的 `ActorPolygons`。"""
        timestamps_us = actor_trajectories["EGO"].timestamps_us
        per_timestep_polygons = []
        for time in timestamps_us:
            per_timestep_polygons.append(
                ActorPolygonsAtTime.from_actor_trajectories(
                    actor_trajectories,
                    time,
                )
            )
        return ActorPolygons(timestamps_us, per_timestep_polygons)

    def get_polygons_at_time(self, time: int) -> ActorPolygonsAtTime:
        """返回指定时刻对应的 `ActorPolygonsAtTime`。"""
        idx = np.searchsorted(self.timestamps_us, time)
        assert (
            self.timestamps_us[idx] == time
        ), f"{time=} not {self.timestamps_us=}, interpolation is not supported."
        return self.per_timestep_polygons[idx]

    def get_polygon_for_agent_at_time(
        self, agent_id: str, time: int
    ) -> shapely.Polygon:
        """返回指定 agent 在给定时刻的包围盒多边形。"""
        return self.get_polygons_at_time(time).get_polygon_for_agent(agent_id)

    def get_yaw_for_agent_at_time(self, agent_id: str, time: int) -> float:
        """返回指定 agent 在给定时刻的航向角。"""
        return self.get_polygons_at_time(time).get_yaw_for_agent(agent_id)

    def render_at_time(
        self,
        ax: plt.Axes,
        time: int,
        center: shapely.Point | None = None,
        max_dist: float | None = None,
        only_agents: list[str] | None = None,
    ) -> dict[str, list[plt.Artist]]:
        """渲染指定时刻的 actor 多边形。

        该接口通常在视频逐帧更新时反复调用，用来把显示内容推进到当前时间。

        参数:
            `ax`: 绘图坐标轴。
            `time`: 当前要渲染的时间戳。
            `center`: 局部渲染中心点。
            `max_dist`: 局部渲染半径，仅在提供 `center` 时有效。
            `only_agents`: 若提供，则只渲染指定 actor。

        返回:
            每个 agent 对应的 artist 字典。
        """
        polygons_at_time = self.get_polygons_at_time(time)
        self.artists = polygons_at_time.render(
            ax, self.artists, center, max_dist, only_agents
        )
        return self.artists

    def set_axis_limits_around_agent(
        self,
        ax: plt.Axes,
        agent_id: str,
        time: int,
        cfg: EvalConfig,
        axis_transform: transforms.Affine2D | None = None,
    ) -> shapely.Point:
        """围绕指定 agent 设置坐标轴显示范围。

        参数:
            ax: 需要设置范围的坐标轴。
            agent_id: 作为视野中心参考的 agent。
            time: 查询 agent 位置的时刻。
            cfg: 评估配置，至少需要提供
                `video.map_video.map_radius_m` 和 `video.map_video.ego_loc`。
            axis_transform: 作用在坐标轴上的仿射变换，例如让 ego 始终朝上。

        返回:
            数据坐标系下最终使用的中心点。
        """
        padding = cfg.video.map_video.map_radius_m
        loc = cfg.video.map_video.ego_loc
        if axis_transform is None:
            axis_transform = transforms.Affine2D()
        agent_polygon = self.get_polygon_for_agent_at_time(agent_id, time)
        # (2, 1) -> (2,)
        image_center_xy = np.array(agent_polygon.centroid.xy).squeeze()

        if loc == "bottom_center":
            delta_xy_in_ego_frame = (padding * (1 - BOTTOM_CENTER_EGO_LOC_FACTOR), 0)
        else:
            delta_xy_in_ego_frame = (0, 0)
        yaw = self.get_yaw_for_agent_at_time(agent_id, time)
        delta_xy_in_axis_frame = (
            transforms.Affine2D().rotate(yaw).transform(delta_xy_in_ego_frame)
        )
        image_center_xy += delta_xy_in_axis_frame
        x, y = axis_transform.transform(image_center_xy)

        ax.set_xlim(x - padding, x + padding)
        ax.set_ylim(y - padding, y + padding)

        return shapely.Point(image_center_xy)


@dataclasses.dataclass
class CameraCalibration:
    """保存单路相机的标定信息。"""

    logical_id: str
    intrinsics: CameraSpec
    rig_to_camera: geometry.Pose

    @staticmethod
    def from_available_camera(
        available_camera: AvailableCamerasReturn.AvailableCamera,
    ) -> "CameraCalibration":
        """根据 `AvailableCamera` proto 构造相机标定对象。"""
        intrinsics = CameraSpec()
        intrinsics.CopyFrom(available_camera.intrinsics)
        return CameraCalibration(
            logical_id=available_camera.logical_id,
            intrinsics=intrinsics,
            rig_to_camera=geometry.pose_from_grpc(available_camera.rig_to_camera),
        )


MIN_DEPTH_M = 1e-3


@dataclasses.dataclass
class CameraProjector:
    """利用相机标定把 rig 坐标系下的 3D 点投影到像素坐标。"""

    calibration: CameraCalibration
    actual_resolution: tuple[int, int] | None = None
    _param_kind: str = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        """
        功能: 在数据类初始化完成后补齐派生状态。
        
        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self._param_kind = self.calibration.intrinsics.WhichOneof("camera_param")
        # 在日志里 `rig_to_camera` 实际上更接近 camera->rig，因此这里显式保留其逆矩阵。
        self._rig_to_cam = self.calibration.rig_to_camera.as_se3()  # (4,4)
        self._cam_to_rig = np.linalg.inv(self._rig_to_cam)
        if self._param_kind in ["opencv_pinhole_param", "opencv_fisheye_param"]:
            self._init_pinhole_like()
        elif self._param_kind == "ftheta_param":
            self._init_ftheta()
        else:
            raise ValueError(
                f"Camera model {self._param_kind} not supported for projection "
                f"(camera {self.calibration.logical_id})"
            )
        self._maybe_scale_intrinsics()

    def _init_pinhole_like(self) -> None:
        """初始化 pinhole / fisheye 相机参数，当前忽略畸变项。"""
        if self._param_kind == "opencv_fisheye_param":
            logger.warning(
                "Using pinhole approximation for camera %s; distortion ignored",
                self.calibration.logical_id,
            )
        param = self.calibration.intrinsics.opencv_pinhole_param
        self.fx = param.focal_length_x
        self.fy = param.focal_length_y
        self.cx = param.principal_point_x
        self.cy = param.principal_point_y
        self.img_w = int(self.calibration.intrinsics.resolution_w)
        self.img_h = int(self.calibration.intrinsics.resolution_h)

    def _init_ftheta(self) -> None:
        """初始化 f-theta 相机的投影参数。"""
        intr = self.calibration.intrinsics.ftheta_param
        self._angle_to_pix = np.asarray(intr.angle_to_pixeldist_poly, dtype=float)
        if self._angle_to_pix.size == 0:
            raise ValueError(
                f"F-theta calibration missing angle_to_pixeldist_poly "
                f"(camera {self.calibration.logical_id})"
            )
        self._pix_to_angle = np.asarray(intr.pixeldist_to_angle_poly, dtype=float)
        self._ftheta_cx = intr.principal_point_x
        self._ftheta_cy = intr.principal_point_y
        self._ftheta_max_angle = intr.max_angle if intr.max_angle > 0 else None
        if intr.HasField("linear_cde"):
            linear_c = intr.linear_cde.linear_c
            linear_d = intr.linear_cde.linear_d
            linear_e = intr.linear_cde.linear_e
        else:
            linear_c, linear_d, linear_e = 1.0, 0.0, 0.0
        self._ftheta_linear_matrix = np.array(
            [[linear_c, linear_d], [linear_e, 1.0]], dtype=float
        )
        self.img_w = int(self.calibration.intrinsics.resolution_w)
        self.img_h = int(self.calibration.intrinsics.resolution_h)

    def _maybe_scale_intrinsics(self) -> None:
        """若实际图像分辨率与标定不一致，则按比例缩放内参。"""
        if self.actual_resolution is None:
            return
        actual_w, actual_h = self.actual_resolution
        if actual_w == self.img_w and actual_h == self.img_h:
            return
        sx = actual_w / self.img_w
        sy = actual_h / self.img_h
        if self._param_kind in ["opencv_pinhole_param", "opencv_fisheye_param"]:
            self.fx *= sx
            self.fy *= sy
            self.cx *= sx
            self.cy *= sy
            self.img_w = int(actual_w)
            self.img_h = int(actual_h)
        elif self._param_kind == "ftheta_param":
            self._ftheta_cx *= sx
            self._ftheta_cy *= sy
            scale = (sx + sy) * 0.5
            self._angle_to_pix *= scale
            self.img_w = int(actual_w)
            self.img_h = int(actual_h)

    def _rig_to_camera(
        self, points_rig: np.ndarray, transform: np.ndarray
    ) -> np.ndarray:
        """把 rig 坐标系下的 `(N, 3)` 点变换到相机坐标系。"""
        rot = transform[:3, :3]
        trans = transform[:3, 3]
        return (rot @ points_rig.T).T + trans

    def project_points(self, points_rig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """把 rig 坐标系点集投影到像素坐标。

        返回:
            `pixels`: `(M, 2)` 形状的有效像素坐标。
            `mask`: 长度为 `N` 的布尔掩码，表示哪些输入点投影有效。
        """
        if points_rig.size == 0:
            return np.empty((0, 2)), np.zeros((0,), dtype=bool)

        pixels_pref, mask_pref = self._project_points_with_transform(
            points_rig, self._cam_to_rig
        )
        return pixels_pref, mask_pref

    def _project_points_with_transform(
        self, points_rig: np.ndarray, transform: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        功能: 根据相机模型选择 pinhole 或 f-theta 投影分支，把 3D 点从 rig 坐标转换到图像像素坐标。
        
        输入:
            points_rig: 类型为 `np.ndarray` 的输入参数。
            transform: 类型为 `np.ndarray` 的输入参数。
        输出:
            返回类型为 `tuple[np.ndarray, np.ndarray]` 的处理结果。
        """
        if self._param_kind == "ftheta_param":
            return self._project_points_ftheta(points_rig, transform)
        return self._project_points_pinhole(points_rig, transform)

    def _project_points_pinhole(
        self,
        points_rig: np.ndarray,
        transform: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        功能: 使用 pinhole 相机内外参批量投影 3D 点，并返回像素坐标及可见性掩码。
        
        输入:
            points_rig: 类型为 `np.ndarray` 的输入参数。
            transform: 类型为 `np.ndarray` 的输入参数。
        输出:
            返回类型为 `tuple[np.ndarray, np.ndarray]` 的处理结果。
        """
        pts_cam = self._rig_to_camera(points_rig, transform)
        x, y, z = pts_cam[:, 0], pts_cam[:, 1], pts_cam[:, 2]
        valid = z > MIN_DEPTH_M
        if not np.any(valid):
            return np.empty((0, 2)), valid

        xu = x[valid] / z[valid]
        yu = y[valid] / z[valid]
        u = self.fx * xu + self.cx
        v = self.fy * yu + self.cy

        in_frame = (u >= 0) & (u < self.img_w) & (v >= 0) & (v < self.img_h)
        # 这里不过滤画面边界外的点，后续由坐标轴范围自行裁剪；仅保留深度/FOV 过滤。
        in_frame[:] = True

        mask = np.zeros_like(valid)
        mask_indices = np.flatnonzero(valid)
        mask[mask_indices[in_frame]] = True

        pixels = np.stack([u[in_frame], v[in_frame]], axis=-1)
        return pixels, mask

    def _project_points_ftheta(
        self,
        points_rig: np.ndarray,
        transform: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """使用 f-theta 的 `theta -> radius` 多项式完成投影。"""
        pts_cam = self._rig_to_camera(points_rig, transform)
        x, y, z = pts_cam[:, 0], pts_cam[:, 1], pts_cam[:, 2]
        xy_norm = np.hypot(x, y)

        theta = np.zeros_like(xy_norm)
        positive_z = z > MIN_DEPTH_M
        theta[positive_z] = np.arctan2(xy_norm[positive_z], z[positive_z])

        if self._ftheta_max_angle is not None:
            within_fov = theta <= self._ftheta_max_angle + 1e-6
        else:
            within_fov = positive_z

        radii = np.polynomial.polynomial.polyval(theta, self._angle_to_pix)
        with np.errstate(divide="ignore", invalid="ignore"):
            scales = np.divide(
                radii, xy_norm, out=np.zeros_like(radii), where=xy_norm > 1e-9
            )

        offsets = np.stack([x, y], axis=-1) * scales[:, None]
        pixel_offsets = offsets @ self._ftheta_linear_matrix.T
        u = pixel_offsets[:, 0] + self._ftheta_cx
        v = pixel_offsets[:, 1] + self._ftheta_cy

        in_frame = np.ones_like(u, dtype=bool)

        valid = positive_z & within_fov & in_frame
        mask = valid
        pixels = np.stack([u[mask], v[mask]], axis=-1)
        return pixels, mask

    def project_trajectory(self, trajectory: RenderableTrajectory) -> np.ndarray:
        """把整条轨迹投影到像素空间，返回 `(M, 2)` 像素坐标。"""
        if trajectory.is_empty():
            return np.empty((0, 2))
        pixels, _ = self.project_points(trajectory.positions[:, :3])
        return pixels

    def project_trajectories(
        self, trajectories: Iterable[RenderableTrajectory]
    ) -> list[np.ndarray]:
        """批量投影多条轨迹。"""
        return [self.project_trajectory(traj) for traj in trajectories]


@dataclasses.dataclass
class Camera:
    """保存单路相机在全时间轴上的图像数据，并管理其渲染 artist。"""

    logical_id: str
    timestamps_us: list[int]
    images_bytes_list: list[bytes]
    artist: mpimg.AxesImage | None = None

    @staticmethod
    def create_empty(id: str) -> "Camera":
        """创建一个空的相机容器对象。"""
        return Camera(logical_id=id, timestamps_us=[], images_bytes_list=[])

    def add_image(self, camera_image: RolloutCameraImage.CameraImage) -> None:
        """向当前相机按时间顺序插入一帧图像。"""
        if self.timestamps_us and camera_image.frame_end_us < self.timestamps_us[-1]:
            idx = np.searchsorted(self.timestamps_us, camera_image.frame_end_us)
            self.timestamps_us.insert(idx, camera_image.frame_end_us)
            self.images_bytes_list.insert(idx, camera_image.image_bytes)
        else:
            self.timestamps_us.append(camera_image.frame_end_us)
            self.images_bytes_list.append(camera_image.image_bytes)

    def image_at_time(self, time: int) -> Image.Image | None:
        """返回指定时刻的 PIL 图像。

        若给定时间不在该相机的时间范围内，则返回 `None`。
        """
        idx = np.searchsorted(self.timestamps_us, time)
        if idx == len(self.timestamps_us):
            return None
        image_bytes = self.images_bytes_list[idx]
        try:
            return Image.open(io.BytesIO(image_bytes))
        except UnidentifiedImageError:
            logger.warning("Failed to open image at time %d", time)
            return None

    def render_image_at_time(self, time: int, ax: plt.Axes) -> plt.Artist:
        """渲染指定时刻的图像。

        该方法可被反复调用，用来把画面更新到当前时间。
        """
        image = self.image_at_time(time)

        if self.artist is not None:
            if image is not None:
                self.artist.set_data(image)
                return self.artist
            else:
                # 若当前时刻无图可用，则用同尺寸黑图占位。
                if self.artist is not None:
                    # 从已有 artist 中读取画面尺寸。
                    height, width = self.artist.get_array().shape[:2]
                    black_image = np.zeros((height, width, 3), dtype=np.uint8)
                    self.artist.set_data(black_image)
                    return self.artist

        self.artist = ax.imshow(image)
        return self.artist


@dataclasses.dataclass
class Cameras:
    """管理所有逻辑相机在全时间轴上的图像和标定数据。"""

    camera_by_logical_id: dict[str, Camera] = dataclasses.field(default_factory=dict)
    calibrations_by_logical_id: dict[str, CameraCalibration] = dataclasses.field(
        default_factory=dict
    )

    def add_camera_image(self, camera_image: RolloutCameraImage.CameraImage) -> None:
        """
        功能: 按逻辑相机 ID 向相机集合写入一帧图像；若相机尚未创建则先初始化空相机对象。
        
        输入:
            camera_image: 类型为 `RolloutCameraImage.CameraImage` 的输入参数。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        camera = self.camera_by_logical_id.setdefault(
            camera_image.logical_id, Camera.create_empty(camera_image.logical_id)
        )
        camera.add_image(camera_image)

    def add_calibration(
        self, available_camera: AvailableCamerasReturn.AvailableCamera
    ) -> None:
        """为指定逻辑相机 ID 保存标定信息。"""
        calibration = CameraCalibration.from_available_camera(available_camera)
        self.calibrations_by_logical_id[calibration.logical_id] = calibration


@dataclasses.dataclass
class Routes:
    """保存全时间轴上的 route 数据。

    route 需要按时间戳存储，因为它依赖 ego 对自身位置的估计，而这个估计可能带有噪声。
    同时该类也负责 route 渲染过程中的 artist 管理。
    """

    timestamps_us: list[int] = dataclasses.field(default_factory=lambda: [])
    routes_in_rig_frame: list[np.ndarray] = dataclasses.field(
        default_factory=lambda: []
    )
    routes_in_global_frame: list[np.ndarray] = dataclasses.field(
        default_factory=lambda: []
    )
    artists: dict[str, list[plt.Artist]] | None = None
    camera_artists_by_ax: dict[int, plt.Artist | None] = dataclasses.field(
        default_factory=dict
    )
    # 在调用 `convert_routes_to_global_frame` 后写入，供相机投影逻辑复用。
    _ego_trajectory: Optional["RenderableTrajectory"] = None
    _ego_coords_rig_to_aabb_center: Optional[geometry.Pose] = None

    def add_route(self, route: Route) -> None:
        """向路由集合中追加一条 route。

        该方法主要在 ASL 解析阶段调用，要求 route 必须按时间顺序追加。
        """
        if len(route.waypoints) == 0:
            logger.warning("Route %d has no waypoints", route.timestamp_us)
            return
        assert (
            len(self.timestamps_us) == 0 or route.timestamp_us > self.timestamps_us[-1]
        ), "Routes must be added in chronological order"

        def _vec3_to_np_array(vec3: common_pb2.Vec3) -> np.ndarray:
            """
            功能: 把 protobuf `Vec3` 转成 numpy 向量，便于路线点集的几何处理。
            
            输入:
                vec3: 类型为 `common_pb2.Vec3` 的输入参数。
            输出:
                返回类型为 `np.ndarray` 的处理结果。
            """
            return np.array([vec3.x, vec3.y, vec3.z])

        self.timestamps_us.append(route.timestamp_us)
        self.routes_in_rig_frame.append(
            np.array([_vec3_to_np_array(waypoint) for waypoint in route.waypoints])
        )

    def convert_routes_to_global_frame(
        self,
        ego_trajectory: "RenderableTrajectory",
        ego_coords_rig_to_aabb_center: geometry.Pose,
    ) -> None:
        """把所有 route 转换到全局坐标系并缓存。

        该方法在 ASL 解析阶段调用，同时会保存相机投影所需的 ego 参考信息。
        """
        # 保存相机投影时需要反复使用的 ego 参考对象。
        self._ego_trajectory = ego_trajectory
        self._ego_coords_rig_to_aabb_center = ego_coords_rig_to_aabb_center

        ego_poses = ego_trajectory.interpolate_poses_list(
            np.array(self.timestamps_us, dtype=np.uint64)
        )

        for ego_pose, route_in_rig_frame in zip(
            ego_poses, self.routes_in_rig_frame, strict=True
        ):
            # 先把 waypoint 从 rig 坐标系平移到 AABB 坐标系。
            route_in_aabb_frame = (
                route_in_rig_frame - ego_coords_rig_to_aabb_center.vec3
            )

            # 再按 ego 朝向旋转，并加上 ego 全局位置，得到全局坐标下的 route。
            rotation = R.from_quat(ego_pose.quat).as_matrix()
            route_in_global_frame = (rotation @ route_in_aabb_frame.T).T + ego_pose.vec3

            self.routes_in_global_frame.append(route_in_global_frame)

    def get_route_at_time(self, time: int, strict: bool = True) -> np.ndarray | None:
        """返回指定时刻的全局 route。"""
        idx = np.searchsorted(self.timestamps_us, time)
        if strict:
            assert (
                self.timestamps_us[idx] == time
            ), f"{time=} not {self.timestamps_us=}, interpolation is not supported."
        if idx >= len(self.routes_in_global_frame):
            return None
        return self.routes_in_global_frame[idx]

    def get_route_at_time_in_rig_frame(self, time: int) -> np.ndarray | None:
        """返回指定时刻的 rig 坐标系 route。

        主要用于相机投影，因为投影阶段需要 rig 坐标系下的点。
        """
        idx = np.searchsorted(self.timestamps_us, time)
        if idx >= len(self.routes_in_rig_frame):
            return None
        return self.routes_in_rig_frame[idx]

    def remove_artists(self) -> None:
        """移除 route 当前持有的所有 artist。"""
        if self.artists is not None:
            for artist_list in self.artists.values():
                for artist in artist_list:
                    artist.remove()
            self.artists = None

    def render_on_camera(
        self,
        ax: plt.Axes,
        projector: "CameraProjector",
        time: int,
    ) -> list[plt.Artist]:
        """把 route waypoint 渲染到相机视角坐标轴上。

        函数会先把全局 route 转回当前 rig 坐标系，再投影到像素平面，并以折线形式绘制。
        artist 会被缓存下来，以便后续快速更新。
        """
        artist = self.camera_artists_by_ax.get(id(ax))
        overlay_artists: list[plt.Artist] = []

        def _clear_artist() -> list[plt.Artist]:
            """
            功能: 清空指定 matplotlib artist 的显示内容，并把它收回可复用的 overlay artist 列表。
            
            输入:
                无。
            输出:
                返回类型为 `list[plt.Artist]` 的处理结果。
            """
            if artist is not None:
                artist.set_data([], [])
                artist.set_alpha(0.0)
                overlay_artists.append(artist)
            return overlay_artists

        # 先取出当前时刻的全局 route。
        route_global = self.get_route_at_time(time, strict=False)
        if route_global is None or len(route_global) < 2:
            return _clear_artist()

        # 若缺少 ego 轨迹或 AABB 偏移信息，就无法转回 rig 坐标系。
        if self._ego_trajectory is None or self._ego_coords_rig_to_aabb_center is None:
            return _clear_artist()

        # 从全局坐标转换到当前 rig 坐标的步骤：
        # 1. 取当前时刻 ego 位姿（local->AABB）
        # 2. 转成 local->rig
        # 3. 对 route 点左乘其逆，得到 rig 坐标系表达
        ego_pose_local_aabb = self._ego_trajectory.interpolate_pose(time)
        ego_pose_local_rig = (
            ego_pose_local_aabb @ self._ego_coords_rig_to_aabb_center.inverse()
        )

        # 用 SE3 矩阵把全局 route 点批量变换到 rig 坐标系。
        T_world_to_rig = ego_pose_local_rig.inverse().as_se3()  # 4x4 matrix
        route_homogeneous = np.hstack(
            [route_global[:, :3], np.ones((len(route_global), 1))]
        )
        route_rig = (route_homogeneous @ T_world_to_rig.T)[:, :3]

        pixels, _ = projector.project_points(route_rig)

        if pixels.shape[0] < 2:
            return _clear_artist()

        if artist is None:
            artist = ax.plot(
                pixels[:, 0],
                pixels[:, 1],
                "-",
                color="lime",
                linewidth=2.0,
                alpha=0.8,
            )[0]
            self.camera_artists_by_ax[id(ax)] = artist
        else:
            artist.set_data(pixels[:, 0], pixels[:, 1])
            artist.set_alpha(0.8)

        overlay_artists.append(artist)
        return overlay_artists

    def render_at_time(
        self,
        ax: plt.Axes,
        time: int,
    ) -> dict[str, list[plt.Artist]]:
        """渲染指定时刻的 route。

        该方法可被反复调用，用来把 route 更新到当前时间；同时还会绘制 ego 位置到
        第一个 waypoint 的连接线。
        """
        route = self.get_route_at_time(time, strict=False)
        if route is None:
            return {}

        # 取 ego 当前位置，用于绘制到首个 waypoint 的连接线。
        ego_pos: np.ndarray | None = None
        if self._ego_trajectory is not None and len(route) > 0:
            try:
                ego_pose = self._ego_trajectory.interpolate_pose(time)
                ego_pos = ego_pose.vec3
            except ValueError:
                pass  # 时间超出轨迹范围时，连接线直接省略。

        if self.artists is not None:
            self.artists["route"][0].set_data(route[:, 0], route[:, 1])
            # 更新 ego 到首个 waypoint 的连接线。
            if ego_pos is not None:
                self.artists["route_to_first_wp"][0].set_data(
                    [ego_pos[0], route[0, 0]], [ego_pos[1], route[0, 1]]
                )
            else:
                self.artists["route_to_first_wp"][0].set_data([], [])
            return self.artists

        current_artists: dict[str, list[plt.Artist]] = {
            "route": ax.plot(route[:, 0], route[:, 1], "g-")
        }
        # 添加一条从 ego 当前位置指向首个 waypoint 的连接线。
        if ego_pos is not None:
            current_artists["route_to_first_wp"] = ax.plot(
                [ego_pos[0], route[0, 0]],
                [ego_pos[1], route[0, 1]],
                "g--",
                alpha=0.6,
            )
        else:
            current_artists["route_to_first_wp"] = ax.plot([], [], "g--", alpha=0.6)
        self.artists = current_artists
        return current_artists


# =============================================================================
# 评估数据流：ScenarioEvalInput -> SimulationResult
# =============================================================================
#
# ScenarioEvalInput 和 SimulationResult 在评估链路中承担不同职责：
#
# ScenarioEvalInput（原始输入）：
#   - 是一种“传输对象”，便于从多种来源直接构造
#     （例如 runtime 内存中的 BoundRollout，或由 asl_loader 读取的 ASL 文件）
#   - 使用更直接的基础类型：原始 Trajectory、显式的 AABB 三元组尺寸等
#   - 许多字段允许为空，例如 vec_map、cameras、routes、driver_responses
#   - 还保存聚合阶段需要的运行元信息，例如 run_uuid、run_name、batch_id
#
# SimulationResult（处理后的状态）：
#   - 是一种“计算结果对象”，数据已补全，适合直接用于打分和视频渲染
#   - 使用 RenderableTrajectory，其中包含带圆角信息的 RAABB 及绘图样式
#   - 预先构建 ActorPolygons，用空间索引加速碰撞等空间查询
#   - 所有字段都要求完整，缺省项会在转换阶段补齐
#
# 转换过程（SimulationResult.from_scenario_input）依赖配置参数：
#   - 应用 EvalConfig 中的 vehicle_shrink_factor
#   - 根据 vehicle_corner_roundness 计算 corner_radius
#   - 预先构建碰撞检测所需的空间索引
#
# =============================================================================


@dataclasses.dataclass
class ScenarioEvalInput:
    """用于评估已完成场景的原始输入数据。

    这是一个“传输对象”，承载一次完整仿真结束后产出的基础数据。
    它既可以由 runtime 内存对象（如 BoundRollout）直接构造，也可以从
    ASL 文件中反序列化得到。其字段类型尽量保持简单，方便不同数据源接入。

    若要执行评估或渲染视频，需要先转换成 `SimulationResult`：
        `sim_result = SimulationResult.from_scenario_input(scenario_input, cfg)`
    """

    # 会话级元数据。
    session_metadata: RolloutMetadata.SessionMetadata

    # 聚合阶段必需的运行元数据。
    run_uuid: str = dataclasses.field()
    run_name: str = dataclasses.field()
    batch_id: str = dataclasses.field()  # 单 batch 运行通常固定为 "0"。

    # rig 坐标系到 AABB 中心坐标系的变换。
    ego_coords_rig_to_aabb_center: geometry.Pose

    # ego 车辆的包围盒尺寸。
    ego_aabb_x_m: float
    ego_aabb_y_m: float
    ego_aabb_z_m: float

    # 各 actor 的轨迹，映射关系为 actor_id -> trajectory。
    # 轨迹应当表达在 AABB 坐标系下，也就是以包围盒中心为参考。
    actor_trajectories: dict[
        str, tuple[geometry.Trajectory, tuple[float, float, float]]
    ]
    # 字典值格式为 `(trajectory, (aabb_x, aabb_y, aabb_z))`。

    # 记录下来的 ego 原始真值轨迹。
    ego_recorded_ground_truth_trajectory: geometry.Trajectory

    # driver 响应，可选；部分指标会依赖该字段。
    driver_responses: Optional[DriverResponses] = None

    # 向量地图，可选；越野检测等指标会使用。
    vec_map: Optional[VectorMap] = None

    # 多路相机数据，可选；图像类指标或视频渲染会使用。
    cameras: Optional[Cameras] = None

    # 路线数据，可选。
    routes: Optional[Routes] = None


@dataclasses.dataclass
class SimulationResult:
    """适合直接用于打分和视频渲染的仿真结果对象。

    这是由 `ScenarioEvalInput` 进一步加工得到的“计算结果对象”。
    它内部使用带 RAABB 和样式信息的 `RenderableTrajectory`，并提前构建
    `ActorPolygons` 空间索引，以便高频碰撞检测和可视化复用。

    一般通过工厂方法从原始输入创建：
        `sim_result = SimulationResult.from_scenario_input(scenario_input, cfg)`

    更完整的数据流说明可参考 `ScenarioEvalInput` 上方的区块注释。
    """

    session_metadata: RolloutMetadata.SessionMetadata
    # rig 坐标系到 AABB 中心坐标系的变换。
    ego_coords_rig_to_aabb_center: geometry.Pose
    # 所有 actor 的轨迹，包括 EGO，映射关系为 id -> trajectory。
    actor_trajectories: dict[str, RenderableTrajectory]
    # driver 估计轨迹，可能因噪声或控制偏差与真值轨迹不完全一致。
    driver_estimated_trajectory: RenderableTrajectory
    # 每个时刻的 driver 响应，包括 selected 和 sampled 轨迹。
    driver_responses: DriverResponses
    ego_recorded_ground_truth_trajectory: RenderableTrajectory
    vec_map: VectorMap
    # 每个时间戳对应的 shapely 多边形与预构建 STRtree，用于加速空间查询。
    actor_polygons: ActorPolygons
    cameras: Cameras
    routes: Routes

    @property
    def timestamps_us(self) -> np.ndarray:
        """返回 ego 轨迹上的所有时间戳。

        这里默认其他 actor 也采样在同一组时间步上。
        """
        return self.actor_polygons.timestamps_us

    @classmethod
    def from_scenario_input(
        cls, scenario_input: ScenarioEvalInput, cfg: EvalConfig
    ) -> "SimulationResult":
        """把 `ScenarioEvalInput` 转换成完整的 `SimulationResult`。

        该工厂方法会把原始输入加工成带可视化样式的轨迹对象，预构建 actor 多边形，
        并应用评估配置中的车辆 shrink factor、圆角半径等参数。

        参数:
            scenario_input: 包含轨迹、元数据等原始评估输入。
            cfg: 评估配置，会影响车辆缩放、包围盒圆角等处理逻辑。

        返回:
            可直接用于打分和视频渲染的 `SimulationResult`。
        """
        # 先把原始轨迹统一包装成 RenderableTrajectory。
        actor_trajectories: dict[str, RenderableTrajectory] = {}

        for actor_id, (
            trajectory,
            aabb_dims,
        ) in scenario_input.actor_trajectories.items():
            # 统一在这里构造 RAABB，一次性应用 shrink 和圆角参数。
            raabb = RAABB.from_grpc(
                common_pb2.AABB(
                    size_x=aabb_dims[0], size_y=aabb_dims[1], size_z=aabb_dims[2]
                ),
                cfg.vehicle,
            )
            actor_trajectories[actor_id] = RenderableTrajectory.from_trajectory(
                trajectory, raabb
            )

        # 单独构造 ego 的 RAABB。
        ego_raabb = RAABB.from_grpc(
            common_pb2.AABB(
                size_x=scenario_input.ego_aabb_x_m,
                size_y=scenario_input.ego_aabb_y_m,
                size_z=scenario_input.ego_aabb_z_m,
            ),
            cfg.vehicle,
        )

        # 构造 ego 记录下来的真值轨迹。
        ego_recorded_ground_truth_trajectory = RenderableTrajectory.from_trajectory(
            scenario_input.ego_recorded_ground_truth_trajectory, ego_raabb
        )

        # 构造 driver 估计轨迹；若未显式提供，则直接复用 EGO 轨迹。
        ego_trajectory = actor_trajectories.get("EGO")
        if ego_trajectory is not None:
            driver_estimated_trajectory = ego_trajectory
        else:
            driver_estimated_trajectory = RenderableTrajectory.from_trajectory(
                geometry.Trajectory.create_empty(), ego_raabb
            )

        # 若上游未提供 driver 响应，则生成一个空的响应容器。
        driver_responses = scenario_input.driver_responses
        if driver_responses is None:
            driver_responses = DriverResponses(
                ego_coords_rig_to_aabb_center=scenario_input.ego_coords_rig_to_aabb_center,
                ego_trajectory_local=(
                    ego_trajectory if ego_trajectory else driver_estimated_trajectory
                ),
            )

        # 根据轨迹预构建 actor 多边形及空间索引。
        actor_polygons = ActorPolygons.from_actor_trajectories(actor_trajectories)

        # 对缺失的 cameras/routes 字段补默认空对象。
        cameras = (
            scenario_input.cameras if scenario_input.cameras is not None else Cameras()
        )
        routes = (
            scenario_input.routes if scenario_input.routes is not None else Routes()
        )

        return cls(
            session_metadata=scenario_input.session_metadata,
            ego_coords_rig_to_aabb_center=scenario_input.ego_coords_rig_to_aabb_center,
            actor_trajectories=actor_trajectories,
            driver_estimated_trajectory=driver_estimated_trajectory,
            driver_responses=driver_responses,
            ego_recorded_ground_truth_trajectory=ego_recorded_ground_truth_trajectory,
            vec_map=scenario_input.vec_map,
            actor_polygons=actor_polygons,
            cameras=cameras,
            routes=routes,
        )


class AggregationType(StrEnum):
    """定义指标值在时间维度上的聚合方式。"""

    MEAN = "mean"
    MEDIAN = "median"
    MAX = "max"
    MIN = "min"
    LAST = "last"

    def get_numpy_func(self) -> Callable[[np.ndarray], float]:
        """返回与当前聚合类型对应的 numpy 聚合函数。"""
        if self == AggregationType.MEAN:
            return np.mean
        elif self == AggregationType.MEDIAN:
            return np.median
        elif self == AggregationType.MAX:
            return np.max
        elif self == AggregationType.MIN:
            return np.min
        elif self == AggregationType.LAST:
            return lambda x: x[-1]
        else:
            raise ValueError(f"Unknown aggregation type: {self}")

    def get_polars_agg_expr(self, col_name: str) -> pl.Expr:
        """返回与当前聚合类型对应的 Polars 聚合表达式。

        参数:
            col_name: 需要聚合的列名。

        返回:
            一个可直接用于 Polars 的聚合表达式。
        """
        if self == AggregationType.MEAN:
            return pl.col(col_name).mean()
        elif self == AggregationType.MEDIAN:
            return pl.col(col_name).median()
        elif self == AggregationType.MAX:
            return pl.col(col_name).max()
        elif self == AggregationType.MIN:
            return pl.col(col_name).min()
        elif self == AggregationType.LAST:
            return pl.col(col_name).last()
        else:
            raise ValueError(f"Unknown aggregation type: {self}")


@dataclasses.dataclass
class MetricReturn:
    """表示一个指标在整个时间轴上的返回结果。

    该结构用于保存单个指标随时间变化的数值、有效位和聚合方式。
    """

    # 指标名应保持唯一。
    name: str
    # 下列列表都按时间步对齐。
    timestamps_us: list[int]
    values: list[float | bool]
    # 某些指标并非每个时刻都能计算，例如离停牌很远时就没必要计算 stop-sign 指标。
    # `valid` 用于标记这些无效时间步，后续聚合时只统计有效值。
    valid: list[bool]
    # 时间维度上的聚合方式。
    time_aggregation: AggregationType
    # 额外附带的信息，当前暂无消费方。
    info: str | None = None

    def aggregate(self) -> float:
        """按照 `time_aggregation` 规则对时间序列指标做聚合。

        聚合时只统计 `valid=True` 的值；若没有任何有效值，则返回 `NaN`。
        该实现与 `processing.aggregate_and_write_metrics_results_txt` 中
        的 Polars 聚合逻辑保持一致。
        """
        values = np.array(self.values, dtype=np.float64)
        valid = np.array(self.valid, dtype=bool)
        valid_values = values[valid]

        if len(valid_values) == 0:
            return float("nan")

        return float(self.time_aggregation.get_numpy_func()(valid_values))


def create_metrics_dataframe(
    metric_results: list["MetricReturn"],
    clipgt_id: str,
    batch_id: str,
    rollout_id: str,
    run_uuid: str,
    run_name: str,
) -> pl.DataFrame:
    """把指标结果与运行元信息整理成 Polars DataFrame。

    这是 post-eval（`main.py`）和运行时评估（`scenario_evaluator.py`）共享的辅助函数，
    用来保证导出的 DataFrame 结构一致。

    参数:
        metric_results: 按时间步保存的 `MetricReturn` 列表。
        clipgt_id: clip/ground-truth 标识，通常等于 scene_id。
        batch_id: batch 标识。
        rollout_id: rollout 或 session 标识。
        run_uuid: 本次评估运行的唯一标识。
        run_name: 本次评估运行的人类可读名称。

    返回:
        包含 `name`、`timestamps_us`、`values`、`valid`、`time_aggregation`、
        `clipgt_id`、`batch_id`、`rollout_id`、`run_uuid`、`run_name` 等列的 DataFrame。
    """
    dictionaries = []
    for mr in metric_results:
        # 使用 dataclasses.asdict，便于将来 MetricReturn 字段变化时保持兼容。
        mr_dict = dataclasses.asdict(mr)
        # 统一把 values 转成 float64，避免不同来源类型不一致。
        mr_dict["values"] = np.array(mr_dict["values"], dtype=np.float64).tolist()
        # 把枚举值转成字符串，便于落表和序列化。
        mr_dict["time_aggregation"] = str(mr_dict["time_aggregation"])
        # 删除 DataFrame 中暂时不需要的字段。
        mr_dict.pop("info", None)
        # 追加运行元信息列。
        mr_dict.update(
            {
                "clipgt_id": clipgt_id,
                "batch_id": batch_id,
                "rollout_id": rollout_id,
                "run_uuid": run_uuid,
                "run_name": run_name,
            }
        )
        dictionaries.append(mr_dict)

    if not dictionaries:
        return pl.DataFrame()

    # `pl.from_dicts()` 先生成每个指标一行、列表列展开的宽表；
    # 这里再 explode 成按时间步一行的长表，便于后续聚合处理。
    return pl.from_dicts(dictionaries).explode(["values", "timestamps_us", "valid"])
