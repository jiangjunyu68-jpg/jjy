# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

import logging
import math
from abc import ABC, abstractmethod
from typing import final

import numpy as np
from alpasim_runtime.config import RouteGeneratorType
from alpasim_utils.geometry import Polyline, Pose
from trajdata.maps import VectorMap
from trajdata.maps.vec_map_elements import RoadLane

logger = logging.getLogger(__name__)


class RouteGenerator(ABC):
    """
    `RouteGenerator` 是生成路线的基类，封装了各类路线生成器共享的公共逻辑。
    子类负责填充局部坐标系下的 waypoint，并在录制轨迹用尽时按需继续扩展 waypoint。
    基类则负责基于给定位姿，生成从当前位置往前最多 80 米范围内的路线点。
    """

    NUM_WAYPOINTS: int = 20
    DISTANCE_BETWEEN_WAYPOINTS: float = 80.0 / (
        NUM_WAYPOINTS - 1.0
    )  # 目标轨迹总长度约为 80 米
    BAD_LANE_CONNECTION_ANGLE_THRESHOLD_DEG: float = (
        150.0  # [deg] 车道连接允许的最大夹角
    )

    @classmethod
    def create(
        cls,
        recorded_waypoints_in_local: np.ndarray,
        vector_map: VectorMap,
        route_generator_type: RouteGeneratorType,
    ) -> "RouteGenerator":
        """
        创建 `RouteGenerator` 的工厂方法。

        参数:
          recorded_waypoints_in_local: 局部坐标系下的 waypoint，形状为 `(N, 3)`。
          vector_map: 地图数据。
          route_generator_type: 需要创建的路线生成器类型。

        返回:
          指定类型的路线生成器实例。
        """
        if route_generator_type == RouteGeneratorType.RECORDED:
            return RouteGeneratorRecorded(recorded_waypoints_in_local)
        elif route_generator_type == RouteGeneratorType.MAP:
            return RouteGeneratorMap(recorded_waypoints_in_local, vector_map)
        else:
            raise ValueError(f"Invalid route generator type: {route_generator_type}")

    def __init__(self, rig_waypoints_in_local: np.ndarray) -> None:
        """
        使用局部坐标系下的 rig waypoint 初始化路线生成器。

        参数:
          rig_waypoints_in_local: 局部坐标系下的 waypoint，形状为 `(N, 3)`。
        """
        if len(rig_waypoints_in_local) < 2:
            raise ValueError("At least two waypoints are required")
        self._route_polyline_in_local = Polyline(points=rig_waypoints_in_local.copy())
        # 这里先做降采样，去掉冗余或噪声 waypoint，尤其是录制时车辆近乎静止的片段
        DOWNSAMPLE_MIN_DISTANCE_M: float = 0.2  # [m]
        self._route_polyline_in_local.downsample_with_min_distance(
            DOWNSAMPLE_MIN_DISTANCE_M
        )
        RouteGenerator.sanity_check_waypoints_for_foldback(
            self._route_polyline_in_local.points
        )

    @property
    def route_polyline_in_local(self) -> Polyline:
        """返回局部坐标系下表达的路线几何。"""
        return self._route_polyline_in_local

    @route_polyline_in_local.setter
    def route_polyline_in_local(
        self, route_polyline_in_local: np.ndarray | Polyline
    ) -> None:
        """设置局部坐标系下的路线几何。"""
        if isinstance(route_polyline_in_local, Polyline):
            self._route_polyline_in_local = route_polyline_in_local
        else:
            self._route_polyline_in_local = Polyline(points=route_polyline_in_local)

    def generate_route(self, timestamp_us: int, pose_local_to_rig: Pose) -> Polyline:
        """
        根据给定时间戳和位姿，生成 rig 坐标系下的路线折线。

        参数:
          timestamp_us: 微秒级时间戳。
          pose_local_to_rig: 从局部坐标系到 rig 坐标系的位姿变换。

        返回:
          一条以 rig 坐标系 waypoint 表达的 `Polyline`。
        """
        # 先确保局部折线中已有足够 waypoint
        self._ensure_sufficient_waypoints(pose_local_to_rig.vec3)

        # 以当前位置为起点，对存储的路线重新采样
        resampled_route_in_local = self._route_polyline_in_local.resample_from_point(
            start_point=pose_local_to_rig.vec3,
            spacing=self.DISTANCE_BETWEEN_WAYPOINTS,
            n_points=self.NUM_WAYPOINTS,
        )

        # 将路线几何变换到 rig 坐标系
        route_polyline_in_rig = resampled_route_in_local.transform(
            pose_local_to_rig.inverse()
        )

        route_polyline_in_rig = route_polyline_in_rig.zero_out_z()

        return route_polyline_in_rig

    def _ensure_sufficient_waypoints(self, current_position: np.ndarray) -> None:
        """
        确保从当前位置开始，存储的路线折线仍然有足够多的 waypoint。
        若必要则继续扩展路线，使其至少覆盖 80 米。

        参数:
          current_position: 局部坐标系下的当前位置，形状为 `(3,)`。
        """
        # 计算从投影点出发的累计距离
        cumulative_from_point, distance_to_projection = (
            self._route_polyline_in_local.get_cumulative_distances_from_point(
                current_position
            )
        )

        if len(cumulative_from_point) == 0:
            return

        # 计算从投影点到路线末尾的剩余距离
        remaining_distance = cumulative_from_point[-1]

        # 当前 route 生成需要的最小距离
        required_distance = self.DISTANCE_BETWEEN_WAYPOINTS * (self.NUM_WAYPOINTS - 1)

        # 持续扩展，直到剩余距离足够
        while remaining_distance < required_distance:
            if not self._extend_waypoints():
                break

            # 对扩展后的 waypoint 做合理性检查
            RouteGenerator.sanity_check_waypoints_for_foldback(
                self._route_polyline_in_local.points
            )

            # 扩展后重新计算剩余距离
            cumulative_from_point, _ = (
                self._route_polyline_in_local.get_cumulative_distances_from_point(
                    current_position
                )
            )
            remaining_distance = cumulative_from_point[-1]

    @abstractmethod
    def _extend_waypoints(self) -> bool:
        """扩展 waypoint。成功返回 `True`，无法继续扩展则返回 `False`。"""
        pass

    @staticmethod
    def prepare_for_policy(polyline: Polyline) -> Polyline:
        """
        目标 policy 对 route waypoint 有几个固定要求：
        - 始终提供 `NUM_WAYPOINTS` 个 waypoint；
        - 如果 waypoint 不足，剩余位置需要填充为 `NaN`；
        - waypoint 之间的间距应稳定在 `[3.5, 4.5]` 米之间。

        本方法会确保满足这三个条件，并在必要时用 `NaN` 对折线进行补齐。

        参数:
          polyline: 需要处理的折线。

        返回:
          一条满足 policy 要求的新 `Polyline`。
        """
        MIN_DIST_M = 3.5
        MAX_DIST_M = 4.5

        points = polyline.waypoints.copy()
        segment_lengths = polyline.segment_lengths
        invalid_indices = (segment_lengths < MIN_DIST_M) | (
            segment_lengths > MAX_DIST_M
        )

        if np.any(invalid_indices):
            first_invalid_index = np.where(invalid_indices)[0][0]
            points = points[0 : (first_invalid_index + 1)]

        # 如果需要，就用 NaN 对 waypoint 序列做补齐
        num_waypoints_to_pad = RouteGenerator.NUM_WAYPOINTS - len(points)
        if num_waypoints_to_pad > 0:
            nan_padding = np.full((num_waypoints_to_pad, 3), np.nan)
            points = np.vstack((points, nan_padding))
        elif num_waypoints_to_pad < 0:
            points = points[0 : RouteGenerator.NUM_WAYPOINTS]

        return Polyline(points=points)

    @staticmethod
    def sanity_check_waypoints_for_foldback(waypoints: np.ndarray) -> None:
        """
        检查 waypoint 是否出现自折返，这种情况通常意味着地图连接有问题。

        参数:
          waypoints: 需要检查的 waypoint，形状为 `(N, 3)`。

        异常:
          ValueError: 当 waypoint 方向发生突兀或不一致变化时抛出。
        """
        for i in range(1, len(waypoints) - 1):
            v1 = waypoints[i] - waypoints[i - 1]
            v2 = waypoints[i + 1] - waypoints[i]
            if np.linalg.norm(v1) < 1.0e-3 or np.linalg.norm(v2) < 1.0e-3:
                continue
            v1_normalized = v1 / np.linalg.norm(v1)
            v2_normalized = v2 / np.linalg.norm(v2)
            dot_product = np.dot(v1_normalized, v2_normalized)
            angle_deg = math.degrees(math.acos(np.clip(dot_product, -1.0, 1.0)))
            if angle_deg > RouteGenerator.BAD_LANE_CONNECTION_ANGLE_THRESHOLD_DEG:
                raise ValueError(
                    f"Waypoint {i} fails sanity check: route folds back on itself with angle {angle_deg:.2f} deg"
                )


class RouteGeneratorRecorded(RouteGenerator):
    """
    使用录制得到的 rig waypoint 来确定路线的 `RouteGenerator` 实现。
    """

    def __init__(self, recorded_waypoints_in_local: np.ndarray) -> None:
        """
        初始化基于录制轨迹的路线生成器（录制 waypoint 不做额外改动）。

        参数:
          recorded_waypoints_in_local: 局部坐标系下的 waypoint，形状为 `(N, 3)`。
        """
        super().__init__(recorded_waypoints_in_local)

    def _extend_waypoints(self) -> bool:
        """录制路线无法在录制范围之外继续扩展。"""
        return False


@final
class RouteGeneratorMap(RouteGenerator):
    """
    使用地图数据和原始录制轨迹共同生成路线的 `RouteGenerator` 实现。
    当录制轨迹结束后，会沿着录制终点所在车道的中心线继续延长路线。
    """

    OFF_MAP_THRESHOLD_M: float = 10.0  # [m] 与原始轨迹允许的最大偏离距离

    def __init__(
        self, recorded_waypoints_in_local: np.ndarray, vector_map: VectorMap
    ) -> None:
        """
        Initialize the route generator with the rig waypoints in the local frame
        and the map data.
        Args:
          recorded_waypoints_in_local: the waypoints in the local frame. (N, 3) array
          vector_map: the map data
        """
        self._map = vector_map
        self._current_lane = None
        super().__init__(self._determine_waypoints(recorded_waypoints_in_local))

    def _determine_waypoints(
        self, recorded_waypoints_in_local: np.ndarray
    ) -> np.ndarray:
        # For each waypoint in the recorded rig trajectory, find the possible lanes
        """
        功能: 调用 `np.array, range, self._determine_best_lane_sequence` 对输入数据做处理，并返回当前流程产出的结果。
        
        输入:
            recorded_waypoints_in_local: 类型为 `np.ndarray` 的输入参数。
        输出:
            返回类型为 `np.ndarray` 的处理结果。
        """
        possible_lane_ids: list[list[str]] = []
        heading = np.array([0.0])
        for i in range(len(recorded_waypoints_in_local)):
            if i != len(recorded_waypoints_in_local) - 1:
                relative_motion = (
                    recorded_waypoints_in_local[i + 1] - recorded_waypoints_in_local[i]
                )[:2]
                if np.linalg.norm(relative_motion) > 1.0e-2:
                    heading = np.array(
                        [math.atan2(relative_motion[1], relative_motion[0])]
                    )

            possible_lane_ids.append(
                [
                    road_lane.id
                    for road_lane in self._map.get_current_lane(
                        np.concatenate((recorded_waypoints_in_local[i], heading)),
                        max_dist=4.0,
                    )
                ]
            )
            if (
                len(possible_lane_ids[-1]) == 0
            ):  # if no lane is found, add the closest lane
                possible_lane_ids[-1].append(
                    self._map.get_closest_lane(recorded_waypoints_in_local[i]).id
                )

        best_lane_ids = self._determine_best_lane_sequence(possible_lane_ids)

        # For each waypoint in the recorded rig trajectory, project to the lane center
        resolved_waypoints_in_local = []
        _current_lane = self._map.get_road_lane(best_lane_ids[0])
        for i in range(len(recorded_waypoints_in_local)):
            waypoint_in_local = recorded_waypoints_in_local[i]

            if _current_lane.id != best_lane_ids[i]:
                _current_lane = self._map.get_road_lane(best_lane_ids[i])

            projected_point_in_local = _current_lane.center.project_onto(
                waypoint_in_local.reshape(1, 3)
            )[0, 0:3]
            resolved_waypoints_in_local.append(projected_point_in_local)
            offset = np.linalg.norm(waypoint_in_local - projected_point_in_local)
            if offset > self.OFF_MAP_THRESHOLD_M:
                raise ValueError(
                    f"Waypoint {i} does not pass sanity check: route too far from original trajectory "
                    f"{offset=} > {self.OFF_MAP_THRESHOLD_M=}"
                )

        rig_waypoints_in_local = np.array(resolved_waypoints_in_local)

        self._current_lane = _current_lane

        return rig_waypoints_in_local

    def _extend_waypoints(self) -> bool:
        """Extend waypoints using map data. Returns True if successful, False if cannot extend."""
        # Add waypoints through the end of the current lane and reset the
        # current lane to the next lane
        if self._current_lane is None:
            return False

        _, starting_index = self._current_lane.center.project_onto(
            self._route_polyline_in_local.waypoints[-1].reshape(1, 3),
            return_index=True,
        )

        # Add waypoints from the current lane
        extension_waypoints = self._current_lane.center.points[
            (starting_index[0] + 1) :, 0:3  # noqa E203
        ]

        extended = False
        if len(extension_waypoints) > 0:
            # Create a polyline with the extension waypoints and append
            extension_polyline = Polyline(points=extension_waypoints)
            self._route_polyline_in_local = self._route_polyline_in_local.append(
                extension_polyline
            )
            extended = True

        if len(self._current_lane.next_lanes) == 0:
            self._current_lane = None
        elif len(self._current_lane.next_lanes) == 1 or (
            len(self._current_lane.center.points[-1]) < 4
        ):
            # only one lane or no heading info
            self._current_lane = self._map.get_road_lane(
                min(self._current_lane.next_lanes)
            )
        else:
            # multiple next lanes, choose the best one
            # arbitrarily pick the next lane with the closest heading
            # in the future, we can make this more sophisticated
            current_lane_heading = self._current_lane.center.points[-1][3]
            min_heading_diff = float("inf")
            for next_lane_id in self._current_lane.next_lanes:
                next_lane = self._map.get_road_lane(next_lane_id)
                next_lane_heading = next_lane.center.points[0][3]
                heading_diff = abs(current_lane_heading - next_lane_heading)
                heading_diff = min(
                    heading_diff, 2 * math.pi - heading_diff
                )  # wrap around
                if heading_diff < min_heading_diff:
                    min_heading_diff = heading_diff
                    self._current_lane = next_lane

        return extended

    def _determine_best_lane_sequence(
        self, possible_lane_ids: list[list[str]]
    ) -> list[str]:
        # aim for consistency in lane choice
        """
        功能: 调用 `best_lane_sequence.append, range, RouteGeneratorMap.find_consistent_upcoming_lane_id` 对输入数据做处理，并返回当前流程产出的结果。
        
        输入:
            possible_lane_ids: 类型为 `list[list[str]]` 的输入参数。
        输出:
            返回类型为 `list[str]` 的处理结果。
        """
        best_lane_sequence = []

        best_lane_sequence.append(
            RouteGeneratorMap.find_consistent_upcoming_lane_id(possible_lane_ids)
        )

        for i in range(1, len(possible_lane_ids)):
            if best_lane_sequence[-1] in possible_lane_ids[i]:
                best_lane_sequence.append(best_lane_sequence[-1])
            else:
                # Previous lane is no longer valid, first see if there is an obvious
                # continuation through looking at the intersection of the previous lane's
                # continuations with the current lane possibilities
                intersection = list(
                    set(possible_lane_ids[i])
                    & set(self._map.get_road_lane(best_lane_sequence[-1]).next_lanes)
                )
                if len(intersection) == 1:  # the choice is obvious
                    best_lane_sequence.append(intersection[0])
                else:
                    best_lane_sequence.append(
                        RouteGeneratorMap.find_consistent_upcoming_lane_id(
                            possible_lane_ids[i:]
                        )
                    )

        return best_lane_sequence

    @staticmethod
    def find_consistent_upcoming_lane_id(
        upcoming_lane_ids: list[list[str]], current_lane: RoadLane = None
    ) -> str:
        # Prefer the lane id that is common to all upcoming waypoints
        """
        功能: 调用 `copy, range, logger.warning` 对输入数据做处理，并返回当前流程产出的结果。
        
        输入:
            upcoming_lane_ids: 类型为 `list[list[str]]` 的输入参数。
            current_lane: 类型为 `RoadLane` 的输入参数。
        输出:
            返回类型为 `str` 的处理结果。
        """
        potential_lane_ids = upcoming_lane_ids[0].copy()
        if len(potential_lane_ids) == 1:
            return potential_lane_ids[0]
        for i in range(1, len(upcoming_lane_ids)):
            for potential_lane_id in potential_lane_ids.copy():
                if potential_lane_id not in upcoming_lane_ids[i]:
                    potential_lane_ids.remove(potential_lane_id)
                    if len(potential_lane_ids) <= 1:
                        return potential_lane_ids[0]
        logger.warning("Unable to find a preferable lane id, returning the first one")
        return potential_lane_ids[0]
