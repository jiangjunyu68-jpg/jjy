# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
用于 controller benchmark 的参考轨迹生成器。

会生成覆盖多种驾驶场景的轨迹：
- 不同速度下的直线行驶（1-25 m/s）
- 不同半径的左转和右转
- 加速与减速工况
- 组合工况（转弯 + 速度变化）
- 起步再转弯场景（先静止，再加速转弯）
- 减速到停车场景（转弯过程中逐渐减速到完全停止）
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class TrajectoryPoint:
    """参考轨迹中的单个采样点。"""

    timestamp_us: int
    x: float  # 局部坐标系中的位置 x [m]
    y: float  # 局部坐标系中的位置 y [m]
    yaw: float  # 航向角 [rad]
    vx: float  # 纵向速度 [m/s]


@dataclass
class ReferenceTrajectory:
    """用于 benchmark 的完整参考轨迹。"""

    name: str
    description: str
    points: list[TrajectoryPoint]
    simulation_duration_us: int  # 实际运行仿真的时长
    trajectory_duration_us: int  # 轨迹总长度（包含前视时域）

    @property
    def simulation_duration_s(self) -> float:
        """
        功能: 返回当前流程产出的结果，作为 `ReferenceTrajectory` 对外暴露的只读访问接口。
        
        输入:
            无。
        输出:
            返回类型为 `float` 的处理结果。
        """
        return self.simulation_duration_us / 1e6

    # 为兼容旧接口，保留 `duration_us` 作为 `simulation_duration_us` 的别名
    @property
    def duration_us(self) -> int:
        """
        功能: 返回仿真持续时间的微秒表示，作为 `simulation_duration_us` 的兼容别名。
        
        输入:
            无。
        输出:
            返回整型结果。
        """
        return self.simulation_duration_us

    @property
    def duration_s(self) -> float:
        """
        功能: 返回当前流程产出的结果，作为 `ReferenceTrajectory` 对外暴露的只读访问接口。
        
        输入:
            无。
        输出:
            返回类型为 `float` 的处理结果。
        """
        return self.simulation_duration_us / 1e6


class TrajectoryGenerator:
    """生成 controller benchmark 所需的参考轨迹。"""

    DT_US = 100_000  # 0.1 秒时间步（与 MPC 保持一致）
    SIMULATION_DURATION_S = 10.0  # 每次仿真持续 10 秒
    HORIZON_POINTS = 51  # 规划时域中的点数（5 秒前视）
    # 轨迹长度必须覆盖仿真时长以及完整的前视时域
    TRAJECTORY_DURATION_S = SIMULATION_DURATION_S + (HORIZON_POINTS - 1) * DT_US / 1e6

    def __init__(self, seed: int = 42):
        """
        功能: 创建用于生成基准轨迹的随机数发生器，供 benchmark 构造可重复的测试轨迹。
        
        输入:
            seed: 随机种子，决定轨迹扰动和采样结果是否可复现。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self.rng = np.random.default_rng(seed)

    def generate_all(self) -> list[ReferenceTrajectory]:
        """生成全部 120 条参考轨迹。"""
        trajectories = []

        # 不同速度下的直线行驶（24 条轨迹）
        for speed in [1.0, 5.0, 10.0, 15.0, 20.0, 25.0]:
            for i in range(4):
                # 增加少量随机扰动
                actual_speed = speed + self.rng.uniform(-1.0, 1.0)
                trajectories.append(
                    self._generate_straight(
                        f"straight_v{speed:.0f}_{i}",
                        f"Straight at {actual_speed:.1f} m/s",
                        actual_speed,
                    )
                )

        # 不同半径的左转（20 条轨迹）
        for radius in [20.0, 50.0, 100.0, 200.0, 500.0]:
            for i in range(4):
                speed = min(
                    15.0, math.sqrt(radius * 3.0)
                )  # 针对该转弯半径设置一个较合理的速度
                trajectories.append(
                    self._generate_turn(
                        f"left_r{radius:.0f}_{i}",
                        f"Left turn, radius {radius:.0f}m at {speed:.1f} m/s",
                        radius,
                        speed,
                        direction=1,  # 左转
                    )
                )

        # 不同半径的右转（20 条轨迹）
        for radius in [20.0, 50.0, 100.0, 200.0, 500.0]:
            for i in range(4):
                speed = min(15.0, math.sqrt(radius * 3.0))
                trajectories.append(
                    self._generate_turn(
                        f"right_r{radius:.0f}_{i}",
                        f"Right turn, radius {radius:.0f}m at {speed:.1f} m/s",
                        radius,
                        speed,
                        direction=-1,  # 右转
                    )
                )

        # 加速工况（15 条轨迹）
        for v_start, v_end in [
            (5.0, 15.0),
            (10.0, 20.0),
            (5.0, 25.0),
            (15.0, 25.0),
            (8.0, 18.0),
        ]:
            for i in range(3):
                trajectories.append(
                    self._generate_speed_change(
                        f"accel_{v_start:.0f}to{v_end:.0f}_{i}",
                        f"Accelerate from {v_start:.0f} to {v_end:.0f} m/s",
                        v_start,
                        v_end,
                    )
                )

        # 减速工况（15 条轨迹）
        for v_start, v_end in [
            (20.0, 10.0),
            (25.0, 15.0),
            (15.0, 5.0),
            (20.0, 5.0),
            (18.0, 8.0),
        ]:
            for i in range(3):
                trajectories.append(
                    self._generate_speed_change(
                        f"decel_{v_start:.0f}to{v_end:.0f}_{i}",
                        f"Decelerate from {v_start:.0f} to {v_end:.0f} m/s",
                        v_start,
                        v_end,
                    )
                )

        # 组合工况：转弯 + 速度变化（10 条轨迹）
        combined_params = [
            (50.0, 1, 10.0, 15.0),  # 左转并加速
            (50.0, -1, 10.0, 15.0),  # 右转并加速
            (100.0, 1, 15.0, 10.0),  # 左转并减速
            (100.0, -1, 15.0, 10.0),  # 右转并减速
            (75.0, 1, 8.0, 12.0),  # 柔和左转并轻微加速
        ]
        for i, (radius, direction, v_start, v_end) in enumerate(combined_params):
            dir_name = "left" if direction == 1 else "right"
            change_name = "accel" if v_end > v_start else "decel"
            trajectories.append(
                self._generate_turn_with_speed_change(
                    f"combined_{dir_name}_{change_name}_{i}",
                    f"{dir_name.title()} turn r={radius:.0f}m with {change_name}",
                    radius,
                    direction,
                    v_start,
                    v_end,
                )
            )
            # 再添加一个变化版本
            trajectories.append(
                self._generate_turn_with_speed_change(
                    f"combined_{dir_name}_{change_name}_{i}_v2",
                    f"{dir_name.title()} turn r={radius:.0f}m with {change_name} (v2)",
                    radius * 1.2,
                    direction,
                    v_start * 0.9,
                    v_end * 1.1,
                )
            )

        # 起步再转弯场景（8 条轨迹）
        for radius, direction in [(50.0, 1), (50.0, -1), (100.0, 1), (100.0, -1)]:
            dir_name = "left" if direction == 1 else "right"
            for v_end in [10.0, 15.0]:
                trajectories.append(
                    self._generate_stop_then_go_with_turn(
                        f"stop_go_{dir_name}_r{radius:.0f}_v{v_end:.0f}",
                        f"Stop then {dir_name} turn r={radius:.0f}m to {v_end:.0f} m/s",
                        radius,
                        direction,
                        v_end,
                    )
                )

        # 转弯中减速到停车场景（8 条轨迹）
        for radius, direction in [(50.0, 1), (50.0, -1), (100.0, 1), (100.0, -1)]:
            dir_name = "left" if direction == 1 else "right"
            for v_start in [10.0, 15.0]:
                trajectories.append(
                    self._generate_turn_to_stop(
                        f"turn_stop_{dir_name}_r{radius:.0f}_v{v_start:.0f}",
                        f"{dir_name.title()} turn r={radius:.0f}m from {v_start:.0f} m/s to stop",
                        radius,
                        direction,
                        v_start,
                    )
                )

        return trajectories

    def generate_quick_set(self) -> list[ReferenceTrajectory]:
        """生成一组更小的轨迹集合，供快速测试使用。"""
        return [
            self._generate_straight("straight_slow", "Straight at 10 m/s", 10.0),
            self._generate_straight("straight_fast", "Straight at 20 m/s", 20.0),
            self._generate_turn(
                "left_tight", "Left turn, radius 30m", 30.0, 10.0, direction=1
            ),
            self._generate_turn(
                "left_wide", "Left turn, radius 100m", 100.0, 15.0, direction=1
            ),
            self._generate_turn(
                "right_tight", "Right turn, radius 30m", 30.0, 10.0, direction=-1
            ),
            self._generate_turn(
                "right_wide", "Right turn, radius 100m", 100.0, 15.0, direction=-1
            ),
            self._generate_speed_change(
                "accel_5to20", "Accelerate 5 to 20 m/s", 5.0, 20.0
            ),
            self._generate_speed_change(
                "decel_20to5", "Decelerate 20 to 5 m/s", 20.0, 5.0
            ),
            self._generate_turn_with_speed_change(
                "combined_left_accel", "Left turn with accel", 80.0, 1, 12.0, 15.0
            ),
            self._generate_turn_with_speed_change(
                "combined_right_decel", "Right turn with decel", 80.0, -1, 15.0, 12.0
            ),
            # 起步再转弯场景
            self._generate_stop_then_go_with_turn(
                "stop_go_left", "Stop then left turn to 10 m/s", 80.0, 1, 10.0
            ),
            self._generate_stop_then_go_with_turn(
                "stop_go_right", "Stop then right turn to 10 m/s", 80.0, -1, 10.0
            ),
            # 转弯中减速到停车场景
            self._generate_turn_to_stop(
                "turn_stop_left", "Left turn from 12 m/s to stop", 80.0, 1, 12.0
            ),
            self._generate_turn_to_stop(
                "turn_stop_right", "Right turn from 12 m/s to stop", 80.0, -1, 12.0
            ),
        ]

    def _generate_straight(
        self, name: str, description: str, speed: float
    ) -> ReferenceTrajectory:
        """生成恒定速度的直线轨迹。"""
        points = []
        n_steps = int(self.TRAJECTORY_DURATION_S * 1e6 / self.DT_US)

        for i in range(n_steps + 1):
            t_us = i * self.DT_US
            t_s = t_us / 1e6
            points.append(
                TrajectoryPoint(
                    timestamp_us=t_us,
                    x=speed * t_s,
                    y=0.0,
                    yaw=0.0,
                    vx=speed,
                )
            )

        sim_steps = int(self.SIMULATION_DURATION_S * 1e6 / self.DT_US)
        return ReferenceTrajectory(
            name=name,
            description=description,
            points=points,
            simulation_duration_us=sim_steps * self.DT_US,
            trajectory_duration_us=n_steps * self.DT_US,
        )

    def _generate_turn(
        self,
        name: str,
        description: str,
        radius: float,
        speed: float,
        direction: int,
    ) -> ReferenceTrajectory:
        """生成固定转弯半径的轨迹。

        参数:
            radius: 转弯半径，单位米。
            speed: 恒定速度，单位 m/s。
            direction: `1` 表示左转，`-1` 表示右转。
        """
        points = []
        n_steps = int(self.TRAJECTORY_DURATION_S * 1e6 / self.DT_US)
        angular_rate = direction * speed / radius

        for i in range(n_steps + 1):
            t_us = i * self.DT_US
            t_s = t_us / 1e6

            # 沿圆弧积分位置
            yaw = angular_rate * t_s
            # 位置由速度积分得到
            if abs(angular_rate) > 1e-6:
                x = (speed / angular_rate) * math.sin(yaw)
                y = (speed / angular_rate) * (1 - math.cos(yaw))
            else:
                x = speed * t_s
                y = 0.0

            points.append(
                TrajectoryPoint(
                    timestamp_us=t_us,
                    x=x,
                    y=y,
                    yaw=yaw,
                    vx=speed,
                )
            )

        sim_steps = int(self.SIMULATION_DURATION_S * 1e6 / self.DT_US)
        return ReferenceTrajectory(
            name=name,
            description=description,
            points=points,
            simulation_duration_us=sim_steps * self.DT_US,
            trajectory_duration_us=n_steps * self.DT_US,
        )

    def _generate_speed_change(
        self, name: str, description: str, v_start: float, v_end: float
    ) -> ReferenceTrajectory:
        """生成速度变化的直线轨迹。

        前半段速度线性变化，后半段保持恒定。
        """
        points = []
        n_steps = int(self.TRAJECTORY_DURATION_S * 1e6 / self.DT_US)
        ramp_steps = n_steps // 2

        x = 0.0
        for i in range(n_steps + 1):
            t_us = i * self.DT_US

            # 前半段做线性速度爬升/下降
            if i <= ramp_steps:
                alpha = i / ramp_steps
                vx = v_start + alpha * (v_end - v_start)
            else:
                vx = v_end

            points.append(
                TrajectoryPoint(
                    timestamp_us=t_us,
                    x=x,
                    y=0.0,
                    yaw=0.0,
                    vx=vx,
                )
            )

            # 积分得到位置
            if i < n_steps:
                dt = self.DT_US / 1e6
                x += vx * dt

        sim_steps = int(self.SIMULATION_DURATION_S * 1e6 / self.DT_US)
        return ReferenceTrajectory(
            name=name,
            description=description,
            points=points,
            simulation_duration_us=sim_steps * self.DT_US,
            trajectory_duration_us=n_steps * self.DT_US,
        )

    def _generate_turn_with_speed_change(
        self,
        name: str,
        description: str,
        radius: float,
        direction: int,
        v_start: float,
        v_end: float,
    ) -> ReferenceTrajectory:
        """生成带速度变化的转弯轨迹。"""
        points = []
        n_steps = int(self.TRAJECTORY_DURATION_S * 1e6 / self.DT_US)
        ramp_steps = n_steps // 2

        x, y, yaw = 0.0, 0.0, 0.0

        for i in range(n_steps + 1):
            t_us = i * self.DT_US

            # 前半段做线性速度爬升/下降
            if i <= ramp_steps:
                alpha = i / ramp_steps
                vx = v_start + alpha * (v_end - v_start)
            else:
                vx = v_end

            points.append(
                TrajectoryPoint(
                    timestamp_us=t_us,
                    x=x,
                    y=y,
                    yaw=yaw,
                    vx=vx,
                )
            )

            # 积分得到下一步状态
            if i < n_steps:
                dt = self.DT_US / 1e6
                angular_rate = direction * vx / radius
                yaw += angular_rate * dt
                x += vx * math.cos(yaw) * dt
                y += vx * math.sin(yaw) * dt

        sim_steps = int(self.SIMULATION_DURATION_S * 1e6 / self.DT_US)
        return ReferenceTrajectory(
            name=name,
            description=description,
            points=points,
            simulation_duration_us=sim_steps * self.DT_US,
            trajectory_duration_us=n_steps * self.DT_US,
        )

    def _generate_stop_then_go_with_turn(
        self,
        name: str,
        description: str,
        radius: float,
        direction: int,
        v_end: float,
    ) -> ReferenceTrajectory:
        """生成先静止、再加速进入转弯的轨迹。

        前半段：车辆保持静止（`vx=0`）
        后半段：边转弯边平缓加速

        参数:
            radius: 转弯半径，单位米。
            direction: `1` 表示左转，`-1` 表示右转。
            v_end: 最终速度，单位 m/s。
        """
        points = []
        n_steps = int(self.TRAJECTORY_DURATION_S * 1e6 / self.DT_US)
        stop_steps = n_steps // 2  # 前半段保持静止
        accel_steps = n_steps - stop_steps  # 后半段开始加速

        x, y, yaw = 0.0, 0.0, 0.0

        for i in range(n_steps + 1):
            t_us = i * self.DT_US

            if i <= stop_steps:
                # 前半段：静止
                vx = 0.0
            else:
                # 后半段：线性加速到 v_end
                alpha = (i - stop_steps) / accel_steps
                vx = alpha * v_end

            points.append(
                TrajectoryPoint(
                    timestamp_us=t_us,
                    x=x,
                    y=y,
                    yaw=yaw,
                    vx=vx,
                )
            )

            # 积分得到下一步状态
            if i < n_steps and vx > 0:
                dt = self.DT_US / 1e6
                angular_rate = direction * vx / radius
                yaw += angular_rate * dt
                x += vx * math.cos(yaw) * dt
                y += vx * math.sin(yaw) * dt

        sim_steps = int(self.SIMULATION_DURATION_S * 1e6 / self.DT_US)
        return ReferenceTrajectory(
            name=name,
            description=description,
            points=points,
            simulation_duration_us=sim_steps * self.DT_US,
            trajectory_duration_us=n_steps * self.DT_US,
        )

    def _generate_turn_to_stop(
        self,
        name: str,
        description: str,
        radius: float,
        direction: int,
        v_start: float,
    ) -> ReferenceTrajectory:
        """生成边转弯边减速直到完全停车的轨迹。

        前 25%：保持恒速并转弯
        25% 到 75%：转弯过程中线性减速到停车
        75% 到 100%：保持静止

        参数:
            radius: 转弯半径，单位米。
            direction: `1` 表示左转，`-1` 表示右转。
            v_start: 初始速度，单位 m/s。
        """
        points = []
        n_steps = int(self.TRAJECTORY_DURATION_S * 1e6 / self.DT_US)
        constant_steps = n_steps // 4  # 前 25% 保持恒速
        decel_steps = n_steps // 2  # 25% 到 75% 逐步减速
        # 剩余 25% 保持静止

        x, y, yaw = 0.0, 0.0, 0.0

        for i in range(n_steps + 1):
            t_us = i * self.DT_US

            if i <= constant_steps:
                # 前 25%：恒速
                vx = v_start
            elif i <= constant_steps + decel_steps:
                # 25% 到 75%：线性减速到 0
                alpha = (i - constant_steps) / decel_steps
                vx = v_start * (1 - alpha)
            else:
                # 75% 到 100%：静止
                vx = 0.0

            points.append(
                TrajectoryPoint(
                    timestamp_us=t_us,
                    x=x,
                    y=y,
                    yaw=yaw,
                    vx=vx,
                )
            )

            # 积分得到下一步状态
            if i < n_steps and vx > 0:
                dt = self.DT_US / 1e6
                angular_rate = direction * vx / radius
                yaw += angular_rate * dt
                x += vx * math.cos(yaw) * dt
                y += vx * math.sin(yaw) * dt

        sim_steps = int(self.SIMULATION_DURATION_S * 1e6 / self.DT_US)
        return ReferenceTrajectory(
            name=name,
            description=description,
            points=points,
            simulation_duration_us=sim_steps * self.DT_US,
            trajectory_duration_us=n_steps * self.DT_US,
        )

    def get_horizon_at_time(
        self, trajectory: ReferenceTrajectory, current_time_us: int
    ) -> list[TrajectoryPoint]:
        """提取从 `current_time_us` 开始的规划时域。

        会返回从 `current_time_us` 起始的 `HORIZON_POINTS` 个点。
        若轨迹在时域结束前已经结束，则重复使用最后一个点补齐。
        """
        horizon = []
        for i in range(self.HORIZON_POINTS):
            target_time = current_time_us + i * self.DT_US

            # 找到时间不早于 target_time 的第一个轨迹点
            point = None
            for p in trajectory.points:
                if p.timestamp_us >= target_time:
                    point = p
                    break

            if point is None:
                # 已超出轨迹末尾，使用最后一个点补齐
                point = trajectory.points[-1]

            horizon.append(point)

        return horizon
