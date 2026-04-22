# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Brayden Zhang
# Copyright (c) 2025 NVIDIA Corporation

"""VAM Driver 的轨迹优化模块。

该模块使用经典数值优化方法对模型预测轨迹做后处理，目标是提升轨迹平滑性，
并尽量满足车辆舒适性约束。

实现思路参考：
https://drive.google.com/file/d/1u-Hmpc304HySIXZwrptJnPQTT3fbC1Jz/view
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    """封装一次轨迹优化的输出结果。"""

    trajectory: np.ndarray  # Optimized trajectory [N, 3] (x, y, heading)
    success: bool
    iterations: Optional[int] = None
    final_cost: Optional[float] = None
    message: str = ""


@dataclass
class VehicleConstraints:
    """描述车辆运动学和乘坐舒适性约束。"""

    max_deviation: float = 2.0  # Maximum deviation from original trajectory (meters)
    max_heading_change: float = 0.5236  # ~30 degrees in radians
    max_speed: float = 15.0  # m/s
    max_accel: float = 5.0  # m/s²

    # 舒适性阈值，来源于 PDMS 规范。
    max_abs_yaw_rate: float = 0.95  # rad/s
    max_abs_yaw_acc: float = 1.93  # rad/s²
    max_lon_acc_pos: float = 4.89  # m/s²
    max_lon_acc_neg: float = -4.05  # m/s²
    max_abs_lon_jerk: float = 8.37  # m/s³


class TrajectoryOptimizer:
    """面向平滑性与舒适性的轨迹优化器。

    该类会以 VAM 模型输出的轨迹为初值，通过代价函数和约束条件做数值优化，
    在尽量保持原始规划意图的同时削弱抖动、限制不舒适的动态变化。
    """

    def __init__(
        self,
        smoothness_weight: float = 1.0,
        deviation_weight: float = 0.1,
        comfort_weight: float = 2.0,
        max_iterations: int = 100,
        # Frenet/重定时相关配置
        enable_frenet_retiming: bool = True,
        retime_alpha: float = 0.25,
    ):
        """初始化轨迹优化器。

        Args:
            smoothness_weight: 轨迹平滑项权重，对曲率变化施加惩罚。
            deviation_weight: 偏离原始轨迹的惩罚权重。
            comfort_weight: 舒适性软约束惩罚权重。
            max_iterations: 优化最大迭代次数。
            enable_frenet_retiming: 是否先沿路径弧长重分布 waypoint。
            retime_alpha: 重分布强度，取值范围 `[0, 1]`，越大越强调近场密度。
        """
        self.smoothness_weight = smoothness_weight
        self.deviation_weight = deviation_weight
        self.comfort_weight = comfort_weight
        self.max_iterations = max_iterations
        self.enable_frenet_retiming = bool(enable_frenet_retiming)
        self.retime_alpha = float(np.clip(retime_alpha, 0.0, 1.0))

    def optimize(
        self,
        trajectory: np.ndarray,
        time_step: float = 0.5,
        vehicle_constraints: Optional[VehicleConstraints] = None,
        retime_in_frenet: Optional[bool] = None,
        retime_alpha: Optional[float] = None,
    ) -> OptimizationResult:
        """优化轨迹的平滑性与舒适性。

        Args:
            trajectory: rig/ego 坐标系下的原始轨迹，形状为 `[N, 3]`，
                每一行为 `(x, y, heading)`。
            time_step: 相邻 waypoint 的时间间隔，单位秒。
            vehicle_constraints: 车辆运动学与舒适性约束。
            retime_in_frenet: 是否开启 Frenet 风格的 waypoint 重分布，可覆盖默认配置。
            retime_alpha: 重分布强度，可覆盖默认配置。

        返回:
            包含优化后轨迹和元信息的 `OptimizationResult`。
        """
        if trajectory is None or len(trajectory) < 2:
            return OptimizationResult(
                trajectory=trajectory if trajectory is not None else np.array([]),
                success=False,
                message="Trajectory too short to optimize",
            )

        # 统一转换成 numpy 数组，便于后续交给 scipy 优化器处理。
        if hasattr(trajectory, "detach"):  # torch.Tensor
            trajectory = trajectory.detach().cpu().numpy()
        trajectory = np.asarray(trajectory, dtype=np.float64)

        if trajectory.shape[1] < 3:
            return OptimizationResult(
                trajectory=trajectory,
                success=False,
                message="Trajectory must have shape [N, 3] (x, y, heading)",
            )

        original_trajectory = trajectory.copy()
        constraints = vehicle_constraints or VehicleConstraints()

        # 合并实例级默认值和本次调用传入参数，确定是否启用重定时。
        use_retiming = (
            self.enable_frenet_retiming
            if retime_in_frenet is None
            else bool(retime_in_frenet)
        )
        alpha = (
            self.retime_alpha
            if retime_alpha is None
            else float(np.clip(retime_alpha, 0.0, 1.0))
        )

        # 先在 Frenet/路径弧长意义下重分布初始轨迹点，把前段轨迹适度“拉密”，
        # 能让优化器更早关注近场控制质量，也能降低原始模型输出局部抖动的影响。
        # 先基于路径弧长重排 waypoint，作为优化初值。
        if use_retiming:
            try:
                initial_guess = self._retime_along_path(
                    original_trajectory, alpha=alpha
                )
            except Exception as e:
                logger.debug("Retiming failed, using original: %s", e)
                initial_guess = original_trajectory
        else:
            initial_guess = original_trajectory

        # 构造优化目标函数。
        cost_fn = self._create_cost_function(
            original_trajectory, time_step, constraints
        )

        # 构造变量边界，限制位置和航向相对原轨迹的偏移量。
        bounds = self._create_bounds(original_trajectory, constraints)

        # 构造显式约束，固定首尾点并可选强制满足舒适性上限。
        opt_constraints = self._create_constraints(
            original_trajectory, time_step, constraints, enforce_comfort=True
        )

        # 执行数值优化。
        x0 = initial_guess.flatten()

        try:
            # 先尝试 L-BFGS-B。它更稳定，虽然不支持一般约束，但能处理变量边界。
            result = minimize(
                cost_fn,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": self.max_iterations, "ftol": 1e-6},
            )

            if not result.success:
                # 若失败，则退化到支持约束的 SLSQP。
                result = minimize(
                    cost_fn,
                    x0,
                    method="SLSQP",
                    bounds=bounds,
                    constraints=opt_constraints,
                    options={"maxiter": self.max_iterations, "ftol": 1e-6},
                )

            if result.success:
                optimized = result.x.reshape(-1, 3)
                return OptimizationResult(
                    trajectory=optimized,
                    success=True,
                    iterations=getattr(result, "nit", None),
                    final_cost=float(result.fun),
                    message=str(result.message),
                )
            else:
                logger.warning("Optimization did not converge: %s", result.message)
                return OptimizationResult(
                    trajectory=original_trajectory,
                    success=False,
                    message=f"Optimization failed: {result.message}",
                )

        except Exception as e:
            logger.warning("Optimization error: %s", e)
            return OptimizationResult(
                trajectory=original_trajectory,
                success=False,
                message=f"Optimization error: {e}",
            )

    def _create_cost_function(
        self,
        original_trajectory: np.ndarray,
        time_step: float,
        constraints: VehicleConstraints,
    ):
        """构造供优化器调用的目标函数。"""

        def cost_function(x: np.ndarray) -> float:
            """把一维优化变量还原成轨迹，并计算总代价。"""
            traj = x.reshape(-1, 3)

            # 总目标由三部分组成：
            # 1. 平滑项约束二阶差分，抑制轨迹振荡；
            # 2. 偏移项限制与网络原始输出偏离过大；
            # 3. 舒适性软约束惩罚过高的角速度、加速度和 jerk。
            # 平滑项：抑制二阶差分过大带来的轨迹抖动。
            smoothness_cost = self._compute_smoothness_cost(traj)

            # 偏移项：避免优化结果与原始网络输出偏离过远。
            deviation_cost = float(np.sum((traj - original_trajectory) ** 2))

            # 舒适性软约束：超限越多，惩罚越大。
            comfort_penalty = self._compute_comfort_penalty(
                traj, time_step, constraints
            )

            total = (
                self.smoothness_weight * smoothness_cost
                + self.deviation_weight * deviation_cost
                + self.comfort_weight * comfort_penalty
            )
            return total

        return cost_function

    def _compute_smoothness_cost(self, trajectory: np.ndarray) -> float:
        """用二阶差分衡量轨迹平滑程度。"""
        if trajectory.shape[0] < 3:
            return 0.0

        # 位置二阶差分近似离散曲率，值越大说明轨迹弯折越剧烈。
        # 位置二阶差分可近似反映离散曲率变化。
        p = trajectory[:, :2]
        ddp = p[2:] - 2 * p[1:-1] + p[:-2]
        pos_smooth = float(np.sum(np.linalg.norm(ddp, axis=1) ** 2))

        # 航向角差分需要做 wrap 处理，否则跨越 -pi / pi 边界时会出现伪大角度变化。
        # 航向角二阶差分前需要先做角度 wrap，避免跨越 ±pi 时产生伪突变。
        yaw = trajectory[:, 2]
        dyaw1 = np.arctan2(np.sin(yaw[1:] - yaw[:-1]), np.cos(yaw[1:] - yaw[:-1]))
        if len(dyaw1) < 2:
            return pos_smooth
        dyaw2 = np.arctan2(
            np.sin(dyaw1[1:] - dyaw1[:-1]), np.cos(dyaw1[1:] - dyaw1[:-1])
        )
        yaw_smooth = float(np.sum(dyaw2**2))

        return pos_smooth + yaw_smooth

    def _compute_comfort_penalty(
        self,
        trajectory: np.ndarray,
        dt: float,
        constraints: VehicleConstraints,
    ) -> float:
        """计算舒适性指标超限时的软惩罚。"""
        if trajectory.shape[0] < 4:
            return 0.0

        yaw_rate, yaw_acc, lon_a, lon_j = self._compute_kinematics(trajectory, dt)

        def over_abs(arr: np.ndarray, limit: float) -> np.ndarray:
            """计算绝对值约束的超限量，未超限部分记为 0。"""
            return np.maximum(0.0, np.abs(arr) - limit)

        def over_upper(arr: np.ndarray, limit: float) -> np.ndarray:
            """计算上界约束的超限量，超过上界的部分为正。"""
            return np.maximum(0.0, arr - limit)

        def over_lower(arr: np.ndarray, limit: float) -> np.ndarray:
            """计算下界约束的超限量，低于下界的部分为正。"""
            return np.maximum(0.0, limit - arr)

        p_yaw_rate = over_abs(yaw_rate, constraints.max_abs_yaw_rate)
        p_yaw_acc = over_abs(yaw_acc, constraints.max_abs_yaw_acc)
        p_lon_a = np.sqrt(
            over_upper(lon_a, constraints.max_lon_acc_pos) ** 2
            + over_lower(lon_a, constraints.max_lon_acc_neg) ** 2
        )
        p_lon_j = over_abs(lon_j, constraints.max_abs_lon_jerk)

        penalty = (
            np.mean(p_yaw_rate**2)
            + np.mean(p_yaw_acc**2)
            + 1.5 * np.mean(p_lon_a**2)
            + 1.5 * np.mean(p_lon_j**2)
        )
        return float(penalty)

    def _compute_kinematics(
        self, trajectory: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """从离散轨迹中估计角速度、角加速度、纵向加速度和纵向 jerk。"""
        dt = max(float(dt), 1e-3)
        x = trajectory[:, 0]
        y = trajectory[:, 1]
        yaw = trajectory[:, 2]

        vx = np.gradient(x, dt)
        vy = np.gradient(y, dt)

        # 先把平面速度投影到车辆朝向上得到纵向速度，再继续求导得到加速度与 jerk。
        # 这一组量正是舒适性约束关注的核心指标。
        # 把平面速度投影到车头方向，得到车辆纵向速度。
        lon_v = vx * np.cos(yaw) + vy * np.sin(yaw)
        lon_a = np.gradient(lon_v, dt)
        lon_j = np.gradient(lon_a, dt)

        yaw_rate = np.gradient(yaw, dt)
        yaw_acc = np.gradient(yaw_rate, dt)

        return yaw_rate, yaw_acc, lon_a, lon_j

    def _create_bounds(
        self,
        original_trajectory: np.ndarray,
        constraints: VehicleConstraints,
    ) -> List[Tuple[float, float]]:
        """为每个轨迹点创建位置和航向的优化边界。"""
        bounds = []
        for i in range(len(original_trajectory)):
            bounds.extend(
                [
                    (
                        original_trajectory[i, 0] - constraints.max_deviation,
                        original_trajectory[i, 0] + constraints.max_deviation,
                    ),
                    (
                        original_trajectory[i, 1] - constraints.max_deviation,
                        original_trajectory[i, 1] + constraints.max_deviation,
                    ),
                    (
                        original_trajectory[i, 2] - constraints.max_heading_change,
                        original_trajectory[i, 2] + constraints.max_heading_change,
                    ),
                ]
            )
        return bounds

    def _create_constraints(
        self,
        original_trajectory: np.ndarray,
        time_step: float,
        constraints: VehicleConstraints,
        enforce_comfort: bool = True,
    ) -> List[Dict[str, Any]]:
        """构造优化约束，包括固定首尾点和可选的舒适性硬约束。"""
        opt_constraints = []

        # 起点保持不变，避免修改当前时刻状态。
        opt_constraints.append(
            {"type": "eq", "fun": lambda x: x[:3] - original_trajectory[0]}
        )

        # 终点保持不变，避免改变模型原本的终局意图。
        opt_constraints.append(
            {"type": "eq", "fun": lambda x: x[-3:] - original_trajectory[-1]}
        )

        # 舒适性硬约束，要求所有关键动力学指标都不超过阈值。
        if enforce_comfort:

            def comfort_margins(z: np.ndarray) -> np.ndarray:
                """计算各项舒适性约束距离上限还剩多少裕量。"""
                traj = z.reshape(-1, 3)
                yaw_rate, yaw_acc, lon_a, lon_j = self._compute_kinematics(
                    traj, time_step
                )
                margins = [
                    # 角速度约束：|yaw_rate| <= max_abs_yaw_rate
                    constraints.max_abs_yaw_rate - np.max(np.abs(yaw_rate)),
                    # 角加速度约束：|yaw_acc| <= max_abs_yaw_acc
                    constraints.max_abs_yaw_acc - np.max(np.abs(yaw_acc)),
                    # 纵向加速度上界：lon_a <= max_lon_acc_pos
                    constraints.max_lon_acc_pos - np.max(lon_a),
                    # 纵向减速度下界：lon_a >= max_lon_acc_neg
                    np.min(lon_a) - constraints.max_lon_acc_neg,
                    # 纵向 jerk 约束：|lon_j| <= max_abs_lon_jerk
                    constraints.max_abs_lon_jerk - np.max(np.abs(lon_j)),
                ]
                return np.array(margins, dtype=np.float64)

            opt_constraints.append({"type": "ineq", "fun": comfort_margins})

        return opt_constraints

    # -------------------------
    # Frenet 风格的 waypoint 重定时
    # -------------------------

    def _polyline_arclen(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """计算二维折线各点的累计弧长。"""
        if pts.shape[0] < 2:
            return np.zeros((pts.shape[0],), dtype=np.float64), np.zeros(
                (0,), dtype=np.float64
            )
        diffs = pts[1:] - pts[:-1]
        seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
        s = np.zeros((pts.shape[0],), dtype=np.float64)
        s[1:] = np.cumsum(seg_len)
        return s, seg_len

    def _sample_polyline_by_s(
        self, pts: np.ndarray, s: np.ndarray, s_query: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """按给定弧长位置对二维折线进行采样。"""
        N = pts.shape[0]
        if N == 0:
            return np.zeros((0, 2)), np.zeros((0,))

        total_s = s[-1] if len(s) > 0 else 0.0
        if total_s <= 1e-6:
            xy = np.repeat(pts[:1], repeats=len(s_query), axis=0)
            yaw = np.zeros((len(s_query),), dtype=np.float64)
            if N >= 2:
                d = pts[1] - pts[0]
                if np.hypot(d[0], d[1]) > 1e-9:
                    yaw[:] = np.arctan2(d[1], d[0])
            return xy, yaw

        xy = np.zeros((len(s_query), 2), dtype=np.float64)
        yaw = np.zeros((len(s_query),), dtype=np.float64)
        i = 0

        for k, sq in enumerate(s_query):
            sq = float(np.clip(sq, 0.0, total_s))
            while i < N - 2 and s[i + 1] < sq:
                i += 1

            ds = s[i + 1] - s[i]
            if ds <= 1e-12:
                j = i
                while j < N - 2 and (s[j + 1] - s[j]) <= 1e-12:
                    j += 1
                dvec = pts[j + 1] - pts[j] if j < N - 1 else pts[i + 1] - pts[i]
                xy[k] = pts[i]
                yaw[k] = (
                    np.arctan2(dvec[1], dvec[0])
                    if np.hypot(dvec[0], dvec[1]) > 1e-12
                    else (yaw[k - 1] if k > 0 else 0.0)
                )
            else:
                u = (sq - s[i]) / ds
                p0, p1 = pts[i], pts[i + 1]
                dvec = p1 - p0
                xy[k] = p0 + u * dvec
                yaw[k] = np.arctan2(dvec[1], dvec[0])

        return xy, yaw

    def _retime_along_path(
        self, trajectory: np.ndarray, alpha: float = 0.25
    ) -> np.ndarray:
        """沿路径弧长重新分布 waypoint，同时保持首尾点不变。

        Args:
            trajectory: 形状为 `[N, 3]` 的轨迹数组，每一行为 `(x, y, yaw)`。
            alpha: 重分布强度，取值范围 `[0, 1]`，越大越强调前段密集采样。

        返回:
            重定时后的 `[N, 3]` 轨迹，首尾点保持不变，中间点间距会重新调整。
        """
        if trajectory is None or trajectory.shape[0] < 2:
            return trajectory

        pts = np.ascontiguousarray(trajectory[:, :2], dtype=np.float64)
        s, _ = self._polyline_arclen(pts)
        total = s[-1] if len(s) > 0 else 0.0

        if total <= 1e-6:
            return trajectory

        N = trajectory.shape[0]
        t = np.linspace(0.0, 1.0, N, dtype=np.float64)

        # 使用 ease-out 形式的时间扭曲函数，把更多采样密度分配到近场。
        beta = 1.0 + 4.0 * float(np.clip(alpha, 0.0, 1.0))
        w = 1.0 - np.power(1.0 - t, beta)
        s_new = total * w

        xy_new, yaw_new = self._sample_polyline_by_s(pts, s, s_new)

        out = trajectory.copy()
        out[:, 0:2] = xy_new
        out[:, 2] = yaw_new

        # 显式恢复首尾点，避免数值采样误差带来微小偏移。
        out[0] = trajectory[0]
        out[-1] = trajectory[-1]

        return out


def add_heading_to_trajectory(xy_trajectory: np.ndarray) -> np.ndarray:
    """为 `[N, 2]` 轨迹补齐 heading 列。

    函数通过相邻位置点的位移方向估计航向角，输出 `(x, y, heading)` 三元组序列。

    Args:
        xy_trajectory: 形状为 `[N, 2]` 的平面位置轨迹。

    返回:
        形状为 `[N, 3]` 的轨迹数组，每行依次为 `(x, y, heading)`。
    """
    if xy_trajectory is None or len(xy_trajectory) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    xy = np.asarray(xy_trajectory, dtype=np.float64)
    if xy.ndim == 1:
        xy = xy.reshape(1, -1)

    N = xy.shape[0]
    headings = np.zeros(N, dtype=np.float64)

    prev_pos = np.array([0.0, 0.0])  # 默认从 ego 原点出发。
    for i in range(N):
        delta = xy[i] - prev_pos
        dist = np.hypot(delta[0], delta[1])
        if dist > 1e-4:
            headings[i] = np.arctan2(delta[1], delta[0])
        else:
            headings[i] = headings[i - 1] if i > 0 else 0.0
        prev_pos = xy[i]

    return np.column_stack([xy, headings])
