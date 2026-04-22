# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""
基于平面动态自行车模型的车辆动力学模型。

VehicleModel 类对车辆动力学进行仿真，并在每次 advance 调用后计算相对位姿增量。
被 System 类用于车辆仿真。
"""

import logging
import math
from dataclasses import dataclass

import numpy as np
from alpasim_utils.geometry import Pose


class VehicleModel:
    """用于车辆仿真的平面动态自行车模型。

    状态向量为：
        [x, y, yaw, vx_cg, vy_cg, yaw_rate, steering_angle, acceleration]

    其中各分量含义：
        - x, y, yaw：惯性坐标系中 rig 原点的位置与航向角
        - vx_cg, vy_cg：车体坐标系下质心的纵向和横向速度分量
        - yaw_rate：车体坐标系下的横摆角速度
        - steering_angle：前轮转向角（一阶滤波后的状态）
        - acceleration：纵向加速度（一阶滤波后的状态）

    注意：速度在质心（CG）处测量，而接口（轨迹、gRPC状态）使用 rig 坐标系下的速度。
    注意：横向动力学与纵向动力学解耦处理。
    """

    @dataclass
    class Parameters:
        """车辆模型参数，默认值来自 Ford Fusion 车型。"""

        mass: float = 2014.4              # 整车质量 [kg]
        inertia: float = 3414.2           # 绕 z 轴的转动惯量 [kg·m²]
        l_rig_to_cg: float = 1.59         # rig 原点到质心的纵向距离 [m]
        wheelbase: float = 2.85           # 轴距 [m]
        front_cornering_stiffness: float = 93534.5   # 前轮侧偏刚度 [N/rad]
        rear_cornering_stiffness: float = 176162.1   # 后轮侧偏刚度 [N/rad]
        steering_time_constant: float = 0.1          # 转向响应时间常数 [s]
        acceleration_time_constant: float = 0.1      # 加速度响应时间常数 [s]
        kinematic_threshold_speed: float = 5.0       # 切换到运动学模型的速度阈值 [m/s]

    def __init__(
        self,
        initial_velocity: np.ndarray,
        initial_yaw_rate: float,
    ):
        """初始化车辆模型。

        参数：
            initial_velocity: rig 坐标系下的初始速度 [vx, vy]（单位：m/s）
            initial_yaw_rate: rig 坐标系下的初始横摆角速度（单位：rad/s）
        """
        self._parameters = self.Parameters()  # 使用默认车辆参数

        # 根据初始运动条件用运动学关系估算初始转向角：delta ≈ atan(yaw_rate / vx * L)
        if initial_velocity[0] > 0.25:
            initial_steering_angle = math.atan(
                initial_yaw_rate / initial_velocity[0] * self._parameters.wheelbase
            )
        else:
            initial_steering_angle = 0.0  # 速度过低时默认转向角为零，避免除零问题

        # 初始化状态向量
        self._state = np.array(
            [
                0.0,                    # x：惯性系下纵向位置
                0.0,                    # y：惯性系下横向位置
                0.0,                    # yaw：航向角（偏航角）
                initial_velocity[0],    # vx_cg：质心纵向速度
                initial_velocity[1],    # vy_cg：质心横向速度
                initial_yaw_rate,       # yaw_rate：横摆角速度
                initial_steering_angle, # steering_angle：前轮转向角状态
                0.0,                    # acceleration：纵向加速度状态
            ]
        )

        # 存储上一步计算得到的加速度 [d_vx_cg, d_vy_cg, d_yaw_rate]
        self._accelerations = np.array([0.0, 0.0, 0.0])

    @property
    def parameters(self) -> "VehicleModel.Parameters":
        """获取车辆模型参数。"""
        return self._parameters

    @property
    def state(self) -> np.ndarray:
        """获取当前车辆状态向量。"""
        return self._state

    @property
    def front_steering_angle(self) -> float:
        """获取当前前轮转向角（state[6]，单位：rad）。"""
        return self._state[6]

    @property
    def accelerations(self) -> np.ndarray:
        """获取上一步在质心坐标系下计算得到的加速度。

        返回：
            加速度数组 [d_vx_cg, d_vy_cg, d_yaw_rate]，其中：
            - d_vx_cg：质心纵向加速度 [m/s²]
            - d_vy_cg：质心横向加速度 [m/s²]
            - d_yaw_rate：横摆角加速度 [rad/s²]
        """
        return self._accelerations

    def reset_origin(self) -> None:
        """将位置状态重置为原点，即 (x, y, yaw) = 0。

        在每次步进前调用，以便将步进结果解释为相对位姿增量。
        """
        self._state[:3] = 0.0

    def set_velocity(self, v_cg_x: float, v_cg_y: float) -> None:
        """设置质心在车体坐标系下的速度（用于强制同步仿真状态）。

        参数：
            v_cg_x: 质心纵向速度 [m/s]
            v_cg_y: 质心横向速度 [m/s]
        """
        self._state[3] = v_cg_x
        self._state[4] = v_cg_y

    def advance(self, u: np.ndarray, dt: float) -> Pose:
        """将车辆模型向前推进 dt 秒。

        使用二阶龙格-库塔（RK2/中点法）积分，并采用子步长控制以保证精度。

        参数：
            u: 控制输入 [steering_cmd（转向角指令，rad）, accel_cmd（纵向加速度指令，m/s²）]
            dt: 仿真时间步长（单位：秒）

        返回：
            若在调用前执行了 reset_origin，则返回本步的相对位姿增量
            （pose_rig_t0_to_rig_t1）；否则返回惯性系下的绝对位姿。
        """
        DT_STEP_MAX = 0.01  # 子步长上限：10ms，保证积分稳定性

        logging.debug("state: %s, u: %s, dt: %s", self._state, u, dt)

        total_time = 0.0
        while total_time < dt:
            step_dt = min(DT_STEP_MAX, dt - total_time)  # 取子步长，不超过剩余时间
            total_time += step_dt

            # 二阶龙格-库塔积分（中点法）：
            # k1 = f(x_n)，k2 = f(x_n + k1/2)，x_{n+1} = x_n + k2
            k1 = step_dt * self._derivs(self._state, u)
            k2 = step_dt * self._derivs(self._state + k1 / 2.0, u)
            self._state += k2
            self._state[3] = max(0.0, self._state[3])  # 限制纵向速度不小于零（不允许倒车）

        # 以最终状态重新计算导数，存储当前步的加速度供外部读取
        final_derivs = self._derivs(self._state, u)
        self._accelerations = np.array(
            [final_derivs[3], final_derivs[4], final_derivs[5]]
            # 分别对应：纵向加速度、横向加速度、横摆角加速度
        )

        logging.debug("state (after prop): %s", self._state)

        # 用积分后的位置和航向角构造位姿对象（四元数仅包含偏航旋转）
        return Pose(
            np.array([self._state[0], self._state[1], 0], dtype=np.float32),  # 位置 [x, y, 0]
            np.array(
                [0, 0, math.sin(self._state[2] / 2), math.cos(self._state[2] / 2)],
                dtype=np.float32,
            ),  # 偏航四元数 [0, 0, sin(yaw/2), cos(yaw/2)]
        )

    def _derivs(self, state: np.ndarray, u: np.ndarray) -> np.ndarray:
        """计算车辆状态向量的时间导数。

        根据当前纵向速度自动选择运动学模型（低速）或动态自行车模型（高速）。

        参数：
            state: 当前状态向量 [x, y, yaw, vx_cg, vy_cg, yaw_rate, steering_angle, acceleration]
            u: 控制输入 [steering_cmd（转向角指令），accel_cmd（纵向加速度指令）]

        返回：
            与状态向量等长的导数向量
            [dx, dy, dyaw, d_vx, d_vy, d_yaw_rate, d_steering, d_accel]
        """
        # 从状态向量中提取各分量
        yaw_angle = state[2]              # 当前航向角（rad）
        v_x = state[3]                    # 质心纵向速度（m/s）
        v_y = state[4]                    # 质心横向速度（m/s）
        yaw_rate = state[5]               # 横摆角速度（rad/s）
        front_steering_angle = state[6]   # 前轮转向角状态（rad）
        longitudinal_acceleration = state[7]  # 纵向加速度状态（m/s²）

        # 根据纵向速度判断使用运动学模型还是动态模型
        use_kinematic_model = v_x < self._parameters.kinematic_threshold_speed

        if use_kinematic_model:
            # ---- 低速运动学模型：将系统向无侧滑稳态拉回 ----
            # 稳态横向速度（基于阿克曼转向几何，后轴无侧滑假设）
            steady_state_v_y = (
                v_x
                * front_steering_angle
                * self._parameters.l_rig_to_cg
                / self._parameters.wheelbase
            )
            # 稳态横摆角速度（基于阿克曼转向几何）
            steady_state_yaw_rate = (
                v_x * front_steering_angle / self._parameters.wheelbase
            )
            GAIN = 10.0  # 拉回稳态的比例增益
            v_y_rig = 0.0  # 低速运动学假设后轮无侧滑，rig 处横向速度为零
            d_v_y = GAIN * (steady_state_v_y - v_y)            # 横向速度导数：向稳态收敛
            d_yaw_rate = GAIN * (steady_state_yaw_rate - yaw_rate)  # 横摆角速度导数：向稳态收敛
        else:
            # ---- 高速动态自行车模型（线性轮胎力模型）----
            kinetic_mass = self._parameters.mass * v_x        # 等效动态质量（用于线性化）
            kinetic_inertia = self._parameters.inertia * v_x  # 等效动态转动惯量
            lf = self._parameters.wheelbase - self._parameters.l_rig_to_cg  # 前轴到质心距离
            lf_caf = lf * self._parameters.front_cornering_stiffness   # lf × Caf
            lr_car = (
                self._parameters.l_rig_to_cg * self._parameters.rear_cornering_stiffness
            )  # lr × Car
            lf_sq_caf = lf * lf_caf                               # lf² × Caf
            lr_sq_car = self._parameters.l_rig_to_cg * lr_car     # lr² × Car

            # 横向动力学线性状态空间矩阵 A 的各元素
            # 方程：[d_vy, d_yaw_rate]' = A * [vy, yaw_rate]' + B * delta
            a_00 = (
                -2
                * (
                    self._parameters.front_cornering_stiffness
                    + self._parameters.rear_cornering_stiffness
                )
                / kinetic_mass
            )  # A[0,0]：横向力/横向速度项
            a_01 = -v_x - 2 * (lf_caf - lr_car) / kinetic_mass   # A[0,1]：横向力/横摆角速度项
            a_10 = -2 * (lf_caf - lr_car) / kinetic_inertia       # A[1,0]：偏航力矩/横向速度项
            a_11 = -2 * (lf_sq_caf + lr_sq_car) / kinetic_inertia  # A[1,1]：偏航力矩/横摆角速度项

            # 输入矩阵 B 的各元素（前轮转向角到横向力和偏航力矩）
            b_00 = (
                2 * self._parameters.front_cornering_stiffness / self._parameters.mass
            )  # B[0,0]：前轮转向角对横向加速度的影响
            b_10 = 2 * lf_caf / self._parameters.inertia  # B[1,0]：前轮转向角对横摆角加速度的影响

            # rig 处横向速度（用于位置积分中的运动学方程）
            v_y_rig = v_y - state[5] * self._parameters.l_rig_to_cg

            # 线性动态自行车模型横向动力学方程
            d_v_y = a_00 * v_y + a_01 * yaw_rate + b_00 * front_steering_angle
            d_yaw_rate = a_10 * v_y + a_11 * yaw_rate + b_10 * front_steering_angle

        # 从控制输入中提取指令值
        front_steering_angle_cmd = u[0]          # 转向角指令（rad）
        longitudinal_acceleration_cmd = u[1]     # 纵向加速度指令（m/s²）

        # 返回完整状态导数向量
        return np.array(
            [
                # 位置导数：通过航向角将车体速度投影到惯性系
                v_x * math.cos(yaw_angle) - v_y_rig * math.sin(yaw_angle),  # dx
                v_x * math.sin(yaw_angle) + v_y_rig * math.cos(yaw_angle),  # dy
                yaw_rate,                # dyaw：航向角导数等于横摆角速度
                longitudinal_acceleration,  # d_vx：纵向速度导数等于纵向加速度状态
                d_v_y,                   # d_vy：横向速度导数（由模型计算得到）
                d_yaw_rate,              # d_yaw_rate：横摆角速度导数
                # 转向角状态：通过一阶低通滤波跟踪指令值
                (front_steering_angle_cmd - front_steering_angle)
                / self._parameters.steering_time_constant,
                # 加速度状态：通过一阶低通滤波跟踪指令值
                (longitudinal_acceleration_cmd - longitudinal_acceleration)
                / self._parameters.acceleration_time_constant,
            ]
        )
