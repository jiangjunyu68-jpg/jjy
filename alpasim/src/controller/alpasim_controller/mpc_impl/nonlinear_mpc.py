# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""
基于 do_mpc/CasADi 的非线性 MPC 控制器。

使用完整的非线性自行车动力学，并通过内点法求解。
相较 `LinearMPC` 精度更高，但速度更慢。
"""

import logging
import time
import warnings

# 屏蔽 do_mpc 的已知告警
warnings.filterwarnings("ignore", message="The ONNX feature is not available")
warnings.filterwarnings("ignore", message="The opcua feature is not available")
warnings.filterwarnings("ignore", message='"is" with a literal', category=SyntaxWarning)

import casadi  # noqa: E402
import do_mpc  # noqa: E402
import numpy as np  # noqa: E402

logger = logging.getLogger(__name__)

from alpasim_controller.mpc_controller import (  # noqa: E402
    ControllerInput,
    ControllerOutput,
    MPCController,
    MPCGains,
)
from alpasim_controller.vehicle_model import VehicleModel  # noqa: E402


class NonlinearMPC(MPCController):
    """使用 do_mpc/CasADi 的非线性 MPC。

    采用完整的非线性自行车动力学，并通过内点法求解。
    精度高于 `LinearMPC`，但运行更慢。
    """

    def __init__(
        self,
        vehicle_params: VehicleModel.Parameters | None = None,
        gains: MPCGains | None = None,
    ):
        """初始化 `NonlinearMPC` 控制器。

        参数:
            vehicle_params: 动力学模型使用的车辆参数；若为 `None`，
                则采用默认参数。
            gains: 代价函数权重；若为 `None`，则采用默认权重。
        """
        self._vehicle_params = vehicle_params or VehicleModel.Parameters()
        self._gains = gains or MPCGains()
        self._model = self._build_model()
        self._mpc = None  # 首次调用时再延迟初始化

        # 保存当前参考轨迹，供 `tvp_fun` 回调读取
        self._current_reference: ControllerInput | None = None
        self._first_reference_pose_vec3: np.ndarray = np.array([0, 0, 0])
        self._first_reference_pose_yaw: float = 0.0

    @property
    def name(self) -> str:
        """
        功能: 返回当前实现的名称标识，供配置选择、日志记录和注册表查找使用。
        
        输入:
            无。
        输出:
            返回类型为 `str` 的处理结果。
        """
        return "nonlinear_mpc"

    def compute_control(self, input: ControllerInput) -> ControllerOutput:
        """使用非线性 MPC 计算最优控制。

        参数:
            input: 当前状态、参考轨迹与时间戳。

        返回:
            最优控制指令以及求解器元数据。
        """
        start_time = time.perf_counter()

        # 为 `tvp_fun` 回调保存参考轨迹（必须先于 setup/solve 设置）
        self._current_reference = input

        # 首次调用时初始化 MPC
        if self._mpc is None:
            self._setup_mpc()

        # 准备状态向量（do_mpc 期望列向量）
        x0 = input.state.reshape(-1, 1)

        # 求解
        try:
            u_opt = self._mpc.make_step(x0)
            status = "solved"
        except Exception as e:
            u_opt = np.zeros((2, 1))
            status = f"failed: {e}"
            logger.warning("Nonlinear MPC solver failed: %s", e)

        solve_time_ms = (time.perf_counter() - start_time) * 1000

        return ControllerOutput(
            control=u_opt.flatten(),
            solve_time_ms=solve_time_ms,
            status=status,
        )

    def _build_model(self) -> do_mpc.model.Model:
        """构建带自行车动力学的 do_mpc 模型。"""
        params = self._vehicle_params

        model = do_mpc.model.Model("continuous", "SX")

        # 状态变量
        model.set_variable(var_type="_x", var_name="x_rig_inertial", shape=(1, 1))
        model.set_variable(var_type="_x", var_name="y_rig_inertial", shape=(1, 1))
        yaw_angle = model.set_variable(
            var_type="_x", var_name="yaw_angle", shape=(1, 1)
        )
        v_cg_x = model.set_variable(var_type="_x", var_name="v_cg_x", shape=(1, 1))
        v_cg_y = model.set_variable(var_type="_x", var_name="v_cg_y", shape=(1, 1))
        yaw_rate = model.set_variable(var_type="_x", var_name="yaw_rate", shape=(1, 1))
        front_steering_angle = model.set_variable(
            var_type="_x", var_name="front_steering_angle", shape=(1, 1)
        )
        acceleration = model.set_variable(
            var_type="_x", var_name="acceleration", shape=(1, 1)
        )

        # 输入变量
        front_steering_angle_cmd = model.set_variable(
            var_type="_u", var_name="front_steering_angle_cmd"
        )
        acceleration_cmd = model.set_variable(
            var_type="_u", var_name="acceleration_cmd"
        )

        # 动力学系数
        EPS_SPEED = 1.0e-2
        kinetic_mass = params.mass * casadi.fmax(v_cg_x, EPS_SPEED)
        kinetic_inertia = params.inertia * casadi.fmax(v_cg_x, EPS_SPEED)
        lf = params.wheelbase - params.l_rig_to_cg
        lf_caf = lf * params.front_cornering_stiffness
        lr_car = params.l_rig_to_cg * params.rear_cornering_stiffness
        lf_sq_caf = lf * lf_caf
        lr_sq_car = params.l_rig_to_cg * lr_car

        a_00 = (
            -2
            * (params.front_cornering_stiffness + params.rear_cornering_stiffness)
            / kinetic_mass
        )
        a_01 = -v_cg_x - 2 * (lf_caf - lr_car) / kinetic_mass
        a_10 = -2 * (lf_caf - lr_car) / kinetic_inertia
        a_11 = -2 * (lf_sq_caf + lr_sq_car) / kinetic_inertia

        b_00 = 2 * params.front_cornering_stiffness / params.mass
        b_10 = 2 * lf_caf / params.inertia

        # 模型切换（运动学 / 动力学）
        use_kinematic_model = casadi.lt(v_cg_x, params.kinematic_threshold_speed)

        # 位置动力学
        model.set_rhs(
            "x_rig_inertial",
            casadi.if_else(
                use_kinematic_model,
                v_cg_x * casadi.cos(yaw_angle),
                v_cg_x * casadi.cos(yaw_angle)
                - (v_cg_y - params.l_rig_to_cg * yaw_rate) * casadi.sin(yaw_angle),
            ),
        )
        model.set_rhs(
            "y_rig_inertial",
            casadi.if_else(
                use_kinematic_model,
                v_cg_x * casadi.sin(yaw_angle),
                v_cg_x * casadi.sin(yaw_angle)
                + (v_cg_y - params.l_rig_to_cg * yaw_rate) * casadi.cos(yaw_angle),
            ),
        )
        model.set_rhs("yaw_angle", yaw_rate)
        model.set_rhs("v_cg_x", acceleration)

        # 横向动力学
        yaw_rate_kinematic = v_cg_x * front_steering_angle / params.wheelbase
        v_cg_y_kinematic = (
            v_cg_x * front_steering_angle * params.l_rig_to_cg / params.wheelbase
        )
        GAIN = 10.0

        model.set_rhs(
            "v_cg_y",
            casadi.if_else(
                use_kinematic_model,
                GAIN * (v_cg_y_kinematic - v_cg_y),
                a_00 * v_cg_y + a_01 * yaw_rate + b_00 * front_steering_angle,
            ),
        )
        model.set_rhs(
            "yaw_rate",
            casadi.if_else(
                use_kinematic_model,
                GAIN * (yaw_rate_kinematic - yaw_rate),
                a_10 * v_cg_y + a_11 * yaw_rate + b_10 * front_steering_angle,
            ),
        )

        # 执行器动力学
        model.set_rhs(
            "front_steering_angle",
            (front_steering_angle_cmd - front_steering_angle)
            / params.steering_time_constant,
        )
        model.set_rhs(
            "acceleration",
            (acceleration_cmd - acceleration) / params.acceleration_time_constant,
        )

        # 参考轨迹对应的时变参数
        model.set_variable(var_type="_tvp", var_name="x_ref")
        model.set_variable(var_type="_tvp", var_name="y_ref")
        model.set_variable(var_type="_tvp", var_name="heading_ref")
        model.set_variable(var_type="_tvp", var_name="tracking_enabled")

        model.setup()
        return model

    def _setup_mpc(self) -> None:
        """初始化 do_mpc 的 MPC 控制器。"""
        self._mpc = do_mpc.controller.MPC(self._model)

        # MPC 参数设置
        self._mpc.settings.n_horizon = self.N_HORIZON
        self._mpc.settings.t_step = self.DT_MPC
        self._mpc.settings.n_robust = 0
        self._mpc.settings.open_loop = 0
        self._mpc.settings.state_discretization = "collocation"
        self._mpc.settings.collocation_type = "radau"
        self._mpc.settings.collocation_deg = 2
        self._mpc.settings.collocation_ni = 1
        self._mpc.settings.store_full_solution = False
        self._mpc.settings.nlpsol_opts = {"ipopt.max_iter": 30}
        self._mpc.settings.supress_ipopt_output()

        # 代价函数
        term = self._model.tvp["tracking_enabled"] * (
            self._gains.long_position_weight
            * (self._model.x["x_rig_inertial"] - self._model.tvp["x_ref"]) ** 2
            + self._gains.lat_position_weight
            * (self._model.x["y_rig_inertial"] - self._model.tvp["y_ref"]) ** 2
            + self._gains.acceleration_weight * (self._model.x["acceleration"] ** 2)
            + self._gains.heading_weight
            * casadi.atan2(
                casadi.sin(self._model.x["yaw_angle"] - self._model.tvp["heading_ref"]),
                casadi.cos(self._model.x["yaw_angle"] - self._model.tvp["heading_ref"]),
            )
            ** 2
        )
        self._mpc.set_objective(mterm=term, lterm=term)

        self._mpc.set_rterm(
            front_steering_angle_cmd=self._gains.rel_front_steering_angle_weight,
            acceleration_cmd=self._gains.rel_acceleration_weight,
        )

        self._mpc.set_tvp_fun(self._tvp_fun)

        # 状态约束
        self._mpc.bounds["lower", "_x", "x_rig_inertial"] = -500
        self._mpc.bounds["upper", "_x", "x_rig_inertial"] = 500
        self._mpc.bounds["lower", "_x", "y_rig_inertial"] = -20
        self._mpc.bounds["upper", "_x", "y_rig_inertial"] = 20
        self._mpc.bounds["lower", "_x", "yaw_angle"] = -0.78
        self._mpc.bounds["upper", "_x", "yaw_angle"] = 0.78
        self._mpc.bounds["lower", "_x", "v_cg_x"] = 0.0
        self._mpc.bounds["upper", "_x", "v_cg_x"] = 35
        self._mpc.bounds["lower", "_x", "v_cg_y"] = -10
        self._mpc.bounds["upper", "_x", "v_cg_y"] = 10
        self._mpc.bounds["lower", "_x", "yaw_rate"] = -3
        self._mpc.bounds["upper", "_x", "yaw_rate"] = 3
        self._mpc.bounds["lower", "_x", "front_steering_angle"] = -0.785
        self._mpc.bounds["upper", "_x", "front_steering_angle"] = 0.785

        # 输入约束
        self._mpc.bounds["lower", "_u", "front_steering_angle_cmd"] = -2
        self._mpc.bounds["upper", "_u", "front_steering_angle_cmd"] = 2
        self._mpc.bounds["lower", "_u", "acceleration_cmd"] = -9.0
        self._mpc.bounds["upper", "_u", "acceleration_cmd"] = 6.0

        self._mpc.setup()
        self._mpc.x0 = np.zeros((8, 1))
        self._mpc.set_initial_guess()

    def _tvp_fun(self, _t_now: float) -> dict:
        """do_mpc 的时变参数函数。

        会为预测时域中的每一步提供对应的参考轨迹。
        """
        tvp_template = self._mpc.get_tvp_template()
        n_horizon = self._mpc.settings.n_horizon

        if self._current_reference is None:
            raise RuntimeError(
                "NonlinearMPC._tvp_fun called without current_reference set. "
                "This is an internal error."
            )

        ref_traj = self._current_reference.reference_trajectory
        timestamp_us = self._current_reference.timestamp_us
        idx_start = self._gains.idx_start_penalty

        dt_us = int(self.DT_MPC * 1e6)
        timestamps = np.array(
            [timestamp_us + k * dt_us for k in range(n_horizon + 1)],
            dtype=np.uint64,
        )

        # Clamp to reference trajectory range
        ref_range = ref_traj.time_range_us
        timestamps = np.clip(timestamps, ref_range.start, ref_range.stop - 1)

        # Batch interpolate using Trajectory
        ref_interp = ref_traj.interpolate(timestamps.astype(np.uint64))

        for k in range(n_horizon + 1):
            pose = ref_interp.get_pose(k)
            if k == 0:
                self._first_reference_pose_vec3 = pose.vec3
                self._first_reference_pose_yaw = pose.yaw()

            tvp_template["_tvp", k, "x_ref"] = pose.vec3[0]
            tvp_template["_tvp", k, "y_ref"] = pose.vec3[1]
            tvp_template["_tvp", k, "heading_ref"] = pose.yaw()
            tvp_template["_tvp", k, "tracking_enabled"] = 1.0 if k >= idx_start else 0.0

        return tvp_template

    @property
    def first_reference_pose_vec3(self) -> np.ndarray:
        """Get the first reference pose position (for logging)."""
        return self._first_reference_pose_vec3

    @property
    def first_reference_pose_yaw(self) -> float:
        """Get the first reference pose yaw (for logging)."""
        return self._first_reference_pose_yaw
