# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
集成可插拔 MPC 控制器的车辆仿真系统。

本模块提供 System 类，负责处理以下功能：
- 轨迹管理与坐标系变换
- 车辆模型仿真
- gRPC 请求/响应处理
- 日志记录

MPC 算法委托给 MPCController 实例执行，支持在运行时选择
不同的实现（LinearMPC 线性MPC、NonlinearMPC 非线性MPC）。
"""

import logging

import numpy as np
from alpasim_controller.mpc_controller import (
    ControllerInput,
    MPCController,
    MPCImplementation,
)
from alpasim_controller.vehicle_model import VehicleModel
from alpasim_grpc.v0 import common_pb2, controller_pb2
from alpasim_plugins.plugins import mpc_controllers
from alpasim_utils.geometry import (
    Pose,
    Trajectory,
    pose_from_grpc,
    pose_to_grpc,
    trajectory_from_grpc,
)

__all__ = ["System", "VehicleModel", "create_system"]


class System:
    """集成车辆模型与 MPC 控制器的仿真系统。"""

    def __init__(
        self,
        log_file: str,
        initial_state_grpc: common_pb2.StateAtTime,
        controller: MPCController,
    ):
        """初始化仿真系统。

        参数：
            log_file: CSV 日志文件路径
            initial_state_grpc: 来自 gRPC 的初始车辆状态
            controller: 用于计算控制量的 MPCController 实例
        """
        self._timestamp_us = initial_state_grpc.timestamp_us  # 当前时间戳（微秒）
        self._reference_trajectory = None  # 参考轨迹，初始为空
        initial_pose = pose_from_grpc(initial_state_grpc.pose)  # 从 gRPC 解析初始位姿
        # 以初始位姿构建历史轨迹
        self._trajectory = Trajectory.from_poses(
            timestamps=np.array([initial_state_grpc.timestamp_us], dtype=np.uint64),
            poses=[initial_pose],
        )

        # 根据初始状态创建车辆动力学模型
        self._vehicle_model = VehicleModel(
            initial_velocity=np.array(
                [
                    initial_state_grpc.state.linear_velocity.x,
                    initial_state_grpc.state.linear_velocity.y,
                ]
            ),
            initial_yaw_rate=initial_state_grpc.state.angular_velocity.z,
        )
        self._controller = controller  # MPC 控制器实例

        self._log_file_handle = open(log_file, "w", encoding="utf-8")  # 打开日志文件
        self._log_header()  # 写入 CSV 表头

        # 初始化在步进过程中会被赋值的属性
        self._first_reference_pose_rig: Pose = Pose.identity()  # 参考轨迹起始位姿（rig 坐标系）
        self.control_input: np.ndarray = np.array([0.0, 0.0])  # 当前控制输入 [转向角, 纵向加速度]
        self._solve_time_ms: float = 0.0  # MPC 求解耗时（毫秒）
        self._last_mpc_time_us: int | None = None  # 上一次执行 MPC 的时间戳（微秒）

    def _dynamic_state_to_cg_velocity(
        self, dynamic_state: common_pb2.DynamicState
    ) -> np.ndarray:
        """将 rig 坐标系速度转换为质心（CG）坐标系速度。

        参数：
            dynamic_state: 包含线速度和角速度的动态状态消息

        返回：
            质心坐标系下的速度向量 [vx_cg, vy_cg]（单位：m/s）
        """
        return np.array(
            [
                dynamic_state.linear_velocity.x,  # 纵向速度在 rig 和 CG 中相同
                # 横向速度需补偿 rig 到 CG 偏移引起的附加速度分量：v_y_cg = v_y_rig + omega * l
                dynamic_state.linear_velocity.y
                + self._vehicle_model.parameters.l_rig_to_cg
                * dynamic_state.angular_velocity.z,
            ]
        )

    def run_controller_and_vehicle_model(
        self, request: controller_pb2.RunControllerAndVehicleModelRequest
    ) -> controller_pb2.RunControllerAndVehicleModelResponse:
        """对给定请求运行控制器与车辆模型。

        参数：
            request: 包含当前状态、规划轨迹和目标时刻的请求消息

        返回：
            包含局部坐标系下当前位姿与动态状态的响应消息
        """
        logging.debug(
            "run_controller_and_vehicle_model: %s: %s -> %s",
            request.session_uuid,
            request.state.timestamp_us,
            request.future_time_us,
        )

        # ---- 输入合法性校验 ----
        if request.state.timestamp_us != self._timestamp_us:
            raise ValueError(
                f"Timestamp mismatch: expected {self._timestamp_us}, "
                f"got {request.state.timestamp_us}"
            )
        if len(request.planned_trajectory_in_rig.poses) == 0:
            raise ValueError("Planned trajectory is empty")
        if request.future_time_us <= request.state.timestamp_us:
            raise ValueError(
                f"future_time_us ({request.future_time_us}) must be greater than "
                f"current timestamp ({request.state.timestamp_us})"
            )
        if request.pose_reporting_interval_us < 0:
            raise ValueError(
                f"pose_reporting_interval_us must be non-negative, got "
                f"{request.pose_reporting_interval_us}"
            )

        # 用经地面约束修正后的位姿更新当前时刻的轨迹点
        if request.state.timestamp_us != self._trajectory.timestamps_us[-1]:
            raise ValueError(
                f"Timestamp mismatch: expected {self._trajectory.timestamps_us[-1]}, "
                f"got {request.state.timestamp_us}"
            )
        logging.debug(
            "overriding pose at timestamp %s with %s",
            request.state.timestamp_us,
            request.state.pose,
        )
        corrected_pose = pose_from_grpc(request.state.pose)  # 解析修正后的位姿
        self._trajectory.set_pose(-1, corrected_pose)  # 覆盖轨迹最后一个点

        # 存储参考轨迹（rig 坐标系下的规划轨迹）
        self._reference_trajectory = trajectory_from_grpc(
            request.planned_trajectory_in_rig
        )

        # ---- 初始化 MPC 执行 ----
        # 若需要强制同步动态状态，则将车辆模型速度重置为请求中的值
        if request.coerce_dynamic_state:
            velocity_cg = self._dynamic_state_to_cg_velocity(request.state.state)
            self._vehicle_model.set_velocity(velocity_cg[0], velocity_cg[1])

        # 确定需要上报中间状态的时间戳集合
        if request.pose_reporting_interval_us > 0:
            reporting_timestamps = set(
                range(
                    self._timestamp_us + request.pose_reporting_interval_us,
                    request.future_time_us,
                    request.pose_reporting_interval_us,
                )
            )
        else:
            reporting_timestamps = set()  # 不需要中间上报

        # 计算 MPC 应当触发的各时刻（按控制周期 DT_MPC 均匀排列）
        start_time_us = self._timestamp_us
        dt_mpc_us = int(1e6 * self._controller.DT_MPC)  # MPC 控制周期（微秒）
        if self._last_mpc_time_us is not None:
            first_mpc_time = self._last_mpc_time_us + dt_mpc_us  # 从上次 MPC 时刻往后推一个周期
        else:
            first_mpc_time = start_time_us  # 首次运行时从当前时刻开始
        mpc_run_times = set(range(first_mpc_time, request.future_time_us, dt_mpc_us))

        # 构造所有需要步进到的时间戳的有序列表：
        # 包含 MPC 触发时刻（排除当前已在的起始时刻）、上报时刻和终止时刻
        step_targets = sorted(
            (mpc_run_times - {start_time_us})
            | reporting_timestamps
            | {request.future_time_us}
        )

        # 逐步推进仿真。当步进前的时间戳落在 MPC 触发时刻时，运行控制器。
        reported_states: list[
            controller_pb2.RunControllerAndVehicleModelResponse.PropagatedState
        ] = []
        for target_ts in step_targets:
            pre_step_time = self._timestamp_us
            run_ctrl = pre_step_time in mpc_run_times  # 判断当前时刻是否需要运行 MPC
            self._step(
                target_ts - pre_step_time,  # 本次步进的时间增量（微秒）
                run_controller=run_ctrl,
            )

            # 在上报时刻和最终时刻记录车辆状态
            if target_ts in reporting_timestamps or target_ts == request.future_time_us:
                pose_grpc = pose_to_grpc(self._trajectory.last_pose)  # 当前位姿转 gRPC 格式
                dyn_state = self._build_dynamic_state_in_rig_frame()  # 构建 rig 坐标系动态状态
                reported_states.append(
                    controller_pb2.RunControllerAndVehicleModelResponse.PropagatedState(
                        timestamp_us=self._timestamp_us,
                        pose_local_to_rig=pose_grpc,
                        pose_local_to_rig_estimated=pose_grpc,
                        dynamic_state=dyn_state,
                        dynamic_state_estimated=dyn_state,
                    )
                )

        return controller_pb2.RunControllerAndVehicleModelResponse(
            states=reported_states,
        )

    def _build_dynamic_state_in_rig_frame(self) -> common_pb2.DynamicState:
        """构建 rig 坐标系下的动态状态消息，将速度与加速度从质心（CG）坐标系转换到 rig 坐标系。

        rig 坐标系原点沿 x 轴方向偏移质心 l_rig_to_cg 距离。
        坐标系转换公式为：
        - 速度：v_rig = v_cg + omega × r_cg_to_rig
        - 加速度：a_rig = a_cg + alpha × r_cg_to_rig + omega × (omega × r_cg_to_rig)

        其中 r_cg_to_rig = [-l_rig_to_cg, 0, 0]（质心在 rig 原点前方）。

        返回：
            包含 rig 坐标系下线速度、角速度、线加速度、角加速度的 DynamicState 消息
        """
        l_rig_to_cg = self._vehicle_model.parameters.l_rig_to_cg  # rig 原点到质心的距离（m）
        state = self._vehicle_model.state
        accels = self._vehicle_model.accelerations

        # 提取质心坐标系下的运动量
        v_cg_x = state[3]   # 质心纵向速度（m/s）
        v_cg_y = state[4]   # 质心横向速度（m/s）
        yaw_rate = state[5]  # 横摆角速度（rad/s）

        a_cg_x = accels[0]    # 质心纵向加速度（m/s²，等于 state[7]）
        a_cg_y = accels[1]    # 质心横向加速度（m/s²）
        d_yaw_rate = accels[2]  # 横摆角加速度（rad/s²）

        # 将速度从质心坐标系转换到 rig 坐标系：
        # v_rig = v_cg + omega × r_cg_to_rig
        # omega × [-l, 0, 0] = [0, 0, yaw_rate] × [-l, 0, 0] = [0, -yaw_rate * l, 0]
        v_rig_x = v_cg_x                          # 纵向速度不变
        v_rig_y = v_cg_y - yaw_rate * l_rig_to_cg  # 横向速度减去旋转补偿项

        # 将加速度从质心坐标系转换到 rig 坐标系：
        # a_rig = a_cg + alpha × r_cg_to_rig + omega × (omega × r_cg_to_rig)
        # alpha × [-l, 0, 0] = [0, 0, d_yaw] × [-l, 0, 0] = [0, -d_yaw * l, 0]
        # omega × (omega × r) = omega × [0, -yaw_rate * l, 0]
        #                     = [0, 0, yaw_rate] × [0, -yaw_rate * l, 0]
        #                     = [yaw_rate² * l, 0, 0]（向心加速度项）
        a_rig_x = a_cg_x + yaw_rate * yaw_rate * l_rig_to_cg  # 纵向加速度加上向心加速度补偿
        a_rig_y = a_cg_y - d_yaw_rate * l_rig_to_cg            # 横向加速度减去切向加速度补偿

        return common_pb2.DynamicState(
            linear_velocity=common_pb2.Vec3(x=v_rig_x, y=v_rig_y, z=0.0),
            angular_velocity=common_pb2.Vec3(x=0.0, y=0.0, z=yaw_rate),
            linear_acceleration=common_pb2.Vec3(x=a_rig_x, y=a_rig_y, z=0.0),
            angular_acceleration=common_pb2.Vec3(x=0.0, y=0.0, z=d_yaw_rate),
        )

    def _step(self, dt_us: int, run_controller: bool = True) -> None:
        """执行一次仿真步进。

        参数：
            dt_us: 步进时间长度（微秒）
            run_controller: 若为 True，则在传播前运行 MPC 控制器更新 control_input；
                            若为 False，则沿用当前已有的 control_input 进行传播
        """
        # 重置积分得到的位置状态（x, y, psi）到原点
        # 这相当于以当前时刻 rig 坐标系为基准，以便后续计算出本步的相对位姿增量
        self._vehicle_model.reset_origin()

        if run_controller:
            # 将参考轨迹变换到当前 rig 坐标系下
            ref_in_rig = self._get_reference_in_rig_frame()
            if ref_in_rig is None:
                raise ValueError(
                    "Cannot step controller: no reference trajectory set. "
                )

            # 构造控制器输入数据结构
            ctrl_input = ControllerInput(
                state=self._vehicle_model.state.copy(),  # 当前车辆状态的副本
                reference_trajectory=ref_in_rig,           # rig 坐标系下的参考轨迹
                timestamp_us=self._timestamp_us,            # 当前时间戳
            )

            # 调用 MPC 控制器求解最优控制量
            ctrl_output = self._controller.compute_control(ctrl_input)
            self.control_input = ctrl_output.control         # 更新控制输入
            self._last_mpc_time_us = self._timestamp_us      # 记录本次 MPC 触发时刻

            # 缓存求解信息，用于日志记录
            self._solve_time_ms = ctrl_output.solve_time_ms
            if ref_in_rig is not None and len(ref_in_rig) > 0:
                self._first_reference_pose_rig = ref_in_rig.get_pose(0)  # 记录参考轨迹起点位姿

        # 推进车辆模型并获取相对位姿增量（从步进前 rig 到步进后 rig 的变换）
        pose_rig_t0_to_rig_t1 = self._vehicle_model.advance(
            self.control_input, dt_us * 1e-6  # 将微秒转换为秒
        )
        self._timestamp_us += dt_us  # 更新当前仿真时间戳

        # 用相对位姿增量更新全局轨迹历史
        logging.debug(
            "pose_rig_t0_to_rig_t1: %s, %s",
            pose_rig_t0_to_rig_t1.vec3,
            pose_rig_t0_to_rig_t1.quat,
        )
        self._trajectory.update_relative(self._timestamp_us, pose_rig_t0_to_rig_t1)
        logging.debug(
            "current pose local to rig: %s, %s",
            self._trajectory.last_pose.vec3,
            self._trajectory.last_pose.quat,
        )

        self._log()  # 将当前步状态写入 CSV 日志

    def _get_reference_in_rig_frame(self) -> Trajectory | None:
        """将参考轨迹变换到当前 rig 坐标系下。

        返回：
            变换到当前 rig 坐标系下的参考轨迹，若参考轨迹为空则返回 None
        """
        if self._reference_trajectory is None:
            return None

        # 计算从局部坐标系到当前 rig 坐标系的变换关系
        # 先插值得到参考轨迹起始时刻对应的 local→rig 位姿
        pose_local_to_rig_at_ref_start = self._trajectory.interpolate_pose(
            self._reference_trajectory.timestamps_us[0]
        )
        pose_local_to_rig_now = self._trajectory.last_pose  # 当前时刻的 local→rig 位姿
        # 计算从当前 rig 到参考轨迹起始时刻 rig 的变换（用于对齐参考轨迹坐标系）
        pose_rig_now_to_rig_at_traj_time = (
            pose_local_to_rig_now.inverse() @ pose_local_to_rig_at_ref_start
        )

        # 将参考轨迹中每个位姿依次变换到当前 rig 坐标系
        transformed_poses = []
        for i in range(len(self._reference_trajectory)):
            pose = self._reference_trajectory.get_pose(i)
            transformed_poses.append(pose_rig_now_to_rig_at_traj_time @ pose)

        return Trajectory.from_poses(
            timestamps=self._reference_trajectory.timestamps_us.copy(),
            poses=transformed_poses,
        )

    def _log_header(self) -> None:
        """向 CSV 日志文件写入列标题行。"""
        self._log_file_handle.write("timestamp_us,")
        self._log_file_handle.write("x,y,z,")
        self._log_file_handle.write("qx,qy,qz,qw,")
        self._log_file_handle.write("vx,vy,wz,")
        self._log_file_handle.write("u_steering_angle,")
        self._log_file_handle.write("u_longitudinal_actuation,")
        self._log_file_handle.write("ref_traj_0_x,ref_traj_0_y,")
        self._log_file_handle.write("front_steering_angle,")
        self._log_file_handle.write("acceleration,")
        self._log_file_handle.write("x_ref_0,y_ref_0,")
        self._log_file_handle.write("yaw_ref_0\n")

    def _log(self) -> None:
        """向 CSV 日志文件写入当前仿真步的状态数据行。"""
        self._log_file_handle.write(f"{self._timestamp_us},")
        for i in range(3):  # 写入位置 x, y, z
            self._log_file_handle.write(f"{self._trajectory.last_pose.vec3[i]},")
        for i in range(4):  # 写入姿态四元数 qx, qy, qz, qw
            self._log_file_handle.write(f"{self._trajectory.last_pose.quat[i]},")
        for i in range(3):  # 写入速度 vx, vy 和角速度 wz（来自 state[3:6]）
            self._log_file_handle.write(f"{self._vehicle_model.state[i + 3]},")
        for i in range(2):  # 写入控制输入：转向角指令和纵向驱动指令
            self._log_file_handle.write(f"{self.control_input[i]},")
        if self._reference_trajectory is not None:
            first_pos = self._reference_trajectory.positions[0]
            for i in range(2):  # 写入参考轨迹第一个点的 x, y 坐标
                self._log_file_handle.write(f"{first_pos[i]},")
        else:
            self._log_file_handle.write("0.0,0.0,")  # 无参考轨迹时填充零值
        self._log_file_handle.write(f"{self._vehicle_model.front_steering_angle},")  # 前轮转向角
        self._log_file_handle.write(f"{self._vehicle_model.state[7]},")  # 纵向加速度状态
        for i in range(2):  # 写入 rig 坐标系下参考轨迹起点的 x, y 坐标
            self._log_file_handle.write(f"{self._first_reference_pose_rig.vec3[i]},")
        self._log_file_handle.write(f"{self._first_reference_pose_rig.yaw()}\n")  # 参考轨迹起点的航向角


def create_system(
    log_file: str,
    initial_state: common_pb2.StateAtTime,
    mpc_implementation: MPCImplementation = MPCImplementation.LINEAR,
) -> System:
    """创建指定 MPC 实现类型的仿真系统实例（工厂函数）。

    这是一个便捷工厂函数，负责创建合适的控制器并将其传入 System 构造函数。

    参数：
        log_file: CSV 日志文件路径
        initial_state: 来自 gRPC 的初始车辆状态
        mpc_implementation: MPC 实现类型，可选
            MPCImplementation.LINEAR（默认，线性MPC）或
            MPCImplementation.NONLINEAR（非线性MPC）

    返回：
        配置了指定控制器的 System 实例

    示例：
        system = create_system("log.csv", initial_state, MPCImplementation.LINEAR)
    """
    # 先创建临时车辆模型以获取车辆参数，用于初始化控制器
    vehicle_model = VehicleModel(
        initial_velocity=np.array(
            [
                initial_state.state.linear_velocity.x,
                initial_state.state.linear_velocity.y,
            ]
        ),
        initial_yaw_rate=initial_state.state.angular_velocity.z,
    )

    # 根据指定的 MPC 实现类型创建控制器，并传入车辆参数
    controller = mpc_controllers.create(
        mpc_implementation, vehicle_params=vehicle_model.parameters
    )

    return System(
        log_file=log_file,
        initial_state_grpc=initial_state,
        controller=controller,
    )
