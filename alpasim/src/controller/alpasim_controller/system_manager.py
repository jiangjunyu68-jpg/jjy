# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""`SystemManager`，负责管理多个包含车辆动力学与控制器的系统实例。"""

import logging

from alpasim_controller.mpc_controller import MPCImplementation
from alpasim_controller.system import System, create_system
from alpasim_grpc.v0 import common_pb2, controller_pb2


class SystemManager:
    """管理多个车辆动力学与控制系统。

    参数:
        log_dir: controller 日志文件目录。
        mpc_implementation: 使用的 MPC 实现（默认是 `LINEAR`）。
    """

    def __init__(
        self, log_dir: str, mpc_implementation: MPCImplementation | None = None
    ):
        """
        功能: 初始化 controller 会话管理器，维护 `session_uuid` 到 `System` 实例的映射，并记录日志目录与 MPC 实现选择。
        
        输入:
            log_dir: 日志与生成文件的输出目录。 类型为 `str`。
            mpc_implementation: 要传给各会话系统实例的 MPC 实现类型，用于控制车辆动力学求解器和控制器选型。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self._log_dir = log_dir
        # 已注册的 session（session_uuid -> System；未初始化前为 None）
        self._sessions: dict[str, System | None] = {}
        self._mpc_implementation = mpc_implementation or MPCImplementation.LINEAR

        logging.info(f"SystemManager using {self._mpc_implementation} MPC")

    def start_session(self, session_uuid: str) -> None:
        """注册新的 session。

        实际的 `System` 会在首次调用 `run_controller_and_vehicle` 时延迟创建，
        因为那次调用才会提供初始化所需的初始状态。
        """
        if session_uuid in self._sessions:
            raise KeyError(f"Session {session_uuid} already exists")
        logging.info(f"Registering session: {session_uuid}")
        self._sessions[session_uuid] = None  # 首次运行前先放一个占位值

    def close_session(
        self, request: controller_pb2.VDCSessionCloseRequest
    ) -> common_pb2.Empty:
        """关闭指定 session，并移除对应的 `System`。"""
        session_uuid = request.session_uuid
        if session_uuid not in self._sessions:
            raise KeyError(f"Session {session_uuid} does not exist")

        system = self._sessions[session_uuid]
        if system is not None:
            logging.info(f"Closing session: {session_uuid}")
        else:
            logging.warning(
                f"Closing session: {session_uuid} (was registered but never used)"
            )
        del self._sessions[session_uuid]
        return common_pb2.Empty()

    def _create_system(
        self, session_uuid: str, state: common_pb2.StateAtTime
    ) -> System:
        """为指定 session 创建新的 `System`。"""
        logging.info(
            f"Creating system for session_uuid: {session_uuid} "
            f"(mpc: {self._mpc_implementation})"
        )
        system = create_system(
            log_file=f"{self._log_dir}/alpasim_controller_{session_uuid}.csv",
            initial_state=state,
            mpc_implementation=self._mpc_implementation,
        )
        self._sessions[session_uuid] = system
        return system

    def run_controller_and_vehicle_model(
        self, request: controller_pb2.RunControllerAndVehicleModelRequest
    ) -> controller_pb2.RunControllerAndVehicleModelResponse:
        """针对一次请求执行 controller 与车辆模型计算。"""
        session_uuid = request.session_uuid
        logging.debug(
            f"run_controller_and_vehicle called for session_uuid: {session_uuid}"
        )

        if session_uuid not in self._sessions:
            raise KeyError(
                f"Session {session_uuid} does not exist. "
                "Call start_session before run_controller_and_vehicle."
            )

        system = self._sessions[session_uuid]
        if system is None:
            # 该 session 的第一次调用：现在才创建系统实例
            system = self._create_system(session_uuid, request.state)

        return system.run_controller_and_vehicle_model(request)
