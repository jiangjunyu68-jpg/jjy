# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
This file implements a gRPC server for the alpasim controller service: a service
that provides a vehicle model and controller simulation environment.
"""

import argparse
import importlib.metadata
import logging
from concurrent import futures
from threading import Lock

from alpasim_controller.mpc_controller import MPCImplementation
from alpasim_controller.system_manager import SystemManager
from alpasim_grpc import API_VERSION_MESSAGE
from alpasim_grpc.v0 import common_pb2, controller_pb2, controller_pb2_grpc

import grpc

logger = logging.getLogger(__name__)


def construct_version() -> common_pb2.VersionId:
    """
    功能: 读取 controller 包版本与 API 版本，构造服务对外返回的版本信息对象。
    
    输入:
        无。
    输出:
        返回类型为 `common_pb2.VersionId` 的处理结果。
    """
    response = common_pb2.VersionId(
        version_id=importlib.metadata.version("alpasim_controller"),
        grpc_api_version=API_VERSION_MESSAGE,
        git_hash="n/a",
    )
    return response


class VDCSimService(controller_pb2_grpc.VDCServiceServicer):
    """
    VDCSimService (Vehicle Dynamics and Control) is a gRPC service that interacts with
    a SystemManager backend.
    """

    def __init__(
        self, server: grpc.Server, log_dir: str, mpc_implementation: str | None = None
    ):
        """
        功能: 保存 gRPC server、`SystemManager` 和线程锁，作为 controller 服务处理会话与请求的入口对象。
        
        输入:
            server: 当前 controller 进程对外提供 RPC 的 gRPC server 实例，后续关闭流程会直接操作它。
            log_dir: 日志与生成文件的输出目录。 类型为 `str`。
            mpc_implementation: 指定要实例化的 MPC 后端实现；为空时使用默认实现。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        logger.info(f"VDCServicer initialized logging to: {log_dir}")
        self._server = server
        self._backend = SystemManager(log_dir, mpc_implementation=mpc_implementation)
        self._lock = Lock()

    def get_version(self, request: common_pb2.Empty, context: grpc.ServicerContext):
        """
        功能: 读取 `version` 相关数据，供后续逻辑继续使用。
        
        输入:
            request: 当前 gRPC 请求对象，承载本次调用所需的输入数据。 类型为 `common_pb2.Empty`。
            context: 当前 RPC 调用上下文，可用于终止请求、附加回调或读取调用元信息。 类型为 `grpc.ServicerContext`。
        输出:
            返回调用 `construct_version` 得到的结果。
        """
        return construct_version()

    def start_session(
        self, request: common_pb2.SessionRequestStatus, context: grpc.ServicerContext
    ):
        """
        功能: 为新的 `session_uuid` 在后端创建 controller 会话，初始化对应的系统状态，并向调用方返回空的会话状态确认消息。
        
        输入:
            request: 当前 gRPC 请求对象，承载本次调用所需的输入数据。 类型为 `common_pb2.SessionRequestStatus`。
            context: 当前 RPC 调用上下文，可用于终止请求、附加回调或读取调用元信息。 类型为 `grpc.ServicerContext`。
        输出:
            返回空的 `SessionRequestStatus` 响应，表示会话创建请求已被受理。
        """
        logger.info(f"start_session for session_uuid: {request.session_uuid}")
        with self._lock:
            self._backend.start_session(request.session_uuid)
        return common_pb2.SessionRequestStatus()

    def close_session(
        self,
        request: controller_pb2.VDCSessionCloseRequest,
        context: grpc.ServicerContext,
    ):
        """
        功能: 根据请求中的 `session_uuid` 关闭后端 controller 会话并释放关联资源，然后返回空响应确认关闭完成。
        
        输入:
            request: 当前 gRPC 请求对象，承载本次调用所需的输入数据。 类型为 `controller_pb2.VDCSessionCloseRequest`。
            context: 当前 RPC 调用上下文，可用于终止请求、附加回调或读取调用元信息。 类型为 `grpc.ServicerContext`。
        输出:
            返回空响应，表示该请求已经处理完成。
        """
        logger.info(f"close_session for session_uuid: {request.session_uuid}")
        with self._lock:
            self._backend.close_session(request)
        return common_pb2.Empty()

    def run_controller_and_vehicle(
        self,
        request: controller_pb2.RunControllerAndVehicleModelRequest,
        context: grpc.ServicerContext,
    ):
        """
        功能: 作为 controller 服务的 gRPC 入口，在串行锁保护下把本次控制请求转交给后端执行器，并将控制量与车辆模型计算结果原样回传给调用方。
        
        输入:
            request: 当前 gRPC 请求对象，承载本次调用所需的输入数据。 类型为 `controller_pb2.RunControllerAndVehicleModelRequest`。
            context: 当前 RPC 调用上下文，可用于终止请求、附加回调或读取调用元信息。 类型为 `grpc.ServicerContext`。
        输出:
            返回 controller 后端生成的响应消息，包含本时间步的控制输出和车辆状态更新结果。
        """
        logger.debug(
            f"run_controller_and_vehicle called for session_uuid: {request.session_uuid}"
        )
        with self._lock:
            response = self._backend.run_controller_and_vehicle_model(request)
        return response

    def shut_down(self, request: common_pb2.Empty, context: grpc.ServicerContext):
        """
        功能: 接收外部关闭请求，登记 server 停止回调并立即返回空响应，让调用方无需等待进程真正退出。
        
        输入:
            request: 当前 gRPC 请求对象，承载本次调用所需的输入数据。 类型为 `common_pb2.Empty`。
            context: 当前 RPC 调用上下文，可用于终止请求、附加回调或读取调用元信息。 类型为 `grpc.ServicerContext`。
        输出:
            返回空响应，表示该请求已经处理完成。
        """
        logger.info("shut_down")
        context.add_callback(self._shut_down)
        return common_pb2.Empty()

    def _shut_down(self) -> None:
        """
        功能: 触发 controller gRPC server 的实际停止动作，完成服务退出阶段的资源释放。
        
        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self._server.stop(0)


def serve(host, port: int, log_dir: str, mpc_implementation: str | None = None):
    """
    功能: 创建并启动 controller gRPC 服务，绑定监听地址后持续对外提供车辆控制能力。
    
    输入:
        host: 服务监听地址或主机名。
        port: 服务监听端口。 类型为 `int`。
        log_dir: 日志与生成文件的输出目录。 类型为 `str`。
        mpc_implementation: 可选的 MPC 实现名称，用于选择线性或非线性控制后端。 类型为 `str | None`。
    输出:
        无显式返回值，结果通过状态更新、副作用或日志体现。
    """
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    controller_pb2_grpc.add_VDCServiceServicer_to_server(
        VDCSimService(server, log_dir, mpc_implementation=mpc_implementation), server
    )
    address = f"{host}:{port}"
    logger.info(f"Starting server on {address}")
    server.add_insecure_port(address)
    server.start()
    logger.info("Server started")
    server.wait_for_termination()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, help="Port to listen on", default=50051)
    parser.add_argument("--log_dir", type=str, default=".")
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR)",
    )
    parser.add_argument(
        "--mpc-implementation",
        type=MPCImplementation,
        choices=list(MPCImplementation),
        default=MPCImplementation.LINEAR,
        help="MPC implementation: linear (OSQP, default) or nonlinear (CasADi)",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s.%(msecs)03d %(levelname)s:\t%(message)s",
        datefmt="%H:%M:%S",
    )

    serve(args.host, args.port, args.log_dir, args.mpc_implementation)
