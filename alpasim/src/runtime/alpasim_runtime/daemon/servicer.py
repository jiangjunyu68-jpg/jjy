# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

from collections.abc import Callable

from alpasim_grpc.v0 import common_pb2, runtime_pb2, runtime_pb2_grpc
from alpasim_runtime.daemon.engine import DaemonEngine, InvalidRequestError
from alpasim_runtime.daemon.scheduler import DaemonUnavailableError

import grpc


class RuntimeDaemonServicer(runtime_pb2_grpc.RuntimeServiceServicer):
    """gRPC servicer that maps RPC methods to DaemonEngine operations.

    Maps domain exceptions to appropriate gRPC status codes:
    ``InvalidRequestError`` (including ``UnknownSceneError``) -> ``INVALID_ARGUMENT``,
    ``DaemonUnavailableError`` -> ``UNAVAILABLE``.
    """

    def __init__(
        self,
        engine: DaemonEngine,
        on_shutdown_requested: Callable[[], None] | None = None,
    ):
        """
        功能: 保存 daemon engine 和关闭回调，作为 runtime daemon gRPC 服务对外暴露 RPC 的入口对象。
        
        输入:
            engine: 为 RPC 请求提供后端能力的 daemon 引擎实例，负责实际的任务执行与状态管理。
            on_shutdown_requested: 收到关闭 RPC 后触发的回调，可用于停止 server 或通知上层进程退出。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self._engine = engine
        self._on_shutdown_requested = on_shutdown_requested

    async def simulate(
        self,
        request: runtime_pb2.SimulationRequest,
        context: grpc.aio.ServicerContext,
    ) -> runtime_pb2.SimulationReturn:
        """
        功能: 接收 daemon 模式下的仿真请求，转交 `DaemonEngine` 执行并把 rollout 结果封装成 gRPC 响应。
        
        输入:
            request: 类型为 `runtime_pb2.SimulationRequest` 的输入参数。
            context: 类型为 `grpc.aio.ServicerContext` 的输入参数。
        输出:
            返回类型为 `runtime_pb2.SimulationReturn` 的处理结果。
        """
        try:
            return await self._engine.simulate(request)
        except InvalidRequestError as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except DaemonUnavailableError as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))

        raise RuntimeError("context.abort did not terminate request")

    async def shut_down(
        self,
        request: common_pb2.Empty,
        context: grpc.aio.ServicerContext,
    ) -> common_pb2.Empty:
        """
        功能: 响应关闭请求并触发优雅停机流程，释放当前服务占用的运行资源。
        
        输入:
            request: 类型为 `common_pb2.Empty` 的输入参数。
            context: 类型为 `grpc.aio.ServicerContext` 的输入参数。
        输出:
            返回类型为 `common_pb2.Empty` 的处理结果。
        """
        if self._on_shutdown_requested is not None:
            self._on_shutdown_requested()
        return common_pb2.Empty()
