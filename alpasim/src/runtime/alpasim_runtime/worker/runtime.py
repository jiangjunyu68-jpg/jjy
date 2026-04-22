# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable, Coroutine
from multiprocessing import Process, Queue
from queue import Empty as QueueEmpty
from typing import Any

from alpasim_grpc.v0.logging_pb2 import RolloutMetadata
from alpasim_runtime.config import SimulatorConfig
from alpasim_runtime.telemetry.rpc_wrapper import init_shared_rpc_tracking
from alpasim_runtime.worker.ipc import (
    SHUTDOWN_SENTINEL,
    AssignedRolloutJob,
    JobResult,
    WorkerArgs,
)
from alpasim_runtime.worker.main import worker_async_main, worker_main

from eval.schema import EvalConfig

logger = logging.getLogger(__name__)

_RESULT_POLL_TIMEOUT_S = 30.0


class WorkerRuntime:
    """管理 worker 的生命周期，兼容内联模式（W=1）和子进程模式（W>1）。"""

    def __init__(
        self,
        *,
        job_queue: Queue,
        result_queue: Queue,
        worker_args: list[WorkerArgs],
        inline_main: Callable[[], Coroutine[Any, Any, None]] | None = None,
    ) -> None:
        """
        功能: 创建 worker 运行时的输入输出队列、inline 执行入口和子进程列表，供 runtime 并行执行 rollout。
        
        输入:
            job_queue: 主进程投递 rollout 任务的输入队列，worker 会持续从中取任务执行。
            result_queue: worker 回传执行结果、状态和异常信息的输出队列。
            worker_args: 每个 worker 进程的启动参数列表，决定进程数量和各自绑定的服务资源。
            inline_main: 可选的内联执行入口；存在时可在当前进程直接跑 worker 主循环，便于调试。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self._job_queue = job_queue
        self._result_queue = result_queue
        self._inline_main = inline_main
        self._workers: list[Process] = []
        self._inline_task: asyncio.Task[None] | None = None

        if inline_main is not None:
            self._inline_task = asyncio.create_task(inline_main())
        else:
            for args in worker_args:
                proc = Process(target=worker_main, args=(args,))
                proc.start()
                self._workers.append(proc)

    def submit_assigned_job(self, job: AssignedRolloutJob) -> None:
        """
        功能: 把已分配端点的任务压入 worker 输入队列，交给子进程消费执行。
        
        输入:
            job: 类型为 `AssignedRolloutJob` 的输入参数。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self._job_queue.put(job)

    def _poll_result_sync(self) -> JobResult | None:
        """
        功能: 以同步方式从 worker 输出队列取回任务结果，供异步包装层复用。
        
        输入:
            无。
        输出:
            返回类型为 `JobResult | None` 的处理结果。
        """
        try:
            return self._result_queue.get(timeout=_RESULT_POLL_TIMEOUT_S)
        except QueueEmpty:
            return None

    async def poll_result(self) -> JobResult | None:
        """
        功能: 在事件循环中异步等待 worker 输出队列，返回下一个完成的 rollout 结果。
        
        输入:
            无。
        输出:
            返回类型为 `JobResult | None` 的处理结果。
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._poll_result_sync)

    async def stop(self) -> None:
        """通过投递关闭哨兵，平滑关闭所有 worker。"""
        if self._inline_main is not None:
            await self._stop_inline()
        else:
            await self._stop_subprocess()

    async def _stop_inline(self) -> None:
        """
        功能: 向内联 worker 主循环投递关闭哨兵并等待任务退出，确保调试模式下的 worker 能平滑停止。
        
        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        if self._inline_task is None:
            return
        self._job_queue.put(SHUTDOWN_SENTINEL)
        await self._inline_task
        self._inline_task = None

    async def _stop_subprocess(self) -> None:
        """
        功能: 停止所有子进程 worker，等待其退出并清理进程列表，完成多进程运行时的关闭流程。
        
        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        if not self._workers:
            return

        for _ in self._workers:
            self._job_queue.put(SHUTDOWN_SENTINEL)

        for worker_idx, proc in enumerate(self._workers):
            proc.join(timeout=30)
            if proc.is_alive():
                logger.warning(
                    "Worker %d did not exit gracefully, terminating", worker_idx
                )
                proc.terminate()
                proc.join(timeout=5)
            elif proc.exitcode != 0:
                logger.error("Worker %d exited with code %s", worker_idx, proc.exitcode)
        self._workers.clear()

    def check_for_crashes(self) -> None:
        """若某个 worker 异常退出，则抛出 `RuntimeError`。

        同时检查子进程 worker（W>1）和内联异步任务（W=1）。
        """
        if self._inline_task is not None and self._inline_task.done():
            if self._inline_task.cancelled():
                raise RuntimeError("Inline worker task was cancelled unexpectedly.")
            exc = self._inline_task.exception()
            if exc is not None:
                raise RuntimeError("Inline worker crashed while dispatching.") from exc

        dead_workers = [
            (idx, proc)
            for idx, proc in enumerate(self._workers)
            if not proc.is_alive() and proc.exitcode != 0
        ]
        if not dead_workers:
            return

        for worker_idx, proc in dead_workers:
            logger.error("Worker %d died with exit code %s", worker_idx, proc.exitcode)
        raise RuntimeError(f"{len(dead_workers)} worker(s) crashed while dispatching.")


def start_worker_runtime(
    config: SimulatorConfig,
    *,
    user_config_path: str,
    num_consumers: int,
    log_dir: str,
    eval_config: EvalConfig,
    version_ids: RolloutMetadata.VersionIds,
) -> WorkerRuntime:
    """根据给定配置创建并启动 `WorkerRuntime`。

    当 ``nr_workers=1`` 时，会以内联异步任务形式在当前进程中运行。
    当 ``nr_workers>1`` 时，会启动带共享 RPC 追踪的子进程 worker。
    """
    nr_workers = config.user.nr_workers
    job_queue: Queue = Queue()
    result_queue: Queue = Queue()

    if nr_workers == 1:
        args = WorkerArgs(
            worker_id=0,
            num_workers=1,
            job_queue=job_queue,
            result_queue=result_queue,
            num_consumers=num_consumers,
            user_config_path=user_config_path,
            log_dir=log_dir,
            eval_config=eval_config,
            version_ids=version_ids,
            parent_pid=None,
        )
        runtime = WorkerRuntime(
            job_queue=job_queue,
            result_queue=result_queue,
            worker_args=[args],
            inline_main=lambda: worker_async_main(args),
        )
    else:
        parent_pid = os.getpid()
        shared_rpc_tracking = init_shared_rpc_tracking()
        all_args = [
            WorkerArgs(
                worker_id=worker_id,
                num_workers=nr_workers,
                job_queue=job_queue,
                result_queue=result_queue,
                num_consumers=num_consumers,
                user_config_path=user_config_path,
                log_dir=log_dir,
                eval_config=eval_config,
                version_ids=version_ids,
                parent_pid=parent_pid,
                shared_rpc_tracking=shared_rpc_tracking,
            )
            for worker_id in range(nr_workers)
        ]
        runtime = WorkerRuntime(
            job_queue=job_queue,
            result_queue=result_queue,
            worker_args=all_args,
        )

    return runtime
