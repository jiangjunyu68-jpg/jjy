# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

import asyncio
import logging
from collections import deque
from contextlib import suppress
from typing import Protocol

from alpasim_runtime.address_pool import (
    AddressPool,
    ServiceAddress,
    release_all,
    try_acquire_all,
)
from alpasim_runtime.daemon.request_store import RequestStore
from alpasim_runtime.worker.ipc import (
    AssignedRolloutJob,
    JobResult,
    PendingRolloutJob,
    ServiceEndpoints,
)

logger = logging.getLogger(__name__)


class DaemonUnavailableError(RuntimeError):
    """Raised when a request cannot be served because the daemon is shutting down."""

    pass


class WorkerRuntimeProtocol(Protocol):
    """Minimal interface the scheduler requires from a worker runtime."""

    def submit_assigned_job(self, job: AssignedRolloutJob) -> None:
        """
        功能: 向工作进程提交已经绑定端点地址的 rollout 任务。

        输入:
            job: 类型为 `AssignedRolloutJob` 的输入参数。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        ...

    async def poll_result(self) -> JobResult | None:
        """
        功能: 轮询工作进程的最新执行结果；如果当前没有结果则返回空值。

        输入:
            无。
        输出:
            返回类型为 `JobResult | None` 的处理结果。
        """
        ...

    def check_for_crashes(self) -> None:
        """
        功能: 检查工作进程是否出现崩溃或异常退出，并在必要时抛出错误。

        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        ...


class DaemonScheduler:
    """Job scheduler that manages dispatch of simulation jobs to workers.

    Maintains a global pending queue and uses a greedy acquire-all strategy:
    for each pending job, it attempts to acquire one slot from every service
    pool simultaneously.  If any pool is exhausted, dispatch pauses until a
    running job completes and releases its slots.

    Requests may optionally override specific pools (e.g. a per-request driver
    pool) via ``submit_request``.
    """

    def __init__(
        self,
        *,
        pools: dict[str, AddressPool],
        runtime: WorkerRuntimeProtocol,
    ) -> None:
        """
        功能: 初始化 daemon 调度器的地址池、请求存储和全局待调度队列，并启动后台分发循环。
        
        输入:
            pools: 按服务类型划分的地址池，调度器会从中分配可用实例给 rollout 请求。
            runtime: worker 运行时抽象，用于实际启动、停止和向 worker 分发任务。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self._pools = pools
        self._runtime = runtime
        self._request_store = RequestStore()
        self._global_pending: deque[tuple[str, PendingRolloutJob]] = deque()
        self._in_flight: dict[
            str, tuple[dict[str, AddressPool], dict[str, ServiceAddress]]
        ] = {}
        self._request_pools: dict[str, dict[str, AddressPool]] = {}
        self._accepting_requests = True
        self._dispatch_loop_task = asyncio.create_task(self._dispatch_loop())

    async def submit_request(
        self,
        request_id: str,
        jobs: list[PendingRolloutJob],
        *,
        driver_pool: AddressPool | None = None,
    ) -> None:
        """Register a new simulation request and enqueue its jobs for dispatch.

        If *driver_pool* is provided, it overrides the global driver pool for
        all jobs belonging to this request.  After enqueuing, immediately
        attempts to dispatch as many jobs as possible.

        Raises:
            DaemonUnavailableError: If the scheduler has stopped accepting requests.
        """
        if not self._accepting_requests:
            raise DaemonUnavailableError("daemon is not accepting new requests")

        if driver_pool is not None:
            self._request_pools[request_id] = {**self._pools, "driver": driver_pool}

        await self._request_store.register_request(request_id, expected_jobs=len(jobs))
        for job in jobs:
            self._global_pending.append((request_id, job))
        await self.dispatch_once()

    async def wait_request(self, request_id: str) -> list[JobResult]:
        """
        功能: 等待指定请求完成，直到收齐所有 rollout 结果或捕获失败状态。
        
        输入:
            request_id: 类型为 `str` 的输入参数。
        输出:
            返回类型为 `list[JobResult]` 的处理结果。
        """
        results = await self._request_store.wait_for_completion(request_id)
        self._request_pools.pop(request_id, None)
        return results

    async def shutdown(self, *, reason: str) -> None:
        """Stop accepting requests, fail pending jobs, and cancel the dispatch loop.

        Only queued jobs that have not yet been assigned to workers are failed
        immediately.  Jobs already in-flight are **not** drained: the dispatch
        loop is cancelled, so any results arriving after this point will not be
        recorded and their pool slots will not be released.  The caller is
        expected to stop the worker runtime shortly after, making in-flight
        result processing unnecessary.
        """
        self._accepting_requests = False

        pending_request_ids = {request_id for request_id, _ in self._global_pending}
        self._global_pending.clear()
        for request_id in pending_request_ids:
            self._request_pools.pop(request_id, None)
            self._request_store.fail_request(request_id, reason)

        self._dispatch_loop_task.cancel()
        with suppress(asyncio.CancelledError):
            await self._dispatch_loop_task

    async def dispatch_once(self) -> None:
        """Greedily dispatch as many pending jobs as possible.

        Peeks at the head of the queue, attempts to acquire all required
        service slots, and submits the job to the worker runtime.  Repeats
        until the queue is empty or no service slots are available.
        """
        while self._global_pending:
            request_id, pending_job = self._global_pending[0]  # peek
            pools = self._request_pools.get(request_id, self._pools)
            acquired = try_acquire_all(pools)
            if acquired is None:
                return

            self._global_pending.popleft()  # consume after successful acquire

            assigned = AssignedRolloutJob(
                request_id=request_id,
                job_id=pending_job.job_id,
                scene_id=pending_job.scene_id,
                rollout_spec_index=pending_job.rollout_spec_index,
                artifact_path=pending_job.artifact_path,
                endpoints=ServiceEndpoints(
                    driver=acquired["driver"],
                    sensorsim=acquired["sensorsim"],
                    physics=acquired["physics"],
                    trafficsim=acquired["trafficsim"],
                    controller=acquired["controller"],
                ),
            )
            self._runtime.submit_assigned_job(assigned)
            self._in_flight[assigned.job_id] = (pools, acquired)

    def on_result(self, result: JobResult) -> None:
        """
        功能: 处理单个 rollout 返回结果，更新请求状态并释放对应服务资源。
        
        输入:
            result: 类型为 `JobResult` 的输入参数。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        entry = self._in_flight.pop(result.job_id, None)
        if entry is None:
            raise RuntimeError(f"Unknown job_id in result queue: {result.job_id}")
        pools, acquired = entry
        release_all(pools, acquired)
        self._request_store.record_result(result)

    async def _dispatch_loop(self) -> None:
        """Background loop that processes completed jobs and re-dispatches.

        Polls the worker runtime for results, releases service slots, records
        results in the request store, and triggers another dispatch round.
        If an unexpected error occurs, all pending requests are failed.
        """
        try:
            while True:
                result = await self._runtime.poll_result()
                self._runtime.check_for_crashes()
                if result is None:
                    continue
                self.on_result(result)
                await self.dispatch_once()
        except Exception as exc:
            self._request_store.fail_all_requests(str(exc))
            logger.exception("Result pump failed")
            raise
