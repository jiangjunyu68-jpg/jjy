# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""worker 进程池通信使用的 IPC 消息类型与辅助结构。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from multiprocessing import Queue

from alpasim_grpc.v0.logging_pb2 import RolloutMetadata
from alpasim_runtime.address_pool import ServiceAddress
from alpasim_runtime.telemetry.rpc_wrapper import SharedRpcTracking

from eval.scenario_evaluator import ScenarioEvalResult
from eval.schema import EvalConfig

logger = logging.getLogger(__name__)


@dataclass
class ServiceEndpoints:
    """记录单个作业被分配到的各服务实例地址。"""

    driver: ServiceAddress
    sensorsim: ServiceAddress
    physics: ServiceAddress
    trafficsim: ServiceAddress
    controller: ServiceAddress


@dataclass
class PendingRolloutJob:
    """父进程创建、但尚未绑定具体服务地址的 rollout 作业。"""

    # 作业唯一标识，用于结果汇总和日志定位。
    job_id: str
    # 本作业对应的场景 ID。
    scene_id: str
    # 在 `SimulationRequest.rollout_specs` 中对应的 rollout 配置下标。
    rollout_spec_index: int
    # 当前场景资源的 artifact 根路径。
    artifact_path: str


@dataclass
class AssignedRolloutJob:
    """已经分配好服务端点、可以投递给 worker 的 rollout 作业。"""

    # 请求 ID，用于 daemon 模式下把结果回传给正确的调用方。
    request_id: str
    # 作业唯一标识，用于结果汇总和日志定位。
    job_id: str
    # 本作业对应的场景 ID。
    scene_id: str
    # 在 `SimulationRequest.rollout_specs` 中对应的 rollout 配置下标。
    rollout_spec_index: int
    # 当前场景资源的 artifact 根路径。
    artifact_path: str
    # 父进程调度循环为该作业选定的具体服务地址。
    endpoints: ServiceEndpoints


@dataclass
class JobResult:
    """worker 执行完成后回传给父进程的作业结果。"""

    # 请求 ID，用于把结果路由回等待中的调用方。
    request_id: str
    job_id: str
    # 在 `SimulationRequest.rollout_specs` 中对应的 rollout 配置下标。
    rollout_spec_index: int
    success: bool
    error: str | None
    error_traceback: str | None  # 完整异常栈，便于排查 worker 内部错误。
    rollout_uuid: str | None
    # runtime 内评估得到的指标结果；开启评估时由 worker 填充。
    # 其中包含 timestep_metrics、aggregated_metrics 和 metrics_df。
    # 若未启用评估或评估失败，则为 None。
    eval_result: ScenarioEvalResult | None = None


class _ShutdownSentinel:
    """表示关闭信号的专用哨兵对象，和 `None` 超时返回值区分开。"""

    pass


SHUTDOWN_SENTINEL = _ShutdownSentinel()


@dataclass
class WorkerArgs:
    """启动子进程 worker 时传入的参数集合。"""

    worker_id: int
    num_workers: int
    job_queue: Queue  # worker 从该队列读取作业或关闭哨兵。
    result_queue: Queue  # worker 通过该队列回传执行结果。
    num_consumers: int  # 当前 worker 内部并发消费作业的协程数量。
    user_config_path: (
        str  # 用户配置文件路径，包含 simulation/scenes/endpoints 等配置。
    )
    log_dir: str  # 输出根目录，包含 asl/、metrics/、txt-logs/ 等子目录。
    eval_config: EvalConfig
    # 父进程预先计算好的版本号信息，避免每个 worker 重复采集。
    version_ids: RolloutMetadata.VersionIds | None = None
    # 子进程模式下用于检测父进程是否已退出；inline 模式下为 None。
    parent_pid: int | None = None
    # 跨进程共享的 RPC 追踪对象，用于统计全局队列深度等指标。
    shared_rpc_tracking: SharedRpcTracking | None = None
