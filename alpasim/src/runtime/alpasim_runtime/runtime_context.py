# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

from alpasim_grpc.v0.logging_pb2 import RolloutMetadata
from alpasim_runtime.address_pool import AddressPool
from alpasim_runtime.config import (
    NetworkSimulatorConfig,
    SimulatorConfig,
    UserSimulatorConfig,
    typed_parse_config,
)
from alpasim_runtime.validation import (
    gather_versions_from_addresses,
    validate_scenarios,
)
from alpasim_utils.artifact import Artifact

from eval.schema import EvalConfig

ALL_SKIP_PER_WORKER_CONCURRENCY = 16


def create_address_pools(config: SimulatorConfig) -> dict[str, AddressPool]:
    """根据 simulator 配置为每类服务构建一个地址池。"""
    endpoints = config.user.endpoints
    network = config.network

    return {
        "driver": AddressPool(
            network.driver.addresses,
            endpoints.driver.n_concurrent_rollouts,
            skip=endpoints.driver.skip,
        ),
        "sensorsim": AddressPool(
            network.sensorsim.addresses,
            endpoints.sensorsim.n_concurrent_rollouts,
            skip=endpoints.sensorsim.skip,
        ),
        "physics": AddressPool(
            network.physics.addresses,
            endpoints.physics.n_concurrent_rollouts,
            skip=endpoints.physics.skip,
        ),
        "trafficsim": AddressPool(
            network.trafficsim.addresses,
            endpoints.trafficsim.n_concurrent_rollouts,
            skip=endpoints.trafficsim.skip,
        ),
        "controller": AddressPool(
            network.controller.addresses,
            endpoints.controller.n_concurrent_rollouts,
            skip=endpoints.controller.skip,
        ),
    }


def compute_max_in_flight(
    pools: dict[str, AddressPool],
    config: SimulatorConfig,
) -> int:
    """
    计算系统中同一时刻允许并发执行的最大作业数。

    对未跳过的服务，系统并发上限受最小 `total_capacity` 约束。
    如果所有服务都被 skip，则退化为按 worker 数量乘固定上限，
    避免调度器无限制地堆积任务。
    """
    num_workers = config.user.nr_workers
    service_caps = {name: pool.total_capacity for name, pool in pools.items()}

    for name, pool in pools.items():
        if not pool.skip and service_caps[name] == 0:
            raise ValueError(f"Service '{name}' has zero capacity")

    limiting_caps = [cap for cap in service_caps.values() if cap is not None]

    if limiting_caps:
        return min(limiting_caps)

    return max(1, num_workers * ALL_SKIP_PER_WORKER_CONCURRENCY)


def compute_num_consumers_per_worker(
    *,
    max_in_flight: int,
    nr_workers: int,
    job_count: int | None = None,
) -> int:
    """计算每个 worker 内部应启动多少个并发消费者协程。

    该函数会把有效并发上限尽量平均分摊到各个 worker，并向上取整。
    若提供 `job_count`，则会先按实际任务量裁剪并发，避免小批量任务时
    过度分配消费者协程。

    Args:
        max_in_flight: 全局允许并发执行的最大作业数。
        nr_workers: worker 进程数。
        job_count: 若提供，则用实际作业数进一步限制并发。

    Returns:
        每个 worker 需要启动的消费者协程数，最少为 1。
    """
    if nr_workers < 1:
        raise ValueError(f"nr_workers must be >= 1, got {nr_workers}")

    effective_in_flight = max_in_flight
    if job_count is not None:
        effective_in_flight = min(max_in_flight, max(1, job_count))

    return math.ceil(effective_in_flight / nr_workers)


@dataclass(frozen=True)
class RuntimeContext:
    """调度仿真作业所需运行时上下文的只读快照。

    该对象在启动阶段由 `build_runtime_context` 一次性构建完成，随后供
    调度循环、worker 初始化和结果汇总逻辑共享读取。
    """

    config: SimulatorConfig
    eval_config: EvalConfig
    version_ids: RolloutMetadata.VersionIds
    scene_id_to_artifact_path: dict[str, str]
    pools: dict[str, AddressPool]
    max_in_flight: int


def parse_simulator_config(
    user_config_path: str,
    network_config_path: str,
) -> SimulatorConfig:
    """把用户配置和网络配置 YAML 解析并合并成 `SimulatorConfig`。"""
    user_config = typed_parse_config(user_config_path, UserSimulatorConfig)
    network_config = typed_parse_config(network_config_path, NetworkSimulatorConfig)
    return SimulatorConfig(user=user_config, network=network_config)


async def build_runtime_context(
    *,
    user_config_path: str,
    network_config_path: str,
    eval_config_path: str,
    usdz_glob: str,
    validate_config_scenes: bool = True,
) -> RuntimeContext:
    """解析配置、探测服务并校验场景，构建完整的 `RuntimeContext`。

    Steps:
        1. 解析用户配置和网络配置。
        2. 探测全部服务地址并收集版本信息。
        3. 校验场景与服务兼容性（除非显式关闭）。
        4. 通过 `usdz_glob` 发现可用场景资源。
        5. 构建地址池并计算全局并发上限。

    Args:
        user_config_path: 用户 YAML 配置路径。
        network_config_path: 网络 YAML 配置路径。
        eval_config_path: 评估 YAML 配置路径。
        usdz_glob: 用于发现 USDZ artifact 的 glob 模式。
        validate_config_scenes: 为 `False` 时跳过场景兼容性检查，
            适用于 daemon 模式下由请求动态带入场景的场景。
    """
    config = parse_simulator_config(user_config_path, network_config_path)
    eval_config = typed_parse_config(eval_config_path, EvalConfig)

    version_ids = await gather_versions_from_addresses(
        config.network,
        config.user.endpoints,
        timeout_s=config.user.endpoints.startup_timeout_s,
    )
    config_for_validation = config
    if not validate_config_scenes:
        user_no_scenes = copy.deepcopy(config.user)
        user_no_scenes.scenes = []
        config_for_validation = SimulatorConfig(
            user=user_no_scenes,
            network=config.network,
        )
    await validate_scenarios(config_for_validation)

    scene_id_to_artifact_path = {
        scene_id: artifact.source
        for scene_id, artifact in Artifact.discover_from_glob(
            usdz_glob,
            smooth_trajectories=config.user.smooth_trajectories,
        ).items()
    }
    pools = create_address_pools(config)
    max_in_flight = compute_max_in_flight(pools, config)

    return RuntimeContext(
        config=config,
        eval_config=eval_config,
        version_ids=version_ids,
        scene_id_to_artifact_path=scene_id_to_artifact_path,
        pools=pools,
        max_in_flight=max_in_flight,
    )
