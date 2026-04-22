# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""仿真启动前的预校验逻辑。"""

import asyncio
import logging
import os
from collections import defaultdict

import alpasim_runtime
from alpasim_grpc import API_VERSION_MESSAGE
from alpasim_grpc.v0.common_pb2 import Empty, VersionId
from alpasim_grpc.v0.logging_pb2 import RolloutMetadata
from alpasim_runtime.config import (
    NetworkSimulatorConfig,
    PhysicsUpdateMode,
    SceneConfig,
    SimulatorConfig,
    UserEndpointConfig,
)
from alpasim_runtime.endpoints import get_service_endpoints

import grpc

logger = logging.getLogger(__name__)

# 服务名到 `RolloutMetadata.VersionIds` 字段名的映射。
_SERVICE_TO_VERSION_FIELD = {
    "driver": "egodriver_version",
    "sensorsim": "sensorsim_version",
    "physics": "physics_version",
    "trafficsim": "traffic_version",
    "controller": "controller_version",
}

# 对被跳过服务使用的占位版本信息，避免后续元数据字段缺失。
_SKIP_VERSION = VersionId(
    version_id="<skip>",
    git_hash="<skip>",
    grpc_api_version=API_VERSION_MESSAGE,
)


async def _probe_version_for_address(
    svc_name: str,
    stub_class: type,
    address: str,
    timeout_s: int,
) -> tuple[str, str, VersionId]:
    """探测单个服务地址并读取其版本信息。

    Returns:
        `(service_name, address, VersionId)` 三元组。
    """
    logger.info("Probing version for %s at %s...", svc_name, address)
    channel = grpc.aio.insecure_channel(address)
    try:
        stub = stub_class(channel)
        if svc_name == "trafficsim":
            metadata = await stub.get_metadata(
                Empty(), wait_for_ready=True, timeout=timeout_s
            )
            version = metadata.version_id
        else:
            version = await stub.get_version(
                Empty(), wait_for_ready=True, timeout=timeout_s
            )
        logger.info("Connected to %s at %s: %s", svc_name, address, version)
        return svc_name, address, version
    finally:
        await channel.close()


def _assert_consistent_versions(
    results: list[tuple[str, str, VersionId]],
) -> dict[str, VersionId]:
    """校验同一服务的多个地址是否返回一致的版本号。

    Args:
        results: 前面探测阶段返回的 `(service_name, address, VersionId)` 列表。

    Returns:
        每个服务对应的规范化 `VersionId` 映射。

    Raises:
        AssertionError: 同一服务的不同地址返回了不一致版本时抛出。
    """
    by_service: dict[str, list[tuple[str, VersionId]]] = defaultdict(list)
    for svc_name, address, version in results:
        by_service[svc_name].append((address, version))

    canonical: dict[str, VersionId] = {}
    for svc_name, addr_versions in by_service.items():
        identities_seen = {
            (
                version.version_id,
                version.git_hash,
                version.grpc_api_version.SerializeToString(deterministic=True),
            )
            for _, version in addr_versions
        }
        if len(identities_seen) > 1:
            details = ", ".join(
                f"{addr}=(version_id={version.version_id}, git_hash={version.git_hash}, "
                f"grpc_api_version={version.grpc_api_version})"
                for addr, version in addr_versions
            )
            raise AssertionError(
                f"Service '{svc_name}' has mixed versions across addresses: {details}"
            )
        canonical[svc_name] = addr_versions[0][1]

    return canonical


async def gather_versions_from_addresses(
    network_config: NetworkSimulatorConfig,
    user_endpoints: UserEndpointConfig,
    timeout_s: int = 30,
) -> RolloutMetadata.VersionIds:
    """探测所有服务地址，汇总得到 runtime 使用的规范版本集合。

    这里是 runtime 版本信息的唯一来源。父进程先统一探测一次，再把结果传给
    worker，避免每个 worker 自己重复连服务取版本。

    被 skip 的服务不会发网络请求，而是直接写入 `<skip>` 占位版本。

    Args:
        network_config: 包含服务地址列表的网络配置。
        user_endpoints: 用户端点配置，主要用于读取各服务的 skip 标志。
        timeout_s: 单个 gRPC 探测请求的超时时间。

    Returns:
        填充完整的 `RolloutMetadata.VersionIds`。

    Raises:
        AssertionError: 任一服务的多地址版本不一致时抛出。
    """
    runtime_version = alpasim_runtime.VERSION_MESSAGE
    logger.info("runtime: %s", runtime_version)

    # 根据用户配置决定哪些服务需要跳过探测。
    skip_flags = {
        "driver": user_endpoints.driver.skip,
        "sensorsim": user_endpoints.sensorsim.skip,
        "physics": user_endpoints.physics.skip,
        "trafficsim": user_endpoints.trafficsim.skip,
        "controller": user_endpoints.controller.skip,
    }

    endpoint_stubs = get_service_endpoints(network_config)

    # 为未跳过的服务按地址建立探测任务；同一服务的所有地址都要探测一遍。
    tasks = []
    for svc_name, (stub_class, addresses) in endpoint_stubs.items():
        if skip_flags[svc_name]:
            continue
        if not addresses:
            raise AssertionError(
                f"Service '{svc_name}' has no addresses configured but skip=False"
            )
        for address in addresses:
            tasks.append(
                _probe_version_for_address(svc_name, stub_class, address, timeout_s)
            )

    results = await asyncio.gather(*tasks)
    canonical = _assert_consistent_versions(list(results))

    # 组装最终版本结构：已探测服务写入规范版本，被跳过服务写入占位版本。
    version_kwargs = {"runtime_version": runtime_version}
    for svc_name, field_name in _SERVICE_TO_VERSION_FIELD.items():
        if skip_flags[svc_name]:
            version_kwargs[field_name] = _SKIP_VERSION
        else:
            version_kwargs[field_name] = canonical[svc_name]

    return RolloutMetadata.VersionIds(**version_kwargs)


async def validate_scenarios(config: SimulatorConfig) -> None:
    """
    在构建作业列表前校验所有场景与服务的兼容性。

    这里通过轻量级 RPC 探测检查场景是否被各服务支持，而不是先把整套 worker
    池子拉起来后再失败。这样父进程可以尽早发现配置问题并直接退出。
    """
    # 先检查 physics 模式与 physics 服务 skip 配置是否自洽。
    if (
        not config.user.endpoints.physics.skip
        and config.user.simulation_config.physics_update_mode == PhysicsUpdateMode.NONE
    ):
        raise AssertionError(
            "Physics is disabled in simulation config but physics service is not skipped."
        )

    # driver 和 controller 默认对任意场景都可用，因此这里只探测依赖场景资源的服务。
    service_endpoints = get_service_endpoints(
        config.network, services=["sensorsim", "physics", "trafficsim"]
    )

    tasks = []
    for svc_name, (stub_class, addresses) in service_endpoints.items():
        if not addresses:
            continue
        tasks.append(
            _probe_scenario_compatibility(
                svc_name,
                stub_class,
                addresses[0],
                config.user.scenes,
                timeout_s=config.user.endpoints.startup_timeout_s,
                use_metadata=(svc_name == "trafficsim"),
            )
        )

    results = await asyncio.gather(*tasks)
    error_messages = [msg for errors in results for msg in errors]

    if error_messages:
        raise AssertionError("\n".join(error_messages))


async def _probe_scenario_compatibility(
    svc_name: str,
    stub_class: type,
    address: str,
    scenes: list[SceneConfig],
    timeout_s: int = 30,
    use_metadata: bool = False,
) -> list[str]:
    """探测单个服务地址，确认它是否支持当前待运行的场景集合。

    Args:
        svc_name: 当前探测的服务名称，用于日志与报错。
        use_metadata: 为 `True` 时改用 `get_metadata().supported_map_ids`
            读取可用地图列表，用于兼容 trafficsim。
    """
    incompatibilities = []

    logger.info("Validating scenarios on %s at %s...", svc_name, address)
    channel = grpc.aio.insecure_channel(address)
    try:
        stub = stub_class(channel)
        if use_metadata:
            # trafficsim 通过 `get_metadata().supported_map_ids` 返回支持的地图。
            response = await stub.get_metadata(
                Empty(), wait_for_ready=True, timeout=timeout_s
            )
            # trafficsim 返回的 map_id 不带 `clipgt-` 前缀，这里补齐后再统一比对。
            available_scenes = set(
                f"clipgt-{map_id}" for map_id in response.supported_map_ids
            )
        else:
            response = await stub.get_available_scenes(
                Empty(), wait_for_ready=True, timeout=timeout_s
            )
            available_scenes = set(response.scene_ids)

        for scene in scenes:
            if scene.scene_id not in available_scenes and "*" not in available_scenes:
                incompatibilities.append(
                    f"Scene {scene.scene_id} not available at {address}. "
                    f"Available: {sorted(available_scenes)}"
                )

        if incompatibilities:
            logger.error(
                "Scenario validation failed on %s: %d issue(s)",
                svc_name,
                len(incompatibilities),
            )
        else:
            logger.info("Scenario validation passed on %s", svc_name)
    finally:
        await channel.close()

    return incompatibilities


def validate_array_job_config(array_job_dir: str | None) -> None:
    """校验 SLURM array job 模式下是否显式提供了 `array_job_dir`。

    Args:
        array_job_dir: `--array-job-dir` 参数值；未提供时为 `None`。

    Raises:
        ValueError: 以 SLURM array job 方式运行但未设置 `array_job_dir` 时抛出。
    """
    slurm_array_count = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "0"))
    if slurm_array_count > 0 and array_job_dir is None:
        raise ValueError("Running as SLURM array job but --array-job-dir not provided.")
