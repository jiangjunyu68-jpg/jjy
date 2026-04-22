import logging
from collections import defaultdict
from typing import Optional

from alpasim_runtime.services.service_base import ServiceBase

logger = logging.getLogger(__name__)


class SceneCacheMonitor:
    def __init__(self, service_cache_size: Optional[int] = None) -> None:
        """
        功能: 初始化各服务地址正在使用的 scene 计数器和告警状态，用于监控场景缓存压力。
        
        输入:
            service_cache_size: 每个服务允许缓存的 scene 数量上限；为空时表示不做容量告警判断。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self._address_to_scene_ids_in_use: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(lambda: 0)
        )
        self._max_unique_scene_count_per_address: dict[str, int] = defaultdict(
            lambda: 0
        )
        self._service_cache_size = service_cache_size
        self._warned_about_cache_size = False

    def increment(self, service: ServiceBase, scene_id: str) -> None:
        """
        Increment method for scene cache usage tracking.

        Args:
            service: The service instance
            scene_id: The scene ID to track
        """
        self._address_to_scene_ids_in_use[service.address][scene_id] += 1
        self._update_usage()

    def decrement(self, service: ServiceBase, scene_id: str) -> None:
        """
        Decrement method for scene cache usage tracking.

        Args:
            service: The service instance
            scene_id: The scene ID to track
        """
        if service.address not in self._address_to_scene_ids_in_use:
            raise ValueError(
                f"Attempted to decrement scene ID usage for service at {service.address} "
                f"but no scene IDs are currently tracked for this service."
            )
        elif scene_id not in self._address_to_scene_ids_in_use[service.address]:
            raise ValueError(
                f"Attempted to decrement scene ID usage for service at {service.address} "
                f"but scene ID {scene_id} is not currently tracked for this service."
            )
        self._address_to_scene_ids_in_use[service.address][scene_id] -= 1
        if self._address_to_scene_ids_in_use[service.address][scene_id] <= 0:
            del self._address_to_scene_ids_in_use[service.address][scene_id]

    def _update_usage(self) -> None:
        """
        功能: 依次调用 `self._address_to_scene_ids_in_use.items, len, max` 等步骤完成 `_update_usage` 所负责的处理，并通过状态更新或副作用传递结果。
        
        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        for address, scene_id_usage in self._address_to_scene_ids_in_use.items():
            unique_scene_count = len(scene_id_usage)
            self._max_unique_scene_count_per_address[address] = max(
                self._max_unique_scene_count_per_address[address],
                unique_scene_count,
            )
            if (
                not self._warned_about_cache_size
                and self._service_cache_size is not None
            ):
                if unique_scene_count >= self._service_cache_size:
                    logger.warning(
                        f"Service at {address} is using {unique_scene_count} unique scene IDs, "
                        f"which meets/exceeds the configured cache size of {self._service_cache_size}. "
                        f"Increasing the service cache size to avoid massive performance issues."
                    )
                    self._warned_about_cache_size = True

    def __del__(self):
        """
        功能: 依次调用 `self._max_unique_scene_count_per_address.items, logger.info` 等步骤完成 `__del__` 所负责的处理，并通过状态更新或副作用传递结果。
        
        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        for (
            address,
            max_unique_scene_count,
        ) in self._max_unique_scene_count_per_address.items():
            logger.info(
                f"Service at {address} had a maximum of {max_unique_scene_count} unique scene IDs in use concurrently."
            )
