# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
用于集成测试的 ASL（Alpasim Simulation Log）重放基础设施。

本模块提供从 ASL 文件读取微服务交互并在测试期间重放这些交互的工具，
以确保重构后仍能保持完全一致的行为。

警告：该模块目前只适用于“每类微服务都只有单个实例”的仿真场景，
因为它对 session 管理的支持还没有完全实现。
"""

from __future__ import annotations

import difflib
import json
import logging
import math
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple, Type, Union

from alpasim_grpc.v0 import common_pb2
from alpasim_grpc.v0.egodriver_pb2 import RolloutCameraImage
from alpasim_grpc.v0.sensorsim_pb2 import RGBRenderRequest
from alpasim_utils.logs import async_read_pb_log
from google.protobuf import json_format
from google.protobuf.json_format import MessageToDict
from google.protobuf.message import Message

logger = logging.getLogger(__name__)


# 这些字段预期会在不同运行之间发生变化
DYNAMIC_FIELDS = {
    "sessionUuid",
    "session_uuid",
    "randomSeed",
    "random_seed",
}

# 服务名到 `RolloutMetadata` 中版本字段名的映射
SERVICE_VERSION_MAP = {
    "driver": "egodriver_version",
    "physics": "physics_version",
    "trafficsim": "traffic_version",
    "controller": "controller_version",
    "sensorsim": "sensorsim_version",
    "runtime": "runtime_version",
}


def _pair_response_fifo(pending_requests: Deque[Any], _response: Any) -> Any:
    """按 FIFO 顺序返回下一个待匹配请求。"""
    return pending_requests.popleft()


@dataclass
class ExchangeConfig:
    """描述一组请求/响应交换关系的配置。"""

    method: str
    request_entry: str
    response: Union[
        str, Type, None
    ]  # 成对响应时填日志条目名；直接响应时填消息类型
    processor: Optional[Callable] = None  # 可选的特殊处理逻辑
    response_matcher: Callable[[Deque[Any], Any], Any] = _pair_response_fifo

    @property
    def is_direct(self) -> bool:
        """根据 `response` 类型自动判断该交换是否属于直接响应。"""
        return not isinstance(self.response, str)


def _find_config_for_entry(
    entry_type: str,
) -> Tuple[Optional[str], Optional[ExchangeConfig]]:
    """根据日志条目类型查找对应的服务和交换配置。"""
    for service, exchanges in SERVICE_EXCHANGES.items():
        for config in exchanges:
            # 检查它是否是请求条目
            if entry_type == config.request_entry:
                return service, config
            # 检查它是否是响应条目（针对成对交换）
            if isinstance(config.response, str) and entry_type == config.response:
                return service, config
    return None, None


def _pop_deque_at_index(values: Deque[Any], index: int) -> Any:
    """在保持其他元素相对顺序不变的前提下，从 deque 中弹出指定索引的元素。"""
    values.rotate(-index)
    item = values.popleft()
    values.rotate(index)
    return item


def _physics_request_response_distance(request: Any, response: Any) -> float:
    """计算 physics 请求与响应之间的位置平方距离。

    会比较请求 `ego_trajectory_aabb` 的最后一个位姿
    与响应 `ego_trajectory_aabb` 的最后一个位姿。
    """
    request_vec = request.ego_data.ego_trajectory_aabb.poses[-1].pose.vec
    response_vec = response.ego_trajectory_aabb.poses[-1].pose.vec

    dx = request_vec.x - response_vec.x
    dy = request_vec.y - response_vec.y
    dz = request_vec.z - response_vec.z
    return dx * dx + dy * dy + dz * dz


def _pair_physics_response_by_closest_pose(
    pending_requests: Deque[Any], response: Any
) -> Any:
    """把 physics 响应与“未来位置最近”的待处理请求配对。"""
    best_index = 0
    best_distance: Optional[float] = None

    for idx, request in enumerate(pending_requests):
        distance = _physics_request_response_distance(request, response)
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_index = idx

    return _pop_deque_at_index(pending_requests, best_index)


def _render_dynamic_object_sort_key(item: dict[str, Any]) -> tuple[str, str]:
    """为渲染请求中的动态对象构造稳定可复现的排序键。"""
    return (item.get("trackId", ""), json.dumps(item, sort_keys=True))


# 分层定义的服务交换配置
SERVICE_EXCHANGES = {
    "driver": [
        ExchangeConfig(
            method="drive", request_entry="driver_request", response="driver_return"
        ),
        ExchangeConfig(
            method="start_session",
            request_entry="driver_session_request",
            response=common_pb2.SessionRequestStatus,
        ),
        ExchangeConfig(
            method="submit_image_observation",
            request_entry="driver_camera_image",
            response=common_pb2.Empty,
            processor=lambda self, entry: self.driver_images.append(entry),
        ),
        ExchangeConfig(
            method="submit_egomotion_observation",
            request_entry="driver_ego_trajectory",
            response=common_pb2.Empty,
        ),
        ExchangeConfig(
            method="submit_route",
            request_entry="route_request",
            response=common_pb2.Empty,
        ),
        ExchangeConfig(
            method="submit_recording_ground_truth",
            request_entry="ground_truth_request",
            response=common_pb2.Empty,
        ),
    ],
    "physics": [
        ExchangeConfig(
            method="ground_intersection",
            request_entry="physics_request",
            response="physics_return",
            response_matcher=_pair_physics_response_by_closest_pose,
        ),
    ],
    "trafficsim": [
        ExchangeConfig(
            method="simulate",
            request_entry="traffic_request",
            response="traffic_return",
        ),
        ExchangeConfig(
            method="start_session",
            request_entry="traffic_session_request",
            response=common_pb2.SessionRequestStatus,
        ),
    ],
    "controller": [
        ExchangeConfig(
            method="run_controller_and_vehicle",
            request_entry="controller_request",
            response="controller_return",
        ),
    ],
    "sensorsim": [
        ExchangeConfig(
            method="render_rgb",
            request_entry="render_request",
            response=None,  # 特殊情况：ASL 中没有配套响应
        ),
        ExchangeConfig(
            method="get_available_cameras",
            request_entry="available_cameras_request",
            response="available_cameras_return",
        ),
        ExchangeConfig(
            method="get_available_ego_masks",
            request_entry="available_ego_masks_request",
            response="available_ego_masks_return",
        ),
    ],
}


class ASLReader:
    """支持请求/响应配对能力的 ASL 文件读取器。"""

    def __init__(
        self,
        asl_file_path: str,
    ) -> None:
        """
        功能: 打开并索引 ASL 日志中的服务交互与元数据，作为 replay 服务读取历史请求的基础数据源。
        
        输入:
            asl_file_path: ASL 日志文件路径。 类型为 `str`。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self.asl_file_path = asl_file_path
        # 保存每个 service.method 组合下的请求/响应配对结果
        self._exchanges: dict[str, list[tuple[Message, Optional[Message]]]] = {}
        # 记录重放过程中哪些 exchange 已被消费
        self._consumed_indices: dict[str, set[int]] = {}
        # 保存 ASL 元数据，例如配置和 rollout 信息
        self.asl_metadata: Dict[str, Any] = {}
        # 保存 driver 侧图像，用于和 sensorsim 渲染请求做关联
        self.driver_images: List[RolloutCameraImage] = []

    def reset(self) -> None:
        """重置 ASLReader，使其可以重新加载日志。"""
        self._exchanges.clear()
        self._consumed_indices.clear()
        self.asl_metadata.clear()
        self.driver_images.clear()

    async def load_exchanges(self) -> None:
        """从 ASL 文件加载并配对请求/响应交换记录。"""
        pending_requests: Dict[str, Deque[Any]] = defaultdict(deque)
        self.reset()

        logger.info(f"Loading exchanges from ASL file: {self.asl_file_path}")

        async for log_entry in async_read_pb_log(self.asl_file_path):
            entry_type = log_entry.WhichOneof("log_entry")

            # 处理不属于 exchange 的特殊日志条目
            if entry_type == "rollout_metadata":
                self.asl_metadata["rollout_metadata"] = log_entry.rollout_metadata
                continue
            elif entry_type in ["actor_poses", "egomotion_estimate_error"]:
                # 当前重放流程不会用到这些条目
                continue

            # 找到该条目类型对应的交换配置
            service, config = _find_config_for_entry(entry_type)
            if not config:
                raise AssertionError(f"Unknown entry type: {entry_type}")
            assert service is not None  # Guaranteed by _find_config_for_entry

            entry_data = getattr(log_entry, entry_type)

            # 根据它是请求还是响应分别处理
            if entry_type == config.request_entry:
                # 这是一个请求
                if config.is_direct:
                    # 直接交换：立即生成一条 exchange 记录
                    response_factory = config.response
                    assert not isinstance(response_factory, str)
                    response = response_factory() if response_factory else None
                    self._add_exchange(service, config.method, entry_data, response)
                else:
                    # 成对交换：先把请求入队，等待后续响应配对
                    queue_key = f"{service}.{config.method}"
                    pending_requests[queue_key].append(entry_data)
            else:
                # 这是一个响应：弹出与之匹配的请求
                queue_key = f"{service}.{config.method}"
                pending_queue = pending_requests[queue_key]
                if not pending_queue:
                    raise AssertionError(
                        f"Response without pending request for {queue_key}"
                    )

                request = config.response_matcher(pending_queue, entry_data)
                self._add_exchange(service, config.method, request, entry_data)

            # 执行额外的特殊处理逻辑
            if config.processor:
                config.processor(self, entry_data)

        # 检查是否还有未匹配的请求
        unmatched_requests = {
            key: len(queue) for key, queue in pending_requests.items() if queue
        }
        if unmatched_requests:
            for key, count in unmatched_requests.items():
                logger.warning(f"  {key}: {count} unmatched requests")
            raise AssertionError(f"Unmatched requests: {unmatched_requests}")

        # 记录加载摘要
        total_exchanges = sum(len(exchanges) for exchanges in self._exchanges.values())
        service_details = "\n  " + "\n  ".join(
            f"{service}: {len(exchanges)} exchanges"
            for service, exchanges in self._exchanges.items()
        )
        logger.info(
            "Loaded %d exchanges across %d services: %s",
            total_exchanges,
            len(self._exchanges),
            service_details,
        )
        logger.info(
            "Additional data: %d images",
            len(self.driver_images),
        )

    def _add_exchange(
        self, service: str, method: str, request: Any, response: Any
    ) -> None:
        """向重放数据中追加一条请求/响应配对记录。"""
        key = f"{service}.{method}"
        if key not in self._exchanges:
            self._exchanges[key] = []
            self._consumed_indices[key] = set()

        self._exchanges[key].append((request, response))

    def get_exchanges(
        self, service: str, method: str
    ) -> list[tuple[Message, Optional[Message]]]:
        """返回指定 `service.method` 已记录的 exchange 列表。"""
        return self._exchanges.get(f"{service}.{method}", [])

    def get_exchange_summary(self) -> Dict[str, Any]:
        """返回 exchange 的加载与消费情况摘要。"""
        summary: Dict[str, Any] = {}
        for key, exchanges in self._exchanges.items():
            consumed_set = self._consumed_indices.get(key, set())
            consumed_count = len(consumed_set)
            total = len(exchanges)

            result: Dict[str, Any] = {
                "total": total,
                "consumed": consumed_count,
                "remaining": total - consumed_count,
            }

            # 如果还有剩余消息，则把未消费索引也写进摘要
            if consumed_count < total:
                all_indices = set(range(total))
                unconsumed_indices = sorted(all_indices - consumed_set)

                # 对较长的未消费索引列表做省略显示
                if len(unconsumed_indices) > 10:
                    displayed_indices = unconsumed_indices[:10]
                    result["unconsumed_indices"] = str(displayed_indices) + " ['...']"
                else:
                    result["unconsumed_indices"] = unconsumed_indices

                result["unconsumed_count"] = total - consumed_count

            summary[key] = result
        return summary

    def find_and_consume_matching_request(
        self, request: Any, service: str, method: str
    ) -> Optional[Tuple[int, Any]]:
        """查找与当前请求匹配的历史请求，并将其标记为已消费。

        参数:
            request: 待匹配的传入请求。
            service: 服务名。
            method: 方法名。

        返回:
            若找到匹配项，则返回 `(index, recorded_response)`；否则返回 `None`。

        异常:
            KeyError: 如果该 `service.method` 没有任何已记录 exchange，则抛出。
        """
        key = f"{service}.{method}"
        exchanges = self._exchanges[key]

        # 查找匹配请求
        match_result = self._find_matching_request(request, key, exchanges)

        if match_result:
            match_index, unused_recorded_response = match_result

            self._consumed_indices[key].add(match_index)

            return match_result

        return None

    def _find_matching_request(
        self, request: Any, key: str, exchanges: list, max_lookahead: int = 50
    ) -> Optional[Tuple[int, Any]]:
        """在 exchange 列表中查找匹配请求，并跳过已消费的条目。"""
        consumed = self._consumed_indices.get(key, set())

        # 在 lookahead 窗口内找出未消费的索引
        start_index = next(
            (i for i in range(len(exchanges)) if i not in consumed), None
        )
        if start_index is None:
            return None

        # 只在 lookahead 窗口内检查尚未消费的消息，避免全表扫描。
        for idx in range(start_index, min(start_index + max_lookahead, len(exchanges))):
            if idx in consumed:
                continue

            expected_request, recorded_response = exchanges[idx]
            if self.requests_match(request, expected_request):
                return (idx, recorded_response)

        return None

    def generate_no_match_error(
        self,
        request: Any,
        service: str,
        method: str,
    ) -> str:
        """在找不到匹配请求时生成详细错误信息。"""
        key = f"{service}.{method}"
        exchanges = self._exchanges.get(key, [])
        consumed = self._consumed_indices.get(key, set())
        unconsumed = [i for i in range(len(exchanges)) if i not in consumed]

        # 拼接未消费消息的摘要，帮助定位回放失配原因。
        if unconsumed:
            # 取第一条未消费消息，输出与当前请求的 diff。
            idx = unconsumed[0]
            expected_request, _ = exchanges[idx]
            diff = self.generate_diff(expected_request, request)[:1000]

            error_msg = (
                f"Request not found in {key}\n"
                f"Consumed indices: {sorted(consumed)}\n"
                f"Unconsumed indices: {unconsumed[:10]}...\n"  # 仅展示前 10 个索引。
                f"Diff with first unconsumed (index {idx}):\n{diff}"
            )
        else:
            error_msg = f"All {len(exchanges)} exchanges already consumed for {key}"

        return error_msg

    def get_driver_image_for_camera(
        self,
        camera_id: str,
        timestamp_us: int = 0,
    ) -> Optional[bytes]:
        """获取与某次渲染请求对应的 driver 相机图像数据。

        之所以需要这一层映射，是因为相机图像来自日志中的 driver 消息，
        而不是来自未被记录下来的渲染返回值。

        参数:
            camera_id: 需要匹配的相机逻辑 ID，例如 `camera_front_wide_120fov`。
            timestamp_us: 需要匹配的时间戳，通常来自 render request 的 `frame_start_us`。

        返回:
            若找到对应图像则返回图像字节串，否则返回 `None`。
        """

        camera_images = [
            image
            for image in self.driver_images
            if image.camera_image.logical_id == camera_id
        ]

        if not camera_images:
            logger.error("No image found for camera %s", camera_id)
            return None

        # 时间戳为 0 时，直接返回该相机第一帧图像。
        if timestamp_us == 0:
            return camera_images[0].camera_image.image_bytes

        # 优先查找精确时间戳，否则退化为最近时间戳匹配。
        best_match = min(
            camera_images,
            key=lambda image: abs(image.camera_image.frame_start_us - timestamp_us),
        )
        best_time_diff = abs(best_match.camera_image.frame_start_us - timestamp_us)

        if best_time_diff == 0:
            return best_match.camera_image.image_bytes

        earliest_timestamp_us = min(
            image.camera_image.frame_start_us for image in camera_images
        )

        # warmup 渲染可能发生在第一帧 driver 图像日志之前，这种情况按预期处理。
        if timestamp_us < earliest_timestamp_us:
            logger.info(
                "Expected warmup timestamp miss for camera %s at %d us "
                "(first available: %d us). Returning first available frame.",
                camera_id,
                timestamp_us,
                earliest_timestamp_us,
            )
            return best_match.camera_image.image_bytes

        logger.error(
            "Unexpected non-exact timestamp for camera %s at %d us "
            "(closest available: %d us, diff: %d us).",
            camera_id,
            timestamp_us,
            best_match.camera_image.frame_start_us,
            best_time_diff,
        )
        return None

    def generate_diff(self, expected: Any, actual: Any) -> str:
        """生成期望消息与实际消息之间的详细 diff。"""

        # 先统一转成 dict，便于逐字段比较与可读化输出。

        if isinstance(expected, Message):
            expected_dict = self._normalize_request_dict(expected)
        else:
            expected_dict = MessageToDict(expected) if expected else {}

        if isinstance(actual, Message):
            actual_dict = self._normalize_request_dict(actual)
        else:
            actual_dict = MessageToDict(actual) if actual else {}

        expected_json = json.dumps(expected_dict, indent=2, sort_keys=True).splitlines()
        actual_json = json.dumps(actual_dict, indent=2, sort_keys=True).splitlines()

        diff = difflib.unified_diff(
            expected_json,
            actual_json,
            fromfile="expected",
            tofile="actual",
            lineterm="",
        )

        return "\n".join(diff)

    def requests_match(self, actual: Any, expected: Any) -> bool:
        """比较两个请求是否一致，忽略动态字段并容忍微小浮点漂移。

        某些浮点字段在 proto→Pose→proto 往返后会出现约 1 ULP 量级的误差，
        例如四元数归一化，因此这里对浮点采用近似比较以避免误报。
        """
        # 若对象完全相等，则无需进入更复杂的比较逻辑。
        if actual == expected:
            return True

        # protobuf 消息按字段展开后再比较。
        if isinstance(actual, Message) and isinstance(expected, Message):
            # 先转成 dict，方便移除动态字段并递归比对。
            actual_dict = self._normalize_request_dict(actual)
            expected_dict = self._normalize_request_dict(expected)

            actual_normalized = _remove_dynamic_fields(actual_dict)
            expected_normalized = _remove_dynamic_fields(expected_dict)

            return _approx_equal(actual_normalized, expected_normalized)

        # 非 protobuf 对象直接做普通相等比较。
        return actual == expected

    def _normalize_request_dict(self, request: Message) -> dict[str, Any]:
        """把请求消息规范化成便于比较的字典结构。"""
        request_dict = json_format.MessageToDict(request)

        if isinstance(request, RGBRenderRequest):
            dynamic_objects = request_dict.get("dynamicObjects")
            if isinstance(dynamic_objects, list):
                request_dict["dynamicObjects"] = sorted(
                    dynamic_objects,
                    key=_render_dynamic_object_sort_key,
                )

        return request_dict

    def get_map_id(self) -> str:
        """从 ASL 元数据中提取 scene ID。"""
        scene_id = self.asl_metadata["rollout_metadata"].session_metadata.scene_id
        pattern = r"^clipgt-([0-9a-fA-F-]{36})$"
        match = re.match(pattern, scene_id)
        if match is None:
            raise ValueError(
                f"Scene ID '{scene_id}' does not match expected pattern 'clipgt-<uuid>'"
            )
        return match.group(1)  # 返回去掉 `clipgt-` 前缀后的 map id。

    def is_complete(self) -> bool:
        """检查所有 exchange 是否都已消费完毕，忽略被跳过的情况。"""
        for key, exchanges in self._exchanges.items():
            # 逐个 service.method 检查其 exchange 是否都已经被消费。
            consumed_set = self._consumed_indices.get(key, set())
            if len(consumed_set) < len(exchanges):
                return False
        return True

    def get_service_version(self, service_name: str) -> Optional[Message]:
        """从 ASL 元数据中读取指定服务的版本信息。

        参数:
            service_name: 服务名，例如 `driver`、`physics`、`trafficsim`。

        返回:
            对应服务的 `VersionId` 消息；若不存在则返回 `None`。
        """
        return getattr(
            self.asl_metadata["rollout_metadata"].version_ids,
            SERVICE_VERSION_MAP[service_name],
        )


# 从请求字典中递归移除动态字段，避免比较时受时间戳等扰动影响。
def _remove_dynamic_fields(d: Any) -> Any:
    """递归移除字典或列表中的动态字段。"""
    if isinstance(d, dict):
        return {
            k: _remove_dynamic_fields(v)
            for k, v in d.items()
            if k not in DYNAMIC_FIELDS
        }
    elif isinstance(d, list):
        return [_remove_dynamic_fields(item) for item in d]
    return d


# 浮点比较容差。仿真状态会在多步推进中积累少量精度误差，
# 例如四元数归一化、样条重采样等都会让 route 点和 pose 在 60 步重放中逐渐漂移。
# 这里使用 `rel_tol=1e-3` 和 `abs_tol=1e-4`，既能覆盖已观测到的正常漂移，
# 又仍然足够敏感，可以发现明显回归。
_FLOAT_REL_TOL = 1e-3
_FLOAT_ABS_TOL = 1e-4


def _approx_equal(a: Any, b: Any) -> bool:
    """递归比较两个结构，并对浮点字段使用近似匹配。

    这里还兼容 `MessageToDict` 的默认值省略行为：值为 `0`、`0.0`、空字符串或
    `False` 的字段可能不会出现在字典里，因此一侧接近零的浮点值可能对应另一侧缺键。
    """
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        all_keys = a.keys() | b.keys()
        for k in all_keys:
            va = a.get(k)
            vb = b.get(k)
            if va is None and isinstance(vb, float):
                # `a` 缺少该键时，把它视为 protobuf 默认浮点值 0.0。
                if not math.isclose(0.0, vb, abs_tol=_FLOAT_ABS_TOL):
                    return False
            elif vb is None and isinstance(va, float):
                if not math.isclose(va, 0.0, abs_tol=_FLOAT_ABS_TOL):
                    return False
            elif va is None or vb is None:
                # 非浮点字段若只在一侧出现，则视为不匹配。
                return False
            elif not _approx_equal(va, vb):
                return False
        return True
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_approx_equal(ai, bi) for ai, bi in zip(a, b))
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=_FLOAT_REL_TOL, abs_tol=_FLOAT_ABS_TOL)
    return a == b
