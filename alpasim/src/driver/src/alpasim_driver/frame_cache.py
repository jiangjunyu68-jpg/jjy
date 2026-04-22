"""driver 服务中按 session 维度组织的辅助工具。"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import wraps
from threading import RLock
from typing import Callable, List, TypeVar

import numpy as np

F = TypeVar("F", bound=Callable)


@dataclass
class FrameEntry:
    """表示单个相机帧。"""

    timestamp_us: int
    image: np.ndarray


def synchronized(method: F) -> F:
    """
    功能: 为实例方法增加互斥锁保护，确保帧缓存的读写线程安全。

    输入:
        method: 类型为 `F` 的输入参数。
    输出:
        返回类型为 `F` 的处理结果。
    """

    @wraps(method)
    def wrapper(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        """
        功能: 在持有缓存锁的条件下调用原始方法，确保帧缓存的读写过程保持线程安全。
        
        输入:
            args: 可变位置参数，用于补充附加输入。
            kwargs: 可变关键字参数，用于补充命名输入配置。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        with self._lock:  # noqa: SLF001
            return method(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


@dataclass
class FrameCache:
    """维护某个 session 的有界、按时间排序的帧缓冲区。

    当 `subsample_factor > 1` 时，缓存会保存多于 `context_length` 的帧，
    以便推理时按固定间隔抽取每第 N 帧。这样既能提高推理频率，
    又能保持与模型训练时一致的时间间隔。

    例如 `context_length=3, subsample_factor=2` 时：
        - 缓冲区最多保存 `3*2 = 6` 帧
        - 推理时选取 `[最新, 最新-2, 最新-4]`
        - 下一次推理会从平移后的缓冲区中再次选取 `[最新, 最新-2, 最新-4]`
    """

    context_length: int
    camera_id: str = ""
    subsample_factor: int = 1  # 1 表示不降采样，2 表示每隔一帧取一帧，依此类推
    entries: List[FrameEntry] = field(default_factory=list)
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)

    @synchronized
    def add_image(self, timestamp_us: int, image: np.ndarray) -> None:
        """插入一帧图像，并保持缓存按时间戳有序。"""
        inserted = False
        # 大多数插入都会追加到尾部，所以从新到旧遍历更高效
        for offset, entry in enumerate(reversed(self.entries)):
            if entry.timestamp_us == timestamp_us:
                raise ValueError(f"Frame {timestamp_us} already exists in cache")
            if entry.timestamp_us < timestamp_us:
                insert_at = len(self.entries) - offset
                self.entries.insert(insert_at, FrameEntry(timestamp_us, image))
                inserted = True
                break
        if not inserted:
            self.entries.insert(0, FrameEntry(timestamp_us, image))

        self._prune()

    @synchronized
    def frame_count(self) -> int:
        """返回当前缓存中的总帧数。"""
        return len(self.entries)

    def min_frames_required(self) -> int:
        """返回执行一次推理所需的最小帧数。"""
        return (self.context_length - 1) * self.subsample_factor + 1

    @synchronized
    def has_enough_frames(self) -> bool:
        """检查当前是否已有足够帧数可供推理。"""
        return len(self.entries) >= self.min_frames_required()

    @synchronized
    def latest_frame_entries(self, count: int) -> List[FrameEntry]:
        """按降采样规则返回最新的 `count` 个帧条目（按从旧到新排序）。

        当 `subsample_factor > 1` 时，会从最新帧开始每隔 N 帧向后选取，
        这样既能保持模型期望的时间间隔，又能支持更高频率的推理。

        参数:
            count: 需要返回的帧数。

        返回:
            按从旧到新排序的 `FrameEntry` 列表。

        异常:
            ValueError: 可用于降采样选取的帧数量不足时抛出。
        """
        min_required = (count - 1) * self.subsample_factor + 1
        if len(self.entries) < min_required:
            raise ValueError(
                f"Insufficient frames: have {len(self.entries)}, need at least "
                f"{min_required} (count={count}, subsample_factor={self.subsample_factor})"
            )

        # 选择帧：从最新帧开始，按 subsample_factor 向前回溯
        selected_indices = []
        idx = len(self.entries) - 1  # 从最新帧开始
        for _ in range(count):
            selected_indices.append(idx)
            idx -= self.subsample_factor

        # 反转为从旧到新的顺序
        selected_indices = selected_indices[::-1]

        return [self.entries[i] for i in selected_indices]

    def _prune(self) -> None:
        """裁剪缓存长度，以适配带降采样的上下文查询。"""
        max_entries = self.context_length * self.subsample_factor
        excess = len(self.entries) - max_entries
        if excess <= 0:
            return
        del self.entries[:excess]
