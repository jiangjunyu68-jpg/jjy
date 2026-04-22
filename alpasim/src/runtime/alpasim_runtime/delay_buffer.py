# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

"""基于时间戳的延迟缓冲区模块。

DelayBuffer 支持对任意数据类型按指定微秒延迟进行时序延迟，
常用于模拟规划器输出延迟等时序相关场景。
"""

from collections import deque
from typing import Any


class DelayBuffer:
    """基于时间戳的延迟缓冲区，支持对任意数据类型按指定微秒时长进行延迟。

    通过在特定时间戳处添加对象，并在后续时间戳处查询已完成延迟的对象，
    实现对仿真中时序延迟的建模。
    """

    def __init__(self, delay_us: int):
        """使用指定的延迟时长（微秒）初始化延迟缓冲区。

        参数：
            delay_us: 延迟时长，单位为微秒。
        """
        self.delay_us = delay_us    # 延迟时长（微秒）
        self.queue: deque = deque() # 内部队列，存储 (timestamp_us, obj) 元组

    def add(self, obj: Any, timestamp_us: int) -> None:
        """在指定时间戳处向延迟缓冲区添加一个对象。

        参数：
            obj: 需要被延迟的对象（任意类型）。
            timestamp_us: 对象被添加时的时间戳（微秒），必须严格递增。

        异常：
            ValueError: 若新时间戳不大于队列中最后一个时间戳。
        """
        # 检查时间戳是否严格递增
        if self.queue and (timestamp_us <= self.queue[-1][0]):
            raise ValueError("Timestamps must be in strictly ascending order")
        self.queue.append((timestamp_us, obj))

    def at(self, timestamp_us: int) -> Any:
        """查询在给定时间戳时已完成延迟的对象。

        算法：
            弹出所有"下一个对象已完成延迟"的过期对象，保留最新的可用对象。
            具体地，当队列第二个元素的时间戳满足延迟条件时，弹出队首（已更陈旧的对象）。

        参数：
            timestamp_us: 当前查询时间戳（微秒）。

        返回：
            最近一个已完成延迟的对象；若队列为空则返回 None。
        """
        # 持续弹出队首，直到第二个元素还未满足延迟条件（保留最新可用对象）
        while (
            len(self.queue) > 1 and (timestamp_us - self.queue[1][0]) >= self.delay_us
        ):
            self.queue.popleft()
        # 返回队首对象（已满足延迟条件的最新可用对象），或 None（队列为空）
        if self.queue:
            return self.queue[0][1]
        return None
