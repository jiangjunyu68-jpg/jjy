# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
运行时仿真循环的消息广播基础设施。

本模块提供 MessageBroadcaster 类，用于将 LogEntry 消息分发给所有已注册的处理器。
每个处理器负责各自的消息处理/解码逻辑，互不干扰。
"""

import asyncio
from dataclasses import dataclass, field
from typing import Protocol, Self

from alpasim_grpc.v0.logging_pb2 import LogEntry


class MessageHandler(Protocol):
    """消息处理器协议接口。

    所有消息消费者（如 LogWriter、RCLogLogWriter、RuntimeEvaluator）均实现此接口。
    每个处理器只处理自己关心的消息，忽略其余消息。
    """

    async def on_message(self, message: LogEntry) -> None:
        """处理一条 LogEntry 消息。

        参数：
            message: 待处理的 LogEntry protobuf 消息。
        """
        ...


@dataclass
class MessageBroadcaster:
    """将 LogEntry 消息并发广播给所有已注册处理器的调度器。

    这是一个简单的消息分发器，遍历所有处理器并逐一调用 on_message()。
    每个处理器负责自己的消息处理逻辑。

    用法示例：
        broadcaster = MessageBroadcaster(
            handlers=[asl_writer, rclog_writer, runtime_evaluator]
        )

        async with broadcaster:
            await broadcaster.broadcast(LogEntry(driver_camera_image=...))
    """

    # 已注册的消息处理器列表
    handlers: list[MessageHandler] = field(default_factory=list)

    async def broadcast(self, message: LogEntry) -> None:
        """将一条 LogEntry 消息并发广播给所有处理器。

        参数：
            message: 待广播的 LogEntry protobuf 消息。
        """
        # 没有处理器时直接返回
        if not self.handlers:
            return

        # 并发调用所有处理器的 on_message 方法
        await asyncio.gather(*[h.on_message(message) for h in self.handlers])

    async def __aenter__(self) -> Self:
        """进入异步上下文管理器，初始化所有支持 __aenter__ 的处理器。"""
        for handler in self.handlers:
            if hasattr(handler, "__aenter__"):
                await handler.__aenter__()
        return self

    async def __aexit__(self, *args, **kwargs) -> None:
        """退出异步上下文管理器，清理所有支持 __aexit__ 的处理器。"""
        for handler in self.handlers:
            if hasattr(handler, "__aexit__"):
                await handler.__aexit__(*args, **kwargs)
