# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Alpasim 插件系统，提供可扩展性支持。

本模块提供从已安装包中发现和加载插件（项目组件）的基础设施。

插件通过在各自 pyproject.toml 中注册 Python 入口点（entry points）来声明自身。
"""

from __future__ import annotations

import logging
from importlib.metadata import entry_points
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class PluginNotFoundError(ValueError):
    """请求的插件在注册表中不存在时抛出此异常。"""


class PluginRegistry:
    """通过入口点（entry points）动态发现插件的通用注册表。

    用法示例：
        model_registry = PluginRegistry("alpasim.models")
        models = model_registry.get_available()  # {"alpamayo1": <class>, "alpamayo1_5": <class>, ...}
        model = model_registry.create("alpamayo1_5", checkpoint="...", device="cuda")
    """

    def __init__(self, group: str) -> None:
        """初始化指定入口点组的注册表。

        参数：
            group: 入口点组名称（例如 "alpasim.models"）。
        """
        self._group = group
        # 已加载插件的缓存字典（None 表示尚未初始化）
        self._cache: dict[str, Any] | None = None

    def get_available(self) -> dict[str, Any]:
        """获取当前组中所有可用的插件。

        返回：
            字典，键为插件名称，值为对应的已加载类或工厂函数。
        """
        if self._cache is None:
            self._cache = {}
            # 通过 importlib.metadata 扫描入口点
            eps = entry_points(group=self._group)
            for ep in eps:
                # 检测重复入口点
                if ep.name in self._cache:
                    raise ValueError(
                        f"Duplicate entry point '{ep.name}' in group "
                        f"'{self._group}': provided by both "
                        f"{self._cache[ep.name].__module__} and {ep.value}"
                    )
                try:
                    # 加载入口点对应的类/工厂
                    self._cache[ep.name] = ep.load()
                    logger.debug("Loaded plugin %s:%s", self._group, ep.name)
                except Exception as e:
                    # 加载失败时仅警告，不中断其余插件的加载
                    logger.warning("Failed to load %s:%s: %s", self._group, ep.name, e)
        return self._cache

    def get_names(self) -> list[str]:
        """返回当前组中所有可用插件名称的有序列表。"""
        return sorted(self.get_available().keys())

    def is_available(self, name: str) -> bool:
        """判断指定名称的插件是否可用。"""
        return name in self.get_available()

    def get(self, name: str) -> Any:
        """按名称获取插件类或工厂函数。

        参数：
            name: 插件名称。

        异常：
            PluginNotFoundError: 若插件未找到则抛出。
        """
        available = self.get_available()
        if name not in available:
            raise PluginNotFoundError(
                f"Plugin '{name}' not found in {self._group}. "
                f"Available: {self.get_names()}. "
                "Install a package that provides this plugin."
            )
        return available[name]

    def create(self, name: str, **kwargs: Any) -> Any:
        """创建一个插件实例。

        参数：
            name: 插件名称。
            **kwargs: 传递给插件工厂类或构造函数的关键字参数。

        返回：
            插件实例。
        """
        # 先获取插件工厂，再调用创建实例
        factory = self.get(name)
        return factory(**kwargs)


# 常用插件类型的预定义注册表
models = PluginRegistry("alpasim.models")          # 神经网络模型注册表
mpc_controllers = PluginRegistry("alpasim.mpc")    # MPC 控制器注册表
scorers = PluginRegistry("alpasim.scorers")        # 评分器注册表
tools = PluginRegistry("alpasim.tools")            # 工具注册表


def get_plugin_info() -> dict[str, list[str]]:
    """获取所有已安装插件的摘要信息。

    返回：
        字典，键为插件组名称，值为该组中可用插件名称列表。
    """
    # 需要汇总的所有插件组
    groups = [
        "alpasim.models",
        "alpasim.mpc",
        "alpasim.scorers",
        "alpasim.tools",
        "alpasim.configs",
    ]
    return {group: PluginRegistry(group).get_names() for group in groups}
