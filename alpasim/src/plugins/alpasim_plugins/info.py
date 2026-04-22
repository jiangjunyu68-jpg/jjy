# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""命令行工具：打印所有可用的 Alpasim 插件（模型、MPC 控制器、评分器、工具、配置）。"""

from __future__ import annotations

from alpasim_plugins.plugins import get_plugin_info


def main() -> None:
    """将所有已安装插件的摘要信息打印到标准输出。

    功能：
        - 获取所有插件组（模型、MPC、评分器、工具、配置）的已安装插件列表。
        - 将每个插件组的名称映射为可读标签后，逐行打印。
        - 若某插件组没有已安装的插件，则显示 "(none)"。
    """
    # 获取所有插件组及对应插件名称的字典
    info = get_plugin_info()
    # 插件组名称到可读标签的映射
    labels = {
        "alpasim.models": "Models",
        "alpasim.mpc": "MPC",
        "alpasim.scorers": "Scorers",
        "alpasim.tools": "Tools",
        "alpasim.configs": "Configs",
    }
    for group, names in info.items():
        # 从映射中取可读标签，找不到时直接用组名
        label = labels.get(group, group)
        # 有插件时用逗号拼接，否则显示 (none)
        line = f"{label}: {', '.join(names)}" if names else f"{label}: (none)"
        print(line)


if __name__ == "__main__":
    main()
