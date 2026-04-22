# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

from pathlib import Path

from map_utils.plot_map import main


def test_sanity():
    # Resolve test data relative to the tools package root to work in or out of CI
    """
    功能: 依次调用 `main, str, resolve` 等步骤完成 `test_sanity` 所负责的处理，并通过状态更新或副作用传递结果。
    
    输入:
        无。
    输出:
        无显式返回值，结果通过状态更新、副作用或日志体现。
    """
    tools_root = Path(__file__).resolve().parents[1]
    artifact_name = tools_root / "tests/data/last.usdz"
    preview_route = True
    no_block = True
    # run, no assertion except for no exceptions
    main(str(artifact_name), preview_route, no_block)
