#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

"""Compile proto files to Python modules."""
import os

from grpc_tools import command


def clean_proto_files() -> None:
    """Delete all generated proto files (*.py except __init__.py and *.pyi)."""
    # Clean files in alpasim_grpc/v0 directory
    for root, unused_dirs, files in os.walk("alpasim_grpc/v0"):
        for file in files:
            if (file.endswith(".py") and file != "__init__.py") or file.endswith(
                ".pyi"
            ):
                file_path = os.path.join(root, file)
                print(f"Deleting {file_path}")
                os.remove(file_path)


def compile_protos() -> None:
    # First clean old proto files
    """
    功能: 调用 protobuf/gRPC 编译流程，重新生成仓库中的 Python 协议代码。
    
    输入:
        无。
    输出:
        无显式返回值，结果通过状态更新、副作用或日志体现。
    """
    print("Cleaning old proto files...")
    clean_proto_files()

    # Use the same grpc_tools.command API for exact compatibility
    command.build_package_protos(".", strict_mode=True)
    print("Proto compilation completed successfully!")
