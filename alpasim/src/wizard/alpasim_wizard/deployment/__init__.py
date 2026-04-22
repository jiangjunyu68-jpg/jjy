# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

"""Alpasim wizard 的部署策略导出入口。"""

from .docker_compose import DockerComposeDeployment
from .slurm import SlurmDeployment

__all__ = [
    "DockerComposeDeployment",
    "SlurmDeployment",
]
