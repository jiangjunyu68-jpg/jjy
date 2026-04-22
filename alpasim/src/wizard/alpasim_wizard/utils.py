# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

import logging
import os
import re
import subprocess
import sys
from enum import Enum
from pathlib import Path
from typing import Any, cast

import yaml
from alpasim_utils.yaml_utils import load_yaml_dict
from filelock import FileLock
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


def read_yaml(file_path: str) -> dict[str, Any]:
    """
    功能: 从 YAML 文件读取配置内容并解析成 Python 字典，供 wizard 组装配置和服务参数时直接使用。
    
    输入:
        file_path: 类型为 `str` 的输入参数。
    输出:
        返回类型为 `dict[str, Any]` 的处理结果。
    """
    return load_yaml_dict(file_path)


class LiteralStr(str):
    """用于标记应以 YAML 字面量块标量形式表示的字符串包装类。"""

    pass


def write_yaml(data: dict[str, Any], file_path: str) -> None:
    """
    功能: 把 Python 字典序列化为 YAML 文本并写入目标文件，便于导出运行配置或中间结果。
    
    输入:
        data: 类型为 `dict[str, Any]` 的输入参数。
        file_path: 类型为 `str` 的输入参数。
    输出:
        无显式返回值，结果通过状态更新、副作用或日志体现。
    """
    class IndentedListDumper(yaml.Dumper):
        def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
            """
            功能: 调用 `increase_indent, super` 对输入数据做处理，并返回调用 `increase_indent` 得到的结果。
            
            输入:
                flow: 类型为 `bool` 的输入参数。
                indentless: 类型为 `bool` 的输入参数。
            输出:
                无显式返回值，结果通过状态更新、副作用或日志体现。
            """
            return super(IndentedListDumper, self).increase_indent(flow, False)

    def represent_literal_str(dumper: yaml.Dumper, data: LiteralStr) -> yaml.ScalarNode:
        """把 `LiteralStr` 实例渲染为 YAML 字面量块标量。"""
        return dumper.represent_scalar("tag:yaml.org,2002:str", str(data), style="|")

    IndentedListDumper.add_representer(LiteralStr, represent_literal_str)

    with open(file_path, "w") as stream:
        yaml.dump(data, stream, Dumper=IndentedListDumper)


def nre_image_to_nre_version(image: str) -> str:
    """
    从 NRE 镜像 URL 中提取 NRE 版本号。

    支持形如 `<registry>/<path>/nre:<version>` 的镜像引用，
    例如 `docker.io/carlasimulator/nvidia-nurec-grpc:0.2.0`。
    """
    match = re.search(r":(?P<version>[^/:@]+)$", image.strip())
    if match is None:
        raise ValueError(f"Failed to extract NRE version from {image=}")
    return match.group("version")


def image_to_sqsh_basename(image: str) -> str:
    """返回 docker 镜像 URL 对应的规范 `.sqsh` 基础文件名（例如用于缓存）。"""
    return Path(image).name.replace(":", "_").replace("-", "_") + ".sqsh"


def image_url_to_sqsh_filename(image: str, squash_caches: list[str]) -> str:
    """将 docker 镜像 URL 转换为 ORD 中用于缓存的规范 squash 文件名。

    会在 `squash_caches` 中查找现有 `.sqsh` 文件；若找不到则抛错。
    如果希望缺失时由 wizard 自动创建，请使用 `ensure_sqsh_path()`。
    """
    sqsh_fname = image_to_sqsh_basename(image)
    sqsh_paths = [
        os.path.join(squash_cache, sqsh_fname) for squash_cache in squash_caches
    ]

    for sqsh_path in sqsh_paths:
        if os.path.isfile(sqsh_path):
            return sqsh_path

    raise ValueError(f"Could not find file: {sqsh_fname} at {sqsh_paths=}.")


def _image_to_enroot_uri(image: str) -> str:
    """将 docker 镜像 URL 转换为带鉴权占位符的 enroot URI（针对 `nvcr.io`）。"""
    # enroot 会从 credentials 中读取 `$oauthtoken`，这里保留字面量以便 enroot 后续替换
    if image.startswith("nvcr.io/"):
        return "docker://$oauthtoken@nvcr.io#" + image[len("nvcr.io/") :]
    # 其他镜像仓库则直接透传，依赖 enroot 已配置好的 credentials
    return f"docker://{image}"


def ensure_sqsh_path(
    image: str,
    squash_caches: list[str],
    enroot_config_path: str | None = None,
) -> str:
    """解析给定镜像对应的 `.sqsh` 路径；若缺失则负责创建。

    会按顺序在 `squash_caches` 中查找现有文件；若找不到，
    就在第一个可写目录中，在按镜像维度加锁的前提下创建 `.sqsh`，
    避免多个 wizard 实例并发竞争。

    参数:
        image: 完整 docker 镜像 URL，例如 `docker.io/org/repo:tag`。
        squash_caches: 缓存目录列表；既用于搜索，也用于在第一个可写目录中创建文件。
        enroot_config_path: 存放 registry 鉴权 `.credentials` 的目录；
            若为 `None`，则使用环境变量 `ENROOT_CONFIG_PATH`。

    返回:
        `.sqsh` 文件的绝对路径。

    异常:
        ValueError: 没有可写缓存目录、找不到 enroot 或导入失败时抛出。
    """
    sqsh_fname = image_to_sqsh_basename(image)
    # 先搜索已有文件
    for cache_dir in squash_caches:
        path = os.path.join(cache_dir, sqsh_fname)
        if os.path.isfile(path):
            return os.path.abspath(path)

    # 找到第一个可写缓存目录
    write_cache: str | None = None
    for cache_dir in squash_caches:
        try:
            resolved = os.path.abspath(cache_dir)
            if os.path.isdir(resolved):
                if os.access(resolved, os.W_OK):
                    write_cache = resolved
                    break
            else:
                parent = os.path.dirname(resolved)
                if os.path.isdir(parent) and os.access(parent, os.W_OK):
                    os.makedirs(resolved, exist_ok=True)
                    write_cache = resolved
                    break
        except OSError:
            continue
    if write_cache is None:
        raise ValueError(
            f"No writable squash cache found for {sqsh_fname}; "
            f"checked: {squash_caches}. Create the .sqsh elsewhere or make a cache writable."
        )

    sqsh_path = os.path.join(write_cache, sqsh_fname)
    lock_path = os.path.join(write_cache, ".lock_" + sqsh_fname + ".lock")

    with FileLock(lock_path, timeout=-1):
        # 获取锁后再次检查（可能已有其他进程创建了文件）
        if os.path.isfile(sqsh_path):
            return os.path.abspath(sqsh_path)

        enroot_config = enroot_config_path or os.environ.get("ENROOT_CONFIG_PATH")
        if not enroot_config or not os.path.isdir(enroot_config):
            raise ValueError(
                f"Cannot create {sqsh_fname}: ENROOT_CONFIG_PATH is not set or not a directory. "
                "Set it to a directory containing .credentials for registry auth."
            )

        enroot_uri = _image_to_enroot_uri(image)
        env = os.environ.copy()
        env["ENROOT_CONFIG_PATH"] = enroot_config

        logger.info("Creating squash file %s from %s", sqsh_path, image)
        try:
            subprocess.run(
                ["enroot", "import", "--output", sqsh_path, enroot_uri],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError as e:
            raise ValueError(
                f"Cannot create {sqsh_fname}: enroot not found. Install enroot or run where it is available."
            ) from e
        except subprocess.CalledProcessError as e:
            raise ValueError(
                f"enroot import failed for {image}: {e.stderr or e.stdout or str(e)}"
            ) from e

        return os.path.abspath(sqsh_path)


def _process_config_values_for_saving(node: Any) -> Any:
    """递归处理配置值，便于后续安全保存。"""
    if isinstance(node, dict):
        return {k: _process_config_values_for_saving(v) for k, v in node.items()}
    elif isinstance(node, list):
        return [_process_config_values_for_saving(item) for item in node]
    elif isinstance(node, str):
        # 对字符串中的反斜杠和美元符号做转义，避免重新加载时触发插值问题
        node = node.replace("\\", "\\\\")  # 单个反斜杠转成双反斜杠
        return node.replace("$", "\\$")  # 美元符号转成反斜杠加美元
    elif isinstance(node, Enum):
        # 将 Enum 对象转换成字符串值，以兼容 YAML
        return node.value.upper()
    else:
        # 其他类型（如 int、bool、float、None）保持不变
        return node


def save_loadable_wizard_config(cfg: Any, wizard_config_path: str) -> None:
    """
    处理 wizard 配置（OmegaConf 对象），并将其保存为后续运行可直接加载的 YAML 文件。

    处理步骤包括：
    - 解析插值。
    - 增加 `defaults` 段，以便重新加载时做 schema 校验。
    - 转义字符串中的反斜杠和 `$` 字符。
    - 将 `Enum` 对象转换为大写字符串。
    - 按 schema 校验保存后的配置。

    参数:
        cfg: OmegaConf 配置对象。
        wizard_config_path: 处理后配置 YAML 的保存路径。

    异常:
        ValueError: 配置不符合 `AlpasimConfig` schema 时抛出。
    """
    # 将 OmegaConf 对象解析为标准 Python dict/list 结构，并解析插值
    config_to_save = OmegaConf.to_container(cfg, resolve=True)

    # 在顶部补充 defaults 段，确保加载已解析配置时仍然应用 schema；
    # 否则枚举等类型可能无法正确恢复
    config_to_save = {
        "defaults": ["config_schema", "_self_"],
        **cast(dict, config_to_save),  # 合并原有全部配置项
    }

    # 递归处理值（转义 `$`、转换枚举）
    config_to_save = _process_config_values_for_saving(config_to_save)

    # 使用自定义 YAML 导出逻辑，保证转义后的字符串按字面量写出，
    # 同时让列表缩进更易读
    write_yaml(config_to_save, wizard_config_path)

    logging.info("Validating saved wizard config against schema...")
    # 通过 Hydra 调用 `check_config.py` 校验保存后的配置，
    # 这样能与正常加载配置时使用完全一致的校验逻辑
    config_dir = os.path.dirname(os.path.abspath(wizard_config_path))
    config_name = os.path.basename(wizard_config_path)

    # 以子进程方式运行 check_config，避免和当前进程中的 Hydra 初始化冲突
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "alpasim_wizard.check_config",
            f"--config-path={config_dir}",
            f"--config-name={config_name}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        # 配置校验失败
        error_msg = result.stderr if result.stderr else result.stdout
        raise ValueError(f"Config validation failed: {error_msg}")

    logger.info(
        f"Validated saved config at {wizard_config_path} against schema successfully."
    )
