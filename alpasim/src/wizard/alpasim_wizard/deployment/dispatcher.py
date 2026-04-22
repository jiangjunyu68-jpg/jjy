# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

"""带日志记录能力的命令分发器。"""

import logging
import subprocess
from pathlib import Path
from typing import Union

logger = logging.getLogger("alpasim_wizard_dispatcher")


class OsDispatchError(RuntimeError):
    """命令执行失败时抛出的异常。"""

    pass


def dispatch_command(
    cmd: str,
    log_dir: Union[Path, str],
    dry_run: bool = False,
    blocking: bool = True,
) -> str:
    """执行 shell 命令，并把命令与输出写入 wizard 日志目录。

    Args:
        cmd: 要执行的命令字符串。
        log_dir: 记录命令日志与输出日志的目录。
        dry_run: 为 `True` 时只记录命令，不真正执行。
        blocking: 为 `True` 时等待命令结束并返回输出，否则启动后立即返回。

    Returns:
        阻塞模式下返回命令标准输出；非阻塞模式返回空字符串。
    """
    log_dir = Path(log_dir)

    # 先确保文本日志目录存在。
    txt_logs_dir = log_dir / "txt-logs"
    txt_logs_dir.mkdir(parents=True, exist_ok=True)

    cmd_log_file = txt_logs_dir / "os_dispatch_log.txt"
    output_log_file = txt_logs_dir / "os_dispatch_output.txt"

    # 先把原始命令写入调度日志，便于回放和排查。
    with open(cmd_log_file, "a") as f:
        f.write(f"{cmd}\n")

    # dry-run 模式只记录，不落地执行。
    if dry_run:
        logger.info(f"[DRY-RUN] Would execute: {cmd}")
        return ""

    logger.info(f"Executing: {cmd}")

    # 执行命令，并把标准输出/错误统一追加到输出日志中。
    with open(output_log_file, "a") as log_file:
        log_file.write(f"\n{'='*60}\n")
        log_file.write(f"Command: {cmd}\n")
        log_file.write(f"{'='*60}\n")
        # 启动子进程，并把 stdout/stderr 合并后逐行记录。
        try:
            process = subprocess.Popen(
                cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            if blocking:
                output_lines = []
                if process.stdout:
                    for line in iter(process.stdout.readline, ""):
                        log_file.write(line)
                        logger.debug(line.rstrip())
                        output_lines.append(line)
                    process.stdout.close()

                # 阻塞模式下等待退出，并在非零返回码时转成业务异常。
                return_code = process.wait()
                if return_code != 0:
                    raise OsDispatchError(
                        f"Command failed with return code {return_code}: {cmd}"
                    )

                return "".join(output_lines)
            else:
                # 非阻塞模式下只负责拉起进程，不等待其执行结束。
                logger.info(f"Started non-blocking process: {cmd}")
                return ""

        except subprocess.SubprocessError as e:
            raise OsDispatchError(f"Failed to execute command '{cmd}': {e}")
