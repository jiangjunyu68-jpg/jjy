# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

"""后台资源采样模块，并在结束时输出汇总统计。

该模块使用类封装采样器的状态与生命周期，定期采集 CPU 和 GPU 利用率，
并在停止时把 min/max/mean/p05/p25/p50/p75/p95/p99 等统计量导出为 Prometheus gauge。
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import psutil
import pynvml
from prometheus_client import CollectorRegistry, Gauge

logger = logging.getLogger(__name__)

# 阈值：当某个进程的 CPU 利用率一旦超过该阈值，
# 它就会在本次运行剩余时间内持续被跟踪。
# 这样可以自动捕捉高占用进程，而不必手工维护待监控进程名单。
TRACK_THRESHOLD_PCT = 50.0

# 需要忽略的进程，例如 `nvidia-smi` 可能只是由 pynvml 查询间接触发。
IGNORED_PROCESSES = {"nvidia-smi"}


# 资源采样周期，单位秒。
SAMPLE_INTERVAL_DEFAULT = 5.0


@dataclass
class GPUMetrics:
    """保存单张 GPU 的结构化采样结果。"""

    gpu_id: int
    utilization: list[float] = field(default_factory=list)
    memory_used_bytes: list[float] = field(default_factory=list)
    memory_total_bytes: Optional[float] = None  # 每张 GPU 的总显存固定不变，只需记录一次。


class ResourceSampler:
    """带完整生命周期管理的资源采样器。

    使用方式：
        `sampler = ResourceSampler()`
        `await sampler.start(interval=1.0)`
        `# ... 运行仿真 ...`
        `await sampler.stop()`
        `sampler.export_to(registry)`
    """

    def __init__(self) -> None:
        """
        功能: 保存资源采样后台任务、NVML 状态和缓存结构，用于周期性采集进程与 GPU 遥测数据。
        
        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self._task: Optional[asyncio.Task[None]] = None
        self._nvml_initialized: bool = False

        # 进程 CPU 采样：name -> CPU 百分比样本列表。
        # 进程只要超过一次阈值，就会在余下运行期间持续被记录。
        self._process_samples: dict[str, list[float]] = defaultdict(list)

        # 为了准确计算 CPU 增量，需要跨采样周期复用同一个 psutil.Process 对象。
        # 映射关系为 pid -> (psutil.Process, name)。
        self._process_cache: dict[int, tuple[psutil.Process, str]] = {}

        # GPU 采样：gpu_id -> GPUMetrics。
        self._gpu_metrics: dict[int, GPUMetrics] = {}

    def _get_process_name(self, proc: psutil.Process) -> str:
        """从进程对象中提取更适合展示的进程名称。"""
        try:
            cmdline = proc.cmdline()
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            cmdline = []

        if not cmdline:
            try:
                return proc.name()
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                return f"pid_{proc.pid}"

        exe = Path(cmdline[0]).name
        # 对 Python 进程优先展示脚本名或模块名，而不是统一显示 python/python3。
        if exe in ("python", "python3") and len(cmdline) > 1:
            # 兼容 `python -m module_name` 的启动方式。
            if cmdline[1] == "-m" and len(cmdline) > 2:
                # 保留完整模块路径，例如 `alpasim_runtime.worker.main`。
                return cmdline[2]
            return Path(cmdline[1]).stem
        return exe

    def _sample_processes(self) -> None:
        """采样已跟踪进程的 CPU，并发现新的高占用进程。"""
        # 记录当前存活的 PID，后续用来清理已经退出的缓存进程。
        current_pids = set()

        for proc in psutil.process_iter():
            try:
                pid = proc.pid
                current_pids.add(pid)

                # 先看该 PID 是否已有缓存的 Process 对象。
                if pid in self._process_cache:
                    cached_proc, name = self._process_cache[pid]
                    try:
                        cpu = cached_proc.cpu_percent(interval=None)
                    except (
                        psutil.NoSuchProcess,
                        psutil.AccessDenied,
                        psutil.ZombieProcess,
                    ):
                        # 进程已退出，移除缓存。
                        del self._process_cache[pid]
                        continue

                else:
                    # 新进程首次出现时，创建并缓存一个稳定的 Process 对象。
                    name = self._get_process_name(proc)
                    # 先做一次 prime，第一次 cpu_percent 调用只初始化内部状态。
                    try:
                        proc.cpu_percent(interval=None)
                    except (
                        psutil.NoSuchProcess,
                        psutil.AccessDenied,
                        psutil.ZombieProcess,
                    ):
                        continue
                    # 缓存起来，下一轮采样时才能获得有效增量值。
                    self._process_cache[pid] = (proc, name)
                    continue  # 当前这一轮跳过，等待下一次采样再记录。

                if cpu is None or name in IGNORED_PROCESSES:
                    continue

                # 若进程已被纳入跟踪，或本轮首次超过阈值，则记录样本。
                if cpu >= TRACK_THRESHOLD_PCT or name in self._process_samples:
                    self._process_samples[name].append(cpu)

            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass

        # 清理已经终止的进程缓存。
        terminated_pids = set(self._process_cache.keys()) - current_pids
        for pid in terminated_pids:
            del self._process_cache[pid]

    def _sample_gpus(self) -> None:
        """采样 GPU 利用率与显存使用情况。"""
        if not self._nvml_initialized:
            return

        try:
            for i in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)

                if i not in self._gpu_metrics:
                    self._gpu_metrics[i] = GPUMetrics(gpu_id=i)

                self._gpu_metrics[i].utilization.append(util.gpu)
                self._gpu_metrics[i].memory_used_bytes.append(mem.used)
                # 总显存对每张 GPU 是固定值，只需要写入一次。
                if self._gpu_metrics[i].memory_total_bytes is None:
                    self._gpu_metrics[i].memory_total_bytes = float(mem.total)
        except pynvml.NVMLError:
            pass

    async def _sample_loop(self, interval: float) -> None:
        """按固定周期后台采样 CPU 和 GPU 资源。"""
        # 第一次采样只用于填充进程缓存并初始化 cpu_percent 的内部状态。
        self._sample_processes()
        await asyncio.sleep(interval)

        while True:
            self._sample_processes()
            self._sample_gpus()
            await asyncio.sleep(interval)

    async def start(self, interval: float = SAMPLE_INTERVAL_DEFAULT) -> None:
        """启动后台资源采样任务。"""
        # 若环境支持，则先初始化 NVML 以启用 GPU 监控。
        try:
            pynvml.nvmlInit()
            gpu_count = pynvml.nvmlDeviceGetCount()
            self._nvml_initialized = True
            logger.info(f"GPU monitoring initialized: {gpu_count} GPU(s) detected")
        except pynvml.NVMLError as e:
            logger.warning(f"Failed to initialize NVML for GPU monitoring: {e}")

        self._task = asyncio.create_task(self._sample_loop(interval))

    async def stop(self) -> None:
        """停止后台采样任务并回收底层资源。"""
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        # 关闭 NVML，释放 GPU 监控资源。
        if self._nvml_initialized:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass
            self._nvml_initialized = False

    @staticmethod
    def _compute_summary_stats(samples: list[float]) -> Optional[dict[str, float]]:
        """根据采样序列计算汇总统计；若没有样本则返回 `None`。"""
        if not samples:
            return None
        arr = np.array(samples)
        return {
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "p05": float(np.percentile(arr, 5)),
            "p25": float(np.percentile(arr, 25)),
            "p50": float(np.percentile(arr, 50)),
            "p75": float(np.percentile(arr, 75)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
        }

    def export_to(self, registry: CollectorRegistry) -> None:
        """把汇总统计写入给定的 Prometheus registry。"""
        # CPU 使用一个 gauge，通过 `name` 和 `stat` 标签区分进程与统计项。
        if self._process_samples:
            cpu_gauge = Gauge(
                "process_cpu_utilization",
                "CPU utilization summary statistics",
                ["name", "stat"],
                registry=registry,
            )

            for proc_name, samples in self._process_samples.items():
                stats = self._compute_summary_stats(samples)
                if stats is None:
                    continue
                for stat_name, stat_value in stats.items():
                    cpu_gauge.labels(name=proc_name, stat=stat_name).set(stat_value)

            logger.debug(
                f"Exported CPU metrics for {len(self._process_samples)} processes"
            )
        else:
            logger.debug("No CPU metrics to export")

        # GPU gauges: utilization and memory with gpu + stat labels
        if self._gpu_metrics:
            logger.info(f"Exporting GPU metrics for {len(self._gpu_metrics)} GPU(s)")
            gpu_util_gauge = Gauge(
                "gpu_utilization",
                "GPU utilization summary statistics",
                ["gpu", "stat"],
                registry=registry,
            )
            gpu_mem_gauge = Gauge(
                "gpu_memory_used_bytes",
                "GPU memory usage summary statistics",
                ["gpu", "stat"],
                registry=registry,
            )
            gpu_mem_total_gauge = Gauge(
                "gpu_memory_total_bytes",
                "Total GPU memory available",
                ["gpu"],
                registry=registry,
            )

            for gpu_id, metrics in self._gpu_metrics.items():
                gpu_label = str(gpu_id)

                util_stats = self._compute_summary_stats(metrics.utilization)
                if util_stats:
                    for stat_name, stat_value in util_stats.items():
                        gpu_util_gauge.labels(gpu=gpu_label, stat=stat_name).set(
                            stat_value
                        )

                mem_stats = self._compute_summary_stats(metrics.memory_used_bytes)
                if mem_stats:
                    for stat_name, stat_value in mem_stats.items():
                        gpu_mem_gauge.labels(gpu=gpu_label, stat=stat_name).set(
                            stat_value
                        )

                if metrics.memory_total_bytes is not None:
                    gpu_mem_total_gauge.labels(gpu=gpu_label).set(
                        metrics.memory_total_bytes
                    )
        else:
            if self._nvml_initialized:
                logger.warning(
                    "No GPU samples collected despite NVML being initialized"
                )
            else:
                logger.debug("No GPU metrics to export (NVML not initialized)")
