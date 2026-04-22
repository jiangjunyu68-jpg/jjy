# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
从 Prometheus `.prom` 指标文件生成性能分析图。

模块会把 runtime 运行过程中采集到的 RPC、rollout、step 以及主机资源指标
整理成 3x3 图表网格，便于从一次实验日志中同时观察：
1. RPC 耗时直方图
2. RPC 阻塞时间直方图
3. RPC 队列深度直方图
4. rollout 耗时直方图
5. step 耗时直方图
6. 服务部署配置摘要
7. CPU 利用率箱线图
8. GPU 利用率箱线图
9. GPU 显存占用箱线图
"""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns
import yaml
from prometheus_client.metrics_core import Metric
from prometheus_client.parser import text_string_to_metric_families

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", palette="deep")


# 按服务挑选需要重点展示的 RPC 方法。
METHODS_TO_PLOT = {
    "controller": ["run_controller_and_vehicle"],
    "driver": [
        "drive",
        "submit_egomotion_observation",
        "submit_image_observation",
        "submit_route",
    ],
    "physics": ["ground_intersection"],
    "sensorsim": ["render_rgb"],
}


# --- Prometheus 解析 ---


@dataclass
class HistogramData:
    """保存从 Prometheus 直方图样本中整理出的桶分布与汇总统计。"""

    name: str
    labels: dict[str, str]
    buckets: list[tuple[float, int]]  # (le, cumulative_count)
    sum: float
    count: int


@dataclass
class GaugeData:
    """保存从 Prometheus gauge 指标中解析出的标签和值。"""

    name: str
    labels: dict[str, str]
    value: float


def _load_prometheus_file(path: Path) -> Iterator[Metric]:
    """读取 `.prom` 文本文件，并逐个产出解析后的指标族。"""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    yield from text_string_to_metric_families(text)


def _extract_histograms(path: Path) -> list[HistogramData]:
    """从 `.prom` 文件中提取所有直方图指标，并按标签组合重新聚合。"""
    results = []

    for family in _load_prometheus_file(path):
        if family.type != "histogram":
            continue

        # 以除 `le` 外的标签组合作为键，把同一组 histogram bucket/sum/count 合并。
        by_labels: dict[tuple, dict] = {}

        for sample in family.samples:
            # `le` 是桶上界标签，不参与区分一条 histogram 序列本身。
            labels = {k: v for k, v in sample.labels.items() if k != "le"}
            key = tuple(sorted(labels.items()))

            if key not in by_labels:
                by_labels[key] = {
                    "labels": labels,
                    "buckets": [],
                    "sum": 0.0,
                    "count": 0,
                }

            if sample.name.endswith("_bucket"):
                le = float(sample.labels.get("le", "inf"))
                by_labels[key]["buckets"].append((le, int(sample.value)))
            elif sample.name.endswith("_sum"):
                by_labels[key]["sum"] = sample.value
            elif sample.name.endswith("_count"):
                by_labels[key]["count"] = int(sample.value)

        for data in by_labels.values():
            results.append(
                HistogramData(
                    name=family.name,
                    labels=data["labels"],
                    buckets=sorted(data["buckets"]),
                    sum=data["sum"],
                    count=data["count"],
                )
            )

    return results


def _extract_gauges(path: Path) -> list[GaugeData]:
    """从 `.prom` 文件中提取所有 gauge 指标。"""
    results = []

    for family in _load_prometheus_file(path):
        if family.type != "gauge":
            continue

        for sample in family.samples:
            results.append(
                GaugeData(
                    name=family.name,
                    labels=dict(sample.labels),
                    value=sample.value,
                )
            )

    return results


# --- 构建 DataFrame ---


def _build_histograms_dataframe(histograms: list[HistogramData]) -> pl.DataFrame:
    """把直方图样本展开成 Polars 表，并计算每个桶的独立计数。"""
    # 先收集所有出现过的标签键，后面为每条记录补齐统一列结构。
    all_label_keys: set[str] = set()
    for h in histograms:
        all_label_keys.update(h.labels.keys())

    # 把每个 histogram 的桶展开成逐行记录，便于后续筛选和绘图。
    rows = []
    for h in histograms:
        for bucket_le, bucket_count in h.buckets:
            row: dict[str, Any] = {
                "metric": h.name,
                "bucket_le": bucket_le,
                "bucket_count": bucket_count,
                "sum": h.sum,
                "count": h.count,
            }
            for key in all_label_keys:
                row[key] = h.labels.get(key)
            rows.append(row)

    df = pl.DataFrame(rows, infer_schema_length=None)

    # 同时保留数值型桶上界和展示用字符串：
    # 前者用于排序/裁剪，后者用于绘图时避免 matplotlib 把类别标签当作浮点数解析。
    df = df.with_columns(
        pl.col("bucket_le").alias("bucket_le_num"),
        pl.col("bucket_le")
        .map_elements(lambda x: f" {x}", return_dtype=pl.Utf8)
        .alias("bucket_le"),
    )

    # Prometheus histogram 的 bucket 计数是累计值，这里对同组相邻桶做差，
    # 还原出每个桶自己的样本数。
    # 先按数值型桶上界排序，保证差分顺序正确。
    sort_cols = ["metric", "service", "method", "worker_id", "bucket_le_num"]
    # 不同指标标签集合不同，只保留当前表里确实存在的列。
    sort_cols = [c for c in sort_cols if c in df.columns]
    group_cols = [c for c in sort_cols if c != "bucket_le_num"]

    df = df.sort(sort_cols).with_columns(
        pl.col("bucket_count")
        .diff()
        .over(group_cols)
        .fill_null(pl.col("bucket_count"))
        .alias("per_bucket_count")
    )

    return df


def _build_gauges_dataframe(gauges: list[GaugeData]) -> pl.DataFrame:
    """把 gauge 指标整理成统一列结构的 Polars 表。"""
    # 先收集所有标签键，保证不同 gauge 可以落到同一张表里。
    all_label_keys: set[str] = set()
    for g in gauges:
        all_label_keys.update(g.labels.keys())

    # 每个 gauge sample 展开成一行，标签列直接写入对应字段。
    rows = []
    for g in gauges:
        row: dict[str, Any] = {
            "metric": g.name,
            "value": g.value,
        }
        for key in all_label_keys:
            row[key] = g.labels.get(key)
        rows.append(row)

    df = pl.DataFrame(rows, infer_schema_length=None)

    # 过滤 Prometheus client 自动生成的 `*_created` 指标，避免干扰统计图。
    df = df.filter(
        ~pl.col("metric").is_in(
            [
                "rpc_duration_seconds_created",
                "rpc_blocking_seconds_created",
                "rpc_queue_depth_at_start_created",
                "rollout_duration_seconds_created",
                "step_duration_seconds_created",
            ]
        )
    )

    return df


# --- 绘图辅助函数 ---


def _normalize_histogram_by_hue(df: pl.DataFrame, hue_col: str | None) -> pl.DataFrame:
    """按 hue 分组对直方图计数归一化，使每组总和为 1。

    Args:
        df: 包含直方图桶计数的表。
        hue_col: 归一化时的分组列；为 `None` 时按整张表统一归一化。
    Returns:
        归一化后的直方图数据表。
    """
    if df.is_empty():
        return df

    if hue_col is None:
        # 不区分 hue 时，直接用整张表的总计数归一化。
        total = df["per_bucket_count"].sum()
        if total > 0:
            return df.with_columns(
                (pl.col("per_bucket_count") / total).alias("per_bucket_count")
            )
        return df

    # 对每个 hue 分组分别求和并归一化，这样不同服务/方法之间更容易横向比较。
    return df.with_columns(
        (
            pl.col("per_bucket_count") / pl.col("per_bucket_count").sum().over(hue_col)
        ).alias("per_bucket_count")
    )


def _plot_cpu_boxplots(ax: plt.Axes, gauges_df: pl.DataFrame) -> None:
    """根据预聚合统计量绘制 CPU 利用率箱线图。"""
    cpu_stats = gauges_df.filter(pl.col("metric") == "process_cpu_utilization")

    if cpu_stats.is_empty() or "name" not in cpu_stats.columns:
        ax.text(
            0.5, 0.5, "No CPU data", ha="center", va="center", transform=ax.transAxes
        )
        ax.set_ylabel("CPU Utilization")
        return

    names = cpu_stats["name"].unique()
    plotted_names = []
    boxes = []

    for name in names:
        s = {
            row["stat"]: row["value"]
            for row in cpu_stats.filter(pl.col("name") == name).to_dicts()
        }
        if not s or s.get("mean", 0) < 50:
            continue
        plotted_names.append(name)
        box_stat = dict(
            whislo=s.get("p05", 0),
            q1=s.get("p25", 0),
            med=s.get("p50", 0),
            q3=s.get("p75", 0),
            whishi=s.get("p95", 0),
            mean=s.get("mean", 0),
            fliers=[s.get("min", 0), s.get("max", 0)],
        )
        boxes.append(box_stat)

    if not boxes:
        ax.text(
            0.5, 0.5, "No CPU data", ha="center", va="center", transform=ax.transAxes
        )
        ax.set_ylabel("CPU Utilization (%)")
        return

    bp = ax.bxp(boxes, showmeans=True, meanline=True, patch_artist=True)
    for box in bp["boxes"]:
        box.set(facecolor="steelblue", alpha=0.7)
    for mean in bp["means"]:
        mean.set(color="red", linestyle="--", linewidth=2)

    ax.set_ylabel("CPU Utilization (%)")
    ax.set_xticklabels(plotted_names, rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)


def _plot_gpu_boxplots(
    ax_util: plt.Axes, ax_mem: plt.Axes, gauges_df: pl.DataFrame
) -> None:
    """根据预聚合统计量绘制 GPU 利用率与显存占用箱线图。"""
    gpu_memory_stats = gauges_df.filter(pl.col("metric") == "gpu_memory_used_bytes")
    gpu_util_stats = gauges_df.filter(pl.col("metric") == "gpu_utilization")
    gpu_memory_total = gauges_df.filter(pl.col("metric") == "gpu_memory_total_bytes")

    if gpu_memory_stats.is_empty() or "gpu" not in gpu_memory_stats.columns:
        ax_util.text(
            0.5,
            0.5,
            "No GPU data",
            ha="center",
            va="center",
            transform=ax_util.transAxes,
        )
        ax_mem.text(
            0.5,
            0.5,
            "No GPU data",
            ha="center",
            va="center",
            transform=ax_mem.transAxes,
        )
        ax_util.set_ylabel("GPU Utilization (%)")
        ax_mem.set_ylabel("GPU Memory Used (GB)")
        return

    gpus = sorted(gpu_memory_stats["gpu"].unique())
    plotted_labels = [f"GPU {gpu}" for gpu in gpus]

    bytes_to_gb = 1024**3

    # 记录每张 GPU 的总显存，用于在显存图上画参考上限线。
    total_memory_by_gpu = {}
    if not gpu_memory_total.is_empty() and "gpu" in gpu_memory_total.columns:
        for row in gpu_memory_total.to_dicts():
            total_memory_by_gpu[row["gpu"]] = row["value"] / bytes_to_gb

    # 绘制显存占用箱线图。
    memory_boxes = []
    for gpu in gpus:
        s = {
            row["stat"]: row["value"]
            for row in gpu_memory_stats.filter(pl.col("gpu") == gpu).to_dicts()
        }
        box_stat = dict(
            whislo=s.get("p05", 0) / bytes_to_gb,
            q1=s.get("p25", 0) / bytes_to_gb,
            med=s.get("p50", 0) / bytes_to_gb,
            q3=s.get("p75", 0) / bytes_to_gb,
            whishi=s.get("p95", 0) / bytes_to_gb,
            mean=s.get("mean", 0) / bytes_to_gb,
            fliers=[s.get("min", 0) / bytes_to_gb, s.get("max", 0) / bytes_to_gb],
        )
        memory_boxes.append(box_stat)

    if memory_boxes:
        bp1 = ax_mem.bxp(memory_boxes, showmeans=True, meanline=True, patch_artist=True)
        for box in bp1["boxes"]:
            box.set(facecolor="seagreen", alpha=0.7)
        for mean in bp1["means"]:
            mean.set(color="red", linestyle="--", linewidth=2)
        ax_mem.set_xticklabels(plotted_labels)

        # 画出总显存上限参考线，便于判断显存是否接近打满。
        if total_memory_by_gpu:
            # 这里取所有 GPU 中最大的总显存作为统一参考线。
            max_total_gb = max(total_memory_by_gpu.values())
            ax_mem.axhline(
                y=max_total_gb,
                color="darkred",
                linestyle=":",
                linewidth=2,
                label=f"Total: {max_total_gb:.1f} GB",
            )
            ax_mem.legend(loc="upper right", fontsize=8)

    ax_mem.set_ylabel("GPU Memory Used (GB)")
    ax_mem.grid(axis="y", alpha=0.3)

    # 绘制 GPU 利用率箱线图。
    util_boxes = []
    for gpu in gpus:
        s = {
            row["stat"]: row["value"]
            for row in gpu_util_stats.filter(pl.col("gpu") == gpu).to_dicts()
        }
        box_stat = dict(
            whislo=s.get("p05", 0),
            q1=s.get("p25", 0),
            med=s.get("p50", 0),
            q3=s.get("p75", 0),
            whishi=s.get("p95", 0),
            mean=s.get("mean", 0),
            fliers=[s.get("min", 0), s.get("max", 0)],
        )
        util_boxes.append(box_stat)

    if util_boxes:
        bp2 = ax_util.bxp(util_boxes, showmeans=True, meanline=True, patch_artist=True)
        for box in bp2["boxes"]:
            box.set(facecolor="steelblue", alpha=0.7)
        for mean in bp2["means"]:
            mean.set(color="red", linestyle="--", linewidth=2)
        ax_util.set_xticklabels(plotted_labels)
    ax_util.set_ylabel("GPU Utilization (%)")
    ax_util.grid(axis="y", alpha=0.3)


def _compute_summary_stats(gauges_df: pl.DataFrame) -> tuple[float, float]:
    """从 gauge 指标中计算整次实验的摘要统计量。"""
    # 不同实验的标签列可能不完全一致，这里只按当前表已有的列分组。
    group_cols = ["metric", "method", "service", "name", "gpu", "stat"]
    existing_cols = [c for c in group_cols if c in gauges_df.columns]
    gauges_avg = gauges_df.group_by(existing_cols, maintain_order=True).agg(
        pl.col("value").mean().alias("avg_value"),
        pl.col("value").sum().alias("sum"),
    )

    gauge_avg = {row["metric"]: row["avg_value"] for row in gauges_avg.to_dicts()}
    gauge_sum = {row["metric"]: row["sum"] for row in gauges_avg.to_dicts()}

    # 计算平均每个 rollout 覆盖的仿真秒数。
    total_seconds = gauge_avg.get("simulation_total_seconds", 0)
    rollout_count = gauge_sum.get("simulation_rollout_count", 1)
    sim_seconds_per_rollout = total_seconds / rollout_count if rollout_count else 0

    # 计算 event loop 在 idle/work/poll 三种状态中的空闲占比。
    idle_time = gauge_avg.get("event_loop_idle_seconds_total", 0)
    work_time = gauge_avg.get("event_loop_work_seconds_total", 0)
    poll_time = gauge_avg.get("event_loop_poll_seconds_total", 0)
    total_time = idle_time + work_time + poll_time
    idle_percentage = idle_time / total_time if total_time > 0 else 0

    return idle_percentage, sim_seconds_per_rollout


def _load_service_config(metrics_path: Path) -> dict[str, dict[str, Any]] | None:
    """从 `wizard-config.yaml` 中读取服务部署配置摘要。

    Args:
        metrics_path: `metrics.prom` 文件路径。

    Returns:
        服务名到配置摘要的映射；配置不存在时返回 `None`。
    """
    # metrics 文件位于 `<log_dir>/telemetry/metrics.prom`，因此回退两级即可找到 wizard 配置。
    config_path = metrics_path.parent.parent / "wizard-config.yaml"

    try:
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as e:
        logger.warning(
            "Failed to load wizard_config.yaml from %s: %s", config_path.absolute(), e
        )
        return None

    if not config:
        return None

    services_config = config.get("services", {})
    runtime_config = config.get("runtime", {})
    endpoints_config = runtime_config.get("endpoints", {})

    result = {}
    for service_name in ["sensorsim", "driver", "physics", "controller", "trafficsim"]:
        svc = services_config.get(service_name, {})
        endpoint = endpoints_config.get(service_name, {})

        gpus = svc.get("gpus")
        # `nr_gpus` 表示该服务实例可见的 GPU 数；CPU-only 服务用 1 表示单资源槽位。
        if isinstance(gpus, list):
            nr_gpus = len(gpus)
        elif gpus is None:
            nr_gpus = 1  # CPU-only service like controller
        else:
            nr_gpus = 0

        replicas = svc.get("replicas_per_container", 1)
        concurrent = endpoint.get("n_concurrent_rollouts", 1)
        skip = endpoint.get("skip", False)

        result[service_name] = {
            "nr_gpus": nr_gpus,
            "replicas_per_container": replicas,
            "n_concurrent_rollouts": concurrent,
            "skip": skip,
            "total": nr_gpus * replicas * concurrent,
        }

    return result


def _plot_service_config(ax: plt.Axes, metrics_path: Path) -> None:
    """在指定坐标轴中绘制服务并发配置摘要表。"""
    config = _load_service_config(metrics_path)

    if config is None:
        ax.text(
            0.5,
            0.5,
            "No wizard_config.yaml found",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=10,
            family="monospace",
        )
        ax.axis("off")
        return

    service_abbrevs = {
        "sensorsim": "SENS",
        "driver": "DRIV",
        "physics": "PHYS",
        "controller": "CONT",
        "trafficsim": "TRAF",
    }

    # 把 wizard 配置整理成表格数据，展示服务并发度与资源规模。
    col_labels = ["Service", "GPUs", "Replicas", "Concurrent", "Total"]
    table_data = []

    for service_name, abbrev in service_abbrevs.items():
        svc = config.get(service_name, {})
        if svc.get("skip", False):
            table_data.append([abbrev, "-", "-", "-", "(skipped)"])
        else:
            nr_gpus = svc.get("nr_gpus", 0)
            replicas = svc.get("replicas_per_container", 0)
            concurrent = svc.get("n_concurrent_rollouts", 0)
            total = svc.get("total", 0)
            table_data.append(
                [abbrev, str(nr_gpus), str(replicas), str(concurrent), str(total)]
            )

    ax.axis("off")
    ax.set_title(
        "Service Configuration and \n number of parallel rollouts",
        fontsize=11,
        fontweight="bold",
        loc="center",
        y=0.80,
    )

    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.4)

    # 设置表头样式。
    for col_idx in range(len(col_labels)):
        table[(0, col_idx)].set_facecolor("#d0d0d0")
        table[(0, col_idx)].set_text_props(fontweight="bold")

    # 数据行沿用与图例一致的浅麦色背景，增强整张图的视觉统一性。
    for row_idx in range(1, len(table_data) + 1):
        for col_idx in range(len(col_labels)):
            table[(row_idx, col_idx)].set_facecolor("wheat")


# --- 主绘图入口 ---


def generate_metrics_plot(
    metrics_path: Path, output_path: Path | None = None, run_name: str | None = None
) -> Path:
    """
    从 Prometheus `.prom` 文件生成综合指标分析图。

    Args:
        metrics_path: 合并后的 `metrics.prom` 文件路径。
        output_path: 输出 PNG 路径；为空时默认写到 `metrics_path.parent / "metrics_plot.png"`。

    Returns:
        生成后的 PNG 文件路径。
    """
    if output_path is None:
        output_path = metrics_path.parent / "metrics_plot.png"

    logger.info("Loading metrics from: %s", metrics_path)
    histograms = _extract_histograms(metrics_path)
    gauges = _extract_gauges(metrics_path)

    if not histograms and not gauges:
        logger.warning("No metrics found in file")
        return output_path

    histograms_df = _build_histograms_dataframe(histograms)
    gauges_df = _build_gauges_dataframe(gauges)

    # 从资源与运行时指标中提炼摘要统计，写入整张图的总标题。
    idle_percentage, sim_seconds_per_rollout = _compute_summary_stats(gauges_df)

    # 统一配置整张图的字体、图例和画布尺寸。
    plt.rcParams["figure.figsize"] = (16, 12)
    plt.rcParams["font.size"] = 10
    plt.rcParams["font.family"] = "monospace"
    plt.rcParams["legend.facecolor"] = "wheat"
    plt.rcParams["legend.edgecolor"] = "black"
    plt.rcParams["legend.framealpha"] = 0.7
    plt.rcParams["legend.fontsize"] = 8

    # 只保留前面定义的关键 RPC 方法，避免图中过多方法混在一起。
    all_methods = [m for methods in METHODS_TO_PLOT.values() for m in methods]

    # 为不同子图预先筛出对应指标。
    df_duration = histograms_df.filter(
        pl.col("metric") == "rpc_duration_seconds",
        (
            pl.col("method").is_in(all_methods)
            if "method" in histograms_df.columns
            else True
        ),
    )
    df_blocking = histograms_df.filter(
        pl.col("metric") == "rpc_blocking_seconds",
        (
            pl.col("method").is_in(all_methods)
            if "method" in histograms_df.columns
            else True
        ),
    )

    # 创建 3x3 子图网格。
    fig, axs = plt.subplots(ncols=3, nrows=3, figsize=(16, 12))
    axs = axs.flatten()

    # 子图 0：RPC 耗时分布。
    ax = axs[0]
    hue_col = "method" if "method" in df_duration.columns else None
    df_duration_norm = _normalize_histogram_by_hue(df_duration, hue_col)
    if sns and not df_duration_norm.is_empty():
        sns.barplot(
            data=df_duration_norm.to_pandas(),
            y="per_bucket_count",
            x="bucket_le",
            hue=hue_col,
            dodge=True,
            errorbar=None,
            ax=ax,
        )
        if ax.get_legend():
            ax.get_legend().remove()
    ax.set_ylabel("RPC Duration (s)")
    ax.set_xlabel("")

    # 子图 1：RPC 阻塞时间分布。
    ax = axs[1]
    hue_col = "method" if "method" in df_blocking.columns else None
    df_blocking_norm = _normalize_histogram_by_hue(df_blocking, hue_col)
    if sns and not df_blocking_norm.is_empty():
        sns.barplot(
            data=df_blocking_norm.to_pandas(),
            y="per_bucket_count",
            x="bucket_le",
            hue=hue_col,
            dodge=True,
            errorbar=None,
            ax=ax,
        )
    ax.set_ylabel("RPC Blocking (s)")
    ax.set_xlabel("")

    # 子图 2：RPC 入队时的队列深度分布。
    ax = axs[2]
    queue_depth_df = histograms_df.filter(
        pl.col("metric") == "rpc_queue_depth_at_start"
    )
    hue_col = "service" if "service" in queue_depth_df.columns else None
    queue_depth_norm = _normalize_histogram_by_hue(queue_depth_df, hue_col)
    if sns and not queue_depth_norm.is_empty():
        sns.barplot(
            data=queue_depth_norm.to_pandas(),
            x="bucket_le",
            y="per_bucket_count",
            hue=hue_col,
            ax=ax,
        )
    ax.set_ylabel("RPC Queue Depth (count)")
    ax.set_xlabel("")

    # 子图 3：rollout 总耗时分布。
    ax = axs[3]
    rollout_df = histograms_df.filter(pl.col("metric") == "rollout_duration_seconds")
    if not rollout_df.is_empty():
        # 只保留最后一个非零桶之前的数据，避免尾部大量空桶把横轴拉得过长。
        max_nonzero = (
            rollout_df.filter(pl.col("per_bucket_count") > 0)
            .select(pl.col("bucket_le_num").max())
            .item()
        )
        if max_nonzero is not None and math.isfinite(max_nonzero):
            rollout_df = rollout_df.filter(pl.col("bucket_le_num") <= max_nonzero)

        sns.barplot(
            data=rollout_df.to_pandas(),
            x="bucket_le",
            y="per_bucket_count",
            ax=ax,
            errorbar=None,
            color="grey",
        )

        # 类别轴标签过多时做抽样显示，避免横轴完全重叠。
        num_bars = rollout_df.height
        max_labels = 10
        if num_bars > max_labels:
            every_nth_label = max(1, num_bars // max_labels)
            for idx, label in enumerate(ax.xaxis.get_ticklabels()):
                if (idx + 1) % every_nth_label != 0:
                    label.set_visible(False)
    ax.set_ylabel("Rollout Duration (s)")
    ax.set_xlabel("")
    # 横轴刻度位置本身是类别索引，这里格式化为整数显示。
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x)}"))

    # 子图 4：单步 step 耗时分布。
    ax = axs[4]
    step_df = histograms_df.filter(pl.col("metric") == "step_duration_seconds")
    if sns and not step_df.is_empty():
        sns.barplot(
            data=step_df.to_pandas(),
            x="bucket_le",
            y="per_bucket_count",
            ax=ax,
            color="grey",
        )
    ax.set_ylabel("Step Duration (s)")
    ax.set_xlabel("")

    # 子图 5：服务部署与并发配置摘要。
    _plot_service_config(axs[5], metrics_path)

    # 子图 6：CPU 利用率箱线图。
    _plot_cpu_boxplots(axs[6], gauges_df)

    # 子图 7-8：GPU 利用率与显存箱线图。
    _plot_gpu_boxplots(axs[7], axs[8], gauges_df)

    # 统一隐藏 x 轴标题并旋转刻度标签，避免文字重叠。
    for ax in axs:
        ax.set_xlabel("")

        for label in ax.get_xticklabels():
            label.set_rotation(45)
            label.set_ha("right")

    run_name = run_name or "Unknown Run"
    # 在总标题中补充 event loop 空闲占比和单 rollout 仿真时长。
    fig.suptitle(
        (
            f"Run: {run_name}"
            f" - Async worker idle percentage: {idle_percentage:.2%}, "
            f"Sim seconds per rollout: {sim_seconds_per_rollout:.2f}"
        ),
        fontsize=16,
    )
    plt.subplots_adjust(top=0.93)

    # 输出图片并释放 matplotlib 资源。
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info("Metrics plot saved to: %s", output_path)
    return output_path
