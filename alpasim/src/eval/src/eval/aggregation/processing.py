# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

import hashlib
import logging
import os
import pathlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns
import seaborn_polars as snl
from rich.console import Console
from rich.table import Table

from eval.aggregation.modifiers import (
    AddCombinedEvent,
    MetricAggregationModifiers,
    RemoveTimestepsAfterEvent,
    RemoveTrajectoryWithEvent,
    get_removed_rows,
)
from eval.data import AggregationType

logger = logging.getLogger(__name__)

DEFAULT_MODIFIERS = [
    AddCombinedEvent(
        event=(pl.col("collision_any") > 0.0) | (pl.col("offroad") > 0.0),
        name="offroad_or_collision",
        time_aggregation="max",
    ),
    AddCombinedEvent(
        event=(pl.col("collision_front") > 0.0) | (pl.col("collision_lateral") > 0),
        name="collision_at_fault",
        time_aggregation="max",
    ),
    AddCombinedEvent(
        event=(pl.col("collision_at_fault") > 0.0) | (pl.col("offroad") > 0.0),
        name="offroad_or_collision_at_fault",
        time_aggregation="max",
    ),
    AddCombinedEvent(
        event=(
            pl.col("timestamps_us")
            - pl.col("timestamps_us").min().over("trajectory_uid")
        )
        / 20e6,
        name="duration_frac_20s",
        time_aggregation="last",
    ),
    RemoveTrajectoryWithEvent(pl.col("img_is_black") > 0.0),
    RemoveTimestepsAfterEvent(pl.col("offroad_or_collision") > 0.0),
]


def _combine_run_uuids_deterministically(run_uuids: pl.Series) -> str:
    """
    功能: 调用 `encode, hexdigest, str` 对输入数据做处理，并返回调用 `hexdigest` 得到的结果。
    
    输入:
        run_uuids: 类型为 `pl.Series` 的输入参数。
    输出:
        返回类型为 `str` 的处理结果。
    """
    normalized = [
        str(run_uuid) for run_uuid in run_uuids.drop_nulls().unique().sort().to_list()
    ]
    payload = "\x1f".join(normalized).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def add_rollout_and_trajectory_uids(
    df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """给逐时间步指标表补充 rollout_uid 和 trajectory_uid。

    其中 `rollout_uid` 不是原始的 `rollout_id`，而是跨 scene 唯一的 rollout 标识。
    当同一个 run 下存在多个 rollout 时，可以把它们视作独立仿真实验来计算标准差等统计量。

    `trajectory_uid` 则在 scene 和 run 两个维度上都保持唯一，主要用于本脚本内部的
    group-by 和 join 操作，最终结果对终端用户通常不直接暴露。

    返回:
        `combined_per_timestep_df`: 补充了 UID 后的逐时间步指标表。
        `trajectory_uid_df`: 保存 trajectory_uid、rollout_uid 及相关元信息的辅助表，
        便于后续在聚合完成后再把 run 名称等字段 join 回来。
    """
    df = df.with_columns(
        # 同一个 run 内，不同 scene 若对应同一 rollout，会共享同一个 rollout_uid。
        # 这样就能在 clip 平均后，继续按 rollout 维度计算标准差。
        # 注意：这里故意不包含 batch_id，因为它只区分作业，不代表不同 rollout。
        pl.concat_str(["run_uuid", "rollout_id"], separator="_").alias("rollout_uid"),
        # trajectory_uid 在所有 scene 与 run 中都保持唯一。
        pl.concat_str(
            ["run_uuid", "clipgt_id", "batch_id", "rollout_id"], separator="_"
        ).alias("trajectory_uid"),
    ).with_columns(
        pl.col("rollout_uid").rank("dense").over("clipgt_id").alias("rollout_uid"),
    )

    trajectory_uid_df = df.select(
        pl.col("trajectory_uid"),
        pl.col("rollout_uid"),
        pl.col("run_name"),
        pl.col("run_uuid"),
        pl.col("clipgt_id"),
        pl.col("batch_id"),
        pl.col("rollout_id"),
    ).unique()

    df = df.drop(
        ["run_name", "run_uuid", "clipgt_id", "batch_id", "rollout_id", "rollout_uid"]
    )

    return df, trajectory_uid_df


def aggregate_over_clips(
    df_wide_avg_t: pl.DataFrame, trajectory_uid_df: pl.DataFrame
) -> pl.DataFrame:
    """把时间聚合后的指标继续按 clip 维度聚合。

    当前这里还不会继续跨 `rollout_uid` 聚合，这样不同 rollout 仍可被视为独立仿真，
    方便后续计算误差条或标准差。

    参数:
        df_wide_avg_t: 已经完成时间维度聚合的宽表。
        trajectory_uid_df: 保存 trajectory_uid 与 rollout_uid 映射关系的辅助表。

    返回:
        已按时间和 clip 聚合后的指标宽表。
    """
    # 先把 run_uuid 和 rollout_uid 通过 trajectory_uid 接回主表。
    df_wide_avg_t = df_wide_avg_t.join(
        trajectory_uid_df.select(
            pl.col("trajectory_uid"), pl.col("rollout_uid"), pl.col("run_uuid")
        ),
        on="trajectory_uid",
        how="left",
    ).drop("trajectory_uid")

    # 按 clip 求平均；这里的 `rollout_uid` 对每个 `[run, batch, rollout]` 组合保持唯一。
    df_wide_avg_t_clip = df_wide_avg_t.group_by("run_uuid", "rollout_uid").agg(
        pl.col("*").mean(),
        pl.len().alias("n_clips"),
    )
    df_wide_avg_t_clip = df_wide_avg_t_clip.join(
        get_avg_dist_between_incidents(df_wide_avg_t),
        on=["run_uuid", "rollout_uid"],
        how="left",
    )
    return df_wide_avg_t_clip


def write_metrics_results_txt(
    df_wide_avg_t_clip_rollout: pl.DataFrame,
    agg_function_df: pl.DataFrame,
    output_path: str,
    modifiers: list[MetricAggregationModifiers] | None = None,
    warnings: list[str] | None = None,
) -> None:
    """将指标结果写入文本文件。

    参数:
        df_wide_avg_t_clip_rollout: 已按时间、clip 和 rollout 聚合后的指标表，
            即每个 run 对应一行。
        agg_function_df: 聚合函数定义表。
        output_path: 输出目录路径。
        warnings: 需要写入结果文件中的处理告警列表。
    """
    console = Console(record=True, width=160)

    if warnings:
        console.rule("告警")
        counts = Counter(warnings)
        for msg, count in counts.items():
            suffix = f" (x{count})" if count > 1 else ""
            console.print(f"  [bold yellow]WARNING:[/bold yellow] {msg}{suffix}")

    if modifiers:
        console.rule("已应用的修饰器")
        for modifier in modifiers:
            console.print(modifier)

    console.rule("结果")

    column_names = df_wide_avg_t_clip_rollout.columns
    metric_names = [
        col
        for col in column_names
        if col not in ["run_name", "run_uuid", "n_rollouts", "n_clips"]
        and not col.endswith("_std")  # These are paired, each metric has a std.
    ]
    metric_names.sort()
    for row in df_wide_avg_t_clip_rollout.iter_rows(named=True):
        table = Table(
            title=f"Run: {row['run_name']}",
            caption=(
                f"n_clips: {row['n_clips']}, n_rollouts/clip: {row['n_rollouts']}\n"
                "Std deviation is over rollouts."
            ),
        )
        table.add_column("Metric Name", justify="left")
        table.add_column("Metric Value", justify="center")
        table.add_column("Time Aggregation", justify="center")
        for col_name in metric_names:
            val = row[col_name]
            agg_str = agg_function_df.filter(pl.col("name") == col_name)[
                "time_aggregation"
            ].to_list()
            agg_str = agg_str[0] if agg_str else None
            val_str = f"{val:.2f}" if val is not None else "N/A"
            table.add_row(
                col_name,
                (
                    f"{val_str} ± {row[f'{col_name}_std']:.2f}"
                    if row[f"{col_name}_std"] is not None
                    else val_str
                ),
                agg_str,
            )

        console.print(table)

    output_file = os.path.join(output_path, "metrics_results.txt")
    console.save_text(output_file)

    print(f"结果已保存到 {output_file}。")


def rename_legend_handles(ax: plt.Axes, trajectory_uid_df: pl.DataFrame) -> None:
    """把图例句柄名称替换为 run 名称。

    这样做的原因是：run 名称不一定全局唯一。
    在真正绘图前一直使用 `run_uuid`，只在图例层面替换为 `run_name`，
    可以避免不同 run 被错误地混在一起。

    参数:
        ax: 需要重命名图例句柄的坐标轴。
        trajectory_uid_df: 包含轨迹 UID 与 run 名称映射关系的数据表。
    """
    run_uuid_to_name_dicts = (
        trajectory_uid_df.select(pl.col("run_uuid"), pl.col("run_name"))
        .unique()
        .to_dicts()
    )
    run_uuid_to_name = {d["run_uuid"]: d["run_name"] for d in run_uuid_to_name_dicts}

    # 读取现有的图例句柄与标签
    handles, labels = ax.get_legend_handles_labels()

    # 根据 run_uuid -> run_name 的映射重写标签文本。
    new_labels = [run_uuid_to_name.get(label, label) for label in labels]

    # 用新标签重新生成图例。
    ax.legend(handles=handles, labels=new_labels)


def plot_metrics_results(
    df_wide_avg_t_clip: pl.DataFrame,
    trajectory_uid_df: pl.DataFrame,
    output_path: str,
    errorbar: str = "ci",
) -> None:
    """绘制指标结果图。

    参数:
        df_wide_avg_t_clip: 已按时间和 clip 聚合、但尚未按 rollout 聚合的数据表，
            这样才能绘制误差条。
        trajectory_uid_df: 包含轨迹 UID 与 run 名称的数据表。
        output_path: 输出目录路径。
        errorbar: 误差条的绘制方式。
    """
    sns.set_theme()
    df_long_avg = df_wide_avg_t_clip.drop("n_clips").unpivot(
        index=["run_uuid", "rollout_uid"],
    )

    # 只在最终绘图阶段才把 `run_uuid` 改回 `run_name`，避免前面处理时混淆不同 run
    fig, ax = plt.subplots()

    snl.barplot(
        df_long_avg, x="variable", y="value", hue="run_uuid", errorbar=errorbar, ax=ax
    )
    plt.xticks(rotation=45, ha="right")
    rename_legend_handles(ax, trajectory_uid_df)
    ax.set_xlabel("")
    ax.set_ylabel("")
    output_file = os.path.join(output_path, "metrics_results.png")
    fig.savefig(output_file)
    print(f"Results plotted to {output_file}.")


@dataclass
class UnprocessedMetricsDFs:
    """尚未处理的指标数据表。"""

    # 原始指标，长表格式，尚未聚合
    unprocessed_df: pl.DataFrame

    def save_to(self, directory: pathlib.Path) -> None:
        """
        功能: 将未聚合的原始指标长表写成 parquet 文件，便于后续离线分析或重新执行聚合流程。
        
        输入:
            directory: 类型为 `pathlib.Path` 的输入参数。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self.unprocessed_df.write_parquet(directory / "metrics_unprocessed.parquet")

    @staticmethod
    def load_from(directory: pathlib.Path) -> "UnprocessedMetricsDFs":
        """从目录中加载未处理的指标数据表。"""
        df = pl.read_parquet(directory / "metrics_unprocessed.parquet")

        # 兼容旧版本：那时还不会把未处理指标表写成 parquet
        if "run_name" not in df.columns:
            trajectory_uid_df = pl.read_parquet(directory / "trajectory_uid.parquet")
            df = df.join(
                trajectory_uid_df,
                on="trajectory_uid",
                how="left",
            ).drop("trajectory_uid", "rollout_uid")

        # 补回：run_name、run_uuid、clipgt_id、batch_id、rollout_id
        return UnprocessedMetricsDFs(df)

    @staticmethod
    def concat(
        pdfs: list["UnprocessedMetricsDFs"],
        rename_run_names: Optional[dict[str, str]] = None,
    ) -> "UnprocessedMetricsDFs":
        """拼接多份未处理指标数据表。"""
        columns = pdfs[0].unprocessed_df.columns
        metric_df = pl.concat([pdf.unprocessed_df.select(columns) for pdf in pdfs])
        if rename_run_names:
            metric_df = metric_df.with_columns(
                pl.col("run_name").replace(rename_run_names)
            )
        return UnprocessedMetricsDFs(metric_df)

    def process(
        self,
        force_same_run: bool = False,
        output_path: Optional[str] = None,
        additional_modifiers: Optional[list[MetricAggregationModifiers]] = None,
    ) -> "ProcessedMetricDFs":
        """处理未聚合的指标数据表。"""
        return aggregate_and_write_metrics_results_txt(
            self.unprocessed_df, force_same_run, output_path, additional_modifiers
        )

    def n_rollouts_simulated_per_clip(
        self, run_name: str | None = None, run_uuid: str | None = None
    ) -> int | pl.DataFrame:
        """返回每个 clip 在过滤前实际模拟过的 rollout 数量。

        参数:
            run_name: 指定要查询的 run 名称。
            run_uuid: 指定要查询的 run UUID。

        返回:
            若传入 `run_name` 或 `run_uuid`，或者当前只有单个 run，
            则直接返回该 run 的每个 clip rollout 数量；
            否则返回包含 `run_name`、`run_uuid` 和 `n_rollouts` 的数据表。
        """

        run_name_and_uuid_to_n_rollouts = (
            self.unprocessed_df.select(
                "run_uuid",
                "run_name",
                "clipgt_id",
                "batch_id",
                "rollout_id",
                "timestamps_us",
            )
            .unique()  # Remove duplicate metrics
            .group_by("run_uuid", "run_name", "clipgt_id", "timestamps_us")
            .agg(pl.col("rollout_id").count().alias("n_rollouts"))
            .select("run_uuid", "run_name", "n_rollouts")
            .unique()
            # `.max()` 原本可用于进一步压缩，但这里保留逐 run 结果。
        )
        if run_name is not None:
            return run_name_and_uuid_to_n_rollouts.filter(
                pl.col("run_name") == run_name
            )["n_rollouts"].item()
        if run_uuid is not None:
            return run_name_and_uuid_to_n_rollouts.filter(
                pl.col("run_uuid") == run_uuid
            )["n_rollouts"].item()
        if len(run_name_and_uuid_to_n_rollouts) == 1:
            return run_name_and_uuid_to_n_rollouts["n_rollouts"].item()
        return run_name_and_uuid_to_n_rollouts

    def __repr__(self) -> str:
        """
        功能: 返回便于调试的对象字符串表示。
        
        输入:
            无。
        输出:
            返回类型为 `str` 的处理结果。
        """
        nr_trajectories = (
            self.unprocessed_df.select(
                "run_uuid", "clipgt_id", "batch_id", "rollout_id"
            )
            .unique()
            .shape[0]
        )
        return (
            f"{self.__class__.__name__}: \n"
            f"  Runs: {self.unprocessed_df['run_name'].unique().to_list()}\n"
            f"  Nr. Rows: {len(self.unprocessed_df)}\n"
            f"  Nr. Trajectories: {nr_trajectories}\n"
            f"  Nr. Rollouts per clip: {self.n_rollouts_simulated_per_clip()}\n"
            f"  Nr. Metrics: {len(self.unprocessed_df['name'].unique().to_list())}"
        )


@dataclass
class ProcessedMetricDFs(UnprocessedMetricsDFs):
    # 尚未聚合，但已补充 rollout_uid 与 trajectory_uid 的长表。
    df_long: pl.DataFrame
    df_wide: pl.DataFrame
    # 已应用 modifier 的宽表；后续派生表都以它为基础。
    # 修改过程由 `_modifiers.MetricAggregationModifiers` 按顺序执行。
    df_wide_modified: pl.DataFrame
    # `trajectory_uid` 到 `run_uuid`、`run_name` 等元信息的映射表。
    trajectory_uid_df: pl.DataFrame
    # 按时间聚合后的宽表。
    df_wide_avg_t: pl.DataFrame
    # 按时间与 clip 聚合后的宽表。
    df_wide_avg_t_clip: pl.DataFrame
    # 按时间、clip 和 rollout 全部聚合后的宽表。
    df_wide_avg_t_clip_rollout: pl.DataFrame
    # 指标名到时间聚合函数的映射表。
    agg_function_df: pl.DataFrame
    # 合并后的 run_uuid；若 `force_same_run=True`，多个数组作业会被折叠成一个 run_uuid。
    combined_run_uuids: str | None
    modifiers: list[MetricAggregationModifiers] | None
    # 处理过程中的告警，例如缺失列被默认值补齐。
    warnings: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        """
        功能: 返回便于调试的对象字符串表示。
        
        输入:
            无。
        输出:
            返回类型为 `str` 的处理结果。
        """
        nr_trajectories = (
            self.df_wide_modified.select("trajectory_uid").unique().shape[0]
        )
        return (
            f"{self.__class__.__name__}: \n"
            f"  Runs: {self.unprocessed_df['run_name'].unique().to_list()}\n"
            f"  Nr. Trajectories: {nr_trajectories}\n"
            f"  Nr. Rollouts per clip: {self.n_rollouts_simulated_per_clip()}\n"
            f"  Nr. Metrics: {len(self.unprocessed_df['name'].unique().to_list())}"
            f"\n  Modifiers: {self.modifiers}"
        )

    def get_removed_rows(self) -> pl.DataFrame:
        """返回被 modifiers 删除掉的行。"""
        df = get_removed_rows(self.df_wide, self.df_wide_modified)
        return df.join(self.trajectory_uid_df, on="trajectory_uid", how="left").drop(
            ["trajectory_uid", "rollout_uid"]
        )

    def get_removed_trajectories(self) -> pl.DataFrame:
        """返回被 modifiers 完整移除的 trajectory 集合。

        返回:
            包含 `run_uuid`、`run_name`、`clipgt_id`、`batch_id`、`rollout_id`
            的数据表，表示哪些轨迹在修饰器处理后被整体剔除。
        """
        touched_trajectories = (
            self.get_removed_rows()
            .select(["run_uuid", "run_name", "clipgt_id", "batch_id", "rollout_id"])
            .unique()
        )
        # 去掉那些虽然有删行，但最终仍保留在 `df_wide_avg_t` 中的 trajectory。
        return touched_trajectories.join(
            self.df_wide_avg_t,
            on=["run_uuid", "run_name", "clipgt_id", "batch_id", "rollout_id"],
            how="anti",
        )

    def get_rollouts_per_clip(
        self, run_name: str | None = None, run_uuid: str | None = None
    ) -> pl.DataFrame:
        """返回每个 clip 的 rollout 数量。

        参数:
            run_name: 指定查询的 run 名称。
            run_uuid: 指定查询的 run UUID。

        返回:
            若指定了 `run_name` 或 `run_uuid`，则返回对应 run 的结果；
            否则返回包含 `run_name`、`run_uuid` 和 `n_rollouts` 的数据表。
        """

        def _get_n_rollouts_per_clip(df: pl.DataFrame) -> pl.DataFrame:
            """统计并返回 `run_uuid`、`run_name`、`clipgt_id` 与 `n_rollouts`。"""
            return (
                df.select("run_uuid", "run_name", "clipgt_id", "batch_id", "rollout_id")
                .unique()
                .group_by("run_uuid", "run_name", "clipgt_id")
                .agg(pl.col("rollout_id").count().alias("n_rollouts"))
            )

        # 对被完全移除的 trajectory，其 rollout 数视为 0；
        # 这一规则只适用于那些完全不再出现在 `df_wide_avg_t` 中的轨迹。
        removed_trajectories = _get_n_rollouts_per_clip(
            self.get_removed_trajectories()
        ).with_columns(pl.lit(0).alias("n_rollouts"))
        remaining_trajectories = _get_n_rollouts_per_clip(self.df_wide_avg_t)
        df = pl.concat(
            [
                remaining_trajectories,
                removed_trajectories.join(  # Only concat those not in `remaining_trajectories`
                    remaining_trajectories,
                    on=["run_uuid", "run_name", "clipgt_id"],
                    how="anti",
                ),
            ],
            how="vertical_relaxed",
        )
        if run_name is not None:
            return df.filter(pl.col("run_name") == run_name)
        if run_uuid is not None:
            return df.filter(pl.col("run_uuid") == run_uuid)
        return df


def get_avg_dist_between_incidents(df_wide_avg_t: pl.DataFrame) -> pl.DataFrame:
    """计算平均每次事故之间行驶的公里数。"""

    df = df_wide_avg_t.group_by(["run_uuid", "rollout_uid"]).agg(
        pl.col("dist_traveled_m").sum().alias("sum_dist_traveled_m"),
        pl.col("offroad_or_collision").sum().alias("sum_offroad_or_collision"),
        pl.col("offroad_or_collision_at_fault")
        .sum()
        .alias("sum_offroad_or_collision_at_fault"),
    )

    return df.with_columns(
        (
            pl.col("sum_dist_traveled_m") / pl.col("sum_offroad_or_collision") / 1000
        ).alias("avg_dist_between_incidents"),
        (
            pl.col("sum_dist_traveled_m")
            / pl.col("sum_offroad_or_collision_at_fault")
            / 1000
        ).alias("avg_dist_between_incidents_at_fault"),
    ).drop(
        "sum_dist_traveled_m",
        "sum_offroad_or_collision",
        "sum_offroad_or_collision_at_fault",
    )


def aggregate_and_write_metrics_results_txt(
    metrics_df: pl.DataFrame,
    force_same_run: bool = False,
    output_path: Optional[str] = None,
    additional_modifiers: Optional[list[MetricAggregationModifiers]] = None,
) -> ProcessedMetricDFs:
    """聚合评估指标，并按需把结果写出到磁盘。

    参数:
        metrics_df: 原始指标表。期望至少包含以下列：
            `timestamps_us`、`values`、`valid`、`name`、`clipgt_id`、
            `batch_id`、`rollout_id`、`run_uuid`、`run_name`、`time_aggregation`。
        force_same_run: 若为 `True`，则会把不同 `run_uuid` 的数组作业结果
            合并成同一个 run，适用于汇总 array job。此时要求不同 run 之间的
            `clipgt_id` 不能冲突。
        output_path: 输出目录；若提供，则会写出文本结果和图像结果。
        additional_modifiers: 附加的指标修饰器列表，会在默认修饰器之后依次执行。
    """

    processing_warnings: list[str] = []

    combined_run_uuids = None
    if force_same_run:
        # 将多个数组作业的 run_uuid 折叠成一个确定性组合值。
        combined_run_uuids = _combine_run_uuids_deterministically(
            metrics_df["run_uuid"]
        )
        metrics_df = metrics_df.with_columns(
            pl.lit(combined_run_uuids).alias("run_uuid")
        )

    df_long, trajectory_uid_df = add_rollout_and_trajectory_uids(metrics_df)

    agg_function_df = df_long.group_by("name").agg(
        pl.col("time_aggregation").first().alias("time_aggregation"),
    )

    # 先转成宽表，后续很多聚合和修饰操作会更直接；排序不能省略。
    df_wide = df_long.pivot(
        values="values",
        index=["trajectory_uid", "timestamps_us"],
        on="name",
    ).sort(["trajectory_uid", "timestamps_us"])

    # 若运行时没有地图，offroad 指标就不会被计算。
    # 这里补默认值，避免引用它的 modifier（如 `offroad_or_collision`）报错。
    if "offroad" not in df_wide.columns:
        df_wide = df_wide.with_columns(pl.lit(0.0).alias("offroad"))
        msg = (
            "No offroad column found in the metrics dataframe. "
            "Adding a default value of 0.0."
        )
        logger.warning(msg)
        processing_warnings.append(msg)

    df_wide_modified = df_wide
    additional_modifiers = DEFAULT_MODIFIERS + (additional_modifiers or [])
    for modifier in additional_modifiers:
        df_wide_modified, agg_function_df = modifier(df_wide_modified, agg_function_df)

    # 先按 trajectory 在时间维度做聚合。
    df_wide_avg_t = df_wide_modified.group_by(["trajectory_uid"]).agg(
        *[
            AggregationType(row["time_aggregation"]).get_polars_agg_expr(row["name"])
            for row in agg_function_df.iter_rows(named=True)
        ]
    )

    # 继续按 clip 聚合，同时补充 KPI 与 KPI_at_fault 等派生指标。
    df_wide_avg_t_clip = aggregate_over_clips(df_wide_avg_t, trajectory_uid_df)

    # 再沿 rollout 维度求平均，最终压成每个 run 一行。
    df_wide_avg_t_clip_rollout = (
        df_wide_avg_t_clip.drop("rollout_uid")
        .group_by("run_uuid")
        .agg(
            pl.col("*").mean(),
            pl.col("*").std().name.suffix("_std"),
            pl.len().alias("n_rollouts"),
        )
    )

    # 将 run_name 接回最终结果表，方便人读结果。
    df_wide_avg_t_clip_rollout = df_wide_avg_t_clip_rollout.join(
        trajectory_uid_df.select(pl.col("run_uuid"), pl.col("run_name")).unique(),
        on="run_uuid",
        how="left",
    )

    if output_path:
        write_metrics_results_txt(
            df_wide_avg_t_clip_rollout,
            agg_function_df,
            output_path,
            additional_modifiers,
            processing_warnings,
        )
        plot_metrics_results(df_wide_avg_t_clip, trajectory_uid_df, output_path)

    df_wide_avg_t = df_wide_avg_t.join(
        trajectory_uid_df.select(
            pl.col("trajectory_uid"),
            pl.col("rollout_uid"),
            pl.col("run_name"),
            pl.col("run_uuid"),
            pl.col("clipgt_id"),
            pl.col("batch_id"),
            pl.col("rollout_id"),
        ).unique(),
        on="trajectory_uid",
        how="left",
    )

    return ProcessedMetricDFs(
        unprocessed_df=metrics_df,
        df_long=df_long,
        df_wide=df_wide,
        df_wide_modified=df_wide_modified,
        trajectory_uid_df=trajectory_uid_df,
        df_wide_avg_t=df_wide_avg_t,
        df_wide_avg_t_clip=df_wide_avg_t_clip,
        df_wide_avg_t_clip_rollout=df_wide_avg_t_clip_rollout,
        agg_function_df=agg_function_df,
        combined_run_uuids=combined_run_uuids,
        modifiers=additional_modifiers,
        warnings=processing_warnings,
    )
