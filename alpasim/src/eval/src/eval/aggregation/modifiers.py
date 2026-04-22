# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

import logging
from abc import ABC, abstractmethod

import polars as pl

logger = logging.getLogger(__name__)


def get_removed_rows(
    df_wide_before: pl.DataFrame, df_wide_after: pl.DataFrame
) -> pl.DataFrame:
    """Get the filtered dataframe."""
    return df_wide_before.join(
        df_wide_after,
        on=["trajectory_uid", "timestamps_us"],
        how="anti",
    )


class MetricAggregationModifiers(ABC):

    @abstractmethod
    def apply(self, df_wide: pl.DataFrame) -> pl.DataFrame:
        """Apply the filter to the dataframe.

        Args:
          df_wide: The dataframe to filter.
              Index: trajectory_uid, timestamps_us
              Other columns: metrics

        Returns:
          The filtered dataframe.
        """
        pass

    def apply_agg_function_df(self, agg_function_df: pl.DataFrame) -> pl.DataFrame:
        """Modify the agg function df."""
        return agg_function_df

    def __init__(self, event: pl.Expr):
        """
        功能: 记录事件名及最近一次修改统计，用于在指标聚合阶段追踪 modifier 对结果的影响。
        
        输入:
            event: 用于筛选或派生聚合事件的 Polars 表达式，后续会应用到宽表指标数据上。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self.event = event
        self.n_last_modified_rows = 0
        self.n_last_modified_trajectories = 0

    def __call__(
        self, df_wide_before: pl.DataFrame, agg_function_df: pl.DataFrame
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """
        功能: 依次执行 modifier 对宽表指标和聚合函数表的变换，并统计本次调用删改了多少行、多少条轨迹，供日志和后续分析复用。
        
        输入:
            df_wide_before: 修改前的宽表指标数据，包含逐轨迹、逐时刻的原始评估结果。
            agg_function_df: 聚合函数定义表，描述后续该如何把时序指标汇总成最终事件。
        输出:
            返回二元组，依次为修改后的宽表数据和更新后的聚合函数定义表。
        """
        df_wide = self.apply(df_wide_before)
        agg_function_df = self.apply_agg_function_df(agg_function_df)
        self.n_last_modified_rows = len(df_wide_before) - len(df_wide)
        removed_rows = (
            get_removed_rows(df_wide_before, df_wide).select("trajectory_uid").unique()
        )
        self.n_last_modified_trajectories = len(removed_rows)
        logger.info(
            "Applying modification: %s",
            self,
        )
        return df_wide, agg_function_df

    def __str__(self) -> str:
        """
        功能: 返回面向用户的对象字符串表示。
        
        输入:
            无。
        输出:
            返回类型为 `str` 的处理结果。
        """
        return (
            f"{self.__class__.__name__}({self.event}) "
            f"±({self.n_last_modified_rows} rows, "
            f"{self.n_last_modified_trajectories} trajectories)"
        )


def remove_timesteps_before_or_after_event(
    df_wide: pl.DataFrame, event: pl.Expr, remove_before: bool = False
) -> pl.DataFrame:
    """Remove timestamps before or after the first occurrence of the event.

    Args:
      df_wide: The dataframe to filter.
          Index: trajectory_uid, timestamps_us
          Other columns: metrics
      event: The event to filter after, e.g. `pl.col("offroad_or_collision") > 0.0`
      remove_before: Whether to remove the rows before the event. If False, we
          keep the rows before the event and remove the rows after the event.

    Returns:
      The filtered dataframe.
    """
    df_wide = df_wide.sort(["trajectory_uid", "timestamps_us"])
    df_wide = df_wide.with_columns(
        pl.col("timestamps_us")
        .filter(event)
        .first()
        .over("trajectory_uid")
        .alias("first_event_timestamp")
    )

    if remove_before:
        filter_event = pl.col("timestamps_us") >= pl.col("first_event_timestamp")
    else:
        filter_event = pl.col("timestamps_us") <= pl.col("first_event_timestamp")

    return df_wide.filter(
        filter_event | pl.col("first_event_timestamp").is_null()
    ).drop("first_event_timestamp")


class RemoveTimestepsAfterEvent(MetricAggregationModifiers):

    def apply(self, df_wide: pl.DataFrame) -> pl.DataFrame:
        """
        功能: 按照当前 modifier 的规则变换输入指标数据，供评估聚合流水线继续处理。
        
        输入:
            df_wide: 类型为 `pl.DataFrame` 的输入参数。
        输出:
            返回类型为 `pl.DataFrame` 的处理结果。
        """
        return remove_timesteps_before_or_after_event(
            df_wide, self.event, remove_before=False
        )


class RemoveTimestepsBeforeEvent(MetricAggregationModifiers):

    def apply(self, df_wide: pl.DataFrame) -> pl.DataFrame:
        """
        功能: 按照当前 modifier 的规则变换输入指标数据，供评估聚合流水线继续处理。
        
        输入:
            df_wide: 类型为 `pl.DataFrame` 的输入参数。
        输出:
            返回类型为 `pl.DataFrame` 的处理结果。
        """
        return remove_timesteps_before_or_after_event(
            df_wide, self.event, remove_before=True
        )


class AddCombinedEvent(MetricAggregationModifiers):

    def __init__(self, event: pl.Expr, name: str, time_aggregation: str):
        """
        功能: 配置组合事件的名称和时间聚合方式，供聚合阶段把多行结果合并成单个事件。
        
        输入:
            event: 用于组合多个基础指标的 Polars 表达式，计算结果会写成新的事件列。
            name: 当前要读取、写入或注册的名称标识。 类型为 `str`。
            time_aggregation: 该事件沿时间维度汇总时采用的策略，例如 `any`、`all` 或其他聚合规则。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        super().__init__(event)
        self.name = name
        self.time_aggregation = time_aggregation

    def apply(self, df_wide: pl.DataFrame) -> pl.DataFrame:
        """
        功能: 按照当前 modifier 的规则变换输入指标数据，供评估聚合流水线继续处理。
        
        输入:
            df_wide: 类型为 `pl.DataFrame` 的输入参数。
        输出:
            返回类型为 `pl.DataFrame` 的处理结果。
        """
        return df_wide.with_columns(self.event.alias(self.name).cast(pl.Float64))

    def apply_agg_function_df(self, agg_function_df: pl.DataFrame) -> pl.DataFrame:
        """
        功能: 调用 `pl.concat, pl.DataFrame` 对输入数据做处理，并返回调用 `pl.concat` 得到的结果。
        
        输入:
            agg_function_df: 类型为 `pl.DataFrame` 的输入参数。
        输出:
            返回类型为 `pl.DataFrame` 的处理结果。
        """
        return pl.concat(
            [
                agg_function_df,
                pl.DataFrame(
                    {"name": [self.name], "time_aggregation": [self.time_aggregation]}
                ),
            ],
            how="vertical",
        )

    def __str__(self):
        """
        功能: 生成带当前 modifier 名称前缀的字符串表示，便于在聚合配置打印、日志记录和调试输出中区分不同修饰器。
        
        输入:
            无。
        输出:
            返回字符串，格式为 `'<modifier_name>': <父类描述>`。
        """
        return f"'{self.name}': " + super().__str__()


class RemoveTrajectoryWithEvent(MetricAggregationModifiers):
    """Remove entire trajectories where `event` occurs at least once.

    A trajectory is kept only if **all** timesteps evaluate to `False`
    (or `NULL`) for the provided `event` expression.
    """

    def apply(self, df_wide: pl.DataFrame) -> pl.DataFrame:
        """
        功能: 按照当前 modifier 的规则变换输入指标数据，供评估聚合流水线继续处理。
        
        输入:
            df_wide: 类型为 `pl.DataFrame` 的输入参数。
        输出:
            返回类型为 `pl.DataFrame` 的处理结果。
        """
        event_per_traj = (
            pl.coalesce(self.event, pl.lit(False))  # NULL → False
            .max()
            .over("trajectory_uid")
        )
        return df_wide.filter(~event_per_traj)
