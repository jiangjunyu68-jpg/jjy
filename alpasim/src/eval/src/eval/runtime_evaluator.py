# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""
RuntimeEvaluator - 仿真循环中的运行时评估处理器。

本模块提供 RuntimeEvaluator 类，封装仿真运行期间所需的所有评估逻辑，
包括数据累积、构建评估输入、执行指标计算以及视频渲染。

当 `eval_config.enabled` 为 True 时执行评估；否则所有调用均为空操作。
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import yaml
from alpasim_grpc.v0.logging_pb2 import LogEntry
from trajdata.maps import VectorMap

from eval.accumulator import EvalDataAccumulator
from eval.data import ScenarioEvalInput
from eval.scenario_evaluator import ScenarioEvalResult, ScenarioEvaluator
from eval.schema import EvalConfig
from eval.video import render_video_from_eval_result

logger = logging.getLogger(__name__)


def _evaluate_in_subprocess(
    eval_config: EvalConfig,
    scenario_input: ScenarioEvalInput,
    metrics_path: str,
    render_video: bool,
    video_output_dir: str,
    scene_id: str,
    rollout_uuid: str,
) -> ScenarioEvalResult:
    """在子进程中执行评估。定义在模块级别以支持 pickle 序列化。

    根据配置重新构建 ScenarioEvaluator，运行评分器计算，
    将指标写入 parquet 文件，并在需要时渲染视频。

    参数：
        eval_config: 评估配置对象。
        scenario_input: 场景评估输入数据。
        metrics_path: 指标 parquet 文件的保存路径。
        render_video: 是否渲染评估视频。
        video_output_dir: 视频输出目录。
        scene_id: 场景标识符。
        rollout_uuid: 当前 rollout 的唯一标识符。

    返回：
        包含评估结果的 ScenarioEvalResult 对象。
    """
    evaluator = ScenarioEvaluator(eval_config)
    eval_result = evaluator.evaluate(scenario_input)

    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    if eval_result.metrics_df is not None and len(eval_result.metrics_df) > 0:
        eval_result.metrics_df.write_parquet(metrics_path)

    if render_video:
        render_video_from_eval_result(
            scenario_input=scenario_input,
            metrics_df=eval_result.metrics_df,
            cfg=eval_config,
            output_dir=video_output_dir,
            clipgt_id=f"clipgt-{scene_id}",
            batch_id="0",
            rollout_id=rollout_uuid,
        )

    return eval_result


class RuntimeEvaluator:
    """
    仿真 rollout 的运行时评估处理器。

    本类封装所有与评估相关的逻辑，包括仿真过程中的数据累积
    以及 rollout 结束后的评估执行。

    内部使用 EvalDataAccumulator 处理消息，确保运行时评估与
    事后 ASL 文件评估行为完全一致。所有轨迹和元数据均从仿真期间
    广播的消息中提取（rollout_metadata、actor_poses 等）。

    使用示例：
        # 在 rollout 开始时创建（在 BoundRollout.__post_init__ 中）
        evaluator = RuntimeEvaluator(
            eval_config=eval_config,
            rollout_uuid=rollout_uuid,
            scene_id=scene_id,
            save_path_root=save_path_root,
            vector_map=vector_map,
        )

        # 仿真过程中，消息通过 on_message 累积（由广播器调用）：
        # - rollout_metadata: 提取会话元数据、AABB 尺寸、真实轨迹
        # - actor_poses: 构建各 actor 轨迹
        # - driver_camera_image, route_request, driver_request/return: 累积数据

        # rollout 结束时，在 ProcessPoolExecutor 中运行评估：
        await evaluator.run_evaluation(executor)
    """

    def __init__(
        self,
        eval_config: EvalConfig,
        rollout_uuid: str,
        scene_id: str,
        save_path_root: str,
        vector_map: Optional[VectorMap],
    ) -> None:
        """
        初始化 RuntimeEvaluator。

        参数：
            eval_config: 评估配置对象。
            rollout_uuid: 本次 rollout 的唯一标识符。
            scene_id: 场景标识符。
            save_path_root: 当前场景所有 rollout 输出的根路径。
            vector_map: 用于离路指标的向量地图（可为 None）。
        """
        # 配置信息（初始化后不可变）
        self.eval_config = eval_config
        self.rollout_uuid = rollout_uuid
        self.scene_id = scene_id
        self.save_path_root = save_path_root
        self.vector_map = vector_map

        # 若评估已启用，则初始化数据累积器
        self._accumulator: Optional[EvalDataAccumulator] = (
            EvalDataAccumulator(cfg=eval_config) if self._enabled else None
        )

    @property
    def _enabled(self) -> bool:
        """检查运行时评估是否已启用。"""
        return self.eval_config.enabled

    @property
    def _should_render_video(self) -> bool:
        """检查视频渲染是否已启用。"""
        return self._enabled and self.eval_config.video.render_video

    async def on_message(self, message: LogEntry) -> None:
        """
        接收 LogEntry 消息并委托给数据累积器处理。

        本方法实现了 MessageHandler 协议，使 RuntimeEvaluator
        可作为 MessageBroadcaster 的处理器使用。
        通过 EvalDataAccumulator 处理所有与评估相关的消息类型：
        - rollout_metadata: 会话元数据、AABB 尺寸、坐标变换、真实轨迹
        - actor_poses: 累积位姿以构建轨迹
        - driver_camera_image: 用于图像指标的摄像头图像
        - route_request: 用于视频渲染的路线数据
        - driver_request: 保存时间戳以与 driver_return 配对
        - driver_return: 用于轨迹指标的驾驶响应
        - available_cameras_return: 摄像头标定参数

        累积器确保运行时评估与事后 ASL 文件评估行为一致。

        参数：
            message: 待处理的 LogEntry protobuf 消息。
        """
        if self._enabled and self._accumulator is not None:
            self._accumulator.handle_message(message)

    def _get_run_metadata(self) -> tuple[str, str]:
        """
        从 run_metadata.yaml 中获取 run_uuid 和 run_name。

        返回：
            包含 (run_uuid, run_name) 的元组。

        异常：
            FileNotFoundError: 若未找到 run_metadata.yaml，则抛出此异常。
            ValueError: 若元数据文件为空或格式无效，则抛出此异常。
        """
        # 尝试在 save_path_root 的上级目录中查找 run_metadata.yaml
        # save_path_root 通常为：<log_dir>/rollouts/<scene_id>
        # run_metadata.yaml 位于：<log_dir>/
        log_dir = os.path.dirname(os.path.dirname(self.save_path_root))
        metadata_path = os.path.join(log_dir, "run_metadata.yaml")

        with open(metadata_path, "r") as f:
            metadata = yaml.safe_load(f)
            if metadata is None:
                raise ValueError(f"Empty metadata file at {metadata_path}")
            if not isinstance(metadata, dict):
                raise ValueError(
                    f"Invalid metadata file at {metadata_path}: expected dict, got {type(metadata)}"
                )
            run_uuid = metadata.get("run_uuid", self.rollout_uuid)
            run_name = metadata.get("run_name", "runtime_eval")
            return run_uuid, run_name

    def _rollout_dir(self) -> str:
        """当前 rollout 输出文件的存储目录。"""
        return os.path.join(self.save_path_root, self.rollout_uuid)

    def _metrics_path(self) -> str:
        """每次 rollout 的指标 parquet 文件路径。"""
        return os.path.join(self._rollout_dir(), "metrics.parquet")

    def build_eval_input(self) -> Optional[ScenarioEvalInput]:
        """根据累积的消息数据构建 ScenarioEvalInput。

        在主进程中运行，将所有累积数据提取为可 pickle 的输入对象，
        以便在子进程中执行评估。

        返回：
            若累积成功则返回 ScenarioEvalInput；否则返回 None。
        """
        if not self._enabled or self._accumulator is None:
            return None

        run_uuid, run_name = self._get_run_metadata()
        return self._accumulator.build_scenario_eval_input(
            run_uuid=run_uuid,
            run_name=run_name,
            batch_id="0",  # Single batch for in-runtime eval
            vec_map=self.vector_map,
        )

    async def run_evaluation(
        self,
        executor: ProcessPoolExecutor,
    ) -> Optional[ScenarioEvalResult]:
        """在 ProcessPoolExecutor 中运行评估。

        在主进程中构建评估输入，然后将 CPU 密集型的评分器计算、
        parquet 写入以及可选的视频渲染任务提交给指定的进程池执行器。

        评估失败会被捕获并记录日志，不会导致 rollout 失败。

        参数：
            executor: 用于运行评估的 ProcessPoolExecutor。

        返回：
            若评估成功则返回 ScenarioEvalResult；否则返回 None。
        """
        if not self._enabled:
            return None

        scenario_input = self.build_eval_input()
        if scenario_input is None:
            logger.warning(
                "RuntimeEvaluator enabled but build_eval_input returned None"
            )
            return None

        logger.info(
            "Submitting evaluation to process pool for session %s",
            self.rollout_uuid,
        )

        metrics_path = self._metrics_path()
        loop = asyncio.get_running_loop()

        try:
            eval_result = await loop.run_in_executor(
                executor,
                functools.partial(
                    _evaluate_in_subprocess,
                    eval_config=self.eval_config,
                    scenario_input=scenario_input,
                    metrics_path=metrics_path,
                    render_video=self._should_render_video,
                    video_output_dir=os.path.dirname(metrics_path),
                    scene_id=self.scene_id,
                    rollout_uuid=self.rollout_uuid,
                ),
            )
        except Exception:
            logger.exception(
                "Evaluation failed in subprocess for session %s",
                self.rollout_uuid,
            )
            return None

        # 在主进程中记录评估结果
        if eval_result.metrics_df is not None and len(eval_result.metrics_df) > 0:
            logger.info(
                "Saved %d metric rows to %s",
                len(eval_result.metrics_df),
                metrics_path,
            )
        else:
            logger.warning(
                "No metrics computed for session %s",
                self.rollout_uuid,
            )

        if eval_result.aggregated_metrics:
            logger.info(
                "Aggregated metrics for %s: %s",
                self.rollout_uuid,
                {k: f"{v:.4f}" for k, v in eval_result.aggregated_metrics.items()},
            )

        return eval_result
