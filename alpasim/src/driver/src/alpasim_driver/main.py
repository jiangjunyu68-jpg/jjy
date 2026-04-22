# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""支持多种模型后端的 Alpasim 统一 driver 实现。"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import pickle
import queue
import socket
import threading
from dataclasses import dataclass, field
from importlib.metadata import version
from io import BytesIO
from typing import Any, Callable, Optional, cast

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from alpasim_grpc import API_VERSION_MESSAGE
from alpasim_grpc.v0 import sensorsim_pb2
from alpasim_grpc.v0.common_pb2 import (
    DynamicState,
    Empty,
    Pose,
    PoseAtTime,
    Quat,
    SessionRequestStatus,
    Trajectory,
    Vec3,
    VersionId,
)
from alpasim_grpc.v0.egodriver_pb2 import (
    DriveRequest,
    DriveResponse,
    DriveSessionCloseRequest,
    DriveSessionRequest,
    GroundTruthRequest,
    RolloutCameraImage,
    RolloutEgoTrajectory,
    Route,
    RouteRequest,
)
from alpasim_grpc.v0.egodriver_pb2_grpc import (
    EgodriverServiceServicer,
    add_EgodriverServiceServicer_to_server,
)
from alpasim_plugins.plugins import models as model_registry
from omegaconf import OmegaConf
from PIL import Image

import grpc
import grpc.aio

from .frame_cache import FrameCache
from .models import DriveCommand
from .models.base import (
    BaseTrajectoryModel,
    CameraImages,
    ModelPrediction,
    PredictionInput,
)
from .models.manual_model import ManualModel
from .navigation import determine_command_from_route
from .rectification import (
    FthetaToPinholeRectifier,
    build_ftheta_rectifier_for_resolution,
)
from .schema import DriverConfig, ModelConfig, RectificationTargetConfig
from .trajectory_optimizer import (
    TrajectoryOptimizer,
    VehicleConstraints,
    add_heading_to_trajectory,
)

logger = logging.getLogger(__name__)


def _get_external_ip() -> str:
    """获取当前机器对外使用的本机 IP 地址。

    通过 UDP socket 判断访问外部地址时会选择哪块本地网卡，
    整个过程不会真正发送数据包。

    返回:
        检测成功时返回外部可达 IP 字符串；失败时返回 `"unknown"`。
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            # 连接到外部地址以探测路由，但不会真正发送数据
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "unknown"


def _quat_to_yaw(quaternion: Quat) -> float:
    """从四元数中提取 yaw 分量（绕 +Z 轴的旋转）。"""

    return np.arctan2(
        2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y),
        1.0 - 2.0 * (quaternion.y * quaternion.y + quaternion.z * quaternion.z),
    )


def _yaw_to_quat(yaw: float) -> Quat:
    """根据给定 yaw 角构造仅绕 Z 轴旋转的四元数。"""

    half_yaw = 0.5 * yaw
    return Quat(w=float(np.cos(half_yaw)), x=0.0, y=0.0, z=float(np.sin(half_yaw)))


def _rig_est_offsets_to_local_positions(
    current_pose_in_local: PoseAtTime, offsets_in_rig: np.ndarray
) -> np.ndarray:
    """将 rig 估计坐标系下的位移投影到以 `current_pose` 为锚点的局部坐标系中。"""

    curr_x = current_pose_in_local.pose.vec.x
    curr_y = current_pose_in_local.pose.vec.y

    curr_quat = current_pose_in_local.pose.quat
    curr_yaw = _quat_to_yaw(curr_quat)

    cos_yaw = np.cos(curr_yaw)
    sin_yaw = np.sin(curr_yaw)

    offsets_array = np.asarray(offsets_in_rig, dtype=float).reshape(-1, 2)
    rotation = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]], dtype=float)
    rotated_offsets = offsets_array @ rotation.T

    translation = np.array([curr_x, curr_y], dtype=float)
    return rotated_offsets + translation


# 唯一的队列哨兵，用于通知 worker 线程清空后退出
_SENTINEL_JOB = object()


@dataclass
class DriveJob:
    """后台推理 worker 处理的单个任务单元。"""

    session_id: str
    session: "Session"
    command: DriveCommand
    pose: Optional[PoseAtTime]
    timestamp_us: int
    result: asyncio.Future[DriveResponse]


@dataclass
class Session:
    """表示一个 driver session。"""

    uuid: str
    seed: int
    debug_scene_id: str

    frame_caches: dict[str, FrameCache]
    available_cameras_logical_ids: set[str]
    desired_cameras_logical_ids: set[str]
    camera_specs: dict[str, sensorsim_pb2.AvailableCamerasReturn.AvailableCamera]
    rectification_cfg: Optional[dict[str, RectificationTargetConfig]] = None
    rectifiers: dict[str, Optional[FthetaToPinholeRectifier]] = field(
        default_factory=dict
    )
    poses: list[PoseAtTime] = field(default_factory=list)
    dynamic_states: list[tuple[int, DynamicState]] = field(default_factory=list)
    current_command: DriveCommand = DriveCommand.STRAIGHT  # Default to straight

    @staticmethod
    def create(
        request: DriveSessionRequest,
        cfg: DriverConfig,
        context_length: int,
        subsample_factor: int = 1,
    ) -> Session:
        """创建新的 driver session。

        参数:
            request: 包含车辆与相机定义的 gRPC session 请求。
            cfg: driver 配置。
            context_length: 推理所需的时间上下文帧数。
            subsample_factor: 帧降采样系数。

        返回:
            新创建的 `Session` 实例。

        说明:
            相机数量校验现在由模型的 `__init__` 负责；
            若数量不匹配会直接抛出 `ValueError`。
        """
        debug_scene_id = (
            request.debug_info.scene_id
            if request.debug_info is not None
            else request.session_uuid
        )

        available_cameras_logical_ids: set[str] = set()
        vehicle = request.rollout_spec.vehicle
        if vehicle is None:
            raise ValueError("Vehicle definition is required in DriveSessionRequest")

        camera_specs: dict[
            str, sensorsim_pb2.AvailableCamerasReturn.AvailableCamera
        ] = {}
        for camera_def in vehicle.available_cameras:
            if not camera_def.logical_id:
                raise ValueError(
                    "Logical ID is required for each camera in VehicleDefinition"
                )
            available_cameras_logical_ids.add(camera_def.logical_id)
            camera_specs[camera_def.logical_id] = camera_def
            logger.debug(
                f"Available camera: {camera_def.logical_id}, "
                f"resolution: ({camera_def.intrinsics.resolution_h}, {camera_def.intrinsics.resolution_w}), "
                f"intrinsics: {camera_def.intrinsics}"
            )

        desired_cameras_logical_ids = set(cfg.inference.use_cameras)
        if not desired_cameras_logical_ids:
            raise ValueError("No cameras specified in inference configuration")

        missing_defs = desired_cameras_logical_ids - set(camera_specs.keys())
        if missing_defs:
            raise ValueError(
                f"Requested cameras {sorted(missing_defs)} are missing from the rollout spec"
            )
        if cfg.rectification is not None:
            missing_rect = desired_cameras_logical_ids - set(cfg.rectification.keys())
            if missing_rect:
                raise ValueError(
                    "Missing rectification targets for cameras "
                    f"{sorted(missing_rect)} in driver configuration"
                )

        rectifiers: dict[str, Optional[FthetaToPinholeRectifier]] = {
            logical_id: None for logical_id in desired_cameras_logical_ids
        }

        # 为每个目标相机创建一个 FrameCache
        frame_caches: dict[str, FrameCache] = {}
        for camera_id in cfg.inference.use_cameras:
            frame_caches[camera_id] = FrameCache(
                context_length=context_length,
                camera_id=camera_id,
                subsample_factor=subsample_factor,
            )

        session = Session(
            uuid=request.session_uuid,
            seed=request.random_seed,
            debug_scene_id=debug_scene_id,
            frame_caches=frame_caches,
            available_cameras_logical_ids=available_cameras_logical_ids,
            desired_cameras_logical_ids=desired_cameras_logical_ids,
            camera_specs=camera_specs,
            rectification_cfg=cfg.rectification,
            rectifiers=rectifiers,
        )

        return session

    def add_image(
        self, logical_id: str, image_tensor: np.ndarray, timestamp_us: int
    ) -> None:
        """向指定相机追加一条图像观测。"""
        if logical_id not in self.frame_caches:
            raise ValueError(
                f"Camera {logical_id} not in desired cameras: {list(self.frame_caches.keys())}"
            )
        self.frame_caches[logical_id].add_image(timestamp_us, image_tensor)

    def all_cameras_ready(self) -> bool:
        """检查所有相机是否都已具备足够帧数以执行推理。"""
        return all(cache.has_enough_frames() for cache in self.frame_caches.values())

    def min_frame_count(self) -> int:
        """返回所有相机中最小的帧数。"""
        if not self.frame_caches:
            return 0
        return min(cache.frame_count() for cache in self.frame_caches.values())

    def _maybe_build_rectifier(
        self, logical_id: str, source_resolution_hw: tuple[int, int]
    ) -> Optional[FthetaToPinholeRectifier]:
        """在已知真实输入分辨率后，构建并缓存对应的图像矫正器。"""

        # 检查配置中是否为该目标相机声明了矫正器
        if self.rectification_cfg is None or logical_id not in self.rectification_cfg:
            return None

        # 检查该相机是否已经构建过矫正器
        if self.rectifiers.get(logical_id) is not None:
            return self.rectifiers[logical_id]

        # 构建矫正器
        rectifier = build_ftheta_rectifier_for_resolution(
            camera_proto=self.camera_specs[logical_id],
            target_cfg=self.rectification_cfg[logical_id],
            source_resolution_hw=source_resolution_hw,
        )
        self.rectifiers[logical_id] = rectifier
        logger.debug(
            "Built f-theta rectifier for %s using source resolution %s",
            logical_id,
            source_resolution_hw,
        )
        return rectifier

    def rectify_image(self, logical_id: str, image: Image.Image) -> Image.Image:
        """若该 `logical_id` 配置了矫正规则，则对图像执行矫正。"""
        source_resolution_hw = (image.height, image.width)

        # 只能延迟构建，因为只有收到第一张图时才知道真实输入分辨率。
        # （available cameras 描述的是原生相机分辨率，而不是渲染分辨率。）
        rectifier = self._maybe_build_rectifier(logical_id, source_resolution_hw)

        if rectifier is None:
            return image
        return Image.fromarray(rectifier.rectify(np.array(image)))

    def add_egoposes(self, egoposes: Trajectory) -> None:
        """追加局部坐标系下的 rig-est 位姿观测。"""
        self.poses.extend(egoposes.poses)
        self.poses = sorted(self.poses, key=lambda pose: pose.timestamp_us)
        logger.debug(f"poses: {self.poses}")

    def add_dynamic_state(
        self, timestamp_us: int, dynamic_state: Optional[DynamicState]
    ) -> None:
        """在指定时间戳追加一条动态状态观测。

        参数:
            timestamp_us: 该观测对应的微秒级时间戳。
            dynamic_state: rig 坐标系下的动态状态（速度、加速度等）；
                如果客户端未提供，则可能为 `None`。
        """
        if dynamic_state is None:
            raise ValueError("Dynamic state is required")
        self.dynamic_states.append((timestamp_us, dynamic_state))
        self.dynamic_states = sorted(self.dynamic_states, key=lambda x: x[0])
        logger.debug(
            f"dynamic_state at {timestamp_us}: "
            f"lin_vel=({dynamic_state.linear_velocity.x:.2f}, "
            f"{dynamic_state.linear_velocity.y:.2f}, "
            f"{dynamic_state.linear_velocity.z:.2f})"
        )

    def update_command_from_route(
        self,
        route: Route,
        use_waypoint_commands: bool,
        command_distance_threshold: Optional[float] = None,
        min_lookahead_distance: Optional[float] = None,
    ) -> None:
        """利用 route 几何信息，从 waypoint 推导驾驶指令。

        注意：该函数处理的是 `RouteRequest`，默认认为 waypoint 已处于真实的 rig 坐标系中。

        参数:
            route: 包含 rig 坐标系 waypoint 的路线对象。
            use_waypoint_commands: 是否根据 waypoint 推导导航指令。
            command_distance_threshold: 判定转向指令的横向距离阈值（米）；
                超过该阈值的 waypoint 会触发 LEFT/RIGHT 指令。
            min_lookahead_distance: 作为指令推导目标点时所需满足的最小前向距离（米）。
        """
        if not use_waypoint_commands or len(route.waypoints) < 1:
            return

        if len(self.poses) == 0:
            return

        if command_distance_threshold is None or min_lookahead_distance is None:
            raise ValueError(
                "command_distance_threshold and min_lookahead_distance must be provided "
                "when use_waypoint_commands is True"
            )

        # 调用导航模块推导当前指令
        self.current_command = determine_command_from_route(
            route=route,
            command_distance_threshold=command_distance_threshold,
            min_lookahead_distance=min_lookahead_distance,
        )

        logger.debug(
            "Command updated: %s",
            self.current_command.name,
        )


def async_log_call(func: Callable) -> Callable:
    """为 gRPC 调用（同步或异步）补充日志的装饰器辅助函数。"""

    @functools.wraps(func)
    async def async_wrapped(*args: Any, **kwargs: Any) -> Any:
        """
        功能: 把原始处理函数包装成异步协程入口，在协程环境中补充日志后继续调用原函数。
        
        输入:
            args: 可变位置参数，用于补充函数调用所需的附加输入。
            kwargs: 可变关键字参数，用于补充命名输入配置。
        输出:
            返回类型为 `Any` 的处理结果。
        """
        try:
            logger.debug("Calling %s", func.__name__)
            return await func(*args, **kwargs)
        except Exception:  # pragma: no cover - logging assistance
            logger.exception("Exception in %s", func.__name__)
            raise

    return async_wrapped


def _create_model(
    cfg: ModelConfig,
    device: torch.device,
    camera_ids: list[str],
    context_length: int | None,
    output_frequency_hz: int,
) -> BaseTrajectoryModel:
    """通过工厂方式创建合适的模型实例。

    该函数使用 `alpasim.models` 插件注册表发现并实例化模型。
    每个已注册模型类都提供 `from_config()` 类方法，从通用参数集合中提取自身所需参数，
    因此这里不需要写任何模型类型分支。

    参数:
        cfg: 模型配置（其中 `cfg.model_type` 是插件入口名）。
        device: 模型加载到的 Torch 设备。
        camera_ids: 按顺序排列的相机逻辑 ID 列表。
        context_length: 时间上下文帧数（`None` 时使用模型默认值）。
        output_frequency_hz: 轨迹输出频率，单位 Hz。

    返回:
        实现了 `BaseTrajectoryModel` 的模型实例。

    异常:
        PluginNotFoundError: 当 `model_type` 在插件注册表中不存在时抛出。
    """
    model_cls = model_registry.get(cfg.model_type)
    return model_cls.from_config(
        cfg, device, camera_ids, context_length, output_frequency_hz
    )


class EgoDriverService(EgodriverServiceServicer):
    """支持多种模型后端的统一策略服务。"""

    def __init__(
        self,
        cfg: DriverConfig,
        loop: asyncio.AbstractEventLoop,
        grpc_server: grpc.aio.Server,
    ) -> None:
        """初始化 Ego Driver 服务。

        负责建立模型后端，并启动一个后台 worker 线程来执行批量推理。

        参数:
            cfg: 包含模型路径和推理参数的 Hydra 配置。
            loop: asyncio 事件循环，用于协同异步操作，
                并把 worker 线程里的 future 回调调度回异步 gRPC handler。
            grpc_server: 用于注册服务的 gRPC server 实例。
        """

        # 私有成员
        self._cfg = cfg
        self._loop = loop
        self._grpc_server = grpc_server

        # 选择运行设备
        self._device = torch.device(
            cfg.model.device if torch.cuda.is_available() else "cpu"
        )

        # 通过工厂方法创建模型
        self._model = _create_model(
            cfg.model,
            self._device,
            camera_ids=cfg.inference.use_cameras,
            context_length=cfg.inference.context_length,
            output_frequency_hz=cfg.inference.output_frequency_hz,
        )

        # 从配置覆盖项或模型默认值中确定上下文长度
        self._context_length = (
            cfg.inference.context_length
            if cfg.inference.context_length is not None
            else self._model.context_length
        )

        logger.info(
            "Initialized %s model with %d cameras, context_length=%d",
            cfg.model.model_type,
            self._model.num_cameras,
            self._context_length,
        )

        self._max_batch_size = cfg.inference.max_batch_size
        self._job_queue: queue.Queue[DriveJob | object] = queue.Queue()
        self._worker_stop = threading.Event()
        self._worker_thread = threading.Thread(
            target=self._worker_main,
            name="ego-driver-worker",
            daemon=True,
        )
        self._sessions: dict[str, Session] = {}

        # 若启用轨迹优化器，则在这里初始化
        self._trajectory_optimizer: Optional[TrajectoryOptimizer] = None
        self._vehicle_constraints: Optional[VehicleConstraints] = None
        if cfg.trajectory_optimizer.enabled:
            opt_cfg = cfg.trajectory_optimizer
            self._trajectory_optimizer = TrajectoryOptimizer(
                smoothness_weight=opt_cfg.smoothness_weight,
                deviation_weight=opt_cfg.deviation_weight,
                comfort_weight=opt_cfg.comfort_weight,
                max_iterations=opt_cfg.max_iterations,
                enable_frenet_retiming=opt_cfg.retime_in_frenet,
                retime_alpha=opt_cfg.retime_alpha,
            )
            self._vehicle_constraints = VehicleConstraints(
                max_deviation=opt_cfg.max_deviation,
                max_heading_change=opt_cfg.max_heading_change,
                max_speed=opt_cfg.max_speed,
                max_accel=opt_cfg.max_accel,
                max_abs_yaw_rate=opt_cfg.max_abs_yaw_rate,
                max_abs_yaw_acc=opt_cfg.max_abs_yaw_acc,
                max_lon_acc_pos=opt_cfg.max_lon_acc_pos,
                max_lon_acc_neg=opt_cfg.max_lon_acc_neg,
                max_abs_lon_jerk=opt_cfg.max_abs_lon_jerk,
            )

            logger.info(
                "Trajectory optimizer enabled with retiming=%s, alpha=%.2f",
                opt_cfg.retime_in_frenet,
                opt_cfg.retime_alpha,
            )
            logger.info(f"Trajectory optimizer config: {opt_cfg}")

        self._worker_thread.start()

    async def stop_worker(self) -> None:
        """通知 worker 线程停止，并等待其退出。"""
        if not self._worker_stop.is_set():
            self._worker_stop.set()
            self._job_queue.put_nowait(_SENTINEL_JOB)
        if self._worker_thread.is_alive():
            await asyncio.to_thread(self._worker_thread.join)

    def _worker_main(self) -> None:
        """阻塞式 worker 主循环，负责把 drive 任务打包成批次执行推理。"""
        torch.set_grad_enabled(False)
        batch_count = 0
        total_items = 0
        while True:
            if self._worker_stop.is_set():
                break

            # 至少先取到一个任务
            try:
                job = self._job_queue.get()
            except queue.Empty:
                continue

            # 检查是否需要停止
            if job is _SENTINEL_JOB:
                break

            batch: list[DriveJob] = [job]

            # 尽可能多地继续取任务形成批次
            stop_after_batch = False
            while len(batch) < self._max_batch_size:
                try:
                    next_job = self._job_queue.get_nowait()
                except queue.Empty:
                    break
                if next_job is _SENTINEL_JOB:
                    stop_after_batch = True
                    break
                batch.append(next_job)

            try:
                logger.debug("Running inference batch of size %s", len(batch))
                responses = self._run_batch(batch)
                batch_count += 1
                total_items += len(batch)
                if batch_count % 100 == 0:
                    logger.info(
                        "Inference batches: %d processed, %d total items, avg size %.1f",
                        batch_count,
                        total_items,
                        total_items / batch_count,
                    )
            except Exception as exc:
                logger.exception("Inference batch failed")
                for pending_job in batch:
                    self._loop.call_soon_threadsafe(
                        pending_job.result.set_exception, exc
                    )
            else:
                logger.debug("Inference batch succeeded")
                for pending_job, response in zip(batch, responses, strict=True):
                    self._loop.call_soon_threadsafe(
                        pending_job.result.set_result, response
                    )

            if stop_after_batch:
                break

        # worker 循环结束后，统一发出停止信号
        self._worker_stop.set()
        while True:
            try:
                leftover = self._job_queue.get_nowait()
            except queue.Empty:
                break
            if leftover is _SENTINEL_JOB:
                continue
            self._loop.call_soon_threadsafe(leftover.result.cancel)

    def _get_speed_and_acceleration(self, session: Session) -> tuple[float, float]:
        """从 session 的动态状态中提取速度与加速度。

        当前实现直接读取最新动态状态；若 session 中没有动态状态，会直接报错。

        参数:
            session: 包含动态状态历史的 session。

        返回:
            `(speed_m_s, acceleration_m_s2)` 二元组。

        异常:
            ValueError: session 中没有任何动态状态时抛出。
        """
        if not session.dynamic_states:
            raise ValueError(
                "No dynamic states available in session. "
                "Ensure egomotion observations are submitted before calling drive."
            )

        _, state = session.dynamic_states[-1]
        speed = np.sqrt(state.linear_velocity.x**2 + state.linear_velocity.y**2)
        acceleration = state.linear_acceleration.x

        return float(speed), float(acceleration)

    def _prepare_camera_images(self, session: Session) -> CameraImages:
        """从所有相机的帧缓存中收集原始图像。

        返回值是 `camera_id -> CameraFrame 列表` 的映射，
        每个列表长度都等于 `context_length`。
        """
        camera_images: CameraImages = {}

        for cam_id in self._model.camera_ids:
            frame_cache = session.frame_caches[cam_id]
            entries = frame_cache.latest_frame_entries(self._context_length)
            camera_images[cam_id] = [(e.timestamp_us, e.image) for e in entries]

        return camera_images

    def _maybe_save_rectification_debug_image(
        self,
        pre_image: Image.Image,
        post_image: Image.Image,
        scene_id: str,
        logical_id: str,
        timestamp_us: int,
    ) -> None:
        """将矫正前后的图像并排保存，便于调试。"""

        if not self._cfg.plot_debug_images:
            return

        if not self._cfg.output_dir:
            logger.warning("Output directory is not set; skipping rectification dump")
            return

        session_folder = os.path.join(
            self._cfg.output_dir, scene_id, "rectification_debug"
        )
        os.makedirs(session_folder, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].imshow(np.array(pre_image))
        axes[0].set_title(f"Pre-rectification ({pre_image.width}x{pre_image.height})")
        axes[0].axis("off")

        axes[1].imshow(np.array(post_image))
        axes[1].set_title(
            f"Post-rectification ({post_image.width}x{post_image.height})"
        )
        axes[1].axis("off")

        fig.suptitle(f"{logical_id} @ {timestamp_us} µs")
        fig.tight_layout()

        filename = f"{timestamp_us}_{logical_id}_rectification.png"
        output_path = os.path.join(session_folder, filename)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _run_batch(self, batch: list[DriveJob]) -> list[ModelPrediction]:
        """基于模型抽象，对一批任务执行推理。

        会为每个任务构造一个 `PredictionInput`，再统一调用 `predict_batch()`；
        模型实现可以重写该接口以利用 GPU 级别的批处理。
        """
        inputs = []
        for job in batch:
            speed, acceleration = self._get_speed_and_acceleration(job.session)
            inputs.append(
                PredictionInput(
                    camera_images=self._prepare_camera_images(job.session),
                    command=job.command,
                    speed=speed,
                    acceleration=acceleration,
                    ego_pose_history=job.session.poses,
                )
            )
        return self._model.predict_batch(inputs)

    @async_log_call
    async def start_session(
        self, request: DriveSessionRequest, context: grpc.aio.ServicerContext
    ) -> SessionRequestStatus:
        """
        功能: 为新的 driver 会话创建并注册 `Session`，把请求中的相机与上下文信息整理成后续推理可复用的会话状态。
        
        输入:
            request: 类型为 `DriveSessionRequest` 的输入参数。
            context: 类型为 `grpc.aio.ServicerContext` 的输入参数。
        输出:
            返回类型为 `SessionRequestStatus` 的处理结果。
        """
        if request.session_uuid in self._sessions:
            context.abort(
                grpc.StatusCode.ALREADY_EXISTS,
                f"Session {request.session_uuid} already exists.",
            )
            return SessionRequestStatus()

        logger.info(
            "Starting %s session %s",
            self._cfg.model.model_type,
            request.session_uuid,
        )
        session = Session.create(
            request,
            self._cfg,
            self._context_length,
            subsample_factor=self._cfg.inference.subsample_factor,
        )
        self._sessions[request.session_uuid] = session

        return SessionRequestStatus()

    @async_log_call
    async def close_session(
        self, request: DriveSessionCloseRequest, context: grpc.aio.ServicerContext
    ) -> Empty:
        """
        功能: 按 `session_uuid` 移除已存在的 driver 会话，释放该会话缓存的帧序列和上下文状态。
        
        输入:
            request: 类型为 `DriveSessionCloseRequest` 的输入参数。
            context: 类型为 `grpc.aio.ServicerContext` 的输入参数。
        输出:
            返回类型为 `Empty` 的处理结果。
        """
        if request.session_uuid not in self._sessions:
            raise KeyError(f"Session {request.session_uuid} does not exist.")

        logger.info(f"Closing session {request.session_uuid}")
        del self._sessions[request.session_uuid]
        return Empty()

    @async_log_call
    async def get_version(
        self, request: Empty, context: grpc.aio.ServicerContext
    ) -> VersionId:
        """
        功能: 返回 driver 服务的版本信息，供 runtime 建连后做服务兼容性检查。
        
        输入:
            request: 类型为 `Empty` 的输入参数。
            context: 类型为 `grpc.aio.ServicerContext` 的输入参数。
        输出:
            返回类型为 `VersionId` 的处理结果。
        """
        driver_version = version("alpasim_driver")
        model_type = self._cfg.model.model_type
        return VersionId(
            version_id=f"{model_type}-driver-{driver_version}",
            git_hash="unknown",
            grpc_api_version=API_VERSION_MESSAGE,
        )

    @async_log_call
    async def submit_image_observation(
        self, request: RolloutCameraImage, context: grpc.aio.ServicerContext
    ) -> Empty:
        """
        功能: 把单帧相机图像写入对应 session 的帧缓存，为后续 driver 推理准备多帧视觉上下文。
        
        输入:
            request: 类型为 `RolloutCameraImage` 的输入参数。
            context: 类型为 `grpc.aio.ServicerContext` 的输入参数。
        输出:
            返回类型为 `Empty` 的处理结果。
        """
        grpc_image = request.camera_image
        image = Image.open(BytesIO(grpc_image.image_bytes))
        session = self._sessions[request.session_uuid]
        if grpc_image.logical_id not in session.desired_cameras_logical_ids:
            raise ValueError(f"Camera {grpc_image.logical_id} not in desired cameras")

        rectified_image = session.rectify_image(grpc_image.logical_id, image)
        self._maybe_save_rectification_debug_image(
            image,
            rectified_image,
            session.debug_scene_id,
            grpc_image.logical_id,
            grpc_image.frame_end_us,
        )
        session.add_image(
            grpc_image.logical_id,
            np.array(rectified_image),
            grpc_image.frame_end_us,
        )

        return Empty()

    @async_log_call
    async def submit_egomotion_observation(
        self, request: RolloutEgoTrajectory, context: grpc.aio.ServicerContext
    ) -> Empty:
        """
        功能: 记录当前 ego 位姿与动态状态观测，供 driver 在推理时对齐车辆历史状态。
        
        输入:
            request: 类型为 `RolloutEgoTrajectory` 的输入参数。
            context: 类型为 `grpc.aio.ServicerContext` 的输入参数。
        输出:
            返回类型为 `Empty` 的处理结果。
        """
        session = self._sessions[request.session_uuid]

        session.add_egoposes(request.trajectory)

        # 如果请求中带了动态状态，就一并记录（rig 坐标系下的速度、加速度等）
        # 这些条目与 trajectory.poses 一一对应
        for pose, dynamic_state in zip(
            request.trajectory.poses, request.dynamic_states, strict=True
        ):
            session.add_dynamic_state(pose.timestamp_us, dynamic_state)

        return Empty()

    @async_log_call
    async def submit_route(
        self, request: RouteRequest, context: grpc.aio.ServicerContext
    ) -> Empty:
        """
        功能: 接收并缓存当前 session 的 route 信息，供导航命令推断和轨迹生成使用。
        
        输入:
            request: 类型为 `RouteRequest` 的输入参数。
            context: 类型为 `grpc.aio.ServicerContext` 的输入参数。
        输出:
            返回类型为 `Empty` 的处理结果。
        """
        logger.debug("submit_route: waypoint count=%s", len(request.route.waypoints))
        if self._cfg.route is not None:
            self._sessions[request.session_uuid].update_command_from_route(
                request.route,
                self._cfg.route.use_waypoint_commands,
                self._cfg.route.command_distance_threshold,
                self._cfg.route.min_lookahead_distance,
            )
        else:
            self._sessions[request.session_uuid].update_command_from_route(
                request.route,
                use_waypoint_commands=False,
            )
        return Empty()

    @async_log_call
    async def submit_recording_ground_truth(
        self, request: GroundTruthRequest, context: grpc.aio.ServicerContext
    ) -> Empty:
        """
        功能: 缓存录制数据中的真值轨迹，供需要 GT 辅助的 driver 模型读取。
        
        输入:
            request: 类型为 `GroundTruthRequest` 的输入参数。
            context: 类型为 `grpc.aio.ServicerContext` 的输入参数。
        输出:
            返回类型为 `Empty` 的处理结果。
        """
        logger.debug("Ground truth received but not used by driver")
        return Empty()

    def _check_frames_ready(self, session: Session) -> bool:
        """检查所有相机是否都有足够帧数可供推理。"""
        return session.all_cameras_ready()

    @async_log_call
    async def drive(
        self, request: DriveRequest, context: grpc.aio.ServicerContext
    ) -> DriveResponse:
        """
        功能: 整理当前 session 的图像、位姿与导航信息，调用后台推理流程并返回 driver 的规划结果。
        
        输入:
            request: 类型为 `DriveRequest` 的输入参数。
            context: 类型为 `grpc.aio.ServicerContext` 的输入参数。
        输出:
            返回类型为 `DriveResponse` 的处理结果。
        """
        if request.session_uuid not in self._sessions:
            raise KeyError(f"Session {request.session_uuid} not found")

        session = self._sessions[request.session_uuid]

        if not self._check_frames_ready(session):
            empty_traj = Trajectory()
            # 从第一个缓存中读取所需最小帧数（所有缓存配置相同）
            min_required = next(
                iter(session.frame_caches.values())
            ).min_frames_required()
            logger.debug(
                "Drive request received with insufficient frames: "
                "got %s min frames across cameras, need at least %s frames "
                "(context_length=%s, subsample_factor=%s). Returning empty trajectory",
                session.min_frame_count(),
                min_required,
                self._context_length,
                self._cfg.inference.subsample_factor,
            )
            return DriveResponse(
                trajectory=empty_traj,
            )

        pose_snapshot = session.poses[-1] if session.poses else None
        logger.debug(f"pose_snapshot: {pose_snapshot}")
        if pose_snapshot is None:
            empty_traj = Trajectory()
            logger.debug(
                "Drive request received with no pose snapshot available "
                "(poses list length: %s). Returning empty trajectory",
                len(session.poses),
            )
            return DriveResponse(
                trajectory=empty_traj,
            )

        future: asyncio.Future[ModelPrediction] = self._loop.create_future()
        job = DriveJob(
            session_id=request.session_uuid,
            session=session,
            command=session.current_command,
            pose=pose_snapshot,
            timestamp_us=request.time_now_us,
            result=future,
        )
        self._job_queue.put_nowait(job)

        prediction = await future

        # 将模型预测结果转换为 Alpasim 轨迹格式
        alpasim_traj: Trajectory = self._convert_prediction_to_alpasim_trajectory(
            prediction, job.pose, job.timestamp_us
        )
        reasoning_text: str | None = prediction.reasoning_text

        debug_data = {
            "command": int(session.current_command),
            "command_name": session.current_command.name,
            "num_frames": {
                cam_id: cache.frame_count()
                for cam_id, cache in session.frame_caches.items()
            },
            "num_cameras": len(session.frame_caches),
            "num_poses": len(session.poses),
            "trajectory_points": len(alpasim_traj.poses),
            "reasoning_text": reasoning_text,
        }
        debug_info = DriveResponse.DebugInfo(
            unstructured_debug_info=pickle.dumps(debug_data)
        )
        response = DriveResponse(trajectory=alpasim_traj, debug_info=debug_info)

        logger.debug("Returning drive response at time %s", request.time_now_us)
        return response

    def _convert_prediction_to_alpasim_trajectory(
        self,
        prediction: ModelPrediction,
        current_pose: PoseAtTime,
        time_now_us: int,
    ) -> Trajectory:
        """将模型预测结果转换为 Alpasim 的轨迹 protobuf 格式。

        如果模型直接给出了航向角，就直接使用；
        否则仍沿用现有行为，由位置增量推导航向。

        参数:
            prediction: 包含 `trajectory_xy` 和可选 `headings` 的模型预测结果。
            current_pose: 局部坐标系下的当前车辆位姿。
            time_now_us: 当前时刻的微秒级时间戳。

        返回:
            Alpasim 的 `Trajectory` protobuf 消息。
        """
        trajectory = Trajectory()

        model_trajectory = prediction.trajectory_xy
        if model_trajectory is None or len(model_trajectory) == 0:
            return trajectory

        trajectory.poses.append(current_pose)

        curr_z = current_pose.pose.vec.z
        frequency_hz = self._model.output_frequency_hz
        time_delta_us = int(1_000_000 / frequency_hz)
        time_step = 1.0 / frequency_hz

        # 如果启用了轨迹优化，则先在 rig 坐标系下优化轨迹
        optimized_trajectory = model_trajectory
        if self._trajectory_optimizer is not None and len(model_trajectory) >= 2:
            # 先补上航向，构造给优化器使用的 [N, 3] 轨迹
            rig_trajectory = add_heading_to_trajectory(model_trajectory)

            # 执行优化
            opt_cfg = self._cfg.trajectory_optimizer
            result = self._trajectory_optimizer.optimize(
                trajectory=rig_trajectory,
                time_step=time_step,
                vehicle_constraints=self._vehicle_constraints,
                retime_in_frenet=opt_cfg.retime_in_frenet,
                retime_alpha=opt_cfg.retime_alpha,
            )

            if result.success:
                # 从优化后的轨迹中提取 x、y
                optimized_trajectory = result.trajectory[:, :2]
                logger.debug(
                    "Trajectory optimization succeeded: iterations=%s, cost=%.4f",
                    result.iterations,
                    result.final_cost,
                )
            else:
                logger.warning("Trajectory optimization failed: %s", result.message)

        # 将 rig 坐标系下的位移偏移转换为局部坐标系位置
        local_positions = _rig_est_offsets_to_local_positions(
            current_pose, optimized_trajectory
        )
        num_positions = local_positions.shape[0]

        if num_positions == 0:
            return trajectory

        # 预先计算各个轨迹点的时间戳
        steps = np.arange(1, num_positions + 1, dtype=np.int64)
        timestamps_us = (time_now_us + steps * time_delta_us).tolist()

        # 将模型给出的 rig 航向转换到局部坐标系
        current_yaw = _quat_to_yaw(current_pose.pose.quat)
        local_yaws = prediction.headings + current_yaw

        for local_xy, yaw, timestamp_us in zip(
            local_positions, local_yaws, timestamps_us, strict=True
        ):
            local_x, local_y = map(float, local_xy)

            trajectory.poses.append(
                PoseAtTime(
                    pose=Pose(
                        vec=Vec3(x=local_x, y=local_y, z=curr_z),
                        quat=_yaw_to_quat(float(yaw)),
                    ),
                    timestamp_us=timestamp_us,
                )
            )

        return trajectory

    @async_log_call
    async def shut_down(
        self, request: Empty, context: grpc.aio.ServicerContext
    ) -> Empty:
        """
        功能: 响应关闭请求并触发优雅停机流程，释放当前服务占用的运行资源。
        
        输入:
            request: 类型为 `Empty` 的输入参数。
            context: 类型为 `grpc.aio.ServicerContext` 的输入参数。
        输出:
            返回类型为 `Empty` 的处理结果。
        """
        logger.info("shut_down requested, scheduling deferred shutdown")
        # 把真正的停机动作延后到 RPC 返回之后，避免当前调用自己把自己取消掉。
        asyncio.create_task(self._deferred_shutdown())
        return Empty()

    async def _deferred_shutdown(self) -> None:
        """在 `shut_down` RPC 返回之后再关闭 server 和 worker。

        之所以采用延后执行的方式，是为了避免在关闭 gRPC server 时把当前
        `shut_down` 调用本身也一起取消，从而触发 `asyncio.exceptions.CancelledError`。
        """
        # 稍等片刻，确保 `shut_down` 的响应已经成功发回客户端。
        await asyncio.sleep(0.1)
        logger.info("Executing deferred shutdown")
        await self._grpc_server.stop(grace=None)
        await self.stop_worker()


async def serve(cfg: DriverConfig) -> None:
    """启动承载 driver 服务的 gRPC 服务器。"""
    server = grpc.aio.server()
    loop = asyncio.get_running_loop()

    service = EgoDriverService(
        cfg=cfg,
        loop=loop,
        grpc_server=server,
    )
    add_EgodriverServiceServicer_to_server(service, server)

    address = f"{cfg.host}:{cfg.port}"
    server.add_insecure_port(address)

    await server.start()
    external_ip = _get_external_ip()
    logger.info(
        "Starting %s driver on %s (external IP: %s:%d)",
        cfg.model.model_type,
        address,
        external_ip,
        cfg.port,
    )

    try:
        await server.wait_for_termination()
    finally:
        await service.stop_worker()


def _run_grpc_in_thread(cfg: DriverConfig, ready_event: threading.Event) -> None:
    """在后台线程中运行 gRPC 服务器。

    当主线程必须留给 GUI 使用时会走这条路径，例如 macOS 上的 `ManualModel`。

    参数:
        cfg: driver 配置。
        ready_event: 用于通知主线程“服务和模型已经完成初始化”的事件对象。
    """

    async def serve_with_signal() -> None:
        """
        功能: 启动 driver gRPC 服务，并注册信号处理逻辑以支持优雅退出。
        
        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        server = grpc.aio.server()
        loop = asyncio.get_running_loop()

        service = EgoDriverService(
            cfg=cfg,
            loop=loop,
            grpc_server=server,
        )
        add_EgodriverServiceServicer_to_server(service, server)

        address = f"{cfg.host}:{cfg.port}"
        server.add_insecure_port(address)

        await server.start()
        external_ip = _get_external_ip()
        logger.info(
            "Starting %s driver on %s (external IP: %s:%d)",
            cfg.model.model_type,
            address,
            external_ip,
            cfg.port,
        )

        # 通知主线程：服务和模型已经创建完成，可以进入 GUI 主循环了。
        ready_event.set()

        try:
            await server.wait_for_termination()
        finally:
            await service.stop_worker()

    asyncio.run(serve_with_signal())


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="driver",
)
def main(hydra_cfg: DriverConfig) -> None:
    """driver 服务的主入口函数。"""
    schema = OmegaConf.structured(DriverConfig)
    cfg = cast(DriverConfig, OmegaConf.merge(schema, hydra_cfg))

    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s.%(msecs)03d %(levelname)s:\t%(message)s",
        datefmt="%H:%M:%S",
    )

    if cfg.output_dir:
        os.makedirs(cfg.output_dir, exist_ok=True)
        config_filename = f"{cfg.model.model_type}-driver.yaml"
        OmegaConf.save(cfg, os.path.join(cfg.output_dir, config_filename), resolve=True)

    # `ManualModel` 需要把 GUI 放到主线程，把 gRPC 放到后台线程。
    # 这是 macOS（Cocoa）的硬性要求；Linux 也沿用同样模式，便于统一维护。
    if cfg.model.model_type == "manual":
        logger.info("Starting gRPC server in background thread (GUI mode)")

        ready_event = threading.Event()
        grpc_thread = threading.Thread(
            target=_run_grpc_in_thread,
            args=(cfg, ready_event),
            name="grpc-server",
            daemon=True,
        )
        grpc_thread.start()

        # 等待后台线程把服务和 ManualModel 都初始化完成。
        ready_event.wait(timeout=30.0)

        # 使用单例 GUI 实例在主线程运行 pygame 事件循环。
        if ManualModel._gui_instance is not None:
            ManualModel._gui_instance.run_main_loop()
        else:
            logger.warning("ManualModel GUI not initialized, waiting for gRPC thread")
            grpc_thread.join()

        return

    asyncio.run(serve(cfg))


if __name__ == "__main__":
    main()
