# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

# SPDX-License-Identifier: Apache-2.0

"""面向运行时的相机定义目录（Camera Catalog）。

本模块提供 CameraDefinition（单个相机的完整定义）和 CameraCatalog（场景级别的
相机注册表）。CameraCatalog 合并来自 sensorsim 的相机数据与本地配置覆盖项，
支持按场景缓存最终的相机定义。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np
from alpasim_grpc.v0 import sensorsim_pb2
from alpasim_runtime.config import (
    CameraDefinitionConfig,
    FthetaConfig,
    OpenCVFisheyeConfig,
    OpenCVPinholeConfig,
)
from alpasim_utils.geometry import Pose, pose_from_grpc, pose_to_grpc

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraDefinition:
    """定义场景中可用的单个相机。

    字段说明：
    - `logical_id`：相机的唯一标识符，被 `RuntimeCamera` 引用，用于指定渲染哪个相机。
    - `intrinsics`：相机的内参（焦距、主点、畸变系数等）。
    - `rig_to_camera`：相机在传感器 rig 坐标系中的位姿。
    """

    logical_id: str
    intrinsics: sensorsim_pb2.CameraSpec
    rig_to_camera: Pose

    def copy(self) -> CameraDefinition:
        """返回当前相机定义的深拷贝。"""
        # 深拷贝 protobuf 内参消息
        spec = sensorsim_pb2.CameraSpec()
        spec.CopyFrom(self.intrinsics)
        return CameraDefinition(
            logical_id=self.logical_id,
            intrinsics=spec,
            rig_to_camera=self.rig_to_camera.clone(),
        )

    @property
    def native_resolution_hw(self) -> tuple[int, int]:
        """返回传感器的原生分辨率，格式为 (height, width)。"""
        return (self.intrinsics.resolution_h, self.intrinsics.resolution_w)

    def as_proto(self) -> sensorsim_pb2.AvailableCamerasReturn.AvailableCamera:
        """将当前相机定义序列化为 `AvailableCamera` protobuf 消息。"""
        proto = sensorsim_pb2.AvailableCamerasReturn.AvailableCamera(
            logical_id=self.logical_id,
        )
        proto.intrinsics.CopyFrom(self.intrinsics)
        proto.rig_to_camera.CopyFrom(pose_to_grpc(self.rig_to_camera))
        return proto

    @staticmethod
    def _pose_from_config(
        translation_m: tuple[float, float, float],
        rotation_xyzw: tuple[float, float, float, float],
    ) -> Pose:
        """从配置中解析并验证位姿，转换为 `Pose` 对象。

        参数：
            translation_m: 平移向量，单位为米，格式 (x, y, z)。
            rotation_xyzw: 旋转四元数，格式 (x, y, z, w)。

        返回：
            对应的 Pose 对象（单位四元数验证由 Rust 端 Pose 构造函数完成）。
        """
        translation = np.asarray(translation_m, dtype=np.float32)
        quat = np.asarray(rotation_xyzw, dtype=np.float32)
        # 单位四元数的合法性由 Rust Pose 构造函数负责验证
        return Pose(translation, quat)

    @staticmethod
    def _apply_pinhole_intrinsics(
        spec: sensorsim_pb2.CameraSpec,
        config: OpenCVPinholeConfig | None,
    ) -> None:
        """将 OpenCV 针孔相机内参从配置写入 `spec` protobuf。

        参数：
            spec: 待填充的 CameraSpec protobuf 消息。
            config: OpenCV 针孔相机内参配置；为 None 时抛出异常。
        """
        if config is None:
            raise ValueError(
                "opencv_pinhole intrinsics must be provided for model=opencv_pinhole"
            )

        pinhole = spec.opencv_pinhole_param
        # 填充主点和焦距
        pinhole.principal_point_x = config.principal_point[0]
        pinhole.principal_point_y = config.principal_point[1]
        pinhole.focal_length_x = config.focal_length[0]
        pinhole.focal_length_y = config.focal_length[1]

        # 验证并填充畸变系数（径向 k1..k6、切向 p1/p2、薄棱镜 s1..s4）
        for [field, expected_len] in [
            ("radial", 6),
            ("tangential", 2),
            ("thin_prism", 4),
        ]:
            if len(getattr(config, field)) != expected_len:
                raise ValueError(
                    f"opencv_pinhole.{field} must provide exactly {expected_len} "
                    f"coefficients, got {len(getattr(config, field))}"
                )

        pinhole.radial_coeffs[:] = config.radial
        pinhole.tangential_coeffs[:] = config.tangential
        pinhole.thin_prism_coeffs[:] = config.thin_prism

    @staticmethod
    def _apply_fisheye_intrinsics(
        spec: sensorsim_pb2.CameraSpec,
        config: OpenCVFisheyeConfig | None,
    ) -> None:
        """将 OpenCV 鱼眼相机内参从配置写入 `spec` protobuf。

        参数：
            spec: 待填充的 CameraSpec protobuf 消息。
            config: OpenCV 鱼眼相机内参配置；为 None 时抛出异常。
        """
        if config is None:
            raise ValueError(
                "opencv_fisheye intrinsics must be provided for model=opencv_fisheye"
            )

        fisheye = spec.opencv_fisheye_param
        # 填充主点和焦距
        fisheye.principal_point_x = config.principal_point[0]
        fisheye.principal_point_y = config.principal_point[1]
        fisheye.focal_length_x = config.focal_length[0]
        fisheye.focal_length_y = config.focal_length[1]
        # 验证径向畸变系数数量（鱼眼模型固定为 4 个）
        if len(config.radial) != 4:
            raise ValueError(
                "opencv_fisheye.radial must provide exactly 4 coefficients, got "
                f"{len(config.radial)}"
            )
        fisheye.radial_coeffs[:] = config.radial
        # 最大入射角（可选）
        if config.max_angle is not None:
            fisheye.max_angle = config.max_angle

    @staticmethod
    def _apply_ftheta_intrinsics(
        spec: sensorsim_pb2.CameraSpec,
        config: FthetaConfig | None,
    ) -> None:
        """将 f-theta 相机内参从配置写入 `spec` protobuf。

        参数：
            spec: 待填充的 CameraSpec protobuf 消息。
            config: f-theta 相机内参配置；为 None 时抛出异常。
        """
        if config is None:
            raise ValueError("ftheta intrinsics must be provided for model=ftheta")

        ftheta = spec.ftheta_param
        # 填充主点坐标
        ftheta.principal_point_x = config.principal_point[0]
        ftheta.principal_point_y = config.principal_point[1]

        # 多项式方向映射：像素距离↔入射角
        mapping = {
            "pixel_to_angle": sensorsim_pb2.FthetaCameraParam.PolynomialType.PIXELDIST_TO_ANGLE,
            "angle_to_pixel": sensorsim_pb2.FthetaCameraParam.PolynomialType.ANGLE_TO_PIXELDIST,
        }
        ftheta.reference_poly = mapping[config.reference_poly]

        # 填充双向多项式系数
        ftheta.pixeldist_to_angle_poly.extend(config.pixeldist_to_angle)
        ftheta.angle_to_pixeldist_poly.extend(config.angle_to_pixeldist)
        # 最大入射角（可选）
        if config.max_angle is not None:
            ftheta.max_angle = config.max_angle
        # 线性 CDE 校正系数（可选）
        if config.linear_cde is not None:
            linear = ftheta.linear_cde
            linear.linear_c = config.linear_cde.linear_c
            linear.linear_d = config.linear_cde.linear_d
            linear.linear_e = config.linear_cde.linear_e

    @classmethod
    def _build_camera_spec(
        cls, cfg: CameraDefinitionConfig
    ) -> sensorsim_pb2.CameraSpec:
        """根据相机定义配置，构造对应的 `CameraSpec` protobuf 消息。

        参数：
            cfg: 相机定义配置对象。

        返回：
            填充完毕的 CameraSpec protobuf 消息。
        """
        # 初始化基本字段：逻辑 ID 和分辨率
        spec = sensorsim_pb2.CameraSpec(
            logical_id=cfg.logical_id,
            resolution_h=cfg.resolution_hw[0],
            resolution_w=cfg.resolution_hw[1],
        )

        # 设置快门类型（验证合法性）
        try:
            spec.shutter_type = sensorsim_pb2.ShutterType.Value(cfg.shutter_type)
        except ValueError as exc:
            valid_values = ", ".join(sensorsim_pb2.ShutterType.keys())
            raise ValueError(
                f"Unsupported shutter_type '{cfg.shutter_type}'."
                f" Expected one of: {valid_values}."
            ) from exc

        # 根据内参模型类型，填充对应的内参字段
        if cfg.intrinsics.model == "opencv_pinhole":
            cls._apply_pinhole_intrinsics(spec, cfg.intrinsics.opencv_pinhole)
        elif cfg.intrinsics.model == "opencv_fisheye":
            cls._apply_fisheye_intrinsics(spec, cfg.intrinsics.opencv_fisheye)
        elif cfg.intrinsics.model == "ftheta":
            cls._apply_ftheta_intrinsics(spec, cfg.intrinsics.ftheta)
        else:
            raise ValueError(f"Unsupported intrinsics model {cfg.intrinsics.model}")

        return spec

    @classmethod
    def from_config(cls, cfg: CameraDefinitionConfig) -> CameraDefinition:
        """从本地配置条目创建 CameraDefinition 实例。

        参数：
            cfg: 本地相机定义配置。

        返回：
            完整的 CameraDefinition 对象。
        """
        # 解析 rig→相机 位姿
        rig_to_camera = cls._pose_from_config(
            cfg.rig_to_camera.translation_m,
            cfg.rig_to_camera.rotation_xyzw,
        )
        # 构造 CameraSpec protobuf
        camera_spec = cls._build_camera_spec(cfg)
        return cls(
            logical_id=cfg.logical_id,
            intrinsics=camera_spec,
            rig_to_camera=rig_to_camera,
        )

    @classmethod
    def from_proto(
        cls, available_camera: sensorsim_pb2.AvailableCamerasReturn.AvailableCamera
    ) -> CameraDefinition:
        """从 `AvailableCamera` protobuf 消息克隆出一个 CameraDefinition 实例。

        参数：
            available_camera: 来自 sensorsim 的可用相机 protobuf 消息。

        返回：
            对应的 CameraDefinition 对象。
        """
        # 从 protobuf 解析位姿
        rig_to_camera = pose_from_grpc(available_camera.rig_to_camera)
        # 深拷贝内参 protobuf
        spec = sensorsim_pb2.CameraSpec()
        spec.CopyFrom(available_camera.intrinsics)
        return cls(
            logical_id=available_camera.logical_id,
            intrinsics=spec,
            rig_to_camera=rig_to_camera,
        )


class CameraCatalog:
    """sensorsim 与本地配置相机的统一目录。

    负责将 sensorsim 提供的相机数据与本地覆盖配置合并，
    按场景缓存最终的相机定义，供运行时查询使用。
    """

    def __init__(self, config_defs: Iterable[CameraDefinitionConfig] | None):
        """初始化相机目录，可选地传入本地覆盖配置。

        参数：
            config_defs: 部分相机定义配置列表。只有 `logical_id` 是必填项；
                其他字段（rig_to_camera、intrinsics、resolution_hw、shutter_type）
                为可选项，若提供则覆盖 sensorsim 的对应值。
        """
        # 本地覆盖配置字典：logical_id → 配置对象
        self._local_overrides: Dict[str, CameraDefinitionConfig] = {}
        for cfg in config_defs or []:
            if cfg.logical_id in self._local_overrides:
                raise ValueError(
                    f"Duplicate local camera definition for {cfg.logical_id}"
                )
            self._local_overrides[cfg.logical_id] = cfg

        # 按场景缓存的最终相机定义：scene_id → {logical_id → CameraDefinition}
        self._scene_definitions: Dict[str, Dict[str, CameraDefinition]] = {}
        # 每个场景对应的异步锁，防止并发初始化同一场景
        self._scene_locks: Dict[str, asyncio.Lock] = {}

    def _apply_override(
        self,
        base: CameraDefinition,
        override: CameraDefinitionConfig,
    ) -> CameraDefinition:
        """将部分配置覆盖应用到基准相机定义上。

        覆盖规则：仅当覆盖字段不为 None 时才应用，支持只覆盖部分字段
        （例如，只覆盖 rig_to_camera 而保留 sensorsim 的内参）。

        参数：
            base: sensorsim 提供的基准相机定义。
            override: 本地覆盖配置对象。

        返回：
            应用覆盖后的新 CameraDefinition 对象。
        """
        logical_id = base.logical_id

        # 从基准值开始，按需覆盖各字段
        intrinsics = sensorsim_pb2.CameraSpec()
        intrinsics.CopyFrom(base.intrinsics)
        rig_to_camera = base.rig_to_camera.clone()

        # 覆盖 rig→相机 位姿（如有提供）
        if override.rig_to_camera is not None:
            old_translation = tuple(base.rig_to_camera.vec3)
            old_rotation = tuple(base.rig_to_camera.quat)
            new_translation = override.rig_to_camera.translation_m
            new_rotation = override.rig_to_camera.rotation_xyzw
            logger.info(
                "[%s] Overriding rig_to_camera: "
                "translation_m %s -> %s, rotation_xyzw %s -> %s",
                logical_id,
                old_translation,
                new_translation,
                old_rotation,
                new_rotation,
            )
            rig_to_camera = CameraDefinition._pose_from_config(
                new_translation,
                new_rotation,
            )

        # 覆盖分辨率（如有提供）
        if override.resolution_hw is not None:
            old_resolution = (intrinsics.resolution_h, intrinsics.resolution_w)
            new_resolution = override.resolution_hw
            logger.info(
                "[%s] Overriding resolution_hw: %s -> %s",
                logical_id,
                old_resolution,
                new_resolution,
            )
            intrinsics.resolution_h = new_resolution[0]
            intrinsics.resolution_w = new_resolution[1]

        # 覆盖快门类型（如有提供）
        if override.shutter_type is not None:
            old_shutter = sensorsim_pb2.ShutterType.Name(intrinsics.shutter_type)
            new_shutter = override.shutter_type
            logger.info(
                "[%s] Overriding shutter_type: %s -> %s",
                logical_id,
                old_shutter,
                new_shutter,
            )
            try:
                intrinsics.shutter_type = sensorsim_pb2.ShutterType.Value(new_shutter)
            except ValueError as exc:
                valid_values = ", ".join(sensorsim_pb2.ShutterType.keys())
                raise ValueError(
                    f"Unsupported shutter_type '{new_shutter}'."
                    f" Expected one of: {valid_values}."
                ) from exc

        # 覆盖内参（如有提供，替换全部内参字段）
        if override.intrinsics is not None:
            logger.info(
                "[%s] Overriding intrinsics with model=%s",
                logical_id,
                override.intrinsics.model,
            )
            # 先清除旧内参，再应用新内参
            intrinsics.ClearField("opencv_pinhole_param")
            intrinsics.ClearField("opencv_fisheye_param")
            intrinsics.ClearField("ftheta_param")

            if override.intrinsics.model == "opencv_pinhole":
                CameraDefinition._apply_pinhole_intrinsics(
                    intrinsics, override.intrinsics.opencv_pinhole
                )
            elif override.intrinsics.model == "opencv_fisheye":
                CameraDefinition._apply_fisheye_intrinsics(
                    intrinsics, override.intrinsics.opencv_fisheye
                )
            elif override.intrinsics.model == "ftheta":
                CameraDefinition._apply_ftheta_intrinsics(
                    intrinsics, override.intrinsics.ftheta
                )
            else:
                raise ValueError(
                    f"Unsupported intrinsics model {override.intrinsics.model}"
                )

        return CameraDefinition(
            logical_id=base.logical_id,
            intrinsics=intrinsics,
            rig_to_camera=rig_to_camera,
        )

    async def merge_local_and_sensorsim_cameras(
        self,
        scene_id: str,
        sensorsim_cameras: Iterable[
            sensorsim_pb2.AvailableCamerasReturn.AvailableCamera
        ],
    ) -> None:
        """确保 `scene_id` 的相机定义已完成合并（sensorsim 数据 + 本地覆盖）。

        若该场景已经初始化，则直接返回，避免重复处理。
        使用异步锁保证并发场景初始化的正确性。

        参数：
            scene_id: 场景唯一标识符。
            sensorsim_cameras: sensorsim 返回的可用相机列表。
        """
        # 快速路径：已初始化则直接返回
        if scene_id in self._scene_definitions:
            return

        # 使用 per-scene 锁防止并发初始化
        lock = self._scene_locks.setdefault(scene_id, asyncio.Lock())
        async with lock:
            if scene_id not in self._scene_definitions:
                # 从 sensorsim 数据构建基准相机定义字典
                scene_defs: Dict[str, CameraDefinition] = {}
                for camera in sensorsim_cameras:
                    key = camera.logical_id
                    scene_defs[key] = CameraDefinition.from_proto(camera)

                # 检查本地覆盖中的 logical_id 是否都存在于 sensorsim（sensorsim 只支持修改，不支持新增）
                missing_cameras = set(self._local_overrides.keys()) - set(
                    scene_defs.keys()
                )
                if missing_cameras:
                    raise ValueError(
                        f"Local camera definitions {missing_cameras} are not "
                        f"available in sensorsim for scene '{scene_id}'."
                    )

                # 逐字段应用本地覆盖配置
                if self._local_overrides:
                    logger.info(
                        "Applying %d camera override(s) for scene '%s': %s",
                        len(self._local_overrides),
                        scene_id,
                        list(self._local_overrides.keys()),
                    )
                for logical_id, override in self._local_overrides.items():
                    base = scene_defs[logical_id]
                    scene_defs[logical_id] = self._apply_override(base, override)

                # 缓存最终合并结果
                self._scene_definitions[scene_id] = scene_defs

    def get_camera_definitions(self, scene_id: str) -> Dict[str, CameraDefinition]:
        """返回 `scene_id` 所有缓存相机定义的深拷贝字典。"""
        return {
            key: defn.copy() for key, defn in self._scene_definitions[scene_id].items()
        }

    def get_camera_definition(self, scene_id: str, logical_id: str) -> CameraDefinition:
        """返回指定 `scene_id` 和 `logical_id` 对应的相机定义的深拷贝。"""
        return self._scene_definitions[scene_id][logical_id].copy()

    def ensure_camera_defined(self, scene_id: str, logical_id: str) -> None:
        """若 `logical_id` 在 `scene_id` 中未定义，则抛出 KeyError。"""
        if logical_id not in self._scene_definitions[scene_id]:
            raise KeyError(
                f"Camera '{logical_id}' is not defined for scene '{scene_id}'"
            )


__all__ = ["CameraCatalog", "CameraDefinition"]
