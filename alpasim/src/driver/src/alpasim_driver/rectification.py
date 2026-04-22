# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""将 f-theta 相机渲染结果校正为针孔相机帧的模块。

注意：NuRec 渲染器未来将原生支持针孔相机渲染。
"""

from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

import cv2
import numpy as np
from alpasim_grpc.v0 import sensorsim_pb2

from .schema import RectificationTargetConfig

logger = logging.getLogger(__name__)


def _has_distortion(config: RectificationTargetConfig) -> bool:
    """若配置中提供了任意畸变系数则返回 True。

    参数：
        config: 校正目标配置，包含径向、切向及薄棱镜畸变系数。

    返回：
        若任一畸变系数非空则为 True，否则为 False。
    """
    return bool(config.radial or config.tangential or config.thin_prism)


def _dist_coeff_vector(config: RectificationTargetConfig) -> np.ndarray:
    """根据配置构造长度为 14 的 OpenCV 畸变系数向量。

    参数：
        config: 校正目标配置，包含各类畸变系数。

    返回：
        长度为 14 的 float64 numpy 数组，符合 OpenCV 扩展畸变模型格式。
    """
    dist = np.zeros(14, dtype=np.float64)
    # 填充径向畸变系数（最多 6 项），按 OpenCV 索引顺序映射
    for idx, value in enumerate(config.radial[:6]):
        dist[[0, 1, 4, 5, 6, 7][idx]] = value
    # 填充切向畸变系数（最多 2 项）
    for idx, value in enumerate(config.tangential[:2]):
        dist[[2, 3][idx]] = value
    # 填充薄棱镜畸变系数（最多 4 项），从索引 8 开始
    for idx, value in enumerate(config.thin_prism[:4]):
        dist[8 + idx] = value
    return dist


def _compute_overscan_scale(config: RectificationTargetConfig) -> float:
    """估算保持去畸变点在帧内所需的过扫描比例。

    启发式算法：在畸变画布上采样小网格，对采样点去畸变，
    测量其超出画布边界的最大距离，并将最大溢出量转换为统一的缩放比例。
    结果受 `max_overscan_scale` 限制。

    这是必要的，因为我们先从 f-theta 校正到针孔帧，然后再重新引入
    针孔相机的畸变。为了不在校正步骤中丢失所需图像内容，
    我们在更大的画布上进行校正，最后再裁剪。

    参数：
        config: 包含畸变系数和分辨率信息的校正目标配置。

    返回：
        过扫描比例（>=1.0），若无畸变则返回 1.0。
    """
    # 若无畸变系数，则不需要过扫描
    if not _has_distortion(config):
        return 1.0

    height, width = config.resolution_hw
    fx, fy = config.focal_length
    cx, cy = config.principal_point
    # 构建相机内参矩阵
    camera_matrix = np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    dist = _dist_coeff_vector(config)

    # 在图像上采样适度密集的网格以避免低估溢出量；
    # 计算成本极小（<200 个点的 cv2.undistortPoints 相比构建映射表可忽略不计）
    samples_x = np.linspace(0.0, width - 1.0, num=9, dtype=np.float64)
    samples_y = np.linspace(0.0, height - 1.0, num=9, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(samples_x, samples_y)
    distorted_pixels = np.stack((grid_x, grid_y), axis=-1)

    # 对网格点进行去畸变处理
    undistorted = cv2.undistortPoints(
        distorted_pixels.reshape(-1, 1, 2),
        cameraMatrix=camera_matrix,
        distCoeffs=dist,
    ).reshape(-1, 2)
    # 将归一化坐标转回像素坐标
    undistorted_pixels = np.empty_like(undistorted)
    undistorted_pixels[:, 0] = undistorted[:, 0] * fx + cx
    undistorted_pixels[:, 1] = undistorted[:, 1] * fy + cy

    # 计算各方向的溢出量
    min_x = float(np.min(undistorted_pixels[:, 0]))
    max_x = float(np.max(undistorted_pixels[:, 0]))
    min_y = float(np.min(undistorted_pixels[:, 1]))
    max_y = float(np.max(undistorted_pixels[:, 1]))

    overflow_left = max(0.0, -min_x)
    overflow_right = max(0.0, max_x - (width - 1))
    overflow_top = max(0.0, -min_y)
    overflow_bottom = max(0.0, max_y - (height - 1))

    # 加上安全边距得到所需外扩量
    margin_x = max(overflow_left, overflow_right) + float(config.safety_margin_px)
    margin_y = max(overflow_top, overflow_bottom) + float(config.safety_margin_px)

    if margin_x <= 0.0 and margin_y <= 0.0:
        return 1.0

    # 转换为均匀缩放比例，取横纵方向的最大值，并限制在允许范围内
    scale_x = 1.0 + 2.0 * margin_x / float(width)
    scale_y = 1.0 + 2.0 * margin_y / float(height)
    overscan_scale = max(scale_x, scale_y)
    overscan_scale = min(overscan_scale, float(config.max_overscan_scale))
    overscan_scale = max(1.0, overscan_scale)
    return overscan_scale


class _PinholeCamera:
    """为图像中每个像素生成单位射线的针孔相机模型。"""

    def __init__(
        self,
        focal_length: Tuple[float, float],
        principal_point: Tuple[float, float],
        resolution_hw: Tuple[int, int],
    ) -> None:
        """缓存基本内参以加速射线生成。

        参数：
            focal_length: 焦距 (fx, fy)（像素）。
            principal_point: 主点坐标 (cx, cy)（像素）。
            resolution_hw: 图像分辨率 (高, 宽)（像素）。
        """
        self._fx, self._fy = focal_length
        self._cx, self._cy = principal_point
        self._height, self._width = resolution_hw

    def unit_rays_grid(self) -> np.ndarray:
        """返回每个像素对应的单位射线网格，形状为 (H, W, 3)。

        返回：
            形状为 (H, W, 3) 的 float64 数组，每个像素对应一条归一化射线。
        """
        # 构建像素坐标网格
        xs = np.arange(self._width, dtype=np.float64)
        ys = np.arange(self._height, dtype=np.float64)
        grid_x, grid_y = np.meshgrid(xs, ys)
        # 将像素坐标转换为归一化相机坐标
        x = (grid_x - self._cx) / self._fx
        y = (grid_y - self._cy) / self._fy
        z = np.ones_like(x)
        # 堆叠为射线向量并归一化为单位长度
        rays = np.stack((x, y, z), axis=-1)
        norms = np.linalg.norm(rays, axis=-1, keepdims=True)
        norms = np.clip(norms, a_min=1e-9, a_max=None)
        return rays / norms


class _FthetaCamera:
    """使用 theta→半径多项式将单位射线投影到像素坐标的 f-theta 相机模型。"""

    def __init__(
        self,
        intrinsics: sensorsim_pb2.FthetaCameraParam,
        resolution_hw: Tuple[int, int],
    ) -> None:
        """预计算多项式和线性变换状态，用于后续投影计算。

        参数：
            intrinsics: f-theta 相机内参 protobuf 消息。
            resolution_hw: 源图像分辨率 (高, 宽)（像素）。
        """
        # 缓存角度到像素距离及像素距离到角度的多项式系数
        self._angle_to_pixeldist = np.asarray(
            intrinsics.angle_to_pixeldist_poly, dtype=np.float64
        )
        self._pixeldist_to_angle = np.asarray(
            intrinsics.pixeldist_to_angle_poly, dtype=np.float64
        )
        self._principal_point = np.array(
            [intrinsics.principal_point_x, intrinsics.principal_point_y],
            dtype=np.float64,
        )
        self._max_angle = intrinsics.max_angle
        # 若存在线性 CDE 变换（各向异性缩放），则读取；否则使用恒等变换
        if intrinsics.HasField("linear_cde"):
            linear_c = intrinsics.linear_cde.linear_c
            linear_d = intrinsics.linear_cde.linear_d
            linear_e = intrinsics.linear_cde.linear_e
        else:
            linear_c, linear_d, linear_e = 1.0, 0.0, 0.0
        self._linear_matrix = np.array(
            [[linear_c, linear_d], [linear_e, 1.0]],
            dtype=np.float64,
        )
        self._source_resolution = resolution_hw

    def ray_to_pixel(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """将射线 (N,3) 投影为像素坐标。

        参数：
            rays: 形状任意但最后一维为 3 的射线数组。

        返回：
            像素坐标数组（与输入形状一致，最后一维为 2）
            以及布尔有效性掩码（与输入形状一致去掉最后一维）。
        """
        # 展平为 (N, 3) 便于批量计算
        reshaped = rays.reshape(-1, 3).astype(np.float64)
        xy = reshaped[:, :2]
        z = reshaped[:, 2]
        # 计算射线在 XY 平面的投影长度
        xy_norm = np.linalg.norm(xy, axis=1)

        # 计算入射角 theta（仅对 z > 0 的前向射线有效）
        theta = np.zeros_like(xy_norm)
        positive_z = z > 0.0
        theta[positive_z] = np.arctan2(xy_norm[positive_z], z[positive_z])
        within_fov = theta <= self._max_angle + 1e-6

        # 通过多项式将角度转换为像素半径
        radii = np.polynomial.polynomial.polyval(theta, self._angle_to_pixeldist)
        # 避免光轴方向（xy_norm ≈ 0）发生除零错误
        with np.errstate(divide="ignore", invalid="ignore"):
            scales = np.divide(
                radii, xy_norm, out=np.zeros_like(radii), where=xy_norm > 1e-9
            )

        # 应用线性变换（CDE 矩阵）并加上主点偏移得到最终像素坐标
        offsets = xy * scales[:, None]
        pixel_offsets = offsets @ self._linear_matrix.T
        pixels = pixel_offsets + self._principal_point

        # 检查像素坐标是否在图像边界内
        height, width = self._source_resolution
        in_image = (
            (pixels[:, 0] >= -0.5)
            & (pixels[:, 0] <= width - 0.5)
            & (pixels[:, 1] >= -0.5)
            & (pixels[:, 1] <= height - 0.5)
        )
        # 有效像素须同时满足：z > 0、在视场角内、在图像内
        valid = positive_z & within_fov & in_image

        return pixels.reshape(rays.shape[:-1] + (2,)), valid.reshape(rays.shape[:-1])


class FthetaToPinholeRectifier:
    """缓存 cv2.remap 映射网格，将 f-theta 渲染结果校正为针孔相机视图。"""

    def __init__(
        self,
        source_intrinsics: sensorsim_pb2.FthetaCameraParam,
        source_resolution_hw: Tuple[int, int],
        target_intrinsics: RectificationTargetConfig,
    ) -> None:
        """预计算将 f-theta 像素映射到针孔像素的 remap 网格。

        参数：
            source_intrinsics: 源 f-theta 相机的内参。
            source_resolution_hw: 源图像分辨率 (高, 宽)（像素）。
            target_intrinsics: 目标针孔相机的内参及校正配置。
        """

        self._source_resolution = tuple(int(v) for v in source_resolution_hw)
        self._requested_resolution = tuple(
            int(v) for v in target_intrinsics.resolution_hw
        )

        self._overscan_scale = _compute_overscan_scale(target_intrinsics)
        requested_h, requested_w = self._requested_resolution
        if self._overscan_scale > 1.0:
            overscan_h = int(math.ceil(requested_h * self._overscan_scale))
            overscan_w = int(math.ceil(requested_w * self._overscan_scale))
            self._rectify_resolution = (overscan_h, overscan_w)
            margin_x = int(round((overscan_w - requested_w) / 2.0))
            margin_y = int(round((overscan_h - requested_h) / 2.0))
            self._rectify_intrinsics = RectificationTargetConfig(
                focal_length=target_intrinsics.focal_length,
                principal_point=(
                    target_intrinsics.principal_point[0] + margin_x,
                    target_intrinsics.principal_point[1] + margin_y,
                ),
                resolution_hw=self._rectify_resolution,
                radial=target_intrinsics.radial,
                tangential=target_intrinsics.tangential,
                thin_prism=target_intrinsics.thin_prism,
                max_overscan_scale=target_intrinsics.max_overscan_scale,
                safety_margin_px=target_intrinsics.safety_margin_px,
            )
            logger.info(
                "Rectification overscan scale %.3f: %s -> %s",
                self._overscan_scale,
                self._requested_resolution,
                self._rectify_resolution,
            )
        else:
            self._rectify_resolution = self._requested_resolution
            self._rectify_intrinsics = target_intrinsics

        self._crop_needed = self._rectify_resolution != self._requested_resolution
        self._crop_origin: tuple[int, int] = (0, 0)
        if self._crop_needed:
            overscan_h, overscan_w = self._rectify_resolution
            crop_x0 = int(round((overscan_w - requested_w) / 2.0))
            crop_y0 = int(round((overscan_h - requested_h) / 2.0))
            crop_x0 = max(0, min(crop_x0, overscan_w - requested_w))
            crop_y0 = max(0, min(crop_y0, overscan_h - requested_h))
            self._crop_origin = (crop_y0, crop_x0)

        self._map_x, self._map_y = self._build_maps(
            source_intrinsics, self._rectify_intrinsics
        )
        self._distort_map_x: Optional[np.ndarray] = None
        self._distort_map_y: Optional[np.ndarray] = None
        if _has_distortion(self._rectify_intrinsics):
            (
                self._distort_map_x,
                self._distort_map_y,
            ) = self._build_distortion_maps(self._rectify_intrinsics)

    def _build_maps(
        self,
        source_intrinsics: sensorsim_pb2.FthetaCameraParam,
        target_intrinsics: RectificationTargetConfig,
    ) -> tuple[np.ndarray, np.ndarray]:
        """为给定相机对生成 OpenCV remap 映射表。

        参数：
            source_intrinsics: 源 f-theta 相机内参。
            target_intrinsics: 目标针孔相机内参及分辨率。

        返回：
            (map_x, map_y)：float32 格式的 x 和 y 方向映射数组。
        """

        target_resolution = (
            int(target_intrinsics.resolution_hw[0]),
            int(target_intrinsics.resolution_hw[1]),
        )
        pinhole = _PinholeCamera(
            target_intrinsics.focal_length,
            target_intrinsics.principal_point,
            target_resolution,
        )
        rays = pinhole.unit_rays_grid()
        ftheta = _FthetaCamera(source_intrinsics, self._source_resolution)
        pixels, valid = ftheta.ray_to_pixel(rays)

        map_x = pixels[..., 0].astype(np.float32)
        map_y = pixels[..., 1].astype(np.float32)
        invalid_mask = ~valid
        map_x[invalid_mask] = -1.0
        map_y[invalid_mask] = -1.0

        return map_x, map_y

    def _build_distortion_maps(
        self,
        target_intrinsics: RectificationTargetConfig,
    ) -> tuple[np.ndarray, np.ndarray]:
        """创建将 OpenCV 畸变重新引入针孔帧的映射表。

        参数：
            target_intrinsics: 包含畸变系数的目标针孔相机配置。

        返回：
            (map_x, map_y)：float32 格式的畸变重映射数组。
        """

        height, width = (
            int(target_intrinsics.resolution_hw[0]),
            int(target_intrinsics.resolution_hw[1]),
        )
        fx, fy = target_intrinsics.focal_length
        cx, cy = target_intrinsics.principal_point

        xs = np.arange(width, dtype=np.float64)
        ys = np.arange(height, dtype=np.float64)
        grid_x, grid_y = np.meshgrid(xs, ys)
        distorted_pixels = np.stack((grid_x, grid_y), axis=-1)

        camera_matrix = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        dist = _dist_coeff_vector(target_intrinsics)

        undistorted = cv2.undistortPoints(
            distorted_pixels.reshape(-1, 1, 2),
            cameraMatrix=camera_matrix,
            distCoeffs=dist,
        ).reshape(-1, 2)
        undistorted_pixels = np.empty_like(undistorted)
        undistorted_pixels[:, 0] = undistorted[:, 0] * fx + cx
        undistorted_pixels[:, 1] = undistorted[:, 1] * fy + cy

        map_x = undistorted_pixels[:, 0].reshape(height, width).astype(np.float32)
        map_y = undistorted_pixels[:, 1].reshape(height, width).astype(np.float32)

        valid = (
            (map_x >= -0.5)
            & (map_x <= width - 0.5)
            & (map_y >= -0.5)
            & (map_y <= height - 0.5)
        )
        map_x[~valid] = -1.0
        map_y[~valid] = -1.0

        return map_x, map_y

    def rectify(self, image: np.ndarray) -> np.ndarray:
        """返回输入 f-theta 图像的针孔校正副本。

        参数：
            image: 原始 f-theta 相机图像（numpy 数组，HWC 格式）。

        返回：
            校正后的针孔相机图像（numpy 数组，HWC 格式）。

        异常：
            ValueError: 若输入图像尺寸与预期源分辨率不兼容。
        """

        logger.debug(
            "Rectifying image %s with source resolution %s",
            image.shape,
            self._source_resolution,
        )
        expected_h, expected_w = self._source_resolution
        actual_h, actual_w = image.shape[0], image.shape[1]
        if actual_h != expected_h or actual_w != expected_w:
            delta_h = actual_h - expected_h
            delta_w = actual_w - expected_w
            if 0 <= delta_h <= 1 and 0 <= delta_w <= 1:
                logger.warning(
                    "Source resolution %s differs from expected %s; cropping to expected",
                    (actual_h, actual_w),
                    self._source_resolution,
                )
                image = image[:expected_h, :expected_w]
            else:
                raise ValueError(
                    "Unexpected source resolution: "
                    f"got {(actual_h, actual_w)}, expected {self._source_resolution}"
                )

        rectified = cv2.remap(
            image,
            self._map_x,
            self._map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if self._distort_map_x is not None and self._distort_map_y is not None:
            rectified = cv2.remap(
                rectified,
                self._distort_map_x,
                self._distort_map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        if self._crop_needed:
            crop_y0, crop_x0 = self._crop_origin
            crop_y1 = crop_y0 + self._requested_resolution[0]
            crop_x1 = crop_x0 + self._requested_resolution[1]
            rectified = rectified[crop_y0:crop_y1, crop_x0:crop_x1]
        return rectified


def _scale_ftheta_intrinsics_to_resolution(
    intrinsics: sensorsim_pb2.FthetaCameraParam,
    native_resolution_hw: tuple[int, int],
    target_resolution_hw: tuple[int, int],
) -> sensorsim_pb2.FthetaCameraParam:
    """返回按 `target_resolution_hw` 缩放后的 `intrinsics` 副本。

    纵轴缩放通过径向多项式系数（角度→像素距离）应用，
    横轴缩放通过线性 C/D 项注入，以便在各向异性缩放时
    避免对半径进行双重缩放。

    参数：
        intrinsics: 原始 f-theta 相机内参（原生分辨率下）。
        native_resolution_hw: 相机原生分辨率 (高, 宽)。
        target_resolution_hw: 目标分辨率 (高, 宽)。

    返回：
        按目标分辨率缩放后的内参副本。
    """
    native_h, native_w = native_resolution_hw
    target_h, target_w = target_resolution_hw
    scale_x = target_w / native_w
    scale_y = target_h / native_h
    # 若横纵缩放比例不一致，发出各向异性缩放警告
    if not np.isclose(scale_x, scale_y, atol=1e-6):
        logger.warning(
            "Anisotropic f-theta scaling: native=%s, target=%s, scales=(%.6f, %.6f)",
            native_resolution_hw,
            target_resolution_hw,
            scale_x,
            scale_y,
        )

    scaled = sensorsim_pb2.FthetaCameraParam()
    scaled.CopyFrom(intrinsics)

    # 按各轴缩放主点坐标
    scaled.principal_point_x *= scale_x
    scaled.principal_point_y *= scale_y

    # 用纵轴缩放因子缩放径向项（角度→像素距离多项式）；
    # 横轴缩放通过下方线性 C/D 项注入，避免对半径双重缩放。
    radial_scale = scale_y
    if len(scaled.angle_to_pixeldist_poly):
        # 正向多项式（角度→像素距离）直接乘以缩放因子
        coeffs = (
            np.asarray(scaled.angle_to_pixeldist_poly, dtype=np.float64) * radial_scale
        )
        scaled.angle_to_pixeldist_poly[:] = []
        scaled.angle_to_pixeldist_poly.extend(coeffs.tolist())
    if len(scaled.pixeldist_to_angle_poly):
        # 反向多项式（像素距离→角度）按幂次除以缩放因子
        powers = np.power(radial_scale, np.arange(len(scaled.pixeldist_to_angle_poly)))
        coeffs = np.asarray(scaled.pixeldist_to_angle_poly, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            coeffs = np.divide(
                coeffs,
                powers,
                out=np.zeros_like(coeffs),
                where=powers != 0,
            )
        scaled.pixeldist_to_angle_poly[:] = []
        scaled.pixeldist_to_angle_poly.extend(coeffs.tolist())

    # 将剩余的横轴缩放通过线性项应用，避免各向异性缩放时对半径双重缩放
    linear_c = (
        intrinsics.linear_cde.linear_c if intrinsics.HasField("linear_cde") else 1.0
    )
    linear_d = (
        intrinsics.linear_cde.linear_d if intrinsics.HasField("linear_cde") else 0.0
    )
    linear_e = (
        intrinsics.linear_cde.linear_e if intrinsics.HasField("linear_cde") else 0.0
    )
    # x_ratio 为横轴与纵轴缩放比之差（各向同性时为 1.0）
    x_ratio = scale_x / radial_scale
    scaled.linear_cde.linear_c = linear_c * x_ratio
    scaled.linear_cde.linear_d = linear_d * x_ratio
    scaled.linear_cde.linear_e = linear_e

    return scaled


def build_ftheta_rectifier_for_resolution(
    camera_proto: sensorsim_pb2.AvailableCamerasReturn.AvailableCamera,
    target_cfg: RectificationTargetConfig,
    source_resolution_hw: tuple[int, int],
) -> FthetaToPinholeRectifier:
    """Construct a rectifier using `camera_proto` scaled to `source_resolution_hw`."""

    if camera_proto.intrinsics.WhichOneof("camera_param") != "ftheta_param":
        raise ValueError(
            f"Camera {camera_proto.logical_id} does not provide f-theta intrinsics"
        )

    native_resolution_hw = (
        int(camera_proto.intrinsics.resolution_h),
        int(camera_proto.intrinsics.resolution_w),
    )

    # The intrinsics are for the native camera resolution, so we need to scale them
    # to the resolution that the camera was actually rendered at.
    scaled_intrinsics = _scale_ftheta_intrinsics_to_resolution(
        intrinsics=camera_proto.intrinsics.ftheta_param,
        native_resolution_hw=native_resolution_hw,
        target_resolution_hw=source_resolution_hw,
    )
    return FthetaToPinholeRectifier(
        source_intrinsics=scaled_intrinsics,
        source_resolution_hw=source_resolution_hw,
        target_intrinsics=target_cfg,
    )


def build_rectifier_map(
    rectification_cfg: Optional[dict[str, RectificationTargetConfig]],
    desired_cameras: set[str],
    camera_lookup: dict[str, sensorsim_pb2.AvailableCamerasReturn.AvailableCamera],
) -> dict[str, Optional[FthetaToPinholeRectifier]]:
    """Instantiate per-camera rectifiers as requested in the Hydra config."""

    rectifiers: dict[str, Optional[FthetaToPinholeRectifier]] = {
        logical_id: None for logical_id in desired_cameras
    }
    if rectification_cfg is None:
        return rectifiers

    for logical_id in desired_cameras:
        target_cfg = rectification_cfg[logical_id]
        camera_proto = camera_lookup[logical_id]

        rectifiers[logical_id] = build_ftheta_rectifier_for_resolution(
            camera_proto=camera_proto,
            target_cfg=target_cfg,
            source_resolution_hw=(
                int(camera_proto.intrinsics.resolution_h),
                int(camera_proto.intrinsics.resolution_w),
            ),
        )
        logger.info("Enabled f-theta→pinhole rectification for %s", logical_id)

    return rectifiers
