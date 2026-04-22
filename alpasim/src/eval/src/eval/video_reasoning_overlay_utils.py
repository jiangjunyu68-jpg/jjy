# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

import logging
import os
import subprocess
import tempfile

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from eval.aggregation.processing import ProcessedMetricDFs
from eval.data import SimulationResult
from eval.schema import EvalConfig

logger = logging.getLogger("alpasim.eval.video_reasoning_overlay_utils")

mpl.use("Agg")
mplstyle.use("fast")


def _wrap_text(text: str, max_chars_per_line: int = 50) -> str:
    """按给定字符宽度把长文本拆成多行，便于叠加到视频帧上。"""
    words = text.split()
    lines = []
    current_line = []
    current_length = 0

    for word in words:
        if current_length + len(word) + 1 <= max_chars_per_line:
            current_line.append(word)
            current_length += len(word) + 1
        else:
            if current_line:
                lines.append(" ".join(current_line))
            current_line = [word]
            current_length = len(word)

    if current_line:
        lines.append(" ".join(current_line))

    return "\n".join(lines)


def _overlay_reasoning_on_frame(frame, reasoning_text, time_s):
    """把推理文本和时间信息叠加到视频帧上。

    Args:
        frame: 原始 RGB 帧，形状为 `(H, W, 3)` 的 `uint8` 数组。
        reasoning_text: 当前要展示的推理文本。
        time_s: 当前帧对应的显示时间，单位为秒。

    Returns:
        叠加文本后的 RGB 帧数组。
    """
    # 转成 PIL 图像，便于绘制半透明背景和文字。
    img = Image.fromarray(frame)

    # 优先使用系统字体提升可读性；字体缺失时退回默认字体，保证流程不中断。
    try:
        time_font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32
        )
        title_font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32
        )
        reasoning_font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30
        )
    except Exception:
        time_font = ImageFont.load_default()
        title_font = time_font
        reasoning_font = time_font

    h, w = frame.shape[:2]

    # 单独创建一层 RGBA 透明蒙版，用来绘制半透明背景块。
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)

    # 左上角绘制当前时间戳，方便和仿真时序对齐。
    time_text = f"t = {time_s:.1f}s"
    overlay_draw.rectangle([(10, 10), (190, 58)], fill=(0, 0, 0, 200))
    overlay_draw.text((20, 12), time_text, fill=(255, 255, 255), font=time_font)

    # 把推理文本放到画面上方，在不遮挡主要道路区域的前提下尽量醒目。
    if reasoning_text:
        # 根据画面宽度估算每行可容纳字符数，并先做自动换行。
        max_chars = (w - 80) // 18  # Leave 40px padding on each side
        wrapped_text = _wrap_text(reasoning_text, max_chars_per_line=max_chars)
        lines = wrapped_text.split("\n")
        line_height = 40
        title_height = 45
        padding = 20
        box_height = title_height + len(lines) * line_height + padding * 2
        box_top = 65  # Position below time indicator

        # 为推理文本绘制带强调色边框的背景框，提高复杂画面中的可读性。
        overlay_draw.rectangle(
            [(10, box_top), (w - 10, box_top + box_height)], fill=(20, 20, 40, 220)
        )
        # 顶部强调线使用与轨迹预测图相近的颜色，保持视觉联动。
        overlay_draw.rectangle(
            [(10, box_top), (w - 10, box_top + 4)], fill=(78, 205, 196, 255)
        )

        # 先合成半透明背景，再把标题和正文直接写到最终图层上。
        img = Image.alpha_composite(img.convert("RGBA"), overlay)
        draw = ImageDraw.Draw(img)

        # 标题行固定显示为 Reasoning。
        draw.text(
            (20, box_top + 10), "Reasoning:", fill=(78, 205, 196), font=title_font
        )

        # 按行绘制换行后的推理文本。
        y = box_top + 10 + title_height
        for line in lines:
            draw.text((20, y), line, fill=(255, 255, 255), font=reasoning_font)
            y += line_height

        img = img.convert("RGB")
    else:
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    return np.array(img)


def _create_trajectory_chart_reasoning_overlay_style(
    ego_history_xyz, pred_xyz, figsize=(6, 6), dpi=100
):
    """生成 ego 视角的轨迹图，用于和相机画面并排展示。

    Args:
        ego_history_xyz: ego 坐标系下的历史轨迹，形状为 `(T_hist, 3)`。
        pred_xyz: ego 坐标系下的预测轨迹，形状为 `(T_future, 3)` 或带采样维。
        figsize: 图像尺寸。
        dpi: 图像分辨率。

    Returns:
        生成好的轨迹图 RGB 数组。
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    def prepare_ego_frame_coords_for_plot(xyz_array):
        """把 ego 坐标系中的前向/横向坐标转换为绘图坐标。"""
        x_ego = xyz_array[:, 0]  # longitudinal
        y_ego = xyz_array[:, 1]  # lateral
        plot_x = -y_ego  # lateral on x-axis
        plot_y = x_ego  # longitudinal on y-axis
        return plot_x, plot_y

    # 兼容 torch tensor 和 numpy 数组两种输入形式。
    if hasattr(ego_history_xyz, "cpu"):
        hist_xyz = ego_history_xyz.cpu().numpy()
    else:
        hist_xyz = np.array(ego_history_xyz)

    # 兼容上游不同批次维度，统一整理成 `(T, 3)`。
    if hist_xyz.ndim == 4:
        hist_xyz = hist_xyz[0, 0, :, :]
    elif hist_xyz.ndim == 2:
        hist_xyz = hist_xyz
    else:
        raise ValueError(f"Unexpected history shape: {hist_xyz.shape}")

    # 绘制历史轨迹，帮助对照当前预测是从什么运动状态延伸出来的。
    if len(hist_xyz) > 0:
        plot_x, plot_y = prepare_ego_frame_coords_for_plot(hist_xyz)
        ax.plot(
            plot_x,
            plot_y,
            "o-",
            color="#888888",
            linewidth=2,
            markersize=4,
            label="History",
            alpha=0.7,
        )

    # 绘制 driver 返回的预测轨迹；若存在多条采样则逐条叠加。
    if pred_xyz is not None:
        if hasattr(pred_xyz, "cpu"):
            pred_xyz_np = pred_xyz.cpu().numpy()
        else:
            pred_xyz_np = np.array(pred_xyz)

        # 兼容多种预测张量布局。
        if pred_xyz_np.ndim == 5:
            num_samples = pred_xyz_np.shape[2]
            for i in range(num_samples):
                pred_xyz_sample = pred_xyz_np[0, 0, i, :, :]
                if len(pred_xyz_sample) > 0:
                    plot_x, plot_y = prepare_ego_frame_coords_for_plot(pred_xyz_sample)
                    ax.plot(
                        plot_x,
                        plot_y,
                        "o-",
                        color="#4ecdc4",
                        linewidth=2.5,
                        markersize=5,
                        label="Prediction" if i == 0 else None,
                        alpha=0.9,
                    )
        elif pred_xyz_np.ndim == 3:
            num_samples = pred_xyz_np.shape[0]
            for i in range(num_samples):
                pred_xyz_sample = pred_xyz_np[i, :, :]
                if len(pred_xyz_sample) > 0:
                    plot_x, plot_y = prepare_ego_frame_coords_for_plot(pred_xyz_sample)
                    ax.plot(
                        plot_x,
                        plot_y,
                        "o-",
                        color="#4ecdc4",
                        linewidth=2.5,
                        markersize=5,
                        label="Prediction" if i == 0 else None,
                        alpha=0.9,
                    )
        elif pred_xyz_np.ndim == 2 and len(pred_xyz_np) > 0:
            plot_x, plot_y = prepare_ego_frame_coords_for_plot(pred_xyz_np)
            ax.plot(
                plot_x,
                plot_y,
                "o-",
                color="#4ecdc4",
                linewidth=2.5,
                markersize=5,
                label="Prediction",
                alpha=0.9,
            )

    # 用矩形标出当前 ego 车体位置和朝向参考。
    car_length = 4.5
    car_width = 1.8
    from matplotlib.patches import Rectangle

    ego_rect = Rectangle(
        (-car_width / 2, -car_length / 2),
        car_width,
        car_length,
        facecolor="#ffd93d",
        edgecolor="#ffffff",
        linewidth=1.5,
        zorder=5,
        label="Ego Vehicle",
    )
    ax.add_patch(ego_rect)

    # 固定坐标范围与刻度，保证不同帧之间图像尺度一致，视频观看时不会跳动。
    ax.set_xlim(-20, 20)
    ax.set_ylim(-10, 80)
    ax.set_xticks([-20, -10, 0, 10, 20])
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_aspect("equal", adjustable="box")

    # 统一深色主题样式，让右侧轨迹图和左侧推理面板风格一致。
    ax.set_xlabel("Lateral (m)", fontsize=12, color="white")
    ax.set_ylabel("Longitudinal (m)", fontsize=12, color="white")
    ax.set_title(
        "Trajectory Prediction", fontsize=14, fontweight="bold", color="white", pad=10
    )
    ax.legend(
        loc="upper right",
        fontsize=10,
        facecolor="#2d2d44",
        edgecolor="white",
        labelcolor="white",
    )
    ax.grid(True, alpha=0.3, color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")

    plt.tight_layout()

    # 把 matplotlib 画布转成 numpy 数组，供视频编码器继续处理。
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]  # RGBA -> RGB

    plt.close(fig)
    return img


def _combine_panes(left_frame, right_frame):
    """把左侧相机画面与右侧轨迹图拼接成单帧视频画面。

    Args:
        left_frame: 左侧画面。
        right_frame: 右侧画面。

    Returns:
        拼接后的整帧图像。
    """
    # 先把两侧画面缩放到同一高度，再做水平拼接。
    target_height = max(left_frame.shape[0], right_frame.shape[0])

    # 调整左侧画面尺寸。
    if left_frame.shape[0] != target_height:
        scale = target_height / left_frame.shape[0]
        new_width = int(left_frame.shape[1] * scale)
        left_frame = cv2.resize(left_frame, (new_width, target_height))

    # 调整右侧画面尺寸。
    if right_frame.shape[0] != target_height:
        scale = target_height / right_frame.shape[0]
        new_width = int(right_frame.shape[1] * scale)
        right_frame = cv2.resize(right_frame, (new_width, target_height))

    # 沿宽度方向拼接左右两幅图。
    combined = np.concatenate([left_frame, right_frame], axis=1)
    return combined


def _save_video_with_ffmpeg(
    frames: list[np.ndarray], output_path: str, fps: int = 10
) -> None:
    """在 OpenCV 编码失败时，回退使用 FFmpeg 子进程写出视频。

    Args:
        frames: 待写出的视频帧列表。
        output_path: 输出视频路径。
        fps: 帧率。
    """
    logger.info(f"Using FFmpeg to write {len(frames)} frames to {output_path}")

    with tempfile.TemporaryDirectory() as temp_dir:
        logger.info("Saving frames as PNG files...")
        for idx, frame in enumerate(tqdm(frames, desc="Saving frames")):
            frame_path = os.path.join(temp_dir, f"frame_{idx:06d}.png")
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(frame_path, frame_bgr)

        logger.info("Creating video with FFmpeg...")
        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            os.path.join(temp_dir, "frame_%06d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            "-preset",
            "medium",
            output_path,
        ]

        try:
            subprocess.run(ffmpeg_cmd, check=True, capture_output=True, text=True)
            logger.info(f"FFmpeg video saved successfully to: {output_path}")
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg failed with error: {e.stderr}")
            raise RuntimeError(f"Failed to create video with FFmpeg: {e.stderr}")
        except FileNotFoundError:
            logger.error("FFmpeg not found. Please install FFmpeg.")
            raise RuntimeError("FFmpeg is not installed or not in PATH")


def _get_camera_frame_numpy(camera, time_us) -> np.ndarray:
    """读取指定时刻的相机图像，并统一转换为 RGB `uint8` 数组。

    Args:
        camera: 相机对象。
        time_us: 微秒级时间戳。

    Returns:
        相机帧对应的 RGB 图像；缺帧时返回黑底占位图。
    """
    pil_image = camera.image_at_time(time_us)

    if pil_image is not None:
        img_array = np.array(pil_image)

        if img_array.ndim == 2:
            img_array = np.stack([img_array] * 3, axis=-1)
        elif img_array.ndim == 3 and img_array.shape[2] == 4:
            img_array = img_array[:, :, :3]

        if img_array.dtype != np.uint8:
            img_array = (img_array * 255).astype(np.uint8)

        return img_array
    else:
        return np.zeros((480, 640, 3), dtype=np.uint8)


def _render_single_reasoning_overlay_frame(
    sim_result: SimulationResult,
    time_us: np.uint64,
    cached_reasoning: str,
    display_time_s: float,
    cfg: EvalConfig,
) -> np.ndarray:
    """渲染单帧“相机画面 + 推理文本 + 轨迹图”样式的视频画面。

    Args:
        sim_result: 本次仿真的结果对象。
        time_us: 当前要渲染的微秒级时间戳。
        cached_reasoning: 当前缓存的推理文本。
        display_time_s: 叠加到画面左上角的显示时间。
        cfg: 评估配置。

    Returns:
        拼接后的单帧 RGB 图像。
    """
    camera = sim_result.cameras.camera_by_logical_id[cfg.video.camera_id_to_render]
    driver_responses = sim_result.driver_responses

    # 先取当前时刻的相机画面，作为左侧主画面底图。
    camera_frame = _get_camera_frame_numpy(camera, time_us)

    # 左侧面板叠加推理文本与时间信息。
    left_frame = _overlay_reasoning_on_frame(
        camera_frame, cached_reasoning, display_time_s
    )

    # 读取同一时刻的 driver 响应，准备右侧轨迹图。
    driver_response_at_time = driver_responses.get_driver_response_for_time(
        time_us, which_time="now"
    )

    # 右侧面板绘制历史轨迹与预测轨迹。
    if driver_response_at_time is None:
        logger.debug(f"No driver response at time {time_us}us, using dummy trajectory")
        ego_history_xyz = np.zeros((0, 3))
        pred_xyz_np = np.zeros((0, 3))
    else:
        ego_traj = sim_result.driver_estimated_trajectory
        gt_timestamps = ego_traj.timestamps_us
        gt_start_us = gt_timestamps[0] if len(gt_timestamps) > 0 else 0

        time_us_int = int(time_us)
        ego_pose_at_time = ego_traj.interpolate_pose(time_us_int)
        ego_xyz = ego_pose_at_time.vec3

        pred_xyz_np = driver_response_at_time.selected_trajectory.positions
        first_point_xy_delta = (
            np.linalg.norm(pred_xyz_np[0, :2] - ego_xyz[:2])
            if len(pred_xyz_np) > 0
            else 0.0
        )
        if first_point_xy_delta > 0.5:
            logger.warning(
                "First predicted point is far from current ego position in XY: "
                "%s - %s = %.3fm",
                pred_xyz_np[0, :2],
                ego_xyz[:2],
                first_point_xy_delta,
            )

        # 回看当前时刻之前约 1.6s 的 ego 轨迹，构造历史轨迹上下文。
        history_duration_us = 1_600_000
        history_start_us = max(time_us_int - history_duration_us, int(gt_start_us))
        history_timestamps = np.arange(
            history_start_us, time_us_int, 100_000, dtype=np.uint64
        )
        ego_history = ego_traj.interpolate_to_timestamps(history_timestamps)
        ego_history_xyz = ego_history.positions

        # 以当前 ego 位姿为参考，把历史轨迹和预测轨迹都变换到 ego 坐标系，
        # 这样右侧轨迹图始终以当前车辆为中心。
        world_to_ego_transform = ego_pose_at_time.inverse().as_se3()
        pred_homogeneous = np.hstack([pred_xyz_np, np.ones((pred_xyz_np.shape[0], 1))])
        pred_xyz_np = (world_to_ego_transform @ pred_homogeneous.T).T[:, :3]
        ego_history_homogeneous = np.hstack(
            [ego_history_xyz, np.ones((ego_history_xyz.shape[0], 1))]
        )
        ego_history_xyz = (world_to_ego_transform @ ego_history_homogeneous.T).T[:, :3]

    right_frame = _create_trajectory_chart_reasoning_overlay_style(
        ego_history_xyz, pred_xyz_np, figsize=(6, 6), dpi=100
    )
    combined_frame = _combine_panes(left_frame, right_frame)

    return combined_frame


def render_reasoning_overlay_style_video(
    sim_result: SimulationResult,
    processed_metric_dfs: ProcessedMetricDFs,
    output_path: str,
    cfg: EvalConfig,
) -> None:
    """导出“第一视角相机 + 推理文本 + 右侧轨迹图”样式的视频。

    Args:
        sim_result: 仿真结果对象。
        processed_metric_dfs: 已处理的指标表；当前样式未直接使用。
        output_path: 输出视频路径。
        cfg: 评估配置。
    """
    del processed_metric_dfs
    logger.info("Rendering reasoning overlay style video")

    timestamps_us = sim_result.timestamps_us
    driver_responses = sim_result.driver_responses

    # 按配置抽帧，避免长视频逐帧渲染带来过高开销。
    timestamps_to_render = timestamps_us[:: cfg.video.render_every_nth_frame]

    # 推理文本可以按固定间隔刷新，不必每帧都更新。
    reasoning_text_refresh_interval_s = cfg.video.reasoning_text_refresh_interval_s
    if reasoning_text_refresh_interval_s is None:
        reasoning_text_refresh_interval_s = 0.0  # Refresh every frame

    output_frames = []
    cached_reasoning = ""
    last_reasoning_text_refresh_time_us = (
        timestamps_to_render[0] if len(timestamps_to_render) > 0 else 0
    )

    expected_frame_shape = None

    # 逐帧渲染左侧相机面板与右侧轨迹图，并维护推理文本缓存。
    for frame_idx, time_us in enumerate(
        tqdm(timestamps_to_render, desc="Rendering frames")
    ):
        display_time_s = (time_us - timestamps_to_render[0]) / 1_000_000.0

        # 只有到达刷新周期且该时刻存在 driver 响应时，才更新展示文本。
        should_update_reasoning_text = (
            time_us - last_reasoning_text_refresh_time_us
        ) >= reasoning_text_refresh_interval_s * 1_000_000

        if should_update_reasoning_text and time_us in driver_responses.timestamps_us:
            idx = driver_responses.timestamps_us.index(time_us)
            driver_response_at_time = driver_responses.per_timestep_driver_responses[
                idx
            ]
            if driver_response_at_time.reasoning_text is not None:
                cached_reasoning = driver_response_at_time.reasoning_text
                last_reasoning_text_refresh_time_us = time_us
                logger.debug(
                    f"Updated reasoning text at time {time_us}us: {len(cached_reasoning)} chars"
                )

        # 渲染当前拼接帧。
        combined_frame = _render_single_reasoning_overlay_frame(
            sim_result,
            time_us,
            cached_reasoning,
            display_time_s,
            cfg,
        )

        # 视频编码要求所有帧尺寸一致，首帧确定尺寸后逐帧校验。
        if expected_frame_shape is None:
            expected_frame_shape = combined_frame.shape
            logger.info(f"Frame shape established: {expected_frame_shape}")
        else:
            assert combined_frame.shape == expected_frame_shape, (
                f"Frame {frame_idx} has shape {combined_frame.shape}, "
                f"expected {expected_frame_shape}"
            )

        output_frames.append(combined_frame)

    # 优先尝试 OpenCV 编码，失败时回退到 FFmpeg。
    if len(output_frames) > 0:
        height, width = output_frames[0].shape[:2]
        fps = 10

        # 预留多种编码器尝试顺序，当前先从最常用的 `mp4v` 开始。
        codecs_to_try = [("mp4v", "MPEG-4")]

        video_writer = None
        codec_used = None
        for fourcc_str, codec_name in codecs_to_try:
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            if video_writer.isOpened():
                codec_used = codec_name
                logger.info(f"Successfully opened video writer with {codec_name} codec")
                break
            else:
                logger.warning(
                    f"Failed to open video writer with {codec_name} codec, trying next..."
                )

        # OpenCV 无法打开编码器时，改用 FFmpeg 子进程写视频。
        if video_writer is None or not video_writer.isOpened():
            logger.warning(
                "All OpenCV codecs failed, falling back to FFmpeg subprocess"
            )
            _save_video_with_ffmpeg(output_frames, output_path, fps)
        else:
            logger.info(
                f"Writing {len(output_frames)} frames at {width}x{height} to {output_path} using {codec_used}"
            )

            for idx, frame in enumerate(tqdm(output_frames, desc="Writing video")):
                assert frame.shape[:2] == (
                    height,
                    width,
                ), f"Frame {idx} has shape {frame.shape[:2]}, expected ({height}, {width})"
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                video_writer.write(frame_bgr)

            video_writer.release()
            logger.info(f"Reasoning overlay style video saved to: {output_path}")
    else:
        logger.warning("No frames to render")
