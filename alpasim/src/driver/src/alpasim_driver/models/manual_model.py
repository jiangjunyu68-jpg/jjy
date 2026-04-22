# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""手动驾驶模型，用于根据人工输入生成轨迹。

该模型允许驾驶员通过键盘直接控制 ego 车。它会在 pygame 窗口中显示相机画面，
并把 WSAD 键盘输入转换为曲线轨迹，交由 controller 模块继续跟踪。

控制方式：
    W / UP:    加速，提高目标速度
    S / DOWN:  制动或减速，降低目标速度
    A / LEFT:  向左转向，对应正转角
    D / RIGHT: 向右转向，对应负转角
    SPACE:     紧急停车，速度置零
    ESC / Q:   退出

模型会根据当前转角与速度生成等曲率圆弧轨迹，随后由 MPC 控制器跟踪执行。
"""

from __future__ import annotations

import atexit
import logging
import math
import os
import threading
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..schema import ModelConfig
from .base import BaseTrajectoryModel, DriveCommand, ModelPrediction, PredictionInput

# 隐藏 pygame 欢迎语并屏蔽已知弃用警告，避免污染日志输出。
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import pygame


logger = logging.getLogger(__name__)


@dataclass
class ControlState:
    """线程安全地保存键盘控制状态。"""

    target_speed: float = 0.0  # 目标速度，单位为 m/s。
    steering_angle: float = 0.0  # 转向角，单位为弧度，正值表示向左。
    quit_requested: bool = False

    # 车辆物理极限
    MAX_SPEED: float = 15.0  # 最大前进速度，单位 m/s，约 54 km/h。
    MAX_REVERSE_SPEED: float = 7.5  # 最大倒车速度，单位 m/s，约 27 km/h。
    MAX_STEERING: float = 0.4  # 最大转向角，单位弧度，约 23 度。
    WHEELBASE: float = 2.85  # 车辆轴距，单位米，此处使用 Ford Fusion 参数。

    # 控制变化速率
    ACCEL_RATE: float = 3.0  # 速度变化率，单位 m/s 每秒。
    COAST_DECELERATION_RATE: float = 0.9  # 松开油门后的自然减速率，单位 m/s²。
    STEER_RATE: float = 0.8  # 转角变化率，单位 rad/s。
    STEER_RETURN_RATE: float = 1.5  # 回正速率，单位 rad/s。


class ManualModelGUI:
    """基于 pygame 的图形界面，用于显示相机画面并采集人工输入。

    线程模型在各平台上保持一致：
    - 主线程：运行 GUI 循环，处理 pygame 事件并执行渲染
    - `grpc-server` 线程：运行 gRPC 异步服务
    - `ego-driver-worker` 线程：执行批量推理并调用 `predict()`

    `predict()` 在 `ego-driver-worker` 线程内执行，仿真时间与真实时间的同步
    也在该线程里通过 `wait_until_sim_time()` 完成。

    主窗口显示相机画面，并叠加当前速度、转向状态和控制提示。
    画面展示会按照仿真时间戳映射到真实时钟，使播放节奏与仿真时间保持一致。
    """

    WINDOW_WIDTH = 960
    WINDOW_HEIGHT = 540

    # 界面颜色
    BG_COLOR = (20, 20, 30)
    TEXT_COLOR = (220, 220, 230)
    ACCENT_COLOR = (0, 200, 255)
    WARNING_COLOR = (255, 150, 50)
    GAUGE_BG = (40, 40, 50)
    GAUGE_FG = (0, 180, 120)
    GAUGE_STEER = (200, 150, 50)

    # 定时常量
    EVENT_POLL_INTERVAL_S = 0.005  # 等待期间轮询事件的间隔为 5ms。

    def __init__(self, control_state: ControlState, state_lock: threading.Lock):
        """初始化图形界面对象。

        Args:
            control_state: 在 GUI 线程与推理线程之间共享的控制状态。
            state_lock: 保护 `control_state` 并发访问的互斥锁。
        """
        self._control = control_state
        self._lock = state_lock
        self._running = False

        # 记录当前处于按下状态的按键集合。
        self._keys_pressed: set[int] = set()
        self._last_update_time = time.time()

        # 最新相机帧由推理线程写入，由 GUI 线程读取并显示。
        self._latest_frame: np.ndarray | None = None
        self._latest_frame_lock = threading.Lock()

        # 仿真时间同步状态：
        # 通过把仿真时间戳映射到真实时钟，控制回放以接近实时的节奏推进。
        # 这些字段由 wait_until_sim_time() 更新，该函数会阻塞 ego-driver-worker。
        self._last_sim_time_us: int | None = None
        self._last_wall_clock: float | None = None
        self._sim_time_lock = threading.Lock()

        # 用于界面显示的时序统计。
        self._first_sim_time_us: int | None = None  # 收到的第一帧仿真时间戳。
        self._first_wall_clock: float | None = None  # 第一帧对应的真实时钟时间。

        # 仅在 GUI 线程初始化和使用的显示资源。
        self._screen: Any = None  # 初始化后为 pygame.Surface。
        self._fonts: tuple[Any, ...] | None = None
        self._current_frame_surface: Any = None

    def init_display(self) -> None:
        """初始化 pygame 显示资源，必须在 GUI 线程中调用。"""
        pygame.init()
        pygame.display.set_caption(
            "AlpaSim 手动控制 - WSAD 驾驶，ESC 退出"
        )
        self._screen = pygame.display.set_mode(
            (self.WINDOW_WIDTH, self.WINDOW_HEIGHT), pygame.RESIZABLE
        )
        self._fonts = (
            pygame.font.Font(None, 48),  # 大号字体
            pygame.font.Font(None, 32),  # 中号字体
            pygame.font.Font(None, 24),  # 小号字体
        )
        self._running = True
        self._last_update_time = time.time()
        logger.info("ManualModel GUI display initialized")

    def tick(self) -> bool:
        """处理一帧 GUI 事件与渲染。

        该方法必须在 GUI 线程中调用，负责消费 pygame 事件、更新按键状态并刷新显示。
        仿真时间同步不在这里完成，而是在 `ego-driver-worker` 线程调用
        `wait_until_sim_time()` 时控制节奏。

        返回:
            若 GUI 仍应继续运行则返回 `True`，若收到退出请求则返回 `False`。
        """
        if not self._running:
            return False

        if self._screen is None:
            return False

        now = time.time()
        dt = now - self._last_update_time
        self._last_update_time = now

        # 处理 pygame 事件，此步骤只能在 GUI 线程执行。
        if not self._process_events():
            return False

        # 根据当前按键状态更新共享控制量。
        self._update_controls(dt)

        # 如果有新的相机帧，则刷新待显示的 surface。
        self._update_frame_surface()

        # 渲染当前界面。
        self._render_frame()

        # 小睡一段时间，把界面刷新节奏控制在约 60fps。
        time.sleep(self.EVENT_POLL_INTERVAL_S)

        return True

    def _process_events(self) -> bool:
        """处理 pygame 输入事件。

        只能在 GUI 线程调用。函数会更新退出状态、键盘状态以及窗口尺寸。

        返回:
            若继续运行返回 `True`，若用户请求退出则返回 `False`。
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                with self._lock:
                    self._control.quit_requested = True
                self._running = False
                return False
            elif event.type == pygame.KEYDOWN:
                self._keys_pressed.add(event.key)
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    with self._lock:
                        self._control.quit_requested = True
                    self._running = False
                    return False
                elif event.key == pygame.K_SPACE:
                    with self._lock:
                        self._control.target_speed = 0.0
            elif event.type == pygame.KEYUP:
                self._keys_pressed.discard(event.key)
            elif event.type == pygame.VIDEORESIZE:
                self._screen = pygame.display.set_mode(
                    (event.w, event.h), pygame.RESIZABLE
                )
        return True

    def _update_frame_surface(self) -> None:
        """根据最新相机帧更新显示 surface。

        该函数会线程安全地读取 `ego-driver-worker` 写入的 `_latest_frame`，
        并在 GUI 线程中将其转换成 pygame 可渲染的 surface。
        """
        with self._latest_frame_lock:
            if self._latest_frame is None:
                return
            frame = self._latest_frame

        # 生成 pygame surface，这一步必须在 GUI 线程中完成。
        self._current_frame_surface = pygame.surfarray.make_surface(
            np.transpose(frame, (1, 0, 2))
        )

    def _render_frame(self) -> None:
        """把当前画面与叠加信息渲染到窗口。"""
        if self._screen is None or self._fonts is None:
            return

        font_large, font_medium, font_small = self._fonts
        screen = self._screen

        screen.fill(self.BG_COLOR)

        # 绘制相机画面。
        if self._current_frame_surface is not None:
            frame_w, frame_h = self._current_frame_surface.get_size()
            scale = min(
                screen.get_width() / frame_w, (screen.get_height() - 120) / frame_h
            )
            scaled_w = int(frame_w * scale)
            scaled_h = int(frame_h * scale)
            scaled_frame = pygame.transform.scale(
                self._current_frame_surface, (scaled_w, scaled_h)
            )
            x = (screen.get_width() - scaled_w) // 2
            screen.blit(scaled_frame, (x, 10))
        else:
            text = font_large.render("等待相机画面...", True, self.TEXT_COLOR)
            text_rect = text.get_rect(
                center=(screen.get_width() // 2, screen.get_height() // 2 - 60)
            )
            screen.blit(text, text_rect)

        self._draw_overlay(screen, font_large, font_medium, font_small)
        self._draw_timing_overlay(screen, font_medium, font_small)
        pygame.display.flip()

    def run_main_loop(self) -> None:
        """阻塞式运行 GUI 主循环。

        在 macOS 上该函数必须由主线程调用以满足 Cocoa 要求，此时 gRPC 服务会放在后台线程运行。
        """
        self.init_display()
        logger.info("ManualModel GUI main loop started")

        while self._running:
            if not self.tick():
                break

        pygame.quit()
        logger.info("ManualModel GUI main loop ended")

    def stop(self) -> None:
        """停止 GUI 循环。"""
        self._running = False
        logger.info("ManualModel GUI stopped")

    def set_frame(self, frame: np.ndarray) -> None:
        """写入最新相机帧，供 GUI 线程显示。

        该方法由 `ego-driver-worker` 线程调用，只负责更新共享帧缓存；
        真正的取帧与渲染在 GUI 线程的 `tick()` 循环内完成。

        参数:
            frame: HWC 排布的 RGB `uint8` 图像。
        """
        with self._latest_frame_lock:
            self._latest_frame = frame.copy()

    def wait_until_sim_time(self, timestamp_us: int) -> None:
        """阻塞到真实时钟追平指定仿真时间。

        推理线程会在返回 drive response 之前调用该函数，确保响应节奏不会快于仿真时间。
        由于这里不会调用任何 pygame API，因此可以安全地在非 GUI 线程执行。

        参数:
            timestamp_us: 当前需要对齐的仿真时间戳，单位微秒。
        """
        with self._sim_time_lock:
            now = time.time()

            if self._last_sim_time_us is None:
                # 第一帧到达时建立仿真时间与真实时钟的起始映射。
                self._first_sim_time_us = timestamp_us
                self._first_wall_clock = now
                self._last_sim_time_us = timestamp_us
                self._last_wall_clock = now
                return

            sim_time_delta_s = (timestamp_us - self._last_sim_time_us) / 1_000_000.0
            wall_clock_target = self._last_wall_clock + sim_time_delta_s

        # 在锁外等待即可，只需 sleep，不涉及任何 pygame 调用。
        if now < wall_clock_target:
            time.sleep(wall_clock_target - now)

        # 写回本次对齐后的时间，为下一次节奏控制提供基准。
        with self._sim_time_lock:
            self._last_sim_time_us = timestamp_us
            self._last_wall_clock = time.time()

    def _update_controls(self, dt: float) -> None:
        """根据当前按键集合更新目标速度与转向角。"""
        with self._lock:
            # 加减速按键：W/S 或上下方向键。
            if pygame.K_w in self._keys_pressed or pygame.K_UP in self._keys_pressed:
                self._control.target_speed += self._control.ACCEL_RATE * dt
            elif (
                pygame.K_s in self._keys_pressed or pygame.K_DOWN in self._keys_pressed
            ):
                self._control.target_speed -= self._control.ACCEL_RATE * dt
            else:
                # 未按加减速键时按自然减速模型逐步回到 0 速度。
                if self._control.target_speed > 0:
                    self._control.target_speed -= (
                        self._control.COAST_DECELERATION_RATE * dt
                    )
                    self._control.target_speed = max(0, self._control.target_speed)
                elif self._control.target_speed < 0:
                    self._control.target_speed += (
                        self._control.COAST_DECELERATION_RATE * dt
                    )
                    self._control.target_speed = min(0, self._control.target_speed)

            # 把速度裁剪到允许的前进/倒车范围内。
            self._control.target_speed = np.clip(
                self._control.target_speed,
                -self._control.MAX_REVERSE_SPEED,
                self._control.MAX_SPEED,
            )

            # 转向按键：A/D 或左右方向键。
            # A/LEFT 对应正转角，即向左转；D/RIGHT 对应负转角，即向右转。
            if pygame.K_a in self._keys_pressed or pygame.K_LEFT in self._keys_pressed:
                self._control.steering_angle += self._control.STEER_RATE * dt
            elif (
                pygame.K_d in self._keys_pressed or pygame.K_RIGHT in self._keys_pressed
            ):
                self._control.steering_angle -= self._control.STEER_RATE * dt
            else:
                # 未按转向键时按回正速率逐步把方向盘拉回中位。
                if abs(self._control.steering_angle) > 0.001:
                    return_amount = self._control.STEER_RETURN_RATE * dt
                    if self._control.steering_angle > 0:
                        self._control.steering_angle = max(
                            0, self._control.steering_angle - return_amount
                        )
                    else:
                        self._control.steering_angle = min(
                            0, self._control.steering_angle + return_amount
                        )

            # 把转角裁剪到最大允许范围内。
            self._control.steering_angle = np.clip(
                self._control.steering_angle,
                -self._control.MAX_STEERING,
                self._control.MAX_STEERING,
            )

    def _draw_overlay(
        self,
        screen: Any,  # pygame.Surface
        font_large: Any,  # pygame.font.Font
        font_medium: Any,  # pygame.font.Font
        font_small: Any,  # pygame.font.Font
    ) -> None:
        """在窗口底部绘制速度、转向和控制提示叠层。"""
        overlay_y = screen.get_height() - 110
        overlay_rect = pygame.Rect(0, overlay_y, screen.get_width(), 110)
        pygame.draw.rect(screen, (30, 30, 40), overlay_rect)
        pygame.draw.line(
            screen,
            self.ACCENT_COLOR,
            (0, overlay_y),
            (screen.get_width(), overlay_y),
            2,
        )

        with self._lock:
            speed = self._control.target_speed
            steering = self._control.steering_angle
            max_speed = self._control.MAX_SPEED
            max_steer = self._control.MAX_STEERING

        # 速度数值显示。
        speed_kmh = speed * 3.6
        speed_text = font_large.render(f"{speed_kmh:+5.1f}", True, self.GAUGE_FG)
        screen.blit(speed_text, (20, overlay_y + 15))
        unit_text = font_medium.render("km/h", True, self.TEXT_COLOR)
        screen.blit(unit_text, (20, overlay_y + 65))

        # 速度条，前进和倒车分别从不同方向填充。
        bar_x, bar_y = 140, overlay_y + 20
        bar_w, bar_h = 150, 25
        pygame.draw.rect(screen, self.GAUGE_BG, (bar_x, bar_y, bar_w, bar_h))
        fill_w = int(bar_w * abs(speed) / max_speed)
        fill_color = self.GAUGE_FG if speed >= 0 else self.WARNING_COLOR
        if speed >= 0:
            pygame.draw.rect(screen, fill_color, (bar_x, bar_y, fill_w, bar_h))
        else:
            pygame.draw.rect(
                screen, fill_color, (bar_x + bar_w - fill_w, bar_y, fill_w, bar_h)
            )

        # 转向角数值显示。
        steer_deg = math.degrees(steering)
        steer_text = font_large.render(f"{steer_deg:+5.1f}°", True, self.GAUGE_STEER)
        screen.blit(steer_text, (320, overlay_y + 15))
        steer_label = font_medium.render("steering", True, self.TEXT_COLOR)
        screen.blit(steer_label, (320, overlay_y + 65))

        # 转向条以中线为中心，左右偏移表示转向方向与幅度。
        sbar_x, sbar_y = 460, overlay_y + 20
        sbar_w, sbar_h = 150, 25
        pygame.draw.rect(screen, self.GAUGE_BG, (sbar_x, sbar_y, sbar_w, sbar_h))
        # 绘制转向条中心线。
        center_x = sbar_x + sbar_w // 2
        pygame.draw.line(
            screen, (80, 80, 90), (center_x, sbar_y), (center_x, sbar_y + sbar_h), 2
        )
        # 绘制当前转向位置指示器。
        steer_norm = steering / max_steer
        indicator_x = center_x + int(steer_norm * sbar_w // 2)
        pygame.draw.rect(screen, self.GAUGE_STEER, (indicator_x - 3, sbar_y, 6, sbar_h))

        # 绘制按键说明。
        hint_text = font_small.render(
            "W/S: Speed   A/D: Steer   SPACE: Stop   ESC: Quit", True, (150, 150, 160)
        )
        screen.blit(hint_text, (640, overlay_y + 45))

        # 当转向明显不为零时，额外显示方向提示。
        if abs(steering) > 0.01:
            direction = "← LEFT" if steering > 0 else "RIGHT →"
            dir_text = font_small.render(direction, True, self.GAUGE_STEER)
            screen.blit(dir_text, (640, overlay_y + 20))

    def _get_timing_stats(self) -> tuple[float, float]:
        """计算已运行的仿真时长以及相对实时倍率。

        返回:
            `(elapsed_sim_time_s, realtime_ratio)` 二元组。
            其中 `realtime_ratio = 仿真累计时长 / 真实经过时长`，
            值为 `1.0` 表示与实时一致，小于 `1.0` 表示慢于实时。
        """
        with self._sim_time_lock:
            if self._first_sim_time_us is None or self._last_sim_time_us is None:
                return 0.0, 1.0

            sim_elapsed_s = (
                self._last_sim_time_us - self._first_sim_time_us
            ) / 1_000_000.0
            wall_elapsed_s = time.time() - self._first_wall_clock

        if wall_elapsed_s < 0.001:
            return sim_elapsed_s, 1.0

        realtime_ratio = sim_elapsed_s / wall_elapsed_s
        return sim_elapsed_s, realtime_ratio

    def _draw_timing_overlay(
        self,
        screen: Any,
        font_medium: Any,
        font_small: Any,
    ) -> None:
        """在右上角绘制仿真时长与实时倍率。"""
        elapsed_s, realtime_ratio = self._get_timing_stats()

        # 把累计仿真时间格式化为 MM:SS.s。
        minutes = int(elapsed_s // 60)
        seconds = elapsed_s % 60
        time_str = f"{minutes:02d}:{seconds:05.2f}"

        # 按实时倍率选择颜色：
        # 绿色表示基本接近实时，黄色表示略慢，红色表示明显偏慢。
        if realtime_ratio >= 0.95:
            ratio_color = self.GAUGE_FG  # 绿色
        elif realtime_ratio >= 0.5:
            ratio_color = self.WARNING_COLOR  # 黄色/橙色
        else:
            ratio_color = (255, 80, 80)  # 红色

        # 绘制半透明背景框。
        padding = 10
        box_width = 180
        box_height = 50
        box_x = screen.get_width() - box_width - padding
        box_y = padding

        bg_surface = pygame.Surface((box_width, box_height), pygame.SRCALPHA)
        bg_surface.fill((30, 30, 40, 200))
        screen.blit(bg_surface, (box_x, box_y))

        # 绘制累计仿真时长。
        time_text = font_medium.render(time_str, True, self.TEXT_COLOR)
        screen.blit(time_text, (box_x + 10, box_y + 5))

        # 绘制当前实时倍率。
        ratio_str = f"{realtime_ratio:.2f}x 实时"
        ratio_text = font_small.render(ratio_str, True, ratio_color)
        screen.blit(ratio_text, (box_x + 10, box_y + 28))


class ManualModel(BaseTrajectoryModel):
    """人工驾驶模型，根据键盘输入生成可跟踪轨迹。

    该模型把 WSAD 控制转换为等曲率圆弧轨迹，并交给 controller 中的 MPC 执行。
    同时会打开 pygame 窗口显示相机画面并采集键盘输入，因此运行时需要可用显示环境。

    线程模型与 `ManualModelGUI` 一致：
    - 主线程：运行 GUI 循环
    - `grpc-server` 线程：运行 gRPC 异步服务
    - `ego-driver-worker` 线程：执行推理，即 `predict()`
    """

    # 该模型纯 CPU 运行，不依赖 GPU 或特殊 dtype。
    NUM_CAMERAS = 1

    # 轨迹生成参数
    TRAJECTORY_HORIZON_S = 4.0  # 轨迹时域长度为 4 秒。
    DEFAULT_SPEED_MPS = 5.0  # 无输入时默认的前进速度。

    # GUI 使用单例，多个 ManualModel 实例共享同一个窗口。
    _gui_instance: ManualModelGUI | None = None
    _gui_lock = threading.Lock()

    @classmethod
    def from_config(
        cls,
        model_cfg: ModelConfig,
        device: torch.device,
        camera_ids: list[str],
        context_length: int | None,
        output_frequency_hz: int,
    ) -> "ManualModel":
        """根据 driver 配置创建 ManualModel 实例。"""
        return cls(
            camera_ids=camera_ids,
            output_frequency_hz=output_frequency_hz,
            context_length=context_length or 1,
        )

    def __init__(
        self,
        camera_ids: list[str],
        output_frequency_hz: int,
        context_length: int = 1,
        default_speed_mps: float = 5.0,
    ):
        """初始化 ManualModel。

        Args:
            camera_ids: 可供显示的相机 ID 列表，当前实际只使用第一路相机。
            output_frequency_hz: 输出轨迹的采样频率。
            context_length: 图像缓存长度，默认只保留最新一帧。
            default_speed_mps: 初始轨迹使用的默认前进速度，单位 m/s。

        说明:
            构造对象时不会自动启动 GUI，需要由主线程显式调用 `run_gui_loop()`。
        """
        if len(camera_ids) < 1:
            raise ValueError("ManualModel requires at least 1 camera")

        self._camera_ids = camera_ids
        self._context_length = context_length
        self._output_frequency_hz = output_frequency_hz
        self._default_speed_mps = default_speed_mps

        # 根据输出频率和规划时域长度计算总 waypoint 数量。
        self._num_waypoints = int(self.TRAJECTORY_HORIZON_S * output_frequency_hz)

        # 推理线程和 GUI 线程共享的控制状态。
        self._control = ControlState(target_speed=0.0, steering_angle=0.0)
        self._state_lock = threading.Lock()

        # 只创建 GUI 单例，不在这里启动事件循环。
        self._init_gui_instance()

        logger.info(
            "Initialized ManualModel with %d camera(s), "
            "output_frequency=%dHz, horizon=%.1fs (%d waypoints), "
            "default_speed=%.1f m/s",
            len(camera_ids),
            output_frequency_hz,
            self.TRAJECTORY_HORIZON_S,
            self._num_waypoints,
            default_speed_mps,
        )

    def _init_gui_instance(self) -> None:
        """创建 GUI 单例，但不启动窗口循环。"""
        with ManualModel._gui_lock:
            if ManualModel._gui_instance is None:
                ManualModel._gui_instance = ManualModelGUI(
                    self._control, self._state_lock
                )
                atexit.register(self._stop_gui)

    def run_gui_loop(self) -> None:
        """在主线程阻塞式运行 GUI 循环。

        与此同时，gRPC 服务会在 `grpc-server` 后台线程继续处理请求。
        """
        if ManualModel._gui_instance is not None:
            ManualModel._gui_instance.run_main_loop()

    @classmethod
    def _stop_gui(cls) -> None:
        """停止 GUI，供进程退出时清理单例资源。"""
        with cls._gui_lock:
            if cls._gui_instance is not None:
                cls._gui_instance.stop()
                cls._gui_instance = None

    @property
    def camera_ids(self) -> list[str]:
        """
        功能: 返回当前模型实际消费的相机逻辑 ID 列表，供 driver 在建 session 与整理图像输入时对齐通道。
        
        输入:
            无。
        输出:
            返回类型为 `list[str]` 的处理结果。
        """
        return self._camera_ids

    @property
    def context_length(self) -> int:
        """
        功能: 返回模型推理所需的时序上下文长度，供 driver 判断何时具备完整输入窗口。
        
        输入:
            无。
        输出:
            返回类型为 `int` 的处理结果。
        """
        return self._context_length

    @property
    def output_frequency_hz(self) -> int:
        """
        功能: 返回模型产出规划结果的目标频率，供 driver/runtime 以固定时间步组织输出。
        
        输入:
            无。
        输出:
            返回类型为 `int` 的处理结果。
        """
        return self._output_frequency_hz

    def _encode_command(self, command: DriveCommand) -> int:
        """手动驾驶模型不依赖离散命令编码，驾驶决策完全由人工输入决定。"""
        # 仍返回原始 command，便于日志保留上游传入信息。
        return int(command)

    def _generate_curved_trajectory(
        self, speed_mps: float, steering_rad: float
    ) -> np.ndarray:
        """根据车速和转角生成等曲率圆弧轨迹。

        对自行车模型而言，若转角为 `δ`、速度为 `v`，则有：
        - 转弯半径 `R = wheelbase / tan(δ)`
        - 角速度 `ω = v / R`
        - 在时刻 `t` 处，位置满足 `x = R * sin(ω*t)`，`y = R * (1 - cos(ω*t))`

        参数:
            speed_mps: 车辆速度，单位 m/s。
            steering_rad: 转向角，单位弧度，正值表示左转。

        返回:
            rig/ego 坐标系下的 `(N, 2)` 轨迹点，约定 `x` 向前、`y` 向左。
        """
        # 相邻 waypoint 的时间间隔。
        dt = 1.0 / self._output_frequency_hz

        # 每个 waypoint 对应的预测时间，从 dt 开始而不是从 0 开始。
        times = np.arange(1, self._num_waypoints + 1) * dt

        # 转角过小时按直线处理，避免数值不稳定。
        MIN_STEERING = 0.001

        if abs(steering_rad) < MIN_STEERING:
            # 小转角近似为直线运动。
            x_positions = times * speed_mps
            y_positions = np.zeros_like(x_positions)
        else:
            # 否则按圆弧轨迹求解未来位置。
            wheelbase = self._control.WHEELBASE
            turn_radius = wheelbase / np.tan(steering_rad)

            # 各个时间点在圆弧上对应的转过角度。
            arc_angles = (speed_mps / turn_radius) * times

            # 自行车模型下圆弧上的位置公式如下：
            # 初始位置位于原点，车头朝向 +x，绕圆心 (0, R) 转动：
            #   x = R * sin(θ), y = R * (1 - cos(θ))
            # 其中 θ = (v/R) * t 是弧角。
            #
            # 左转时 R > 0、θ > 0，因此 y 为正，表示车辆向左偏移。
            # 右转时 R < 0、θ < 0，代入后 x 仍保持向前为正，而 y 变为负值，表示向右偏移。
            #
            # 注意：x 方向不能对 `turn_radius` 取绝对值，否则会破坏符号抵消关系。
            x_positions = turn_radius * np.sin(arc_angles)
            y_positions = turn_radius * (1 - np.cos(arc_angles))

        return np.column_stack([x_positions, y_positions])

    def _compute_arc_headings(
        self, speed_mps: float, steering_rad: float
    ) -> np.ndarray:
        """计算等曲率圆弧轨迹上各 waypoint 的航向角。

        Args:
            speed_mps: 车辆速度，单位 m/s。
            steering_rad: 转向角，单位弧度，正值表示左转。

        返回:
            `(N,)` 形状的航向角数组，单位为弧度。
        """
        dt = 1.0 / self._output_frequency_hz
        times = np.arange(1, self._num_waypoints + 1) * dt

        MIN_STEERING = 0.001

        if abs(steering_rad) < MIN_STEERING:
            # 直线运动时航向始终保持朝向前方。
            return np.zeros(self._num_waypoints)
        else:
            wheelbase = self._control.WHEELBASE
            turn_radius = wheelbase / np.tan(steering_rad)
            angular_velocity = speed_mps / turn_radius

            # 航向角等于圆弧切线方向，随时间按角速度线性变化。
            return angular_velocity * times

    def predict(self, prediction_input: PredictionInput) -> ModelPrediction:
        """根据当前键盘输入生成预测轨迹。

        该函数由 `ego-driver-worker` 线程调用。它会先按照仿真时间戳等待真实时钟追平，
        再返回本次 drive response，从而保证人工驾驶响应与仿真时间保持近实时节奏。

        对手动模型而言，相机图像只用于界面显示；command、速度、加速度和 ego 位姿历史
        不参与轨迹生成。

        返回:
            `ModelPrediction`，其中包含 rig 坐标系下的圆弧轨迹与对应航向角。
        """
        self._validate_cameras(prediction_input.camera_images)

        # 取第一路相机的最新一帧，作为 GUI 显示输入和时间同步基准。
        first_camera = self._camera_ids[0]
        latest_timestamp_us: int | None = None
        latest_frame: np.ndarray | None = None

        if (
            first_camera in prediction_input.camera_images
            and prediction_input.camera_images[first_camera]
        ):
            latest_timestamp_us, latest_frame = prediction_input.camera_images[
                first_camera
            ][-1]

        if ManualModel._gui_instance is not None and latest_timestamp_us is not None:
            # 等待真实时钟追上仿真时间，避免轨迹返回速度快于仿真推进速度。
            ManualModel._gui_instance.wait_until_sim_time(latest_timestamp_us)

            # 把最新图像写入共享缓存，主线程 GUI 会在下一次 tick 时取走并显示。
            if latest_frame is not None:
                ManualModel._gui_instance.set_frame(latest_frame)

        # 读取 GUI 线程更新过的控制状态。
        with self._state_lock:
            target_speed = self._control.target_speed
            steering_angle = self._control.steering_angle
            quit_requested = self._control.quit_requested

        # 若用户已请求退出，则返回全零轨迹使车辆尽快停下。
        if quit_requested:
            logger.info("Quit requested by user")
            # 通过全零轨迹让下游 controller 输出停车行为。
            trajectory_xy = np.zeros((self._num_waypoints, 2))
            headings = np.zeros(self._num_waypoints)
            return ModelPrediction(trajectory_xy=trajectory_xy, headings=headings)

        # 直接使用键盘设定的目标速度；极低速度统一按静止处理。
        effective_speed = target_speed if abs(target_speed) > 0.1 else 0.0

        # 根据当前速度与转角生成轨迹和航向角序列。
        trajectory_xy = self._generate_curved_trajectory(
            effective_speed, steering_angle
        )
        headings = self._compute_arc_headings(effective_speed, steering_angle)

        logger.debug(
            "ManualModel: speed=%.2f m/s (%.1f km/h), steer=%.1f°, "
            "generating %d waypoints (command=%s ignored)",
            effective_speed,
            effective_speed * 3.6,
            math.degrees(steering_angle),
            len(trajectory_xy),
            prediction_input.command.name,
        )

        return ModelPrediction(trajectory_xy=trajectory_xy, headings=headings)
