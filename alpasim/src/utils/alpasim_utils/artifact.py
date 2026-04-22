# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

from __future__ import annotations

import glob
import logging
import os
import tempfile
import threading
import zipfile
from dataclasses import dataclass, field
from typing import Optional

import dataclasses_json
import numpy as np
import yaml
from alpasim_utils.scenario import Rig, TrafficObjects

logger = logging.getLogger(__name__)

try:
    from trajdata.dataset_specific.mads.mads_utils import populate_vector_map
    from trajdata.dataset_specific.xodr.geo_transform import get_t_rig_enu_from_ecef
    from trajdata.dataset_specific.xodr.vector_map_export import (
        populate_vector_map_from_xodr,
    )
    from trajdata.maps import VectorMap
except ImportError:
    logger.warning("Could not import trajdata (missing). Map loading will be disabled.")
    VectorMap = None

    def populate_vector_map(dum_one, dum_two):
        """trajdata 未安装时的占位函数，防止 ImportError。"""
        raise FileNotFoundError(
            "Map loading is disabled because trajdata is not installed."
        )

    def get_t_rig_enu_from_ecef(dum_one, dum_two):
        """trajdata 未安装时的占位函数，防止 ImportError。"""
        raise FileNotFoundError(
            "XODR coordinate transformation is disabled because trajdata is not installed."
        )

    def populate_vector_map_from_xodr(dum_one, dum_two, **kwargs):
        """trajdata 未安装时的占位函数，防止 ImportError。"""
        raise FileNotFoundError(
            "XODR map loading is disabled because trajdata is not installed."
        )


@dataclass(kw_only=True)
class Metadata(dataclasses_json.DataClassJsonMixin):
    """场景构件的元数据信息。

    属性:
        scene_id: 场景标识符。
        version_string: 版本字符串。
        training_date: 训练日期。
        dataset_hash: 数据集哈希值。
        uuid: 唯一标识符。
        is_resumable: 是否可恢复。
        sensors: 传感器配置。
        logger: 日志记录器配置。
        time_range: 时间范围。
        training_step_outputs: 训练步骤输出。
    """

    scene_id: str
    version_string: str
    training_date: str
    dataset_hash: str
    uuid: str
    is_resumable: bool

    @dataclass
    class Sensors(dataclasses_json.DataClassJsonMixin):
        """传感器 ID 集合。

        属性:
            camera_ids: 摄像头 ID 列表。
            lidar_ids: 激光雷达 ID 列表。
        """

        camera_ids: list[str] = field(default_factory=list)
        lidar_ids: list[str] = field(default_factory=list)

    sensors: Sensors

    @dataclass
    class Logger(dataclasses_json.DataClassJsonMixin):
        """日志记录器配置信息。

        属性:
            name: 记录器名称。
            run_id: 运行 ID。
            run_url: 运行 URL。
        """

        name: str | None = None
        run_id: str | None = None
        run_url: str | None = None

    logger: Logger

    @dataclass
    class TimeRange(dataclasses_json.DataClassJsonMixin):
        """时间范围。

        属性:
            start: 起始时间。
            end: 结束时间。
        """

        start: float
        end: float

    time_range: TimeRange

    training_step_outputs: dict[str, float] = field(default_factory=dict)


@dataclass
class Artifact:
    source: str
    use_ground_mesh: bool = False

    # 以下字段用于懒加载缓存，避免重复解压和重复解析同一个 artifact。
    _metadata: Metadata | None = None
    _rig: Rig | None = None
    _traffic_objects: TrafficObjects | None = None
    _smooth_trajectories: bool = True
    _map: VectorMap | None = None
    _attempted_map_load: bool = False
    _mesh_ply: bytes | None = None

    # 用于保护懒加载属性的线程安全锁，尤其是地图加载流程。
    # 通过 `field(default_factory=...)` 为每个实例创建独立锁对象。
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        """
        功能: 在数据类初始化完成后补齐派生状态。
        
        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        assert self.source.endswith(".usdz")

    def __getstate__(self) -> dict:
        """返回用于 pickling 的对象状态，并排除不可序列化的锁。"""
        state = self.__dict__.copy()
        # 锁对象不能被 pickle，因此在序列化状态里移除。
        del state["_lock"]
        return state

    def __setstate__(self, state: dict) -> None:
        """在 unpickle 后恢复对象状态，并补建线程锁。"""
        self.__dict__.update(state)
        # 新进程中的锁需要重新创建。
        self._lock = threading.Lock()

    def clear_cache(self) -> None:
        """清空当前 artifact 已缓存的数据。"""
        with self._lock:
            self._metadata = None
            self._rig = None
            self._traffic_objects = None
            self._map = None
            self._attempted_map_load = False
            self._mesh_ply = None

    @staticmethod
    def discover_from_glob(
        glob_query: str,
        recursive: bool = True,
        smooth_trajectories: bool = True,
        use_ground_mesh: bool = False,
    ) -> dict[str, Artifact]:
        """根据 glob 规则发现并构造一组 `Artifact` 实例。"""
        assert glob_query.endswith(
            ".usdz"
        ), f"glob query needs to end in .usdz to find valid artifacts (got {glob_query=})."
        artifacts = {
            path: Artifact(
                path,
                _smooth_trajectories=smooth_trajectories,
                use_ground_mesh=use_ground_mesh,
            )
            for path in glob.glob(glob_query, recursive=recursive)
        }

        scene_id_to_artifact_paths: dict[str, list[str]] = {}
        for path, artifact in artifacts.items():
            scene_id_to_artifact_paths.setdefault(artifact.scene_id, []).append(path)

        duplicates = {
            artifact: paths
            for artifact, paths in scene_id_to_artifact_paths.items()
            if len(paths) >= 2
        }
        if duplicates:
            raise AssertionError(
                f"Duplicate scene IDs found. Duplicates (scene_id: artifact paths): {duplicates}."
            )

        return {artifact.scene_id: artifact for artifact in artifacts.values()}

    @property
    def metadata(self) -> Metadata:
        """
        功能: 懒加载并缓存 artifact 内的 `metadata.yaml`，为场景属性读取提供统一入口。
        
        输入:
            无。
        输出:
            返回类型为 `Metadata` 的结果。
        """
        if self._metadata is None:
            with zipfile.ZipFile(self.source, "r") as zip_file:
                self._metadata = Metadata.from_dict(
                    yaml.safe_load(zip_file.open("metadata.yaml"))
                )

        return self._metadata

    @property
    def rig(self) -> Rig:
        """
        功能: 懒加载并缓存 rig 轨迹定义，供 ego 初始状态和相机位姿解析使用。
        
        输入:
            无。
        输出:
            返回类型为 `Rig` 的结果。
        """
        if self._rig is None:
            with zipfile.ZipFile(self.source, "r") as zip_file:
                json_str = zip_file.open("rig_trajectories.json").read().decode("utf-8")
                (self._rig,) = Rig.load_from_json(json_str)  # for now there's only one

        return self._rig

    @property
    def traffic_objects(self) -> TrafficObjects:
        """
        功能: 懒加载并缓存场景中的交通参与者轨迹集合，供 runtime 初始化 traffic 状态。
        
        输入:
            无。
        输出:
            返回类型为 `TrafficObjects` 的结果。
        """
        if self._traffic_objects is None:
            with zipfile.ZipFile(self.source, "r") as zip_file:
                json_str = zip_file.open("sequence_tracks.json").read().decode("utf-8")
                sequence_id_to_traffic_objects = TrafficObjects.load_from_json(
                    json_str, smooth=self._smooth_trajectories
                )
                assert (
                    len(sequence_id_to_traffic_objects) == 1
                )  # we don't support multi-sequence reconstructions yet
                (self._traffic_objects,) = sequence_id_to_traffic_objects.values()

        return self._traffic_objects

    @property
    def scene_id(self) -> str:
        """返回该场景在外部请求中使用的 `scene_id`。"""
        return self.metadata.scene_id

    @property
    def map(self) -> Optional[VectorMap]:
        """从 USDZ 中加载并返回地图数据。

        地图加载顺序如下：
        1. 优先尝试 `clipgt/` 或 `map_data/` 目录
        2. 若不存在，再回退到 `map.xodr`

        返回:
            成功时返回 `VectorMap`，若 artifact 内没有地图则返回 `None`。
        """
        if VectorMap is None:
            logger.warning(
                "Map loading is disabled because trajdata is not installed. "
                "Install trajdata to enable map loading."
            )
            return None

        # 快路径：如果之前已经尝试过加载，直接返回缓存结果，无需再次加锁。
        if self._attempted_map_load:
            return self._map

        # 慢路径：首次加载时加锁，保证并发访问下只做一次真实加载。
        with self._lock:
            # 拿到锁之后再次检查，避免别的线程已经完成加载。
            if self._attempted_map_load:
                return self._map

            logger.info(
                "Loading USDZ map data into memory. This will take a few seconds..."
            )

            self._map = VectorMap(map_id=f"alpasim_usdz:{self.metadata.scene_id}")

            # 依次尝试不同地图来源。
            map_loaded = False
            with zipfile.ZipFile(self.source, "r") as zip_file:
                # 按优先级先尝试 clipgt/map_data，再尝试 XODR。
                if self._load_clipgt_map(zip_file):
                    map_loaded = True
                    logger.info("Successfully loaded map from clipgt/map_data")
                elif self._load_xodr_map(zip_file):
                    map_loaded = True
                    logger.info("Successfully loaded map from XODR")

            if not map_loaded:
                logger.warning(
                    f"No map data (clipgt or XODR) found in {self.source}. "
                    "Skipping map loading."
                )
                self._map = None
                # 只有在 `_map` 已明确设为 None 后，才标记这次加载尝试已经完成。
                self._attempted_map_load = True
                return None

            # 对加载后的地图做收尾处理，例如构建搜索索引。
            self._finalize_map()

            # 只有在地图完全可用之后，才标记加载完成。
            self._attempted_map_load = True
            return self._map

    def _load_clipgt_map(self, zip_file: zipfile.ZipFile) -> bool:
        """从 `clipgt/` 或 `map_data/` 目录中加载地图。"""
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                # 查找并解压地图目录。
                map_dir = self._extract_map_directories(zip_file, temp_dir)
                if map_dir is None:
                    logger.debug("No map_data or clipgt directories found")
                    return False

                # 读取并填充向量地图。
                map_root = os.path.join(temp_dir, map_dir)
                populate_vector_map(self._map, map_root)
                return True
        except (FileNotFoundError, ValueError, AttributeError) as e:
            logger.warning(f"Could not load clipgt map: {e}")
            return False

    def _load_xodr_map(self, zip_file: zipfile.ZipFile) -> bool:
        """从 `map.xodr` 文件中加载地图。"""
        try:
            # 读取 XODR 文件内容。
            with zip_file.open("map.xodr", "r") as xodr_file:
                xodr_xml = xodr_file.read().decode("utf-8")

            # 如果具备轨迹参考信息，则计算坐标变换矩阵。
            t_xodr_enu_to_sim = self._get_xodr_transform(zip_file, xodr_xml)

            # 使用变换后的坐标系装载 XODR 地图。
            populate_vector_map_from_xodr(
                self._map, xodr_xml, t_xodr_enu_to_sim=t_xodr_enu_to_sim
            )
            return True
        except (KeyError, FileNotFoundError) as e:
            logger.debug(f"Could not load XODR map: {e}")
            return False

    def _extract_map_directories(
        self, zip_file: zipfile.ZipFile, temp_dir: str
    ) -> Optional[str]:
        """从 zip 中解压 `map_data/` 或 `clipgt/` 目录，并返回目录名。"""
        map_dir = None
        for file_name in zip_file.namelist():
            if file_name.startswith(("map_data/", "clipgt/")):
                zip_file.extract(file_name, temp_dir)
                if map_dir is None:
                    map_dir = file_name.split("/")[0]
        return map_dir

    def _get_xodr_transform(
        self, zip_file: zipfile.ZipFile, xodr_xml: str
    ) -> Optional[np.ndarray]:
        """计算 XODR 地图从 OpenDRIVE ENU 到仿真坐标系的变换矩阵。

        该变换用于把地图和轨迹对齐到同一坐标系中。
        若缺少 `rig_trajectories.json` 或无法计算该变换，则会抛出 `RuntimeError`。
        """
        # 先检查是否存在轨迹参考数据。
        if "rig_trajectories.json" not in zip_file.namelist():
            # 仿真必须依赖轨迹数据来建立神经重建空间与 OpenDRIVE 地图之间的对齐关系。
            raise RuntimeError(
                "Missing rig_trajectories.json: Cannot compute XODR ENU to Simulation "
                "coordinate transformation. This transformation is required for simulation to "
                "ensure map and trajectory coordinates align."
            )

        try:
            with zip_file.open("rig_trajectories.json", "r") as rig_file:
                import json

                rig_data = json.load(rig_file)

            t_world_base = np.asarray(rig_data.get("T_world_base"))
            if t_world_base.shape != (4, 4):
                raise ValueError(
                    f"Invalid T_world_base shape: expected (4, 4), got {t_world_base.shape}"
                )

            # 计算“地图 ENU -> 仿真坐标系”的坐标变换。
            t_sim_map = get_t_rig_enu_from_ecef(t_world_base, xodr_xml)
            t_xodr_enu_to_sim = np.linalg.inv(t_sim_map)
            logger.info(
                "Applied XODR ENU to Simulation coordinate transform for trajectory alignment"
            )
            return t_xodr_enu_to_sim

        except Exception as e:
            logger.warning(
                f"Failed to compute XODR ENU to Simulation transform: {e}. "
                "Map and trajectory coordinates may not align properly, "
                "potentially causing incorrect vehicle positioning and lane associations."
            )
            # 继续向上抛错，明确告知调用方地图与轨迹可能错位这一关键问题。
            raise RuntimeError(
                f"Critical: Unable to compute coordinate transformation for trajectory alignment. "
                f"This will result in misaligned map and trajectory data. Error: {e}"
            ) from e

    def _finalize_map(self) -> None:
        """对已加载地图做收尾处理并建立搜索结构。"""
        self._map.__post_init__()
        self._map.compute_search_indices()

        # 修正数据类型：trajdata 默认给的是 list，这里统一转成 set 以便后续查询。
        for lane in self._map.lanes:
            lane.next_lanes = set(lane.next_lanes)
            lane.prev_lanes = set(lane.prev_lanes)
            lane.adj_lanes_right = set(lane.adj_lanes_right)
            lane.adj_lanes_left = set(lane.adj_lanes_left)

    @property
    def mesh_ply(self) -> bytes:
        """
        功能: 懒加载并缓存 artifact 中的地面 mesh 数据，供 physics 服务做地面求交与姿态修正。
        
        输入:
            无。
        输出:
            返回类型为 `bytes` 的结果。
        """
        if self._mesh_ply is None:
            with zipfile.ZipFile(self.source, "r") as zip_file:
                self._mesh_ply = (
                    zip_file.open("mesh.ply", "r").read()
                    if not self.use_ground_mesh
                    else zip_file.open("mesh_ground.ply", "r").read()
                )

        return self._mesh_ply
