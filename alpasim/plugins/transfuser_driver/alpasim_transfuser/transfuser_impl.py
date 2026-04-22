# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

# flake8: noqa F722

"""TransFuser 插件主实现。

这个模块集中放置了 TransFuser 相关的数据结构、类别映射、预处理工具、
网络组件以及训练/推理时共享的几何与视觉辅助逻辑。由于它承载了较多
历史兼容代码和数据集适配逻辑，因此文件体量较大，阅读时建议优先关注：

1. 输入模态的组织方式，例如相机、BEV、点云和雷达索引定义。
2. 数据集差异适配，例如 CARLA、NAVSIM、Waymo 等枚举和名称映射。
3. 网络前向与多任务输出的构建方式。
4. 与 Alpasim driver 插件层对接时使用的配置和推理入口。
"""


import glob
import gzip
import json
import math
import os
import pickle
import typing
from dataclasses import dataclass
from enum import IntEnum, auto

import cv2
import jaxtyping as jt
import numpy as np
import timm
import torch
import torch.nn.functional as F
from beartype import beartype
from omegaconf import OmegaConf
from torch import nn


class CameraPointCloudIndex(IntEnum):
    """定义相机点云数组各列的索引位置。"""

    X = 0
    Y = 1
    Z = 2
    UNREAL_SEMANTICS_ID = 3
    UNREAL_INSTANCE_ID = 4


class TargetDataset(IntEnum):
    """表示当前采集、训练或评测所面向的目标数据集。"""

    UNKNOWN = 0
    CARLA_LEADERBOARD2_3CAMERAS = auto()
    CARLA_LEADERBOARD2_6CAMERAS = auto()
    NAVSIM_4CAMERAS = auto()
    WAYMO_E2E_2025_3CAMERAS = auto()


class SourceDataset(IntEnum):
    """表示单条样本实际来源的数据集类型。"""

    UNKNOWN = 0
    CARLA = auto()
    NAVSIM = auto()
    WAYMO_E2E_2025 = auto()


SOURCE_DATASET_NAME_MAP = {
    SourceDataset.CARLA: "carla",
    SourceDataset.NAVSIM: "navsim",
    SourceDataset.WAYMO_E2E_2025: "waymo_e2e_2025",
}


class RadarLabels(IntEnum):
    """定义雷达标签数组各列的索引位置。"""

    X = 0
    Y = 1
    V = 2
    VALID = 3


class RadarDataIndex(IntEnum):
    """定义雷达原始数据数组各列的索引位置。"""

    X = 0
    Y = 1
    Z = 2
    V = 3
    SENSOR_ID = 4


class TransfuserBoundingBoxIndex(IntEnum):
    """定义 TransFuser 边界框数组各列的索引位置。"""

    X = 0
    Y = 1
    W = 2
    H = 3
    YAW = 4
    VELOCITY = 5
    BRAKE = 6
    CLASS = 7
    SCORE = 8  # 仅在预测结果中存在。
    VISIBLE_PIXELS = 8  # 仅在真值标注中存在。
    NUM_POINTS = 9  # 仅在真值标注中存在。
    ID = 10  # 仅在真值标注中存在。
    NUM_RADAR_POINTS = 11  # 仅在真值标注中存在。


class TransfuserBoundingBoxClass(IntEnum):
    """TransFuser 使用的边界框类别定义。"""

    VEHICLE = 0
    WALKER = 1
    TRAFFIC_LIGHT = 2
    STOP_SIGN = 3
    SPECIAL = 4
    OBSTACLE = 5
    PARKING = 6
    BIKER = 7


class CarlaNavigationCommand(IntEnum):
    """Source: https://carla.org/Doxygen/html/d0/db7/namespacecarla_1_1traffic__manager.html#a5734807dba08623eeca046a963ade360"""  # noqa E501

    UNKNOWN = 0
    LEFT = 1
    RIGHT = 2
    STRAIGHT = 3
    LANEFOLLOW = 4
    CHANGELANELEFT = 5
    CHANGELANERIGHT = 6


class ChaffeurNetBEVSemanticClass(IntEnum):
    """定义 ChaffeurNet 生成的 BEV 语义图通道索引。"""

    UNLABELED = 0
    ROAD = 1
    SIDEWALK = 2
    LANE_MARKERS = 3
    LANE_MARKERS_BROKEN = 4
    STOP_SIGNS = 5
    TRAFFIC_GREEN = 6
    TRAFFIC_YELLOW = 7
    TRAFFIC_RED = 8


class TransfuserBEVSemanticClass(IntEnum):
    """定义 TransFuser 生成的 BEV 语义图通道索引。"""

    UNLABELED = 0
    ROAD = 1
    LANE_MARKERS = 2
    STOP_SIGNS = 3
    VEHICLE = 4
    WALKER = 5
    OBSTACLE = 6
    PARKING_VEHICLE = 7
    SPECIAL_VEHICLE = 8
    BIKER = 9
    TRAFFIC_GREEN = 10
    TRAFFIC_RED_NORMAL = 11
    TRAFFIC_RED_NOT_NORMAL = 12


class TransfuserBEVOccupancyClass(IntEnum):
    """定义 TransFuser 生成的 BEV 占据图通道索引。"""

    UNLABELED = 0
    VEHICLE = 1
    WALKER = 2
    OBSTACLE = 3
    PARKING_VEHICLE = 4
    SPECIAL_VEHICLE = 5
    BIKER = 6
    TRAFFIC_GREEN = 7
    TRAFFIC_RED_NORMAL = 8
    TRAFFIC_RED_NOT_NORMAL = 9


class WeatherVisibility(IntEnum):
    """TransFuser 在 CARLA 场景中使用的能见度等级。"""

    CLEAR = 0
    OK = 1
    LIMITED = 2
    VERY_LIMITED = 3


class CarlaSemanticSegmentationClass(IntEnum):
    """https://carla.readthedocs.io/en/latest/ref_sensors/#semantic-segmentation-camera"""

    Unlabeled = 0
    Roads = 1
    SideWalks = 2
    Building = 3
    Wall = 4
    Fence = 5
    Pole = 6
    TrafficLight = 7
    TrafficSign = 8
    Vegetation = 9
    Terrain = 10
    Sky = 11
    Pedestrian = 12
    Rider = 13
    Car = 14
    Truck = 15
    Bus = 16
    Train = 17
    Motorcycle = 18
    Bicycle = 19
    Static = 20
    Dynamic = 21
    Other = 22
    Water = 23
    RoadLine = 24
    Ground = 25
    Bridge = 26
    RailTrack = 27
    GuardRail = 28
    # --- Own classes ---
    ConeAndTrafficWarning = 29
    SpecialVehicles = 30
    StopSign = 31


class TransfuserSemanticSegmentationClass(IntEnum):
    """TransFuser 使用的语义分割类别定义。"""

    UNLABELED = 0
    VEHICLE = 1
    ROAD = 2
    TRAFFIC_LIGHT = 3
    PEDESTRIAN = 4
    ROAD_LINE = 5
    OBSTACLE = 6
    SPECIAL_VEHICLE = 7
    STOP_SIGN = 8
    BIKER = 9


def rgb(r, g, b):
    """辅助定义 RGB 颜色，便于在编辑器中直观看到颜色值。"""
    return (r, g, b)


# 其他可视化配色
LIDAR_COLOR = rgb(90, 107, 249)
EGO_BB_COLOR = rgb(151, 15, 48)
TP_DEFAULT_COLOR = rgb(255, 10, 10)
RADAR_COLOR = rgb(24, 237, 3)
RADAR_DETECTION_COLOR = rgb(255, 24, 0)

# 规划相关可视化配色
GROUNDTRUTH_BB_WP_COLOR = rgb(15, 60, 255)
GROUNDTRUTH_FUTURE_WAYPOINT_COLOR = rgb(0, 0, 0)
GROUND_TRUTH_PAST_WAYPOINT_COLOR = rgb(0, 0, 0)
PREDICTION_WAYPOINT_COLOR = rgb(255, 0, 0)
PREDICTION_ROUTE_COLOR = rgb(0, 0, 255)
PREDICTION_WAYPOINT_RADIUS = 10
PREDICTION_ROUTE_RADIUS = 6

# TransFuser BEV 语义类别到可视化颜色的映射。
CARLA_TRANSFUSER_BEV_SEMANTIC_COLOR_CONVERTER = {
    TransfuserBEVSemanticClass.UNLABELED: rgb(0, 0, 0),
    TransfuserBEVSemanticClass.ROAD: rgb(250, 250, 250),
    TransfuserBEVSemanticClass.LANE_MARKERS: rgb(255, 255, 0),
    TransfuserBEVSemanticClass.STOP_SIGNS: rgb(160, 160, 0),
    TransfuserBEVSemanticClass.VEHICLE: rgb(15, 60, 255),
    TransfuserBEVSemanticClass.WALKER: rgb(0, 255, 0),
    TransfuserBEVSemanticClass.OBSTACLE: rgb(255, 0, 0),
    TransfuserBEVSemanticClass.PARKING_VEHICLE: rgb(116, 150, 65),
    TransfuserBEVSemanticClass.SPECIAL_VEHICLE: rgb(255, 0, 255),
    TransfuserBEVSemanticClass.BIKER: rgb(255, 0, 0),
    TransfuserBEVSemanticClass.TRAFFIC_GREEN: rgb(0, 255, 0),
    TransfuserBEVSemanticClass.TRAFFIC_RED_NORMAL: rgb(255, 0, 0),
    TransfuserBEVSemanticClass.TRAFFIC_RED_NOT_NORMAL: rgb(0, 0, 255),
}

# TransFuser++ 在 CARLA 数据上的语义分割可视化颜色。
TRANSFUSER_SEMANTIC_COLORS = {
    TransfuserSemanticSegmentationClass.UNLABELED: rgb(0, 0, 0),
    TransfuserSemanticSegmentationClass.VEHICLE: rgb(31, 119, 180),
    TransfuserSemanticSegmentationClass.ROAD: rgb(128, 64, 128),
    TransfuserSemanticSegmentationClass.TRAFFIC_LIGHT: rgb(250, 170, 30),
    TransfuserSemanticSegmentationClass.PEDESTRIAN: rgb(0, 255, 60),
    TransfuserSemanticSegmentationClass.ROAD_LINE: rgb(157, 234, 50),
    TransfuserSemanticSegmentationClass.OBSTACLE: rgb(255, 0, 0),
    TransfuserSemanticSegmentationClass.SPECIAL_VEHICLE: rgb(255, 255, 0),
    TransfuserSemanticSegmentationClass.STOP_SIGN: rgb(125, 0, 0),
    TransfuserSemanticSegmentationClass.BIKER: rgb(220, 20, 60),
}

# TransFuser++ 边界框类别的可视化颜色。
TRANSFUSER_BOUNDING_BOX_COLORS = {
    TransfuserBoundingBoxClass.VEHICLE: rgb(0, 0, 255),
    TransfuserBoundingBoxClass.WALKER: rgb(0, 255, 0),
    TransfuserBoundingBoxClass.TRAFFIC_LIGHT: rgb(255, 0, 0),
    TransfuserBoundingBoxClass.STOP_SIGN: rgb(250, 160, 160),
    TransfuserBoundingBoxClass.SPECIAL: rgb(0, 0, 255),
    TransfuserBoundingBoxClass.OBSTACLE: rgb(0, 255, 13),
    TransfuserBoundingBoxClass.PARKING: rgb(116, 150, 65),
    TransfuserBoundingBoxClass.BIKER: rgb(255, 0, 0),
}

# CARLA 语义分割类别到 TransFuser 语义类别的映射。
SEMANTIC_SEGMENTATION_CONVERTER = {
    CarlaSemanticSegmentationClass.Unlabeled: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Roads: TransfuserSemanticSegmentationClass.ROAD,
    CarlaSemanticSegmentationClass.SideWalks: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Building: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Wall: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Fence: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Pole: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.TrafficLight: TransfuserSemanticSegmentationClass.TRAFFIC_LIGHT,
    CarlaSemanticSegmentationClass.TrafficSign: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Vegetation: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Terrain: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Sky: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Pedestrian: TransfuserSemanticSegmentationClass.PEDESTRIAN,
    CarlaSemanticSegmentationClass.Rider: TransfuserSemanticSegmentationClass.BIKER,
    CarlaSemanticSegmentationClass.Car: TransfuserSemanticSegmentationClass.VEHICLE,
    CarlaSemanticSegmentationClass.Truck: TransfuserSemanticSegmentationClass.VEHICLE,
    CarlaSemanticSegmentationClass.Bus: TransfuserSemanticSegmentationClass.VEHICLE,
    CarlaSemanticSegmentationClass.Train: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Motorcycle: TransfuserSemanticSegmentationClass.VEHICLE,
    CarlaSemanticSegmentationClass.Bicycle: TransfuserSemanticSegmentationClass.BIKER,
    CarlaSemanticSegmentationClass.Static: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Dynamic: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Other: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Water: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.RoadLine: TransfuserSemanticSegmentationClass.ROAD_LINE,
    CarlaSemanticSegmentationClass.Ground: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.Bridge: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.RailTrack: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.GuardRail: TransfuserSemanticSegmentationClass.UNLABELED,
    CarlaSemanticSegmentationClass.ConeAndTrafficWarning: TransfuserSemanticSegmentationClass.OBSTACLE,
    CarlaSemanticSegmentationClass.SpecialVehicles: TransfuserSemanticSegmentationClass.SPECIAL_VEHICLE,
    CarlaSemanticSegmentationClass.StopSign: TransfuserSemanticSegmentationClass.STOP_SIGN,
}

# ChaffeurNet 的 BEV 语义类别到 TransFuser BEV 语义类别的映射。
CHAFFEURNET_TO_TRANSFUSER_BEV_SEMANTIC_CONVERTER = {
    ChaffeurNetBEVSemanticClass.UNLABELED: TransfuserBEVSemanticClass.UNLABELED,  # unlabeled
    ChaffeurNetBEVSemanticClass.ROAD: TransfuserBEVSemanticClass.ROAD,  # road
    ChaffeurNetBEVSemanticClass.SIDEWALK: TransfuserBEVSemanticClass.UNLABELED,  # sidewalk
    ChaffeurNetBEVSemanticClass.LANE_MARKERS: TransfuserBEVSemanticClass.LANE_MARKERS,  # lane_markers
    ChaffeurNetBEVSemanticClass.LANE_MARKERS_BROKEN: TransfuserBEVSemanticClass.LANE_MARKERS,  # lane_markers broken
    ChaffeurNetBEVSemanticClass.STOP_SIGNS: TransfuserBEVSemanticClass.STOP_SIGNS,  # stop_signs
    ChaffeurNetBEVSemanticClass.TRAFFIC_GREEN: TransfuserBEVSemanticClass.UNLABELED,  # traffic light green
    ChaffeurNetBEVSemanticClass.TRAFFIC_YELLOW: TransfuserBEVSemanticClass.UNLABELED,  # traffic light yellow
    ChaffeurNetBEVSemanticClass.TRAFFIC_RED: TransfuserBEVSemanticClass.UNLABELED,  # traffic light red
}

SCENARIO_TYPES = [
    "Accident",
    "AccidentTwoWays",
    "BlockedIntersection",
    "ConstructionObstacle",
    "ConstructionObstacleTwoWays",
    "ControlLoss",
    "CrossJunctionDefectTrafficLight",
    "CrossingBicycleFlow",
    "DynamicObjectCrossing",
    "EnterActorFlow",
    "EnterActorFlowV2",
    "HardBreakRoute",
    "HazardAtSideLane",
    "HazardAtSideLaneTwoWays",
    "HighwayCutIn",
    "HighwayExit",
    "InterurbanActorFlow",
    "InterurbanAdvancedActorFlow",
    "InvadingTurn",
    "MergerIntoSlowTraffic",
    "MergerIntoSlowTrafficV2",
    "NonSignalizedJunctionLeftTurn",
    "NonSignalizedJunctionLeftTurnEnterFlow",
    "NonSignalizedJunctionRightTurn",
    "noScenarios",
    "OppositeVehicleRunningRedLight",
    "OppositeVehicleTakingPriority",
    "ParkedObstacle",
    "ParkedObstacleTwoWays",
    "ParkingCrossingPedestrian",
    "ParkingCutIn",
    "ParkingExit",
    "PedestrianCrossing",
    "PriorityAtJunction",
    "RedLightWithoutLeadVehicle",
    "SequentialLaneChange",
    "SignalizedJunctionLeftTurn",
    "SignalizedJunctionLeftTurnEnterFlow",
    "SignalizedJunctionRightTurn",
    "StaticCutIn",
    "T_Junction",
    "VanillaNonSignalizedTurn",
    "VanillaNonSignalizedTurnEncounterStopsign",
    "VanillaSignalizedTurnEncounterGreenLight",
    "VanillaSignalizedTurnEncounterRedLight",
    "VehicleOpensDoorTwoWays",
    "VehicleTurningRoute",
    "VehicleTurningRoutePedestrian",
    "YieldToEmergencyVehicle",
    "NA",
]

EMERGENCY_MESHES = {
    "vehicle.dodge.charger_police_2020",
    "vehicle.dodge.charger_police",
    "vehicle.ford.ambulance",
    "vehicle.carlamotors.firetruck",
}

CONSTRUCTION_MESHES = {"static.prop.constructioncone", "static.prop.trafficwarning"}

BIKER_MESHES = {
    "vehicle.diamondback.century",
    "vehicle.gazelle.omafiets",
    "vehicle.bh.crossbike",
    "vehicle.harley-davidson.low_rider",
    "vehicle.kawasaki.ninja",
    "vehicle.vespa.zx125",
    "vehicle.yamaha.yzf",
}

URBAN_MAX_SPEED_LIMIT = 15
SUBURBAN_MAX_SPEED_LIMIT = 25
HIGHWAY_MAX_SPEED_LIMIT = 35

LOOKUP_TABLE = {
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/Lincoln/SM_LincolnParked.SM_LincolnParked": [
        2.44619083404541,
        1.115301489830017,
        0.7606233954429626,
    ],
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/Charger/SM_ChargerParked.SM_ChargerParked": [
        2.5039126873016357,
        1.0485419034957886,
        0.7673624753952026,
    ],
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/VolkswagenT2/SM_VolkswagenT2_2021_Parked.SM_VolkswagenT2_2021_Parked": [  # noqa E501
        2.2210919857025146,
        0.9388753771781921,
        0.9936029314994812,
    ],
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/FordCrown/SM_FordCrown_parked.SM_FordCrown_parked": [
        2.6828393936157227,
        0.9732309579849243,
        0.7874829173088074,
    ],
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/NissanPatrol2021/SM_NissanPatrol2021_parked.SM_NissanPatrol2021_parked": [  # noqa E501
        2.782914400100708,
        1.217571496963501,
        1.022573471069336,
    ],
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/MercedesCCC/SM_MercedesCCC_Parked.SM_MercedesCCC_Parked": [
        2.3368194103240967,
        1.0011461973190308,
        0.7259762287139893,
    ],
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/TeslaM3/SM_TeslaM3_parked.SM_TeslaM3_parked": [
        2.3958897590637207,
        1.081725001335144,
        0.7438300848007202,
    ],
    "/Game/Carla/Static/Car/4Wheeled/ParkedVehicles/Mini2021/SM_Mini2021_parked.SM_Mini2021_parked": [
        2.2763495445251465,
        1.0926425457000732,
        0.8835831880569458,
    ],
    "/Game/Carla/Static/Dynamic/Garden/SM_PlasticTable.SM_PlasticTable": [
        1.241101622581482,
        1.241101622581482,
        1.239898920059204,
    ],
    "/Game/Carla/Static/Dynamic/Garden/SM_PlasticChair.SM_PlasticChair": [
        0.36523768305778503,
        0.37522444128990173,
        0.6356779336929321,
    ],
    "/Game/Carla/Static/Dynamic/Construction/SM_ConstructionCone.SM_ConstructionCone": [
        0.1720348298549652,
        0.1720348298549652,
        0.2928849756717682,
    ],
}

CONSTRUCTION_CONE_BB_SIZE = [0.1720348298549652, 0.1720348298549652]

TRAFFIC_WARNING_BB_SIZE = [1.186714768409729, 1.4352929592132568]

OLD_TOWNS = {
    "Town01",
    "Town02",
    "Town03",
    "Town04",
    "Town05",
    "Town06",
    "Town07",
    "Town10HD",
}

# 为日志记录准备的全部 CARLA town 名称列表。
ALL_TOWNS = [
    "Town01",
    "Town02",
    "Town03",
    "Town04",
    "Town05",
    "Town06",
    "Town07",
    "Town10HD",
    "Town11",
    "Town12",
    "Town13",
    "Town15",
]

# town 名称到零填充索引的映射，便于日志与文件名统一（例如 Town01 -> "01"）。
TOWN_NAME_TO_INDEX = {
    "Town01": "01",
    "Town02": "02",
    "Town03": "03",
    "Town04": "04",
    "Town05": "05",
    "Town06": "06",
    "Town07": "07",
    "Town10HD": "10HD",
    "Town11": "11",
    "Town12": "12",
    "Town13": "13",
    "Town15": "15",
}

# NavSim/NuPlan 相机标定参数。
NUPLAN_CAMERA_CALIBRATION = {
    "CAM_L0": {
        "pos": [0.2567803445203347, -0.14912709068475835, 1.9611907818710856],
        "rot": [-1.7908743283844297, -0.18030832979657968, -56.0098600797478],
        "fov": 63.71,
        "width": 1920 // 4,
        "height": 1120 // 4,
        "cropped_height": 1080 // 4,
    },
    "CAM_F0": {
        "pos": [0.3435966588946209, 0.00981503465349912, 1.9520959734648988],
        "rot": [0.004047525205852703, -2.344563417746492, -1.0253844128360994],
        "fov": 63.71,
        "width": 1920 // 4,
        "height": 1120 // 4,
        "cropped_height": 1080 // 4,
    },
    "CAM_R0": {
        "pos": [0.362775037177945, 0.16380984892156114, 1.9540305698009064],
        "rot": [0.8908895493227222, -0.5177262293066659, 54.26239302855094],
        "fov": 63.71,
        "width": 1920 // 4,
        "height": 1120 // 4,
        "cropped_height": 1080 // 4,
    },
    "CAM_B0": {
        "pos": [-1.8371898892894447, 0.023124645489646514, 1.9105230244574516],
        "rot": [0.004047525205852703, 1.9819092884563787, 180],
        "fov": 63.71,
        "width": 1920 // 4,
        "height": 1120 // 4,
        "cropped_height": 1080 // 4,
    },
}


class NavSimBEVSemanticClass(IntEnum):
    """定义 NavSim 生成的 BEV 语义图通道索引。

    参考：
    https://github.com/autonomousvision/navsim/blob/main/navsim/agents/transfuser/transfuser_config.py#L83
    """

    UNLABELED = 0
    ROAD = auto()
    WALKWAYS = auto()
    CENTERLINE = auto()
    STATIC_OBJECTS = auto()
    VEHICLES = auto()
    PEDESTRIANS = auto()


class NavSimBoundingBoxIndex(IntEnum):
    """定义 NavSim 边界框属性数组的索引位置。

    参考：
    https://github.com/autonomousvision/navsim/blob/main/navsim/agents/transfuser/transfuser_features.py#L174
    """

    X = 0
    Y = 1
    HEADING = 2
    LENGTH = 3
    WIDTH = 4


class NavSimBBClass(IntEnum):
    """NavSim 使用的边界框类别定义。"""

    GENERIC_CLASS = 0


class NavSimStatusFeature(IntEnum):
    """NavSim 状态特征向量的索引定义。"""

    DRIVING_COMMAND_LEFT = 0
    DRIVING_COMMAND_RIGHT = 1
    DRIVING_COMMAND_STRAIGHT = 2
    DRIVING_COMMAND_UNKNOWN = 3
    EGO_VELOCITY_X = 4
    EGO_VELOCITY_Y = 5
    ACCELERATION_X = 6
    ACCELERATION_Y = 7


SIM2REAL_SEMANTIC_SEGMENTATION_CONVERTER = {
    TransfuserSemanticSegmentationClass.UNLABELED: TransfuserSemanticSegmentationClass.UNLABELED,
    TransfuserSemanticSegmentationClass.VEHICLE: TransfuserSemanticSegmentationClass.VEHICLE,
    TransfuserSemanticSegmentationClass.ROAD: TransfuserSemanticSegmentationClass.ROAD,
    TransfuserSemanticSegmentationClass.TRAFFIC_LIGHT: TransfuserSemanticSegmentationClass.TRAFFIC_LIGHT,
    TransfuserSemanticSegmentationClass.PEDESTRIAN: TransfuserSemanticSegmentationClass.PEDESTRIAN,
    TransfuserSemanticSegmentationClass.ROAD_LINE: TransfuserSemanticSegmentationClass.ROAD_LINE,
    TransfuserSemanticSegmentationClass.OBSTACLE: TransfuserSemanticSegmentationClass.OBSTACLE,
    TransfuserSemanticSegmentationClass.SPECIAL_VEHICLE: TransfuserSemanticSegmentationClass.VEHICLE,
    TransfuserSemanticSegmentationClass.STOP_SIGN: TransfuserSemanticSegmentationClass.STOP_SIGN,
    TransfuserSemanticSegmentationClass.BIKER: TransfuserSemanticSegmentationClass.BIKER,
}


SIM2REAL_BEV_SEMANTIC_SEGMENTATION_CONVERTER = {
    TransfuserBEVSemanticClass.UNLABELED: TransfuserBEVSemanticClass.UNLABELED,
    TransfuserBEVSemanticClass.ROAD: TransfuserBEVSemanticClass.ROAD,
    TransfuserBEVSemanticClass.LANE_MARKERS: TransfuserBEVSemanticClass.LANE_MARKERS,
    TransfuserBEVSemanticClass.STOP_SIGNS: TransfuserBEVSemanticClass.UNLABELED,
    TransfuserBEVSemanticClass.VEHICLE: TransfuserBEVSemanticClass.VEHICLE,
    TransfuserBEVSemanticClass.WALKER: TransfuserBEVSemanticClass.WALKER,
    TransfuserBEVSemanticClass.OBSTACLE: TransfuserBEVSemanticClass.OBSTACLE,
    TransfuserBEVSemanticClass.PARKING_VEHICLE: TransfuserBEVSemanticClass.VEHICLE,
    TransfuserBEVSemanticClass.SPECIAL_VEHICLE: TransfuserBEVSemanticClass.SPECIAL_VEHICLE,
    TransfuserBEVSemanticClass.BIKER: TransfuserBEVSemanticClass.BIKER,
    TransfuserBEVSemanticClass.TRAFFIC_GREEN: TransfuserBEVSemanticClass.TRAFFIC_GREEN,
    TransfuserBEVSemanticClass.TRAFFIC_RED_NORMAL: TransfuserBEVSemanticClass.TRAFFIC_RED_NORMAL,
    TransfuserBEVSemanticClass.TRAFFIC_RED_NOT_NORMAL: TransfuserBEVSemanticClass.TRAFFIC_RED_NORMAL,
}

SIM2REAL_BOUNDING_BOX_CLASS_CONVERTER = {
    TransfuserBoundingBoxClass.VEHICLE: TransfuserBoundingBoxClass.VEHICLE,
    TransfuserBoundingBoxClass.WALKER: TransfuserBoundingBoxClass.WALKER,
    TransfuserBoundingBoxClass.TRAFFIC_LIGHT: TransfuserBoundingBoxClass.TRAFFIC_LIGHT,
    TransfuserBoundingBoxClass.STOP_SIGN: TransfuserBoundingBoxClass.STOP_SIGN,
    TransfuserBoundingBoxClass.SPECIAL: TransfuserBoundingBoxClass.VEHICLE,
    TransfuserBoundingBoxClass.OBSTACLE: TransfuserBoundingBoxClass.OBSTACLE,
    TransfuserBoundingBoxClass.PARKING: TransfuserBoundingBoxClass.VEHICLE,
    TransfuserBoundingBoxClass.BIKER: TransfuserBoundingBoxClass.BIKER,
}

SIM2REAL_BEV_OCCUPANCY_CLASS_CONVERTER = {
    TransfuserBEVOccupancyClass.UNLABELED: TransfuserBEVOccupancyClass.UNLABELED,
    TransfuserBEVOccupancyClass.VEHICLE: TransfuserBEVOccupancyClass.VEHICLE,
    TransfuserBEVOccupancyClass.WALKER: TransfuserBEVOccupancyClass.WALKER,
    TransfuserBEVOccupancyClass.OBSTACLE: TransfuserBEVOccupancyClass.UNLABELED,
    TransfuserBEVOccupancyClass.PARKING_VEHICLE: TransfuserBEVOccupancyClass.VEHICLE,
    TransfuserBEVOccupancyClass.SPECIAL_VEHICLE: TransfuserBEVOccupancyClass.VEHICLE,
    TransfuserBEVOccupancyClass.BIKER: TransfuserBEVOccupancyClass.BIKER,
    TransfuserBEVOccupancyClass.TRAFFIC_GREEN: TransfuserBEVOccupancyClass.TRAFFIC_GREEN,
    TransfuserBEVOccupancyClass.TRAFFIC_RED_NORMAL: TransfuserBEVOccupancyClass.TRAFFIC_RED_NORMAL,
    TransfuserBEVOccupancyClass.TRAFFIC_RED_NOT_NORMAL: TransfuserBEVOccupancyClass.TRAFFIC_RED_NORMAL,
}

CARLA_REAR_AXLE = [
    -1.389,
    0.0,
    0.360,
]  # Rear axle position relative to the vehicle center

# Waymo E2E 2025 相机内参。
WAYMO_E2E_INTRINSIC = [
    1112.17806333,
    1112.04114501,
    488.128479,
    719.15600586,
    -0.073584,
    -0.036582,
    0.0,
    0.0,
    0.0,
]

# Waymo E2E 2025 相机外参。
WAYMO_E2E_2025_CAMERA_SETTING = {
    "FRONT_LEFT": {
        "extrinsic": [
            [0.70549636, -0.70869903, -0.00026687, 1.44509995],
            [0.70868651, 0.70547806, 0.00679447, 0.15270001],
            [-0.00462506, -0.00498361, 0.99996268, 1.80649996],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "width": 972,
        "height": 1440,
        "cropped_height": 1080,
    },
    "FRONT": {
        "extrinsic": [
            [0.99998026, -0.00215741, 0.00378466, 1.51909995],
            [0.00214115, 0.99997577, 0.0045841, 0.0258],
            [-0.00379113, -0.00457491, 0.9999674, 1.80649996],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "width": 972,
        "height": 1440,
        "cropped_height": 1080,
    },
    "FRONT_RIGHT": {
        "extrinsic": [
            [0.70908528, 0.70508644, 0.00506919, 1.48150003],
            [-0.7050955, 0.70909768, -0.00009787, -0.1163],
            [-0.00366141, -0.00350169, 0.99996981, 1.80649996],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "width": 972,
        "height": 1440,
        "cropped_height": 1080,
    },
}


class WaymoE2EIntrinsicIndex(IntEnum):
    # 参考：
    # https://github.com/waymo-research/waymo-open-dataset/blob/d16af5cf112a2498d659f87e614ad19f20ca2f56/src/waymo_open_dataset/dataset.proto#L98
    F_U = 0  # x 方向焦距。
    F_V = 1  # y 方向焦距。
    C_U = 2  # 图像中心在 x 方向的位置。
    C_V = 3  # 图像中心在 y 方向的位置。
    K_1 = 4  # 径向畸变系数。
    K_2 = 5  # 径向畸变系数。
    P_1 = 6  # 切向畸变系数。
    P_2 = 7  # 切向畸变系数。
    K_3 = 8  # 径向畸变系数。


class CarlaImageCroppingType(IntEnum):
    TOP = 0
    BOTTOM = auto()
    BOTH = auto()
    NONE = auto()


WAYMO_DOWN_SAMPLE_FACTOR = 3  # Waymo E2E 2025 图像的下采样倍数。
WAYMO_E2E_REAL_DATA_JPEG_LEVEL = (
    50  # Waymo E2E 2025 真实数据使用的 JPEG 压缩等级。
)


@beartype
def normalize_imagenet(
    x: jt.Float[torch.Tensor, "B 3 H W"]
) -> jt.Float[torch.Tensor, "B 3 H W"]:
    """按 ImageNet 标准对输入图像做归一化。

    参数:
        x: 输入图像 batch。

    返回:
        归一化后的图像 batch。
    """
    x = x.clone()
    x[:, 0] = ((x[:, 0] / 255.0) - 0.485) / 0.229
    x[:, 1] = ((x[:, 1] / 255.0) - 0.456) / 0.224
    x[:, 2] = ((x[:, 2] / 255.0) - 0.406) / 0.225
    return x


class BaseConfig:
    @property
    def target_dataset(self):
        """
        功能: 返回当前配置或样本面向的目标数据集类型，用于选择匹配的数据组织与训练逻辑。
        
        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        raise NotImplementedError(
            "子类必须实现 target_dataset 属性。"
        )

    # --- Autopilot ---
    # 自动驾驶脚本中自行车模型采用的帧率。
    bicycle_frame_rate = 20
    # 每个时间步保存的未来 route 点数量。
    num_route_points_saved = 50
    # 对 route 做插值时，每米采样的点数。
    points_per_meter = 10
    # 采集语义分割图时采用的每米像素数。
    # 对 Town13 而言，2.0 已接近 opencv 可稳定处理的上限。
    pixels_per_meter_collection = 2.0
    # 单 tick 允许的最大纵向加速度。
    longitudinal_max_accelerations = 1.89

    # --- Kinematic Bicycle Model ---
    # 自行车模型的时间步长，对应 20Hz。
    time_step = 1.0 / 20.0
    # 车辆后轴到前轴的距离。
    front_wheel_base = -0.090769015
    # 车辆后轴到后轮中心的距离。
    rear_wheel_base = 1.4178275
    # 方向盘转角映射到车轮转角的增益系数。
    steering_gain = 0.36848336
    # 其他交通参与者制动时采用的减速度。
    brake_acceleration = -4.952399
    # 其他交通参与者给油时采用的加速度。
    throttle_acceleration = 0.5633837
    # 预测 ego 车辆未来运动时，油门需要超过该阈值才视为有效。
    throttle_threshold_during_forecasting = 0.3

    # --- Augmentation and Misc ---
    # 采集数据时的保存步频。
    data_save_freq = 5
    # 是否在采集阶段启用相机增强。
    augment = False
    # 默认场景下安全平移增强的惩罚系数。
    default_safety_translation_augmentation_penalty = 0.25
    # 城市场景且限速较低时的安全平移增强惩罚系数。
    urban_safety_translation_augmentation_penalty = 0.4

    # 相机左右平移增强的最小幅度。
    camera_translation_augmentation_min = 0.1
    # 相机左右平移增强的最大幅度。
    camera_translation_augmentation_max = 1.0

    # 相机绕 yaw 轴旋转增强的最小角度。
    camera_rotation_augmentation_min = 5.0
    # 相机绕 yaw 轴旋转增强的最大角度。
    camera_rotation_augmentation_max = 12.5
    # 当旋转幅度接近 0 度时，用该阈值忽略微小扰动。
    camera_rotation_epsilon = 0.5
    # 是否启用更激进的数据增强配置。
    extreme_augment = False

    # 采集阶段应用极端增强的概率。
    data_collection_extreme_augment_prob = 1.0
    # 极端旋转增强的最小角度。
    camera_extreme_rotation_augmentation_min = 12.5
    # 极端旋转增强的最大角度。
    camera_extreme_rotation_augmentation_max = 40
    # 极端平移增强的最小幅度。
    camera_extreme_translation_augmentation_min = 0.1
    # 极端平移增强的最大幅度。
    camera_extreme_translation_augmentation_max = 1.0
    # 极端 pitch 增强的最小角度。
    camera_extreme_pitch_augmentation_min = -1.0
    # 极端 pitch 增强的最大角度。
    camera_extreme_pitch_augmentation_max = 0.5
    # 极端 roll 增强的最大角度。
    camera_extreme_roll_augmentation_max = 1.0

    # --- LiDAR Compression ---
    # 存储 LiDAR 数据时采用的 LARS 点格式。
    point_format = 0
    # 存储 LiDAR 点时，x/y/z 坐标保留的精度。
    point_precision_x = point_precision_y = point_precision_z = 0.1
    # LiDAR 点允许的最大高度，超过则丢弃。
    max_height_lidar = 10.0
    # LiDAR 点允许的最小高度，低于则丢弃。
    min_height_lidar = -4.0

    # --- Sensor Configuration ---
    # 是否启用双 LiDAR 配置。
    use_two_lidars = True

    # 第一组 LiDAR 在车体坐标系中的安装位置。
    @property
    def lidar_pos_1(self):
        """
        功能: 返回第一组 LiDAR 在车体坐标系中的安装位置，用于把点云投影、传感器外参和数据增强统一到固定参考点。
        
        输入:
            无。
        输出:
            返回长度为 3 的列表，依次表示 x、y、z 方向的安装偏移。
        """
        return [0.0, 0.0, 2.5]

    # 第一组 LiDAR 的 roll、pitch、yaw 外参角度。
    @property
    def lidar_rot_1(self):
        """
        功能: 返回第一组 LiDAR 的欧拉角朝向，供点云坐标变换和多传感器拼接阶段读取固定外参。
        
        输入:
            无。
        输出:
            返回长度为 3 的列表，依次表示 roll、pitch、yaw 角度值。
        """
        return [0.0, 0.0, -90.0]

    # 第二组 LiDAR 在车体坐标系中的安装位置。
    @property
    def lidar_pos_2(self):
        """
        功能: 返回第二组 LiDAR 在车体坐标系中的安装位置，用于与第一组 LiDAR 一起构造双雷达融合时的外参配置。
        
        输入:
            无。
        输出:
            返回长度为 3 的列表，依次表示 x、y、z 方向的安装偏移。
        """
        return [0.0, 0.0, 2.5]

    # 第二组 LiDAR 的 roll、pitch、yaw 外参角度。
    @property
    def lidar_rot_2(self):
        """
        功能: 返回第二组 LiDAR 的欧拉角朝向，使双雷达采样在预处理阶段能按照相反朝向覆盖更完整的周向视野。
        
        输入:
            无。
        输出:
            返回长度为 3 的列表，依次表示 roll、pitch、yaw 角度值。
        """
        return [0.0, 0.0, -270.0]

    # 是否跨多帧累积 LiDAR 点云。
    @property
    def lidar_accumulation(self):
        """
        功能: 指定是否在数据读取阶段累积多帧 LiDAR 观测，从而为骨干网络提供更密集的 BEV 几何信息。
        
        输入:
            无。
        输出:
            返回布尔值；`True` 表示启用跨帧点云累积。
        """
        return True

    # --- Camera Configuration ---
    @property
    def num_cameras(self):
        """根据目标数据集返回应使用的相机数量。"""
        return {
            TargetDataset.CARLA_LEADERBOARD2_6CAMERAS: 6,
            TargetDataset.CARLA_LEADERBOARD2_3CAMERAS: 3,
            TargetDataset.NAVSIM_4CAMERAS: 4,
            TargetDataset.WAYMO_E2E_2025_3CAMERAS: 3,
        }[self.target_dataset]

    @property
    def camera_calibration(self):
        """返回相机标定配置，包括位置、朝向和传感器参数。"""
        if self.target_dataset == TargetDataset.CARLA_LEADERBOARD2_6CAMERAS:
            return {
                1: {
                    "pos": [0.0, -0.3, 2.25],
                    "rot": [0.0, 0.0, -57.5],
                    "width": 1152 // 3,
                    "height": 384,
                    "cropped_height": 384,
                    "fov": 60,
                },
                2: {
                    "pos": [0.25, 0.0, 2.25],
                    "rot": [0.0, 0.0, 0.0],
                    "width": 1152 // 3,
                    "height": 384,
                    "cropped_height": 384,
                    "fov": 60,
                },
                3: {
                    "pos": [0.0, 0.3, 2.25],
                    "rot": [0.0, 0.0, 57.5],
                    "width": 1152 // 3,
                    "height": 384,
                    "cropped_height": 384,
                    "fov": 60,
                },
                4: {
                    "pos": [-0.30, 0.3, 2.25],
                    "rot": [0.0, 0.0, 180 - 57.5],
                    "width": 1152 // 3,
                    "height": 384,
                    "cropped_height": 384,
                    "fov": 60,
                },
                5: {
                    "pos": [-0.55, 0.0, 2.25],
                    "rot": [0.0, 0.0, 180.0],
                    "width": 1152 // 3,
                    "height": 384,
                    "cropped_height": 384,
                    "fov": 60,
                },
                6: {
                    "pos": [-0.30, -0.3, 2.25],
                    "rot": [0.0, 0.0, -180 + 57.5],
                    "width": 1152 // 3,
                    "height": 384,
                    "cropped_height": 384,
                    "fov": 60,
                },
            }
        elif self.target_dataset == TargetDataset.CARLA_LEADERBOARD2_3CAMERAS:
            return {
                1: {
                    "pos": [0.1, -0.35, 2.25],
                    "rot": [0.0, 0.0, -54.5],
                    "width": 1152 // 3,
                    "height": 384,
                    "cropped_height": 384,
                    "fov": 60,
                },
                2: {
                    "pos": [0.35, 0.0, 2.25],
                    "rot": [0.0, 0.0, 0.0],
                    "width": 1152 // 3,
                    "height": 384,
                    "cropped_height": 384,
                    "fov": 60,
                },
                3: {
                    "pos": [0.1, 0.35, 2.25],
                    "rot": [0.0, 0.0, 54.5],
                    "width": 1152 // 3,
                    "height": 384,
                    "cropped_height": 384,
                    "fov": 60,
                },
            }
        elif self.target_dataset == TargetDataset.NAVSIM_4CAMERAS:
            return {
                1: NUPLAN_CAMERA_CALIBRATION["CAM_L0"],
                2: NUPLAN_CAMERA_CALIBRATION["CAM_F0"],
                3: NUPLAN_CAMERA_CALIBRATION["CAM_R0"],
                4: NUPLAN_CAMERA_CALIBRATION["CAM_B0"],
            }
        elif self.target_dataset == TargetDataset.WAYMO_E2E_2025_3CAMERAS:
            from pdm_lite_utils_0916 import waymo_e2e_camera_setting_to_carla

            return {
                1: waymo_e2e_camera_setting_to_carla(
                    WAYMO_E2E_INTRINSIC,
                    WAYMO_E2E_2025_CAMERA_SETTING["FRONT_RIGHT"]["extrinsic"],
                    WAYMO_E2E_2025_CAMERA_SETTING["FRONT_RIGHT"]["width"],
                    WAYMO_E2E_2025_CAMERA_SETTING["FRONT_RIGHT"]["height"],
                    WAYMO_E2E_2025_CAMERA_SETTING["FRONT_RIGHT"]["cropped_height"],
                ),
                2: waymo_e2e_camera_setting_to_carla(
                    WAYMO_E2E_INTRINSIC,
                    WAYMO_E2E_2025_CAMERA_SETTING["FRONT"]["extrinsic"],
                    WAYMO_E2E_2025_CAMERA_SETTING["FRONT"]["width"],
                    WAYMO_E2E_2025_CAMERA_SETTING["FRONT"]["height"],
                    WAYMO_E2E_2025_CAMERA_SETTING["FRONT"]["cropped_height"],
                ),
                3: waymo_e2e_camera_setting_to_carla(
                    WAYMO_E2E_INTRINSIC,
                    WAYMO_E2E_2025_CAMERA_SETTING["FRONT_LEFT"]["extrinsic"],
                    WAYMO_E2E_2025_CAMERA_SETTING["FRONT_LEFT"]["width"],
                    WAYMO_E2E_2025_CAMERA_SETTING["FRONT_LEFT"]["height"],
                    WAYMO_E2E_2025_CAMERA_SETTING["FRONT_LEFT"]["cropped_height"],
                ),
            }
        raise ValueError(f"Unsupported target dataset: {self.target_dataset}")

    # --- Radar Configuration ---
    num_radar_sensors = 4

    @property
    def radar_calibration(self):
        """返回雷达传感器标定配置，包括安装位置与朝向。

        当前只支持 4 路雷达传感器配置。
        """
        return {
            "1": {
                "pos": [2.6, 0, 0.60],  # 左前
                "rot": [0.0, 0.0, -45.0],
                "horz_fov": 90,
                "vert_fov": 0.1,
            },
            "2": {
                "pos": [2.6, 0, 0.60],  # 前方
                "rot": [0.0, 0.0, 45.0],
                "horz_fov": 90,
                "vert_fov": 0.1,
            },
            "3": {
                "pos": [-2.6, 0, 0.60],  # 右前
                "rot": [0.0, 0.0, 135],
                "horz_fov": 90,
                "vert_fov": 0.1,
            },
            "4": {
                "pos": [-2.6, 0, 0.60],  # 后方
                "rot": [0.0, 0.0, 225],
                "horz_fov": 90,
                "vert_fov": 0.1,
            },
        }

    # 是否启用雷达传感器。
    use_radars = True
    # 是否把雷达点云按 LiDAR 格式保存。
    save_radar_pc_as_lidar = True
    # 是否只保存 BEV 范围内的 LiDAR 数据。
    save_lidar_only_inside_bev = True
    # 是否复制 ego 附近的雷达点，以增强近距离检测效果。
    duplicate_radar_near_ego = True
    # 复制雷达点时围绕 ego 的作用半径。
    duplicate_radar_radius = 32
    # 雷达点复制倍数。
    duplicate_radar_factor = 5

    # --- Data Storage ---
    # 是否以更低分辨率保存深度图。
    save_depth_lower_resolution = True

    @property
    def save_depth_resolution_ratio(self):
        """返回深度图保存时的降采样比例。"""
        if self.is_on_slurm:
            return 4
        return 4

    # 保存深度图时使用的位数。
    save_depth_bits = 8
    # 是否只保存非地面的 LiDAR 点。
    save_only_non_ground_lidar = True
    # 是否把语义分割按分组格式保存。
    save_grouped_semantic = True

    # --- Temporal Data ---
    # ego 车辆保留的时序数据点数量。
    ego_num_temporal_data_points_saved = 200
    # 其他车辆保留的时序数据点数量。
    other_vehicles_num_temporal_data_points_saved = 40

    # --- Agent Configuration ---
    # 模拟器帧率。
    carla_fps = 20
    # CARLA 单帧时长，单位秒。
    carla_frame_rate = 1.0 / carla_fps
    # 边界框预测执行 NMS 时采用的 IoU 阈值。
    iou_treshold_nms = 0.2
    # route planner waypoint 的最小选取距离。
    route_planner_min_distance = 7.5
    # route planner waypoint 的最大选取距离。
    route_planner_max_distance = 50.0
    # expert 跟随稠密 route 时 waypoint 的最小距离。
    dense_route_planner_min_distance = 2.4
    # CARLA 初始化时预留的起始延迟帧数。
    inital_frames_delay = 1

    # route planning 使用的目标点距离集合，单位米。
    tp_distances = [
        3.0,
        3.25,
        3.5,
        3.75,
        4.0,
        4.25,
        4.5,
        4.75,
        5.0,
        5.25,
        5.5,
        5.75,
        6.0,
        6.25,
        6.5,
        6.75,
        7.0,
        7.25,
        7.5,
        7.75,
        8.0,
        8.25,
        8.5,
        8.75,
        9.0,
        9.25,
        9.5,
        9.75,
        10.0,
    ]

    # ego 车包围盒在 x 方向上的半尺寸。
    ego_extent_x = 2.4508416652679443
    # ego 车包围盒在 y 方向上的半尺寸。
    ego_extent_y = 1.0641621351242065
    # ego 车包围盒在 z 方向上的半尺寸。
    ego_extent_z = 0.7553732395172119

    # 安全包围盒的最小 z 坐标。
    safety_box_z_min = 0.5
    # 安全包围盒的最大 z 坐标。
    safety_box_z_max = 1.5

    # --- Safety Box Properties ---
    @property
    def safety_box_y_min(self):
        """返回相对 ego 车辆的安全包围盒最小 y 边界。"""
        return -self.ego_extent_y * 0.8

    @property
    def safety_box_y_max(self):
        """返回相对 ego 车辆的安全包围盒最大 y 边界。"""
        return self.ego_extent_y * 0.8

    @property
    def safety_box_x_min(self):
        """返回相对 ego 车辆的安全包围盒最小 x 边界。"""
        return self.ego_extent_x

    @property
    def safety_box_x_max(self):
        """返回相对 ego 车辆的安全包围盒最大 x 边界。"""
        return self.ego_extent_x + 2.5

    @property
    def is_on_slurm(self):
        """判断当前是否运行在 SLURM 集群环境中。"""
        return os.getenv("SLURM_JOB_ID") is not None

    @property
    def is_on_tcml(self):
        """判断当前是否运行在图宾根机器学习训练中心环境中。"""
        return os.getenv("TCML") is not None

    # --- Configuration Parsing Methods ---

    def parse(self, loaded_config, env_key: str, raise_error_on_missing_key: bool):
        # --- 环境变量优先级最高，会覆盖配置文件中的同名字段。
        """
        功能: 合并环境变量和已加载配置中的参数，并把结果逐项写回当前配置对象。
        
        输入:
            loaded_config: 已加载的配置对象，用于合并默认值与覆盖项。
            env_key: 当前配置项对应的环境变量名；存在时会覆盖配置文件中的同名取值。
            raise_error_on_missing_key: 找不到必须配置项时是否立即抛错，避免训练或推理在缺参状态下继续运行。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        env_params = os.getenv(env_key, "").strip()
        if not env_params:
            env_params = {}
        else:
            parsed = OmegaConf.create(OmegaConf.from_dotlist(env_params.split()))
            env_params = OmegaConf.to_container(parsed, resolve=True)

        # --- 其次读取配置文件中的参数。
        if loaded_config is None:
            loaded_config = {}

        # --- 用环境变量里的字段覆盖配置文件同名值。
        for key, value in env_params.items():
            loaded_config[key] = value

        # --- 将合并后的结果逐项写回当前配置对象。
        for key, value in loaded_config.items():
            if hasattr(self, key) and not callable(getattr(self, key)):
                try:
                    setattr(self, key, value)
                except Exception as _:
                    pass
            elif raise_error_on_missing_key:
                raise AttributeError(f"Unknown configuration key: {key}")

        self._loaded_config = (
            loaded_config  # 保存下来，供 `cli_overridable_property` 风格的属性包装器读取。
        )

    def __setattr__(self, name, value):
        # 重写 __setattr__，防止把值写入类中未声明的字段。
        # 这种情况通常发生在重构后字段改名，但调用方仍沿用旧名字时。
        # 这里会先检查目标属性是否允许被设置。
        """
        功能: 把写入的字段记录到覆盖字典中，确保配置对象后续能够区分默认值和显式覆盖值。
        
        输入:
            name: 当前要读取、写入或注册的名称标识。
            value: 准备写入目标字段的值。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        allowed = set()
        for cls in self.__class__.__mro__:
            allowed.update(getattr(cls, "__dict__", {}).keys())
        allowed.update(self.__dict__.keys())

        if name not in allowed and not name.startswith("_"):
            raise AttributeError(
                f"Can't set unknown attribute '{name}'. Please check if this variable might have been renamed."
            )
        super().__setattr__(name, value)

    def base_dict(self):
        """
        功能: 返回仅包含基础配置字段的字典表示，便于序列化或与覆盖项分离处理。
        
        输入:
            无。
        输出:
            返回字典，其中收集当前配置对象上可访问的非可调用属性值。
        """
        out = {}
        for k in dir(self):
            if k.startswith("_"):
                continue
            try:
                v = getattr(self, k)
                if not callable(v):
                    out[k] = v
            except Exception:
                pass
        return out


def overridable_property(fn):
    """
    功能: 把普通方法包装成可被配置覆盖的 property，用于在配置层重写默认超参数。
    
    输入:
        fn: 被包装的原始函数或方法对象。
    输出:
        返回一个 property；读取时优先取实例上的覆盖值，否则回退到 `fn` 计算默认值。
    """
    attr_name = fn.__name__

    @property
    def wrapper(self):
        """
        功能: 在访问可覆盖 property 时优先读取实例级覆盖值；若未覆盖，则回退到原始函数计算默认值。
        
        输入:
            无。
        输出:
            返回调用 `fn` 得到的结果。
        """
        try:
            if attr_name in self._loaded_config:
                return type(fn(self))(self._loaded_config[attr_name])
        except:
            pass
        return fn(self)

    return wrapper


class TrainingConfig(BaseConfig):
    @property
    def target_dataset(self):
        """
        功能: 根据当前训练数据开关组合推断目标数据集类型，供数据预处理与模型分支选择使用。
        
        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        if self.use_waymo_e2e_data and not self.mixed_data_training:
            return TargetDataset.WAYMO_E2E_2025_3CAMERAS
        elif self.use_navsim_data and not self.use_carla_data:
            return TargetDataset.NAVSIM_4CAMERAS
        elif "carla_leaderboad2_v3" in self.carla_root:
            return TargetDataset.CARLA_LEADERBOARD2_3CAMERAS
        elif "carla_leaderboad2_v8" in self.carla_root:
            return TargetDataset.CARLA_LEADERBOARD2_3CAMERAS
        elif "carla_leaderboad2_v10" in self.carla_root:
            return TargetDataset.CARLA_LEADERBOARD2_6CAMERAS
        elif "carla_leaderboad2_v12" in self.carla_root:
            return TargetDataset.NAVSIM_4CAMERAS
        elif "carla_leaderboad2_v14" in self.carla_root:
            return TargetDataset.WAYMO_E2E_2025_3CAMERAS
        elif "data/carla_today/results/data/garage_v2_2025_06_23" in self.carla_root:
            return TargetDataset.NAVSIM_4CAMERAS
        raise ValueError(f"Unknown CARLA root path: {self.carla_root}")

    @property
    def num_available_cameras(self):
        """根据目标数据集返回可用的相机总数。"""
        return {
            TargetDataset.CARLA_LEADERBOARD2_3CAMERAS: 3,
            TargetDataset.CARLA_LEADERBOARD2_6CAMERAS: 6,
            TargetDataset.CARLA_LEADERBOARD2_3CAMERAS: 3,
            TargetDataset.NAVSIM_4CAMERAS: 4,
            TargetDataset.WAYMO_E2E_2025_3CAMERAS: 3,
        }[self.target_dataset]

    @overridable_property
    def used_cameras(self):
        """返回当前训练中实际启用的相机布尔列表。

        该列表可被外部配置覆盖；某一路相机若为 `False`，训练阶段会忽略该通道。
        """
        return [True] * self.num_available_cameras

    @property
    def num_used_cameras(self):
        """统计训练阶段实际启用的相机数量。"""
        return sum(int(use) for use in self.used_cameras)

    # --- Planning Area ---
    # BEV 网格中每米对应的像素数。
    pixels_per_meter = 4.0

    @property
    def min_x_meter(self):
        """返回规划区域在 x 方向上的后边界，单位米。"""
        if self.target_dataset == TargetDataset.WAYMO_E2E_2025_3CAMERAS:
            return 0
        return -32

    @property
    def max_x_meter(self):
        """返回规划区域在 x 方向上的前边界，单位米。"""
        if self.carla_leaderboard_mode:
            return 64
        if self.target_dataset == TargetDataset.WAYMO_E2E_2025_3CAMERAS:
            return 64
        return 32

    @property
    def min_y_meter(self):
        """返回规划区域在 y 方向上的左边界，单位米。"""
        if self.carla_leaderboard_mode:
            return -40
        return -32

    @property
    def max_y_meter(self):
        """返回规划区域在 y 方向上的右边界，单位米。"""
        if self.carla_leaderboard_mode:
            return 40
        return 32

    @property
    def lidar_width_pixel(self):
        """返回 LiDAR BEV 表示在 x 方向上的像素宽度。"""
        return int((self.max_x_meter - self.min_x_meter) * self.pixels_per_meter)

    @property
    def lidar_height_pixel(self):
        """返回 LiDAR BEV 表示在 y 方向上的像素高度。"""
        return int((self.max_y_meter - self.min_y_meter) * self.pixels_per_meter)

    @property
    def lidar_width_meter(self):
        """返回 LiDAR 覆盖区域在 x 方向上的物理宽度。"""
        return int(self.max_x_meter - self.min_x_meter)

    @property
    def lidar_height_meter(self):
        """返回 LiDAR 覆盖区域在 y 方向上的物理高度。"""
        return int(self.max_y_meter - self.min_y_meter)

    # 是否以可视化模式加载数据集，此时会关闭随机化与增强。
    visualize_dataset = False
    # 是否专门可视化失败场景，同时关闭随机化与增强。
    visualize_failed_scenarios = False
    # 是否额外加载数据集中的 BEV 第三人称图像以便调试。
    load_bev_3rd_person_images = False

    # --- Training ID, Logging setting ---
    # 训练随机种子。
    seed = 0
    # WandB 实验 ID；若为 None 则自动生成。
    wandb_id: str = None
    # WandB 恢复策略，可选 must / allow / never。
    wandb_resume = "never"
    # 实验描述文本。
    description = "My Experiment."
    # 训练时是否输出可视化图像。
    visualize_training = True
    # 实验唯一标识符。
    id = "Experiment 1."
    # 断点续训时加载的检查点文件。
    load_file: str = None
    # 是否从已加载 checkpoint 记录的 epoch 继续训练。
    continue_epoch = False

    @property
    def epoch_checkpoints_keep(self):
        """返回训练期间需要保留的 checkpoint 轮次列表。"""
        if self.use_carla_data and not self.mixed_data_training:
            return []
        return [sum([1 * 2**i for i in range(n)]) for n in range(3, 10)]

    # --- Training cache ---
    # 是否启用训练 session 级缓存，可减少数据加载时间。
    use_training_session_cache = True
    # 是否启用持久化缓存，可减少重型特征构建开销。
    use_persistent_cache = False
    # 是否在每次训练启动时强制重建缓存。
    force_rebuild_data_cache = False

    @property
    def carla_cache_path(self):
        """返回用于区分缓存兼容性的关键配置元组。"""
        return (
            str(self.image_width_before_camera_subselection),
            str(self.final_image_height),
            str(self.min_x_meter),
            str(self.max_x_meter),
            str(self.min_y_meter),
            str(self.max_y_meter),
            str(self.detect_boxes),
            str(self.use_depth),
            str(self.use_semantic),
            str(self.use_bev_semantic),
            str(self.load_bev_3rd_person_images),
            str(self.training_used_lidar_steps),
            str(self.num_radar_forecast_steps),
            str(self.radar_waypoints_spacing),
        )

    @property
    def ssd_cache_path(self):
        """返回 SSD 缓存目录路径。"""
        tmp_folder = "/scratch/" + str(os.environ.get("SLURM_JOB_ID"))
        if not self.is_on_tcml:
            tmp_folder = str(os.environ.get("SCRATCH", "/tmp"))
        return tmp_folder

    # CARLA 传感器数据根目录。
    carla_root = "data/carla_leaderboad2_v12/results/data/sensor_data/"

    @property
    def carla_data(self):
        """返回 CARLA 数据目录路径。"""
        return os.path.join(self.carla_root, "data")

    # --- Training ---
    # 训练日志输出目录。
    logdir = None
    # 保存图像时使用的 PNG 压缩等级。
    training_png_compression_level = 6
    # 将车辆样本视为有效所需的最少 LiDAR 点数。
    vehicle_min_num_lidar_points = 1
    # 将车辆样本视为有效所需的最少可见像素数。
    vehicle_min_num_visible_pixels = 1
    # 将行人样本视为有效所需的最少 LiDAR 点数。
    pedestrian_min_num_lidar_points = 5
    # 将行人样本视为有效所需的最少可见像素数。
    pedestrian_min_num_visible_pixels = 15
    # 将停车车辆样本视为有效所需的最少 LiDAR 点数。
    parking_vehicle_min_num_lidar_points = 3
    # 将停车车辆样本视为有效所需的最少可见像素数。
    parking_vehicle_min_num_visible_pixels = 5
    # GradScaler 的初始缩放因子。
    grad_scaler_init_scale = 1024
    # GradScaler 的增长倍数。
    grad_scaler_growth_factor = 2
    # 当梯度过大时，GradScaler 的回退倍数。
    grad_scaler_backoff_factor = 0.5
    # 隔多少步尝试提升 GradScaler 缩放值。
    grad_scaler_growth_interval = 256
    # GradScaler 允许的最大缩放值。
    grad_scaler_max_grad_scale = 2**16

    @property
    def sync_batchnorm(self) -> bool:
        """指示是否在分布式进程之间同步 batch normalization。"""
        return False

    # 训练时是否冻结 batch norm 层。
    freeze_batchnorm = False

    @overridable_property
    def epochs(self):
        """返回当前配置下的总训练轮数。"""
        if self.carla_leaderboard_mode:
            return 31
        if self.target_dataset == TargetDataset.NAVSIM_4CAMERAS:
            return 61
        if self.target_dataset == TargetDataset.WAYMO_E2E_2025_3CAMERAS:
            return 20
        raise ValueError("Unknown target dataset")

    @overridable_property
    def batch_size(self):
        """返回训练 batch size。"""
        if not self.is_on_slurm:  # Local training
            return 4
        return 64

    @property
    def torch_float_type(self):
        """返回训练时使用的 PyTorch 浮点精度类型。"""
        if self.use_mixed_precision_training and self.gpu_name in ["a100", "l40s"]:
            return torch.bfloat16
        return torch.float32

    @property
    def use_mixed_precision_training(self):
        """指示当前是否启用混合精度训练。"""
        return self.gpu_name in ["a100", "l40s"]

    @property
    def need_grad_scaler(self):
        """指示混合精度训练下是否还需要梯度缩放器。"""
        return (
            self.use_mixed_precision_training and self.torch_float_type == torch.float16
        )

    # 是否在分布式训练中使用 ZeRO 冗余优化器。
    use_zero_redundancy = False

    @property
    def save_model_checkpoint(self):
        """指示训练过程中是否保存模型 checkpoint。"""
        if self.is_on_slurm:
            return True
        return True

    @property
    def is_pretraining(self):
        """指示当前是否处于预训练阶段。"""
        return not self.use_planning_decoder

    # --- Training speed and memory optimization ---
    # DataLoader 预取 batch 时使用的 worker 数量。
    prefetch_factor = 8

    @property
    def compile(self):
        """指示是否启用模型编译优化。"""
        return True

    @property
    def channel_last(self):
        """指示输入张量是否使用 channel-last 内存布局。"""
        return True

    # --- Learning rate and epochs ---
    # 模型基础学习率。
    lr = 3e-4

    # --- Model input ---
    @property
    def skip_first(self):
        """返回序列开头需要跳过的帧数。"""
        if self.is_pretraining and not self.mixed_data_training:
            return 1
        return self.num_way_points_prediction

    @property
    def skip_last(self):
        """返回序列末尾需要跳过的帧数。"""
        if self.is_pretraining:
            return 1
        if self.carla_leaderboard_mode:
            return self.num_way_points_prediction
        if self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return self.num_way_points_prediction * 2
        raise ValueError("Unknown target dataset")

    # --- RaDAR ---
    @property
    def radar_detection(self):
        """指示是否把雷达点作为模型额外输入。"""
        return self.carla_leaderboard_mode and not self.use_tfpp_planning_decoder

    @overridable_property
    def use_radar_detection(self):
        """指示训练/推理阶段是否启用雷达检测输入。"""
        return self.carla_leaderboard_mode and not self.use_tfpp_planning_decoder

    # 每个雷达传感器固定采样的点数。
    num_radar_points_per_sensor = 75
    # Transformer 中雷达 query 的数量。
    num_radar_queries = 20
    # 雷达 tokenizer 的隐藏维度。
    radar_hidden_dim_tokenizer = 1024
    # 雷达 token 的维度。
    radar_token_dim = 256
    # 雷达 transformer 前馈层维度。
    radar_tf_dim_ff = 1024
    # 雷达分支的 dropout 比例。
    radar_dropout = 0.1
    # 雷达 transformer 的注意力头数。
    radar_num_heads = 8
    # 雷达处理分支的 transformer 层数。
    radar_num_layers = 4
    # 雷达解码器的隐藏维度。
    radar_hidden_dim_decoder = 1024
    # 雷达分类损失权重。
    radar_classification_loss_weight = 1.0
    # 雷达轨迹预测损失权重。
    radar_forecast_loss_weight = 0.1
    # 雷达回归损失权重。
    radar_regression_loss_weight = 5.0
    # 雷达位置编码中正弦特征的数量。
    radar_sine_features = 128
    # 雷达传感器总数。
    num_radar_sensors = 4
    # 是否同时预测雷达检测目标的未来运动。
    forecast_radar_detections = False
    # 雷达检测目标未来预测步数。
    num_radar_forecast_steps = 8
    # 雷达预测 waypoint 的间隔，例如 5 表示约 4Hz 预测。
    radar_waypoints_spacing = 5
    # 未来 waypoint 的最大距离。
    max_distance_future_waypoint = 10.0

    # --- Data filtering and bucket system ---
    # 是否强制从头重建 bucket 集合。
    force_rebuild_bucket = False
    # 是否打乱 bucket 中 route 的顺序。
    randomize_route_order = False
    # 是否只使用部分数据参与训练。
    subsample_data = False
    # 是否在训练时跳过 Town13 的 route。
    hold_out_town13_routes = False

    @property
    def carla_bucket_collection(self):
        """返回当前训练配置对应的 bucket 集合名称。"""
        if (
            self.use_carla_data
            and self.use_waymo_e2e_data
            and not self.force_rebuild_bucket
            and not self.force_rebuild_data_cache
        ):
            return "navsim"
        if (
            self.use_carla_data
            and self.use_navsim_data
            and not self.force_rebuild_bucket
            and not self.force_rebuild_data_cache
        ):
            return "navsim"
        if self.visualize_failed_scenarios:
            return "failed"
        if self.subsample_data:
            return "subsampled_posttrain"
        if self.is_pretraining and self.hold_out_town13_routes:
            return "town13_heldout_pretrain"
        if (
            self.is_pretraining
            or self.visualize_dataset
            or self.force_rebuild_data_cache
        ):
            return "full_pretrain"
        if not self.is_pretraining and self.hold_out_town13_routes:
            return "town13_heldout_posttrain"
        return "full_posttrain"

    @property
    def bucket_collection_path(self):
        """返回 bucket 集合目录路径。"""
        return os.path.join(self.carla_root, "buckets")

    # --- Training to recover from drift ---
    # 是否启用旋转和平移扰动，以增强偏航恢复能力。
    use_sensor_perburtation = True

    # 传感器扰动样本被采样到的概率。
    @overridable_property
    def use_sensor_perburtation_prob(self):
        """
        功能: 根据是否处于 leaderboard 模式给出传感器扰动采样概率，控制训练时有多少样本会注入位姿或朝向偏差来提升抗漂移能力。
        
        输入:
            无。
        输出:
            返回浮点数概率；普通训练集使用 `0.8`，leaderboard 模式降为 `0.5`。
        """
        if not self.carla_leaderboard_mode:
            return 0.8
        return 0.5

    @overridable_property
    def use_extreme_sensor_perburtation_prob(self):
        """返回在已采样扰动样本中继续施加极端扰动的概率。"""
        if self.is_pretraining and not self.carla_leaderboard_mode:
            return 0.5
        return 0.0

    # --- Regularization ---
    @property
    def use_color_aug(self):
        """指示是否启用基于图像颜色的增强。"""
        # 数据集可视化模式下关闭颜色增强，避免调试画面被扰动。
        return not self.visualize_dataset

    @property
    def use_color_aug_prob(self):
        """返回颜色增强被应用的概率。"""
        if self.carla_leaderboard_mode:
            return 0.2
        return 0.1

    # 正则化项的权重衰减系数。
    weight_decay = 0.01

    # 训练时是否启用梯度裁剪。
    @property
    def use_grad_clip(self):
        """指示当前训练配置是否启用梯度裁剪。"""
        return False

    # 梯度范数裁剪使用的分位点。
    grad_quantile = 0.99
    # 梯度历史缓冲区长度。
    grad_history_length = 1000
    # 是否使用参数分组形式的优化器配置。
    use_optimizer_groups = False

    # 是否使用带重启的余弦学习率调度，否则仅执行单周期余弦衰减。
    @overridable_property
    def use_cosine_annealing_with_restarts(self):
        """
        功能: 根据目标数据集选择学习率调度策略，决定训练循环是使用带重启的余弦退火，还是仅执行单次余弦衰减。
        
        输入:
            无。
        输出:
            返回布尔值；Waymo E2E 三相机场景关闭重启，其余数据集开启重启。
        """
        if self.target_dataset == TargetDataset.WAYMO_E2E_2025_3CAMERAS:
            return False
        return True

    # --- Depth ---
    @overridable_property
    def use_depth(self):
        """指示是否把深度预测作为辅助任务。"""
        return self.carla_leaderboard_mode

    # --- LiDAR setting ---
    @property
    def training_used_lidar_steps(self):
        """返回训练时叠加的 LiDAR 历史帧数，用于提供运动线索。"""
        return 10

    # LiDAR 点允许的最小 z 坐标。
    min_z = -4
    # LiDAR 点允许的最大 z 坐标。
    max_z = 4
    # 体素化 LiDAR 中每个像素保留的最大点数。
    hist_max_per_pixel = 5

    @property
    def lidar_vert_anchors(self):
        """返回 LiDAR 特征图在垂直方向上的 anchor 数。"""
        return self.lidar_height_pixel // 32

    @property
    def lidar_horz_anchors(self):
        """返回 LiDAR 特征图在水平方向上的 anchor 数。"""
        return self.lidar_width_pixel // 32

    # --- Bounding boxes detection ---
    # 是否启用边界框检测辅助任务。
    detect_boxes = True
    # 是否在调试时可视化边界框。
    debug_boxes_visualization = True
    # 是否为 CenterNet 使用全局平均因子。
    center_net_global_avg_factor = False
    # 边界框检测中纳入的静态物体类型白名单。
    data_bb_static_types_white_list = [
        "static.prop.constructioncone",
        "static.prop.trafficwarning",
    ]
    # 接受检测框所需的最小置信度阈值。
    bb_confidence_threshold = 0.3
    # 系统最多保留的边界框数量。
    max_num_bbs = 90
    # CenterNet 参数。
    # 目标朝向离散化使用的方向 bin 数。
    num_dir_bins = 12
    # 检测阶段保留的 top-K 中心点数量。
    top_k_center_keypoints = 100
    # CenterNet 最大池化核大小。
    center_net_max_pooling_kernel = 3
    # 边界框检测头输入通道数。
    bb_input_channel = 64
    # 车门开启时额外增加的安全宽度。
    car_open_door_extra_width = 1.2
    # 边界框检测总类别数。
    num_bb_classes = len(TransfuserBoundingBoxClass)

    # --- Context and statuses ---
    @overridable_property
    def use_discrete_command(self):
        """指示网络是否使用离散 command 作为输入。"""
        if self.target_dataset == TargetDataset.WAYMO_E2E_2025_3CAMERAS:
            return False
        return True

    @property
    def discrete_command_dim(self):
        """返回离散 command 输入的维度。"""
        if self.carla_leaderboard_mode:
            return 6
        elif self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return 4
        elif self.target_dataset in [
            TargetDataset.WAYMO_E2E_2025_3CAMERAS,
        ]:
            return 4
        raise ValueError("Unknown target dataset")

    # 是否给 target point 添加噪声以增强鲁棒性。
    use_noisy_tp = False
    # 是否把速度作为网络输入。
    use_velocity = True

    @property
    def max_speed(self):
        """返回车辆速度归一化所采用的最大速度上限，单位 m/s。"""
        if self.carla_leaderboard_mode:
            return 25.0
        if self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return 15.0
        if self.target_dataset in [
            TargetDataset.WAYMO_E2E_2025_3CAMERAS,
        ]:
            return 33.33
        raise ValueError("Unknown target dataset")

    @property
    def use_acceleration(self):
        """指示网络是否把加速度作为输入特征。"""
        return not self.carla_leaderboard_mode and self.target_dataset not in [
            TargetDataset.WAYMO_E2E_2025_3CAMERAS
        ]

    @property
    def max_acceleration(self):
        """返回加速度归一化所采用的最大值。"""
        if self.carla_leaderboard_mode:
            return 10.0
        if self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return 4.0

    @property
    def use_previous_tp(self):
        """指示是否把上一个已访问 target point 作为网络输入。"""
        if self.carla_leaderboard_mode and not self.use_tfpp_planning_decoder:
            return True
        return False

    @property
    def use_next_tp(self):
        """指示是否把下一个 target point 作为网络输入。"""
        if self.carla_leaderboard_mode and not self.use_tfpp_planning_decoder:
            return True
        return False

    @property
    def use_tp(self):
        """指示是否把当前 target point 作为网络输入。"""
        if self.carla_leaderboard_mode:
            return True
        return False

    @property
    def target_points_normalization_constants(self):
        """返回 target point 归一化常数 `[x_norm, y_norm]`。"""
        return [[200.0, 50.0]]

    @property
    def tp_pop_distance(self):
        """返回从 route 中弹出 target point 的距离阈值。"""
        return 3.25

    @overridable_property
    def use_past_positions(self):
        """指示是否把历史位置作为网络输入。"""
        return not self.carla_leaderboard_mode and self.target_dataset in [
            TargetDataset.WAYMO_E2E_2025_3CAMERAS
        ]

    @overridable_property
    def use_past_speeds(self):
        """指示是否把历史速度作为网络输入。"""
        return not self.carla_leaderboard_mode and self.target_dataset in [
            TargetDataset.WAYMO_E2E_2025_3CAMERAS
        ]

    @overridable_property
    def num_past_samples_used(self):
        """返回网络输入中使用的历史样本数。"""
        if self.use_past_positions or self.use_past_speeds:
            return 6
        return 0

    # --- Planning decoder configuration ---
    # TransFuser 中 BEV cross-attention 层数。
    transfuser_num_bev_cross_attention_layers = 6
    # BEV cross-attention 的注意力头数。
    transfuser_num_bev_cross_attention_heads = 8
    # transformer token 维度。
    transfuser_token_dim = 256

    @property
    def predict_target_speed(self):
        """指示模型是否预测目标速度。"""
        return self.carla_leaderboard_mode

    @property
    def predict_spatial_path(self):
        """指示模型是否预测空间路径。"""
        return self.carla_leaderboard_mode

    # 是否预测带时间信息的空间 waypoint。
    predict_temporal_spatial_waypoints = True

    # 模型是否启用 planning decoder。
    use_planning_decoder = False

    # 是否使用 carla_garage 版本的 planning decoder 实现。
    use_tfpp_planning_decoder = False

    # planning decoder 中 GRU 的隐藏维度。
    gru_hidden_size = 64

    @property
    def target_speed_classes(self):
        """返回 CARLA 目标速度分类的类别集合，单位 m/s。"""
        return [
            0.0,
            4.0,
            8.0,
            10.0,
            13.88888888,
            16.0,
            17.77777777,
            20.0,
        ]

    @property
    def target_speeds(self):
        """
        功能: 返回训练配置中用于速度分类或规划目标的目标速度列表，直接复用 `target_speed_classes` 定义。
        
        输入:
            无。
        输出:
            返回目标速度列表，内容与 `target_speed_classes` 配置保持一致。
        """
        return self.target_speed_classes

    # 是否使用样条对 route 点进行平滑。
    smooth_route = True
    # 用于 route 平滑的点数。
    num_route_points_smoothing = 20
    # 需要预测的 route checkpoint 数量，必须小于 `num_route_points_smoothing`。
    num_route_points_prediction = 10

    @property
    def num_way_points_prediction(self):
        """返回需要预测的 waypoint 数量。"""
        if self.carla_leaderboard_mode:
            return 8  # 2 seconds
        elif self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return 8  # 4 seconds
        elif self.target_dataset in [TargetDataset.WAYMO_E2E_2025_3CAMERAS]:
            return 10  # 5 seconds
        raise ValueError("Unknown target dataset")

    # 预测结果中相邻 waypoint 的间隔，例如 5 代表约 4Hz 预测。
    @property
    def waypoints_spacing(self):
        """
        功能: 根据目标数据集和 leaderboard 模式返回预测 waypoint 的时间间隔设置。
        
        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        if self.carla_leaderboard_mode:
            return 5  # 4Hz
        elif self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return 10  # 2Hz
        elif self.target_dataset in [TargetDataset.WAYMO_E2E_2025_3CAMERAS]:
            return 10  # 2Hz
        raise ValueError("Unknown target dataset")

    # --- Image config ---
    @property
    def crop_height(self):
        """返回图像底部需要裁剪的像素数。"""
        return (
            self.camera_calibration[1]["height"]
            - self.camera_calibration[1]["cropped_height"]
        )

    @property
    def carla_crop_height_type(self):
        """返回应用在 CARLA 图像上的裁剪类型。"""
        if self.carla_leaderboard_mode:
            return CarlaImageCroppingType.NONE
        elif self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return CarlaImageCroppingType.BOTTOM
        elif self.target_dataset in [TargetDataset.WAYMO_E2E_2025_3CAMERAS]:
            return CarlaImageCroppingType.NONE
        raise ValueError("Unknown target dataset")

    @property
    def image_width_before_camera_subselection(self):
        """返回相机筛选前，图像在拼接后的总宽度。"""
        return self.num_available_cameras * self.camera_calibration[1]["width"]

    @property
    def final_image_width(self):
        """返回裁剪并筛选相机后图像的最终宽度。"""
        return self.num_used_cameras * self.camera_calibration[1]["width"]

    @property
    def final_image_height(self):
        """返回裁剪后图像的最终高度。"""
        return self.camera_calibration[1]["cropped_height"]

    @property
    def img_vert_anchors(self):
        """返回图像特征图在垂直方向上的 anchor 数。"""
        return self.final_image_height // 32

    @property
    def img_horz_anchors(self):
        """返回图像特征图在水平方向上的 anchor 数。"""
        return self.num_used_cameras * self.camera_calibration[1]["width"] // 32

    # --- TransFuser backbone ---
    # 训练时是否冻结 backbone 权重。
    freeze_backbone = False
    # 图像编码 backbone 的架构名。
    image_architecture = "resnet34"
    # LiDAR 编码 backbone 的架构名。
    lidar_architecture = "resnet34"
    # 是否启用 Latent TF。
    LTF = False
    # 进行跨模态融合的 stage 数，例如 1 表示只融合最后一层。
    num_fusion_stages = 4
    # 是否只输入 ego 状态特征。
    only_ego_status_input = False

    # GPT 编码器配置。
    # GPT 层中的 block expansion 系数。
    block_exp = 4
    # 视觉 backbone 中 transformer 层数。
    n_layer = 2
    # transformer 注意力头数。
    n_head = 4
    # embedding dropout 概率。
    embd_pdrop = 0.1
    # 残差连接 dropout 概率。
    resid_pdrop = 0.1
    # 注意力 dropout 概率。
    attn_pdrop = 0.1
    # GPT 线性层正态初始化的均值。
    gpt_linear_layer_init_mean = 0.0
    # GPT 线性层正态初始化的标准差。
    gpt_linear_layer_init_std = 0.02
    # GPT 中 layer norm 的初始权重。
    gpt_layer_norm_init_weight = 1.0

    # --- Semantic segmentation ---
    # 是否把语义分割作为辅助损失。
    use_semantic = True
    # 语义分割总类别数。
    num_semantic_classes = len(TransfuserSemanticSegmentationClass)
    # 透视视角辅助任务的预测分辨率下采样倍数。
    perspective_downsample_factor = 1
    # 第一层反卷积的通道数。
    deconv_channel_num_0 = 128
    # 第二层反卷积的通道数。
    deconv_channel_num_1 = 64
    # 第三层反卷积的通道数。
    deconv_channel_num_2 = 32
    # 第一层上采样的放大倍数。
    deconv_scale_factor_0 = 4
    # 第二层上采样的放大倍数。
    deconv_scale_factor_1 = 8

    # --- BEV Semantic ---
    # 是否把 BEV 语义分割作为训练阶段的辅助损失。
    use_bev_semantic = True
    # BEV 语义分割总类别数。
    num_bev_semantic_classes = len(TransfuserBEVSemanticClass)
    # 行人在 BEV 语义图中的尺寸放大系数。
    scale_pedestrian_bev_semantic_size = 2.5
    # 行人在 BEV 表示中的最小外接尺寸。
    pedestrian_bev_min_extent = 0.4
    # BEV 特征金字塔的通道数。
    bev_features_chanels = 64
    # 预测 BEV 辅助任务时采用的下采样倍数。
    bev_down_sample_factor = 4
    # BEV 特征的上采样倍数。
    bev_upsample_factor = 2

    # --- Mixed data training settings ---
    # 是否使用 CARLA 数据训练。
    use_carla_data = True
    # 混合训练中使用的 CARLA 样本数，-1 表示使用全部数据。
    carla_num_samples = -1
    # 是否使用 NavSim 数据训练。
    use_navsim_data = False
    # NavSim 数据根目录。
    navsim_data_root = "data/navsim_training_cache/trainval"
    # 混合训练中使用的 NavSim 样本数，-1 表示使用全部数据。
    navsim_num_samples = -1
    # 是否在每个 batch 中动态调度 CARLA 样本数量。
    schedule_carla_num_samples = False
    # 是否使用 Waymo E2E 数据训练。
    use_waymo_e2e_data = False
    # 训练集里使用的 Waymo E2E 样本数量。
    waymo_e2e_num_training_samples = -1
    # Waymo E2E 训练集根目录。
    waymo_e2e_training_data_root = (
        "data/waymo_open_dataset_end_to_end_camera_v_1_0_0_training"
    )
    # Waymo E2E 验证集根目录。
    waymo_e2e_val_data_root = (
        "data/waymo_open_dataset_end_to_end_camera_v_1_0_0_val_rfm"
    )
    # Waymo E2E 测试集根目录。
    waymo_e2e_test_data_root = (
        "data/waymo_open_dataset_end_to_end_camera_v_1_0_0_test_submission"
    )
    # Waymo E2E 训练数据的下采样倍数。
    waymo_e2e_subsample_factor = 5

    @property
    def navsim_num_bev_semantic_classes(self):
        """返回 NavSim 数据中的 BEV 语义类别数。"""
        return len(NavSimBEVSemanticClass)

    @property
    def navsim_num_bb_classes(self):
        """返回 NavSim 数据中的边界框类别数。"""
        return len(NavSimBBClass)

    @property
    def mixed_data_training(self):
        """指示当前是否启用了多数据源混合训练。"""
        return (
            int(self.use_navsim_data)
            + int(self.use_carla_data)
            + int(self.use_waymo_e2e_data)
            > 1
        )

    @property
    def carla_leaderboard_mode(self):
        """指示当前是否采用 CARLA leaderboard 模式配置。"""
        return (
            self.target_dataset
            in [
                TargetDataset.CARLA_LEADERBOARD2_3CAMERAS,
                TargetDataset.CARLA_LEADERBOARD2_6CAMERAS,
            ]
            and not self.mixed_data_training
        )

    @beartype
    def detailed_loss_weights(
        self, source_dataset: int, epoch: int
    ) -> dict[str, float]:
        """计算所有辅助任务的归一化损失权重。

        参数:
            source_dataset: 当前样本来源的数据集类型枚举值，用于决定是否关闭部分任务的损失。
            epoch: 当前训练轮次，可用于按课程策略动态调整损失权重。

        返回:
            各辅助任务损失名称到对应权重值的字典，已根据数据集类型和配置开关完成过滤。
        """

        weights = {
            "loss_semantic": 1.0,
            "loss_depth": 0.00001,
            "loss_bev_semantic": 1.0,
            "loss_center_net_heatmap": 1.0,
            "loss_center_net_wh": 1.0,
            "loss_center_net_offset": 1.0,
            "loss_center_net_yaw_class": 1.0,
            "loss_center_net_yaw_res": 1.0,
            "loss_center_net_velocity": 1.0,
            "radar_loss": 1.0,
        }

        if source_dataset != SourceDataset.CARLA:
            weights["radar_loss"] = 0.0
            weights["loss_semantic"] = 0.0
            weights["loss_depth"] = 0.0
            weights["loss_center_net_velocity"] = 0.0

        if self.LTF:
            weights["loss_center_net_velocity"] = 0.0

        if not self.use_semantic:
            weights["loss_semantic"] = 0.0

        if not self.use_depth:
            weights["loss_depth"] = 0.0

        if not self.use_bev_semantic:
            weights["loss_bev_semantic"] = 0.0

        if not self.detect_boxes:
            weights["loss_center_net_heatmap"] = 0.0
            weights["loss_center_net_wh"] = 0.0
            weights["loss_center_net_offset"] = 0.0
            weights["loss_center_net_yaw_class"] = 0.0
            weights["loss_center_net_yaw_res"] = 0.0
            weights["loss_center_net_velocity"] = 0.0

        if self.training_used_lidar_steps <= 1:
            weights["loss_center_net_velocity"] = 0.0

        if not self.radar_detection:
            weights["radar_loss"] = 0.0

        # 根据来源数据集给损失键名添加前缀，CARLA 数据集不加前缀
        prefix = f"{SOURCE_DATASET_NAME_MAP[source_dataset]}_"
        if source_dataset == SourceDataset.CARLA:
            prefix = ""
        weights = {f"{prefix}{k}": v for k, v in weights.items()}

        # 统一规划损失，不加来源数据集前缀
        weights.update(
            {
                "loss_spatio_temporal_waypoints": 1.0,
                "loss_target_speed": 1.0,
                "loss_spatial_route": 1.0,
            }
        )

        # 预训练阶段关闭所有规划损失
        if not self.use_planning_decoder:
            weights["loss_spatio_temporal_waypoints"] = 0.0
            weights["loss_spatial_route"] = 0.0
            weights["loss_target_speed"] = 0.0

        return weights

    @property
    def log_scalars_frequency(self):
        """返回训练过程中标量指标的日志记录频率（每多少步记录一次）。"""
        if not self.is_on_slurm:
            return 1
        try:
            with open(
                "scripts/slurm/configs/wandb_log_frequency_training_scalar.txt"
            ) as f:
                return int(f.readline().strip())
        except Exception as e:
            print(f"Error reading log frequency file: {e}.")
            return 1

    @property
    def log_images_frequency(self):
        """返回训练过程中图像的日志记录频率（每多少步记录一次）。"""
        if not self.is_on_slurm:
            return 1
        try:
            with open(
                "scripts/slurm/configs/wandb_log_frequency_training_images.txt"
            ) as f:
                return int(f.readline().strip())
        except Exception as e:
            print(f"Error reading log frequency file: {e}.")
            return 1000

    @property
    def slurm_job_id(self):
        """若当前运行在 SLURM 集群上，返回对应的 SLURM 作业 ID；否则返回 None。"""
        if self.is_on_slurm:
            return os.environ.get("SLURM_JOB_ID", "0")
        return None

    @property
    def log_wandb(self):
        """若为 True，则把训练指标上报到 Weights & Biases 实验追踪平台。"""
        if self.is_on_slurm:
            return True
        return False

    # --- Hardware configuration ---
    @property
    def gpu_name(self):
        """返回归一化后的 GPU 型号名称，供硬件相关配置（如混合精度、batch size）使用。"""
        try:
            name = torch.cuda.get_device_name().lower()
            if "rtx 2080 ti" in name:
                return "rtx2080ti"
            elif "gtx 1080 ti" in name:
                return "gtx1080ti"
            elif "a100" in name:
                return "a100"
            elif "l40s" in name:
                return "l40s"
            elif "a4000" in name:
                return "a4000"
            elif "rtx 6000" in name and "ada" in name:
                return "rtx6000ada"
            else:
                raise Exception(f"Unknown GPU name: {name}")
        except RuntimeError:
            return ""

    @property
    def rank(self):
        """返回当前进程在分布式训练中的全局 rank。"""
        return int(os.environ.get("RANK", "0"))

    @property
    def world_size(self):
        """返回分布式训练中参与的进程总数。"""
        return int(os.environ.get("WORLD_SIZE", "1"))

    @property
    def local_rank(self):
        """返回当前进程在本节点上的本地 rank。"""
        return int(os.environ.get("LOCAL_RANK", "0"))

    @property
    def device(self):
        """返回训练使用的 PyTorch 设备；有 GPU 时自动选择对应的 CUDA 设备，否则回退到 CPU。"""
        return torch.device(
            f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu"
        )

    @property
    def assigned_cpu_cores(self):
        """返回分配给当前任务的 CPU 核心数；SLURM 环境下读取 `SLURM_CPUS_PER_TASK`，否则默认 8 核。"""
        if "SLURM_JOB_ID" in os.environ:
            cpus_per_task = os.environ.get("SLURM_CPUS_PER_TASK")
            if cpus_per_task:
                return int(cpus_per_task)
        return 8

    @property
    def workers_per_cpu_cores(self):
        """返回每个 CPU 核心对应的 DataLoader worker 数量；CARLA 加载器较慢，混合训练时可增加 worker 以提升吞吐。"""
        if not self.mixed_data_training and not self.use_carla_data:
            return 1  # 非混合训练时使用更多 worker；CARLA 加载器速度慢。
        return 1

    def training_dict(self):
        """
        功能: 汇总训练配置类属性和实例覆盖值，生成一份可直接写入日志、checkpoint 或实验元数据的完整训练参数字典。
        
        输入:
            无。
        输出:
            返回字典，包含类定义的默认超参数以及实例级动态配置。
        """
        out = {}
        cls = self.__class__
        for k, v in cls.__dict__.items():
            if isinstance(v, property):
                try:
                    out[k] = getattr(self, k)
                except Exception:
                    pass
            else:
                if not k.startswith("__") and not callable(v):
                    out[k] = v
        for k, v in self.__dict__.items():
            if isinstance(v, property):
                try:
                    out[k] = getattr(self, k)
                except Exception:
                    pass
            else:
                if not k.startswith("__") and not callable(v):
                    out[k] = v
        return out

    def __init__(
        self, loaded_config: dict = None, raise_error_on_missing_key: bool = False
    ):
        """训练配置初始化。

        参数:
            loaded_config: 预先加载的配置字典（例如从 JSON 文件读取），用于覆盖默认超参数；传入 None 时全部使用默认值。
            raise_error_on_missing_key: 若为 True，当配置字典中存在未知字段时立即抛出 AttributeError。
        """
        super().__init__()
        self.parse(
            loaded_config=loaded_config,
            env_key="TRAINING_CONFIG",
            raise_error_on_missing_key=raise_error_on_missing_key,
        )


class TransfuserBackbone(nn.Module):
    @beartype
    def __init__(self, device: torch.device, config: TrainingConfig):
        """
        功能: 搭建 TransFuser 主干网络的图像编码器、LiDAR 编码器和模态融合模块，为多模态特征提取做准备。
        
        输入:
            device: 模型参数和中间张量应放置的计算设备。
            config: 主干网络结构配置，决定编码器类型、融合层数和特征维度。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        super().__init__()
        self.device = device
        self.config = config

        # Image branch
        self.image_encoder = timm.create_model(
            config.image_architecture, pretrained=False, features_only=True
        )
        self.avgpool_img = nn.AdaptiveAvgPool2d(
            (self.config.img_vert_anchors, self.config.img_horz_anchors)
        )
        image_start_index = 0
        if len(self.image_encoder.return_layers) > 4:
            image_start_index += 1
        self.num_image_features = self.image_encoder.feature_info.info[
            image_start_index + 3
        ]["num_chs"]

        # LiDAR branch
        if self.config.num_fusion_stages > 1:
            self.lidar_encoder = timm.create_model(
                config.lidar_architecture,
                pretrained=False,
                in_chans=2 if config.LTF else 1,
                features_only=True,
            )
            lidar_start_index = 0
            if len(self.lidar_encoder.return_layers) > 4:
                lidar_start_index += 1
            self.num_lidar_features = self.lidar_encoder.feature_info.info[
                lidar_start_index + 3
            ]["num_chs"]
            self.lidar_channel_to_img = nn.ModuleList(
                [
                    nn.Conv2d(
                        self.lidar_encoder.feature_info.info[lidar_start_index + i][
                            "num_chs"
                        ],
                        self.image_encoder.feature_info.info[image_start_index + i][
                            "num_chs"
                        ],
                        kernel_size=1,
                    )
                    for i in range(4 - config.num_fusion_stages, 4)
                ]
            )
            self.img_channel_to_lidar = nn.ModuleList(
                [
                    nn.Conv2d(
                        self.image_encoder.feature_info.info[image_start_index + i][
                            "num_chs"
                        ],
                        self.lidar_encoder.feature_info.info[lidar_start_index + i][
                            "num_chs"
                        ],
                        kernel_size=1,
                    )
                    for i in range(4 - config.num_fusion_stages, 4)
                ]
            )
        else:
            self.num_lidar_features = self.num_image_features
            self.bev_queries = nn.Parameter(
                torch.randn(
                    1,
                    self.num_lidar_features,
                    self.config.lidar_vert_anchors,
                    self.config.lidar_horz_anchors,
                )
            )
            self.lidar_channel_to_img = nn.ModuleList(
                [
                    nn.Conv2d(
                        self.num_lidar_features,
                        self.image_encoder.feature_info.info[image_start_index + 3][
                            "num_chs"
                        ],
                        kernel_size=1,
                    )
                ]
            )
            self.img_channel_to_lidar = nn.ModuleList(
                [
                    nn.Conv2d(
                        self.image_encoder.feature_info.info[image_start_index + 3][
                            "num_chs"
                        ],
                        self.num_lidar_features,
                        kernel_size=1,
                    )
                ]
            )
        self.avgpool_lidar = nn.AdaptiveAvgPool2d(
            (self.config.lidar_vert_anchors, self.config.lidar_horz_anchors)
        )

        # Fusion transformers
        self.transformers = nn.ModuleList(
            [
                GPT(
                    n_embd=self.image_encoder.feature_info.info[image_start_index + i][
                        "num_chs"
                    ],
                    config=config,
                )
                for i in range(4 - config.num_fusion_stages, 4)
            ]
        )

        # Post-fusion convs
        self.perspective_upsample_factor = (
            self.image_encoder.feature_info.info[image_start_index + 3]["reduction"]
            // self.config.perspective_downsample_factor
        )

        self.upsample = nn.Upsample(
            scale_factor=self.config.bev_upsample_factor,
            mode="bilinear",
            align_corners=False,
        )
        self.upsample2 = nn.Upsample(
            size=(
                self.config.lidar_height_pixel // self.config.bev_down_sample_factor,
                self.config.lidar_width_pixel // self.config.bev_down_sample_factor,
            ),
            mode="bilinear",
            align_corners=False,
        )
        self.up_conv5 = nn.Conv2d(
            self.config.bev_features_chanels,
            self.config.bev_features_chanels,
            (3, 3),
            padding=1,
        )
        self.up_conv4 = nn.Conv2d(
            self.config.bev_features_chanels,
            self.config.bev_features_chanels,
            (3, 3),
            padding=1,
        )
        self.c5_conv = nn.Conv2d(
            self.num_lidar_features, self.config.bev_features_chanels, (1, 1)
        )

    def top_down(self, x):
        """
        功能: 对最高层 BEV 特征做逐级卷积和上采样，把语义较强但分辨率较低的特征恢复成规划头可消费的高分辨率鸟瞰图表示。
        
        输入:
            x: 主干网络输出的低分辨率顶层特征图。
        输出:
            返回上采样后的 BEV 特征图，用于后续检测或规划分支。
        """
        p5 = F.relu(self.c5_conv(x), inplace=True)
        p4 = F.relu(self.up_conv5(self.upsample(p5)), inplace=True)
        p3 = F.relu(self.up_conv4(self.upsample2(p4)), inplace=True)
        return p3

    def forward(
        self, data: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        功能: 从输入字典中整理 RGB 与 LiDAR 张量，完成设备和精度转换后交给骨干网络做多模态特征提取。
        
        输入:
            data: 类型为 `dict[str, torch.Tensor]` 的输入参数。
        输出:
            返回类型为 `tuple[torch.Tensor, torch.Tensor]` 的处理结果。
        """
        rgb = data["rgb"].to(
            self.device, dtype=self.config.torch_float_type, non_blocking=True
        )
        if self.config.LTF:
            if self.config.num_fusion_stages > 1:
                x = torch.linspace(0, 1, self.config.lidar_width_pixel)
                y = torch.linspace(0, 1, self.config.lidar_height_pixel)
                y_grid, x_grid = torch.meshgrid(y, x, indexing="ij")

                lidar = torch.zeros(
                    (
                        rgb.shape[0],
                        2,
                        self.config.lidar_height_pixel,
                        self.config.lidar_width_pixel,
                    ),
                    device=rgb.device,
                )
                lidar[:, 0] = y_grid.unsqueeze(0)  # Top down positional encoding
                lidar[:, 1] = x_grid.unsqueeze(0)  # Left right positional encoding
            else:
                lidar = None
        else:
            lidar = data["lidar"].to(
                self.device, dtype=self.config.torch_float_type, non_blocking=True
            )
        return self._forward(rgb, lidar)

    @jt.jaxtyped(typechecker=beartype)
    def _forward(
        self,
        image: jt.Float[torch.Tensor, "B 3 img_h img_w"],
        lidar: (
            jt.Float[torch.Tensor, "B 1 bev_h bev_w"]
            | jt.Float[torch.Tensor, "B 2 bev_h bev_w"]
            | None
        ),
    ) -> tuple[
        jt.Float[torch.Tensor, "B D1 H1 W1"], jt.Float[torch.Tensor, "B D2 H2 W2"]
    ]:
        """
        使用 Transformer 对图像和 LiDAR 特征进行跨模态融合。

        参数:
            image: RGB 图像张量。
            lidar: LiDAR 伪图像（BEV 投影）张量；LTF 模式下可为 None。

        返回:
            lidar_features: 用于规划头消费的 BEV 特征图。
            image_features: 用于感知辅助任务（语义分割、深度等）的图像特征图。
        """
        image_features = normalize_imagenet(image)  # 对图像做 ImageNet 均值方差归一化
        lidar_features = lidar

        # channel-last 内存布局可在部分硬件上获得更好的访存性能
        if self.config.channel_last:
            image = image.to(memory_format=torch.channels_last)
            if lidar is not None:
                lidar = lidar.to(memory_format=torch.channels_last)

        # 为网络各层创建迭代器，方便逐 block 推进
        image_layers = iter(self.image_encoder.items())
        if self.config.num_fusion_stages > 1:
            lidar_layers = iter(self.lidar_encoder.items())

        # 某些架构的 stem 不是返回层，需先跳过
        if len(self.image_encoder.return_layers) > 4:
            image_features = self.forward_layer_block(
                image_layers, self.image_encoder.return_layers, image_features
            )
        if (
            self.config.num_fusion_stages > 1
            and len(self.lidar_encoder.return_layers) > 4
        ):
            lidar_features = self.forward_layer_block(
                lidar_layers, self.lidar_encoder.return_layers, lidar_features
            )

        # 循环遍历骨干网络的 4 个 stage
        for i in range(4):
            # 各模态分支独立前向，逐 stage 提取特征
            image_features = self.forward_layer_block(
                image_layers, self.image_encoder.return_layers, image_features
            )
            if self.config.num_fusion_stages > 1:
                lidar_features = self.forward_layer_block(
                    lidar_layers, self.lidar_encoder.return_layers, lidar_features
                )

            # 达到融合起始 stage 时执行跨模态 Transformer 融合
            if i >= 4 - self.config.num_fusion_stages:
                if self.config.num_fusion_stages == 1:
                    # LTF 模式：用可学习的 BEV query 替代 LiDAR 特征
                    lidar_features = self.bev_queries.expand(
                        image_features.shape[0], -1, -1, -1
                    )  # 扩展到当前 batch size
                image_features, lidar_features = self.fuse_features(
                    image_features,
                    lidar_features,
                    i - (4 - self.config.num_fusion_stages),
                )

        return lidar_features, image_features

    @beartype
    def forward_layer_block(
        self, layers, return_layers: dict[str, str], features: torch.Tensor
    ) -> torch.Tensor:
        """对 TIMM 骨干网络的一个 block 执行前向传播并返回该 block 的输出特征。

        每次调用只推进整个网络一个 block，通过 `return_layers` 判断何时停止迭代。

        参数:
            layers: 从当前 block 起始位置的网络层迭代器。
            return_layers: TIMM 约定的中间层返回字典，key 为层名，value 为返回键名。
            features: 当前 block 的输入特征张量。

        返回:
            经过当前 block 处理后的特征张量。
        """
        for name, module in layers:
            features = module(features)
            if name in return_layers:
                break
        return features

    def fuse_features(
        self, image_features: torch.Tensor, lidar_features: torch.Tensor, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """使用 Transformer 模块完成一次 TransFuser 跨模态特征融合。

        先对两路特征做自适应平均池化对齐空间尺寸，再经 GPT Transformer 交互，
        最后把融合增量双线性插值回原始分辨率并以残差方式叠加。

        参数:
            image_features: 图像分支当前 stage 的特征图。
            lidar_features: LiDAR 分支当前 stage 的特征图。
            layer_idx: 当前融合 Transformer 的层索引。

        返回:
            更新后的 (image_features, lidar_features) 元组，
            每一路均已加入来自另一路的跨模态上下文信息。
        """
        image_embd_layer = self.avgpool_img(image_features)
        lidar_embd_layer = self.avgpool_lidar(lidar_features)
        lidar_embd_layer = self.lidar_channel_to_img[layer_idx](lidar_embd_layer)

        image_features_layer, lidar_features_layer = self.transformers[layer_idx](
            image_embd_layer, lidar_embd_layer
        )

        lidar_features_layer = self.img_channel_to_lidar[layer_idx](
            lidar_features_layer
        )
        image_features_layer = F.interpolate(
            image_features_layer,
            size=(image_features.shape[2], image_features.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        lidar_features_layer = F.interpolate(
            lidar_features_layer,
            size=(lidar_features.shape[2], lidar_features.shape[3]),
            mode="bilinear",
            align_corners=False,
        )

        image_features = image_features + image_features_layer
        lidar_features = lidar_features + lidar_features_layer

        return image_features, lidar_features


class GPT(nn.Module):
    def __init__(self, n_embd, config):
        """
        功能: 初始化用于图像与 BEV token 融合的 GPT 模块，包括位置编码、transformer blocks 和归一化层。
        
        输入:
            n_embd: 特征或 token 的 embedding 维度。
            config: 训练配置，函数会从中读取 token 数量、dropout 和 transformer 深度等超参数。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        super().__init__()
        self.n_embd = n_embd
        self.config = config
        # 可学习的位置编码参数，覆盖图像和 LiDAR 的全部 anchor token
        self.pos_emb = nn.Parameter(
            torch.zeros(
                1,
                self.config.img_vert_anchors * self.config.img_horz_anchors
                + self.config.lidar_vert_anchors * self.config.lidar_horz_anchors,
                self.n_embd,
            )
        )
        self.drop = nn.Dropout(config.embd_pdrop)
        # 多层 Transformer block，用于图像-LiDAR 跨模态注意力交互
        self.blocks = nn.Sequential(
            *[
                Block(
                    n_embd,
                    config.n_head,
                    config.block_exp,
                    config.attn_pdrop,
                    config.resid_pdrop,
                )
                for layer in range(config.n_layer)
            ]
        )
        # 最终的层归一化，相当于 decoder head 前的归一化
        self.ln_f = nn.LayerNorm(n_embd)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """
        功能: 按 GPT 配置初始化线性层和 LayerNorm 的权重参数。
        
        输入:
            module: 需要初始化参数的神经网络子模块。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(
                mean=self.config.gpt_linear_layer_init_mean,
                std=self.config.gpt_linear_layer_init_std,
            )
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(self.config.gpt_layer_norm_init_weight)

    def forward(self, image_tensor, lidar_tensor):
        """GPT 模块的跨模态 Transformer 前向传播。

        将图像和 LiDAR 特征图展平为序列 token，拼接后加入可学习位置编码，
        通过多层 Transformer block 完成跨模态注意力交互，最后把 token 序列
        按各自原始空间分辨率还原回特征图。

        参数:
            image_tensor (tensor): 图像特征图，形状为 `(B, C, H, W)`。
            lidar_tensor (tensor): LiDAR BEV 特征图，形状为 `(B, C, H, W)`。

        返回:
            (image_tensor_out, lidar_tensor_out): 融合后的图像和 LiDAR 特征图元组。
        """
        bz = lidar_tensor.shape[0]
        lidar_h, lidar_w = lidar_tensor.shape[2:4]
        img_h, img_w = image_tensor.shape[2:4]

        # 将特征图 (B, C, H, W) 展平为序列 (B, H*W, C)
        image_tensor = (
            image_tensor.permute(0, 2, 3, 1).contiguous().view(bz, -1, self.n_embd)
        )
        lidar_tensor = (
            lidar_tensor.permute(0, 2, 3, 1).contiguous().view(bz, -1, self.n_embd)
        )

        # 拼接图像和 LiDAR token，构成联合 token 序列
        token_embeddings = torch.cat((image_tensor, lidar_tensor), dim=1)

        # 加入可学习位置编码后过 Transformer blocks 和 LayerNorm
        x = self.drop(self.pos_emb + token_embeddings)
        x = self.blocks(x)  # (B, an * T, C)，an = img_anchors + lidar_anchors
        x = self.ln_f(x)  # (B, an * T, C)，最终层归一化

        # 按 token 数拆分图像和 LiDAR 分量，并还原回空间特征图
        image_tensor_out = (
            x[:, : self.config.img_vert_anchors * self.config.img_horz_anchors, :]
            .view(bz, img_h, img_w, -1)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        lidar_tensor_out = (
            x[:, self.config.img_vert_anchors * self.config.img_horz_anchors :, :]
            .view(bz, lidar_h, lidar_w, -1)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

        return image_tensor_out, lidar_tensor_out


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_exp, attn_pdrop, resid_pdrop):
        """
        功能: 初始化 transformer block 的层归一化、自注意力和 MLP 残差分支。
        
        输入:
            n_embd: 特征或 token 的 embedding 维度。
            n_head: 多头注意力的 head 数量。
            block_exp: MLP 隐层相对 embedding 维度的扩展倍数。
            attn_pdrop: 注意力权重上的 dropout 概率。
            resid_pdrop: 残差分支上的 dropout 概率。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = SelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, block_exp * n_embd),
            nn.ReLU(True),  # changed from GELU
            nn.Linear(block_exp * n_embd, n_embd),
            nn.Dropout(resid_pdrop),
        )

    def forward(self, x):
        """
        功能: 先对输入 token 做层归一化，再依次叠加自注意力残差分支和 MLP 残差分支，完成一个 Transformer block 的特征更新。
        
        输入:
            x: 进入当前 Transformer block 的序列特征张量。
        输出:
            返回经过注意力交互和前馈网络更新后的序列特征张量。
        """
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class SelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop):
        """
        功能: 初始化多头自注意力所需的 query、key、value 投影层以及输出投影和 dropout。
        
        输入:
            n_embd: 特征或 token 的 embedding 维度。
            n_head: 多头注意力的 head 数量。
            attn_pdrop: 注意力权重上的 dropout 概率。
            resid_pdrop: 残差分支上的 dropout 概率。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        super().__init__()
        assert n_embd % n_head == 0
        # key, query, value projections for all heads
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        # regularization
        self.dropout = attn_pdrop
        self.resid_drop = nn.Dropout(resid_pdrop)
        # output projection
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    def forward(self, x):
        """
        功能: 将输入序列映射成多头 query、key、value，执行缩放点积注意力，再把各个 head 的结果拼接回原始 embedding 维度。
        
        输入:
            x: 形状为 `[batch, token, channel]` 的序列特征张量。
        输出:
            返回经过多头自注意力融合后的序列特征张量。
        """
        b, t, c = x.size()
        # 计算所有 head 的 query、key、value，并将 head 维度移至 batch 维度前方
        k = (
            self.key(x).view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        )  # (b, nh, t, hs)
        q = (
            self.query(x).view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        )  # (b, nh, t, hs)
        v = (
            self.value(x).view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        )  # (b, nh, t, hs)

        # 缩放点积注意力: (b, nh, t, hs) x (b, nh, hs, t) -> (b, nh, t, t)
        y = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0,
            is_causal=False,
        )
        # 将所有 head 的输出拼接回原始 embedding 维度
        y = (
            y.transpose(1, 2).contiguous().view(b, t, c)
        )  # (b, t, c)，拼接所有 head 输出

        # 输出投影 + dropout
        y = self.resid_drop(self.proj(y))
        return y


class PlanningDecoder(nn.Module):
    @beartype
    def __init__(
        self, input_bev_channels: int, config: TrainingConfig, device: torch.device
    ):
        """
        功能: 初始化规划解码器所需的 query、decoder 和 waypoint 解码头，用于把融合特征转换成规划轨迹。
        
        输入:
            input_bev_channels: 从 backbone 输出到规划解码器的 BEV 特征通道数。
            config: 规划解码配置，决定 decoder 层数、query 数量和 waypoint 预测形式。
            device: 规划解码器运行所在的计算设备。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        super().__init__()
        self.device = device
        self.config = config
        self.planning_context_encoder = PlanningContextEncoder(
            config=self.config,
            input_bev_channels=input_bev_channels,
            device=self.device,
        )

        num_queries = 0
        if self.config.predict_temporal_spatial_waypoints:
            num_queries += self.config.num_way_points_prediction

        self.query = nn.Parameter(
            torch.zeros(
                1,
                num_queries,
                self.config.transfuser_token_dim,
            )
        )

        self.transformer_decoder = torch.nn.TransformerDecoder(
            decoder_layer=nn.TransformerDecoderLayer(
                self.config.transfuser_token_dim,
                self.config.transfuser_num_bev_cross_attention_heads,
                activation=nn.GELU(),
                batch_first=True,
            ),
            num_layers=self.config.transfuser_num_bev_cross_attention_layers,
            norm=nn.LayerNorm(self.config.transfuser_token_dim),
        )

        # Only create decoders if needed
        if self.config.predict_temporal_spatial_waypoints:
            self.wp_decoder = nn.Linear(config.transfuser_token_dim, 2)
            if self.config.use_navsim_data:
                self.heading_decoder = nn.Linear(config.transfuser_token_dim, 1)

    @beartype
    def forward(
        self,
        bev_features: jt.Float[torch.Tensor, "bs bev_dim height_bev width_bev"],
        data: dict,
        log: dict,
    ) -> tuple[
        jt.Float[torch.Tensor, "B n_waypoints 2"],
        jt.Float[torch.Tensor, "B n_waypoints"] | None,
    ]:
        """规划解码器前向传播。

        先把 BEV 特征编码成上下文 token，再用可学习的 waypoint query
        经过多层 Transformer decoder 与之交叉注意力，最后用线性头解码出
        累积 waypoint 坐标（和可选的偏航角）。

        参数:
            bev_features: 骨干网络输出的 BEV 特征图，形状 `(bs, bev_dim, H, W)`。
            data: 含速度、指令等辅助输入的字典。
            log: 用于记录中间变量的字典。

        返回:
            waypoints: 时空轨迹预测张量，形状 `(B, n_waypoints, 2)`。
            headings: 偏航角预测张量 `(B, n_waypoints)`，仅在 NavSim 数据模式下非 None。
        """
        self.kv = context_tokens = self.planning_context_encoder(
            bev_features=bev_features, data=data
        )

        bs = context_tokens.shape[0]

        # 将可学习 query 与上下文 token 做多层交叉注意力
        queries = self.transformer_decoder(self.query.repeat(bs, 1, 1), context_tokens)

        # 根据预测任务类型灵活拆分 query 输出
        query_idx = 0
        waypoints = None
        headings = None

        if self.config.predict_temporal_spatial_waypoints:
            waypoints_queries = queries[
                :, query_idx : query_idx + self.config.num_way_points_prediction
            ]
            # 对 waypoint 偏移做累积求和，得到绝对坐标
            waypoints = torch.cumsum(self.wp_decoder(waypoints_queries), 1)
            if self.config.use_navsim_data:
                # 对航向偏移做累积求和，得到绝对偏航角
                headings = torch.cumsum(self.heading_decoder(waypoints_queries), 1)
            query_idx += self.config.num_way_points_prediction

        return (waypoints, headings.squeeze(-1) if headings is not None else None)


class PlanningContextEncoder(nn.Module):
    @beartype
    def __init__(
        self, config: TrainingConfig, input_bev_channels: int, device: torch.device
    ):
        """
        功能: 初始化规划上下文编码器，把 route、速度和指令等状态编码成 decoder 可消费的上下文 token。
        
        输入:
            config: 规划上下文配置，包含 route、指令和状态特征的编码方式。
            input_bev_channels: 与 BEV 特征对齐时使用的输入通道数，决定上下文编码层的投影维度。
            device: 上下文编码器运行所在的计算设备。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        super().__init__()
        self.device = device
        self.config: TrainingConfig = config

        self.num_status_tokens = 0

        if self.config.use_velocity:
            self.num_status_tokens += 1
            self.velocity_encoder = nn.Sequential(
                nn.Linear(1, self.config.transfuser_token_dim),
            )

        if self.config.use_acceleration:
            self.num_status_tokens += 1
            self.acceleration_encoder = nn.Sequential(
                nn.Linear(1, self.config.transfuser_token_dim),
            )

        if self.config.use_discrete_command:
            self.num_status_tokens += 1
            self.command_encoder = nn.Sequential(
                nn.Linear(
                    self.config.discrete_command_dim, self.config.transfuser_token_dim
                )
            )

        self.cosine_pos_embeding = PositionEmbeddingSine(
            config, self.config.transfuser_token_dim // 2, normalize=True
        )
        self.status_pos_embedding = nn.Parameter(
            torch.zeros(1, self.num_status_tokens, self.config.transfuser_token_dim)
        )

        self.dimension_adapter = nn.Conv2d(
            input_bev_channels, self.config.transfuser_token_dim, kernel_size=1
        )
        self.reset_parameters()

        self.target_points_normalization_constants = torch.tensor(
            self.config.target_points_normalization_constants,
            device=self.device,
            dtype=self.config.torch_float_type,
        )

    def reset_parameters(self):
        """
        功能: 依次调用 `nn.init.uniform_` 等步骤完成 `reset_parameters` 所负责的处理，并通过状态更新或副作用传递结果。
        
        输入:
            无。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        nn.init.uniform_(self.status_pos_embedding)

    @beartype
    def forward(
        self,
        bev_features: jt.Float[torch.Tensor, "B C H W"],
        data: dict,
    ) -> jt.Float[torch.Tensor, "B N D"]:
        """规划上下文编码器前向传播。

        把速度、加速度、指令等状态信息编码为 token 序列，并与
        经过维度适配的 BEV 特征 token 拼接，最后叠加位置编码，
        输出供规划 Transformer decoder 使用的上下文 token。

        参数:
            bev_features: 骨干网络输出的原始 BEV 特征图，形状 `(B, C, H, W)`。
            data: 含 `speed`、`acceleration`、`command` 等辅助输入的字典。

        返回:
            context_tokens: 规划 Transformer decoder 消费的上下文 token 序列，
                形状 `(B, N, D)`，N = H*W + num_status_tokens。
        """
        # 从数据字典中提取各状态量
        if self.config.use_velocity:
            velocity = (
                data["speed"]
                .reshape(-1, 1)
                .to(self.device, dtype=self.config.torch_float_type)
            )
        if self.config.use_discrete_command:
            command = data["command"].to(
                self.device, dtype=self.config.torch_float_type
            )

        status_tokens = []

        # 对速度做归一化编码，生成速度状态 token
        if self.config.use_velocity:
            velocity_token = self.velocity_encoder(
                velocity / self.config.max_speed
            ).reshape(
                -1, 1, self.config.transfuser_token_dim
            )  # (bs, 1, transfuser_token_dim)
            status_tokens.append(velocity_token)

        # 对加速度做归一化编码，生成加速度状态 token
        if self.config.use_acceleration:
            acceleration = (
                data["acceleration"]
                .reshape(-1, 1)
                .to(self.device, dtype=self.config.torch_float_type)
            )
            acceleration_token = self.acceleration_encoder(
                acceleration / self.config.max_acceleration
            ).reshape(
                -1, 1, self.config.transfuser_token_dim
            )  # (bs, 1, transfuser_token_dim)
            status_tokens.append(acceleration_token)

        # 对离散驾驶指令编码，生成指令状态 token
        if self.config.use_discrete_command:
            command_token = self.command_encoder(command).reshape(
                -1, 1, self.config.transfuser_token_dim
            )  # (bs, 1, transfuser_token_dim)
            status_tokens.append(command_token)

        # 若有状态 token，则拼接成一个 batch 维度的序列
        has_statuses = False
        if len(status_tokens) > 0:
            status_tokens = torch.cat(
                status_tokens, dim=1
            )  # (bs, num_status_tokens, transfuser_token_dim)
            has_statuses = True

        # 用 1x1 卷积将 BEV 特征的通道数适配到 token 维度
        context_tokens = self.dimension_adapter(
            bev_features
        )  # (bs, transfuser_token_dim, height, width)

        # 拼接 BEV 位置编码与状态 token
        if has_statuses:
            context_tokens = context_tokens + self.cosine_pos_embeding(
                context_tokens
            )  # (bs, transfuser_token_dim, height, width)
            context_tokens = torch.flatten(
                context_tokens, start_dim=2
            )  # (bs, transfuser_token_dim, height * width)
            context_tokens = torch.permute(
                context_tokens, (0, 2, 1)
            )  # (bs, height * width, transfuser_token_dim)

            status_tokens = (
                status_tokens + self.status_pos_embedding
            )  # (bs, num_status_tokens, transfuser_token_dim)
            context_tokens = torch.cat(
                [context_tokens, status_tokens], dim=1
            )  # (bs, height * width + num_status_tokens, transfuser_token_dim)

        return context_tokens


class PositionEmbeddingSine(nn.Module):
    def __init__(
        self,
        config: TrainingConfig,
        num_pos_feats=64,
        temperature=10000,
        normalize=False,
        scale=None,
    ):
        """
        功能: 配置正弦位置编码的维度、温度和归一化方式，供特征图位置编码复用。
        
        输入:
            config: 位置编码相关的训练配置，可为默认参数提供统一来源。
            num_pos_feats: 每个空间维度分配的位置编码特征数。
            temperature: 控制正弦位置编码频率分布的温度系数。
            normalize: 是否先把坐标归一化后再生成位置编码。
            scale: 归一化后坐标映射到正弦空间时使用的缩放因子。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        super().__init__()
        self.config = config
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, tensor: torch.Tensor):
        """
        功能: 根据输入特征图的空间尺寸生成二维正弦位置编码，并按 `[batch, channel, height, width]` 形式返回给 Transformer 或检测头叠加使用。
        
        输入:
            tensor: 需要生成位置编码的特征图张量，函数会读取其批次维度和空间宽高信息。
        输出:
            返回与输入空间分辨率对齐的位置编码张量。
        """
        x = tensor
        bs, _, h, w = x.shape
        not_mask = torch.ones((bs, h, w), device=x.device)
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (
            2 * (torch.div(dim_t, 2, rounding_mode="floor")) / self.num_pos_feats
        )

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack(
            (pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos_y = torch.stack(
            (pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos.to(self.config.torch_float_type).contiguous()


@jt.jaxtyped(typechecker=beartype)
@dataclass
class Prediction:
    """模型的原始输出预测结果。"""

    # 规划预测：未来 waypoint 坐标与偏航角
    pred_future_waypoints: jt.Float[torch.Tensor, "bs n_waypoints 2"] | None
    pred_headings: jt.Float[torch.Tensor, "bs n_waypoints"] | None


class Model(nn.Module):
    @beartype
    def __init__(
        self,
        device: torch.device,
        config: TrainingConfig,
    ):
        """
        功能: 组装完整 TransFuser 模型，包括 backbone、planning decoder 和日志配置，并绑定运行设备。
        
        输入:
            device: 整个模型前向推理和参数存放所使用的计算设备。
            config: 顶层模型配置，控制 backbone、规划头和训练期行为开关。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        super().__init__()
        self.device = device
        self.config = config
        self.log = {}

        self.backbone = TransfuserBackbone(self.device, self.config)

        self.planning_decoder = PlanningDecoder(
            input_bev_channels=self.backbone.num_lidar_features,
            config=self.config,
            device=self.device,
        ).to(self.device)

    @beartype
    def forward(self, data: dict[str, typing.Any]) -> Prediction:
        """
        功能: 串起主模型的骨干特征提取、上下文编码与解码头计算，并输出规划预测结果。
        
        输入:
            data: 类型为 `dict[str, typing.Any]` 的输入参数。
        输出:
            返回类型为 `Prediction` 的处理结果。
        """
        self.log = {}
        pred_future_waypoints = pred_headings = None

        bev_features, image_features = self.backbone(data)

        # Planning heads
        if self.config.use_planning_decoder:
            (pred_future_waypoints, pred_headings) = self.planning_decoder(
                bev_features, data, log=self.log
            )

        # Collect predictions
        return Prediction(
            # Planning prediction
            pred_future_waypoints=pred_future_waypoints,
            pred_headings=pred_headings,
        )


def load_tf(model_path: str, device: torch.device):
    """
    功能: 从模型权重所在目录读取 `config.json` 重建训练配置，再加载指定 checkpoint，得到可直接用于推理的 Transfuser 模型实例。
    
    输入:
        model_path: 模型权重文件路径，用于定位 checkpoint 和同目录下的配置文件。
        device: 模型加载后的目标计算设备，例如 CPU 或 CUDA 设备。
    输出:
        返回已加载权重、已切换到 `eval` 模式的模型对象。
    """
    base_dir = os.path.dirname(model_path)
    with open(os.path.join(base_dir, "config.json")) as f:
        loaded_config = json.load(f)
    config_training = TrainingConfig(loaded_config)
    # Load model
    model = Model(device=device, config=config_training)
    model.load_state_dict(torch.load(model_path), strict=False)
    model.to(device)
    model.eval()
    return model


class NavsimData(torch.utils.data.Dataset):
    """NavSim 数据集加载器，用于读取预处理后的特征和目标文件。"""

    def __init__(self, root, config: TrainingConfig):
        """
        功能: 扫描数据根目录下的特征和目标文件，构建 Navsim 数据集索引供训练或推理读取。
        
        输入:
            root: Navsim 预处理数据根目录，函数会在其下递归查找特征和目标压缩文件。
            config: 数据集读取配置，决定样本拼接、增强和目标组织方式。
        输出:
            无显式返回值，结果通过状态更新、副作用或日志体现。
        """
        self.root = root
        self.config = config

        self.feature = glob.glob(
            os.path.join(self.root, "**/transfuser_feature.gz"), recursive=True
        )
        self.target = glob.glob(
            os.path.join(self.root, "**/transfuser_target.gz"), recursive=True
        )

        self.size = len(self.feature)

    def __len__(self):
        """
        功能: 返回当前数据集中可用样本数，对应扫描到的特征文件数量。
        
        输入:
            无。
        输出:
            返回样本数量，等于初始化阶段统计到的特征文件个数。
        """
        return self.size

    def __getitem__(self, index):
        # Initialize cache or cache dummy
        """
        功能: 按样本索引读取压缩特征与目标文件，并整理成训练或推理可直接使用的数据项。
        
        输入:
            index: 需要访问的数据集样本索引。
        输出:
            返回当前索引对应的数据样本字典。
        """
        feature_path = self.feature[index]
        with gzip.open(feature_path, "rb") as f:
            feature = pickle.load(f)

        rgb = cv2.imdecode(
            np.frombuffer(feature["camera_feature"], np.uint8), cv2.IMREAD_COLOR
        )
        rgb = np.transpose(rgb, (2, 0, 1))  # HWC to CHW

        data = {
            "rgb": rgb,
            "command": feature["status_feature"][:4],
            "speed": np.linalg.norm(feature["status_feature"][4:6]),
            "acceleration": np.linalg.norm(feature["status_feature"][6:8]),
        }
        return data
