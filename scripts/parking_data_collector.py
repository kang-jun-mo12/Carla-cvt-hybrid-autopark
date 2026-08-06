#!/usr/bin/env python3
"""
CARLA 자율주차 데이터 수집 스크립트
- 직접 조종하며 4방향 카메라 영상 + 제어값 저장
- 저장 경로: ~/carla/collected_data_4cam/YYYYMMDD_HHMMSS/
"""

import carla
import pygame
import numpy as np
import cv2
import os
import csv
import json
import math
import random
import subprocess
import datetime
import shutil
import sys
import time
import queue
import threading
import concurrent.futures
from multiprocessing.connection import Client

from camera_color_display import (
    legacy_camera_frame_to_display_bgr,
    legacy_camera_frame_to_display_rgb,
    legacy_camera_frame_to_standard_bgr,
)
from carla_weather_control import (
    available_cvt_collection_weather_presets,
    available_weather_presets,
    matching_weather_preset_index,
    step_weather,
    weather_metadata,
)

# ── 설정 ──────────────────────────────────────────────
IMG_WIDTH      = 400
IMG_HEIGHT     = 300
FPS            = 20
def default_data_root():
    if os.name == "nt":
        return r"C:\CARLA_DATA"
    for candidate in ("/root/CARLA_DATA", "/mnt/c/CARLA_DATA"):
        if os.path.isdir(candidate):
            return candidate
    return os.path.expanduser("~/CARLA_DATA")


DATA_ROOT = os.environ.get("CARLA_DATA_ROOT", default_data_root())
SIDE_SAVE_DIRS = {
    "L": os.path.join(DATA_ROOT, "collected_data_4cam_L"),
    "R": os.path.join(DATA_ROOT, "collected_data_4cam_R"),
}
MANUAL_CVT_SAMPLE_ROOT = os.path.join(DATA_ROOT, "manual_cvt_samples")
DEFAULT_SAVE_SIDE = os.environ.get("CARLA_DATA_SIDE", "L").upper()
if DEFAULT_SAVE_SIDE not in SIDE_SAVE_DIRS:
    DEFAULT_SAVE_SIDE = "L"
SAVE_DIR = SIDE_SAVE_DIRS[DEFAULT_SAVE_SIDE]
VEHICLE_FILTER = "vehicle.tesla.model3"
# Kept only for compatibility with old metadata/readers. R recording is now
# continuous and is never accepted/rejected by a frame-count range.
MIN_SESSION_FRAMES = 100
MAX_SESSION_FRAMES = 250

# 주차장 환경 구성: 목표칸만 비우고 주변 주차칸에 정적 차량 배치
FILL_PARKING_SPOTS = True
PARKING_GOAL_X = 9.81
PARKING_GOAL_Y = -32.71
PARKING_GOAL_YAW = 0.0
PARKED_SLOT_SPACING_M = 2.55
# 목표칸 기준 인접 주차칸 중심이 이어지는 맵 좌표 방향.
# Town05 탑다운 화면 기준 칸들은 좌우로 이어지고, CARLA 좌표계에서는 Y축 방향이다.
PARKED_SLOT_AXIS_YAW = 90.0
# 위쪽 줄: 기본 맵에 이미 있는 양끝 차량 칸과 목표칸(offset=0)은 제외한다.
PARKED_SLOT_OFFSETS = (-3, -2, -1, 1, 2, 3)
# 아래쪽 줄: 기본 맵의 빨간 차량 칸(offset=3)은 제외하고 빈칸만 채운다.
PARKED_BACK_ROW_OFFSETS = (-5, -4, -3, -2, -1, 0, 1, 2, 4)
PARKED_BACK_ROW_OFFSET_M = -5.55
PARKED_SLOT_OUTWARD_NUDGE_M = 0.0
PARKED_RIGHT_SIDE_NUDGE_M = 0.25
PARKED_BACK_ROW_LEFT_RIGHT_NUDGE_M = PARKED_SLOT_SPACING_M
PARKED_BACK_ROW_LEFT_EXTRA_GAP_M = 0.18
PARKED_Z = 0.3
FORCE_FAILED_PARKED_SPAWN = False
PARKING_LOT_CORNERS_WORLD = (
    (-36.93, -49.29),
    (17.96, -48.57),
    (17.39, -12.30),
    (-36.48, -11.23),
)
LABEL_SLOT_OFFSETS = tuple(range(-5, 7))
LABEL_SLOT_OFFSETS_NO_LEFT_EDGE = tuple(range(-4, 7))
PARKING_LOT_ROW_SPECS = (
    # These rows cover the full Town05 parking block used by this collector.
    # row_forward_offset is measured from PARKING_GOAL_X along PARKING_GOAL_YAW.
    # Only these actual white-line stall rows are considered valid slots.
    ("lot0_front", 0.0, PARKING_GOAL_YAW, LABEL_SLOT_OFFSETS),
    ("lot0_back", PARKED_BACK_ROW_OFFSET_M, PARKING_GOAL_YAW + 180.0, LABEL_SLOT_OFFSETS),
    ("lot1_front", -17.05, PARKING_GOAL_YAW, LABEL_SLOT_OFFSETS),
    ("lot1_back", -22.60, PARKING_GOAL_YAW + 180.0, LABEL_SLOT_OFFSETS),
    ("lot2_front", -34.10, PARKING_GOAL_YAW, LABEL_SLOT_OFFSETS_NO_LEFT_EDGE),
    ("lot2_back", -39.65, PARKING_GOAL_YAW + 180.0, LABEL_SLOT_OFFSETS),
)
USE_MANUAL_PARKING_ROWS = True
MANUAL_PARKING_SLOT_COUNT = 10
MANUAL_PARKING_ROWS = (
    {
        "row_id": "lot0_front",
        "first_center": (9.916, -44.181),
        "last_center": (9.923, -18.699),
        "count": MANUAL_PARKING_SLOT_COUNT,
        "depth_sign": 1.0,
    },
    {
        "row_id": "lot0_back",
        "first_center": (3.906, -44.111),
        "last_center": (3.649, -18.698),
        "count": MANUAL_PARKING_SLOT_COUNT,
        "depth_sign": -1.0,
    },
    {
        "row_id": "lot1_front",
        "first_center": (-6.820, -44.092),
        "last_center": (-6.718, -18.614),
        "count": MANUAL_PARKING_SLOT_COUNT,
        "depth_sign": 1.0,
    },
    {
        "row_id": "lot1_back",
        "first_center": (-13.036, -43.938),
        "last_center": (-13.139, -18.563),
        "count": MANUAL_PARKING_SLOT_COUNT,
        "depth_sign": -1.0,
    },
    {
        "row_id": "lot2_front",
        "first_center": (-22.805, -44.029),
        "last_center": (-22.857, -18.587),
        "count": MANUAL_PARKING_SLOT_COUNT,
        "depth_sign": 1.0,
    },
    {
        "row_id": "lot2_back",
        "first_center": (-29.230, -44.029),
        "last_center": (-29.282, -18.690),
        "count": MANUAL_PARKING_SLOT_COUNT,
        "depth_sign": -1.0,
    },
)
PARKED_VEHICLE_FILTERS = (
    "vehicle.audi.tt",
    "vehicle.citroen.c3",
    "vehicle.mini.cooper_s",
    "vehicle.nissan.micra",
    "vehicle.toyota.prius",
    "vehicle.tesla.model3",
)

# 고정 스폰 위치
SPAWN_X   =  15.41
SPAWN_Y   = -13.81
SPAWN_Z   =  0.3
SPAWN_YAW = -90.0   # 차량 앞부분이 왼쪽을 향하도록 90도 회전

# 속도 제한
MAX_FWD_KMH   = 12.0    # 전진 최대 속도
MAX_REV_KMH   = 10.0    # 후진 최대 속도

# 4방향 카메라 설정
AVM_WIDTH  = 400
AVM_HEIGHT = 300
AVM_FOV    = "100"

# 카메라 위치 (차량 기준): (location, rotation)
AVM_CONFIGS = {
    "front": (carla.Location(x=2.3,  y=0.0,  z=0.8), carla.Rotation(pitch=-20, yaw=0,   roll=0)),
    "rear":  (carla.Location(x=-2.3, y=0.0,  z=0.8), carla.Rotation(pitch=-20, yaw=180, roll=0)),
    "left":  (carla.Location(x=0.0,  y=-1.0, z=0.8), carla.Rotation(pitch=-20, yaw=-90, roll=0)),
    "right": (carla.Location(x=0.0,  y=1.0,  z=0.8), carla.Rotation(pitch=-20, yaw=90,  roll=0)),
}
TOPDOWN_WINDOW_NAME = "CARLA Data Collector Topdown"
TOPDOWN_SIZE = 768
TOPDOWN_HEIGHT = 28.0
TOPDOWN_FOV = "70"
TOPDOWN_OVERLAY_ENABLED = False
TOPDOWN_CLICK_GROUND_Z = 0.0
TOPDOWN_CLICK_STATE = {
    "callback_set": False,
    "camera_transform": None,
    "width": TOPDOWN_SIZE,
    "height": TOPDOWN_SIZE,
    "ground_z": TOPDOWN_CLICK_GROUND_Z,
    "flip_vertical": False,
    "flip_horizontal": False,
    "last_click": None,
}
TOPDOWN_VIEW_STATE = {
    "flip_vertical": False,
    "flip_horizontal": False,
}
AUTO_COLLECTION_TARGET = int(os.environ.get("CARLA_AUTO_COLLECTION_TARGET", "5000"))
# In synchronous mode the first tick after teleport/spawn already contains the
# new ego/pedestrian poses.  Keeping this at zero permits one saved sample per
# simulator tick instead of spending extra ticks on a static scene.
AUTO_COLLECTION_SETTLE_TICKS = 0
AUTO_COLLECTION_MAX_TRIES = 600
AUTO_COLLECTION_VEHICLE_CLEARANCE_M = 0.25
AUTO_COLLECTION_SLOT_CLEARANCE_M = 0.05
AUTO_COLLECTION_ALLOW_SLOT_OVERLAP = True
AUTO_COLLECTION_Z = SPAWN_Z
AUTO_COLLECTION_SLOT_POSE_PROB = 0.0
AUTO_COLLECTION_FORWARD_SEQUENCE_PROB = 0.0
AUTO_COLLECTION_RANDOM_FALLBACK = True
AUTO_COLLECTION_SLOT_CENTER_JITTER_M = 0.22
AUTO_COLLECTION_SLOT_LATERAL_JITTER_M = 0.18
AUTO_COLLECTION_SLOT_YAW_JITTER_DEG = 6.0
AUTO_COLLECTION_FORWARD_PATH_DISTANCES_M = (0.0, 0.45, 0.9, 1.35, 1.8, 2.35, 2.9)
AUTO_COLLECTION_FORWARD_DISTANCE_JITTER_M = 0.08
AUTO_COLLECTION_FORWARD_TURN_LATERAL_M = 0.85
AUTO_COLLECTION_FORWARD_TURN_YAW_DEG = 16.0
AUTO_COLLECTION_FORWARD_MIN_SEQUENCE_LEN = 4
AUTO_COLLECTION_SLOT_TRIES_PER_SLOT = 8
AUTO_COLLECTION_FAST_MODE = True
AUTO_COLLECTION_PEDESTRIANS = True
AUTO_PEDESTRIAN_MIN_COUNT = int(os.environ.get("CARLA_AUTO_PEDESTRIAN_MIN_COUNT", "1"))
AUTO_PEDESTRIAN_MAX_COUNT = int(os.environ.get("CARLA_AUTO_PEDESTRIAN_MAX_COUNT", "6"))
AUTO_PEDESTRIAN_MIN_RADIUS_M = 2.0
AUTO_PEDESTRIAN_MAX_RADIUS_M = 9.0
AUTO_PEDESTRIAN_VEHICLE_CLEARANCE_M = 0.55
AUTO_PEDESTRIAN_EGO_CLEARANCE_M = 1.25
AUTO_PEDESTRIAN_PAIR_CLEARANCE_M = 0.75
# Use one physical footprint for every pedestrian instead of allowing the
# blueprint-specific CARLA bounding boxes to change the semantic target size.
# 0.32 m^2 represents an average standing-person ground footprint.  The
# corresponding circle radius is about 0.319 m.
CVT_PEDESTRIAN_AVERAGE_FOOTPRINT_AREA_M2 = 0.32
CVT_PEDESTRIAN_FOOTPRINT_RADIUS_M = math.sqrt(
    CVT_PEDESTRIAN_AVERAGE_FOOTPRINT_AREA_M2 / math.pi
)
CVT_PEDESTRIAN_CIRCLE_VERTICES = 32
AUTO_PEDESTRIAN_FOOTPRINT_RADIUS_M = CVT_PEDESTRIAN_FOOTPRINT_RADIUS_M
AUTO_PEDESTRIAN_MAX_PLACEMENT_TRIES = 100
AUTO_PEDESTRIAN_SPAWN_Z_OFFSET_M = 0.35
AUTO_PEDESTRIAN_GROUND_RAYCAST = (
    os.environ.get("CARLA_AUTO_PEDESTRIAN_GROUND_RAYCAST", "0")
    .strip()
    .lower()
    not in ("0", "false", "no", "off", "")
)
AUTO_TOPDOWN_SENSOR_TICK_S = 0.20
AUTO_COLLECTION_UI_EVERY = max(
    1,
    int(os.environ.get("CARLA_AUTO_COLLECTION_UI_EVERY", "10")),
)
AUTO_FAST_PNG_COMPRESSION = max(
    0,
    min(
        9,
        int(os.environ.get("CARLA_AUTO_PNG_COMPRESSION", "0")),
    ),
)
AUTO_CAMERA_WRITE_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=len(AVM_CONFIGS)
)

# Pedestrian-capable CVT target schema.  Two anchors let a person and a
# parking/vehicle object share the same 1.25 m detection cell.
CVT_LABEL_CLASSES = ("parking", "vehicle", "pedestrian")
CVT_LABEL_NUM_ANCHORS = 2
# ──────────────────────────────────────────────────────

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
LIDAR_CONFIG_PATH = os.environ.get(
    "CARLA_LIDAR_CONFIG",
    os.path.join(ROOT_DIR, "config", "lidar_collection.json"),
)


def env_flag(name, default):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() not in ("0", "false", "no", "off", "")


CVT_CAMERA_NAMES = ("front", "rear", "left", "right")
CVT_RECORD_DEFAULT_CHECKPOINT = os.path.join(
    ROOT_DIR,
    "checkpoints",
    "caa_grid_cvt_parking_v2l_resnet_polygiou_newdata_ext4_ubuntu",
    "best.pt",
)
CVT_RECORD_AUTHKEY = os.environ.get("CARLA_CVT_RECORD_AUTHKEY", "caa-grid-cvt")
CVT_RECORD_HOST = os.environ.get("CARLA_CVT_RECORD_HOST", "127.0.0.1")
CVT_RECORD_PORT = int(os.environ.get("CARLA_CVT_RECORD_PORT", "47674"))
CVT_RECORD_DEVICE = os.environ.get("CARLA_CVT_RECORD_DEVICE", "auto")
CVT_RECORD_CHECKPOINT = os.environ.get("CARLA_CVT_RECORD_CHECKPOINT", CVT_RECORD_DEFAULT_CHECKPOINT)
CVT_RECORD_INFER_EVERY = max(1, int(os.environ.get("CARLA_CVT_RECORD_INFER_EVERY", "1")))
CVT_RECORD_SNAPSHOT_EVERY = max(1, int(os.environ.get("CARLA_CVT_RECORD_SNAPSHOT_EVERY", "5")))
CVT_RECORD_CONNECT_TIMEOUT_S = float(os.environ.get("CARLA_CVT_RECORD_CONNECT_TIMEOUT_S", "120"))
CVT_RECORD_QUEUE_SIZE = max(1, int(os.environ.get("CARLA_CVT_RECORD_QUEUE_SIZE", "512")))
CVT_RECORD_ASYNC_STOP_TIMEOUT_S = float(os.environ.get("CARLA_CVT_RECORD_ASYNC_STOP_TIMEOUT_S", "180"))
RECORD_CAMERA_IMAGE_FORMAT = os.environ.get("CARLA_RECORD_CAMERA_IMAGE_FORMAT", "png").strip().lower()
RECORD_CAMERA_JPEG_QUALITY = int(os.environ.get("CARLA_RECORD_CAMERA_JPEG_QUALITY", "90"))
CVT_RECORD_SAVE_SEG_PNG = env_flag("CARLA_CVT_RECORD_SAVE_SEG_PNG", False)
CVT_RECORD_SAVE_SNAPSHOT_PNG = env_flag("CARLA_CVT_RECORD_SAVE_SNAPSHOT_PNG", False)
CVT_WEATHER_SETTLE_TICKS = max(
    0,
    int(os.environ.get("CARLA_CVT_WEATHER_SETTLE_TICKS", "10")),
)

# O-key collection rerolls the parked-car scene before every saved sample.
# Keeping the bounds below 100% guarantees that the lot still contains useful
# free-space/parking-slot supervision even in the densest layouts.
AUTO_RANDOM_PARKED_VEHICLES = env_flag("CARLA_AUTO_RANDOM_PARKED_VEHICLES", True)
AUTO_PARKED_MIN_OCCUPANCY = max(
    0.0,
    min(0.95, float(os.environ.get("CARLA_AUTO_PARKED_MIN_OCCUPANCY", "0.25"))),
)
AUTO_PARKED_MAX_OCCUPANCY = max(
    AUTO_PARKED_MIN_OCCUPANCY,
    min(0.95, float(os.environ.get("CARLA_AUTO_PARKED_MAX_OCCUPANCY", "0.70"))),
)
AUTO_PARKED_LONGITUDINAL_JITTER_M = max(
    0.0,
    float(os.environ.get("CARLA_AUTO_PARKED_LONGITUDINAL_JITTER_M", "0.18")),
)
AUTO_PARKED_LATERAL_JITTER_M = max(
    0.0,
    float(os.environ.get("CARLA_AUTO_PARKED_LATERAL_JITTER_M", "0.12")),
)
AUTO_PARKED_YAW_JITTER_DEG = max(
    0.0,
    float(os.environ.get("CARLA_AUTO_PARKED_YAW_JITTER_DEG", "4.0")),
)
AUTO_PARKED_REVERSE_PROBABILITY = max(
    0.0,
    min(1.0, float(os.environ.get("CARLA_AUTO_PARKED_REVERSE_PROBABILITY", "0.50"))),
)


def default_cvt_record_worker_python():
    for rel in (
        os.path.join(".venv-train311", "Scripts", "python.exe"),
        os.path.join(".venv", "Scripts", "python.exe"),
    ):
        path = os.path.join(ROOT_DIR, rel)
        if os.path.exists(path):
            return path
    return sys.executable


CVT_RECORD_INFERENCE_ENABLED = env_flag("CARLA_CVT_RECORD_INFERENCE", False)
CVT_RECORD_WORKER_PYTHON = os.environ.get(
    "CARLA_CVT_RECORD_WORKER_PYTHON",
    default_cvt_record_worker_python(),
)


DEFAULT_LIDAR_CONFIG = {
    "lidar_enabled": True,
    "rgb": {
        "avm_width": 400,
        "avm_height": 300,
        "avm_fov": 100,
        "png_compression": 1,
    },
    "simulation": {
        "synchronous_mode": True,
        "fixed_delta_seconds": 1.0 / float(FPS),
        "sensor_wait_timeout_s": 1.0,
    },
    "lidar_blueprint": "sensor.lidar.ray_cast",
    "lidar_transform": {
        "x": 0.0,
        "y": 0.0,
        "z": 1.35,
        "pitch": 0.0,
        "yaw": 0.0,
        "roll": 0.0,
    },
    "lidar_channels": 128,
    "lidar_range": 36.0,
    "lidar_points_per_second": 1280000,
    "lidar_rotation_frequency": float(FPS),
    "lidar_upper_fov": 8.0,
    "lidar_lower_fov": -50.0,
    "lidar_horizontal_fov": 360.0,
    "lidar_sensor_tick": 1.0 / float(FPS),
    "lidar_noise_stddev": 0.0,
    "lidar_dropoff": {
        "dropoff_general_rate": 0.0,
        "dropoff_intensity_limit": 1.0,
        "dropoff_zero_intensity": 0.0,
    },
    "lidar_save_raw": True,
    "lidar_save_bev": False,
    "lidar_save_sparse_depth": False,
    "bev_bounds": {
        "x_min": -10.0,
        "x_max": 10.0,
        "y_min": -10.0,
        "y_max": 10.0,
        "z_min": -1.0,
        "z_max": 3.0,
    },
    "bev_resolution": 0.1,
    "bev_channels": [
        "occupancy",
        "safety_occupancy",
        "point_density",
        "max_height",
        "distance_transform",
    ],
    "safety_margin": 0.3,
    "ground_filter": {
        "enabled": True,
        "min_obstacle_z": 0.05,
        "max_obstacle_z": 2.5,
    },
    "ego_filter": {
        "enabled": True,
        "x_min": -2.8,
        "x_max": 2.8,
        "y_min": -1.2,
        "y_max": 1.2,
        "z_min": -0.5,
        "z_max": 1.8,
    },
    "density_norm_points": 24,
    "distance_transform_max_m": 8.0,
    "target_slot": {
        "length": 5.0,
        "width": PARKED_SLOT_SPACING_M,
    },
    "sparse_depth": {
        "image_width": 256,
        "image_height": 256,
        "min_depth_m": 0.5,
        "max_depth_m": 12.5,
        "num_bins": 48,
    },
    "debug": {
        "save_bev_png": False,
        "save_projection_overlay": False,
        "save_label_bev": True,
        "save_label_projection": True,
        "save_label_json": True,
        "det_grid": [16, 16],
        "save_every_n_frames": 10,
    },
}


def deep_update(base, update):
    result = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def load_lidar_config():
    cfg = dict(DEFAULT_LIDAR_CONFIG)
    if os.path.exists(LIDAR_CONFIG_PATH):
        with open(LIDAR_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = deep_update(cfg, json.load(f))
    else:
        print(f"[LiDAR] config not found, using defaults: {LIDAR_CONFIG_PATH}")
    return cfg


LIDAR_CONFIG = load_lidar_config()
RGB_CONFIG = LIDAR_CONFIG.get("rgb", {})
AVM_WIDTH = int(RGB_CONFIG.get("avm_width", AVM_WIDTH))
AVM_HEIGHT = int(RGB_CONFIG.get("avm_height", AVM_HEIGHT))
AVM_FOV = str(RGB_CONFIG.get("avm_fov", AVM_FOV))
IMG_WIDTH = AVM_WIDTH
IMG_HEIGHT = AVM_HEIGHT
PNG_COMPRESSION = int(RGB_CONFIG.get("png_compression", 1))
LIDAR_CHANNELS = int(LIDAR_CONFIG["lidar_channels"])
LIDAR_RANGE = float(LIDAR_CONFIG["lidar_range"])
LIDAR_POINTS_PER_S = int(LIDAR_CONFIG["lidar_points_per_second"])
LIDAR_ROTATION_FREQ = float(LIDAR_CONFIG["lidar_rotation_frequency"])
KEY_FORWARD_THROTTLE = 0.6
KEY_REVERSE_THROTTLE = 0.6
COMPOSITE_VIEW_HEIGHT = IMG_HEIGHT * 2
TOPDOWN_PANEL_WIDTH = TOPDOWN_SIZE
TOPDOWN_CAMERA_HEIGHT = TOPDOWN_HEIGHT
TOPDOWN_CAMERA_FOV = TOPDOWN_FOV


def get_windows_host():
    if os.name == "nt":
        return "127.0.0.1"
    out = subprocess.check_output(["ip", "route", "show", "default"]).decode()
    return out.split()[2]


def make_session_dir(side):
    # A timestamped run directory keeps files manageable while R itself behaves
    # as one unbounded recording toggle. Microseconds prevent a quick R stop/start
    # from reopening and truncating the previous run.
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base_dir = SIDE_SAVE_DIRS[side]
    os.makedirs(base_dir, exist_ok=True)
    path = os.path.join(base_dir, ts)
    for name in AVM_CONFIGS:
        os.makedirs(os.path.join(path, "avm", name), exist_ok=True)
    return path, ts


_SAVED_SESSION_COUNT_CACHE = {
    "updated_at": 0.0,
    "counts": None,
}


def count_saved_sessions_by_side():
    counts = {}
    for side, base_dir in SIDE_SAVE_DIRS.items():
        count = 0
        if os.path.isdir(base_dir):
            for name in os.listdir(base_dir):
                path = os.path.join(base_dir, name)
                if os.path.isdir(path) and os.path.isfile(os.path.join(path, "labels.csv")):
                    count += 1
        counts[side] = count
    counts["total"] = sum(counts.values())
    return counts


def cached_saved_session_counts(force=False):
    now = time.monotonic()
    cached = _SAVED_SESSION_COUNT_CACHE.get("counts")
    if force or cached is None or now - float(_SAVED_SESSION_COUNT_CACHE.get("updated_at", 0.0)) >= 1.0:
        cached = count_saved_sessions_by_side()
        _SAVED_SESSION_COUNT_CACHE["counts"] = cached
        _SAVED_SESSION_COUNT_CACHE["updated_at"] = now
    return cached


def saved_session_count_text():
    counts = cached_saved_session_counts()
    return "SESS L:{} R:{} T:{}".format(
        int(counts.get("L", 0)),
        int(counts.get("R", 0)),
        int(counts.get("total", 0)),
    )


def count_saved_recording_frames_by_side():
    """Count saved frames already present on disk, using the front camera as key."""
    counts = {}
    image_extensions = {".png", ".jpg", ".jpeg", ".npy"}
    for side, base_dir in SIDE_SAVE_DIRS.items():
        frame_count = 0
        try:
            run_entries = list(os.scandir(base_dir)) if os.path.isdir(base_dir) else []
        except OSError:
            run_entries = []
        for run_entry in run_entries:
            try:
                if not run_entry.is_dir():
                    continue
                front_dir = os.path.join(run_entry.path, "avm", "front")
                front_count = 0
                if os.path.isdir(front_dir):
                    front_count = sum(
                        1
                        for image_entry in os.scandir(front_dir)
                        if image_entry.is_file()
                        and os.path.splitext(image_entry.name)[1].lower() in image_extensions
                    )
                if front_count:
                    frame_count += front_count
                    continue
                labels_path = os.path.join(run_entry.path, "labels.csv")
                if not os.path.isfile(labels_path):
                    continue
                with open(labels_path, "r", newline="", errors="replace") as labels_file:
                    # The first row is the CSV header.
                    frame_count += max(0, sum(1 for _ in labels_file) - 1)
            except OSError:
                continue
        counts[side] = int(frame_count)
    counts["total"] = int(sum(counts.values()))
    return counts


def saved_recording_frame_count_text(collector):
    counts = getattr(collector, "saved_recording_frames", None)
    if not isinstance(counts, dict):
        counts = count_saved_recording_frames_by_side()
    return "SAVED L:{} R:{} ALL:{}".format(
        int(counts.get("L", 0)),
        int(counts.get("R", 0)),
        int(counts.get("total", 0)),
    )


def adjust_saved_recording_frame_count(collector, side, delta):
    counts = getattr(collector, "saved_recording_frames", None)
    if not isinstance(counts, dict):
        counts = count_saved_recording_frames_by_side()
        collector.saved_recording_frames = counts
    counts[side] = max(0, int(counts.get(side, 0)) + int(delta))
    counts["total"] = int(sum(int(counts.get(key, 0)) for key in SIDE_SAVE_DIRS))


def make_camera_callback(buf):
    def on_image(image):
        buf[0] = image_to_bgr(image)
        if len(buf) > 1:
            buf[1] = int(image.frame)
        if len(buf) > 2:
            buf[2] = float(image.timestamp)
    return on_image


def image_to_bgr(image):
    arr = np.frombuffer(image.raw_data, dtype=np.uint8)
    arr = arr.reshape((image.height, image.width, 4))
    return arr[:, :, :3][:, :, ::-1].copy()


def current_world_weather_metadata(world):
    if world is None:
        return {"preset": "Unknown", "parameters": {}}
    current = world.get_weather()
    return weather_metadata(current, available_weather_presets(carla))


def spawn_rgb_camera(world, bp_lib, vehicle, transform, width, height, fov):
    bp = bp_lib.find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(width))
    bp.set_attribute("image_size_y", str(height))
    bp.set_attribute("fov", str(fov))
    return world.spawn_actor(bp, transform, attach_to=vehicle)


def carla_transform_from_config(value):
    loc = carla.Location(
        x=float(value.get("x", 0.0)),
        y=float(value.get("y", 0.0)),
        z=float(value.get("z", 0.0)),
    )
    rot = carla.Rotation(
        pitch=float(value.get("pitch", 0.0)),
        yaw=float(value.get("yaw", 0.0)),
        roll=float(value.get("roll", 0.0)),
    )
    return carla.Transform(loc, rot)


def transform_to_dict(transform):
    return {
        "location": {
            "x": float(transform.location.x),
            "y": float(transform.location.y),
            "z": float(transform.location.z),
        },
        "rotation": {
            "pitch": float(transform.rotation.pitch),
            "yaw": float(transform.rotation.yaw),
            "roll": float(transform.rotation.roll),
        },
    }


def vector_to_dict(value):
    return {
        "x": float(value.x),
        "y": float(value.y),
        "z": float(value.z),
    }


def control_to_signed_longitudinal(control, deadzone=1e-5):
    throttle = max(0.0, min(1.0, float(getattr(control, "throttle", 0.0))))
    brake = max(0.0, min(1.0, float(getattr(control, "brake", 0.0))))
    if brake > float(deadzone):
        return -brake
    if throttle > float(deadzone):
        return throttle
    return 0.0


def stack_avm_arrays_for_cvt(avm_arrays):
    frames = []
    for name in CVT_CAMERA_NAMES:
        frame = avm_arrays.get(name)
        if frame is None:
            raise RuntimeError("missing CVT input camera {}".format(name))
        if frame.shape[0] != int(AVM_HEIGHT) or frame.shape[1] != int(AVM_WIDTH):
            frame = cv2.resize(frame, (int(AVM_WIDTH), int(AVM_HEIGHT)), interpolation=cv2.INTER_LINEAR)
        frames.append(frame.astype(np.uint8, copy=False))
    return np.stack(frames, axis=0)


def render_cvt_seg_mask_bgr(seg_mask):
    seg = np.asarray(seg_mask, dtype=np.uint8)
    if seg.ndim != 3 or seg.shape[0] < 2:
        return None
    parking = seg[0] > 0
    vehicle = seg[1] > 0
    h, w = parking.shape
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[parking] = (70, 220, 90)
    image[vehicle] = (65, 65, 230)
    image[parking & vehicle] = (40, 210, 230)
    return cv2.resize(image, (400, 400), interpolation=cv2.INTER_NEAREST)


def relpath_or_none(path, base):
    if not path:
        return None
    return os.path.relpath(path, base)


def write_legacy_camera_image(path, legacy_rgb, params=None):
    """Encode a legacy RGB-ordered camera buffer as a standard-color image."""
    image_bgr = legacy_camera_frame_to_standard_bgr(legacy_rgb)
    if params is None:
        ok = cv2.imwrite(path, image_bgr)
    else:
        ok = cv2.imwrite(path, image_bgr, params)
    if not ok:
        raise IOError("failed to write camera image: {}".format(path))
    return path


def save_record_camera_image(directory, fname, image_rgb):
    fmt = RECORD_CAMERA_IMAGE_FORMAT
    if fmt in ("0", "false", "no", "off", "none", ""):
        return None
    if fmt in ("jpg", "jpeg"):
        path = os.path.join(directory, fname + ".jpg")
        quality = max(1, min(100, int(RECORD_CAMERA_JPEG_QUALITY)))
        return write_legacy_camera_image(
            path,
            image_rgb,
            [cv2.IMWRITE_JPEG_QUALITY, quality],
        )
    if fmt == "npy":
        path = os.path.join(directory, fname + ".npy")
        # NPY preserves the in-memory RGB convention and is not decoded by
        # OpenCV. PNG/JPEG paths below require conversion to OpenCV BGR.
        np.save(path, image_rgb.astype(np.uint8, copy=False))
        return path
    path = os.path.join(directory, fname + ".png")
    return write_legacy_camera_image(
        path,
        image_rgb,
        [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION],
    )


class CVTRecordingInferenceClient:
    def __init__(
        self,
        checkpoint,
        worker_python,
        host,
        port,
        authkey,
        device="auto",
    ):
        self.checkpoint = os.path.abspath(checkpoint)
        self.worker_python = os.path.abspath(worker_python)
        self.host = host
        self.port = int(port)
        self.authkey = str(authkey)
        self.device = str(device)
        self.proc = None
        self.conn = None
        self.stdout_file = None
        self.stderr_file = None
        self.status = None
        self.unavailable_reason = None

    def _build_command(self):
        script = os.path.join(ROOT_DIR, "scripts", "caa_grid_cvt_parking_inference_worker.py")
        return [
            self.worker_python,
            script,
            "--checkpoint",
            self.checkpoint,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--device",
            self.device,
            "--authkey",
            self.authkey,
            "--score-threshold",
            "0.18",
            "--parking-threshold",
            "0.22",
            "--vehicle-threshold",
            "0.18",
            "--top-k",
            "48",
            "--nms-iou",
            "0.18",
            "--seg-threshold",
            "0.50",
            "--min-parking-support",
            "0.0",
            "--min-vehicle-support",
            "0.0",
            "--occupancy-overlap",
            "0.06",
            "--seg-fallback-threshold",
            "0.60",
            "--seg-fallback-min-mean",
            "0.62",
            "--seg-fallback-min-area",
            "3.0",
            "--seg-fallback-max-area",
            "34.0",
            "--seg-fallback-max-candidates",
            "8",
            "--seg-fallback-merge-overlap",
            "0.18",
            "--seg-fallback-vehicle-overlap",
            "0.10",
            "--seg-refine-threshold",
            "0.50",
            "--seg-refine-grow-ratio",
            "1.35",
            "--seg-refine-min-support",
            "0.45",
            "--seg-refine-max-area",
            "34.0",
            "--no-seg-fallback",
            "--no-seg-refine",
        ]

    def start(self, session_dir, timeout_s=120.0):
        script = os.path.join(ROOT_DIR, "scripts", "caa_grid_cvt_parking_inference_worker.py")
        if not os.path.exists(script):
            self.unavailable_reason = "worker script not found: {}".format(script)
            return False
        if not os.path.exists(self.worker_python):
            self.unavailable_reason = "worker python not found: {}".format(self.worker_python)
            return False
        if not os.path.exists(self.checkpoint):
            self.unavailable_reason = "checkpoint not found: {}".format(self.checkpoint)
            return False

        log_dir = os.path.join(session_dir, "cvt_bev", "logs")
        os.makedirs(log_dir, exist_ok=True)
        out_path = os.path.join(log_dir, "worker.out.log")
        err_path = os.path.join(log_dir, "worker.err.log")
        self.stdout_file = open(out_path, "w")
        self.stderr_file = open(err_path, "w")
        cmd = self._build_command()
        self.proc = subprocess.Popen(cmd, cwd=ROOT_DIR, stdout=self.stdout_file, stderr=self.stderr_file)
        print("[CVT REC] worker pid={} port={} checkpoint={}".format(self.proc.pid, self.port, self.checkpoint))

        deadline = time.time() + float(timeout_s)
        last_error = None
        while time.time() < deadline:
            if self.proc.poll() is not None:
                last_error = RuntimeError("worker exited with code {}".format(self.proc.returncode))
                break
            try:
                self.conn = Client((self.host, self.port), authkey=self.authkey.encode("utf-8"))
                self.conn.send({"cmd": "ping"})
                reply = self.conn.recv()
                if reply.get("ok"):
                    self.status = reply
                    print("[CVT REC] connected: {}".format(reply))
                    return True
                last_error = RuntimeError(reply)
            except Exception as exc:
                last_error = exc
                time.sleep(0.5)

        self.unavailable_reason = "failed to connect CVT worker: {}".format(last_error)
        self.shutdown()
        return False

    def predict(self, frame_idx, avm_arrays, make_visualization=True):
        if self.conn is None:
            raise RuntimeError("CVT worker is not connected")
        self.conn.send(
            {
                "cmd": "predict",
                "frame": int(frame_idx),
                "images_bgr": stack_avm_arrays_for_cvt(avm_arrays),
                "make_visualization": bool(make_visualization),
            }
        )
        return self.conn.recv()

    def shutdown(self):
        if self.conn is not None:
            try:
                self.conn.send({"cmd": "shutdown"})
                self.conn.recv()
            except Exception:
                pass
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None
        if self.proc is not None:
            try:
                self.proc.wait(timeout=5.0)
            except Exception:
                try:
                    self.proc.terminate()
                    self.proc.wait(timeout=3.0)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
            self.proc = None
        for handle_name in ("stdout_file", "stderr_file"):
            handle = getattr(self, handle_name)
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
                setattr(self, handle_name, None)


def bounding_box_to_dict(bbox):
    data = {
        "location": vector_to_dict(bbox.location),
        "extent": vector_to_dict(bbox.extent),
    }
    if hasattr(bbox, "rotation"):
        data["rotation"] = {
            "pitch": float(bbox.rotation.pitch),
            "yaw": float(bbox.rotation.yaw),
            "roll": float(bbox.rotation.roll),
        }
    return data


def actor_to_metadata(actor):
    if actor is None:
        return None
    return {
        "id": int(actor.id),
        "type_id": str(actor.type_id),
        "transform": transform_to_dict(actor.get_transform()),
        "bounding_box": bounding_box_to_dict(actor.bounding_box),
    }


def camera_intrinsics(width, height, fov_deg):
    f = float(width) / (2.0 * math.tan(math.radians(float(fov_deg)) / 2.0))
    return {
        "width": int(width),
        "height": int(height),
        "fov_deg": float(fov_deg),
        "fx": f,
        "fy": f,
        "cx": float(width) / 2.0,
        "cy": float(height) / 2.0,
    }


def transform_points(points_xyz, transform):
    if points_xyz.size == 0:
        return points_xyz.reshape((-1, 3))
    matrix = np.asarray(transform.get_matrix(), dtype=np.float32)
    ones = np.ones((points_xyz.shape[0], 1), dtype=np.float32)
    points_h = np.concatenate([points_xyz.astype(np.float32, copy=False), ones], axis=1)
    return (points_h @ matrix.T)[:, :3]


def inverse_transform_points(points_xyz, transform):
    if points_xyz.size == 0:
        return points_xyz.reshape((-1, 3))
    matrix = np.asarray(transform.get_inverse_matrix(), dtype=np.float32)
    ones = np.ones((points_xyz.shape[0], 1), dtype=np.float32)
    points_h = np.concatenate([points_xyz.astype(np.float32, copy=False), ones], axis=1)
    return (points_h @ matrix.T)[:, :3]


def world_point_to_ego(transform, xyz):
    points = np.asarray(xyz, dtype=np.float32).reshape(1, 3)
    return inverse_transform_points(points, transform)[0]


def set_bp_attr_if_present(bp, name, value):
    if bp.has_attribute(name):
        bp.set_attribute(name, str(value))


def spawn_lidar_sensor(world, bp_lib, vehicle, cfg):
    bp = bp_lib.find(cfg["lidar_blueprint"])
    attr_map = {
        "channels": cfg["lidar_channels"],
        "range": cfg["lidar_range"],
        "points_per_second": cfg["lidar_points_per_second"],
        "rotation_frequency": cfg["lidar_rotation_frequency"],
        "upper_fov": cfg["lidar_upper_fov"],
        "lower_fov": cfg["lidar_lower_fov"],
        "horizontal_fov": cfg["lidar_horizontal_fov"],
        "sensor_tick": cfg["lidar_sensor_tick"],
        "noise_stddev": cfg["lidar_noise_stddev"],
    }
    for name, value in attr_map.items():
        set_bp_attr_if_present(bp, name, value)
    for name, value in cfg.get("lidar_dropoff", {}).items():
        set_bp_attr_if_present(bp, name, value)
    transform = carla_transform_from_config(cfg["lidar_transform"])
    return world.spawn_actor(bp, transform, attach_to=vehicle), transform


def make_lidar_callback(buffer):
    def on_lidar(point_cloud):
        data = np.frombuffer(point_cloud.raw_data, dtype=np.float32)
        points = data.reshape((-1, 4)).copy()
        buffer["points"] = points
        buffer["carla_frame"] = int(point_cloud.frame)
        buffer["timestamp"] = float(point_cloud.timestamp)
        buffer["point_count"] = int(points.shape[0])
    return on_lidar


def make_collision_callback(buffer):
    def on_collision(event):
        impulse = event.normal_impulse
        intensity = math.sqrt(impulse.x ** 2 + impulse.y ** 2 + impulse.z ** 2)
        other = event.other_actor
        item = {
            "frame": int(event.frame),
            "timestamp": float(event.timestamp),
            "impulse": vector_to_dict(impulse),
            "impulse_norm": float(intensity),
            "other_actor_id": int(other.id) if other is not None else None,
            "other_actor_type": str(other.type_id) if other is not None else "",
        }
        buffer["events"].append(item)
        buffer["last_event"] = item
        buffer["count"] = int(buffer.get("count", 0)) + 1
    return on_collision


def consume_collision_events(buffer):
    if buffer is None:
        return []
    events = list(buffer.get("events", []))
    buffer["events"] = []
    return events


def wait_for_sensor_frame(frame, avm_buffers, lidar_buffer, cfg):
    timeout_s = float(cfg.get("simulation", {}).get("sensor_wait_timeout_s", 1.0))
    deadline = time.monotonic() + max(0.0, timeout_s)
    use_lidar = cfg.get("lidar_enabled", False)
    while time.monotonic() <= deadline:
        rgb_ready = all(
            buf[0] is not None and len(buf) > 1 and buf[1] == frame
            for buf in avm_buffers.values()
        )
        lidar_ready = (not use_lidar) or (
            lidar_buffer.get("points") is not None and lidar_buffer.get("carla_frame") == frame
        )
        if rgb_ready and lidar_ready:
            return True
        time.sleep(0.001)
    return False


def bev_grid_shape(cfg):
    bounds = cfg["bev_bounds"]
    resolution = float(cfg["bev_resolution"])
    x_cells = int(math.ceil((float(bounds["x_max"]) - float(bounds["x_min"])) / resolution))
    y_cells = int(math.ceil((float(bounds["y_max"]) - float(bounds["y_min"])) / resolution))
    return x_cells, y_cells


def bev_indices_from_xy(x, y, cfg):
    bounds = cfg["bev_bounds"]
    resolution = float(cfg["bev_resolution"])
    h, w = bev_grid_shape(cfg)
    grid_x = np.floor((x - float(bounds["x_min"])) / resolution).astype(np.int32)
    grid_y = np.floor((y - float(bounds["y_min"])) / resolution).astype(np.int32)
    valid = (grid_x >= 0) & (grid_x < h) & (grid_y >= 0) & (grid_y < w)
    row = h - 1 - grid_x
    col = grid_y
    return row, col, valid


def lidar_points_to_ego(raw_points, lidar_transform):
    points = np.asarray(raw_points, dtype=np.float32)
    if points.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    xyz_ego = transform_points(points[:, :3], lidar_transform)
    return np.concatenate([xyz_ego, points[:, 3:4]], axis=1)


def lidar_points_to_bev_maps(points_ego, cfg):
    h, w = bev_grid_shape(cfg)
    occ = np.zeros((h, w), dtype=np.uint8)
    counts = np.zeros((h, w), dtype=np.uint16)
    max_height = np.full((h, w), -np.inf, dtype=np.float32)

    points = np.asarray(points_ego, dtype=np.float32)
    if points.size > 0:
        bounds = cfg["bev_bounds"]
        ground = cfg.get("ground_filter", {})
        ego_filter = cfg.get("ego_filter", {})
        z_min = float(bounds.get("z_min", -10.0))
        z_max = float(bounds.get("z_max", 10.0))
        if ground.get("enabled", True):
            z_min = max(z_min, float(ground.get("min_obstacle_z", z_min)))
            z_max = min(z_max, float(ground.get("max_obstacle_z", z_max)))

        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]
        self_mask = np.zeros(points.shape[0], dtype=bool)
        if ego_filter.get("enabled", False):
            self_mask = (
                (x >= float(ego_filter.get("x_min", -2.8))) &
                (x <= float(ego_filter.get("x_max", 2.8))) &
                (y >= float(ego_filter.get("y_min", -1.2))) &
                (y <= float(ego_filter.get("y_max", 1.2))) &
                (z >= float(ego_filter.get("z_min", -0.5))) &
                (z <= float(ego_filter.get("z_max", 1.8)))
            )
        mask = (
            (~self_mask) &
            (x >= float(bounds["x_min"])) &
            (x < float(bounds["x_max"])) &
            (y >= float(bounds["y_min"])) &
            (y < float(bounds["y_max"])) &
            (z >= z_min) &
            (z <= z_max)
        )
        if np.any(mask):
            row, col, valid = bev_indices_from_xy(x[mask], y[mask], cfg)
            row = row[valid]
            col = col[valid]
            z_valid = z[mask][valid]
            occ[row, col] = 1
            np.add.at(counts, (row, col), 1)
            np.maximum.at(max_height, (row, col), z_valid)

    density_norm = max(1.0, float(cfg.get("density_norm_points", 8)))
    density = np.clip((counts.astype(np.float32) / density_norm) * 255.0, 0.0, 255.0).astype(np.uint8)
    max_height[~np.isfinite(max_height)] = 0.0

    safety_margin = max(0.0, float(cfg.get("safety_margin", 0.0)))
    radius = int(math.ceil(safety_margin / max(float(cfg["bev_resolution"]), 1e-6)))
    if radius > 0 and np.any(occ):
        kernel_size = radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        safety = cv2.dilate(occ, kernel, iterations=1)
    else:
        safety = occ.copy()

    free = (occ == 0).astype(np.uint8)
    distance = cv2.distanceTransform(free, cv2.DIST_L2, 3) * float(cfg["bev_resolution"])
    distance = np.clip(distance, 0.0, float(cfg.get("distance_transform_max_m", 8.0))).astype(np.float16)

    return {
        "lidar_occ": occ,
        "lidar_safe": safety.astype(np.uint8),
        "lidar_density": density,
        "lidar_height": max_height.astype(np.float16),
        "lidar_distance": distance,
    }


def target_slot_bev(vehicle_transform, cfg):
    h, w = bev_grid_shape(cfg)
    bounds = cfg["bev_bounds"]
    resolution = float(cfg["bev_resolution"])
    grid_x = (h - 1 - np.arange(h, dtype=np.float32))[:, None]
    grid_y = np.arange(w, dtype=np.float32)[None, :]
    x = float(bounds["x_min"]) + (grid_x + 0.5) * resolution
    y = float(bounds["y_min"]) + (grid_y + 0.5) * resolution

    goal_ego = world_point_to_ego(
        vehicle_transform,
        [PARKING_GOAL_X, PARKING_GOAL_Y, PARKED_Z],
    )
    yaw_ego = math.radians(PARKING_GOAL_YAW - vehicle_transform.rotation.yaw)
    dx = x - goal_ego[0]
    dy = y - goal_ego[1]
    forward = math.cos(yaw_ego) * dx + math.sin(yaw_ego) * dy
    lateral = -math.sin(yaw_ego) * dx + math.cos(yaw_ego) * dy
    length = float(cfg.get("target_slot", {}).get("length", 5.0))
    width = float(cfg.get("target_slot", {}).get("width", PARKED_SLOT_SPACING_M))
    return ((np.abs(forward) <= length / 2.0) & (np.abs(lateral) <= width / 2.0)).astype(np.uint8)


def lidar_to_bev(raw_points):
    lidar_transform = carla_transform_from_config(LIDAR_CONFIG["lidar_transform"])
    points_ego = lidar_points_to_ego(raw_points, lidar_transform)
    maps = lidar_points_to_bev_maps(points_ego, LIDAR_CONFIG)
    return render_legacy_bev_image(maps["lidar_occ"], maps["lidar_safe"], None)


def render_legacy_bev_image(occ, safety, target, cfg=None):
    cfg = cfg or LIDAR_CONFIG
    h, w = occ.shape
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[safety > 0] = (0, 0, 120)
    image[occ > 0] = (230, 230, 230)
    if target is not None:
        image[target > 0] = (40, 180, 40)
    row, col, valid = bev_indices_from_xy(np.array([0.0]), np.array([0.0]), cfg)
    center_r = int(row[0]) if bool(valid[0]) else h // 2
    center_c = int(col[0]) if bool(valid[0]) else w // 2
    cv2.drawMarker(image, (center_c, center_r), (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
    return image


def render_lidar_debug_bev(maps, target, cfg):
    image = render_legacy_bev_image(maps["lidar_occ"], maps["lidar_safe"], target, cfg)
    h, w = image.shape[:2]
    bounds = cfg["bev_bounds"]
    row, col, valid = bev_indices_from_xy(np.array([0.0]), np.array([0.0]), cfg)
    if bool(valid[0]):
        ego = (int(col[0]), int(row[0]))
    else:
        ego = (w // 2, h // 2)
    cv2.circle(image, ego, 4, (0, 255, 255), -1)
    cv2.arrowedLine(image, ego, (ego[0], max(0, ego[1] - 25)), (255, 80, 80), 2, tipLength=0.3)
    cv2.arrowedLine(image, ego, (min(w - 1, ego[0] + 25), ego[1]), (80, 180, 255), 2, tipLength=0.3)
    cv2.putText(image, "x+", (ego[0] + 4, max(12, ego[1] - 28)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 80, 80), 1)
    cv2.putText(image, "y+", (min(w - 22, ego[0] + 28), ego[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 180, 255), 1)
    cv2.putText(
        image,
        "BEV x[{:.0f},{:.0f}] y[{:.0f},{:.0f}] res={:.2f}".format(
            float(bounds["x_min"]),
            float(bounds["x_max"]),
            float(bounds["y_min"]),
            float(bounds["y_max"]),
            float(cfg["bev_resolution"]),
        ),
        (6, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (200, 200, 200),
        1,
    )
    return image


def project_lidar_to_camera(points_ego, camera_transform, cfg):
    depth_cfg = cfg["sparse_depth"]
    width = int(AVM_WIDTH)
    height = int(AVM_HEIGHT)
    output_w = int(depth_cfg["image_width"])
    output_h = int(depth_cfg["image_height"])
    f = float(width) / (2.0 * math.tan(math.radians(float(AVM_FOV)) / 2.0))

    points_cam = inverse_transform_points(np.asarray(points_ego, dtype=np.float32)[:, :3], camera_transform)
    forward = points_cam[:, 0]
    right = points_cam[:, 1]
    up = points_cam[:, 2]
    valid = forward > float(depth_cfg["min_depth_m"])
    valid &= forward <= float(depth_cfg["max_depth_m"])
    u = width * 0.5 + f * right / np.maximum(forward, 1e-6)
    v = height * 0.5 - f * up / np.maximum(forward, 1e-6)
    valid &= (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)

    label = np.zeros((output_h, output_w), dtype=np.uint16)
    mask = np.zeros((output_h, output_w), dtype=np.uint8)
    if not np.any(valid):
        return label, mask, (np.array([], dtype=np.int32), np.array([], dtype=np.int32), np.array([], dtype=np.float32))

    u_valid = u[valid]
    v_valid = v[valid]
    depth_valid = forward[valid]
    u_out = np.clip((u_valid * (output_w / float(width))).astype(np.int32), 0, output_w - 1)
    v_out = np.clip((v_valid * (output_h / float(height))).astype(np.int32), 0, output_h - 1)
    flat = v_out * output_w + u_out

    min_depth = np.full(output_h * output_w, np.inf, dtype=np.float32)
    np.minimum.at(min_depth, flat, depth_valid.astype(np.float32))
    min_depth = min_depth.reshape((output_h, output_w))
    mask[min_depth < np.inf] = 1

    d_min = float(depth_cfg["min_depth_m"])
    d_max = float(depth_cfg["max_depth_m"])
    bins = int(depth_cfg["num_bins"])
    scaled = np.floor((np.clip(min_depth, d_min, d_max) - d_min) / (d_max - d_min) * bins)
    label[mask > 0] = np.clip(scaled[mask > 0], 0, bins - 1).astype(np.uint16)
    return label, mask, (u_valid.astype(np.int32), v_valid.astype(np.int32), depth_valid.astype(np.float32))


def render_projection_overlay(image_rgb, projection_points, cfg):
    if image_rgb is None:
        return None
    overlay = legacy_camera_frame_to_standard_bgr(image_rgb)
    u, v, depth = projection_points
    if len(depth) == 0:
        return overlay
    d_min = float(cfg["sparse_depth"]["min_depth_m"])
    d_max = float(cfg["sparse_depth"]["max_depth_m"])
    colors = np.clip((depth - d_min) / max(d_max - d_min, 1e-6), 0.0, 1.0)
    colors = (255.0 * (1.0 - colors)).astype(np.uint8)
    step = max(1, len(depth) // 5000)
    for x_pix, y_pix, c in zip(u[::step], v[::step], colors[::step]):
        cv2.circle(overlay, (int(x_pix), int(y_pix)), 1, (int(c), 60, int(255 - c)), -1)
    return overlay


def parking_slot_polygon_world(slot):
    yaw = math.radians(float(slot["yaw"]))
    forward = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float32)
    right = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float32)
    center = np.array([float(slot["x"]), float(slot["y"])], dtype=np.float32)
    half_l = float(slot["length"]) * 0.5
    half_w = float(slot["width"]) * 0.5
    # Fixed order: entry-left, entry-right, back-right, back-left.
    return np.stack([
        center - forward * half_l - right * half_w,
        center - forward * half_l + right * half_w,
        center + forward * half_l + right * half_w,
        center + forward * half_l - right * half_w,
    ], axis=0).astype(np.float32)


def parking_lot_polygon_world():
    return np.asarray(PARKING_LOT_CORNERS_WORLD, dtype=np.float32)


def manual_parking_slot_polygon_world(center_xy, row_axis_xy, depth_sign, length, width):
    center = np.asarray(center_xy, dtype=np.float32).reshape(2)
    row_axis = np.asarray(row_axis_xy, dtype=np.float32).reshape(2)
    row_norm = float(np.linalg.norm(row_axis))
    if row_norm <= 1e-6:
        row_axis = np.asarray([0.0, 1.0], dtype=np.float32)
    else:
        row_axis = row_axis / row_norm
    depth_axis = np.asarray([row_axis[1], -row_axis[0]], dtype=np.float32)
    depth_axis *= float(depth_sign)
    depth_norm = float(np.linalg.norm(depth_axis))
    if depth_norm <= 1e-6:
        depth_axis = np.asarray([1.0, 0.0], dtype=np.float32)
    else:
        depth_axis = depth_axis / depth_norm
    half_l = float(length) * 0.5
    half_w = float(width) * 0.5
    # Slot rectangles are centered on the manually clicked line. The row axis
    # follows first_center -> last_center, and depth is the perpendicular axis.
    return np.stack([
        center - depth_axis * half_l - row_axis * half_w,
        center - depth_axis * half_l + row_axis * half_w,
        center + depth_axis * half_l + row_axis * half_w,
        center + depth_axis * half_l - row_axis * half_w,
    ], axis=0).astype(np.float32)


def build_manual_parking_slot_specs(cfg=None):
    cfg = cfg or LIDAR_CONFIG
    target_cfg = cfg.get("target_slot", {})
    length = float(target_cfg.get("length", 5.0))
    width = float(target_cfg.get("width", PARKED_SLOT_SPACING_M))
    slots = []
    for row in MANUAL_PARKING_ROWS:
        row_id = str(row["row_id"])
        first = np.asarray(row["first_center"], dtype=np.float32)
        last = np.asarray(row["last_center"], dtype=np.float32)
        count = int(row.get("count", MANUAL_PARKING_SLOT_COUNT))
        if count <= 0:
            continue
        denom = max(count - 1, 1)
        row_axis = last - first
        row_norm = float(np.linalg.norm(row_axis))
        if row_norm <= 1e-6:
            row_axis = np.asarray([0.0, 1.0], dtype=np.float32)
        else:
            row_axis = row_axis / row_norm
        depth_sign = float(row.get("depth_sign", 1.0))
        depth_axis = np.asarray([row_axis[1], -row_axis[0]], dtype=np.float32) * depth_sign
        yaw = math.degrees(math.atan2(float(depth_axis[1]), float(depth_axis[0])))
        for idx in range(count):
            t = float(idx) / float(denom)
            center = first + (last - first) * t
            polygon_world = manual_parking_slot_polygon_world(
                center,
                row_axis,
                depth_sign,
                length,
                width,
            )
            slots.append({
                "slot_id": "{}_{:02d}".format(row_id, idx),
                "row": row_id,
                "offset": int(idx),
                "slot_index": int(idx),
                "x": float(center[0]),
                "y": float(center[1]),
                "yaw": float(yaw),
                "length": float(length),
                "width": float(width),
                "entry_edge": [0, 1],
                "corner_order": ["entry_left", "entry_right", "back_right", "back_left"],
                "polygon_world": polygon_world.tolist(),
                "source": "manual_clicked_row_centers",
            })
    return slots


def slot_polygon_in_parking_lot(polygon_world, min_overlap_ratio=0.85):
    polygon = np.asarray(polygon_world, dtype=np.float32).reshape((-1, 2))
    if polygon.shape[0] < 3:
        return False
    lot_poly = parking_lot_polygon_world()
    center = np.mean(polygon, axis=0)
    slot_area = max(polygon_area_xy(polygon), 1e-6)
    overlap = convex_polygon_overlap_area(polygon, lot_poly)
    return bool(
        point_in_polygon_xy(center, lot_poly) and
        overlap / slot_area >= float(min_overlap_ratio)
    )


def build_parking_slot_specs(cfg=None):
    cfg = cfg or LIDAR_CONFIG
    if USE_MANUAL_PARKING_ROWS:
        return build_manual_parking_slot_specs(cfg)
    target_cfg = cfg.get("target_slot", {})
    length = float(target_cfg.get("length", 5.0))
    width = float(target_cfg.get("width", PARKED_SLOT_SPACING_M))
    slot_axis_rad = math.radians(PARKED_SLOT_AXIS_YAW)
    slot_dx = math.cos(slot_axis_rad)
    slot_dy = math.sin(slot_axis_rad)
    forward_rad = math.radians(PARKING_GOAL_YAW)
    forward_dx = math.cos(forward_rad)
    forward_dy = math.sin(forward_rad)
    rows = tuple(
        (row_name, row_forward_offset, row_yaw, sorted(set(offsets)))
        for row_name, row_forward_offset, row_yaw, offsets in PARKING_LOT_ROW_SPECS
    )
    slots = []
    for row_name, row_forward_offset, row_yaw, offsets in rows:
        for offset in offsets:
            slot_distance = (
                PARKED_SLOT_SPACING_M * offset
                + (math.copysign(PARKED_SLOT_OUTWARD_NUDGE_M, offset) if offset != 0 else 0.0)
            )
            if "back" in row_name and offset <= -1:
                slot_distance += PARKED_BACK_ROW_LEFT_RIGHT_NUDGE_M
                slot_distance -= PARKED_BACK_ROW_LEFT_EXTRA_GAP_M * abs(offset + 1)
            if offset > 0:
                slot_distance += PARKED_RIGHT_SIDE_NUDGE_M
            x = PARKING_GOAL_X + forward_dx * row_forward_offset + slot_dx * slot_distance
            y = PARKING_GOAL_Y + forward_dy * row_forward_offset + slot_dy * slot_distance
            slot = {
                "slot_id": "{}_{:+d}".format(row_name, int(offset)),
                "row": row_name,
                "offset": int(offset),
                "x": float(x),
                "y": float(y),
                "yaw": float(row_yaw),
                "length": float(length),
                "width": float(width),
                "entry_edge": [0, 1],
                "corner_order": ["entry_left", "entry_right", "back_right", "back_left"],
            }
            slot["polygon_world"] = parking_slot_polygon_world(slot).tolist()
            if not slot_polygon_in_parking_lot(slot["polygon_world"]):
                continue
            slots.append(slot)
    return slots


def parking_label_area_bounds(cfg=None, margin_m=8.0):
    pts = parking_lot_polygon_world()
    margin = float(margin_m)
    return {
        "x_min": float(np.min(pts[:, 0]) - margin),
        "x_max": float(np.max(pts[:, 0]) + margin),
        "y_min": float(np.min(pts[:, 1]) - margin),
        "y_max": float(np.max(pts[:, 1]) + margin),
    }


def actor_in_parking_label_area(actor, cfg=None, margin_m=8.0):
    bounds = parking_label_area_bounds(cfg, margin_m)
    if bounds is None or actor is None:
        return False
    try:
        loc = actor.get_transform().location
    except Exception:
        return False
    return bool(
        bounds["x_min"] <= float(loc.x) <= bounds["x_max"] and
        bounds["y_min"] <= float(loc.y) <= bounds["y_max"]
    )


def actor_in_ego_bev_area(actor, ego_transform, cfg=None):
    if actor is None or ego_transform is None:
        return False
    bounds = (cfg or LIDAR_CONFIG).get("bev_bounds", {})
    try:
        loc = actor.get_transform().location
        center_ego = world_point_to_ego(ego_transform, [loc.x, loc.y, loc.z])
    except Exception:
        return False
    return bool(
        float(bounds.get("x_min", -10.0)) <= center_ego[0] < float(bounds.get("x_max", 10.0)) and
        float(bounds.get("y_min", -10.0)) <= center_ego[1] < float(bounds.get("y_max", 10.0))
    )


def polygon_bbox_intersects_bounds(points_xy, bounds):
    if bounds is None:
        return True
    pts = np.asarray(points_xy, dtype=np.float32).reshape((-1, 2))
    if pts.size == 0:
        return False
    return bool(
        np.max(pts[:, 0]) >= float(bounds["x_min"]) and
        np.min(pts[:, 0]) <= float(bounds["x_max"]) and
        np.max(pts[:, 1]) >= float(bounds["y_min"]) and
        np.min(pts[:, 1]) <= float(bounds["y_max"])
    )


def collect_parking_label_vehicle_actors(
    world,
    ego_actor=None,
    parked_vehicles=None,
    cfg=None,
    margin_m=8.0,
    ego_transform=None,
    include_ego_bev_actors=False,
):
    vehicles = []
    seen = set()
    ego_id = getattr(ego_actor, "id", None)

    def add(actor):
        if actor is None:
            return
        actor_id = getattr(actor, "id", None)
        if actor_id is None or actor_id == ego_id or actor_id in seen:
            return
        seen.add(actor_id)
        vehicles.append(actor)

    for actor in parked_vehicles or []:
        add(actor)

    if world is not None:
        try:
            for actor in world.get_actors().filter("vehicle.*"):
                if (
                    actor_in_parking_label_area(actor, cfg, margin_m) or
                    (
                        include_ego_bev_actors and
                        actor_in_ego_bev_area(actor, ego_transform, cfg)
                    )
                ):
                    add(actor)
        except Exception:
            pass
    return vehicles


def collect_parking_label_pedestrian_actors(
    world,
    cfg=None,
    ego_transform=None,
):
    """Return walker actors whose centers fall inside the ego BEV."""
    pedestrians = []
    if world is None or ego_transform is None:
        return pedestrians
    try:
        actors = world.get_actors().filter("walker.pedestrian.*")
    except Exception:
        return pedestrians
    for actor in actors:
        try:
            if actor_in_ego_bev_area(actor, ego_transform, cfg):
                pedestrians.append(actor)
        except Exception:
            continue
    return pedestrians


def world_xy_to_ego_xyz(points_xy, ego_transform, z=0.0):
    pts = np.asarray(points_xy, dtype=np.float32).reshape((-1, 2))
    xyz = np.concatenate(
        [pts, np.full((pts.shape[0], 1), float(z), dtype=np.float32)],
        axis=1,
    )
    return inverse_transform_points(xyz, ego_transform)


def metric_circle_polygon_xy(center_xy, radius_m, vertices=32):
    """Return a counter-clockwise metric circle approximation in XY."""
    center = np.asarray(center_xy, dtype=np.float32).reshape(2)
    count = max(8, int(vertices))
    angles = np.linspace(
        0.0,
        2.0 * math.pi,
        count,
        endpoint=False,
        dtype=np.float32,
    )
    offsets = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return (
        center.reshape(1, 2) + float(radius_m) * offsets
    ).astype(np.float32)


def circle_bounding_square_xy(center_xy, radius_m):
    """Four-corner square used only by the existing polygon detector head."""
    center = np.asarray(center_xy, dtype=np.float32).reshape(2)
    radius = float(radius_m)
    return (
        center.reshape(1, 2)
        + np.asarray([
            [-radius, -radius],
            [-radius, radius],
            [radius, radius],
            [radius, -radius],
        ], dtype=np.float32)
    ).astype(np.float32)


def polygon_in_bev_range(points_ego_xy, cfg):
    pts = np.asarray(points_ego_xy, dtype=np.float32).reshape((-1, 2))
    if pts.size == 0:
        return False
    bounds = cfg["bev_bounds"]
    x_min = float(bounds["x_min"])
    x_max = float(bounds["x_max"])
    y_min = float(bounds["y_min"])
    y_max = float(bounds["y_max"])
    x = pts[:, 0]
    y = pts[:, 1]
    return bool(np.any((x >= x_min) & (x < x_max) & (y >= y_min) & (y < y_max)))


def polygon_fully_in_bev_range(points_ego_xy, cfg):
    pts = np.asarray(points_ego_xy, dtype=np.float32).reshape((-1, 2))
    if pts.size == 0:
        return False
    bounds = cfg["bev_bounds"]
    x_min = float(bounds["x_min"])
    x_max = float(bounds["x_max"])
    y_min = float(bounds["y_min"])
    y_max = float(bounds["y_max"])
    x = pts[:, 0]
    y = pts[:, 1]
    return bool(np.all((x >= x_min) & (x < x_max) & (y >= y_min) & (y < y_max)))


def parking_slot_visible_in_bev_range(points_ego_xy, cfg):
    pts = np.asarray(points_ego_xy, dtype=np.float32).reshape((-1, 2))
    if pts.size == 0:
        return False
    bounds = cfg["bev_bounds"]
    x_min = float(bounds["x_min"])
    x_max = float(bounds["x_max"])
    y_min = float(bounds["y_min"])
    y_max = float(bounds["y_max"])
    center = np.mean(pts, axis=0)
    center_inside = (
        x_min <= float(center[0]) < x_max and
        y_min <= float(center[1]) < y_max
    )
    if not center_inside:
        return False
    x = pts[:, 0]
    y = pts[:, 1]
    corner_inside = (
        (x >= x_min) & (x < x_max) &
        (y >= y_min) & (y < y_max)
    )
    if int(np.count_nonzero(corner_inside)) >= 3:
        return True

    clip_poly = ordered_convex_polygon_xy(np.asarray([
        [np.clip(px, x_min, x_max), np.clip(py, y_min, y_max)]
        for px, py in pts
    ], dtype=np.float32))
    visible_area = polygon_area_xy(clip_poly)
    slot_area = max(polygon_area_xy(pts), 1e-6)
    return bool(visible_area / slot_area >= 0.75)


def strict_polygon_visible_in_bev_range(points_ego_xy, cfg):
    return parking_slot_visible_in_bev_range(points_ego_xy, cfg)


def actor_footprint_world_points(actor):
    bbox = actor.bounding_box
    ex = float(bbox.extent.x)
    ey = float(bbox.extent.y)
    ez = float(bbox.extent.z)
    local = np.asarray([
        [-ex, -ey, -ez],
        [-ex,  ey, -ez],
        [ ex,  ey, -ez],
        [ ex, -ey, -ez],
    ], dtype=np.float32)
    bbox_rotation = getattr(bbox, "rotation", carla.Rotation())
    bbox_transform = carla.Transform(bbox.location, bbox_rotation)
    actor_points = transform_points(local, bbox_transform)
    return transform_points(actor_points, actor.get_transform())


def actor_bbox_world_points(actor):
    bbox = actor.bounding_box
    ex = float(bbox.extent.x)
    ey = float(bbox.extent.y)
    ez = float(bbox.extent.z)
    local = np.asarray([
        [-ex, -ey, -ez],
        [-ex,  ey, -ez],
        [ ex,  ey, -ez],
        [ ex, -ey, -ez],
        [-ex, -ey,  ez],
        [-ex,  ey,  ez],
        [ ex,  ey,  ez],
        [ ex, -ey,  ez],
    ], dtype=np.float32)
    bbox_rotation = getattr(bbox, "rotation", carla.Rotation())
    bbox_transform = carla.Transform(bbox.location, bbox_rotation)
    actor_points = transform_points(local, bbox_transform)
    return transform_points(actor_points, actor.get_transform())


def environment_object_bbox_world_points(env_obj):
    bbox = env_obj.bounding_box
    ex = abs(float(bbox.extent.x))
    ey = abs(float(bbox.extent.y))
    ez = abs(float(bbox.extent.z))
    local = np.asarray([
        [-ex, -ey, -ez],
        [-ex,  ey, -ez],
        [ ex,  ey, -ez],
        [ ex, -ey, -ez],
        [-ex, -ey,  ez],
        [-ex,  ey,  ez],
        [ ex,  ey,  ez],
        [ ex, -ey,  ez],
    ], dtype=np.float32)
    return transform_points(local, carla.Transform(bbox.location, bbox.rotation))


def environment_object_footprint_world_points(env_obj):
    return environment_object_bbox_world_points(env_obj)[:4]


def ordered_convex_polygon_xy(poly):
    try:
        pts = np.asarray(poly, dtype=np.float32).reshape((-1, 2))
    except Exception:
        return np.zeros((0, 2), dtype=np.float32)
    if pts.shape[0] < 3:
        return np.ascontiguousarray(pts, dtype=np.float32)
    if not np.all(np.isfinite(pts)):
        return np.zeros((0, 2), dtype=np.float32)
    center = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    return np.ascontiguousarray(pts[np.argsort(angles)], dtype=np.float32)


def convex_polygon_overlap_area(poly_a, poly_b):
    a = np.ascontiguousarray(ordered_convex_polygon_xy(poly_a), dtype=np.float32)
    b = np.ascontiguousarray(ordered_convex_polygon_xy(poly_b), dtype=np.float32)
    if a.shape[0] < 3 or b.shape[0] < 3:
        return 0.0
    try:
        area, _ = cv2.intersectConvexConvex(a, b)
    except cv2.error:
        return 0.0
    return float(area)


def polygon_area_xy(poly):
    try:
        pts = np.asarray(poly, dtype=np.float32).reshape((-1, 2))
    except Exception:
        return 0.0
    if pts.shape[0] < 3 or not np.all(np.isfinite(pts)):
        return 0.0
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    try:
        return float(abs(cv2.contourArea(pts)))
    except cv2.error:
        return 0.0


def point_segment_distance_xy(point, start, end):
    point = np.asarray(point, dtype=np.float32)
    start = np.asarray(start, dtype=np.float32)
    end = np.asarray(end, dtype=np.float32)
    seg = end - start
    denom = float(np.dot(seg, seg))
    if denom <= 1e-8:
        return float(np.linalg.norm(point - start))
    t = float(np.clip(np.dot(point - start, seg) / denom, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + t * seg)))


def polygon_min_distance_xy(poly_a, poly_b):
    a = np.asarray(poly_a, dtype=np.float32).reshape((-1, 2))
    b = np.asarray(poly_b, dtype=np.float32).reshape((-1, 2))
    if a.shape[0] < 3 or b.shape[0] < 3:
        return float("inf")
    if convex_polygon_overlap_area(a, b) > 1e-6:
        return 0.0
    best = float("inf")
    for i in range(a.shape[0]):
        p0 = a[i]
        p1 = a[(i + 1) % a.shape[0]]
        for point in b:
            best = min(best, point_segment_distance_xy(point, p0, p1))
    for i in range(b.shape[0]):
        p0 = b[i]
        p1 = b[(i + 1) % b.shape[0]]
        for point in a:
            best = min(best, point_segment_distance_xy(point, p0, p1))
    return float(best)


def collect_static_car_environment_objects(world, ego_transform=None, cfg=None):
    if world is None or not hasattr(world, "get_environment_objects"):
        return []
    if not hasattr(carla, "CityObjectLabel"):
        return []

    label_bounds = parking_label_area_bounds(cfg or LIDAR_CONFIG, margin_m=3.0)
    result = []
    candidates = []
    seen_ids = set()
    for label_name in ("Car", "Truck", "Bus"):
        if not hasattr(carla.CityObjectLabel, label_name):
            continue
        try:
            for obj in world.get_environment_objects(getattr(carla.CityObjectLabel, label_name)):
                obj_id = getattr(obj, "id", None)
                if obj_id in seen_ids:
                    continue
                seen_ids.add(obj_id)
                candidates.append(obj)
        except Exception:
            continue

    for obj in candidates:
        try:
            bbox = obj.bounding_box
            ex = abs(float(bbox.extent.x))
            ey = abs(float(bbox.extent.y))
            ez = abs(float(bbox.extent.z))
            if ex < 1.2 or ey < 0.45 or ez < 0.35:
                continue
            footprint_world = environment_object_footprint_world_points(obj)[:, :2]
            if label_bounds is not None and not polygon_bbox_intersects_bounds(footprint_world, label_bounds):
                continue
            result.append(obj)
        except Exception:
            continue
    return result


def point_in_polygon_xy(point_xy, polygon_xy):
    try:
        polygon = np.asarray(polygon_xy, dtype=np.float32).reshape((-1, 2))
        point = (float(point_xy[0]), float(point_xy[1]))
    except Exception:
        return False
    if polygon.shape[0] < 3 or not np.all(np.isfinite(polygon)):
        return False
    polygon = np.ascontiguousarray(polygon, dtype=np.float32)
    try:
        return cv2.pointPolygonTest(polygon, point, False) >= 0.0
    except cv2.error:
        return False


def points_inside_expanded_slot_xy(points_xy, slot_polygon_xy, forward_margin=0.65, lateral_margin=0.35):
    pts = np.asarray(points_xy, dtype=np.float32).reshape((-1, 2))
    if pts.size == 0:
        return np.zeros((pts.shape[0],), dtype=bool)
    poly = np.asarray(slot_polygon_xy, dtype=np.float32).reshape((4, 2))
    c0, c1, _, c3 = poly
    right_axis = c1 - c0
    forward_axis = c3 - c0
    right_norm = float(np.linalg.norm(right_axis))
    forward_norm = float(np.linalg.norm(forward_axis))
    if right_norm <= 1e-6 or forward_norm <= 1e-6:
        return points_inside_polygon_xy(pts, poly)
    right_axis = right_axis / right_norm
    forward_axis = forward_axis / forward_norm
    center = np.mean(poly, axis=0)
    rel = pts - center.reshape(1, 2)
    forward = rel.dot(forward_axis)
    lateral = rel.dot(right_axis)
    return (
        (forward >= -forward_norm * 0.5 - float(forward_margin)) &
        (forward <=  forward_norm * 0.5 + float(forward_margin)) &
        (lateral >= -right_norm * 0.5 - float(lateral_margin)) &
        (lateral <=  right_norm * 0.5 + float(lateral_margin))
    )


def bev_pixel_from_xy(x, y, cfg):
    row, col, valid = bev_indices_from_xy(
        np.asarray([float(x)], dtype=np.float32),
        np.asarray([float(y)], dtype=np.float32),
        cfg,
    )
    return int(col[0]), int(row[0]), bool(valid[0])


def bev_pixels_from_polygon(points_ego_xy, cfg):
    pts = np.asarray(points_ego_xy, dtype=np.float32).reshape((-1, 2))
    h, w = bev_grid_shape(cfg)
    row, col, _ = bev_indices_from_xy(pts[:, 0], pts[:, 1], cfg)
    pix = np.stack([col, row], axis=1)
    pix[:, 0] = np.clip(pix[:, 0], 0, w - 1)
    pix[:, 1] = np.clip(pix[:, 1], 0, h - 1)
    return pix.astype(np.int32)


def detection_cell_from_xy(x, y, cfg, det_grid):
    h, w = bev_grid_shape(cfg)
    col, row, valid = bev_pixel_from_xy(x, y, cfg)
    grid_h = int(det_grid[0])
    grid_w = int(det_grid[1])
    if not valid:
        return None
    cell_r = int(np.clip(math.floor(row / max(h / float(grid_h), 1e-6)), 0, grid_h - 1))
    cell_c = int(np.clip(math.floor(col / max(w / float(grid_w), 1e-6)), 0, grid_w - 1))
    return [cell_r, cell_c]


def build_label_debug_objects(
    ego_transform,
    parked_vehicles,
    cfg,
    det_grid,
    include_out_of_bev=True,
    static_vehicle_objects=None,
    pedestrian_actors=None,
):
    slots = build_parking_slot_specs(cfg)
    parked_centers = []
    vehicle_occupancy_polygons = []
    for actor in parked_vehicles:
        if actor is None:
            continue
        try:
            loc = actor.get_transform().location
            parked_centers.append((actor, np.asarray([loc.x, loc.y], dtype=np.float32)))
            vehicle_occupancy_polygons.append({
                "id": "veh_{}".format(int(actor.id)),
                "center": np.asarray([loc.x, loc.y], dtype=np.float32),
                "polygon": actor_footprint_world_points(actor)[:, :2],
            })
        except Exception:
            continue
    for env_obj in static_vehicle_objects or []:
        try:
            center = env_obj.bounding_box.location
            vehicle_occupancy_polygons.append({
                "id": "envcar_{}".format(str(getattr(env_obj, "id", ""))[-6:]),
                "center": np.asarray([center.x, center.y], dtype=np.float32),
                "polygon": environment_object_footprint_world_points(env_obj)[:, :2],
            })
        except Exception:
            continue

    objects = []
    for slot in slots:
        polygon_world = np.asarray(slot["polygon_world"], dtype=np.float32)
        center_world = np.asarray([slot["x"], slot["y"]], dtype=np.float32)
        polygon_ego_xyz = world_xy_to_ego_xyz(polygon_world, ego_transform, z=0.05)
        polygon_ego = polygon_ego_xyz[:, :2]
        center_ego = world_xy_to_ego_xyz(center_world.reshape(1, 2), ego_transform, z=0.05)[0, :2]
        in_bev_range = parking_slot_visible_in_bev_range(polygon_ego, cfg)
        if not include_out_of_bev and not in_bev_range:
            continue
        slot_area = max(polygon_area_xy(polygon_world), 1e-6)
        occupied_by = []
        for vehicle_poly in vehicle_occupancy_polygons:
            overlap_area = convex_polygon_overlap_area(polygon_world, vehicle_poly["polygon"])
            overlap_ratio = overlap_area / slot_area
            center_inside = point_in_polygon_xy(vehicle_poly["center"], polygon_world)
            clearance = polygon_min_distance_xy(polygon_world, vehicle_poly["polygon"])
            # Static CARLA environment-object centers can be unreliable for this
            # map. Treat a slot as occupied only when the vehicle footprint
            # overlaps a meaningful part of the slot, not when it merely touches
            # a border or has a noisy center inside the slot polygon.
            is_occupied = (
                overlap_area >= 1.0 or
                overlap_ratio >= 0.08 or
                (center_inside and overlap_area >= 0.35)
            )
            if is_occupied:
                occupied_by.append({
                    "id": vehicle_poly["id"],
                    "overlap_area_m2": float(overlap_area),
                    "overlap_ratio": float(overlap_ratio),
                    "clearance_m": float(clearance),
                    "center_inside": bool(center_inside),
                })
        occupied = bool(occupied_by)
        objects.append({
            "id": slot["slot_id"],
            "class": "parking",
            "occupied": bool(occupied),
            "occupied_by": occupied_by,
            "in_bev_range": bool(in_bev_range),
            "center_xy": center_ego.astype(np.float32),
            "yaw_ego_deg": float(slot["yaw"] - ego_transform.rotation.yaw),
            "polygon_xy": polygon_ego.astype(np.float32),
            "polygon_ego_xyz": polygon_ego_xyz.astype(np.float32),
            "projection_ego_xyz": polygon_ego_xyz.astype(np.float32),
            "entry_edge": [0, 1],
            "corner_visibility": [1, 1, 1, 1],
            "det_cell": detection_cell_from_xy(center_ego[0], center_ego[1], cfg, det_grid),
        })

    for actor, _ in parked_centers:
        try:
            world_points = actor_footprint_world_points(actor)
            bbox_world_points = actor_bbox_world_points(actor)
            ego_points = inverse_transform_points(world_points, ego_transform)
            bbox_ego_points = inverse_transform_points(bbox_world_points, ego_transform)
            polygon_ego = ego_points[:, :2]
            center = actor.get_transform().location
            center_ego = world_point_to_ego(ego_transform, [center.x, center.y, center.z])[:2]
            in_bev_range = strict_polygon_visible_in_bev_range(polygon_ego, cfg)
            if not include_out_of_bev and not in_bev_range:
                continue
            objects.append({
                "id": "veh_{}".format(int(actor.id)),
                "type_id": str(actor.type_id),
                "class": "vehicle",
                "occupied": True,
                "in_bev_range": bool(in_bev_range),
                "center_xy": np.asarray(center_ego, dtype=np.float32),
                "yaw_ego_deg": float(actor.get_transform().rotation.yaw - ego_transform.rotation.yaw),
                "polygon_xy": polygon_ego.astype(np.float32),
                "polygon_ego_xyz": ego_points.astype(np.float32),
                "projection_ego_xyz": bbox_ego_points.astype(np.float32),
                "corner_visibility": [1, 1, 1, 1],
                "det_cell": detection_cell_from_xy(center_ego[0], center_ego[1], cfg, det_grid),
            })
        except Exception:
            continue

    for env_obj in static_vehicle_objects or []:
        try:
            world_points = environment_object_footprint_world_points(env_obj)
            bbox_world_points = environment_object_bbox_world_points(env_obj)
            ego_points = inverse_transform_points(world_points, ego_transform)
            bbox_ego_points = inverse_transform_points(bbox_world_points, ego_transform)
            polygon_ego = ego_points[:, :2]
            center = env_obj.bounding_box.location
            center_ego = world_point_to_ego(ego_transform, [center.x, center.y, center.z])[:2]
            in_bev_range = strict_polygon_visible_in_bev_range(polygon_ego, cfg)
            if not include_out_of_bev and not in_bev_range:
                continue
            obj_id = "envcar_{}".format(str(getattr(env_obj, "id", ""))[-6:])
            objects.append({
                "id": obj_id,
                "type_id": str(getattr(env_obj, "name", "environment_car")),
                "class": "vehicle",
                "occupied": True,
                "static_environment": True,
                "in_bev_range": bool(in_bev_range),
                "center_xy": np.asarray(center_ego, dtype=np.float32),
                "yaw_ego_deg": float(env_obj.bounding_box.rotation.yaw - ego_transform.rotation.yaw),
                "polygon_xy": polygon_ego.astype(np.float32),
                "polygon_ego_xyz": ego_points.astype(np.float32),
                "projection_ego_xyz": bbox_ego_points.astype(np.float32),
                "corner_visibility": [1, 1, 1, 1],
                "det_cell": detection_cell_from_xy(center_ego[0], center_ego[1], cfg, det_grid),
            })
        except Exception:
            continue

    for actor in pedestrian_actors or []:
        try:
            bbox_world_points = actor_bbox_world_points(actor)
            bbox_ego_points = inverse_transform_points(
                bbox_world_points,
                ego_transform,
            )
            transform = actor.get_transform()
            bbox_center_world = np.mean(bbox_world_points, axis=0)
            center_ego_xyz = world_point_to_ego(
                ego_transform,
                bbox_center_world,
            )
            center_ego = center_ego_xyz[:2]
            circle_ego = metric_circle_polygon_xy(
                center_ego,
                CVT_PEDESTRIAN_FOOTPRINT_RADIUS_M,
                CVT_PEDESTRIAN_CIRCLE_VERTICES,
            )
            detector_square_ego = circle_bounding_square_xy(
                center_ego,
                CVT_PEDESTRIAN_FOOTPRINT_RADIUS_M,
            )
            ground_z_ego = float(np.min(bbox_ego_points[:, 2]))
            detector_square_ego_xyz = np.concatenate(
                [
                    detector_square_ego,
                    np.full((4, 1), ground_z_ego, dtype=np.float32),
                ],
                axis=1,
            )
            in_bev_range = strict_polygon_visible_in_bev_range(
                circle_ego,
                cfg,
            )
            if not include_out_of_bev and not in_bev_range:
                continue
            attributes = dict(getattr(actor, "attributes", {}) or {})
            objects.append({
                "id": "ped_{}".format(int(actor.id)),
                "type_id": str(actor.type_id),
                "class": "pedestrian",
                "occupied": True,
                "stationary": True,
                "role_name": str(attributes.get("role_name", "")),
                "in_bev_range": bool(in_bev_range),
                "center_xy": np.asarray(center_ego, dtype=np.float32),
                "yaw_ego_deg": float(
                    transform.rotation.yaw - ego_transform.rotation.yaw
                ),
                "footprint_shape": "circle",
                "footprint_area_source": "fixed_average_person",
                "footprint_area_m2": float(
                    CVT_PEDESTRIAN_AVERAGE_FOOTPRINT_AREA_M2
                ),
                "footprint_radius_m": float(
                    CVT_PEDESTRIAN_FOOTPRINT_RADIUS_M
                ),
                "segmentation_polygon_xy": circle_ego.astype(np.float32),
                "polygon_xy": detector_square_ego.astype(np.float32),
                "polygon_role": "circle_bounding_square_for_polygon_head",
                "polygon_ego_xyz": detector_square_ego_xyz.astype(np.float32),
                "projection_ego_xyz": bbox_ego_points.astype(np.float32),
                "corner_visibility": [1, 1, 1, 1],
                "det_cell": detection_cell_from_xy(
                    center_ego[0],
                    center_ego[1],
                    cfg,
                    det_grid,
                ),
            })
        except Exception:
            continue
    return objects


def label_debug_json(objects):
    serializable = []
    draw_objects = sorted(objects, key=lambda item: 1 if item.get("class") == "parking" else 0)
    for obj in draw_objects:
        item = {}
        for key, value in obj.items():
            if key == "polygon_ego_xyz":
                continue
            if isinstance(value, np.ndarray):
                item[key] = value.astype(float).tolist()
            elif isinstance(value, (np.floating, np.integer)):
                item[key] = value.item()
            else:
                item[key] = value
        serializable.append(item)
    return serializable


def draw_bev_detection_grid(image, det_grid):
    h, w = image.shape[:2]
    grid_h = int(det_grid[0])
    grid_w = int(det_grid[1])
    for i in range(1, grid_h):
        y = int(round(i * h / float(grid_h)))
        cv2.line(image, (0, y), (w - 1, y), (55, 55, 55), 1)
    for i in range(1, grid_w):
        x = int(round(i * w / float(grid_w)))
        cv2.line(image, (x, 0), (x, h - 1), (55, 55, 55), 1)


def draw_bev_polygon(
    image,
    polygon_xy,
    cfg,
    color,
    label=None,
    fill_alpha=0.18,
    annotate_corners=True,
):
    pix = bev_pixels_from_polygon(polygon_xy, cfg)
    overlay = image.copy()
    cv2.fillPoly(overlay, [pix], color)
    cv2.addWeighted(overlay, fill_alpha, image, 1.0 - fill_alpha, 0.0, dst=image)
    cv2.polylines(image, [pix], True, color, 2, cv2.LINE_AA)
    if annotate_corners:
        for i, (x, y) in enumerate(pix):
            cv2.circle(image, (int(x), int(y)), 2, color, -1)
            cv2.putText(image, str(i), (int(x) + 2, int(y) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.28, color, 1)
    if label:
        c = np.mean(pix, axis=0).astype(np.int32)
        cv2.putText(image, label, (int(c[0]) + 3, int(c[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1)


def draw_bev_ego(image, cfg):
    ego_cfg = cfg.get("ego_filter", {})
    x_min = float(ego_cfg.get("x_min", -2.4))
    x_max = float(ego_cfg.get("x_max", 2.4))
    y_min = float(ego_cfg.get("y_min", -1.0))
    y_max = float(ego_cfg.get("y_max", 1.0))
    polygon = np.asarray([
        [x_min, y_min],
        [x_min, y_max],
        [x_max, y_max],
        [x_max, y_min],
    ], dtype=np.float32)
    draw_bev_polygon(image, polygon, cfg, (0, 255, 255), "ego", fill_alpha=0.12)
    col, row, valid = bev_pixel_from_xy(0.0, 0.0, cfg)
    if valid:
        cv2.arrowedLine(image, (col, row), (col, max(0, row - 22)), (255, 90, 90), 2, tipLength=0.35)
        cv2.arrowedLine(image, (col, row), (min(image.shape[1] - 1, col + 22), row), (80, 180, 255), 2, tipLength=0.35)


def render_label_debug_bev(objects, maps, target, cfg, det_grid):
    if maps is not None:
        image = render_legacy_bev_image(maps["lidar_occ"], maps["lidar_safe"], target, cfg)
    else:
        h, w = bev_grid_shape(cfg)
        image = np.zeros((h, w, 3), dtype=np.uint8)
    h, w = image.shape[:2]
    cv2.rectangle(image, (0, 0), (w - 1, h - 1), (230, 230, 230), 1)
    draw_bev_detection_grid(image, det_grid)
    draw_bev_ego(image, cfg)

    draw_objects = sorted(objects, key=lambda item: 1 if item.get("class") == "parking" else 0)
    for obj in draw_objects:
        if not obj.get("in_bev_range", True):
            continue
        cls = obj.get("class")
        occupied = bool(obj.get("occupied", False))
        if cls == "parking":
            color = (40, 60, 240) if occupied else (60, 220, 60)
            label = "{} {}".format(obj["id"], "occ" if occupied else "free")
        elif cls == "pedestrian":
            color = (255, 60, 255)
            label = obj["id"]
        else:
            color = (255, 180, 40)
            label = obj["id"]
        display_polygon = (
            obj.get("segmentation_polygon_xy", obj["polygon_xy"])
            if cls == "pedestrian"
            else obj["polygon_xy"]
        )
        draw_bev_polygon(
            image,
            display_polygon,
            cfg,
            color,
            label,
            fill_alpha=0.15,
            annotate_corners=(cls != "pedestrian"),
        )
        center = obj["center_xy"]
        col, row, valid = bev_pixel_from_xy(center[0], center[1], cfg)
        if valid:
            cv2.drawMarker(image, (col, row), color, cv2.MARKER_CROSS, 10, 1)
            cell = obj.get("det_cell")
            if cell is not None:
                cell_h = h / float(det_grid[0])
                cell_w = w / float(det_grid[1])
                x0 = int(round(cell[1] * cell_w))
                y0 = int(round(cell[0] * cell_h))
                x1 = int(round((cell[1] + 1) * cell_w)) - 1
                y1 = int(round((cell[0] + 1) * cell_h)) - 1
                cv2.rectangle(image, (x0, y0), (x1, y1), color, 1)

    bounds = cfg["bev_bounds"]
    cv2.putText(
        image,
        "x[{:.0f},{:.0f}] y[{:.0f},{:.0f}] res={:.2f} grid={}x{}".format(
            float(bounds["x_min"]),
            float(bounds["x_max"]),
            float(bounds["y_min"]),
            float(bounds["y_max"]),
            float(cfg["bev_resolution"]),
            int(det_grid[0]),
            int(det_grid[1]),
        ),
        (6, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (230, 230, 230),
        1,
    )
    return image


def clone_lidar_config_with_wide_label_bev(base_cfg, ego_transform, vehicle_actors, margin_m=4.0):
    cfg = json.loads(json.dumps(base_cfg))
    points = []
    for slot in build_parking_slot_specs(base_cfg):
        world_xy = np.asarray(slot["polygon_world"], dtype=np.float32)
        ego_xyz = world_xy_to_ego_xyz(world_xy, ego_transform, z=0.05)
        points.append(ego_xyz[:, :2])

    for actor in vehicle_actors or []:
        try:
            world_points = actor_footprint_world_points(actor)
            ego_points = inverse_transform_points(world_points, ego_transform)
            points.append(ego_points[:, :2])
        except Exception:
            continue

    ego_cfg = base_cfg.get("ego_filter", {})
    points.append(np.asarray([
        [float(ego_cfg.get("x_min", -2.8)), float(ego_cfg.get("y_min", -1.2))],
        [float(ego_cfg.get("x_min", -2.8)), float(ego_cfg.get("y_max", 1.2))],
        [float(ego_cfg.get("x_max", 2.8)), float(ego_cfg.get("y_max", 1.2))],
        [float(ego_cfg.get("x_max", 2.8)), float(ego_cfg.get("y_min", -1.2))],
    ], dtype=np.float32))

    all_points = np.concatenate(points, axis=0)
    margin = float(margin_m)
    resolution = float(base_cfg.get("bev_resolution", 0.1))
    cfg["bev_bounds"] = {
        "x_min": float(math.floor((np.min(all_points[:, 0]) - margin) / resolution) * resolution),
        "x_max": float(math.ceil((np.max(all_points[:, 0]) + margin) / resolution) * resolution),
        "y_min": float(math.floor((np.min(all_points[:, 1]) - margin) / resolution) * resolution),
        "y_max": float(math.ceil((np.max(all_points[:, 1]) + margin) / resolution) * resolution),
        "z_min": float(base_cfg["bev_bounds"].get("z_min", -1.0)),
        "z_max": float(base_cfg["bev_bounds"].get("z_max", 3.0)),
    }
    return cfg


def fill_label_polygon(mask, polygon_xy, cfg, value=1):
    pix = bev_pixels_from_polygon(polygon_xy, cfg)
    cv2.fillPoly(mask, [pix], int(value))


def fill_label_metric_circle(mask, center_xy, radius_m, cfg, value=1):
    """Rasterize a circle by testing BEV cell centers in metric coordinates.

    cv2.fillPoly includes both polygon boundaries and noticeably over-fills a
    pedestrian-sized target at 0.1 m/px.  Cell-center testing keeps the binary
    mask area close to the configured physical area.
    """
    center = np.asarray(center_xy, dtype=np.float32).reshape(2)
    radius = max(0.0, float(radius_m))
    bounds = cfg["bev_bounds"]
    resolution = float(cfg["bev_resolution"])
    h, w = bev_grid_shape(cfg)
    x_min = float(bounds["x_min"])
    y_min = float(bounds["y_min"])

    gx0 = max(0, int(math.floor((float(center[0]) - radius - x_min) / resolution)))
    gx1 = min(
        h - 1,
        int(math.floor((float(center[0]) + radius - x_min) / resolution)),
    )
    gy0 = max(0, int(math.floor((float(center[1]) - radius - y_min) / resolution)))
    gy1 = min(
        w - 1,
        int(math.floor((float(center[1]) + radius - y_min) / resolution)),
    )
    if gx1 < gx0 or gy1 < gy0:
        return

    grid_x = np.arange(gx0, gx1 + 1, dtype=np.int32)
    grid_y = np.arange(gy0, gy1 + 1, dtype=np.int32)
    x_centers = x_min + (grid_x.astype(np.float32) + 0.5) * resolution
    y_centers = y_min + (grid_y.astype(np.float32) + 0.5) * resolution
    dx2 = (x_centers[:, None] - float(center[0])) ** 2
    dy2 = (y_centers[None, :] - float(center[1])) ** 2
    inside = (dx2 + dy2) <= radius * radius + 1e-8
    if not np.any(inside):
        row, col, valid = bev_indices_from_xy(
            np.asarray([center[0]], dtype=np.float32),
            np.asarray([center[1]], dtype=np.float32),
            cfg,
        )
        if bool(valid[0]):
            mask[int(row[0]), int(col[0])] = int(value)
        return

    rows = h - 1 - grid_x
    row_index, col_index = np.nonzero(inside)
    mask[rows[row_index], grid_y[col_index]] = int(value)


def label_gaussian2d(shape, sigma):
    h, w = shape
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    cy = (h - 1) * 0.5
    cx = (w - 1) * 0.5
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * float(sigma) ** 2))


def draw_label_gaussian(heatmap, center_row, center_col, sigma=2.0):
    radius = max(1, int(math.ceil(float(sigma) * 3.0)))
    diameter = radius * 2 + 1
    kernel = label_gaussian2d((diameter, diameter), sigma)
    h, w = heatmap.shape
    row0 = max(0, int(center_row) - radius)
    row1 = min(h, int(center_row) + radius + 1)
    col0 = max(0, int(center_col) - radius)
    col1 = min(w, int(center_col) + radius + 1)
    kr0 = row0 - (int(center_row) - radius)
    kc0 = col0 - (int(center_col) - radius)
    patch = kernel[kr0:kr0 + (row1 - row0), kc0:kc0 + (col1 - col0)]
    heatmap[row0:row1, col0:col1] = np.maximum(heatmap[row0:row1, col0:col1], patch)


def label_cell_center_xy(cell_r, cell_c, cfg, det_grid):
    bounds = cfg["bev_bounds"]
    h, w = bev_grid_shape(cfg)
    resolution = float(cfg["bev_resolution"])
    grid_h = int(det_grid[0])
    grid_w = int(det_grid[1])
    cell_h = h / float(grid_h)
    cell_w = w / float(grid_w)
    row = (float(cell_r) + 0.5) * cell_h
    col = (float(cell_c) + 0.5) * cell_w
    grid_x = (h - 1.0 - row)
    grid_y = col
    x = float(bounds["x_min"]) + (grid_x + 0.5) * resolution
    y = float(bounds["y_min"]) + (grid_y + 0.5) * resolution
    return np.asarray([x, y], dtype=np.float32)


def build_label_targets_npz(objects, cfg, det_grid):
    h, w = bev_grid_shape(cfg)
    grid_h = int(det_grid[0])
    grid_w = int(det_grid[1])
    num_classes = len(CVT_LABEL_CLASSES)
    num_anchors = int(CVT_LABEL_NUM_ANCHORS)
    seg_maps = np.zeros((num_classes, h, w), dtype=np.uint8)
    center_maps = np.zeros((num_classes, h, w), dtype=np.float32)
    objectness = np.zeros(
        (num_anchors, 1, grid_h, grid_w),
        dtype=np.float32,
    )
    class_targets = np.zeros(
        (num_anchors, num_classes, grid_h, grid_w),
        dtype=np.float32,
    )
    corner_targets = np.zeros(
        (num_anchors, 8, grid_h, grid_w),
        dtype=np.float32,
    )
    visibility = np.zeros(
        (num_anchors, 4, grid_h, grid_w),
        dtype=np.float32,
    )
    valid_mask = np.zeros(
        (num_anchors, 1, grid_h, grid_w),
        dtype=np.float32,
    )
    conflict_count = 0
    class_to_idx = {
        name: index
        for index, name in enumerate(CVT_LABEL_CLASSES)
    }
    # Small/dynamic pedestrians get first access to a cell, followed by
    # vehicles and then parking slots.  Dense segmentation/center targets are
    # still written for every object even if all polygon anchors are occupied.
    object_priority = {"pedestrian": 0, "vehicle": 1, "parking": 2}
    ordered_objects = sorted(
        objects,
        key=lambda item: object_priority.get(item.get("class"), 99),
    )

    for obj in ordered_objects:
        cls_idx = class_to_idx.get(obj.get("class"))
        if cls_idx is None or not obj.get("in_bev_range", True):
            continue
        center = np.asarray(obj["center_xy"], dtype=np.float32)
        row, col, valid = bev_indices_from_xy(
            np.asarray([center[0]], dtype=np.float32),
            np.asarray([center[1]], dtype=np.float32),
            cfg,
        )
        if not bool(valid[0]):
            continue
        if obj.get("footprint_shape") == "circle":
            fill_label_metric_circle(
                seg_maps[cls_idx],
                center,
                obj.get(
                    "footprint_radius_m",
                    CVT_PEDESTRIAN_FOOTPRINT_RADIUS_M,
                ),
                cfg,
                1,
            )
        else:
            segmentation_polygon = obj.get(
                "segmentation_polygon_xy",
                obj["polygon_xy"],
            )
            fill_label_polygon(
                seg_maps[cls_idx],
                segmentation_polygon,
                cfg,
                1,
            )
        draw_label_gaussian(center_maps[cls_idx], int(row[0]), int(col[0]), sigma=2.0)
        cell = obj.get("det_cell")
        if cell is None:
            continue
        cell_r, cell_c = int(cell[0]), int(cell[1])
        free_anchor = None
        for anchor_index in range(num_anchors):
            if objectness[anchor_index, 0, cell_r, cell_c] <= 0.0:
                free_anchor = anchor_index
                break
        if free_anchor is None:
            conflict_count += 1
            continue
        objectness[free_anchor, 0, cell_r, cell_c] = 1.0
        valid_mask[free_anchor, 0, cell_r, cell_c] = 1.0
        class_targets[free_anchor, cls_idx, cell_r, cell_c] = 1.0
        cell_xy = label_cell_center_xy(cell_r, cell_c, cfg, det_grid)
        poly = np.asarray(obj["polygon_xy"], dtype=np.float32).reshape((4, 2))
        corner_targets[free_anchor, :, cell_r, cell_c] = (
            (poly - cell_xy.reshape(1, 2)) / 5.0
        ).reshape(-1)
        visibility[free_anchor, :, cell_r, cell_c] = np.asarray(
            obj.get("corner_visibility", [1, 1, 1, 1]),
            dtype=np.float32,
        )

    return {
        "seg_maps": seg_maps,
        "center_maps": center_maps,
        "objectness": objectness,
        "class_targets": class_targets,
        "corner_targets": corner_targets,
        "visibility": visibility,
        "valid_mask": valid_mask,
        "cell_conflict_count": np.asarray([conflict_count], dtype=np.int32),
    }


def label_lidar_obstacle_points(raw_points, lidar_transform, cfg):
    if raw_points is None:
        return np.zeros((0, 4), dtype=np.float32)
    points_ego = lidar_points_to_ego(raw_points, lidar_transform)
    if points_ego.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    bounds = cfg["bev_bounds"]
    ground = cfg.get("ground_filter", {})
    ego_filter = cfg.get("ego_filter", {})
    x = points_ego[:, 0]
    y = points_ego[:, 1]
    z = points_ego[:, 2]
    # P-sample labels use LiDAR only to recover vehicle boxes. Keep the
    # z gate stricter than the regular BEV obstacle map so road/line returns
    # do not create false vehicle detections.
    min_z = max(float(ground.get("min_obstacle_z", 0.05)), 0.25)
    max_z = float(ground.get("max_obstacle_z", 2.5))
    keep = (
        (x >= float(bounds["x_min"])) &
        (x < float(bounds["x_max"])) &
        (y >= float(bounds["y_min"])) &
        (y < float(bounds["y_max"])) &
        (z >= min_z) &
        (z <= max_z)
    )
    if ego_filter.get("enabled", False):
        ego_mask = (
            (x >= float(ego_filter.get("x_min", -2.8))) &
            (x <= float(ego_filter.get("x_max", 2.8))) &
            (y >= float(ego_filter.get("y_min", -1.2))) &
            (y <= float(ego_filter.get("y_max", 1.2))) &
            (z >= float(ego_filter.get("z_min", -0.5))) &
            (z <= float(ego_filter.get("z_max", 1.8)))
        )
        keep &= ~ego_mask
    return points_ego[keep]


def points_inside_polygon_xy(points_xy, polygon_xy):
    pts = np.asarray(points_xy, dtype=np.float32).reshape((-1, 2))
    poly = np.asarray(polygon_xy, dtype=np.float32).reshape((-1, 2))
    if pts.size == 0 or poly.shape[0] < 3:
        return np.zeros((pts.shape[0],), dtype=bool)
    x_min, y_min = np.min(poly, axis=0)
    x_max, y_max = np.max(poly, axis=0)
    rough = (
        (pts[:, 0] >= x_min) & (pts[:, 0] <= x_max) &
        (pts[:, 1] >= y_min) & (pts[:, 1] <= y_max)
    )
    mask = np.zeros((pts.shape[0],), dtype=bool)
    for idx in np.where(rough)[0]:
        mask[idx] = cv2.pointPolygonTest(poly, (float(pts[idx, 0]), float(pts[idx, 1])), False) >= 0.0
    return mask


def vehicle_overlaps_slot_ego(vehicle_obj, slot_polygon_xy):
    if vehicle_obj.get("class") != "vehicle":
        return False
    try:
        vehicle_poly = np.asarray(vehicle_obj["polygon_xy"], dtype=np.float32)
        center = np.asarray(vehicle_obj["center_xy"], dtype=np.float32)
        return (
            point_in_polygon_xy(center, slot_polygon_xy) or
            convex_polygon_overlap_area(vehicle_poly, slot_polygon_xy) > 0.02 or
            polygon_min_distance_xy(vehicle_poly, slot_polygon_xy) <= 0.15
        )
    except Exception:
        return False


def build_lidar_vehicle_object(slot_obj, slot_points, cfg, det_grid):
    pts = np.asarray(slot_points, dtype=np.float32)
    if pts.shape[0] < 3:
        return None
    poly = np.asarray(slot_obj["polygon_xy"], dtype=np.float32).reshape((4, 2))
    c0, c1, _, c3 = poly
    right_axis = c1 - c0
    forward_axis = c3 - c0
    right_norm = float(np.linalg.norm(right_axis))
    forward_norm = float(np.linalg.norm(forward_axis))
    if right_norm <= 1e-6 or forward_norm <= 1e-6:
        return None
    right_axis = right_axis / right_norm
    forward_axis = forward_axis / forward_norm
    center = np.mean(poly, axis=0)
    rel = pts[:, :2] - center.reshape(1, 2)
    f = rel.dot(forward_axis)
    r = rel.dot(right_axis)
    half_l = forward_norm * 0.5
    half_w = right_norm * 0.5
    raw_f_span = float(np.max(f) - np.min(f))
    raw_r_span = float(np.max(r) - np.min(r))
    z_min = float(np.min(pts[:, 2]))
    z_max = float(np.max(pts[:, 2]))
    z_span = float(z_max - z_min)
    long_span = max(raw_f_span, raw_r_span)
    short_span = min(raw_f_span, raw_r_span)
    if pts.shape[0] < 32:
        return None
    if z_span < 0.25 or long_span < 0.75:
        return None
    if long_span > 5.8 and short_span < 0.55:
        return None
    pad = 0.35
    f_min = max(-half_l, float(np.min(f)) - pad)
    f_max = min(half_l, float(np.max(f)) + pad)
    r_min = max(-half_w, float(np.min(r)) - pad)
    r_max = min(half_w, float(np.max(r)) + pad)
    if f_max - f_min < 1.2:
        mid = 0.5 * (f_min + f_max)
        f_min = max(-half_l, mid - 0.6)
        f_max = min(half_l, mid + 0.6)
    if r_max - r_min < 0.8:
        mid = 0.5 * (r_min + r_max)
        r_min = max(-half_w, mid - 0.4)
        r_max = min(half_w, mid + 0.4)
    corners = np.stack([
        center + forward_axis * f_min + right_axis * r_min,
        center + forward_axis * f_min + right_axis * r_max,
        center + forward_axis * f_max + right_axis * r_max,
        center + forward_axis * f_max + right_axis * r_min,
    ], axis=0).astype(np.float32)
    center_xy = np.mean(corners, axis=0).astype(np.float32)
    polygon_ego_xyz = np.concatenate(
        [corners, np.full((4, 1), z_min, dtype=np.float32)],
        axis=1,
    )
    projection_ego_xyz = np.concatenate([
        np.concatenate([corners, np.full((4, 1), z_min, dtype=np.float32)], axis=1),
        np.concatenate([corners, np.full((4, 1), z_max, dtype=np.float32)], axis=1),
    ], axis=0)
    return {
        "id": "lidarveh_{}".format(str(slot_obj["id"]).replace("+", "p").replace("-", "m")),
        "type_id": "lidar_obstacle_cluster",
        "class": "vehicle",
        "occupied": True,
        "lidar_fallback": True,
        "in_bev_range": bool(slot_obj.get("in_bev_range", True)),
        "center_xy": center_xy,
        "yaw_ego_deg": float(slot_obj.get("yaw_ego_deg", 0.0)),
        "polygon_xy": corners,
        "polygon_ego_xyz": polygon_ego_xyz,
        "projection_ego_xyz": projection_ego_xyz.astype(np.float32),
        "corner_visibility": [1, 1, 1, 1],
        "det_cell": detection_cell_from_xy(center_xy[0], center_xy[1], cfg, det_grid),
        "lidar_point_count": int(pts.shape[0]),
        "lidar_z_min": float(z_min),
        "lidar_z_max": float(z_max),
        "lidar_raw_forward_span": float(raw_f_span),
        "lidar_raw_lateral_span": float(raw_r_span),
    }


def add_lidar_vehicle_boxes_from_slots(objects, lidar_points_ego, cfg, det_grid, min_points=32, min_top_z=0.45):
    pts = np.asarray(lidar_points_ego, dtype=np.float32)
    if pts.size == 0:
        return objects, {"enabled": True, "point_count": 0, "vehicle_box_count": 0}
    result = list(objects)
    candidates = []

    for obj in result:
        if obj.get("class") != "parking" or not obj.get("in_bev_range", True):
            continue
        mask = points_inside_expanded_slot_xy(
            pts[:, :2],
            obj["polygon_xy"],
            forward_margin=0.35,
            lateral_margin=0.15,
        )
        slot_points = pts[mask]
        if slot_points.shape[0] < int(min_points):
            continue
        max_z = float(np.max(slot_points[:, 2]))
        if max_z < float(min_top_z):
            continue
        lidar_vehicle = build_lidar_vehicle_object(obj, slot_points, cfg, det_grid)
        if lidar_vehicle is not None:
            lidar_vehicle["lidar_roi_slot_id"] = obj["id"]
            candidates.append(lidar_vehicle)

    selected = []
    for cand in sorted(candidates, key=lambda item: int(item.get("lidar_point_count", 0)), reverse=True):
        cand_poly = np.asarray(cand["polygon_xy"], dtype=np.float32)
        cand_area = max(polygon_area_xy(cand_poly), 1e-6)
        cand_center = np.asarray(cand["center_xy"], dtype=np.float32)
        duplicate = False
        for prev in selected:
            prev_poly = np.asarray(prev["polygon_xy"], dtype=np.float32)
            prev_area = max(polygon_area_xy(prev_poly), 1e-6)
            overlap = convex_polygon_overlap_area(cand_poly, prev_poly)
            center_dist = float(np.linalg.norm(cand_center - np.asarray(prev["center_xy"], dtype=np.float32)))
            if overlap / max(min(cand_area, prev_area), 1e-6) > 0.25 or center_dist < 0.9:
                duplicate = True
                break
        if not duplicate:
            selected.append(cand)

    result.extend(selected)

    return result, {
        "enabled": True,
        "point_count": int(pts.shape[0]),
        "vehicle_box_count": int(len(selected)),
        "candidate_vehicle_box_count": int(len(candidates)),
        "min_points": int(min_points),
        "min_top_z": float(min_top_z),
        "source": "lidar_points_in_parking_slot_roi",
    }


def apply_lidar_slot_occupancy(objects, lidar_points_ego, cfg, det_grid, min_points=32, min_top_z=0.45):
    return add_lidar_vehicle_boxes_from_slots(
        objects,
        lidar_points_ego,
        cfg,
        det_grid,
        min_points=min_points,
        min_top_z=min_top_z,
    )


def filter_lidar_vehicle_and_available_slots(objects):
    """Keep CARLA vehicle boxes and available parking slots for P samples.

    LiDAR raw points are still saved and summarized, but LiDAR-only vehicle
    boxes are not used for the final debug/target objects because poles and
    neighboring cars can bleed into a free slot ROI.
    """
    lidar_vehicles = [
        obj for obj in objects
        if obj.get("class") == "vehicle" and obj.get("lidar_fallback", False)
    ]
    vehicle_objects = [
        obj for obj in objects
        if obj.get("class") == "vehicle" and not obj.get("lidar_fallback", False)
    ]
    pedestrian_objects = [
        obj for obj in objects
        if obj.get("class") == "pedestrian"
    ]
    vehicle_mode = "carla_vehicle_boxes_only_lidar_ignored"

    carla_available_slots = [
        obj for obj in objects
        if obj.get("class") == "parking" and not bool(obj.get("occupied", False))
    ]
    # Parking availability comes from the CARLA slot/vehicle layout, not LiDAR.
    # LiDAR boxes are drawn as separate vehicle evidence only. Do not remove a
    # CARLA-free slot just because a LiDAR box touches it; nearby parked cars can
    # bleed slightly into the slot ROI and would hide valid free spaces.
    available_slots = carla_available_slots
    return pedestrian_objects + vehicle_objects + available_slots, {
        "mode": "lidar_vehicle_boxes_plus_available_slots",
        "vehicle_mode": vehicle_mode,
        "input_object_count": int(len(objects)),
        "carla_available_slot_count": int(len(carla_available_slots)),
        "available_slot_count": int(len(available_slots)),
        "lidar_blocked_available_slot_count": 0,
        "vehicle_box_count": int(len(vehicle_objects)),
        "pedestrian_box_count": int(len(pedestrian_objects)),
        "lidar_vehicle_box_count": int(len(lidar_vehicles)),
        "ignored_lidar_vehicle_box_count": int(len(lidar_vehicles)),
        "hidden_occupied_slot_count": int(sum(
            1 for obj in objects
            if obj.get("class") == "parking" and bool(obj.get("occupied", False))
        )),
    }


def write_json_file(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def make_manual_cvt_sample_dirs(
    scene_dir,
    include_debug=True,
    include_lidar=True,
):
    rel_dirs = ["calib", "labels", "targets", "meta", "slot_map"]
    if include_debug:
        rel_dirs.append("debug_vis")
    if include_lidar:
        rel_dirs.append("lidar/raw")
    for name in AVM_CONFIGS:
        rel_dirs.append(os.path.join("images", name))
        if include_debug:
            rel_dirs.append(os.path.join("debug_vis", "projection", name))
    for rel in rel_dirs:
        os.makedirs(os.path.join(scene_dir, rel), exist_ok=True)


def save_label_overview(scene_dir, fname):
    imgs = []
    for cam in ("front", "rear", "left", "right"):
        path = os.path.join(scene_dir, "debug_vis", "projection", cam, fname + ".png")
        im = cv2.imread(path)
        if im is None:
            im = cv2.imread(os.path.join(scene_dir, "images", cam, fname + ".png"))
        if im is None:
            im = np.zeros((AVM_HEIGHT, AVM_WIDTH, 3), dtype=np.uint8)
        im = cv2.resize(im, (AVM_WIDTH, AVM_HEIGHT))
        cv2.putText(im, cam.upper(), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        imgs.append(im)
    bev = cv2.imread(os.path.join(scene_dir, "debug_vis", fname + "_bev.png"))
    if bev is None:
        bev = np.zeros((AVM_WIDTH, AVM_WIDTH, 3), dtype=np.uint8)
    bev = cv2.resize(bev, (AVM_WIDTH, AVM_WIDTH), interpolation=cv2.INTER_NEAREST)
    cv2.putText(bev, "BEV LABEL DEBUG", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    blank = np.zeros_like(bev)
    out = np.vstack([
        np.hstack([imgs[0], imgs[1]]),
        np.hstack([imgs[2], imgs[3]]),
        np.hstack([bev, blank]),
    ])
    cv2.imwrite(os.path.join(scene_dir, "debug_vis", fname + "_overview.png"), out)


def project_ego_points_to_camera_pixels(points_ego_xyz, camera_transform):
    points = np.asarray(points_ego_xyz, dtype=np.float32).reshape((-1, 3))
    if points.size == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool), np.zeros(0)
    points_cam = inverse_transform_points(points, camera_transform)
    forward = points_cam[:, 0]
    right = points_cam[:, 1]
    up = points_cam[:, 2]
    f = float(AVM_WIDTH) / (2.0 * math.tan(math.radians(float(AVM_FOV)) / 2.0))
    u = float(AVM_WIDTH) * 0.5 + f * right / np.maximum(forward, 1e-6)
    v = float(AVM_HEIGHT) * 0.5 - f * up / np.maximum(forward, 1e-6)
    valid = (
        (forward > 0.05) &
        (u >= 0.0) & (u < float(AVM_WIDTH)) &
        (v >= 0.0) & (v < float(AVM_HEIGHT))
    )
    return u, v, valid, forward


def project_world_points_to_camera_pixels(points_world_xyz, camera_transform, width, height, fov_deg):
    points = np.asarray(points_world_xyz, dtype=np.float32).reshape((-1, 3))
    if points.size == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool), np.zeros(0)
    points_cam = inverse_transform_points(points, camera_transform)
    forward = points_cam[:, 0]
    right = points_cam[:, 1]
    up = points_cam[:, 2]
    f = float(width) / (2.0 * math.tan(math.radians(float(fov_deg)) / 2.0))
    u = float(width) * 0.5 + f * right / np.maximum(forward, 1e-6)
    v = float(height) * 0.5 - f * up / np.maximum(forward, 1e-6)
    valid = (
        (forward > 0.05) &
        (u >= 0.0) & (u < float(width)) &
        (v >= 0.0) & (v < float(height))
    )
    return u, v, valid, forward


def render_label_projection_overlay(image_rgb, objects, camera_transform):
    if image_rgb is None:
        return None
    overlay = legacy_camera_frame_to_standard_bgr(image_rgb)
    draw_objects = sorted(objects, key=lambda item: 1 if item.get("class") == "parking" else 0)
    for obj in draw_objects:
        cls = obj.get("class")
        if cls == "parking":
            color = (40, 60, 240) if obj.get("occupied") else (60, 220, 60)
        elif cls == "pedestrian":
            color = (255, 60, 255)
        else:
            color = (255, 180, 40)
        projection_points = obj.get("projection_ego_xyz", obj["polygon_ego_xyz"])
        u, v, valid, _ = project_ego_points_to_camera_pixels(projection_points, camera_transform)
        pts = [(int(round(u[i])), int(round(v[i]))) if valid[i] else None for i in range(len(valid))]
        for i, pt in enumerate(pts):
            if pt is None:
                continue
            cv2.circle(overlay, pt, 4, color, -1)
            cv2.putText(overlay, str(i), (pt[0] + 4, pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
        if len(pts) == 8:
            edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ]
        else:
            edges = [(i, (i + 1) % len(pts)) for i in range(len(pts))]
        for i0, i1 in edges:
            p0 = pts[i0]
            p1 = pts[i1]
            if p0 is not None and p1 is not None:
                cv2.line(overlay, p0, p1, color, 2, cv2.LINE_AA)
        valid_pts = [p for p in pts if p is not None]
        if valid_pts:
            label_pt = valid_pts[0]
            cv2.putText(overlay, obj["id"], (label_pt[0] + 6, label_pt[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    return overlay


def save_label_debug_visualizations(
    session_dir,
    fname,
    avm_arrays,
    vehicle_transform,
    parked_vehicles,
    cfg,
    maps,
    target,
    debug,
    camera_configs=None,
    static_vehicle_objects=None,
    objects_override=None,
):
    camera_configs = camera_configs or AVM_CONFIGS
    det_grid = debug.get("det_grid", [16, 16])
    if len(det_grid) != 2:
        det_grid = [16, 16]
    if objects_override is not None:
        objects = objects_override
    else:
        objects = build_label_debug_objects(
            vehicle_transform,
            parked_vehicles,
            cfg,
            det_grid,
            static_vehicle_objects=static_vehicle_objects,
        )
    debug_dir = os.path.join(session_dir, "debug_vis")
    if debug.get("save_label_json", False):
        payload = {
            "frame": fname,
            "coordinate": {
                "type": "ego_vehicle",
                "x_axis": "forward",
                "y_axis": "right",
                "unit": "meter",
            },
            "det_grid": [int(det_grid[0]), int(det_grid[1])],
            "objects": label_debug_json(objects),
        }
        with open(os.path.join(debug_dir, fname + "_labels.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    if debug.get("save_label_bev", False):
        bev = render_label_debug_bev(objects, maps, target, cfg, det_grid)
        cv2.imwrite(os.path.join(debug_dir, fname + "_bev.png"), bev)
    if debug.get("save_label_projection", False):
        for cam, (loc, rot) in camera_configs.items():
            overlay = render_label_projection_overlay(
                avm_arrays.get(cam),
                objects,
                carla.Transform(loc, rot),
            )
            if overlay is not None:
                cv2.imwrite(os.path.join(debug_dir, "projection", cam, fname + ".png"), overlay)


def update_topdown_camera(camera, vehicle):
    transform = vehicle.get_transform()
    loc = transform.location
    camera.set_transform(carla.Transform(
        carla.Location(x=loc.x, y=loc.y, z=loc.z + TOPDOWN_HEIGHT),
        carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0)))


def topdown_camera_transform_from_vehicle(vehicle):
    transform = vehicle.get_transform()
    loc = transform.location
    return carla.Transform(
        carla.Location(x=loc.x, y=loc.y, z=loc.z + TOPDOWN_HEIGHT),
        carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0),
    )


def topdown_pixel_to_world_xyz(px, py, camera_transform, width, height, fov_deg, ground_z=0.0):
    if camera_transform is None:
        return None
    f = float(width) / (2.0 * math.tan(math.radians(float(fov_deg)) / 2.0))
    right = (float(px) - float(width) * 0.5) / max(f, 1e-6)
    up = -(float(py) - float(height) * 0.5) / max(f, 1e-6)
    local_ray_point = np.asarray([[1.0, right, up]], dtype=np.float32)
    origin = np.asarray([
        float(camera_transform.location.x),
        float(camera_transform.location.y),
        float(camera_transform.location.z),
    ], dtype=np.float32)
    ray_point_world = transform_points(local_ray_point, camera_transform)[0]
    direction = ray_point_world - origin
    if abs(float(direction[2])) < 1e-6:
        return None
    t = (float(ground_z) - float(origin[2])) / float(direction[2])
    if t <= 0.0:
        return None
    world = origin + direction * float(t)
    return float(world[0]), float(world[1]), float(world[2])


def topdown_mouse_callback(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    camera_transform = TOPDOWN_CLICK_STATE.get("camera_transform")
    width = int(TOPDOWN_CLICK_STATE.get("width", TOPDOWN_SIZE))
    height = int(TOPDOWN_CLICK_STATE.get("height", TOPDOWN_SIZE))
    source_x = int(x)
    source_y = int(y)
    if TOPDOWN_CLICK_STATE.get("flip_horizontal", False):
        source_x = max(0, min(width - 1, width - 1 - source_x))
    if TOPDOWN_CLICK_STATE.get("flip_vertical", False):
        source_y = max(0, min(height - 1, height - 1 - source_y))
    world_xyz = topdown_pixel_to_world_xyz(
        source_x,
        source_y,
        camera_transform,
        width,
        height,
        TOPDOWN_FOV,
        TOPDOWN_CLICK_STATE.get("ground_z", TOPDOWN_CLICK_GROUND_Z),
    )
    if world_xyz is None:
        return
    wx, wy, wz = world_xyz
    TOPDOWN_CLICK_STATE["last_click"] = {
        "pixel_x": int(x),
        "pixel_y": int(y),
        "source_pixel_x": int(source_x),
        "source_pixel_y": int(source_y),
        "world_x": float(wx),
        "world_y": float(wy),
        "world_z": float(wz),
        "flip_vertical": bool(TOPDOWN_CLICK_STATE.get("flip_vertical", False)),
        "flip_horizontal": bool(TOPDOWN_CLICK_STATE.get("flip_horizontal", False)),
    }
    print("[TOPDOWN CLICK] pixel=({}, {}) source=({}, {}) flip_v={} flip_h={} world=({:.3f}, {:.3f}, {:.3f})".format(
        int(x),
        int(y),
        int(source_x),
        int(source_y),
        int(TOPDOWN_CLICK_STATE.get("flip_vertical", False)),
        int(TOPDOWN_CLICK_STATE.get("flip_horizontal", False)),
        float(wx),
        float(wy),
        float(wz),
    ))


def put_topdown_debug_text(image, text, pt, color, scale=0.38):
    x, y = int(pt[0]), int(pt[1])
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_topdown_world_polygon(
    image,
    polygon_world_xy,
    camera_transform,
    color,
    label=None,
    z=0.08,
    thickness=2,
    fill_alpha=0.0,
):
    try:
        poly = np.asarray(polygon_world_xy, dtype=np.float32).reshape((-1, 2))
    except Exception:
        return False
    if poly.shape[0] < 2 or not np.all(np.isfinite(poly)):
        return False
    h, w = image.shape[:2]
    xyz = np.concatenate(
        [poly, np.full((poly.shape[0], 1), float(z), dtype=np.float32)],
        axis=1,
    )
    u, v, valid, forward = project_world_points_to_camera_pixels(
        xyz,
        camera_transform,
        w,
        h,
        TOPDOWN_FOV,
    )
    finite_forward = (forward > 0.05) & np.isfinite(u) & np.isfinite(v)
    if not np.any(finite_forward):
        return False

    pts = np.stack([u, v], axis=1)
    if fill_alpha > 0.0 and int(np.count_nonzero(valid)) == poly.shape[0] and poly.shape[0] >= 3:
        fill_pts = np.round(pts).astype(np.int32)
        overlay = image.copy()
        cv2.fillPoly(overlay, [fill_pts], color)
        cv2.addWeighted(overlay, float(fill_alpha), image, 1.0 - float(fill_alpha), 0.0, dst=image)

    rect = (0, 0, int(w), int(h))
    drawn = False
    for i in range(poly.shape[0]):
        j = (i + 1) % poly.shape[0]
        if not (finite_forward[i] and finite_forward[j]):
            continue
        p0 = (int(round(pts[i, 0])), int(round(pts[i, 1])))
        p1 = (int(round(pts[j, 0])), int(round(pts[j, 1])))
        ok, cp0, cp1 = cv2.clipLine(rect, p0, p1)
        if ok:
            cv2.line(image, cp0, cp1, color, int(thickness), cv2.LINE_AA)
            drawn = True

    for i in np.where(valid)[0]:
        p = (int(round(pts[i, 0])), int(round(pts[i, 1])))
        cv2.circle(image, p, 3, color, -1, cv2.LINE_AA)

    if label and drawn:
        center = np.mean(poly, axis=0, dtype=np.float32).reshape(1, 2)
        center_xyz = np.asarray([[center[0, 0], center[0, 1], float(z)]], dtype=np.float32)
        cu, cv, cvalid, _ = project_world_points_to_camera_pixels(
            center_xyz,
            camera_transform,
            w,
            h,
            TOPDOWN_FOV,
        )
        if bool(cvalid[0]):
            put_topdown_debug_text(image, label, (int(cu[0]) + 4, int(cv[0]) - 4), color)
        else:
            valid_pts = np.where(valid)[0]
            if valid_pts.size > 0:
                idx = int(valid_pts[0])
                put_topdown_debug_text(image, label, (int(pts[idx, 0]) + 4, int(pts[idx, 1]) - 4), color)
    return drawn


def ego_bev_bounds_world_polygon(ego_transform, cfg):
    bounds = cfg.get("bev_bounds", {})
    x_min = float(bounds.get("x_min", -10.0))
    x_max = float(bounds.get("x_max", 10.0))
    y_min = float(bounds.get("y_min", -10.0))
    y_max = float(bounds.get("y_max", 10.0))
    ego_xy = np.asarray([
        [x_min, y_min],
        [x_min, y_max],
        [x_max, y_max],
        [x_max, y_min],
    ], dtype=np.float32)
    ego_xyz = np.concatenate(
        [ego_xy, np.full((ego_xy.shape[0], 1), 0.10, dtype=np.float32)],
        axis=1,
    )
    return transform_points(ego_xyz, ego_transform)[:, :2]


def get_topdown_static_vehicle_objects(collector):
    if collector is None:
        return []
    if not hasattr(collector, "_topdown_static_vehicle_objects"):
        try:
            collector._topdown_static_vehicle_objects = collect_static_car_environment_objects(
                getattr(collector, "world", None),
                ego_transform=None,
                cfg=getattr(collector, "lidar_config", LIDAR_CONFIG),
            )
        except Exception:
            collector._topdown_static_vehicle_objects = []
    return collector._topdown_static_vehicle_objects


def draw_topdown_label_overlay(view, vehicle, collector):
    if vehicle is None or collector is None:
        return
    try:
        cfg = getattr(collector, "lidar_config", LIDAR_CONFIG)
        world = getattr(collector, "world", None)
        ego_transform = vehicle.get_transform()
        camera_transform = topdown_camera_transform_from_vehicle(vehicle)
        static_vehicle_objects = get_topdown_static_vehicle_objects(collector)
        label_vehicle_actors = collect_parking_label_vehicle_actors(
            world,
            ego_actor=vehicle,
            parked_vehicles=getattr(collector, "parked_vehicles", []),
            cfg=cfg,
            ego_transform=ego_transform,
            include_ego_bev_actors=True,
        )
        label_objects = build_label_debug_objects(
            ego_transform,
            label_vehicle_actors,
            cfg,
            [16, 16],
            include_out_of_bev=True,
            static_vehicle_objects=static_vehicle_objects,
        )
        slot_status = {
            obj.get("id"): bool(obj.get("occupied", False))
            for obj in label_objects
            if obj.get("class") == "parking"
        }

        for slot in build_parking_slot_specs(cfg):
            slot_id = slot["slot_id"]
            occupied = bool(slot_status.get(slot_id, False))
            if occupied:
                continue
            color = (60, 230, 60)
            label = "{} free".format(slot_id)
            draw_topdown_world_polygon(
                view,
                slot["polygon_world"],
                camera_transform,
                color,
                label=label,
                z=0.16,
                thickness=2,
                fill_alpha=0.10,
            )

        for actor in label_vehicle_actors:
            try:
                poly = actor_footprint_world_points(actor)[:, :2]
                draw_topdown_world_polygon(
                    view,
                    poly,
                    camera_transform,
                    (255, 180, 40),
                    label="veh_{}".format(int(actor.id)),
                    z=0.22,
                    thickness=2,
                    fill_alpha=0.08,
                )
            except Exception:
                continue

        for obj in static_vehicle_objects:
            try:
                poly = environment_object_footprint_world_points(obj)[:, :2]
                draw_topdown_world_polygon(
                    view,
                    poly,
                    camera_transform,
                    (255, 130, 20),
                    label="envcar_{}".format(str(getattr(obj, "id", ""))[-4:]),
                    z=0.24,
                    thickness=2,
                    fill_alpha=0.06,
                )
            except Exception:
                continue

        h = view.shape[0]
        put_topdown_debug_text(
            view,
            "overlay: green=available slot  blue=vehicle box",
            (12, h - 16),
            (230, 255, 230),
            scale=0.46,
        )
    except Exception as exc:
        if not getattr(collector, "_topdown_overlay_error_printed", False):
            print("[Topdown overlay skipped] {}".format(exc))
            collector._topdown_overlay_error_printed = True


def show_topdown_window(
    buffer,
    vehicle,
    collector,
    control,
    weather_name="Unknown",
    weather_settle_ticks=0,
):
    if buffer is None:
        cv2.waitKey(1)
        return
    view = legacy_camera_frame_to_display_bgr(buffer)
    h, w = view.shape[:2]
    TOPDOWN_CLICK_STATE["camera_transform"] = topdown_camera_transform_from_vehicle(vehicle)
    TOPDOWN_CLICK_STATE["width"] = int(w)
    TOPDOWN_CLICK_STATE["height"] = int(h)
    TOPDOWN_CLICK_STATE["ground_z"] = TOPDOWN_CLICK_GROUND_Z
    TOPDOWN_CLICK_STATE["flip_vertical"] = bool(TOPDOWN_VIEW_STATE.get("flip_vertical", False))
    TOPDOWN_CLICK_STATE["flip_horizontal"] = bool(TOPDOWN_VIEW_STATE.get("flip_horizontal", False))
    if not TOPDOWN_CLICK_STATE.get("callback_set", False):
        cv2.namedWindow(TOPDOWN_WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(TOPDOWN_WINDOW_NAME, topdown_mouse_callback)
        TOPDOWN_CLICK_STATE["callback_set"] = True
    if TOPDOWN_OVERLAY_ENABLED:
        draw_topdown_label_overlay(view, vehicle, collector)
    flip_vertical = bool(TOPDOWN_VIEW_STATE.get("flip_vertical", False))
    flip_horizontal = bool(TOPDOWN_VIEW_STATE.get("flip_horizontal", False))
    if flip_vertical and flip_horizontal:
        view = cv2.flip(view, -1)
    elif flip_vertical:
        view = cv2.flip(view, 0)
    elif flip_horizontal:
        view = cv2.flip(view, 1)
    transform = vehicle.get_transform()
    lines = [
        "TOPDOWN | SAVE:{} | {} | {} | FLIP:{}".format(
            collector.side,
            "REC NOW:{}".format(collector.frame_idx) if collector.recording else "STANDBY",
            saved_recording_frame_count_text(collector),
            "180" if flip_vertical and flip_horizontal else ("ON" if flip_vertical or flip_horizontal else "OFF")),
        "WEATHER:{}{} | C=next Shift+C=previous".format(
            weather_name,
            " settling:{}".format(int(weather_settle_ticks))
            if int(weather_settle_ticks) > 0 else "",
        ),
        "pos=({:.2f},{:.2f}) yaw={:.1f} steer={:+.2f} th={:.2f} rev={}".format(
            transform.location.x,
            transform.location.y,
            transform.rotation.yaw,
            control.steer,
            control.throttle,
            int(control.reverse)),
        "1=L  2=R  7=flip  C=weather  R=start/stop continuous recording  T=discard current run",
    ]
    last_click = TOPDOWN_CLICK_STATE.get("last_click")
    if last_click is not None:
        lines.append("click world=({:.3f},{:.3f}) pixel=({},{})".format(
            float(last_click["world_x"]),
            float(last_click["world_y"]),
            int(last_click["pixel_x"]),
            int(last_click["pixel_y"]),
        ))
    for i, line in enumerate(lines):
        y = 26 + i * 24
        cv2.putText(view, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(view, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 255, 230), 1, cv2.LINE_AA)
    cv2.drawMarker(view, (w // 2, h // 2), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.imshow(TOPDOWN_WINDOW_NAME, view)
    cv2.waitKey(1)


def _legacy_spawn_parked_vehicles_fixed_layout(world, bp_lib):
    """
    목표 주차칸(PARKING_GOAL_X/Y)은 비워두고 주변 주차칸에 정적 차량을 배치한다.
    CARLA 기본 맵은 주차선 슬롯 좌표를 직접 제공하지 않으므로 목표칸 중심과
    슬롯 간격을 기준으로 인접 칸 중심을 채우고, 필요하면 뒷줄도 함께 채운다.
    """
    if not FILL_PARKING_SPOTS:
        return []

    blueprints = []
    for pattern in PARKED_VEHICLE_FILTERS:
        found = bp_lib.filter(pattern)
        if found:
            blueprints.append(found[0])
    if not blueprints:
        blueprints = list(bp_lib.filter("vehicle.*"))

    slot_axis_rad = math.radians(PARKED_SLOT_AXIS_YAW)
    slot_dx = math.cos(slot_axis_rad)
    slot_dy = math.sin(slot_axis_rad)
    forward_rad = math.radians(PARKING_GOAL_YAW)
    forward_dx = math.cos(forward_rad)
    forward_dy = math.sin(forward_rad)
    slot_specs = []
    rows = (
        ("front", 0.0, PARKING_GOAL_YAW, PARKED_SLOT_OFFSETS),
        ("back", PARKED_BACK_ROW_OFFSET_M, PARKING_GOAL_YAW + 180.0, PARKED_BACK_ROW_OFFSETS),
    )
    for row_name, row_forward_offset, row_yaw, offsets in rows:
        for offset in offsets:
            slot_specs.append((row_name, row_forward_offset, row_yaw, offset))

    parked = []

    for i, (row_name, row_forward_offset, row_yaw, offset) in enumerate(slot_specs):
        if offset == 0:
            continue
        slot_distance = (
            PARKED_SLOT_SPACING_M * offset
            + math.copysign(PARKED_SLOT_OUTWARD_NUDGE_M, offset)
        )
        if row_name == "back" and offset <= -1:
            slot_distance += PARKED_BACK_ROW_LEFT_RIGHT_NUDGE_M
            slot_distance -= PARKED_BACK_ROW_LEFT_EXTRA_GAP_M * abs(offset + 1)
        if offset > 0:
            slot_distance += PARKED_RIGHT_SIDE_NUDGE_M
        x = PARKING_GOAL_X + forward_dx * row_forward_offset + slot_dx * slot_distance
        y = PARKING_GOAL_Y + forward_dy * row_forward_offset + slot_dy * slot_distance
        bp = blueprints[i % len(blueprints)]
        if bp.has_attribute("role_name"):
            bp.set_attribute("role_name", "parked_obstacle")
        if bp.has_attribute("color"):
            colors = bp.get_attribute("color").recommended_values
            if colors:
                bp.set_attribute("color", colors[i % len(colors)])

        target_transform = carla.Transform(
            carla.Location(x=x, y=y, z=PARKED_Z),
            carla.Rotation(yaw=row_yaw)
        )
        actor = world.try_spawn_actor(bp, target_transform)
        forced = False
        if actor is None and FORCE_FAILED_PARKED_SPAWN:
            staging_transform = carla.Transform(
                carla.Location(x=x, y=y, z=PARKED_Z + 20.0 + i * 2.0),
                carla.Rotation(yaw=row_yaw)
            )
            actor = world.try_spawn_actor(bp, staging_transform)
            if actor is not None:
                actor.set_simulate_physics(False)
                actor.set_transform(target_transform)
                forced = True
        if actor is None:
            print(f"[주차 차량 실패] row={row_name} offset={offset}  중심=({x:.2f}, {y:.2f})")
            continue
        actor.set_simulate_physics(False)
        actor.set_autopilot(False)
        actor.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
        parked.append(actor)
        spawn_mode = "강제" if forced else "정상"
        print(
            f"[주차 차량:{spawn_mode}] {actor.type_id}  row={row_name} "
            f"offset={offset}  중심=({x:.2f}, {y:.2f}) yaw={row_yaw:.1f}"
        )

    print(
        f"[주차장 구성] 목표칸 ({PARKING_GOAL_X}, {PARKING_GOAL_Y}) 제외, "
        f"slot_axis={PARKED_SLOT_AXIS_YAW:.1f}deg, 차량 {len(parked)}대 배치"
    )
    return parked


def spawn_fixed_inference_parked_vehicles(world, bp_lib):
    """Restore the deterministic Town05 layout used by the CVT inference UI.

    Dataset collection intentionally randomizes occupancy, pose jitter and
    vehicle direction. Live planner comparison must instead keep the original
    scene fixed across restarts so only the selected planner changes.
    """

    # The live inference entry point enables synchronous mode before creating
    # the scene.  The legacy layout intentionally uses individual
    # try_spawn_actor calls, which can wait forever when Town05 is still at
    # frame zero.  Spawn this deterministic startup scene in asynchronous mode
    # and restore the caller's exact settings immediately afterwards.
    original_settings = world.get_settings()
    restore_synchronous_mode = bool(original_settings.synchronous_mode)
    if restore_synchronous_mode:
        spawn_settings = world.get_settings()
        spawn_settings.synchronous_mode = False
        world.apply_settings(spawn_settings)
    try:
        parked = _legacy_spawn_parked_vehicles_fixed_layout(world, bp_lib)
    finally:
        if restore_synchronous_mode:
            world.apply_settings(original_settings)
    print(
        "[PARKED INFERENCE FIXED] cars={} goal=({:.2f},{:.2f})".format(
            len(parked), PARKING_GOAL_X, PARKING_GOAL_Y
        )
    )
    return parked


def parked_vehicle_blueprints(bp_lib):
    """Return varied four-wheel blueprints suitable for parking stalls."""
    blueprints = []
    seen = set()
    for pattern in PARKED_VEHICLE_FILTERS:
        for blueprint in bp_lib.filter(pattern):
            blueprint_id = str(blueprint.id)
            if blueprint_id not in seen:
                blueprints.append(blueprint)
                seen.add(blueprint_id)
    if not blueprints:
        blueprints = list(bp_lib.filter("vehicle.*"))
    return blueprints


def select_random_parked_slots(slots, previous_signature=None, rng=None):
    """Select a bounded random occupancy layout that differs from the last one."""
    rng = rng or random
    slots = list(slots or [])
    if not slots:
        return []

    slot_count = len(slots)
    min_count = max(1, int(math.ceil(slot_count * AUTO_PARKED_MIN_OCCUPANCY)))
    max_count = max(min_count, int(math.floor(slot_count * AUTO_PARKED_MAX_OCCUPANCY)))
    max_count = min(slot_count, max_count)
    requested = rng.randint(min_count, max_count)
    selected = rng.sample(slots, requested)

    previous = tuple(sorted(str(slot_id) for slot_id in (previous_signature or ())))
    signature = tuple(sorted(str(slot["slot_id"]) for slot in selected))
    if signature == previous and requested < slot_count:
        selected_ids = {str(slot["slot_id"]) for slot in selected}
        replacements = [slot for slot in slots if str(slot["slot_id"]) not in selected_ids]
        if replacements:
            selected[rng.randrange(len(selected))] = rng.choice(replacements)
    return selected


def randomized_parked_vehicle_transform(slot, rng=None):
    """Jitter a vehicle inside its stall and randomly flip parking direction."""
    rng = rng or random
    slot_yaw = float(slot["yaw"])
    yaw_rad = math.radians(slot_yaw)
    longitudinal_m = rng.uniform(
        -AUTO_PARKED_LONGITUDINAL_JITTER_M,
        AUTO_PARKED_LONGITUDINAL_JITTER_M,
    )
    lateral_m = rng.uniform(
        -AUTO_PARKED_LATERAL_JITTER_M,
        AUTO_PARKED_LATERAL_JITTER_M,
    )
    x = (
        float(slot["x"])
        + math.cos(yaw_rad) * longitudinal_m
        - math.sin(yaw_rad) * lateral_m
    )
    y = (
        float(slot["y"])
        + math.sin(yaw_rad) * longitudinal_m
        + math.cos(yaw_rad) * lateral_m
    )
    reverse_yaw = 180.0 if rng.random() < AUTO_PARKED_REVERSE_PROBABILITY else 0.0
    yaw = slot_yaw + reverse_yaw + rng.uniform(
        -AUTO_PARKED_YAW_JITTER_DEG,
        AUTO_PARKED_YAW_JITTER_DEG,
    )
    return carla.Transform(
        carla.Location(x=float(x), y=float(y), z=float(PARKED_Z)),
        carla.Rotation(yaw=float(yaw)),
    )


def destroy_parked_vehicles(client, actors):
    actors = [actor for actor in actors or [] if actor is not None]
    if not actors:
        return
    try:
        client.apply_batch_sync(
            [carla.command.DestroyActor(int(actor.id)) for actor in actors],
            False,
        )
        return
    except Exception:
        pass
    for actor in actors:
        try:
            actor.destroy()
        except Exception:
            pass


def spawn_random_parked_vehicles(
    client,
    world,
    bp_lib,
    cfg=None,
    sample_index=-1,
    previous_signature=None,
):
    """Batch-spawn a new random parked-car layout over the real stall map."""
    if not FILL_PARKING_SPOTS:
        return [], {
            "enabled": False,
            "sample_index": int(sample_index),
            "slot_count": 0,
            "requested": 0,
            "spawned": 0,
            "occupied_slot_ids": [],
        }

    slots = build_parking_slot_specs(cfg or LIDAR_CONFIG)
    blueprints = parked_vehicle_blueprints(bp_lib)
    if not slots or not blueprints:
        return [], {
            "enabled": True,
            "sample_index": int(sample_index),
            "slot_count": int(len(slots)),
            "requested": 0,
            "spawned": 0,
            "occupied_slot_ids": [],
            "error": "no_parking_slots" if not slots else "no_vehicle_blueprints",
        }

    selected = select_random_parked_slots(
        slots,
        previous_signature=previous_signature,
    )
    commands = []
    command_meta = []
    for slot in selected:
        blueprint = random.choice(blueprints)
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", "auto_random_parked_obstacle")
        if blueprint.has_attribute("color"):
            colors = list(blueprint.get_attribute("color").recommended_values)
            if colors:
                blueprint.set_attribute("color", random.choice(colors))
        transform = randomized_parked_vehicle_transform(slot)
        commands.append(
            carla.command.SpawnActor(blueprint, transform).then(
                carla.command.SetSimulatePhysics(
                    carla.command.FutureActor,
                    False,
                )
            )
        )
        command_meta.append({
            "slot_id": str(slot["slot_id"]),
            "row": str(slot.get("row", "")),
            "type_id": str(blueprint.id),
            "transform": transform,
        })

    spawn_errors = []
    spawned_meta = []
    try:
        responses = client.apply_batch_sync(commands, False)
    except Exception as exc:
        responses = []
        spawn_errors.append(str(exc))
    for response, meta in zip(responses, command_meta):
        error = str(getattr(response, "error", "") or "")
        actor_id = int(getattr(response, "actor_id", 0) or 0)
        if error or actor_id <= 0:
            spawn_errors.append(error or "invalid_actor_id")
            continue
        spawned_meta.append((actor_id, meta))

    actor_by_id = {}
    if spawned_meta:
        actor_ids = [actor_id for actor_id, _ in spawned_meta]
        try:
            actor_by_id = {
                int(actor.id): actor
                for actor in world.get_actors(actor_ids)
            }
        except Exception:
            for actor_id in actor_ids:
                try:
                    actor = world.get_actor(actor_id)
                except Exception:
                    actor = None
                if actor is not None:
                    actor_by_id[int(actor_id)] = actor

    actors = []
    placements = []
    orphan_actor_ids = []
    for actor_id, meta in spawned_meta:
        actor = actor_by_id.get(int(actor_id))
        if actor is None:
            spawn_errors.append("actor_lookup_failed:{}".format(actor_id))
            orphan_actor_ids.append(int(actor_id))
            continue
        try:
            actor.set_autopilot(False)
            actor.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
        except Exception:
            pass
        actors.append(actor)
        placements.append({
            "actor_id": int(actor_id),
            "slot_id": meta["slot_id"],
            "row": meta["row"],
            "type_id": meta["type_id"],
            "transform": transform_to_dict(meta["transform"]),
        })

    if orphan_actor_ids:
        try:
            client.apply_batch_sync(
                [carla.command.DestroyActor(actor_id) for actor_id in orphan_actor_ids],
                False,
            )
        except Exception:
            pass

    occupied_slot_ids = sorted(item["slot_id"] for item in placements)
    previous = tuple(sorted(str(slot_id) for slot_id in (previous_signature or ())))
    actual_signature = tuple(occupied_slot_ids)
    return actors, {
        "enabled": True,
        "sample_index": int(sample_index),
        "slot_count": int(len(slots)),
        "requested": int(len(selected)),
        "spawned": int(len(actors)),
        "requested_occupancy": float(len(selected)) / float(max(len(slots), 1)),
        "actual_occupancy": float(len(actors)) / float(max(len(slots), 1)),
        "planned_slot_ids": sorted(str(slot["slot_id"]) for slot in selected),
        "occupied_slot_ids": occupied_slot_ids,
        "layout_changed_from_previous": bool(actual_signature != previous),
        "spawn_errors": spawn_errors,
        "placements": placements,
        "batch_spawn": True,
        "physics_enabled": False,
    }


def spawn_parked_vehicles(client, world, bp_lib):
    """Create the initial randomized parking layout used before O is pressed."""
    actors, metadata = spawn_random_parked_vehicles(
        client,
        world,
        bp_lib,
        cfg=LIDAR_CONFIG,
        sample_index=-1,
    )
    print(
        "[PARKED INIT] cars={}/{} slots={} occupancy={:.1%} errors={}".format(
            metadata.get("spawned", 0),
            metadata.get("requested", 0),
            metadata.get("slot_count", 0),
            metadata.get("actual_occupancy", 0.0),
            len(metadata.get("spawn_errors", [])),
        )
    )
    return actors


def actor_footprint_world_points_at_transform(actor, actor_transform):
    bbox = actor.bounding_box
    ex = float(bbox.extent.x)
    ey = float(bbox.extent.y)
    ez = float(bbox.extent.z)
    local = np.asarray([
        [-ex, -ey, -ez],
        [-ex,  ey, -ez],
        [ ex,  ey, -ez],
        [ ex, -ey, -ez],
    ], dtype=np.float32)
    bbox_rotation = getattr(bbox, "rotation", carla.Rotation())
    bbox_transform = carla.Transform(bbox.location, bbox_rotation)
    actor_points = transform_points(local, bbox_transform)
    return transform_points(actor_points, actor_transform)


def collect_auto_collection_obstacle_polygons(world, ego_vehicle, parked_vehicles, cfg, static_vehicle_objects=None):
    polygons = []
    actors = collect_parking_label_vehicle_actors(
        world,
        ego_actor=ego_vehicle,
        parked_vehicles=parked_vehicles,
        cfg=cfg,
        ego_transform=ego_vehicle.get_transform() if ego_vehicle is not None else None,
        include_ego_bev_actors=False,
    )
    for actor in actors:
        try:
            polygons.append(actor_footprint_world_points(actor)[:, :2])
        except Exception:
            continue
    for env_obj in static_vehicle_objects or []:
        try:
            polygons.append(environment_object_footprint_world_points(env_obj)[:, :2])
        except Exception:
            continue
    return polygons


def auto_candidate_is_safe(
    candidate_poly,
    slot_polygons,
    obstacle_polygons,
    lot_polygon,
    allow_slot_overlap=AUTO_COLLECTION_ALLOW_SLOT_OVERLAP,
):
    candidate = np.asarray(candidate_poly, dtype=np.float32).reshape((-1, 2))
    if candidate.shape[0] < 3:
        return False, "bad_candidate_polygon"
    if not point_in_polygon_xy(np.mean(candidate, axis=0), lot_polygon):
        return False, "center_outside_lot"
    for point in candidate:
        if not point_in_polygon_xy(point, lot_polygon):
            return False, "footprint_outside_lot"

    if not bool(allow_slot_overlap):
        for slot_poly in slot_polygons:
            overlap = convex_polygon_overlap_area(candidate, slot_poly)
            if overlap > 1e-3:
                return False, "overlap_slot"
            clearance = polygon_min_distance_xy(candidate, slot_poly)
            if clearance < AUTO_COLLECTION_SLOT_CLEARANCE_M:
                return False, "too_close_to_slot"

    for vehicle_poly in obstacle_polygons:
        overlap = convex_polygon_overlap_area(candidate, vehicle_poly)
        if overlap > 1e-3:
            return False, "overlap_vehicle"
        clearance = polygon_min_distance_xy(candidate, vehicle_poly)
        if clearance < AUTO_COLLECTION_VEHICLE_CLEARANCE_M:
            return False, "too_close_to_vehicle"
    return True, "ok"


def auto_collection_offset_xy(yaw_deg, forward_m=0.0, right_m=0.0):
    yaw = math.radians(float(yaw_deg))
    forward = np.asarray([math.cos(yaw), math.sin(yaw)], dtype=np.float32)
    right = np.asarray([-math.sin(yaw), math.cos(yaw)], dtype=np.float32)
    return forward * float(forward_m) + right * float(right_m)


def auto_collection_transform_from_slot(slot, forward_m=0.0, right_m=0.0, yaw_offset_deg=0.0):
    offset_xy = auto_collection_offset_xy(slot["yaw"], forward_m, right_m)
    return carla.Transform(
        carla.Location(
            x=float(slot["x"]) + float(offset_xy[0]),
            y=float(slot["y"]) + float(offset_xy[1]),
            z=float(AUTO_COLLECTION_Z),
        ),
        carla.Rotation(
            pitch=0.0,
            yaw=float(slot["yaw"]) + float(yaw_offset_deg),
            roll=0.0,
        ),
    )


def auto_collection_slot_axes(slot):
    try:
        polygon = np.asarray(slot["polygon_world"], dtype=np.float32).reshape((-1, 2))
    except Exception:
        polygon = parking_slot_polygon_world(slot)
    if polygon.shape[0] >= 4:
        entry_center = 0.5 * (polygon[0] + polygon[1])
        back_center = 0.5 * (polygon[2] + polygon[3])
        inward = back_center - entry_center
        right = polygon[1] - polygon[0]
    else:
        yaw = math.radians(float(slot.get("yaw", 0.0)))
        inward = np.asarray([math.cos(yaw), math.sin(yaw)], dtype=np.float32)
        right = np.asarray([-math.sin(yaw), math.cos(yaw)], dtype=np.float32)

    inward_norm = float(np.linalg.norm(inward))
    if inward_norm <= 1e-6:
        yaw = math.radians(float(slot.get("yaw", 0.0)))
        inward = np.asarray([math.cos(yaw), math.sin(yaw)], dtype=np.float32)
    else:
        inward = inward / inward_norm

    right_norm = float(np.linalg.norm(right))
    if right_norm <= 1e-6:
        right = np.asarray([-inward[1], inward[0]], dtype=np.float32)
    else:
        right = right / right_norm

    outward = -inward
    # Empirically the CARLA vehicle visual heading in this collector is flipped
    # relative to the slot-axis assumption above, so inward yaw produces a
    # rear-in parked appearance in both row directions.
    reverse_yaw = math.degrees(math.atan2(float(inward[1]), float(inward[0])))
    return inward.astype(np.float32), outward.astype(np.float32), right.astype(np.float32), float(reverse_yaw)


def auto_collection_reverse_transform_from_slot(
    slot,
    outward_m=0.0,
    right_m=0.0,
    inward_m=0.0,
    yaw_noise_deg=0.0,
):
    inward, outward, right, reverse_yaw = auto_collection_slot_axes(slot)
    center = np.asarray([float(slot["x"]), float(slot["y"])], dtype=np.float32)
    offset_xy = outward * float(outward_m) + right * float(right_m) + inward * float(inward_m)
    return carla.Transform(
        carla.Location(
            x=float(center[0] + offset_xy[0]),
            y=float(center[1] + offset_xy[1]),
            z=float(AUTO_COLLECTION_Z),
        ),
        carla.Rotation(
            pitch=0.0,
            yaw=float(reverse_yaw) + float(yaw_noise_deg),
            roll=0.0,
        ),
    )


def auto_collection_slot_is_available(slot_poly, obstacle_polygons):
    slot_polygon = np.asarray(slot_poly, dtype=np.float32).reshape((-1, 2))
    for vehicle_poly in obstacle_polygons:
        overlap = convex_polygon_overlap_area(slot_polygon, vehicle_poly)
        if overlap > 1e-3:
            return False
    return True


def add_auto_collection_common_meta(meta, slot_count, obstacle_count, available_slot_count, reject_counts):
    meta = dict(meta or {})
    meta.update({
        "slot_count": int(slot_count),
        "obstacle_count": int(obstacle_count),
        "available_slot_count": int(available_slot_count),
        "reject_counts": dict(reject_counts),
        "slot_overlap_allowed": bool(AUTO_COLLECTION_ALLOW_SLOT_OVERLAP),
        "vehicle_clearance_m": float(AUTO_COLLECTION_VEHICLE_CLEARANCE_M),
        "slot_pose_prob": float(AUTO_COLLECTION_SLOT_POSE_PROB),
        "forward_sequence_prob": float(AUTO_COLLECTION_FORWARD_SEQUENCE_PROB),
    })
    return meta


def make_safe_auto_slot_item(
    ego_vehicle,
    transform,
    slot,
    slot_polygons,
    obstacle_polygons,
    lot_polygon,
    mode,
    reject_counts,
    extra_meta=None,
):
    candidate_poly = actor_footprint_world_points_at_transform(ego_vehicle, transform)[:, :2]
    safe, reason = auto_candidate_is_safe(
        candidate_poly,
        slot_polygons,
        obstacle_polygons,
        lot_polygon,
        allow_slot_overlap=True,
    )
    if not safe:
        reject_counts[reason] = reject_counts.get(reason, 0) + 1
        return None
    meta = {
        "mode": str(mode),
        "slot_id": str(slot.get("slot_id", "")),
        "row": str(slot.get("row", "")),
        "slot_offset": slot.get("offset", slot.get("slot_index", "")),
        "slot_yaw": float(slot.get("yaw", 0.0)),
        "tries": int(sum(reject_counts.values()) + 1),
    }
    if extra_meta:
        meta.update(extra_meta)
    return {
        "transform": transform,
        "meta": meta,
    }


def build_auto_parked_forward_sequence(
    ego_vehicle,
    slot,
    slot_polygons,
    obstacle_polygons,
    lot_polygon,
    reject_counts,
    turn_side,
):
    turn_side = 1.0 if float(turn_side) > 0.0 else -1.0
    base_right = random.uniform(
        -AUTO_COLLECTION_SLOT_LATERAL_JITTER_M,
        AUTO_COLLECTION_SLOT_LATERAL_JITTER_M,
    )
    yaw_noise = random.uniform(
        -AUTO_COLLECTION_SLOT_YAW_JITTER_DEG,
        AUTO_COLLECTION_SLOT_YAW_JITTER_DEG,
    )
    distance_noise = random.uniform(
        -AUTO_COLLECTION_FORWARD_DISTANCE_JITTER_M,
        AUTO_COLLECTION_FORWARD_DISTANCE_JITTER_M,
    )
    distances = tuple(float(v) for v in AUTO_COLLECTION_FORWARD_PATH_DISTANCES_M)
    max_distance = max(max(distances), 1e-6)
    sequence = []
    for idx, distance_m in enumerate(distances):
        distance_scale = float(distance_m) / max_distance
        turn_lateral = (
            turn_side
            * AUTO_COLLECTION_FORWARD_TURN_LATERAL_M
            * (distance_scale ** 1.35)
        )
        turn_yaw = turn_side * AUTO_COLLECTION_FORWARD_TURN_YAW_DEG * distance_scale
        transform = auto_collection_reverse_transform_from_slot(
            slot,
            inward_m=float(distance_m) + distance_noise * distance_scale,
            right_m=base_right + turn_lateral + random.uniform(-0.04, 0.04),
            yaw_noise_deg=yaw_noise + turn_yaw,
        )
        item = make_safe_auto_slot_item(
            ego_vehicle,
            transform,
            slot,
            slot_polygons,
            obstacle_polygons,
            lot_polygon,
            "parked_forward_sequence",
            reject_counts,
            extra_meta={
                "sequence_index": int(idx + 1),
                "forward_distance_m": float(distance_m),
                "yaw_mode": "rear_in_from_entry_edge",
                "forward_axis": "observed_forward",
                "turn_side": "right" if turn_side > 0.0 else "left",
                "slot_turn_plan": "both_left_and_right",
            },
        )
        if item is None:
            if idx == 0:
                sequence = []
            break
        sequence.append(item)
    has_parked_pose = any(
        abs(float(item["meta"].get("forward_distance_m", 999.0))) < 0.05
        for item in sequence
    )
    if len(sequence) < AUTO_COLLECTION_FORWARD_MIN_SEQUENCE_LEN or not has_parked_pose:
        return []
    for idx, item in enumerate(sequence):
        item["meta"]["sequence_index"] = int(idx + 1)
        item["meta"]["sequence_len"] = int(len(sequence))
    return sequence


def build_auto_parked_forward_both_turn_sequences(
    ego_vehicle,
    slot,
    slot_polygons,
    obstacle_polygons,
    lot_polygon,
    reject_counts,
):
    combined = []
    collected_turns = []
    for turn_order, turn_side in enumerate((-1.0, 1.0), start=1):
        sequence = build_auto_parked_forward_sequence(
            ego_vehicle,
            slot,
            slot_polygons,
            obstacle_polygons,
            lot_polygon,
            reject_counts,
            turn_side=turn_side,
        )
        if not sequence:
            continue
        turn_name = "right" if turn_side > 0.0 else "left"
        collected_turns.append(turn_name)
        for item in sequence:
            item["meta"]["slot_turn_order"] = int(turn_order)
            item["meta"]["slot_turn_sequence_len"] = int(len(sequence))
        combined.extend(sequence)

    for idx, item in enumerate(combined):
        item["meta"]["slot_combined_index"] = int(idx + 1)
        item["meta"]["slot_combined_len"] = int(len(combined))
        item["meta"]["slot_turns_collected"] = ",".join(collected_turns)
        item["meta"]["slot_turns_requested"] = "left,right"
    return combined


def sample_auto_slot_collection_transform(
    ego_vehicle,
    slots,
    slot_polygons,
    obstacle_polygons,
    lot_polygon,
    skip_slot_ids=None,
):
    reject_counts = {}
    skip_slot_ids = set(str(v) for v in (skip_slot_ids or set()))
    all_available_slots = []
    for slot, slot_poly in zip(slots, slot_polygons):
        if auto_collection_slot_is_available(slot_poly, obstacle_polygons):
            all_available_slots.append((slot, slot_poly))
        else:
            reject_counts["occupied_slot"] = reject_counts.get("occupied_slot", 0) + 1
    available_slots = [
        (slot, slot_poly)
        for slot, slot_poly in all_available_slots
        if str(slot.get("slot_id", "")) not in skip_slot_ids
    ]
    slot_cycle_wrapped = False
    if not available_slots and all_available_slots:
        available_slots = list(all_available_slots)
        skip_slot_ids.clear()
        slot_cycle_wrapped = True
    random.shuffle(available_slots)

    common_counts = {
        "slot_count": len(slot_polygons),
        "obstacle_count": len(obstacle_polygons),
        "available_slot_count": len(all_available_slots),
    }
    if not available_slots:
        return None, add_auto_collection_common_meta(
            {"mode": "slot_pose_failed", "reason": "no_available_slot", "tries": 0},
            common_counts["slot_count"],
            common_counts["obstacle_count"],
            common_counts["available_slot_count"],
            reject_counts,
        )

    if random.random() < AUTO_COLLECTION_FORWARD_SEQUENCE_PROB:
        for slot, _slot_poly in available_slots:
            sequence = build_auto_parked_forward_both_turn_sequences(
                ego_vehicle,
                slot,
                slot_polygons,
                obstacle_polygons,
                lot_polygon,
                reject_counts,
            )
            if sequence:
                first = sequence[0]
                meta = add_auto_collection_common_meta(
                    first["meta"],
                    common_counts["slot_count"],
                    common_counts["obstacle_count"],
                    common_counts["available_slot_count"],
                    reject_counts,
                )
                meta["_sequence_tail"] = sequence[1:]
                meta["sequence_remaining"] = int(len(sequence) - 1)
                meta["slot_cycle_wrapped"] = bool(slot_cycle_wrapped)
                return first["transform"], meta

    for slot, _slot_poly in available_slots:
        for _ in range(AUTO_COLLECTION_SLOT_TRIES_PER_SLOT):
            transform = auto_collection_reverse_transform_from_slot(
                slot,
                inward_m=random.uniform(
                    -AUTO_COLLECTION_SLOT_CENTER_JITTER_M,
                    AUTO_COLLECTION_SLOT_CENTER_JITTER_M,
                ),
                right_m=random.uniform(
                    -AUTO_COLLECTION_SLOT_LATERAL_JITTER_M,
                    AUTO_COLLECTION_SLOT_LATERAL_JITTER_M,
                ),
                yaw_noise_deg=random.uniform(
                    -AUTO_COLLECTION_SLOT_YAW_JITTER_DEG,
                    AUTO_COLLECTION_SLOT_YAW_JITTER_DEG,
                ),
            )
            item = make_safe_auto_slot_item(
                ego_vehicle,
                transform,
                slot,
                slot_polygons,
                obstacle_polygons,
                lot_polygon,
                "slot_parked_pose",
                reject_counts,
                extra_meta={
                    "yaw_mode": "rear_in_from_entry_edge",
                },
            )
            if item is not None:
                meta = add_auto_collection_common_meta(
                    item["meta"],
                    common_counts["slot_count"],
                    common_counts["obstacle_count"],
                    common_counts["available_slot_count"],
                    reject_counts,
                )
                meta["slot_cycle_wrapped"] = bool(slot_cycle_wrapped)
                return item["transform"], meta

    return None, add_auto_collection_common_meta(
        {"mode": "slot_pose_failed", "reason": "no_safe_slot_pose", "tries": int(sum(reject_counts.values()))},
        common_counts["slot_count"],
        common_counts["obstacle_count"],
        common_counts["available_slot_count"],
        reject_counts,
    )


def sample_auto_collection_transform(
    world,
    ego_vehicle,
    parked_vehicles,
    cfg,
    static_vehicle_objects=None,
    skip_slot_ids=None,
    obstacle_polygons=None,
):
    lot_polygon = parking_lot_polygon_world()
    x_min = float(np.min(lot_polygon[:, 0]))
    x_max = float(np.max(lot_polygon[:, 0]))
    y_min = float(np.min(lot_polygon[:, 1]))
    y_max = float(np.max(lot_polygon[:, 1]))
    slots = build_parking_slot_specs(cfg)
    slot_polygons = [
        np.asarray(slot["polygon_world"], dtype=np.float32).reshape((-1, 2))
        for slot in slots
    ]
    if obstacle_polygons is None:
        obstacle_polygons = collect_auto_collection_obstacle_polygons(
            world,
            ego_vehicle,
            parked_vehicles,
            cfg,
            static_vehicle_objects=static_vehicle_objects,
        )
    reject_counts = {}
    slot_fail_meta = None
    if random.random() < AUTO_COLLECTION_SLOT_POSE_PROB:
        slot_transform, slot_meta = sample_auto_slot_collection_transform(
            ego_vehicle,
            slots,
            slot_polygons,
            obstacle_polygons,
            lot_polygon,
            skip_slot_ids=skip_slot_ids,
        )
        if slot_transform is not None:
            return slot_transform, slot_meta
        slot_fail_meta = slot_meta
        if not AUTO_COLLECTION_RANDOM_FALLBACK:
            return None, {
                "mode": "slot_only_failed",
                "tries": 0,
                "reject_counts": {},
                "slot_count": int(len(slot_polygons)),
                "obstacle_count": int(len(obstacle_polygons)),
                "slot_pose_failed_meta": slot_fail_meta,
                "slot_overlap_allowed": bool(AUTO_COLLECTION_ALLOW_SLOT_OVERLAP),
                "vehicle_clearance_m": float(AUTO_COLLECTION_VEHICLE_CLEARANCE_M),
            }

    for _ in range(AUTO_COLLECTION_MAX_TRIES):
        x = random.uniform(x_min, x_max)
        y = random.uniform(y_min, y_max)
        if not point_in_polygon_xy((x, y), lot_polygon):
            reject_counts["sample_outside_lot"] = reject_counts.get("sample_outside_lot", 0) + 1
            continue
        yaw = random.uniform(-180.0, 180.0)
        transform = carla.Transform(
            carla.Location(x=float(x), y=float(y), z=float(AUTO_COLLECTION_Z)),
            carla.Rotation(pitch=0.0, yaw=float(yaw), roll=0.0),
        )
        candidate_poly = actor_footprint_world_points_at_transform(ego_vehicle, transform)[:, :2]
        safe, reason = auto_candidate_is_safe(candidate_poly, slot_polygons, obstacle_polygons, lot_polygon)
        if safe:
            return transform, {
                "mode": "random_lot_safe",
                "tries": int(sum(reject_counts.values()) + 1),
                "reject_counts": reject_counts,
                "slot_count": int(len(slot_polygons)),
                "obstacle_count": int(len(obstacle_polygons)),
                "slot_pose_failed_meta": slot_fail_meta,
                "slot_overlap_allowed": bool(AUTO_COLLECTION_ALLOW_SLOT_OVERLAP),
                "vehicle_clearance_m": float(AUTO_COLLECTION_VEHICLE_CLEARANCE_M),
            }
        reject_counts[reason] = reject_counts.get(reason, 0) + 1
    return None, {
        "mode": "auto_failed",
        "tries": int(sum(reject_counts.values())),
        "reject_counts": reject_counts,
        "slot_count": int(len(slot_polygons)),
        "obstacle_count": int(len(obstacle_polygons)),
        "slot_pose_failed_meta": slot_fail_meta,
        "slot_overlap_allowed": bool(AUTO_COLLECTION_ALLOW_SLOT_OVERLAP),
        "vehicle_clearance_m": float(AUTO_COLLECTION_VEHICLE_CLEARANCE_M),
    }


def validate_auto_collection_current_pose(
    world,
    ego_vehicle,
    parked_vehicles,
    cfg,
    static_vehicle_objects=None,
    obstacle_polygons=None,
):
    lot_polygon = parking_lot_polygon_world()
    slot_polygons = [
        np.asarray(slot["polygon_world"], dtype=np.float32).reshape((-1, 2))
        for slot in build_parking_slot_specs(cfg)
    ]
    if obstacle_polygons is None:
        obstacle_polygons = collect_auto_collection_obstacle_polygons(
            world,
            ego_vehicle,
            parked_vehicles,
            cfg,
            static_vehicle_objects=static_vehicle_objects,
        )
    candidate_poly = actor_footprint_world_points(ego_vehicle)[:, :2]
    safe, reason = auto_candidate_is_safe(
        candidate_poly,
        slot_polygons,
        obstacle_polygons,
        lot_polygon,
        allow_slot_overlap=AUTO_COLLECTION_ALLOW_SLOT_OVERLAP,
    )
    return safe, {
        "reason": reason,
        "slot_overlap_allowed": bool(AUTO_COLLECTION_ALLOW_SLOT_OVERLAP),
        "vehicle_clearance_m": float(AUTO_COLLECTION_VEHICLE_CLEARANCE_M),
        "slot_count": int(len(slot_polygons)),
        "obstacle_count": int(len(obstacle_polygons)),
    }


def teleport_vehicle_for_auto_sample(vehicle, transform):
    vehicle.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    vehicle.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    vehicle.set_transform(transform)
    vehicle.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0, hand_brake=True))


def auto_pedestrian_footprint_polygon(world_x, world_y, yaw_deg):
    del yaw_deg  # A circle is rotation invariant.
    return metric_circle_polygon_xy(
        [float(world_x), float(world_y)],
        AUTO_PEDESTRIAN_FOOTPRINT_RADIUS_M,
        CVT_PEDESTRIAN_CIRCLE_VERTICES,
    )


def auto_pedestrian_ground_z(world, world_x, world_y, fallback_z, cache):
    key = (int(round(float(world_x) * 2.0)), int(round(float(world_y) * 2.0)))
    if key in cache:
        return float(cache[key])
    ground_z = float(fallback_z)
    try:
        hits = world.cast_ray(
            carla.Location(
                x=float(world_x),
                y=float(world_y),
                z=float(fallback_z) + 30.0,
            ),
            carla.Location(
                x=float(world_x),
                y=float(world_y),
                z=float(fallback_z) - 10.0,
            ),
        )
        allowed = {
            carla.CityObjectLabel.Roads,
            carla.CityObjectLabel.RoadLines,
            carla.CityObjectLabel.Sidewalks,
            carla.CityObjectLabel.Ground,
            carla.CityObjectLabel.Terrain,
        }
        values = [float(hit.location.z) for hit in hits if hit.label in allowed]
        if values:
            ground_z = max(values)
    except Exception:
        pass
    cache[key] = float(ground_z)
    return float(ground_z)


def destroy_auto_pedestrians(client, actors):
    actors = [actor for actor in actors or [] if actor is not None]
    if not actors:
        return
    try:
        commands = [
            carla.command.DestroyActor(int(actor.id))
            for actor in actors
        ]
        client.apply_batch_sync(commands, False)
        return
    except Exception:
        pass
    for actor in actors:
        try:
            actor.destroy()
        except Exception:
            pass


def spawn_auto_pedestrians(
    client,
    world,
    bp_lib,
    ego_vehicle,
    ego_transform,
    parked_vehicles,
    cfg,
    static_vehicle_objects,
    ground_cache,
    sample_index,
    obstacle_polygons=None,
):
    """Batch-spawn stationary walkers at safe, varied positions in ego BEV."""
    if not AUTO_COLLECTION_PEDESTRIANS:
        return [], {
            "enabled": False,
            "requested": 0,
            "spawned": 0,
            "placements": [],
        }
    blueprints = list(bp_lib.filter("walker.pedestrian.*"))
    if not blueprints:
        return [], {
            "enabled": True,
            "requested": 0,
            "spawned": 0,
            "error": "no_walker_blueprints",
            "placements": [],
        }

    count_min = max(1, int(AUTO_PEDESTRIAN_MIN_COUNT))
    count_max = max(count_min, int(AUTO_PEDESTRIAN_MAX_COUNT))
    requested = random.randint(count_min, count_max)
    lot_polygon = parking_lot_polygon_world()
    if obstacle_polygons is None:
        obstacle_polygons = collect_auto_collection_obstacle_polygons(
            world,
            ego_vehicle,
            parked_vehicles,
            cfg,
            static_vehicle_objects=static_vehicle_objects,
        )
    ego_polygon = actor_footprint_world_points_at_transform(
        ego_vehicle,
        ego_transform,
    )[:, :2]
    accepted = []
    rejected = {}
    fallback_ground_z = max(
        float(ego_transform.location.z) - float(AUTO_COLLECTION_Z),
        0.0,
    )

    for placement_index in range(requested):
        placement = None
        for _ in range(int(AUTO_PEDESTRIAN_MAX_PLACEMENT_TRIES)):
            radius = random.uniform(
                float(AUTO_PEDESTRIAN_MIN_RADIUS_M),
                float(AUTO_PEDESTRIAN_MAX_RADIUS_M),
            )
            angle = random.uniform(-math.pi, math.pi)
            forward_m = radius * math.cos(angle)
            right_m = radius * math.sin(angle)
            offset = auto_collection_offset_xy(
                ego_transform.rotation.yaw,
                forward_m,
                right_m,
            )
            world_x = float(ego_transform.location.x) + float(offset[0])
            world_y = float(ego_transform.location.y) + float(offset[1])
            yaw_deg = random.uniform(-180.0, 180.0)
            polygon = auto_pedestrian_footprint_polygon(
                world_x,
                world_y,
                yaw_deg,
            )
            if not all(
                point_in_polygon_xy(point, lot_polygon)
                for point in polygon
            ):
                rejected["outside_lot"] = rejected.get("outside_lot", 0) + 1
                continue
            ego_clearance = polygon_min_distance_xy(polygon, ego_polygon)
            if (
                convex_polygon_overlap_area(polygon, ego_polygon) > 1e-4
                or ego_clearance < float(AUTO_PEDESTRIAN_EGO_CLEARANCE_M)
            ):
                rejected["near_ego"] = rejected.get("near_ego", 0) + 1
                continue
            blocked = False
            for obstacle in obstacle_polygons:
                if (
                    convex_polygon_overlap_area(polygon, obstacle) > 1e-4
                    or polygon_min_distance_xy(polygon, obstacle)
                    < float(AUTO_PEDESTRIAN_VEHICLE_CLEARANCE_M)
                ):
                    blocked = True
                    break
            if blocked:
                rejected["near_vehicle"] = rejected.get("near_vehicle", 0) + 1
                continue
            for previous in accepted:
                if (
                    polygon_min_distance_xy(polygon, previous["polygon"])
                    < float(AUTO_PEDESTRIAN_PAIR_CLEARANCE_M)
                ):
                    blocked = True
                    break
            if blocked:
                rejected["near_pedestrian"] = (
                    rejected.get("near_pedestrian", 0) + 1
                )
                continue
            if AUTO_PEDESTRIAN_GROUND_RAYCAST:
                ground_z = auto_pedestrian_ground_z(
                    world,
                    world_x,
                    world_y,
                    fallback_ground_z,
                    ground_cache,
                )
            else:
                # Town05's selected parking block is planar. Avoiding one
                # synchronous raycast per pedestrian is materially faster.
                ground_z = float(fallback_ground_z)
            placement = {
                "world_x": world_x,
                "world_y": world_y,
                "ground_z": ground_z,
                "yaw": yaw_deg,
                "forward_m": float(forward_m),
                "right_m": float(right_m),
                "radius_m": float(radius),
                "polygon": polygon,
                "placement_index": int(placement_index),
            }
            break
        if placement is not None:
            accepted.append(placement)

    commands = []
    command_meta = []
    for index, placement in enumerate(accepted):
        blueprint = blueprints[
            (int(sample_index) * 7 + index * 13 + random.randrange(len(blueprints)))
            % len(blueprints)
        ]
        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "false")
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", "auto_cvt_stationary_pedestrian")
        transform = carla.Transform(
            carla.Location(
                x=float(placement["world_x"]),
                y=float(placement["world_y"]),
                z=float(placement["ground_z"])
                + float(AUTO_PEDESTRIAN_SPAWN_Z_OFFSET_M),
            ),
            carla.Rotation(yaw=float(placement["yaw"])),
        )
        commands.append(
            carla.command.SpawnActor(blueprint, transform).then(
                carla.command.SetSimulatePhysics(
                    carla.command.FutureActor,
                    False,
                )
            )
        )
        command_meta.append({
            "blueprint": str(blueprint.id),
            "transform": transform,
            "placement": placement,
        })

    actors = []
    placements = []
    spawn_errors = []
    spawned_meta = []
    orphan_actor_ids = []
    if commands:
        try:
            responses = client.apply_batch_sync(commands, False)
        except Exception as exc:
            responses = []
            spawn_errors.append(str(exc))
        for response, meta in zip(responses, command_meta):
            error = str(getattr(response, "error", "") or "")
            actor_id = int(getattr(response, "actor_id", 0) or 0)
            if error or actor_id <= 0:
                spawn_errors.append(error or "invalid_actor_id")
                continue
            spawned_meta.append((actor_id, meta))

        actor_by_id = {}
        if spawned_meta:
            actor_ids = [actor_id for actor_id, _ in spawned_meta]
            try:
                actor_by_id = {
                    int(actor.id): actor
                    for actor in world.get_actors(actor_ids)
                }
            except Exception:
                for actor_id in actor_ids:
                    try:
                        actor = world.get_actor(actor_id)
                    except Exception:
                        actor = None
                    if actor is not None:
                        actor_by_id[int(actor_id)] = actor

        for actor_id, meta in spawned_meta:
            actor = actor_by_id.get(int(actor_id))
            if actor is None:
                spawn_errors.append("actor_lookup_failed:{}".format(actor_id))
                orphan_actor_ids.append(int(actor_id))
                continue
            actors.append(actor)
            item = dict(meta["placement"])
            item.pop("polygon", None)
            item.update({
                "actor_id": actor_id,
                "type_id": meta["blueprint"],
            })
            placements.append(item)

    if orphan_actor_ids:
        try:
            client.apply_batch_sync(
                [
                    carla.command.DestroyActor(actor_id)
                    for actor_id in orphan_actor_ids
                ],
                False,
            )
        except Exception:
            pass

    if len(actors) < count_min:
        destroy_auto_pedestrians(client, actors)
        actors = []
        placements = []
    return actors, {
        "enabled": True,
        "requested": int(requested),
        "planned": int(len(accepted)),
        "spawned": int(len(actors)),
        "rejected": dict(sorted(rejected.items())),
        "spawn_errors": spawn_errors,
        "placements": placements,
        "stationary": True,
        "physics_enabled": False,
        "batch_spawn": True,
        "ground_raycast": bool(AUTO_PEDESTRIAN_GROUND_RAYCAST),
    }


class DataCollector:
    def __init__(
        self,
        lidar_config=None,
        world=None,
        vehicle=None,
        lidar_transform=None,
        parked_vehicles=None,
        collision_buffer=None,
        static_vehicle_objects=None,
    ):
        self.recording   = False
        self.frame_idx   = 0
        self.session_dir = None
        self.session_ts  = None
        self.csv_writer  = None
        self.csv_file    = None
        self.side         = DEFAULT_SAVE_SIDE
        self.lidar_config = lidar_config or LIDAR_CONFIG
        self.world = world
        self.vehicle = vehicle
        self.lidar_transform = lidar_transform
        self.parked_vehicles = parked_vehicles or []
        self.collision_buffer = collision_buffer
        self.static_vehicle_objects = static_vehicle_objects
        self.cvt_client = None
        self.cvt_csv_file = None
        self.cvt_csv_writer = None
        self.cvt_runtime_error = None
        self.cvt_queue = None
        self.cvt_thread = None
        self.cvt_csv_lock = threading.Lock()
        self.cvt_enqueued = 0
        self.cvt_dropped = 0
        self.saved_recording_frames = count_saved_recording_frames_by_side()

    def set_side(self, side):
        side = side.upper()
        if side not in SIDE_SAVE_DIRS:
            return
        if self.recording:
            print("\n[SIDE] recording 중에는 저장 side를 바꿀 수 없습니다. 먼저 R로 저장/종료하거나 T로 폐기하세요.")
            return
        self.side = side
        os.makedirs(SIDE_SAVE_DIRS[self.side], exist_ok=True)
        print("\n[SIDE] {} -> {}".format(self.side, SIDE_SAVE_DIRS[self.side]))

    def start_session(self):
        self.session_dir, self.session_ts = make_session_dir(self.side)
        if self.collision_buffer is not None:
            self.collision_buffer["events"] = []
            self.collision_buffer["last_event"] = None
        self._prepare_sensor_dirs()
        self._write_session_metadata()
        self.csv_file = open(os.path.join(self.session_dir, "labels.csv"), "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            "frame", "steer", "throttle", "brake", "reverse",
            "longitudinal_signed",
            "speed_kmh", "rel_x", "rel_y", "rel_yaw_sin", "rel_yaw_cos",
            "collision", "collision_impulse"
        ])
        self.frame_idx = 0
        self.recording = True
        print("[SIDE] {} -> {}".format(self.side, SIDE_SAVE_DIRS[self.side]))
        print(f"\n[녹화 시작] {self.session_dir}")
        print("[안내] R을 다시 누를 때까지 프레임 수 제한 없이 계속 저장합니다.")
        if self.lidar_config.get("lidar_enabled", False):
            h, w = bev_grid_shape(self.lidar_config)
            print(
                "[LiDAR] enabled raw={} bev={} sparse_depth={} BEV={}x{} res={:.2f}m".format(
                    self.lidar_config.get("lidar_save_raw", False),
                    self.lidar_config.get("lidar_save_bev", False),
                    self.lidar_config.get("lidar_save_sparse_depth", False),
                    h,
                    w,
                    float(self.lidar_config["bev_resolution"]),
                )
            )
        print("[안내] 망한 세션은 T로 폐기하세요.")

    def _prepare_sensor_dirs(self):
        if not self.lidar_config.get("lidar_enabled", False):
            return
        dirs = [
            "calib",
            "meta",
            "lidar/raw",
            "bev",
            "bev/lidar_occ",
            "bev/lidar_safe",
            "bev/lidar_density",
            "bev/lidar_height",
            "bev/lidar_distance",
            "bev/target_slot",
            "debug/lidar_bev",
            "debug/projection/front",
            "debug/projection/rear",
            "debug/projection/left",
            "debug/projection/right",
        ]
        for cam in AVM_CONFIGS:
            dirs.extend([
                f"depth/{cam}",
            ])
        for rel in dirs:
            os.makedirs(os.path.join(self.session_dir, rel), exist_ok=True)

    def _write_session_metadata(self):
        if not self.lidar_config.get("lidar_enabled", False):
            return
        world_settings = {}
        map_name = ""
        if self.world is not None:
            settings = self.world.get_settings()
            world_settings = {
                "synchronous_mode": bool(settings.synchronous_mode),
                "fixed_delta_seconds": settings.fixed_delta_seconds,
            }
            map_name = self.world.get_map().name

        camera_intr = {
            name: camera_intrinsics(AVM_WIDTH, AVM_HEIGHT, float(AVM_FOV))
            for name in AVM_CONFIGS
        }
        camera_ext = {
            name: transform_to_dict(carla.Transform(loc, rot))
            for name, (loc, rot) in AVM_CONFIGS.items()
        }
        lidar_transform = (
            self.lidar_transform
            if self.lidar_transform is not None
            else carla_transform_from_config(self.lidar_config["lidar_transform"])
        )
        h, w = bev_grid_shape(self.lidar_config)
        parking_slots = build_parking_slot_specs(self.lidar_config)
        metadata = {
            "session_id": self.session_ts,
            "session_dir": self.session_dir,
            "side": self.side,
            "carla_map": map_name,
            "vehicle_blueprint": VEHICLE_FILTER,
            "collection_fps": FPS,
            "world_settings": world_settings,
            "weather_at_start": current_world_weather_metadata(self.world),
            "rgb_camera_names": list(AVM_CONFIGS.keys()),
            "rgb_camera_transforms": camera_ext,
            "rgb_camera_intrinsics": camera_intr,
            "recording_image_save": {
                "camera_image_format": RECORD_CAMERA_IMAGE_FORMAT,
                "camera_jpeg_quality": int(RECORD_CAMERA_JPEG_QUALITY),
                "stored_color_space": "sRGB",
                "stored_channel_order": "RGB",
            },
            "control_label_schema": {
                "raw_columns": ["steer", "throttle", "brake", "reverse"],
                "longitudinal_signed": "brake_priority: -brake if brake > 1e-5 else throttle",
                "recommended_action_keys": ["steer", "longitudinal_signed", "reverse"],
            },
            "recording_cvt_inference": {
                "enabled": bool(CVT_RECORD_INFERENCE_ENABLED),
                "checkpoint": CVT_RECORD_CHECKPOINT,
                "worker_python": CVT_RECORD_WORKER_PYTHON,
                "host": CVT_RECORD_HOST,
                "port": int(CVT_RECORD_PORT),
                "device": CVT_RECORD_DEVICE,
                "infer_every": int(CVT_RECORD_INFER_EVERY),
                "snapshot_every": int(CVT_RECORD_SNAPSHOT_EVERY),
                "camera_order": list(CVT_CAMERA_NAMES),
                "outputs": {
                    "raw_mask_npz": "cvt_bev/seg_mask/<frame>.npz",
                    "mask_png": "cvt_bev/seg_mask_png/<frame>.png",
                    "worker_snapshot_png": "cvt_bev/snapshot/<frame>.png",
                    "prediction_json": "cvt_bev/prediction_json/<frame>.json",
                    "summary_csv": "cvt_bev/cvt_inference.csv",
                },
                "save_seg_png": bool(CVT_RECORD_SAVE_SEG_PNG),
                "save_snapshot_png": bool(CVT_RECORD_SAVE_SNAPSHOT_PNG),
            },
            "lidar_config_path": LIDAR_CONFIG_PATH,
            "lidar_config": self.lidar_config,
            "lidar_extrinsic": transform_to_dict(lidar_transform),
            "bev_shape": {"height_x_cells": h, "width_y_cells": w},
            "target_parking_slot": {
                "x": PARKING_GOAL_X,
                "y": PARKING_GOAL_Y,
                "yaw": PARKING_GOAL_YAW,
                "length": self.lidar_config.get("target_slot", {}).get("length", 5.0),
                "width": self.lidar_config.get("target_slot", {}).get("width", PARKED_SLOT_SPACING_M),
            },
            "parked_vehicles": [
                item for item in (actor_to_metadata(actor) for actor in self.parked_vehicles)
                if item is not None
            ],
            "coordinate_convention": {
                "raw_lidar": "CARLA LiDAR sensor local coordinates [x,y,z,intensity]",
                "bev": "ego vehicle coordinates; x+ forward is image up, y+ right is image right",
                "bev_indexing": "grid_x=floor((x-x_min)/resolution), grid_y=floor((y-y_min)/resolution), row=height-1-grid_x, col=grid_y",
                "sparse_depth": "depth bins on resized camera image, mask marks valid projected LiDAR pixels",
            },
        }
        calib_dir = os.path.join(self.session_dir, "calib")
        with open(os.path.join(calib_dir, "sensor_config.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        with open(os.path.join(calib_dir, "camera_intrinsics.json"), "w", encoding="utf-8") as f:
            json.dump(camera_intr, f, ensure_ascii=False, indent=2)
        with open(os.path.join(calib_dir, "camera_extrinsics.json"), "w", encoding="utf-8") as f:
            json.dump(camera_ext, f, ensure_ascii=False, indent=2)
        with open(os.path.join(calib_dir, "lidar_extrinsic.json"), "w", encoding="utf-8") as f:
            json.dump(transform_to_dict(lidar_transform), f, ensure_ascii=False, indent=2)

    def save_one_manual_cvt_sample(
        self,
        avm_arrays,
        control,
        velocity,
        vehicle_transform,
        lidar_snapshot=None,
        camera_snapshot=None,
        quiet=False,
        capture_mode="manual_one_shot_p_key",
        scene_prefix="manual",
        sample_metadata=None,
        fast_mode=False,
        pedestrian_actors_override=None,
    ):
        if self.recording:
            print("\n[P SAMPLE IGNORED] Stop R recording before one-shot sample capture.")
            return None

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        scene_id = "{}_{}".format(scene_prefix, ts)
        scene_dir = os.path.join(MANUAL_CVT_SAMPLE_ROOT, "sessions", scene_id)
        make_manual_cvt_sample_dirs(
            scene_dir,
            include_debug=not bool(fast_mode),
            include_lidar=lidar_snapshot is not None,
        )
        fname = "000000"

        camera_write_jobs = []
        for name in AVM_CONFIGS:
            arr = avm_arrays.get(name)
            if arr is not None:
                image_path = os.path.join(
                    scene_dir,
                    "images",
                    name,
                    fname + ".png",
                )
                compression = (
                    AUTO_FAST_PNG_COMPRESSION
                    if fast_mode
                    else PNG_COMPRESSION
                )
                if fast_mode:
                    camera_write_jobs.append(
                        AUTO_CAMERA_WRITE_POOL.submit(
                            write_legacy_camera_image,
                            image_path,
                            arr,
                            [cv2.IMWRITE_PNG_COMPRESSION, compression],
                        )
                    )
                else:
                    write_legacy_camera_image(
                        image_path,
                        arr,
                        [cv2.IMWRITE_PNG_COMPRESSION, compression],
                    )

        if fast_mode:
            label_vehicle_actors = [
                actor for actor in self.parked_vehicles
                if actor is not None
            ]
        else:
            label_vehicle_actors = collect_parking_label_vehicle_actors(
                self.world,
                ego_actor=self.vehicle,
                parked_vehicles=self.parked_vehicles,
                cfg=self.lidar_config,
                ego_transform=vehicle_transform,
                include_ego_bev_actors=True,
            )
        label_cfg = self.lidar_config
        static_vehicle_objects = self.static_vehicle_objects
        if static_vehicle_objects is None:
            static_vehicle_objects = collect_static_car_environment_objects(
                self.world,
                ego_transform=vehicle_transform,
                cfg=label_cfg,
            )
        if pedestrian_actors_override is not None:
            pedestrian_actors = [
                actor for actor in pedestrian_actors_override
                if actor is not None
            ]
        else:
            pedestrian_actors = collect_parking_label_pedestrian_actors(
                self.world,
                cfg=label_cfg,
                ego_transform=vehicle_transform,
            )
        det_grid = self.lidar_config.get("debug", {}).get("det_grid", [16, 16])
        if len(det_grid) != 2:
            det_grid = [16, 16]
        objects = build_label_debug_objects(
            vehicle_transform,
            label_vehicle_actors,
            label_cfg,
            det_grid,
            include_out_of_bev=not bool(fast_mode),
            static_vehicle_objects=static_vehicle_objects,
            pedestrian_actors=pedestrian_actors,
        )

        lidar_meta = {}
        lidar_vehicle_detection_meta = {"enabled": False, "reason": "no_lidar_points"}
        if lidar_snapshot is not None and lidar_snapshot.get("points") is not None:
            raw_points = lidar_snapshot["points"].astype(np.float32, copy=False)
            raw_lidar_path = os.path.join(scene_dir, "lidar", "raw", fname + ".npy")
            np.save(raw_lidar_path, raw_points)
            lidar_transform_for_label = (
                self.lidar_transform
                if self.lidar_transform is not None
                else carla_transform_from_config(self.lidar_config["lidar_transform"])
            )
            label_lidar_points = label_lidar_obstacle_points(
                raw_points,
                lidar_transform_for_label,
                label_cfg,
            )
            objects, lidar_vehicle_detection_meta = add_lidar_vehicle_boxes_from_slots(
                objects,
                label_lidar_points,
                label_cfg,
                det_grid,
            )
            lidar_meta = {
                "raw_path": os.path.relpath(raw_lidar_path, scene_dir),
                "carla_frame": lidar_snapshot.get("carla_frame"),
                "timestamp": lidar_snapshot.get("timestamp"),
                "point_count": int(raw_points.shape[0]),
                "vehicle_detection": lidar_vehicle_detection_meta,
            }

        objects, label_display_meta = filter_lidar_vehicle_and_available_slots(objects)
        targets = build_label_targets_npz(objects, label_cfg, det_grid)
        np.savez_compressed(os.path.join(scene_dir, "targets", fname + ".npz"), **targets)
        for camera_write_job in camera_write_jobs:
            camera_write_job.result()

        camera_frames = {}
        camera_timestamps = {}
        if camera_snapshot:
            camera_frames = {name: item.get("carla_frame") for name, item in camera_snapshot.items()}
            camera_timestamps = {name: item.get("timestamp") for name, item in camera_snapshot.items()}

        speed = 3.6 * (velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2) ** 0.5
        label_payload = {
            "frame_id": fname,
            "scene_id": scene_id,
            "capture_mode": capture_mode,
            "target_schema": {
                "version": "cvt_parking_vehicle_pedestrian_v1",
                "classes": list(CVT_LABEL_CLASSES),
                "num_anchors": int(CVT_LABEL_NUM_ANCHORS),
                "pedestrian_footprint": {
                    "shape": "circle",
                    "area_source": "fixed_average_person",
                    "average_area_m2": float(
                        CVT_PEDESTRIAN_AVERAGE_FOOTPRINT_AREA_M2
                    ),
                    "radius_m": float(
                        CVT_PEDESTRIAN_FOOTPRINT_RADIUS_M
                    ),
                },
            },
            "sample_metadata": dict(sample_metadata or {}),
            "weather": current_world_weather_metadata(self.world),
            "coordinate": {
                "type": "ego_vehicle",
                "origin": "ego_center",
                "x_axis": "forward",
                "y_axis": "right",
                "unit": "meter",
            },
            "ego_pose_world": transform_to_dict(vehicle_transform),
            "control": {
                "steer": float(control.steer),
                "throttle": float(control.throttle),
                "brake": float(control.brake),
                "reverse": bool(control.reverse),
                "speed_kmh": float(speed),
            },
            "camera_carla_frames": camera_frames,
            "camera_timestamps": camera_timestamps,
            "lidar": lidar_meta,
            "label_display": label_display_meta,
            "label_bev": {
                "wide_label_bev": False,
                "mode": "collector_default_20m_bev",
                "margin_m": 0.0,
                "bounds": label_cfg["bev_bounds"],
                "resolution": float(label_cfg["bev_resolution"]),
                "grid_shape": list(bev_grid_shape(label_cfg)),
                "det_grid": [int(det_grid[0]), int(det_grid[1])],
            },
            "objects": label_debug_json(objects),
        }
        write_json_file(os.path.join(scene_dir, "labels", fname + ".json"), label_payload)

        if not fast_mode:
            save_label_debug_visualizations(
                scene_dir,
                fname,
                avm_arrays,
                vehicle_transform,
                label_vehicle_actors,
                label_cfg,
                None,
                None,
                {
                    "save_label_bev": True,
                    "save_label_projection": True,
                    "save_label_json": True,
                    "det_grid": det_grid,
                },
                static_vehicle_objects=static_vehicle_objects,
                objects_override=objects,
            )

        camera_intr = {
            name: camera_intrinsics(AVM_WIDTH, AVM_HEIGHT, float(AVM_FOV))
            for name in AVM_CONFIGS
        }
        camera_ext = {
            name: transform_to_dict(carla.Transform(loc, rot))
            for name, (loc, rot) in AVM_CONFIGS.items()
        }
        lidar_transform = (
            self.lidar_transform
            if self.lidar_transform is not None
            else carla_transform_from_config(self.lidar_config["lidar_transform"])
        )
        slots = build_parking_slot_specs(self.lidar_config)
        world_settings = {}
        map_name = ""
        if self.world is not None:
            settings = self.world.get_settings()
            world_settings = {
                "synchronous_mode": bool(settings.synchronous_mode),
                "fixed_delta_seconds": settings.fixed_delta_seconds,
            }
            map_name = self.world.get_map().name

        write_json_file(os.path.join(scene_dir, "calib", "camera_intrinsics.json"), camera_intr)
        write_json_file(os.path.join(scene_dir, "calib", "camera_extrinsics.json"), camera_ext)
        write_json_file(os.path.join(scene_dir, "calib", "lidar_extrinsic.json"), transform_to_dict(lidar_transform))
        write_json_file(os.path.join(scene_dir, "slot_map", "parking_slots.json"), slots)
        write_json_file(os.path.join(scene_dir, "calib", "sensor_config.json"), {
            "scene_id": scene_id,
            "carla_map": map_name,
            "collection_fps": FPS,
            "world_settings": world_settings,
            "weather": label_payload["weather"],
            "target_schema": label_payload["target_schema"],
            "sample_metadata": dict(sample_metadata or {}),
            "camera": {
                "width": AVM_WIDTH,
                "height": AVM_HEIGHT,
                "fov": float(AVM_FOV),
                "names": list(AVM_CONFIGS.keys()),
                "stored_color_space": "sRGB",
                "stored_channel_order": "RGB",
            },
            "rgb_camera_intrinsics": camera_intr,
            "rgb_camera_transforms": camera_ext,
            "lidar_config_path": LIDAR_CONFIG_PATH,
            "lidar_extrinsic": transform_to_dict(lidar_transform),
            "label_bev": label_payload["label_bev"],
            "parking_slots": slots,
        })

        summary = {
            "scene_dir": scene_dir,
            "frame_id": fname,
            "capture_mode": capture_mode,
            "weather": label_payload["weather"],
            "object_count": len(objects),
            "parking_count": sum(1 for obj in objects if obj.get("class") == "parking"),
            "vehicle_count": sum(1 for obj in objects if obj.get("class") == "vehicle"),
            "pedestrian_count": sum(
                1 for obj in objects if obj.get("class") == "pedestrian"
            ),
            "in_bev_count": sum(1 for obj in objects if obj.get("in_bev_range", True)),
            "out_of_bev_count": sum(1 for obj in objects if not obj.get("in_bev_range", True)),
            "label_vehicle_actor_count": len(label_vehicle_actors),
            "label_pedestrian_actor_count": len(pedestrian_actors),
            "static_vehicle_count": len(static_vehicle_objects),
            "lidar_vehicle_detection": lidar_vehicle_detection_meta,
            "label_display": label_display_meta,
            "label_bev": label_payload["label_bev"],
            "target_schema": label_payload["target_schema"],
            "sample_metadata": dict(sample_metadata or {}),
            "fast_mode": bool(fast_mode),
            "target_shapes": {
                key: list(value.shape)
                for key, value in targets.items()
                if hasattr(value, "shape")
            },
        }
        write_json_file(os.path.join(scene_dir, "meta", "summary.json"), summary)
        if not fast_mode:
            save_label_overview(scene_dir, fname)

        if not quiet:
            print("\n[P SAMPLE SAVED] {}".format(scene_dir))
            print("[P SAMPLE] objects={} parking={} vehicle={} pedestrian={} BEV={} bounds={}".format(
                summary["object_count"],
                summary["parking_count"],
                summary["vehicle_count"],
                summary["pedestrian_count"],
                summary["label_bev"]["grid_shape"],
                summary["label_bev"]["bounds"],
            ))
            if not fast_mode:
                print("[P SAMPLE] overview={}".format(os.path.join(scene_dir, "debug_vis", fname + "_overview.png")))
        return scene_dir

    def _open_cvt_recording(self):
        self.cvt_runtime_error = None
        if not CVT_RECORD_INFERENCE_ENABLED:
            self.cvt_client = None
            self.cvt_queue = None
            self.cvt_thread = None
            self.cvt_csv_file = None
            self.cvt_csv_writer = None
            print("[CVT REC] disabled; recording saves cameras + state only")
            return

        for rel in (
            "cvt_bev/logs",
            "cvt_bev/prediction_json",
            "cvt_bev/seg_mask",
            "cvt_bev/seg_mask_png",
            "cvt_bev/snapshot",
        ):
            os.makedirs(os.path.join(self.session_dir, rel), exist_ok=True)
        self.cvt_csv_file = open(os.path.join(self.session_dir, "cvt_bev", "cvt_inference.csv"), "w", newline="")
        self.cvt_csv_writer = csv.writer(self.cvt_csv_file)
        self.cvt_csv_writer.writerow([
            "frame",
            "ok",
            "latency_ms",
            "parking_count",
            "vehicle_count",
            "free_slot_count",
            "seg_parking_pixels",
            "seg_vehicle_pixels",
            "seg_mask_npz",
            "seg_mask_png",
            "snapshot_png",
            "prediction_json",
            "error",
        ])

        config = {
            "enabled": bool(CVT_RECORD_INFERENCE_ENABLED),
            "checkpoint": CVT_RECORD_CHECKPOINT,
            "worker_python": CVT_RECORD_WORKER_PYTHON,
            "host": CVT_RECORD_HOST,
            "port": int(CVT_RECORD_PORT),
            "device": CVT_RECORD_DEVICE,
            "infer_every": int(CVT_RECORD_INFER_EVERY),
            "snapshot_every": int(CVT_RECORD_SNAPSHOT_EVERY),
            "connect_timeout_s": float(CVT_RECORD_CONNECT_TIMEOUT_S),
            "camera_order": list(CVT_CAMERA_NAMES),
            "queue_size": int(CVT_RECORD_QUEUE_SIZE),
            "stop_drain_timeout_s": float(CVT_RECORD_ASYNC_STOP_TIMEOUT_S),
            "queue_policy": "preserve_all_frames",
            "camera_image_format": RECORD_CAMERA_IMAGE_FORMAT,
            "camera_jpeg_quality": int(RECORD_CAMERA_JPEG_QUALITY),
            "stored_color_space": "sRGB",
            "stored_channel_order": "RGB",
            "save_seg_png": bool(CVT_RECORD_SAVE_SEG_PNG),
            "save_snapshot_png": bool(CVT_RECORD_SAVE_SNAPSHOT_PNG),
        }
        write_json_file(os.path.join(self.session_dir, "cvt_bev", "config.json"), config)

        self.cvt_client = CVTRecordingInferenceClient(
            CVT_RECORD_CHECKPOINT,
            CVT_RECORD_WORKER_PYTHON,
            CVT_RECORD_HOST,
            CVT_RECORD_PORT,
            CVT_RECORD_AUTHKEY,
            device=CVT_RECORD_DEVICE,
        )
        ok = self.cvt_client.start(self.session_dir, timeout_s=CVT_RECORD_CONNECT_TIMEOUT_S)
        if not ok:
            self.cvt_runtime_error = self.cvt_client.unavailable_reason
            print("[CVT REC] unavailable: {}".format(self.cvt_runtime_error))
            self.cvt_client = None
            self._write_cvt_csv_failure(0, self.cvt_runtime_error)
            return

        write_json_file(os.path.join(self.session_dir, "cvt_bev", "worker_status.json"), self.cvt_client.status or {})
        self.cvt_queue = queue.Queue(maxsize=CVT_RECORD_QUEUE_SIZE)
        self.cvt_thread = threading.Thread(
            target=self._cvt_prediction_worker_loop,
            name="cvt-recording-inference",
            daemon=True,
        )
        self.cvt_thread.start()
        print("[CVT REC] async queue={} snapshot_every={}".format(
            CVT_RECORD_QUEUE_SIZE,
            CVT_RECORD_SNAPSHOT_EVERY,
        ))

    def _close_cvt_recording(self):
        if self.cvt_queue is not None:
            self.cvt_queue.put(None)
        if self.cvt_thread is not None:
            self.cvt_thread.join(timeout=CVT_RECORD_ASYNC_STOP_TIMEOUT_S)
            if self.cvt_thread.is_alive():
                print("[CVT REC] async worker did not finish within {:.1f}s".format(
                    CVT_RECORD_ASYNC_STOP_TIMEOUT_S,
                ))
            self.cvt_thread = None
        self.cvt_queue = None
        if self.cvt_client is not None:
            self.cvt_client.shutdown()
            self.cvt_client = None
        if self.cvt_csv_file:
            self.cvt_csv_file.close()
            self.cvt_csv_file = None
            self.cvt_csv_writer = None

    def _write_cvt_csv_failure(self, frame_idx, error):
        if not self.cvt_csv_writer:
            return
        with self.cvt_csv_lock:
            if not self.cvt_csv_writer:
                return
            self.cvt_csv_writer.writerow([
                int(frame_idx),
                0,
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                str(error),
            ])
            self.cvt_csv_file.flush()

    def _save_vehicle_state_frame(
        self,
        fname,
        control,
        velocity,
        transform,
        camera_snapshot,
        collision_events,
        collision_impulse,
    ):
        speed = 3.6 * (velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2) ** 0.5
        camera_frames = {}
        camera_timestamps = {}
        if camera_snapshot:
            camera_frames = {name: item.get("carla_frame") for name, item in camera_snapshot.items()}
            camera_timestamps = {name: item.get("timestamp") for name, item in camera_snapshot.items()}

        payload = {
            "frame": int(self.frame_idx),
            "frame_id": fname,
            "side": self.side,
            "ego_pose_world": transform_to_dict(transform),
            "vehicle_transform": transform_to_dict(transform),
            "velocity": vector_to_dict(velocity),
            "speed_kmh": float(speed),
            "control": {
                "steer": float(control.steer),
                "throttle": float(control.throttle),
                "brake": float(control.brake),
                "reverse": bool(control.reverse),
                "longitudinal_signed": float(control_to_signed_longitudinal(control)),
                "hand_brake": bool(control.hand_brake),
                "manual_gear_shift": bool(control.manual_gear_shift),
            },
            "camera_carla_frames": camera_frames,
            "camera_timestamps": camera_timestamps,
            "collision": bool(collision_events),
            "collision_impulse": float(collision_impulse),
            "collision_events": collision_events or [],
        }
        if self.vehicle is not None:
            try:
                payload["angular_velocity"] = vector_to_dict(self.vehicle.get_angular_velocity())
            except Exception:
                pass
            try:
                payload["acceleration"] = vector_to_dict(self.vehicle.get_acceleration())
            except Exception:
                pass
            try:
                bbox = self.vehicle.bounding_box
                payload["vehicle_bounding_box"] = {
                    "location": vector_to_dict(bbox.location),
                    "extent": vector_to_dict(bbox.extent),
                }
            except Exception:
                pass

        write_json_file(os.path.join(self.session_dir, "state", fname + ".json"), payload)

    def _save_cvt_prediction_frame(self, fname, avm_arrays):
        if not self.cvt_csv_writer:
            return
        frame_idx = int(self.frame_idx)
        if frame_idx % CVT_RECORD_INFER_EVERY != 0:
            return
        if self.cvt_client is None:
            if self.cvt_runtime_error:
                self._write_cvt_csv_failure(frame_idx, self.cvt_runtime_error)
            return
        if self.cvt_queue is None:
            self._write_cvt_csv_failure(frame_idx, "CVT async queue is not running")
            return

        try:
            avm_copy = {
                name: arr.copy()
                for name, arr in avm_arrays.items()
                if arr is not None
            }
            job = (
                frame_idx,
                fname,
                avm_copy,
                CVT_RECORD_SAVE_SNAPSHOT_PNG and frame_idx % CVT_RECORD_SNAPSHOT_EVERY == 0,
            )
            self.cvt_queue.put(job)
            self.cvt_enqueued += 1
        except Exception as exc:
            self._write_cvt_csv_failure(frame_idx, "CVT enqueue failed: {}".format(exc))

    def _cvt_prediction_worker_loop(self):
        while True:
            job = self.cvt_queue.get()
            try:
                if job is None:
                    return
                self._run_cvt_prediction_job(*job)
            finally:
                self.cvt_queue.task_done()

    def _run_cvt_prediction_job(self, frame_idx, fname, avm_arrays, make_snapshot):
        if self.cvt_client is None:
            self._write_cvt_csv_failure(frame_idx, "CVT worker is not connected")
            return

        snapshot_path = ""
        seg_npz_path = ""
        seg_png_path = ""
        pred_json_path = ""
        try:
            reply = self.cvt_client.predict(frame_idx, avm_arrays, make_visualization=make_snapshot)
            if not reply.get("ok"):
                self._write_cvt_csv_failure(frame_idx, reply.get("error", "CVT prediction failed"))
                return

            seg_mask = np.asarray(reply.get("seg_mask", []), dtype=np.uint8)
            if seg_mask.ndim == 3 and seg_mask.shape[0] >= 2:
                seg_npz_path = os.path.join(self.session_dir, "cvt_bev", "seg_mask", fname + ".npz")
                np.savez_compressed(seg_npz_path, seg_mask=seg_mask)
                if CVT_RECORD_SAVE_SEG_PNG:
                    seg_png = render_cvt_seg_mask_bgr(seg_mask)
                    if seg_png is not None:
                        seg_png_path = os.path.join(self.session_dir, "cvt_bev", "seg_mask_png", fname + ".png")
                        cv2.imwrite(seg_png_path, seg_png, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])

            snapshot_png = reply.get("snapshot_png")
            if CVT_RECORD_SAVE_SNAPSHOT_PNG and snapshot_png:
                snapshot_path = os.path.join(self.session_dir, "cvt_bev", "snapshot", fname + ".png")
                with open(snapshot_path, "wb") as f:
                    f.write(snapshot_png)

            pred_json_path = os.path.join(self.session_dir, "cvt_bev", "prediction_json", fname + ".json")
            pred_payload = dict(reply)
            pred_payload.pop("seg_mask", None)
            pred_payload.pop("snapshot_png", None)
            pred_payload["paths"] = {
                "seg_mask_npz": relpath_or_none(seg_npz_path, self.session_dir),
                "seg_mask_png": relpath_or_none(seg_png_path, self.session_dir),
                "snapshot_png": relpath_or_none(snapshot_path, self.session_dir),
            }
            write_json_file(pred_json_path, pred_payload)

            seg_pixels = reply.get("seg_positive_pixels") or ["", ""]
            with self.cvt_csv_lock:
                if self.cvt_csv_writer:
                    self.cvt_csv_writer.writerow([
                        int(frame_idx),
                        1,
                        round(float(reply.get("latency_ms", 0.0)), 3),
                        len(reply.get("slots", [])),
                        len(reply.get("vehicles", [])),
                        len(reply.get("free_slots", [])),
                        seg_pixels[0] if len(seg_pixels) > 0 else "",
                        seg_pixels[1] if len(seg_pixels) > 1 else "",
                        relpath_or_none(seg_npz_path, self.session_dir),
                        relpath_or_none(seg_png_path, self.session_dir),
                        relpath_or_none(snapshot_path, self.session_dir),
                        relpath_or_none(pred_json_path, self.session_dir),
                        "",
                    ])
                    self.cvt_csv_file.flush()
        except Exception as exc:
            self.cvt_runtime_error = str(exc)
            print("[CVT REC] prediction disabled after error: {}".format(self.cvt_runtime_error))
            self._write_cvt_csv_failure(frame_idx, self.cvt_runtime_error)
            if self.cvt_client is not None:
                self.cvt_client.shutdown()
                self.cvt_client = None

    def _close_csv(self):
        if self.csv_file:
            self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None

    def stop_session(self):
        self.recording = False
        self._close_csv()
        print(f"\n[녹화 종료] 저장 프레임: {self.frame_idx}장")
        print(f"[저장 완료] {self.session_dir}")
        print("[저장 횟수] {}".format(saved_recording_frame_count_text(self)))

    def _delete_session_dir(self, reason):
        import shutil

        discard_dir = self.session_dir
        deleted = False
        if discard_dir and os.path.isdir(discard_dir):
            shutil.rmtree(discard_dir)
            deleted = True
        print(f"[폐기] {reason}  삭제됨: {discard_dir}")
        return deleted

    def discard_session(self, reason="사용자 폐기"):
        if not self.recording:
            print("\n[폐기 무시] 녹화 중인 세션이 없습니다.")
            return

        discarded_frames = self.frame_idx
        self.recording = False
        self._close_csv()
        if self._delete_session_dir(f"{reason}  저장 프레임: {discarded_frames}장"):
            adjust_saved_recording_frame_count(self, self.side, -discarded_frames)

    def save_frame(self, avm_arrays, control, velocity, transform, lidar_snapshot=None):
        if not self.recording:
            return
        fname = f"{self.frame_idx:06d}"

        # AVM 4방향 카메라
        for name, arr in avm_arrays.items():
            if arr is not None:
                save_record_camera_image(os.path.join(self.session_dir, "avm", name), fname, arr)

        self._save_lidar_frame(fname, avm_arrays, transform, lidar_snapshot)

        # 제어값 + 위치
        speed = 3.6 * (velocity.x**2 + velocity.y**2 + velocity.z**2) ** 0.5
        rel_x = transform.location.x - PARKING_GOAL_X
        rel_y = transform.location.y - PARKING_GOAL_Y
        yaw_rad = math.radians(transform.rotation.yaw)
        self.csv_writer.writerow([
            self.frame_idx,
            round(control.steer, 4),
            round(control.throttle, 4),
            round(control.brake, 4),
            int(control.reverse),
            round(control_to_signed_longitudinal(control), 4),
            round(speed, 2),
            round(rel_x, 3),
            round(rel_y, 3),
            round(math.sin(yaw_rad), 6),
            round(math.cos(yaw_rad), 6),
            0,
            0.0,
        ])
        self.frame_idx += 1
        adjust_saved_recording_frame_count(self, self.side, 1)

    def _save_lidar_frame(self, fname, avm_arrays, vehicle_transform, lidar_snapshot):
        if not self.lidar_config.get("lidar_enabled", False):
            return
        if lidar_snapshot is None or lidar_snapshot.get("points") is None:
            return

        raw_points = lidar_snapshot["points"]
        if self.lidar_config.get("lidar_save_raw", False):
            np.save(
                os.path.join(self.session_dir, "lidar", "raw", fname + ".npy"),
                raw_points.astype(np.float32, copy=False),
            )

        lidar_transform = (
            self.lidar_transform
            if self.lidar_transform is not None
            else carla_transform_from_config(self.lidar_config["lidar_transform"])
        )
        points_ego = lidar_points_to_ego(raw_points, lidar_transform)
        maps = lidar_points_to_bev_maps(points_ego, self.lidar_config)
        target = target_slot_bev(vehicle_transform, self.lidar_config)

        if self.lidar_config.get("lidar_save_bev", False):
            for key, arr in maps.items():
                np.save(os.path.join(self.session_dir, "bev", key, fname + ".npy"), arr)
            np.save(os.path.join(self.session_dir, "bev", "target_slot", fname + ".npy"), target)
            legacy_bev = render_legacy_bev_image(maps["lidar_occ"], maps["lidar_safe"], target, self.lidar_config)
            cv2.imwrite(os.path.join(self.session_dir, "bev", fname + ".png"), legacy_bev)

        projection_debug = {}
        if self.lidar_config.get("lidar_save_sparse_depth", False):
            for cam, (loc, rot) in AVM_CONFIGS.items():
                camera_transform = carla.Transform(loc, rot)
                label, mask, projected = project_lidar_to_camera(points_ego, camera_transform, self.lidar_config)
                np.save(os.path.join(self.session_dir, "depth", cam, fname + "_depth_label.npy"), label)
                np.save(os.path.join(self.session_dir, "depth", cam, fname + "_depth_mask.npy"), mask)
                projection_debug[cam] = projected

        frame_meta = {
            "collector_frame": int(self.frame_idx),
            "weather": current_world_weather_metadata(self.world),
            "lidar_carla_frame": lidar_snapshot.get("carla_frame"),
            "lidar_timestamp": lidar_snapshot.get("timestamp"),
            "lidar_point_count": int(raw_points.shape[0]),
            "vehicle_transform": transform_to_dict(vehicle_transform),
        }
        with open(os.path.join(self.session_dir, "meta", fname + ".json"), "w", encoding="utf-8") as f:
            json.dump(frame_meta, f, ensure_ascii=False, indent=2)

        debug = self.lidar_config.get("debug", {})
        every = max(1, int(debug.get("save_every_n_frames", 10)))
        if self.frame_idx % every != 0:
            return
        if debug.get("save_bev_png", False):
            debug_bev = render_lidar_debug_bev(maps, target, self.lidar_config)
            cv2.imwrite(os.path.join(self.session_dir, "debug", "lidar_bev", fname + ".png"), debug_bev)
        if debug.get("save_projection_overlay", False) and projection_debug:
            for cam, projected in projection_debug.items():
                overlay = render_projection_overlay(avm_arrays.get(cam), projected, self.lidar_config)
                if overlay is not None:
                    cv2.imwrite(
                        os.path.join(self.session_dir, "debug", "projection", cam, fname + ".png"),
                        overlay,
                    )

class DataCollector:
    def __init__(
        self,
        lidar_config=None,
        world=None,
        vehicle=None,
        lidar_transform=None,
        parked_vehicles=None,
        collision_buffer=None,
        static_vehicle_objects=None,
    ):
        self.recording = False
        self.frame_idx = 0
        self.session_dir = None
        self.session_ts = None
        self.csv_writer = None
        self.csv_file = None
        self.side = DEFAULT_SAVE_SIDE
        self.lidar_config = lidar_config or LIDAR_CONFIG
        self.world = world
        self.vehicle = vehicle
        self.lidar_transform = lidar_transform
        self.parked_vehicles = parked_vehicles or []
        self.collision_buffer = collision_buffer
        self.static_vehicle_objects = static_vehicle_objects
        self.cvt_client = None
        self.cvt_csv_file = None
        self.cvt_csv_writer = None
        self.cvt_runtime_error = None
        self.cvt_queue = None
        self.cvt_thread = None
        self.cvt_csv_lock = threading.Lock()
        self.cvt_enqueued = 0
        self.cvt_dropped = 0
        self.saved_recording_frames = count_saved_recording_frames_by_side()

    def set_side(self, side):
        side = side.upper()
        if side not in SIDE_SAVE_DIRS:
            return
        if self.recording:
            print("\n[SIDE] Cannot change side while recording. Stop or discard first.")
            return
        self.side = side
        os.makedirs(SIDE_SAVE_DIRS[self.side], exist_ok=True)
        print("\n[SIDE] {} -> {}".format(self.side, SIDE_SAVE_DIRS[self.side]))

    def start_session(self):
        self.session_dir, self.session_ts = make_session_dir(self.side)
        if self.collision_buffer is not None:
            self.collision_buffer["events"] = []
            self.collision_buffer["last_event"] = None
        self._prepare_sensor_dirs()
        self._write_session_metadata()
        self.csv_file = open(os.path.join(self.session_dir, "labels.csv"), "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            "frame", "steer", "throttle", "brake", "reverse",
            "longitudinal_signed",
            "speed_kmh", "rel_x", "rel_y", "rel_yaw_sin", "rel_yaw_cos",
            "collision", "collision_impulse",
        ])
        self._open_cvt_recording()
        self.frame_idx = 0
        self.recording = True
        print("[SIDE] {} -> {}".format(self.side, SIDE_SAVE_DIRS[self.side]))
        print("\n[REC START] {}".format(self.session_dir))
        print("[INFO] Continuous recording: every frame is kept until R is pressed again.")
        if self.lidar_config.get("lidar_enabled", False):
            h, w = bev_grid_shape(self.lidar_config)
            print(
                "[LiDAR] enabled raw={} bev={} sparse_depth={} BEV={}x{} res={:.2f}m".format(
                    self.lidar_config.get("lidar_save_raw", False),
                    self.lidar_config.get("lidar_save_bev", False),
                    self.lidar_config.get("lidar_save_sparse_depth", False),
                    h,
                    w,
                    float(self.lidar_config["bev_resolution"]),
                )
            )

    def _prepare_sensor_dirs(self):
        dirs = [
            "calib",
            "meta",
            "slot_map",
            "state",
        ]
        for cam in AVM_CONFIGS:
            dirs.append(os.path.join("avm", cam))
        if CVT_RECORD_INFERENCE_ENABLED:
            dirs.extend([
                "cvt_bev/logs",
                "cvt_bev/prediction_json",
                "cvt_bev/seg_mask",
                "cvt_bev/seg_mask_png",
                "cvt_bev/snapshot",
            ])
        if self.lidar_config.get("lidar_enabled", False):
            dirs.extend([
                "lidar/raw",
                "bev",
                "bev/lidar_occ",
                "bev/lidar_safe",
                "bev/lidar_density",
                "bev/lidar_height",
                "bev/lidar_distance",
                "bev/target_slot",
                "debug/lidar_bev",
                "debug/projection/front",
                "debug/projection/rear",
                "debug/projection/left",
                "debug/projection/right",
                "debug_vis",
                "debug_vis/projection/front",
                "debug_vis/projection/rear",
                "debug_vis/projection/left",
                "debug_vis/projection/right",
            ])
            for cam in AVM_CONFIGS:
                dirs.append(os.path.join("depth", cam))
        for rel in dirs:
            os.makedirs(os.path.join(self.session_dir, rel), exist_ok=True)

    def _write_session_metadata(self):
        world_settings = {}
        map_name = ""
        if self.world is not None:
            settings = self.world.get_settings()
            world_settings = {
                "synchronous_mode": bool(settings.synchronous_mode),
                "fixed_delta_seconds": settings.fixed_delta_seconds,
            }
            map_name = self.world.get_map().name

        camera_intr = {
            name: camera_intrinsics(AVM_WIDTH, AVM_HEIGHT, float(AVM_FOV))
            for name in AVM_CONFIGS
        }
        camera_ext = {
            name: transform_to_dict(carla.Transform(loc, rot))
            for name, (loc, rot) in AVM_CONFIGS.items()
        }
        lidar_transform = (
            self.lidar_transform
            if self.lidar_transform is not None
            else carla_transform_from_config(self.lidar_config["lidar_transform"])
        )
        h, w = bev_grid_shape(self.lidar_config)
        parking_slots = build_parking_slot_specs(self.lidar_config)
        metadata = {
            "session_id": self.session_ts,
            "session_dir": self.session_dir,
            "side": self.side,
            "carla_map": map_name,
            "vehicle_blueprint": VEHICLE_FILTER,
            "collection_fps": FPS,
            "world_settings": world_settings,
            "weather_at_start": current_world_weather_metadata(self.world),
            "rgb_camera_names": list(AVM_CONFIGS.keys()),
            "rgb_camera_transforms": camera_ext,
            "rgb_camera_intrinsics": camera_intr,
            "recording_image_save": {
                "camera_image_format": RECORD_CAMERA_IMAGE_FORMAT,
                "camera_jpeg_quality": int(RECORD_CAMERA_JPEG_QUALITY),
                "stored_color_space": "sRGB",
                "stored_channel_order": "RGB",
            },
            "control_label_schema": {
                "raw_columns": ["steer", "throttle", "brake", "reverse"],
                "longitudinal_signed": "brake_priority: -brake if brake > 1e-5 else throttle",
                "recommended_action_keys": ["steer", "longitudinal_signed", "reverse"],
            },
            "recording_cvt_inference": {
                "enabled": bool(CVT_RECORD_INFERENCE_ENABLED),
                "checkpoint": CVT_RECORD_CHECKPOINT,
                "worker_python": CVT_RECORD_WORKER_PYTHON,
                "host": CVT_RECORD_HOST,
                "port": int(CVT_RECORD_PORT),
                "device": CVT_RECORD_DEVICE,
                "infer_every": int(CVT_RECORD_INFER_EVERY),
                "snapshot_every": int(CVT_RECORD_SNAPSHOT_EVERY),
                "camera_order": list(CVT_CAMERA_NAMES),
                "outputs": {
                    "raw_mask_npz": "cvt_bev/seg_mask/<frame>.npz",
                    "mask_png": "cvt_bev/seg_mask_png/<frame>.png",
                    "worker_snapshot_png": "cvt_bev/snapshot/<frame>.png",
                    "prediction_json": "cvt_bev/prediction_json/<frame>.json",
                    "summary_csv": "cvt_bev/cvt_inference.csv",
                },
                "save_seg_png": bool(CVT_RECORD_SAVE_SEG_PNG),
                "save_snapshot_png": bool(CVT_RECORD_SAVE_SNAPSHOT_PNG),
            },
            "lidar_config_path": LIDAR_CONFIG_PATH,
            "lidar_config": self.lidar_config,
            "lidar_extrinsic": transform_to_dict(lidar_transform),
            "bev_shape": {"height_x_cells": h, "width_y_cells": w},
            "target_parking_slot": {
                "x": PARKING_GOAL_X,
                "y": PARKING_GOAL_Y,
                "yaw": PARKING_GOAL_YAW,
                "length": self.lidar_config.get("target_slot", {}).get("length", 5.0),
                "width": self.lidar_config.get("target_slot", {}).get("width", PARKED_SLOT_SPACING_M),
            },
            "parking_slots": parking_slots,
            "label_debug": {
                "enabled": bool(self.lidar_config.get("debug", {}).get("save_label_bev", False)),
                "det_grid": self.lidar_config.get("debug", {}).get("det_grid", [16, 16]),
                "corner_order": ["entry_left", "entry_right", "back_right", "back_left"],
                "entry_edge": [0, 1],
            },
            "parked_vehicles": [
                item for item in (actor_to_metadata(actor) for actor in self.parked_vehicles)
                if item is not None
            ],
            "coordinate_convention": {
                "raw_lidar": "CARLA LiDAR sensor local coordinates [x,y,z,intensity]",
                "bev": "ego vehicle coordinates; x+ forward is image up, y+ right is image right",
                "bev_indexing": "grid_x=floor((x-x_min)/resolution), grid_y=floor((y-y_min)/resolution), row=height-1-grid_x, col=grid_y",
                "label_polygon_order": "corner0=entry-left, corner1=entry-right, corner2=back-right, corner3=back-left",
                "det_grid": "16x16 default over the same BEV image; cell is assigned by object center pixel",
                "sparse_depth": "depth bins on camera image, mask marks valid projected LiDAR pixels",
            },
        }
        calib_dir = os.path.join(self.session_dir, "calib")
        with open(os.path.join(calib_dir, "sensor_config.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        with open(os.path.join(self.session_dir, "slot_map", "parking_slots.json"), "w", encoding="utf-8") as f:
            json.dump(parking_slots, f, ensure_ascii=False, indent=2)
        with open(os.path.join(calib_dir, "camera_intrinsics.json"), "w", encoding="utf-8") as f:
            json.dump(camera_intr, f, ensure_ascii=False, indent=2)
        with open(os.path.join(calib_dir, "camera_extrinsics.json"), "w", encoding="utf-8") as f:
            json.dump(camera_ext, f, ensure_ascii=False, indent=2)
        with open(os.path.join(calib_dir, "lidar_extrinsic.json"), "w", encoding="utf-8") as f:
            json.dump(transform_to_dict(lidar_transform), f, ensure_ascii=False, indent=2)

    def save_one_manual_cvt_sample(
        self,
        avm_arrays,
        control,
        velocity,
        vehicle_transform,
        lidar_snapshot=None,
        camera_snapshot=None,
        quiet=False,
        capture_mode="manual_one_shot_p_key",
        scene_prefix="manual",
        sample_metadata=None,
        fast_mode=False,
        pedestrian_actors_override=None,
    ):
        if self.recording:
            print("\n[P SAMPLE IGNORED] Stop R recording before one-shot sample capture.")
            return None

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        scene_id = "{}_{}".format(scene_prefix, ts)
        scene_dir = os.path.join(MANUAL_CVT_SAMPLE_ROOT, "sessions", scene_id)
        make_manual_cvt_sample_dirs(
            scene_dir,
            include_debug=not bool(fast_mode),
            include_lidar=lidar_snapshot is not None,
        )
        fname = "000000"

        camera_write_jobs = []
        for name in AVM_CONFIGS:
            arr = avm_arrays.get(name)
            if arr is not None:
                image_path = os.path.join(
                    scene_dir,
                    "images",
                    name,
                    fname + ".png",
                )
                compression = (
                    AUTO_FAST_PNG_COMPRESSION
                    if fast_mode
                    else PNG_COMPRESSION
                )
                if fast_mode:
                    camera_write_jobs.append(
                        AUTO_CAMERA_WRITE_POOL.submit(
                            write_legacy_camera_image,
                            image_path,
                            arr,
                            [cv2.IMWRITE_PNG_COMPRESSION, compression],
                        )
                    )
                else:
                    write_legacy_camera_image(
                        image_path,
                        arr,
                        [cv2.IMWRITE_PNG_COMPRESSION, compression],
                    )

        if fast_mode:
            label_vehicle_actors = [
                actor for actor in self.parked_vehicles
                if actor is not None
            ]
        else:
            label_vehicle_actors = collect_parking_label_vehicle_actors(
                self.world,
                ego_actor=self.vehicle,
                parked_vehicles=self.parked_vehicles,
                cfg=self.lidar_config,
                ego_transform=vehicle_transform,
                include_ego_bev_actors=True,
            )
        label_cfg = self.lidar_config
        static_vehicle_objects = self.static_vehicle_objects
        if static_vehicle_objects is None:
            static_vehicle_objects = collect_static_car_environment_objects(
                self.world,
                ego_transform=vehicle_transform,
                cfg=label_cfg,
            )
        if pedestrian_actors_override is not None:
            pedestrian_actors = [
                actor for actor in pedestrian_actors_override
                if actor is not None
            ]
        else:
            pedestrian_actors = collect_parking_label_pedestrian_actors(
                self.world,
                cfg=label_cfg,
                ego_transform=vehicle_transform,
            )
        det_grid = self.lidar_config.get("debug", {}).get("det_grid", [16, 16])
        if len(det_grid) != 2:
            det_grid = [16, 16]
        objects = build_label_debug_objects(
            vehicle_transform,
            label_vehicle_actors,
            label_cfg,
            det_grid,
            include_out_of_bev=not bool(fast_mode),
            static_vehicle_objects=static_vehicle_objects,
            pedestrian_actors=pedestrian_actors,
        )

        lidar_meta = {}
        lidar_vehicle_detection_meta = {"enabled": False, "reason": "no_lidar_points"}
        if lidar_snapshot is not None and lidar_snapshot.get("points") is not None:
            raw_points = lidar_snapshot["points"].astype(np.float32, copy=False)
            raw_lidar_path = os.path.join(scene_dir, "lidar", "raw", fname + ".npy")
            np.save(raw_lidar_path, raw_points)
            lidar_transform_for_label = (
                self.lidar_transform
                if self.lidar_transform is not None
                else carla_transform_from_config(self.lidar_config["lidar_transform"])
            )
            label_lidar_points = label_lidar_obstacle_points(
                raw_points,
                lidar_transform_for_label,
                label_cfg,
            )
            objects, lidar_vehicle_detection_meta = add_lidar_vehicle_boxes_from_slots(
                objects,
                label_lidar_points,
                label_cfg,
                det_grid,
            )
            lidar_meta = {
                "raw_path": os.path.relpath(raw_lidar_path, scene_dir),
                "carla_frame": lidar_snapshot.get("carla_frame"),
                "timestamp": lidar_snapshot.get("timestamp"),
                "point_count": int(raw_points.shape[0]),
                "vehicle_detection": lidar_vehicle_detection_meta,
            }

        objects, label_display_meta = filter_lidar_vehicle_and_available_slots(objects)
        targets = build_label_targets_npz(objects, label_cfg, det_grid)
        np.savez_compressed(os.path.join(scene_dir, "targets", fname + ".npz"), **targets)
        for camera_write_job in camera_write_jobs:
            camera_write_job.result()

        camera_frames = {}
        camera_timestamps = {}
        if camera_snapshot:
            camera_frames = {name: item.get("carla_frame") for name, item in camera_snapshot.items()}
            camera_timestamps = {name: item.get("timestamp") for name, item in camera_snapshot.items()}

        speed = 3.6 * (velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2) ** 0.5
        label_payload = {
            "frame_id": fname,
            "scene_id": scene_id,
            "capture_mode": capture_mode,
            "target_schema": {
                "version": "cvt_parking_vehicle_pedestrian_v1",
                "classes": list(CVT_LABEL_CLASSES),
                "num_anchors": int(CVT_LABEL_NUM_ANCHORS),
                "pedestrian_footprint": {
                    "shape": "circle",
                    "area_source": "fixed_average_person",
                    "average_area_m2": float(
                        CVT_PEDESTRIAN_AVERAGE_FOOTPRINT_AREA_M2
                    ),
                    "radius_m": float(
                        CVT_PEDESTRIAN_FOOTPRINT_RADIUS_M
                    ),
                },
            },
            "sample_metadata": dict(sample_metadata or {}),
            "weather": current_world_weather_metadata(self.world),
            "coordinate": {
                "type": "ego_vehicle",
                "origin": "ego_center",
                "x_axis": "forward",
                "y_axis": "right",
                "unit": "meter",
            },
            "ego_pose_world": transform_to_dict(vehicle_transform),
            "control": {
                "steer": float(control.steer),
                "throttle": float(control.throttle),
                "brake": float(control.brake),
                "reverse": bool(control.reverse),
                "speed_kmh": float(speed),
            },
            "camera_carla_frames": camera_frames,
            "camera_timestamps": camera_timestamps,
            "lidar": lidar_meta,
            "label_display": label_display_meta,
            "label_bev": {
                "wide_label_bev": False,
                "mode": "collector_default_20m_bev",
                "margin_m": 0.0,
                "bounds": label_cfg["bev_bounds"],
                "resolution": float(label_cfg["bev_resolution"]),
                "grid_shape": list(bev_grid_shape(label_cfg)),
                "det_grid": [int(det_grid[0]), int(det_grid[1])],
            },
            "objects": label_debug_json(objects),
        }
        write_json_file(os.path.join(scene_dir, "labels", fname + ".json"), label_payload)

        if not fast_mode:
            save_label_debug_visualizations(
                scene_dir,
                fname,
                avm_arrays,
                vehicle_transform,
                label_vehicle_actors,
                label_cfg,
                None,
                None,
                {
                    "save_label_bev": True,
                    "save_label_projection": True,
                    "save_label_json": True,
                    "det_grid": det_grid,
                },
                static_vehicle_objects=static_vehicle_objects,
                objects_override=objects,
            )

        camera_intr = {
            name: camera_intrinsics(AVM_WIDTH, AVM_HEIGHT, float(AVM_FOV))
            for name in AVM_CONFIGS
        }
        camera_ext = {
            name: transform_to_dict(carla.Transform(loc, rot))
            for name, (loc, rot) in AVM_CONFIGS.items()
        }
        lidar_transform = (
            self.lidar_transform
            if self.lidar_transform is not None
            else carla_transform_from_config(self.lidar_config["lidar_transform"])
        )
        slots = build_parking_slot_specs(self.lidar_config)
        world_settings = {}
        map_name = ""
        if self.world is not None:
            settings = self.world.get_settings()
            world_settings = {
                "synchronous_mode": bool(settings.synchronous_mode),
                "fixed_delta_seconds": settings.fixed_delta_seconds,
            }
            map_name = self.world.get_map().name

        write_json_file(os.path.join(scene_dir, "calib", "camera_intrinsics.json"), camera_intr)
        write_json_file(os.path.join(scene_dir, "calib", "camera_extrinsics.json"), camera_ext)
        write_json_file(os.path.join(scene_dir, "calib", "lidar_extrinsic.json"), transform_to_dict(lidar_transform))
        write_json_file(os.path.join(scene_dir, "slot_map", "parking_slots.json"), slots)
        write_json_file(os.path.join(scene_dir, "calib", "sensor_config.json"), {
            "scene_id": scene_id,
            "carla_map": map_name,
            "collection_fps": FPS,
            "world_settings": world_settings,
            "weather": label_payload["weather"],
            "target_schema": label_payload["target_schema"],
            "sample_metadata": dict(sample_metadata or {}),
            "camera": {
                "width": AVM_WIDTH,
                "height": AVM_HEIGHT,
                "fov": float(AVM_FOV),
                "names": list(AVM_CONFIGS.keys()),
                "stored_color_space": "sRGB",
                "stored_channel_order": "RGB",
            },
            "rgb_camera_intrinsics": camera_intr,
            "rgb_camera_transforms": camera_ext,
            "lidar_config_path": LIDAR_CONFIG_PATH,
            "lidar_extrinsic": transform_to_dict(lidar_transform),
            "label_bev": label_payload["label_bev"],
            "parking_slots": slots,
        })

        summary = {
            "scene_dir": scene_dir,
            "frame_id": fname,
            "capture_mode": capture_mode,
            "weather": label_payload["weather"],
            "object_count": len(objects),
            "parking_count": sum(1 for obj in objects if obj.get("class") == "parking"),
            "vehicle_count": sum(1 for obj in objects if obj.get("class") == "vehicle"),
            "pedestrian_count": sum(
                1 for obj in objects if obj.get("class") == "pedestrian"
            ),
            "in_bev_count": sum(1 for obj in objects if obj.get("in_bev_range", True)),
            "out_of_bev_count": sum(1 for obj in objects if not obj.get("in_bev_range", True)),
            "label_vehicle_actor_count": len(label_vehicle_actors),
            "label_pedestrian_actor_count": len(pedestrian_actors),
            "static_vehicle_count": len(static_vehicle_objects),
            "lidar_vehicle_detection": lidar_vehicle_detection_meta,
            "label_display": label_display_meta,
            "label_bev": label_payload["label_bev"],
            "target_schema": label_payload["target_schema"],
            "sample_metadata": dict(sample_metadata or {}),
            "fast_mode": bool(fast_mode),
            "target_shapes": {
                key: list(value.shape)
                for key, value in targets.items()
                if hasattr(value, "shape")
            },
        }
        write_json_file(os.path.join(scene_dir, "meta", "summary.json"), summary)
        if not fast_mode:
            save_label_overview(scene_dir, fname)

        if not quiet:
            print("\n[P SAMPLE SAVED] {}".format(scene_dir))
            print("[P SAMPLE] objects={} parking={} vehicle={} pedestrian={} BEV={} bounds={}".format(
                summary["object_count"],
                summary["parking_count"],
                summary["vehicle_count"],
                summary["pedestrian_count"],
                summary["label_bev"]["grid_shape"],
                summary["label_bev"]["bounds"],
            ))
            if not fast_mode:
                print("[P SAMPLE] overview={}".format(os.path.join(scene_dir, "debug_vis", fname + "_overview.png")))
        return scene_dir

    def _open_cvt_recording(self):
        self.cvt_runtime_error = None
        if not CVT_RECORD_INFERENCE_ENABLED:
            self.cvt_client = None
            self.cvt_queue = None
            self.cvt_thread = None
            self.cvt_csv_file = None
            self.cvt_csv_writer = None
            print("[CVT REC] disabled; recording saves cameras + state only")
            return

        for rel in (
            "cvt_bev/logs",
            "cvt_bev/prediction_json",
            "cvt_bev/seg_mask",
            "cvt_bev/seg_mask_png",
            "cvt_bev/snapshot",
        ):
            os.makedirs(os.path.join(self.session_dir, rel), exist_ok=True)
        self.cvt_csv_file = open(os.path.join(self.session_dir, "cvt_bev", "cvt_inference.csv"), "w", newline="")
        self.cvt_csv_writer = csv.writer(self.cvt_csv_file)
        self.cvt_csv_writer.writerow([
            "frame",
            "ok",
            "latency_ms",
            "parking_count",
            "vehicle_count",
            "free_slot_count",
            "seg_parking_pixels",
            "seg_vehicle_pixels",
            "seg_mask_npz",
            "seg_mask_png",
            "snapshot_png",
            "prediction_json",
            "error",
        ])

        config = {
            "enabled": bool(CVT_RECORD_INFERENCE_ENABLED),
            "checkpoint": CVT_RECORD_CHECKPOINT,
            "worker_python": CVT_RECORD_WORKER_PYTHON,
            "host": CVT_RECORD_HOST,
            "port": int(CVT_RECORD_PORT),
            "device": CVT_RECORD_DEVICE,
            "infer_every": int(CVT_RECORD_INFER_EVERY),
            "snapshot_every": int(CVT_RECORD_SNAPSHOT_EVERY),
            "connect_timeout_s": float(CVT_RECORD_CONNECT_TIMEOUT_S),
            "camera_order": list(CVT_CAMERA_NAMES),
            "queue_size": int(CVT_RECORD_QUEUE_SIZE),
            "stop_drain_timeout_s": float(CVT_RECORD_ASYNC_STOP_TIMEOUT_S),
            "queue_policy": "preserve_all_frames",
            "camera_image_format": RECORD_CAMERA_IMAGE_FORMAT,
            "camera_jpeg_quality": int(RECORD_CAMERA_JPEG_QUALITY),
            "stored_color_space": "sRGB",
            "stored_channel_order": "RGB",
            "save_seg_png": bool(CVT_RECORD_SAVE_SEG_PNG),
            "save_snapshot_png": bool(CVT_RECORD_SAVE_SNAPSHOT_PNG),
        }
        write_json_file(os.path.join(self.session_dir, "cvt_bev", "config.json"), config)

        self.cvt_client = CVTRecordingInferenceClient(
            CVT_RECORD_CHECKPOINT,
            CVT_RECORD_WORKER_PYTHON,
            CVT_RECORD_HOST,
            CVT_RECORD_PORT,
            CVT_RECORD_AUTHKEY,
            device=CVT_RECORD_DEVICE,
        )
        ok = self.cvt_client.start(self.session_dir, timeout_s=CVT_RECORD_CONNECT_TIMEOUT_S)
        if not ok:
            self.cvt_runtime_error = self.cvt_client.unavailable_reason
            print("[CVT REC] unavailable: {}".format(self.cvt_runtime_error))
            self.cvt_client = None
            self._write_cvt_csv_failure(0, self.cvt_runtime_error)
            return

        write_json_file(os.path.join(self.session_dir, "cvt_bev", "worker_status.json"), self.cvt_client.status or {})
        self.cvt_queue = queue.Queue(maxsize=CVT_RECORD_QUEUE_SIZE)
        self.cvt_thread = threading.Thread(
            target=self._cvt_prediction_worker_loop,
            name="cvt-recording-inference",
            daemon=True,
        )
        self.cvt_thread.start()
        print("[CVT REC] async queue={} snapshot_every={}".format(
            CVT_RECORD_QUEUE_SIZE,
            CVT_RECORD_SNAPSHOT_EVERY,
        ))

    def _close_cvt_recording(self):
        if self.cvt_queue is not None:
            self.cvt_queue.put(None)
        if self.cvt_thread is not None:
            self.cvt_thread.join(timeout=CVT_RECORD_ASYNC_STOP_TIMEOUT_S)
            if self.cvt_thread.is_alive():
                print("[CVT REC] async worker did not finish within {:.1f}s".format(
                    CVT_RECORD_ASYNC_STOP_TIMEOUT_S,
                ))
            self.cvt_thread = None
        self.cvt_queue = None
        if self.cvt_client is not None:
            self.cvt_client.shutdown()
            self.cvt_client = None
        if self.cvt_csv_file:
            self.cvt_csv_file.close()
            self.cvt_csv_file = None
            self.cvt_csv_writer = None

    def _write_cvt_csv_failure(self, frame_idx, error):
        if not self.cvt_csv_writer:
            return
        with self.cvt_csv_lock:
            if not self.cvt_csv_writer:
                return
            self.cvt_csv_writer.writerow([
                int(frame_idx),
                0,
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                str(error),
            ])
            self.cvt_csv_file.flush()

    def _save_vehicle_state_frame(
        self,
        fname,
        control,
        velocity,
        transform,
        camera_snapshot,
        collision_events,
        collision_impulse,
    ):
        speed = 3.6 * (velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2) ** 0.5
        camera_frames = {}
        camera_timestamps = {}
        if camera_snapshot:
            camera_frames = {name: item.get("carla_frame") for name, item in camera_snapshot.items()}
            camera_timestamps = {name: item.get("timestamp") for name, item in camera_snapshot.items()}

        payload = {
            "frame": int(self.frame_idx),
            "frame_id": fname,
            "side": self.side,
            "ego_pose_world": transform_to_dict(transform),
            "vehicle_transform": transform_to_dict(transform),
            "velocity": vector_to_dict(velocity),
            "speed_kmh": float(speed),
            "control": {
                "steer": float(control.steer),
                "throttle": float(control.throttle),
                "brake": float(control.brake),
                "reverse": bool(control.reverse),
                "longitudinal_signed": float(control_to_signed_longitudinal(control)),
                "hand_brake": bool(control.hand_brake),
                "manual_gear_shift": bool(control.manual_gear_shift),
            },
            "camera_carla_frames": camera_frames,
            "camera_timestamps": camera_timestamps,
            "collision": bool(collision_events),
            "collision_impulse": float(collision_impulse),
            "collision_events": collision_events or [],
        }
        if self.vehicle is not None:
            try:
                payload["angular_velocity"] = vector_to_dict(self.vehicle.get_angular_velocity())
            except Exception:
                pass
            try:
                payload["acceleration"] = vector_to_dict(self.vehicle.get_acceleration())
            except Exception:
                pass
            try:
                bbox = self.vehicle.bounding_box
                payload["vehicle_bounding_box"] = {
                    "location": vector_to_dict(bbox.location),
                    "extent": vector_to_dict(bbox.extent),
                }
            except Exception:
                pass

        write_json_file(os.path.join(self.session_dir, "state", fname + ".json"), payload)

    def _save_cvt_prediction_frame(self, fname, avm_arrays):
        if not self.cvt_csv_writer:
            return
        frame_idx = int(self.frame_idx)
        if frame_idx % CVT_RECORD_INFER_EVERY != 0:
            return
        if self.cvt_client is None:
            if self.cvt_runtime_error:
                self._write_cvt_csv_failure(frame_idx, self.cvt_runtime_error)
            return
        if self.cvt_queue is None:
            self._write_cvt_csv_failure(frame_idx, "CVT async queue is not running")
            return

        try:
            avm_copy = {
                name: arr.copy()
                for name, arr in avm_arrays.items()
                if arr is not None
            }
            job = (
                frame_idx,
                fname,
                avm_copy,
                CVT_RECORD_SAVE_SNAPSHOT_PNG and frame_idx % CVT_RECORD_SNAPSHOT_EVERY == 0,
            )
            self.cvt_queue.put(job)
            self.cvt_enqueued += 1
        except Exception as exc:
            self._write_cvt_csv_failure(frame_idx, "CVT enqueue failed: {}".format(exc))

    def _cvt_prediction_worker_loop(self):
        while True:
            job = self.cvt_queue.get()
            try:
                if job is None:
                    return
                self._run_cvt_prediction_job(*job)
            finally:
                self.cvt_queue.task_done()

    def _run_cvt_prediction_job(self, frame_idx, fname, avm_arrays, make_snapshot):
        if self.cvt_client is None:
            self._write_cvt_csv_failure(frame_idx, "CVT worker is not connected")
            return

        snapshot_path = ""
        seg_npz_path = ""
        seg_png_path = ""
        pred_json_path = ""
        try:
            reply = self.cvt_client.predict(frame_idx, avm_arrays, make_visualization=make_snapshot)
            if not reply.get("ok"):
                self._write_cvt_csv_failure(frame_idx, reply.get("error", "CVT prediction failed"))
                return

            seg_mask = np.asarray(reply.get("seg_mask", []), dtype=np.uint8)
            if seg_mask.ndim == 3 and seg_mask.shape[0] >= 2:
                seg_npz_path = os.path.join(self.session_dir, "cvt_bev", "seg_mask", fname + ".npz")
                np.savez_compressed(seg_npz_path, seg_mask=seg_mask)
                if CVT_RECORD_SAVE_SEG_PNG:
                    seg_png = render_cvt_seg_mask_bgr(seg_mask)
                    if seg_png is not None:
                        seg_png_path = os.path.join(self.session_dir, "cvt_bev", "seg_mask_png", fname + ".png")
                        cv2.imwrite(seg_png_path, seg_png, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])

            snapshot_png = reply.get("snapshot_png")
            if CVT_RECORD_SAVE_SNAPSHOT_PNG and snapshot_png:
                snapshot_path = os.path.join(self.session_dir, "cvt_bev", "snapshot", fname + ".png")
                with open(snapshot_path, "wb") as f:
                    f.write(snapshot_png)

            pred_json_path = os.path.join(self.session_dir, "cvt_bev", "prediction_json", fname + ".json")
            pred_payload = dict(reply)
            pred_payload.pop("seg_mask", None)
            pred_payload.pop("snapshot_png", None)
            pred_payload["paths"] = {
                "seg_mask_npz": relpath_or_none(seg_npz_path, self.session_dir),
                "seg_mask_png": relpath_or_none(seg_png_path, self.session_dir),
                "snapshot_png": relpath_or_none(snapshot_path, self.session_dir),
            }
            write_json_file(pred_json_path, pred_payload)

            seg_pixels = reply.get("seg_positive_pixels") or ["", ""]
            with self.cvt_csv_lock:
                if self.cvt_csv_writer:
                    self.cvt_csv_writer.writerow([
                        int(frame_idx),
                        1,
                        round(float(reply.get("latency_ms", 0.0)), 3),
                        len(reply.get("slots", [])),
                        len(reply.get("vehicles", [])),
                        len(reply.get("free_slots", [])),
                        seg_pixels[0] if len(seg_pixels) > 0 else "",
                        seg_pixels[1] if len(seg_pixels) > 1 else "",
                        relpath_or_none(seg_npz_path, self.session_dir),
                        relpath_or_none(seg_png_path, self.session_dir),
                        relpath_or_none(snapshot_path, self.session_dir),
                        relpath_or_none(pred_json_path, self.session_dir),
                        "",
                    ])
                    self.cvt_csv_file.flush()
        except Exception as exc:
            self.cvt_runtime_error = str(exc)
            print("[CVT REC] prediction disabled after error: {}".format(self.cvt_runtime_error))
            self._write_cvt_csv_failure(frame_idx, self.cvt_runtime_error)
            if self.cvt_client is not None:
                self.cvt_client.shutdown()
                self.cvt_client = None

    def _close_csv(self):
        if self.csv_file:
            self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None

    def stop_session(self):
        self.recording = False
        self._close_csv()
        self._close_cvt_recording()
        print("\n[REC STOP] saved frames: {}".format(self.frame_idx))
        print("[SAVED] {}".format(self.session_dir))
        print("[COUNT] {}".format(saved_recording_frame_count_text(self)))

    def _delete_session_dir(self, reason):
        discard_dir = self.session_dir
        deleted = False
        if discard_dir and os.path.isdir(discard_dir):
            shutil.rmtree(discard_dir)
            deleted = True
        print("[DISCARDED] {} -> {}".format(reason, discard_dir))
        return deleted

    def discard_session(self, reason="user discard"):
        if not self.recording:
            print("\n[DISCARD IGNORED] no active recording.")
            return
        discarded_frames = self.frame_idx
        self.recording = False
        self._close_csv()
        self._close_cvt_recording()
        if self._delete_session_dir("{} saved_frames={}".format(reason, discarded_frames)):
            adjust_saved_recording_frame_count(self, self.side, -discarded_frames)

    def save_frame(self, avm_arrays, control, velocity, transform, lidar_snapshot=None, camera_snapshot=None):
        if not self.recording:
            return
        fname = f"{self.frame_idx:06d}"
        collision_events = consume_collision_events(self.collision_buffer)
        collision_impulse = 0.0
        if collision_events:
            collision_impulse = max(float(event.get("impulse_norm", 0.0)) for event in collision_events)

        for name, arr in avm_arrays.items():
            if arr is not None:
                save_record_camera_image(os.path.join(self.session_dir, "avm", name), fname, arr)

        self._save_lidar_frame(
            fname,
            avm_arrays,
            transform,
            lidar_snapshot,
            camera_snapshot,
            collision_events,
            collision_impulse,
        )
        self._save_vehicle_state_frame(
            fname,
            control,
            velocity,
            transform,
            camera_snapshot,
            collision_events,
            collision_impulse,
        )
        self._save_cvt_prediction_frame(fname, avm_arrays)

        speed = 3.6 * (velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2) ** 0.5
        rel_x = transform.location.x - PARKING_GOAL_X
        rel_y = transform.location.y - PARKING_GOAL_Y
        rel_yaw_rad = math.radians(transform.rotation.yaw - PARKING_GOAL_YAW)
        self.csv_writer.writerow([
            self.frame_idx,
            round(control.steer, 4),
            round(control.throttle, 4),
            round(control.brake, 4),
            int(control.reverse),
            round(control_to_signed_longitudinal(control), 4),
            round(speed, 2),
            round(rel_x, 3),
            round(rel_y, 3),
            round(math.sin(rel_yaw_rad), 6),
            round(math.cos(rel_yaw_rad), 6),
            int(bool(collision_events)),
            round(collision_impulse, 6),
        ])
        self.frame_idx += 1
        adjust_saved_recording_frame_count(self, self.side, 1)

    def _save_lidar_frame(
        self,
        fname,
        avm_arrays,
        vehicle_transform,
        lidar_snapshot,
        camera_snapshot=None,
        collision_events=None,
        collision_impulse=0.0,
    ):
        if not self.lidar_config.get("lidar_enabled", False):
            return
        if lidar_snapshot is None or lidar_snapshot.get("points") is None:
            return

        raw_points = lidar_snapshot["points"]
        if self.lidar_config.get("lidar_save_raw", False):
            np.save(
                os.path.join(self.session_dir, "lidar", "raw", fname + ".npy"),
                raw_points.astype(np.float32, copy=False),
            )

        debug = self.lidar_config.get("debug", {})
        every = max(1, int(debug.get("save_every_n_frames", 10)))
        save_debug_this_frame = self.frame_idx % every == 0
        save_bev = self.lidar_config.get("lidar_save_bev", False)
        save_sparse_depth = self.lidar_config.get("lidar_save_sparse_depth", False)
        save_debug_bev = save_debug_this_frame and debug.get("save_bev_png", False)
        save_debug_projection = save_debug_this_frame and debug.get("save_projection_overlay", False)
        save_label_bev = save_debug_this_frame and debug.get("save_label_bev", False)
        save_label_projection = save_debug_this_frame and debug.get("save_label_projection", False)
        save_label_json = save_debug_this_frame and debug.get("save_label_json", False)

        points_ego = None
        maps = None
        target = None
        projection_debug = {}

        if save_bev or save_sparse_depth or save_debug_bev or save_debug_projection or save_label_bev:
            lidar_transform = (
                self.lidar_transform
                if self.lidar_transform is not None
                else carla_transform_from_config(self.lidar_config["lidar_transform"])
            )
            points_ego = lidar_points_to_ego(raw_points, lidar_transform)

        if save_bev or save_debug_bev or save_label_bev:
            maps = lidar_points_to_bev_maps(points_ego, self.lidar_config)
            target = target_slot_bev(vehicle_transform, self.lidar_config)

        if save_bev:
            for key, arr in maps.items():
                np.save(os.path.join(self.session_dir, "bev", key, fname + ".npy"), arr)
            np.save(os.path.join(self.session_dir, "bev", "target_slot", fname + ".npy"), target)
            legacy_bev = render_legacy_bev_image(maps["lidar_occ"], maps["lidar_safe"], target, self.lidar_config)
            cv2.imwrite(os.path.join(self.session_dir, "bev", fname + ".png"), legacy_bev)

        if save_sparse_depth:
            for cam, (loc, rot) in AVM_CONFIGS.items():
                camera_transform = carla.Transform(loc, rot)
                label, mask, projected = project_lidar_to_camera(points_ego, camera_transform, self.lidar_config)
                np.save(os.path.join(self.session_dir, "depth", cam, fname + "_depth_label.npy"), label)
                np.save(os.path.join(self.session_dir, "depth", cam, fname + "_depth_mask.npy"), mask)
                projection_debug[cam] = projected

        frame_meta = {
            "collector_frame": int(self.frame_idx),
            "weather": current_world_weather_metadata(self.world),
            "side": self.side,
            "lidar_carla_frame": lidar_snapshot.get("carla_frame"),
            "lidar_timestamp": lidar_snapshot.get("timestamp"),
            "lidar_point_count": int(raw_points.shape[0]),
            "camera_carla_frames": {},
            "camera_timestamps": {},
            "collision": bool(collision_events),
            "collision_impulse": float(collision_impulse),
            "collision_events": collision_events or [],
            "vehicle_transform": transform_to_dict(vehicle_transform),
        }
        if camera_snapshot:
            frame_meta["camera_carla_frames"] = {
                name: value.get("carla_frame") for name, value in camera_snapshot.items()
            }
            frame_meta["camera_timestamps"] = {
                name: value.get("timestamp") for name, value in camera_snapshot.items()
            }
        with open(os.path.join(self.session_dir, "meta", fname + ".json"), "w", encoding="utf-8") as f:
            json.dump(frame_meta, f, ensure_ascii=False, indent=2)

        if save_debug_bev and maps is not None:
            debug_bev = render_lidar_debug_bev(maps, target, self.lidar_config)
            cv2.imwrite(os.path.join(self.session_dir, "debug", "lidar_bev", fname + ".png"), debug_bev)
        if save_debug_projection and projection_debug:
            for cam, projected in projection_debug.items():
                overlay = render_projection_overlay(avm_arrays.get(cam), projected, self.lidar_config)
                if overlay is not None:
                    cv2.imwrite(
                        os.path.join(self.session_dir, "debug", "projection", cam, fname + ".png"),
                        overlay,
                    )
        if save_label_bev or save_label_projection or save_label_json:
            save_label_debug_visualizations(
                self.session_dir,
                fname,
                avm_arrays,
                vehicle_transform,
                self.parked_vehicles,
                self.lidar_config,
                maps,
                target,
                {
                    "save_label_bev": save_label_bev,
                    "save_label_projection": save_label_projection,
                    "save_label_json": save_label_json,
                    "det_grid": debug.get("det_grid", [16, 16]),
                },
            )


def main():
    if os.name != "nt":
        os.environ["DISPLAY"]        = ":0"
        os.environ["SDL_VIDEODRIVER"] = "x11"

    host = get_windows_host()
    print(f"Windows CARLA 서버: {host}:2000")

    client = carla.Client(host, 2000)
    client.set_timeout(30.0)
    client.load_world("Town05")
    world = client.get_world()
    default_weather = getattr(carla.WeatherParameters, "ClearNoon", None)
    if default_weather is not None:
        world.set_weather(default_weather)
    all_weather_presets = available_weather_presets(carla)
    cvt_weather_presets = available_cvt_collection_weather_presets(carla)
    current_weather = world.get_weather()
    weather_index = matching_weather_preset_index(
        current_weather,
        cvt_weather_presets,
    )
    all_weather_index = matching_weather_preset_index(
        current_weather,
        all_weather_presets,
    )
    current_weather_name = (
        all_weather_presets[all_weather_index][0]
        if all_weather_index >= 0 else "Custom"
    )
    print(
        "[WEATHER] current={} | C cycle={} | Shift+C previous".format(
            current_weather_name,
            [name for name, _ in cvt_weather_presets],
        )
    )
    print(f"맵: {world.get_map().name}")

    # 시작부터 탑다운 스펙테이터 뷰
    spectator = world.get_spectator()
    spectator.set_transform(carla.Transform(
        carla.Location(x=-10.39, y=-29.43, z=50.0),
        carla.Rotation(pitch=-90, yaw=0, roll=0)
    ))

    original_settings = world.get_settings()
    settings = world.get_settings()
    sim_cfg = LIDAR_CONFIG.get("simulation", {})
    collection_sync = bool(sim_cfg.get("synchronous_mode", False))
    settings.synchronous_mode = collection_sync
    if collection_sync:
        settings.fixed_delta_seconds = float(sim_cfg.get("fixed_delta_seconds", 1.0 / float(FPS)))
    world.apply_settings(settings)
    print(
        "[SIM] synchronous_mode={} fixed_delta_seconds={} collector_fps={}".format(
            world.get_settings().synchronous_mode,
            world.get_settings().fixed_delta_seconds,
            FPS,
        )
    )

    bp_lib = world.get_blueprint_library()
    parked_vehicles = spawn_parked_vehicles(client, world, bp_lib)

    # 차량 스폰
    vehicle_bp  = bp_lib.filter(VEHICLE_FILTER)[0]
    spawn_point = carla.Transform(
        carla.Location(x=SPAWN_X, y=SPAWN_Y, z=SPAWN_Z),
        carla.Rotation(yaw=SPAWN_YAW)
    )
    vehicle = world.spawn_actor(vehicle_bp, spawn_point)
    print(f"차량 스폰: {vehicle.type_id}  위치: ({SPAWN_X}, {SPAWN_Y})  Yaw: {SPAWN_YAW}")

    # ── AVM 카메라 4개 ────────────────────────────────────
    avm_cameras = {}
    avm_buffers = {name: [None, None, None] for name in AVM_CONFIGS}
    lidar_sensor = None
    lidar_transform = None
    collision_sensor = None
    collision_buffer = {
        "events": [],
        "last_event": None,
        "count": 0,
    }
    lidar_buffer = {
        "points": None,
        "carla_frame": None,
        "timestamp": None,
        "point_count": 0,
    }
    topdown_camera = None
    topdown_buffer = [None]

    avm_bp = bp_lib.find("sensor.camera.rgb")
    avm_bp.set_attribute("image_size_x", str(AVM_WIDTH))
    avm_bp.set_attribute("image_size_y", str(AVM_HEIGHT))
    avm_bp.set_attribute("fov", AVM_FOV)

    for name, (loc, rot) in AVM_CONFIGS.items():
        cam = world.spawn_actor(
            avm_bp,
            carla.Transform(loc, rot),
            attach_to=vehicle
        )
        avm_cameras[name] = cam

        cam.listen(make_camera_callback(avm_buffers[name]))

    print(f"4-way cameras spawned: {list(avm_cameras.keys())}")

    if LIDAR_CONFIG.get("lidar_enabled", False):
        lidar_sensor, lidar_transform = spawn_lidar_sensor(world, bp_lib, vehicle, LIDAR_CONFIG)
        lidar_sensor.listen(make_lidar_callback(lidar_buffer))
        print(
            "[LiDAR] spawned blueprint={} channels={} range={}m pps={} rotation_hz={} sensor_tick={}".format(
                LIDAR_CONFIG["lidar_blueprint"],
                LIDAR_CONFIG["lidar_channels"],
                LIDAR_CONFIG["lidar_range"],
                LIDAR_CONFIG["lidar_points_per_second"],
                LIDAR_CONFIG["lidar_rotation_frequency"],
                LIDAR_CONFIG["lidar_sensor_tick"],
            )
        )
    else:
        print("[LiDAR] disabled by config")

    collision_bp = bp_lib.find("sensor.other.collision")
    collision_sensor = world.spawn_actor(collision_bp, carla.Transform(), attach_to=vehicle)
    collision_sensor.listen(make_collision_callback(collision_buffer))
    print("[Collision] sensor attached")

    topdown_bp = bp_lib.find("sensor.camera.rgb")
    topdown_bp.set_attribute("image_size_x", str(TOPDOWN_SIZE))
    topdown_bp.set_attribute("image_size_y", str(TOPDOWN_SIZE))
    topdown_bp.set_attribute("fov", TOPDOWN_FOV)
    if topdown_bp.has_attribute("sensor_tick"):
        topdown_bp.set_attribute(
            "sensor_tick",
            str(float(AUTO_TOPDOWN_SENSOR_TICK_S)),
        )
    topdown_camera = world.spawn_actor(
        topdown_bp,
        carla.Transform(
            carla.Location(x=SPAWN_X, y=SPAWN_Y, z=SPAWN_Z + TOPDOWN_HEIGHT),
            carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0),
        ),
    )
    topdown_camera.listen(make_camera_callback(topdown_buffer))
    cv2.namedWindow(TOPDOWN_WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(TOPDOWN_WINDOW_NAME, TOPDOWN_SIZE, TOPDOWN_SIZE)
    print("Topdown camera spawned")

    # CARLA environment objects are static for the lifetime of the map. Query
    # them once so fast O-key collection does not rescan the whole world for
    # every single saved frame.
    auto_static_vehicle_objects = collect_static_car_environment_objects(
        world,
        ego_transform=None,
        cfg=LIDAR_CONFIG,
    )
    auto_obstacle_polygons = collect_auto_collection_obstacle_polygons(
        world,
        vehicle,
        parked_vehicles,
        LIDAR_CONFIG,
        static_vehicle_objects=auto_static_vehicle_objects,
    )
    collector = DataCollector(
        LIDAR_CONFIG,
        world=world,
        vehicle=vehicle,
        lidar_transform=lidar_transform,
        parked_vehicles=parked_vehicles,
        collision_buffer=collision_buffer,
        static_vehicle_objects=auto_static_vehicle_objects,
    )
    print("[DATA_ROOT] {}".format(DATA_ROOT))
    print("[SIDE] 1=L -> {}".format(SIDE_SAVE_DIRS["L"]))
    print("[SIDE] 2=R -> {}".format(SIDE_SAVE_DIRS["R"]))

    # ── pygame ───────────────────────────────────────────
    pygame.init()
    HUD_H  = 96
    view_mode = 1   # 0: 전면, 1: 4방향
    win_h = IMG_HEIGHT * 2 + HUD_H if view_mode == 1 else IMG_HEIGHT + HUD_H
    screen = pygame.display.set_mode((IMG_WIDTH, win_h))
    pygame.display.set_caption("CARLA CVT Data Collector | C: Weather | P: One-shot | O: Auto | R: Continuous Record | ESC: Quit")
    font  = pygame.font.SysFont("monospace", 16)
    clock = pygame.time.Clock()

    control   = carla.VehicleControl()
    manual_sample_requested = False
    weather_settle_ticks = 0
    auto_collect = {
        "enabled": False,
        "target": int(AUTO_COLLECTION_TARGET),
        "saved": 0,
        "pending": False,
        "settle_ticks": 0,
        "last_meta": {},
        "failed_candidates": 0,
        "sequence": [],
        "used_slot_ids": set(),
        "pedestrians": [],
        "pedestrian_meta": {},
        "pedestrian_spawned_total": 0,
        "parked_layout_meta": {},
        "last_parked_signature": (),
        "parked_vehicle_observations_total": 0,
        "ground_cache": {},
        "started_at": None,
        "obstacle_polygons": auto_obstacle_polygons,
    }
    print("\nControls: W/S drive, A/D steer, Space brake, C/Shift+C weather, P one-shot sample, O auto samples, 1=L folder, 2=R folder, 7=flip topdown 180, R continuous record start/stop, T discard current run, Tab view, ESC quit")
    print("\n조작키: W(전진) S(후진) AD(조향) Space(브레이크) R(녹화/저장) T(폐기) Tab(뷰전환) ESC(종료)")

    loop_iteration = 0
    try:
        while True:
            startup_probe = loop_iteration == 0
            if startup_probe:
                print("[STARTUP] entering collector event loop")
            clock.tick(0 if auto_collect["enabled"] else FPS)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return
                    if event.key == pygame.K_TAB:
                        view_mode = (view_mode + 1) % 2
                        win_h = IMG_HEIGHT * 2 + HUD_H if view_mode == 1 else IMG_HEIGHT + HUD_H
                        screen = pygame.display.set_mode((IMG_WIDTH, win_h))
                    if event.key == pygame.K_c:
                        try:
                            reverse_weather = bool(event.mod & pygame.KMOD_SHIFT)
                            weather_index, current_weather_name = step_weather(
                                world,
                                cvt_weather_presets,
                                weather_index,
                                reverse=reverse_weather,
                            )
                            weather_settle_ticks = int(CVT_WEATHER_SETTLE_TICKS)
                            print(
                                "\n[WEATHER] {} ({}) settle_ticks={}".format(
                                    current_weather_name,
                                    "previous" if reverse_weather else "next",
                                    weather_settle_ticks,
                                )
                            )
                        except Exception as exc:
                            print("\n[WEATHER ERROR] {}".format(exc))
                    if event.key == pygame.K_p:
                        if auto_collect["enabled"]:
                            print("\n[P SAMPLE IGNORED] Auto collection is running. Press O to stop it first.")
                        elif collector.recording:
                            print("\n[P SAMPLE IGNORED] Stop R recording before one-shot sample capture.")
                        else:
                            manual_sample_requested = True
                        t = vehicle.get_transform()
                        print(f"[위치] x={t.location.x:.3f}  y={t.location.y:.3f}"
                              f"  z={t.location.z:.3f}  yaw={t.rotation.yaw:.3f}")
                    if event.key == pygame.K_o:
                        if collector.recording:
                            print("\n[AUTO IGNORED] Stop R recording before auto sample collection.")
                        else:
                            destroy_auto_pedestrians(
                                client,
                                auto_collect.get("pedestrians", []),
                            )
                            auto_collect["pedestrians"] = []
                            auto_collect["enabled"] = not auto_collect["enabled"]
                            auto_collect["pending"] = False
                            auto_collect["settle_ticks"] = 0
                            auto_collect["sequence"] = []
                            auto_collect["used_slot_ids"] = set()
                            if auto_collect["enabled"]:
                                auto_collect["saved"] = 0
                                auto_collect["failed_candidates"] = 0
                                auto_collect["pedestrian_spawned_total"] = 0
                                auto_collect["parked_layout_meta"] = {}
                                auto_collect["last_parked_signature"] = ()
                                auto_collect["parked_vehicle_observations_total"] = 0
                                auto_collect["pedestrian_meta"] = {}
                                auto_collect["started_at"] = time.time()
                                auto_collect["obstacle_polygons"] = (
                                    collect_auto_collection_obstacle_polygons(
                                        world,
                                        vehicle,
                                        parked_vehicles,
                                        LIDAR_CONFIG,
                                        static_vehicle_objects=auto_static_vehicle_objects,
                                    )
                                )
                                print(
                                    "\n[AUTO START] target={} mode=random_safe_person+random_parked fast={} people={}..{} parked={:.0%}..{:.0%} settle_ticks={}".format(
                                        auto_collect["target"],
                                        bool(AUTO_COLLECTION_FAST_MODE),
                                        int(AUTO_PEDESTRIAN_MIN_COUNT),
                                        int(AUTO_PEDESTRIAN_MAX_COUNT),
                                        float(AUTO_PARKED_MIN_OCCUPANCY),
                                        float(AUTO_PARKED_MAX_OCCUPANCY),
                                        AUTO_COLLECTION_SETTLE_TICKS,
                                    )
                                )
                            else:
                                elapsed = max(
                                    time.time() - float(
                                        auto_collect.get("started_at") or time.time()
                                    ),
                                    1e-6,
                                )
                                print(
                                    "\n[AUTO STOP] saved={} people={} rate={:.2f} samples/s".format(
                                        auto_collect["saved"],
                                        auto_collect["pedestrian_spawned_total"],
                                        auto_collect["saved"] / elapsed,
                                    )
                                )
                    if event.key in (pygame.K_1, pygame.K_KP1):
                        collector.set_side("L")
                    if event.key in (pygame.K_2, pygame.K_KP2):
                        collector.set_side("R")
                    if event.key in (pygame.K_7, pygame.K_KP7):
                        next_flip = not bool(TOPDOWN_VIEW_STATE.get("flip_vertical", False))
                        TOPDOWN_VIEW_STATE["flip_vertical"] = next_flip
                        TOPDOWN_VIEW_STATE["flip_horizontal"] = next_flip
                        TOPDOWN_CLICK_STATE["last_click"] = None
                        print(
                            "\n[TOPDOWN] 180 flip {}".format(
                                "ON" if next_flip else "OFF"
                            )
                        )
                    if event.key == pygame.K_r:
                        if auto_collect["enabled"]:
                            print("\n[REC IGNORED] Auto collection is running. Press O to stop it first.")
                        elif collector.recording:
                            collector.stop_session()
                        else:
                            collector.start_session()
                    if event.key == pygame.K_t:
                        collector.discard_session()

            if startup_probe:
                print("[STARTUP] input processing ready")
            keys = pygame.key.get_pressed()

            vel       = vehicle.get_velocity()
            speed_now = 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
            brake_pressed = keys[pygame.K_SPACE]

            if auto_collect["enabled"]:
                control.reverse = False
                control.throttle = 0.0
                control.brake = 1.0
                control.steer = 0.0
                control.hand_brake = True
            else:
                if keys[pygame.K_s]:
                    control.reverse  = True
                    control.throttle = 0.0 if speed_now >= MAX_REV_KMH else 0.6
                    control.brake    = 0.3 if speed_now >= MAX_REV_KMH else 0.0
                elif keys[pygame.K_w]:
                    control.reverse  = False
                    control.throttle = 0.0 if speed_now >= MAX_FWD_KMH else 0.6
                    control.brake    = 0.3 if speed_now >= MAX_FWD_KMH else 0.0
                else:
                    control.throttle = 0.0
                    control.brake    = 0.0

                if brake_pressed:
                    control.throttle = 0.0
                    control.brake = 1.0

                control.steer      = (-0.5 if keys[pygame.K_a] else
                                       0.5 if keys[pygame.K_d] else 0.0)
                control.hand_brake = False

            if auto_collect["enabled"] and not auto_collect["pending"]:
                if auto_collect["saved"] >= auto_collect["target"]:
                    auto_collect["enabled"] = False
                    auto_collect["sequence"] = []
                    print("\n[AUTO DONE] saved={}".format(auto_collect["saved"]))
                else:
                    if AUTO_RANDOM_PARKED_VEHICLES:
                        # Move ego out of the lot so its previous pose cannot
                        # make the next layout systematically leave one slot empty.
                        destroy_auto_pedestrians(
                            client,
                            auto_collect.get("pedestrians", []),
                        )
                        auto_collect["pedestrians"] = []
                        staging_transform = carla.Transform(
                            carla.Location(x=SPAWN_X, y=SPAWN_Y, z=SPAWN_Z),
                            carla.Rotation(yaw=SPAWN_YAW),
                        )
                        teleport_vehicle_for_auto_sample(vehicle, staging_transform)
                        destroy_parked_vehicles(client, parked_vehicles)
                        new_parked_vehicles, parked_layout_meta = (
                            spawn_random_parked_vehicles(
                                client,
                                world,
                                bp_lib,
                                cfg=LIDAR_CONFIG,
                                sample_index=auto_collect["saved"],
                                previous_signature=auto_collect.get(
                                    "last_parked_signature",
                                    (),
                                ),
                            )
                        )
                        parked_vehicles[:] = new_parked_vehicles
                        collector.parked_vehicles = parked_vehicles
                        auto_collect["parked_layout_meta"] = parked_layout_meta
                        auto_collect["last_parked_signature"] = tuple(
                            parked_layout_meta.get("occupied_slot_ids", [])
                        )
                        # A forward sequence would otherwise reuse the same
                        # parked scene. O mode promises a new scene per image.
                        auto_collect["sequence"] = []
                        auto_collect["obstacle_polygons"] = (
                            collect_auto_collection_obstacle_polygons(
                                world,
                                vehicle,
                                parked_vehicles,
                                LIDAR_CONFIG,
                                static_vehicle_objects=auto_static_vehicle_objects,
                            )
                        )
                        if not parked_vehicles:
                            auto_collect["enabled"] = False
                            print(
                                "\n[AUTO STOP] random parked-car spawn failed meta={}".format(
                                    parked_layout_meta
                                )
                            )
                            continue
                    if auto_collect.get("sequence"):
                        sequence_item = auto_collect["sequence"].pop(0)
                        candidate_transform = sequence_item.get("transform")
                        candidate_meta = dict(sequence_item.get("meta", {}))
                        candidate_meta["sequence_remaining"] = int(len(auto_collect["sequence"]))
                    else:
                        candidate_transform, candidate_meta = sample_auto_collection_transform(
                            world,
                            vehicle,
                            parked_vehicles,
                            LIDAR_CONFIG,
                            static_vehicle_objects=auto_static_vehicle_objects,
                            skip_slot_ids=auto_collect.get("used_slot_ids", set()),
                            obstacle_polygons=auto_collect.get(
                                "obstacle_polygons"
                            ),
                        )
                        sequence_tail = []
                        if isinstance(candidate_meta, dict):
                            sequence_tail = candidate_meta.pop("_sequence_tail", []) or []
                        auto_collect["sequence"] = list(sequence_tail)
                    if isinstance(candidate_meta, dict) and candidate_meta.get("slot_cycle_wrapped"):
                        auto_collect["used_slot_ids"] = set()
                    slot_id_for_cycle = str(candidate_meta.get("slot_id", "")) if isinstance(candidate_meta, dict) else ""
                    if slot_id_for_cycle:
                        auto_collect.setdefault("used_slot_ids", set()).add(slot_id_for_cycle)
                    if isinstance(candidate_meta, dict):
                        candidate_meta["random_parked_vehicles"] = dict(
                            auto_collect.get("parked_layout_meta", {})
                        )
                    auto_collect["last_meta"] = candidate_meta
                    if candidate_transform is None:
                        auto_collect["sequence"] = []
                        auto_collect["failed_candidates"] += 1
                        if AUTO_RANDOM_PARKED_VEHICLES:
                            print("\n[AUTO RETRY] no safe candidate; rerolling parked cars meta={}".format(candidate_meta))
                        else:
                            auto_collect["enabled"] = False
                            print("\n[AUTO STOP] no safe candidate found meta={}".format(candidate_meta))
                    else:
                        destroy_auto_pedestrians(
                            client,
                            auto_collect.get("pedestrians", []),
                        )
                        auto_collect["pedestrians"] = []
                        teleport_vehicle_for_auto_sample(vehicle, candidate_transform)
                        pedestrian_actors, pedestrian_meta = spawn_auto_pedestrians(
                            client,
                            world,
                            bp_lib,
                            vehicle,
                            candidate_transform,
                            parked_vehicles,
                            LIDAR_CONFIG,
                            auto_static_vehicle_objects,
                            auto_collect["ground_cache"],
                            auto_collect["saved"],
                            obstacle_polygons=auto_collect.get(
                                "obstacle_polygons"
                            ),
                        )
                        auto_collect["pedestrians"] = pedestrian_actors
                        auto_collect["pedestrian_meta"] = pedestrian_meta
                        if isinstance(candidate_meta, dict):
                            candidate_meta["pedestrians"] = pedestrian_meta
                        auto_collect["last_meta"] = candidate_meta
                        collision_buffer["events"] = []
                        collision_buffer["last_event"] = None
                        if (
                            AUTO_COLLECTION_PEDESTRIANS
                            and not pedestrian_actors
                        ):
                            auto_collect["pending"] = False
                            auto_collect["sequence"] = []
                            auto_collect["failed_candidates"] += 1
                            if (
                                auto_collect["failed_candidates"] <= 5
                                or auto_collect["failed_candidates"] % 50 == 0
                            ):
                                print(
                                    "\n[AUTO RETRY] pedestrian spawn failed meta={}".format(
                                        pedestrian_meta
                                    )
                                )
                        else:
                            auto_collect["pending"] = True
                            auto_collect["settle_ticks"] = int(
                                AUTO_COLLECTION_SETTLE_TICKS
                            )
                        if auto_collect["saved"] == 0 or auto_collect["saved"] % 100 == 0:
                            loc = candidate_transform.location
                            yaw = candidate_transform.rotation.yaw
                            print(
                                "\n[AUTO CANDIDATE] next={} mode={} pos=({:.2f},{:.2f}) yaw={:.1f} cars={} people={} tries={}".format(
                                    auto_collect["saved"] + 1,
                                    candidate_meta.get("mode", ""),
                                    loc.x,
                                    loc.y,
                                    yaw,
                                    len(parked_vehicles),
                                    int(pedestrian_meta.get("spawned", 0)),
                                    candidate_meta.get("tries"),
                                )
                            )
            if startup_probe:
                print("[STARTUP] applying initial vehicle control")
            vehicle.apply_control(control)
            if topdown_camera is not None:
                update_topdown_camera(topdown_camera, vehicle)
            tick_frame = None
            synced_sensors = True
            if collection_sync:
                if startup_probe:
                    print("[STARTUP] requesting first synchronous world tick")
                tick_frame = world.tick()
                if startup_probe:
                    print("[STARTUP] first world tick={}".format(tick_frame))
                synced_sensors = wait_for_sensor_frame(tick_frame, avm_buffers, lidar_buffer, LIDAR_CONFIG)
                if startup_probe:
                    print("[STARTUP] sensor wait complete synced={}".format(synced_sensors))
            weather_ready = weather_settle_ticks <= 0
            if weather_settle_ticks > 0:
                weather_settle_ticks -= 1

            VIEW_NAMES = ["FRONT", "4-CAMERA"]
            VIEW_H     = IMG_HEIGHT * 2 if view_mode == 1 else IMG_HEIGHT
            render_ui = (
                not auto_collect["enabled"]
                or auto_collect["saved"] == 0
                or (
                    (auto_collect["saved"] + 1)
                    % int(AUTO_COLLECTION_UI_EVERY)
                    == 0
                )
            )
            if render_ui:
                screen.fill((30, 30, 30))

            def blit_cam(buf, dst_x, dst_y, dst_w, dst_h, label):
                if not render_ui:
                    return
                if buf is not None:
                    resized = cv2.resize(buf, (dst_w, dst_h))
                    rgb = legacy_camera_frame_to_display_rgb(resized)
                    surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
                    screen.blit(surf, (dst_x, dst_y))
                screen.blit(font.render(label, True, (200, 200, 80)), (dst_x + 8, dst_y + 8))

            if view_mode == 0:
                blit_cam(avm_buffers["front"][0], 0, 0, IMG_WIDTH, IMG_HEIGHT, "FRONT")

            else:
                half_w = IMG_WIDTH // 2
                blit_cam(avm_buffers["front"][0], 0, 0, half_w, IMG_HEIGHT, "FRONT")
                blit_cam(avm_buffers["rear"][0], half_w, 0, IMG_WIDTH - half_w, IMG_HEIGHT, "REAR")
                blit_cam(avm_buffers["left"][0], 0, IMG_HEIGHT, half_w, IMG_HEIGHT, "LEFT")
                blit_cam(avm_buffers["right"][0], half_w, IMG_HEIGHT, IMG_WIDTH - half_w, IMG_HEIGHT, "RIGHT")
                if render_ui:
                    pygame.draw.line(screen, (80, 80, 80), (half_w, 0), (half_w, IMG_HEIGHT * 2), 1)
                    pygame.draw.line(screen, (80, 80, 80), (0, IMG_HEIGHT), (IMG_WIDTH, IMG_HEIGHT), 1)

            sensors_ready = (
                all(avm_buffers[name][0] is not None for name in AVM_CONFIGS)
            )
            if LIDAR_CONFIG.get("lidar_enabled", False):
                sensors_ready = sensors_ready and lidar_buffer["points"] is not None
            sensors_ready = sensors_ready and synced_sensors
            if sensors_ready and weather_ready:
                avm_snap  = {name: avm_buffers[name][0] for name in avm_buffers}
                camera_snap = {
                    name: {
                        "carla_frame": avm_buffers[name][1],
                        "timestamp": avm_buffers[name][2],
                    }
                    for name in avm_buffers
                }
                lidar_snap = dict(lidar_buffer) if LIDAR_CONFIG.get("lidar_enabled", False) else None
                tf_now    = vehicle.get_transform()
                if auto_collect["enabled"] and auto_collect["pending"]:
                    if collision_buffer.get("events"):
                        last_collision = collision_buffer.get("last_event") or {}
                        print(
                            "\n[AUTO SKIP] collision after teleport actor={} impulse={:.2f}".format(
                                last_collision.get("other_actor_type", ""),
                                float(last_collision.get("impulse_norm", 0.0)),
                            )
                        )
                        collision_buffer["events"] = []
                        collision_buffer["last_event"] = None
                        destroy_auto_pedestrians(
                            client,
                            auto_collect.get("pedestrians", []),
                        )
                        auto_collect["pedestrians"] = []
                        auto_collect["pending"] = False
                        auto_collect["sequence"] = []
                    elif auto_collect["settle_ticks"] > 0:
                        auto_collect["settle_ticks"] -= 1
                    else:
                        pose_safe, pose_meta = validate_auto_collection_current_pose(
                            world,
                            vehicle,
                            parked_vehicles,
                            LIDAR_CONFIG,
                            static_vehicle_objects=auto_static_vehicle_objects,
                            obstacle_polygons=auto_collect.get(
                                "obstacle_polygons"
                            ),
                        )
                        if not pose_safe:
                            destroy_auto_pedestrians(
                                client,
                                auto_collect.get("pedestrians", []),
                            )
                            auto_collect["pedestrians"] = []
                            auto_collect["pending"] = False
                            auto_collect["sequence"] = []
                            auto_collect["last_meta"] = {
                                "pre_save_reject": pose_meta,
                                "candidate_meta": auto_collect.get("last_meta", {}),
                            }
                            print("\n[AUTO SKIP] unsafe before save meta={}".format(pose_meta))
                            continue
                        collector.save_one_manual_cvt_sample(
                            avm_snap,
                            control,
                            vehicle.get_velocity(),
                            tf_now,
                            lidar_snap,
                            camera_snap,
                            quiet=True,
                            capture_mode="auto_pedestrian_one_shot_o_key",
                            scene_prefix="auto_person",
                            sample_metadata=auto_collect.get("last_meta", {}),
                            fast_mode=bool(AUTO_COLLECTION_FAST_MODE),
                            pedestrian_actors_override=auto_collect.get(
                                "pedestrians",
                                [],
                            ),
                        )
                        pedestrian_count = int(
                            (auto_collect.get("pedestrian_meta") or {}).get(
                                "spawned",
                                0,
                            )
                        )
                        auto_collect["saved"] += 1
                        auto_collect["pedestrian_spawned_total"] += pedestrian_count
                        auto_collect["parked_vehicle_observations_total"] += int(
                            (auto_collect.get("parked_layout_meta") or {}).get(
                                "spawned",
                                len(parked_vehicles),
                            )
                        )
                        destroy_auto_pedestrians(
                            client,
                            auto_collect.get("pedestrians", []),
                        )
                        auto_collect["pedestrians"] = []
                        auto_collect["pending"] = False
                        if auto_collect["saved"] % 100 == 0 or auto_collect["saved"] >= auto_collect["target"]:
                            elapsed = max(
                                time.time() - float(
                                    auto_collect.get("started_at") or time.time()
                                ),
                                1e-6,
                            )
                            print(
                                "\n[AUTO PROGRESS] saved={}/{} parked_observations={} people={} rate={:.2f} samples/s last_meta={}".format(
                                    auto_collect["saved"],
                                    auto_collect["target"],
                                    auto_collect["parked_vehicle_observations_total"],
                                    auto_collect["pedestrian_spawned_total"],
                                    auto_collect["saved"] / elapsed,
                                    auto_collect.get("last_meta", {}),
                                )
                            )
                        if auto_collect["saved"] >= auto_collect["target"]:
                            auto_collect["enabled"] = False
                            auto_collect["sequence"] = []
                            print("\n[AUTO DONE] saved={}".format(auto_collect["saved"]))
                if manual_sample_requested:
                    collector.save_one_manual_cvt_sample(
                        avm_snap,
                        control,
                        vehicle.get_velocity(),
                        tf_now,
                        lidar_snap,
                        camera_snap,
                    )
                    manual_sample_requested = False
                if collector.recording:
                    collector.save_frame(
                        avm_snap, control, vehicle.get_velocity(), tf_now, lidar_snap, camera_snap
                    )

            # HUD
            vel       = vehicle.get_velocity()
            transform = vehicle.get_transform()
            speed_kmh = 3.6 * (vel.x**2 + vel.y**2 + vel.z**2) ** 0.5
            gear_str  = "REV" if control.reverse else "FWD"
            rec_color = (255, 60, 60) if collector.recording else (180, 180, 180)
            rec_text  = (f"● REC CONTINUOUS  current={collector.frame_idx}"
                         if collector.recording else "○ STANDBY  (Press R to record)")
            view_text = f"[{VIEW_NAMES[view_mode]}]"
            side_text = f"SAVE:{collector.side}"
            auto_text = (
                "AUTO:{}/{} CARS:{} PEOPLE:{}".format(
                    auto_collect["saved"],
                    auto_collect["target"],
                    len(parked_vehicles),
                    auto_collect["pedestrian_spawned_total"],
                )
                if auto_collect["enabled"] else "AUTO:OFF"
            )
            weather_text = "WEATHER:{}{}".format(
                current_weather_name,
                " SETTLE:{}".format(weather_settle_ticks)
                if weather_settle_ticks > 0 else "",
            )
            saved_text = saved_recording_frame_count_text(collector)
            pos = transform.location
            yaw = transform.rotation.yaw
            lines = [
                (f"{rec_text}   {view_text}   {side_text}   {saved_text}", rec_color),
                (f"[{gear_str}]  Speed: {speed_kmh:.1f} km/h   "
                 f"Steer: {control.steer:+.2f}   Throttle: {control.throttle:.2f}   Brake: {control.brake:.2f}",
                 (220, 220, 220)),
                (f"Pos  X: {pos.x:.2f}   Y: {pos.y:.2f}   Z: {pos.z:.2f}   Yaw: {yaw:.1f} deg",
                 (100, 200, 255)),
                ("LiDAR: {}  points/frame={}  carla_frame={}".format(
                    "ON" if LIDAR_CONFIG.get("lidar_enabled", False) else "OFF",
                    lidar_buffer.get("point_count", 0),
                    lidar_buffer.get("carla_frame")),
                 (180, 220, 160)),
                ("{}   {}".format(auto_text, weather_text),
                 (180, 220, 160) if auto_collect["enabled"] else (140, 140, 140)),
                ("C/Shift+C: weather | P: one-shot | O: fast person auto | 1/2: L/R | 7: flip | W/S A/D Space | R T Tab ESC",
                 (140, 140, 140)),
            ]
            if render_ui:
                for i, (text, color) in enumerate(lines):
                    screen.blit(font.render(text, True, color), (8, VIEW_H + 4 + i * 18))

            if startup_probe:
                print("[STARTUP] updating collector windows")
            if render_ui:
                pygame.display.flip()
            if render_ui and topdown_camera is not None:
                show_topdown_window(
                    topdown_buffer[0],
                    vehicle,
                    collector,
                    control,
                    current_weather_name,
                    weather_settle_ticks,
                )
            if startup_probe:
                print("[STARTUP] collector windows ready")
            loop_iteration += 1

    finally:
        if collector.recording:
            collector.stop_session()
        destroy_auto_pedestrians(
            client,
            auto_collect.get("pedestrians", []),
        )
        if topdown_camera is not None:
            topdown_camera.destroy()
            cv2.destroyWindow(TOPDOWN_WINDOW_NAME)
        if lidar_sensor is not None:
            lidar_sensor.destroy()
        if collision_sensor is not None:
            collision_sensor.destroy()
        for cam in avm_cameras.values():
            cam.destroy()
        destroy_parked_vehicles(client, parked_vehicles)
        vehicle.destroy()
        world.apply_settings(original_settings)
        pygame.quit()
        print("종료 완료")


if __name__ == "__main__":
    main()
