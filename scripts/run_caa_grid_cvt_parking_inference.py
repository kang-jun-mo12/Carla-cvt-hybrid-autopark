#!/usr/bin/env python
"""Run live CARLA inference for the CAA-grid CVT parking perception model.

This process runs in the CARLA Python environment. It builds the same parking
scene and 4-camera rig as the collector, sends camera frames to the PyTorch
worker, and displays predicted parking slots, vehicles, free slots, and BEV
segmentation in a Pygame window. Pressing R performs one CVT inference, plans
an exact terminal-docking trajectory with the selected planner, and follows it
in CARLA. Number keys select Hybrid A*, HJBA*, Li-FTHA iterative OCP,
RL-OGM, or HOPE.
"""

from __future__ import print_function

import argparse
import csv
import datetime
import json
import math
import os
import subprocess
import sys
import time
import traceback
from multiprocessing.connection import Client

import cv2
import numpy as np
import pygame

import carla
import parking_data_collector as pdc
from advanced_parking_planners import (
    PLANNER_HYBRID_ASTAR,
    PLANNER_HJBA_STAR,
    PLANNER_HOPE_SAC,
    PLANNER_KEY_BINDINGS,
    PLANNER_LA3T_STAR,
    PLANNER_LI_ITERATIVE_OCP,
    PLANNER_RL_OGM,
    normalize_planner_algorithm,
    planner_display_name,
)
from hybrid_astar_bev_planner import (
    point_in_polygon,
    vehicle_specs_from_actor,
)
from live_cvt_hybrid_astar import (
    plan_live_cvt_prediction,
    recovery_candidate_rank,
)
from carla_hybrid_path_follower import FollowerConfig, HybridPathFollower
from dynamic_obstacle_avoidance import (
    DynamicAvoidanceController,
    DynamicObstacleTracker,
    build_policy_observation,
    correct_semantic_tags_for_actor_ids,
)
from dynamic_avoidance_qlearning import TabularQPolicy
from lidar_static_bev import (
    attach_object_layer_to_prediction,
    attach_static_layer_to_prediction,
    build_lidar_object_layer,
    build_static_obstacle_layer,
    overlay_environment_vehicle_lidar_points,
)
from camera_color_display import (
    legacy_camera_frame_to_display_bgr,
    legacy_camera_frame_to_display_rgb,
)
from carla_weather_control import (
    available_weather_presets,
    nearest_weather_preset_index,
    step_weather,
)
from parking_benchmark import (
    DEFAULT_LATERAL_TOLERANCE_M,
    DEFAULT_LONGITUDINAL_TOLERANCE_M,
    DEFAULT_YAW_TOLERANCE_DEG,
    ParkingEpisodeRecorder,
)
from rl_ogm.live_adapter import plan_live_rl_ogm
from hope_original.live_adapter import (
    decide_live_hope_original,
    live_static_lidar_emergency_stop,
    plan_live_hope_original,
    validate_live_hope_rs_path,
)
from hope_original.live_session import (
    accept_hope_live_plan as _accept_hope_live_plan,
    hope_live_decision_due as _hope_live_decision_due,
    hope_rs_tracking_stop_required as _hope_rs_tracking_stop_required,
    hope_live_rs_safety_refresh_due as _hope_live_rs_safety_refresh_due,
    hope_live_target_in_current_ego as _hope_live_target_in_current_ego,
    hope_live_render_context_in_current_ego as _hope_live_render_context_in_current_ego,
    invalidate_hope_live_rs as _invalidate_hope_live_rs,
    new_hope_live_session as _new_hope_live_session,
    record_hope_live_actor_pose as _record_hope_live_actor_pose,
    request_hope_live_safety_recovery as _request_hope_live_safety_recovery,
)
from li_iterative_live_adapter import plan_live_li_iterative

try:
    import msvcrt
except ImportError:
    msvcrt = None


def plan_live_selected_planner(connection, prediction, **kwargs):
    """Dispatch local search planners or Python 3.11 policy workers."""

    algorithm = normalize_planner_algorithm(
        kwargs.get("planner_algorithm", PLANNER_HYBRID_ASTAR)
    )
    if algorithm not in (
        PLANNER_RL_OGM,
        PLANNER_HOPE_SAC,
        PLANNER_LI_ITERATIVE_OCP,
    ):
        local_kwargs = dict(kwargs)
        local_kwargs.pop("stochastic_candidates", None)
        local_kwargs.pop("hope_live_decision", None)
        local_kwargs.pop("hope_decision_index", None)
        local_kwargs.pop("hope_deterministic", None)
        return plan_live_cvt_prediction(prediction, **local_kwargs)
    target = kwargs.get("target_slot")
    if target is None:
        free_slots = list((prediction or {}).get("free_slots") or [])
        target = free_slots[0] if free_slots else None
    if algorithm == PLANNER_LI_ITERATIVE_OCP:
        return plan_live_li_iterative(
            connection,
            prediction,
            target,
            kwargs.get("vehicle_specs"),
            kwargs.get("bev_cfg"),
            max_time_s=kwargs.get("max_time_s", 4.0),
            start_direction=kwargs.get("start_direction", 1),
            forward_speed_kmh=kwargs.get("forward_speed_kmh", 7.5),
            reverse_speed_kmh=kwargs.get("reverse_speed_kmh", 7.5),
            terminal_speed_kmh=kwargs.get("terminal_speed_kmh", 2.8),
            terminal_alignment_speed_kmh=kwargs.get(
                "terminal_alignment_speed_kmh", 2.2
            ),
            initial_speed_kmh=kwargs.get("initial_speed_kmh", 0.0),
            parking_boundary_polygon_xy=kwargs.get(
                "parking_boundary_polygon_xy"
            ),
            start_pose=kwargs.get("start_pose"),
            compare_opposite_start=kwargs.get("compare_opposite_start", True),
            goal_yaw_override_deg=kwargs.get("goal_yaw_override_deg"),
        )
    if algorithm == PLANNER_RL_OGM:
        planner = plan_live_rl_ogm
    elif bool(kwargs.get("hope_live_decision", False)):
        planner = decide_live_hope_original
    else:
        planner = plan_live_hope_original
    hope_live_kwargs = (
        {
            "decision_index": int(kwargs.get("hope_decision_index", 0)),
            "deterministic": bool(kwargs.get("hope_deterministic", False)),
            "render_start_rear_pose": kwargs.get(
                "hope_render_start_rear_pose"
            ),
            "trajectory_history": kwargs.get(
                "hope_trajectory_history"
            ),
            "allow_rs": kwargs.get("hope_allow_rs"),
        }
        if planner is decide_live_hope_original
        else {}
    )
    return planner(
        connection,
        prediction,
        target,
        kwargs.get("vehicle_specs"),
        kwargs.get("bev_cfg"),
        forward_speed_kmh=kwargs.get("forward_speed_kmh", 7.5),
        reverse_speed_kmh=kwargs.get("reverse_speed_kmh", 7.5),
        **(
            {"stochastic_candidates": kwargs.get("stochastic_candidates", 0)}
            if planner is not decide_live_hope_original
            else {}
        ),
        start_rear_pose=kwargs.get("start_pose"),
        goal_yaw_override_deg=kwargs.get("goal_yaw_override_deg"),
        **(
            {"max_time_s": kwargs.get("max_time_s", 4.0)}
            if planner is plan_live_hope_original
            else {}
        ),
        **hope_live_kwargs
    )


def planner_stochastic_candidates(args, algorithm):
    """Return the candidate count belonging to the selected policy planner."""

    algorithm = normalize_planner_algorithm(algorithm)
    if algorithm == PLANNER_RL_OGM:
        return int(getattr(args, "rl_ogm_stochastic_candidates", 0))
    if algorithm == PLANNER_HOPE_SAC:
        return int(getattr(args, "hope_stochastic_candidates", 3))
    return 0


ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
def _default_checkpoint_path(*parts):
    for base in (ROOT, os.path.dirname(ROOT)):
        candidate = os.path.join(base, *parts)
        if os.path.isfile(candidate):
            return candidate
    return os.path.join(ROOT, *parts)


DEFAULT_MODEL4_CHECKPOINT = _default_checkpoint_path(
    "checkpoints",
    "caa_grid_cvt_parking_v2l_resnet_polygiou_newdata_ext4_ubuntu",
    "best.pt",
)
DEFAULT_MODEL5_CHECKPOINT = _default_checkpoint_path(
    "checkpoints",
    "caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719",
    "best.pt",
)
MODEL4_LABEL = "4:v2l-newdata-ext4"
MODEL5_LABEL = "5:v2l-fullweather-stage3"
CVT_MODEL_LABELS = {"4": MODEL4_LABEL, "5": MODEL5_LABEL}
DYNAMIC_POLICY_NAME = "qlearning"
DEFAULT_WORKER_PORT = 47673
DEFAULT_AUTHKEY = b"caa-grid-cvt"
DEFAULT_DYNAMIC_Q_CHECKPOINT = os.path.join(
    ROOT,
    "checkpoints",
    "dynamic_avoidance_qlearning_stop_gate",
    "best.npz",
)
DEFAULT_HOPE_CHECKPOINT = os.path.join(
    ROOT,
    "third_party",
    "HOPE",
    "src",
    "log",
    "exp",
    "hope_original_pygame_tesla_20m_fast_v2_seed42",
    "SAC_best.pt",
)
MOVING_PEDESTRIAN_SPEED_MPS = 1.25
MOVING_PEDESTRIAN_PATROL_HALF_RANGE_M = 2.0
CAMERAS = ("front", "rear", "left", "right")
BEV_CFG = {
    "x_min": -10.0,
    "x_max": 10.0,
    "y_min": -10.0,
    "y_max": 10.0,
    "output_h": 200,
    "output_w": 200,
}
CAM_LABELS = {
    "front": "FRONT",
    "rear": "REAR",
    "left": "LEFT",
    "right": "RIGHT",
}
CLICK_PROP_BLUEPRINTS = {
    "box": (
        "static.prop.box01",
        "static.prop.box02",
        "static.prop.box03",
        "static.prop.creasedbox01",
        "static.prop.creasedbox02",
        "static.prop.creasedbox03",
    ),
    "cone": (
        "static.prop.trafficcone01",
        "static.prop.trafficcone02",
        "static.prop.constructioncone",
    ),
    "plant": (
        "static.prop.plantpot01",
        "static.prop.plantpot02",
        "static.prop.plantpot03",
        "static.prop.plantpot04",
        "static.prop.plantpot05",
        "static.prop.plantpot06",
        "static.prop.plantpot07",
        "static.prop.plantpot08",
    ),
}


def default_windows_worker_python():
    for rel in (
        os.path.join(".venv-train311", "Scripts", "python.exe"),
        os.path.join(".venv", "Scripts", "python.exe"),
    ):
        path = os.path.join(ROOT, rel)
        if os.path.exists(path):
            return path
    return sys.executable


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--town", default="Town05")
    parser.add_argument("--no-load-world", action="store_true")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--worker-mode", choices=("wsl", "windows"), default="wsl")
    parser.add_argument("--wsl-distro", default="Ubuntu-24.04")
    parser.add_argument("--wsl-user", default="root")
    parser.add_argument("--worker-python", default="/root/.venvs/carla-cvae/bin/python")
    parser.add_argument("--windows-worker-python", default=default_windows_worker_python())
    parser.add_argument("--worker-host", default="127.0.0.1")
    parser.add_argument("--worker-bind-host", default="")
    parser.add_argument("--worker-port", type=int, default=DEFAULT_WORKER_PORT)
    parser.add_argument("--worker-device", default="auto")
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_MODEL5_CHECKPOINT,
        help="Model 5 checkpoint passed to the inference worker.",
    )
    parser.add_argument(
        "--model4-checkpoint",
        default=DEFAULT_MODEL4_CHECKPOINT,
        help="CVT Model 4 checkpoint made available to the inference worker.",
    )
    parser.add_argument(
        "--initial-cvt-model",
        choices=("4", "5"),
        default="5",
        help="Initial CVT model. Press M while idle to toggle Model 4/5.",
    )
    parser.add_argument(
        "--rl-ogm-checkpoint",
        default="",
        help="static RL-OGM SAC checkpoint for planner=rl_ogm",
    )
    parser.add_argument("--rl-ogm-stochastic-candidates", type=int, default=0)
    parser.add_argument(
        "--hope-checkpoint",
        default="",
        help="original-HOPE Tesla SAC checkpoint for planner=hope_sac",
    )
    parser.add_argument("--hope-stochastic-candidates", type=int, default=3)
    parser.add_argument(
        "--hope-live-deterministic",
        action="store_true",
        help="use the SAC mean instead of released stochastic sampling in 2 Hz HOPE live mode",
    )
    parser.add_argument(
        "--hope-live-max-consecutive-failures",
        type=int,
        default=6,
        help="abort HOPE live mode after this many unsafe/invalid fresh decisions",
    )
    parser.add_argument("--authkey", default=DEFAULT_AUTHKEY.decode("ascii"))
    parser.add_argument("--no-auto-start-worker", action="store_true")
    parser.add_argument("--continuous-inference", action="store_true")
    parser.add_argument("--infer-every", type=int, default=2)
    parser.add_argument("--score-threshold", type=float, default=0.18)
    parser.add_argument("--parking-threshold", type=float, default=0.22)
    parser.add_argument("--vehicle-threshold", type=float, default=0.18)
    parser.add_argument("--nms-iou", type=float, default=0.18)
    parser.add_argument("--top-k", type=int, default=48)
    parser.add_argument("--seg-threshold", type=float, default=0.50)
    parser.add_argument("--min-parking-support", type=float, default=0.0)
    parser.add_argument("--min-vehicle-support", type=float, default=0.0)
    parser.add_argument("--occupancy-overlap", type=float, default=0.06)
    parser.add_argument("--seg-fallback", dest="no_seg_fallback", action="store_false")
    parser.add_argument("--no-seg-fallback", dest="no_seg_fallback", action="store_true")
    parser.add_argument("--seg-fallback-threshold", type=float, default=0.60)
    parser.add_argument("--seg-fallback-min-mean", type=float, default=0.62)
    parser.add_argument("--seg-fallback-min-area", type=float, default=3.0)
    parser.add_argument("--seg-fallback-max-area", type=float, default=34.0)
    parser.add_argument("--seg-fallback-max-candidates", type=int, default=8)
    parser.add_argument("--seg-fallback-merge-overlap", type=float, default=0.18)
    parser.add_argument("--seg-fallback-vehicle-overlap", type=float, default=0.10)
    parser.add_argument("--seg-refine", dest="no_seg_refine", action="store_false")
    parser.add_argument("--no-seg-refine", dest="no_seg_refine", action="store_true")
    parser.add_argument("--seg-refine-threshold", type=float, default=0.50)
    parser.add_argument("--seg-refine-grow-ratio", type=float, default=1.35)
    parser.add_argument("--seg-refine-min-support", type=float, default=0.45)
    parser.add_argument("--seg-refine-max-area", type=float, default=34.0)
    parser.add_argument("--no-shape-filter", action="store_true")
    parser.add_argument("--no-spawn-parked", action="store_true")
    parser.add_argument(
        "--parked-layout",
        choices=("fixed", "random", "none"),
        default="fixed",
        help=(
            "Town05 parked-car scene. 'fixed' restores the original CVT "
            "inference layout; 'random' is intended for data collection."
        ),
    )
    parser.add_argument("--no-show-oracle", action="store_true")
    parser.add_argument("--no-topdown-window", action="store_true")
    parser.add_argument("--no-lidar-static", action="store_true")
    parser.add_argument("--lidar-static-min-z", type=float, default=0.08)
    parser.add_argument("--lidar-static-max-z", type=float, default=2.80)
    parser.add_argument(
        "--lidar-static-min-component-points",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--lidar-static-safety-margin-m",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--lidar-static-slot-min-cells",
        type=int,
        default=6,
    )
    parser.add_argument(
        "--no-dynamic-avoidance",
        action="store_true",
        help="Disable per-frame semantic-LiDAR dynamic obstacle avoidance.",
    )
    parser.add_argument("--dynamic-track-max-age-s", type=float, default=0.45)
    parser.add_argument("--dynamic-clearance-m", type=float, default=0.65)
    parser.add_argument(
        "--dynamic-q-checkpoint",
        default=DEFAULT_DYNAMIC_Q_CHECKPOINT,
    )
    parser.add_argument(
        "--no-hybrid-path",
        action="store_true",
        help="Disable parking path planning (legacy option name).",
    )
    parser.add_argument(
        "--parking-planner",
        choices=(
            PLANNER_HYBRID_ASTAR,
            PLANNER_HJBA_STAR,
            PLANNER_LI_ITERATIVE_OCP,
            PLANNER_LA3T_STAR,
            PLANNER_RL_OGM,
            PLANNER_HOPE_SAC,
        ),
        default=PLANNER_HYBRID_ASTAR,
        help="Initial planner. Runtime keys: 1=Hybrid A*, 2=HJBA*, 3=Li-FTHA iterative OCP, 4=RL-OGM, 5=HOPE. LA3T* remains CLI-selectable.",
    )
    parser.add_argument(
        "--hybrid-path-time-ms",
        type=float,
        default=4000.0,
        help=(
            "Total wall-clock budget for one selected-slot path search. "
            "The live default is latency-bounded to keep CARLA responsive."
        ),
    )
    parser.add_argument("--auto-forward-speed-kmh", type=float, default=7.5)
    parser.add_argument("--auto-reverse-speed-kmh", type=float, default=7.5)
    parser.add_argument("--auto-terminal-speed-kmh", type=float, default=2.8)
    parser.add_argument("--max-online-replans", type=int, default=2)
    parser.add_argument("--online-replan-path-error-m", type=float, default=0.24)
    parser.add_argument(
        "--online-replan-emergency-path-error-m",
        type=float,
        default=0.24,
    )
    parser.add_argument("--online-replan-stable-frames", type=int, default=4)
    parser.add_argument(
        "--online-replan-time-ms",
        type=float,
        default=4000.0,
        help=(
            "Total wall-clock budget shared by both online-replan start "
            "directions."
        ),
    )
    parser.add_argument(
        "--benchmark-evaluation-mode",
        choices=("interactive", "fixed_protocol"),
        default="interactive",
    )
    parser.add_argument(
        "--benchmark-lateral-tolerance-m",
        type=float,
        default=DEFAULT_LATERAL_TOLERANCE_M,
    )
    parser.add_argument(
        "--benchmark-longitudinal-tolerance-m",
        type=float,
        default=DEFAULT_LONGITUDINAL_TOLERANCE_M,
    )
    parser.add_argument(
        "--benchmark-yaw-tolerance-deg",
        type=float,
        default=DEFAULT_YAW_TOLERANCE_DEG,
    )
    parser.add_argument("--log-dir", default=os.path.join(ROOT, "run-logs"))
    parser.set_defaults(
        no_seg_fallback=True,
        no_seg_refine=True,
    )
    return parser.parse_args()


def shell_quote(value):
    return "'" + str(value).replace("'", "'\"'\"'") + "'"


def windows_to_wsl_path(path):
    path = os.path.abspath(path)
    drive, tail = os.path.splitdrive(path)
    if not drive:
        return path.replace("\\", "/")
    drive_letter = drive[0].lower()
    tail = tail.replace("\\", "/").lstrip("/")
    return "/mnt/{}/{}".format(drive_letter, tail)


def abs_checkpoint_path(path):
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(ROOT, path))


def checkpoint_for_worker(args, checkpoint):
    checkpoint = abs_checkpoint_path(checkpoint)
    if args.worker_mode == "wsl":
        return windows_to_wsl_path(checkpoint)
    return checkpoint


def start_worker(args):
    if args.no_auto_start_worker:
        return None
    script = os.path.join(ROOT, "scripts", "caa_grid_cvt_parking_inference_worker.py")
    # Benchmark and launcher scripts may pass an explicit checkpoint outside
    # the repository (the normal layout keeps the large model in the parent
    # CARLA directory).  Honor that argument instead of silently replacing it
    # with the repository-relative default.
    model5_checkpoint = abs_checkpoint_path(
        getattr(args, "checkpoint", None) or DEFAULT_MODEL5_CHECKPOINT
    )
    if not os.path.exists(model5_checkpoint):
        raise FileNotFoundError(
            "CVT Model 5 checkpoint not found: {}".format(model5_checkpoint)
        )
    model4_checkpoint = abs_checkpoint_path(
        getattr(args, "model4_checkpoint", None)
        or DEFAULT_MODEL4_CHECKPOINT
    )
    if not os.path.exists(model4_checkpoint):
        raise FileNotFoundError(
            "CVT Model 4 checkpoint not found: {}".format(model4_checkpoint)
        )
    initial_model_id = str(
        getattr(args, "initial_cvt_model", "5") or "5"
    )
    checkpoint = (
        model4_checkpoint
        if initial_model_id == "4"
        else model5_checkpoint
    )
    if not os.path.isdir(args.log_dir):
        os.makedirs(args.log_dir)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.log_dir, "caa_grid_cvt_worker_{}.out.log".format(stamp))
    err_path = os.path.join(args.log_dir, "caa_grid_cvt_worker_{}.err.log".format(stamp))
    common = [
        "--checkpoint",
        checkpoint,
        "--checkpoint-model4",
        model4_checkpoint,
        "--checkpoint-model5",
        model5_checkpoint,
        "--initial-model-id",
        initial_model_id,
        "--host",
        args.worker_bind_host or ("0.0.0.0" if args.worker_mode == "wsl" else args.worker_host),
        "--port",
        str(args.worker_port),
        "--device",
        args.worker_device,
        "--authkey",
        args.authkey,
        "--score-threshold",
        str(args.score_threshold),
        "--parking-threshold",
        str(args.parking_threshold),
        "--vehicle-threshold",
        str(args.vehicle_threshold),
        "--top-k",
        str(args.top_k),
        "--nms-iou",
        str(args.nms_iou),
        "--seg-threshold",
        str(args.seg_threshold),
        "--min-parking-support",
        str(args.min_parking_support),
        "--min-vehicle-support",
        str(args.min_vehicle_support),
        "--occupancy-overlap",
        str(args.occupancy_overlap),
        "--seg-fallback-threshold",
        str(args.seg_fallback_threshold),
        "--seg-fallback-min-mean",
        str(args.seg_fallback_min_mean),
        "--seg-fallback-min-area",
        str(args.seg_fallback_min_area),
        "--seg-fallback-max-area",
        str(args.seg_fallback_max_area),
        "--seg-fallback-max-candidates",
        str(args.seg_fallback_max_candidates),
        "--seg-fallback-merge-overlap",
        str(args.seg_fallback_merge_overlap),
        "--seg-fallback-vehicle-overlap",
        str(args.seg_fallback_vehicle_overlap),
        "--seg-refine-threshold",
        str(args.seg_refine_threshold),
        "--seg-refine-grow-ratio",
        str(args.seg_refine_grow_ratio),
        "--seg-refine-min-support",
        str(args.seg_refine_min_support),
        "--seg-refine-max-area",
        str(args.seg_refine_max_area),
    ]
    rl_ogm_checkpoint = ""
    configured_rl_ogm_checkpoint = str(
        getattr(args, "rl_ogm_checkpoint", "") or ""
    ).strip()
    if configured_rl_ogm_checkpoint:
        rl_ogm_checkpoint = abs_checkpoint_path(configured_rl_ogm_checkpoint)
        if not os.path.exists(rl_ogm_checkpoint):
            raise FileNotFoundError("RL-OGM checkpoint not found: {}".format(rl_ogm_checkpoint))
        common.extend(
            [
                "--rl-ogm-checkpoint",
                rl_ogm_checkpoint,
                "--rl-ogm-stochastic-candidates",
                str(getattr(args, "rl_ogm_stochastic_candidates", 0)),
            ]
        )
    hope_checkpoint = ""
    configured_hope_checkpoint = str(
        getattr(args, "hope_checkpoint", "") or ""
    ).strip()
    if configured_hope_checkpoint:
        hope_checkpoint = abs_checkpoint_path(configured_hope_checkpoint)
        if not os.path.exists(hope_checkpoint):
            raise FileNotFoundError(
                "original HOPE checkpoint not found: {}".format(hope_checkpoint)
            )
        common.extend(
            [
                "--hope-checkpoint",
                hope_checkpoint,
                "--hope-stochastic-candidates",
                str(getattr(args, "hope_stochastic_candidates", 3)),
            ]
        )
    if args.no_shape_filter:
        common.append("--no-shape-filter")
    if args.no_seg_fallback:
        common.append("--no-seg-fallback")
    if args.no_seg_refine:
        common.append("--no-seg-refine")

    if args.worker_mode == "wsl":
        root_wsl = windows_to_wsl_path(ROOT)
        script_wsl = windows_to_wsl_path(script)
        checkpoint_wsl = windows_to_wsl_path(checkpoint)
        model4_checkpoint_wsl = windows_to_wsl_path(model4_checkpoint)
        model5_checkpoint_wsl = windows_to_wsl_path(model5_checkpoint)
        rl_ogm_checkpoint_wsl = (
            windows_to_wsl_path(rl_ogm_checkpoint)
            if rl_ogm_checkpoint
            else ""
        )
        hope_checkpoint_wsl = (
            windows_to_wsl_path(hope_checkpoint)
            if hope_checkpoint
            else ""
        )
        wsl_args = []
        for item in common:
            if item == checkpoint:
                wsl_args.append(checkpoint_wsl)
            elif item == model4_checkpoint:
                wsl_args.append(model4_checkpoint_wsl)
            elif item == model5_checkpoint:
                wsl_args.append(model5_checkpoint_wsl)
            elif rl_ogm_checkpoint and item == rl_ogm_checkpoint:
                wsl_args.append(rl_ogm_checkpoint_wsl)
            elif hope_checkpoint and item == hope_checkpoint:
                wsl_args.append(hope_checkpoint_wsl)
            else:
                wsl_args.append(item)
        cmd_line = "cd {} && {} {}".format(
            shell_quote(root_wsl),
            shell_quote(args.worker_python),
            " ".join(shell_quote(x) for x in [script_wsl] + wsl_args),
        )
        cmd = [
            "wsl.exe",
            "-d",
            args.wsl_distro,
            "--user",
            args.wsl_user,
            "--",
            "bash",
            "-lc",
            cmd_line,
        ]
    else:
        python_exe = args.windows_worker_python
        cmd = [python_exe, script] + common

    out = open(out_path, "w")
    err = open(err_path, "w")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=err)
    print("[worker] started pid={} stdout={} stderr={}".format(proc.pid, out_path, err_path), flush=True)
    return proc


def connect_worker(args, timeout_s=120.0):
    deadline = time.time() + float(timeout_s)
    last_error = None
    while time.time() < deadline:
        try:
            conn = Client((args.worker_host, args.worker_port), authkey=args.authkey.encode("utf-8"))
            conn.send({"cmd": "ping"})
            reply = conn.recv()
            if reply.get("ok"):
                print("[worker] connected: {}".format(reply), flush=True)
                camera = reply.get("camera") or {}
                width = int(camera.get("width", pdc.AVM_WIDTH))
                height = int(camera.get("height", pdc.AVM_HEIGHT))
                fov = float(camera.get("fov", float(pdc.AVM_FOV)))
                if width != int(pdc.AVM_WIDTH) or height != int(pdc.AVM_HEIGHT) or abs(fov - float(pdc.AVM_FOV)) > 1e-4:
                    print(
                        "[calibration-warning] worker camera={}x{} fov={} collector camera={}x{} fov={}".format(
                            width,
                            height,
                            fov,
                            pdc.AVM_WIDTH,
                            pdc.AVM_HEIGHT,
                            pdc.AVM_FOV,
                        ),
                        flush=True,
                    )
                return conn, reply
            last_error = RuntimeError(reply)
        except Exception as exc:
            last_error = exc
            time.sleep(1.0)
    raise RuntimeError("failed to connect worker: {}".format(last_error))


def load_dynamic_q_policy(args):
    checkpoint = abs_checkpoint_path(args.dynamic_q_checkpoint)
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(
            "dynamic Q-learning checkpoint not found: {}".format(
                checkpoint
            )
        )
    policy, metadata = TabularQPolicy.load(checkpoint)
    print(
        "[dynamic-q] loaded checkpoint={} step={} success={} collision={}".format(
            checkpoint,
            metadata.get("step", "?"),
            metadata.get("success_rate", "?"),
            metadata.get("collision_rate", "?"),
        ),
        flush=True,
    )
    return policy, metadata


def manual_control(vehicle, control, keys):
    vel = vehicle.get_velocity()
    speed_now = 3.6 * math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
    if keys[pygame.K_s]:
        control.reverse = True
        control.throttle = 0.0 if speed_now >= pdc.MAX_REV_KMH else 0.6
        control.brake = 0.3 if speed_now >= pdc.MAX_REV_KMH else 0.0
    elif keys[pygame.K_w]:
        control.reverse = False
        control.throttle = 0.0 if speed_now >= pdc.MAX_FWD_KMH else 0.6
        control.brake = 0.3 if speed_now >= pdc.MAX_FWD_KMH else 0.0
    else:
        control.throttle = 0.0
        control.brake = 0.0
    if keys[pygame.K_SPACE]:
        control.throttle = 0.0
        control.brake = 1.0
    control.steer = -0.5 if keys[pygame.K_a] else 0.5 if keys[pygame.K_d] else 0.0
    control.hand_brake = False
    control.manual_gear_shift = False
    return control


def apply_speed_guard(vehicle, control):
    vel = vehicle.get_velocity()
    speed_now = 3.6 * math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
    limit = pdc.MAX_REV_KMH if control.reverse else pdc.MAX_FWD_KMH
    if speed_now >= limit and control.throttle > 0.0:
        control.throttle = 0.0
        control.brake = max(control.brake, 0.25)
    return control


def vehicle_speed_kmh(vehicle):
    vel = vehicle.get_velocity()
    return 3.6 * math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)


def wait_for_camera_frame(target_frame, buffers, timeout_s=1.5):
    deadline = time.time() + float(timeout_s)
    while time.time() < deadline:
        ready = True
        for name in CAMERAS:
            frame = buffers[name][1]
            if buffers[name][0] is None or frame is None or int(frame) < int(target_frame):
                ready = False
                break
        if ready:
            return True
        time.sleep(0.002)
    return all(buffers[name][0] is not None for name in CAMERAS)


def stack_camera_frames(buffers):
    frames = []
    for name in CAMERAS:
        frame = buffers[name][0]
        if frame is None:
            raise RuntimeError("missing camera {}".format(name))
        if frame.shape[0] != int(pdc.AVM_HEIGHT) or frame.shape[1] != int(pdc.AVM_WIDTH):
            frame = cv2.resize(frame, (int(pdc.AVM_WIDTH), int(pdc.AVM_HEIGHT)), interpolation=cv2.INTER_LINEAR)
        frames.append(frame.astype(np.uint8, copy=False))
    return np.stack(frames, axis=0)


SEMANTIC_LIDAR_DTYPE = np.dtype(
    [
        ("x", np.float32),
        ("y", np.float32),
        ("z", np.float32),
        ("cos_incidence", np.float32),
        ("object_idx", np.uint32),
        ("object_tag", np.uint32),
    ]
)


def spawn_static_semantic_lidar(world, bp_lib, vehicle, cfg):
    """Attach one 360-degree semantic LiDAR using the collector calibration."""
    bp = bp_lib.find("sensor.lidar.ray_cast_semantic")
    attributes = {
        "channels": cfg.get("lidar_channels", 128),
        "range": cfg.get("lidar_range", 36.0),
        "points_per_second": cfg.get(
            "lidar_points_per_second",
            1280000,
        ),
        "rotation_frequency": cfg.get(
            "lidar_rotation_frequency",
            20.0,
        ),
        "upper_fov": cfg.get("lidar_upper_fov", 8.0),
        "lower_fov": cfg.get("lidar_lower_fov", -50.0),
        "horizontal_fov": cfg.get("lidar_horizontal_fov", 360.0),
        "sensor_tick": cfg.get("lidar_sensor_tick", 0.05),
    }
    for name, value in attributes.items():
        pdc.set_bp_attr_if_present(bp, name, value)
    transform = pdc.carla_transform_from_config(cfg["lidar_transform"])
    sensor = world.spawn_actor(
        bp,
        transform,
        attach_to=vehicle,
    )
    return sensor, transform


def make_static_semantic_lidar_callback(buffer):
    def on_lidar(measurement):
        records = np.frombuffer(
            measurement.raw_data,
            dtype=SEMANTIC_LIDAR_DTYPE,
        )
        points = np.column_stack(
            (
                records["x"],
                records["y"],
                records["z"],
                records["cos_incidence"],
            )
        ).astype(np.float32, copy=False)
        # Assign one complete dictionary atomically so the synchronous main
        # loop can never pair points from one frame with tags from another.
        buffer["sample"] = {
            "points": points.copy(),
            "semantic_tags": records["object_tag"].astype(
                np.int32,
                copy=True,
            ),
            "object_indices": records["object_idx"].astype(
                np.uint32,
                copy=True,
            ),
            "carla_frame": int(measurement.frame),
            "timestamp": float(measurement.timestamp),
            "point_count": int(len(records)),
        }

    return on_lidar


def set_semantic_lidar_enabled(sensor, enabled, callback, buffer):
    """Start or stop the live semantic LiDAR and clear stale samples."""
    if sensor is None:
        raise RuntimeError("semantic LiDAR sensor is unavailable")
    buffer["sample"] = None
    if bool(enabled):
        sensor.listen(callback)
        return True
    sensor.stop()
    return False


def wait_for_lidar_sample(target_frame, buffer, timeout_s=1.0):
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    latest = None
    while time.monotonic() <= deadline:
        sample = buffer.get("sample")
        if sample is not None:
            latest = sample
            frame = int(sample.get("carla_frame", -1))
            if frame >= int(target_frame):
                return sample, frame == int(target_frame)
        time.sleep(0.001)
    return latest, False


def semantic_lidar_actor_id_sets(
    world,
    ego_vehicle=None,
    known_vehicles=None,
    known_pedestrians=None,
):
    """Collect live actor IDs used to correct semantic LiDAR mislabels."""
    vehicle_ids = {
        int(actor.id)
        for actor in (known_vehicles or [])
        if getattr(actor, "is_alive", True)
    }
    pedestrian_ids = {
        int(actor.id)
        for actor in (known_pedestrians or [])
        if getattr(actor, "is_alive", True)
    }
    try:
        actors = world.get_actors()
        vehicle_ids.update(
            int(actor.id)
            for actor in actors.filter("vehicle.*")
            if getattr(actor, "is_alive", True)
        )
        pedestrian_ids.update(
            int(actor.id)
            for actor in actors.filter("walker.pedestrian.*")
            if getattr(actor, "is_alive", True)
        )
    except Exception:
        pass
    if ego_vehicle is not None:
        vehicle_ids.discard(int(ego_vehicle.id))
    return vehicle_ids, pedestrian_ids


def lidar_layer_for_sample(
    sample,
    lidar_transform,
    args,
    vehicle_object_ids=None,
    pedestrian_object_ids=None,
    environment_vehicle_boxes_ego=None,
):
    if sample is None or lidar_transform is None:
        return None
    points_ego = pdc.lidar_points_to_ego(
        sample.get("points"),
        lidar_transform,
    )
    static_layer = build_static_obstacle_layer(
        points_ego,
        sample.get("semantic_tags"),
        pdc.LIDAR_CONFIG,
        min_z=float(args.lidar_static_min_z),
        max_z=float(args.lidar_static_max_z),
        min_component_points=int(
            args.lidar_static_min_component_points
        ),
        safety_margin_m=float(
            args.lidar_static_safety_margin_m
        ),
        ego_filter=pdc.LIDAR_CONFIG.get("ego_filter", {}),
        frame=sample.get("carla_frame"),
        timestamp=sample.get("timestamp"),
    )
    static_layer["all_objects"] = build_lidar_object_layer(
        points_ego,
        sample.get("semantic_tags"),
        pdc.LIDAR_CONFIG,
        object_indices=sample.get("object_indices"),
        vehicle_object_ids=vehicle_object_ids,
        pedestrian_object_ids=pedestrian_object_ids,
        min_z=float(args.lidar_static_min_z),
        max_z=float(args.lidar_static_max_z),
        min_component_points=int(
            args.lidar_static_min_component_points
        ),
        safety_margin_m=float(
            args.lidar_static_safety_margin_m
        ),
        ego_filter=pdc.LIDAR_CONFIG.get("ego_filter", {}),
        frame=sample.get("carla_frame"),
        timestamp=sample.get("timestamp"),
    )
    # Vehicle LiDAR returns remain in category_labels for the orange display,
    # but CVT vehicle polygons are the sole vehicle collision source.  Remove
    # actor-reclassified parked-car returns from the legacy static mask too,
    # otherwise that parallel layer would silently reintroduce them.
    nonvehicle = static_layer["all_objects"]
    static_layer["occupancy"] = np.minimum(
        np.asarray(static_layer["occupancy"], dtype=np.uint8),
        np.asarray(
            nonvehicle["nonvehicle_occupancy"],
            dtype=np.uint8,
        ),
    )
    static_layer["safety_occupancy"] = np.minimum(
        np.asarray(
            static_layer["safety_occupancy"],
            dtype=np.uint8,
        ),
        np.asarray(
            nonvehicle["nonvehicle_safety_occupancy"],
            dtype=np.uint8,
        ),
    )
    static_layer["static_cell_count"] = int(
        np.count_nonzero(static_layer["occupancy"])
    )
    static_layer["safety_cell_count"] = int(
        np.count_nonzero(static_layer["safety_occupancy"])
    )
    (
        static_layer["all_objects"]["category_labels"],
        environment_overlay_summary,
    ) = overlay_environment_vehicle_lidar_points(
        static_layer["all_objects"]["category_labels"],
        points_ego,
        environment_vehicle_boxes_ego,
        pdc.LIDAR_CONFIG,
        min_z=float(args.lidar_static_min_z),
        max_z=float(args.lidar_static_max_z),
        ego_filter=pdc.LIDAR_CONFIG.get("ego_filter", {}),
    )
    static_layer["all_objects"].update(environment_overlay_summary)
    return static_layer


def warp_bev_grid_to_path_origin(grid, actor_pose_in_path, cfg):
    """Warp a current-ego LiDAR grid into the autopark path's BEV frame."""
    values = np.asarray(grid)
    if values.ndim == 3:
        values = values[0]
    if values.ndim != 2:
        raise ValueError("BEV grid must be two-dimensional")
    height, width = values.shape
    bounds = cfg.get("bev_bounds", cfg)
    x_min = float(bounds.get("x_min", -10.0))
    x_max = float(bounds.get("x_max", 10.0))
    y_min = float(bounds.get("y_min", -10.0))
    y_max = float(bounds.get("y_max", 10.0))
    resolution_x = (x_max - x_min) / float(height)
    resolution_y = (y_max - y_min) / float(width)
    rows, cols = np.nonzero(values)
    output = np.zeros_like(values)
    if len(rows) == 0:
        return output
    current_x = x_min + (
        (height - 1 - rows).astype(np.float64) + 0.5
    ) * resolution_x
    current_y = y_min + (
        cols.astype(np.float64) + 0.5
    ) * resolution_y
    actor_x, actor_y, actor_yaw = (
        float(actor_pose_in_path[0]),
        float(actor_pose_in_path[1]),
        float(actor_pose_in_path[2]),
    )
    c = math.cos(actor_yaw)
    s = math.sin(actor_yaw)
    path_x = actor_x + c * current_x - s * current_y
    path_y = actor_y + s * current_x + c * current_y
    grid_x = np.floor((path_x - x_min) / resolution_x).astype(np.int32)
    grid_y = np.floor((path_y - y_min) / resolution_y).astype(np.int32)
    valid = (
        (grid_x >= 0)
        & (grid_x < height)
        & (grid_y >= 0)
        & (grid_y < width)
    )
    target_rows = height - 1 - grid_x[valid]
    target_cols = grid_y[valid]
    np.maximum.at(
        output,
        (target_rows, target_cols),
        values[rows[valid], cols[valid]],
    )
    return output


def source_actor_pose_in_current_ego(source_pose_world, current_transform):
    """Express a previous BEV's ego actor frame in the current ego frame."""

    source_x, source_y, source_yaw = map(float, source_pose_world[:3])
    current_x = float(current_transform.location.x)
    current_y = float(current_transform.location.y)
    current_yaw = math.radians(float(current_transform.rotation.yaw))
    dx = source_x - current_x
    dy = source_y - current_y
    c = math.cos(current_yaw)
    s = math.sin(current_yaw)
    relative_yaw = (
        float(source_yaw) - current_yaw + math.pi
    ) % (2.0 * math.pi) - math.pi
    return (
        c * dx + s * dy,
        -s * dx + c * dy,
        relative_yaw,
    )


def transform_ego_geometry_item(item, source_pose_in_current):
    """Reproject one CVT geometry dictionary into the current ego frame."""

    result = dict(item or {})
    ox, oy, yaw = map(float, source_pose_in_current[:3])
    c = math.cos(yaw)
    s = math.sin(yaw)

    def transform_points(points):
        rows = np.asarray(points or [], dtype=np.float64).reshape((-1, 2))
        if not len(rows):
            return []
        return np.column_stack(
            (
                ox + c * rows[:, 0] - s * rows[:, 1],
                oy + s * rows[:, 0] + c * rows[:, 1],
            )
        ).tolist()

    if result.get("polygon_xy") is not None:
        result["polygon_xy"] = transform_points(result.get("polygon_xy"))
    center = result.get("center_xy")
    if center is not None and len(center) >= 2:
        result["center_xy"] = transform_points([center])[0]
    if result.get("yaw_deg") is not None:
        result["yaw_deg"] = float(result["yaw_deg"]) + math.degrees(yaw)
    return result


def prediction_in_current_ego(
    prediction,
    source_pose_world,
    current_transform,
    cfg,
):
    """Build a display-only rolling BEV centred and aligned on the live ego."""

    if prediction is None or source_pose_world is None:
        return prediction
    relative_pose = source_actor_pose_in_current_ego(
        source_pose_world,
        current_transform,
    )
    output = dict(prediction)
    seg = prediction.get("seg_mask")
    if seg is not None:
        values = np.asarray(seg)
        if values.ndim == 3:
            output["seg_mask"] = np.stack(
                [
                    warp_bev_grid_to_path_origin(channel, relative_pose, cfg)
                    for channel in values
                ],
                axis=0,
            )
        elif values.ndim == 2:
            output["seg_mask"] = warp_bev_grid_to_path_origin(
                values,
                relative_pose,
                cfg,
            )

    grid_keys = (
        "lidar_static_mask",
        "lidar_static_obstacle_mask",
        "lidar_object_mask",
        "lidar_object_filtered_mask",
        "lidar_object_obstacle_mask",
        "lidar_nonvehicle_object_mask",
        "lidar_nonvehicle_filtered_obstacle_mask",
        "lidar_nonvehicle_obstacle_mask",
        "lidar_object_category_labels",
    )
    for key in grid_keys:
        if prediction.get(key) is not None:
            output[key] = warp_bev_grid_to_path_origin(
                prediction[key],
                relative_pose,
                cfg,
            )

    for key in ("raw_detections", "detections", "vehicles", "free_slots"):
        if prediction.get(key) is not None:
            output[key] = [
                transform_ego_geometry_item(item, relative_pose)
                for item in prediction.get(key) or []
            ]
    output["display_frame"] = "current_ego"
    output["display_source_pose_in_current_ego"] = list(relative_pose)
    return output


def merge_current_lidar_into_path_prediction(
    prediction,
    lidar_layer,
    actor_pose_in_path,
    cfg,
):
    """Accumulate a fresh LiDAR observation in the original planning frame."""
    merged = dict(prediction or {})
    if lidar_layer is None:
        return merged
    object_layer = lidar_layer.get("all_objects") or {}
    mappings = (
        (lidar_layer, "occupancy", "lidar_static_mask"),
        (lidar_layer, "safety_occupancy", "lidar_static_obstacle_mask"),
        (object_layer, "occupancy", "lidar_object_mask"),
        (object_layer, "filtered_occupancy", "lidar_object_filtered_mask"),
        (object_layer, "safety_occupancy", "lidar_object_obstacle_mask"),
        (object_layer, "nonvehicle_occupancy", "lidar_nonvehicle_object_mask"),
        (
            object_layer,
            "nonvehicle_filtered_occupancy",
            "lidar_nonvehicle_filtered_obstacle_mask",
        ),
        (
            object_layer,
            "nonvehicle_safety_occupancy",
            "lidar_nonvehicle_obstacle_mask",
        ),
    )
    added_cells = 0
    for source, source_key, prediction_key in mappings:
        if source_key not in source:
            continue
        warped = warp_bev_grid_to_path_origin(
            source[source_key],
            actor_pose_in_path,
            cfg,
        ).astype(np.uint8)
        old = merged.get(prediction_key)
        if old is None:
            combined = warped
        else:
            combined = np.maximum(
                np.asarray(old, dtype=np.uint8),
                warped,
            )
        added_cells += int(
            np.count_nonzero((warped > 0) & (combined != np.asarray(old, dtype=np.uint8)))
        ) if old is not None else int(np.count_nonzero(warped))
        merged[prediction_key] = combined
    labels = object_layer.get("category_labels")
    if labels is not None:
        warped_labels = warp_bev_grid_to_path_origin(
            labels,
            actor_pose_in_path,
            cfg,
        ).astype(np.uint8)
        old_labels = merged.get("lidar_object_category_labels")
        combined_labels = (
            warped_labels
            if old_labels is None
            else np.where(
                warped_labels > 0,
                warped_labels,
                np.asarray(old_labels, dtype=np.uint8),
            ).astype(np.uint8)
        )
        merged["lidar_object_category_labels"] = combined_labels
    merged["fresh_lidar_replan"] = True
    merged["fresh_lidar_added_cells"] = int(added_cells)
    return merged


def environment_vehicle_boxes_in_ego(
    environment_vehicle_objects,
    ego_transform,
):
    boxes = []
    if ego_transform is None:
        return boxes
    for environment_object in environment_vehicle_objects or []:
        try:
            box_world = (
                pdc.environment_object_bbox_world_points(
                    environment_object
                )
            )
            box_ego = pdc.inverse_transform_points(
                np.asarray(box_world, dtype=np.float32),
                ego_transform,
            )
            boxes.append(box_ego)
        except Exception:
            continue
    return boxes


def blit_cam(screen, font, buf, x, y, w, h, label):
    if buf is None:
        pygame.draw.rect(screen, (15, 15, 15), (x, y, w, h))
    else:
        resized = cv2.resize(buf, (w, h), interpolation=cv2.INTER_LINEAR)
        rgb = legacy_camera_frame_to_display_rgb(resized)
        surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        screen.blit(surf, (x, y))
    screen.blit(font.render(label, True, (245, 235, 120)), (x + 8, y + 8))


def bev_to_pixel(point, rect):
    x, y = float(point[0]), float(point[1])
    left, top, width, height = rect
    u = left + (y - BEV_CFG["y_min"]) / (BEV_CFG["y_max"] - BEV_CFG["y_min"]) * width
    v = top + (BEV_CFG["x_max"] - x) / (BEV_CFG["x_max"] - BEV_CFG["x_min"]) * height
    return int(round(u)), int(round(v))


def pixel_to_bev(point, rect):
    px, py = float(point[0]), float(point[1])
    left, top, width, height = rect
    y = BEV_CFG["y_min"] + (px - float(left)) / max(1.0, float(width)) * (
        BEV_CFG["y_max"] - BEV_CFG["y_min"]
    )
    x = BEV_CFG["x_max"] - (py - float(top)) / max(1.0, float(height)) * (
        BEV_CFG["x_max"] - BEV_CFG["x_min"]
    )
    return float(x), float(y)


def select_clicked_free_slot(prediction, mouse_position, rect):
    if prediction is None or not pygame.Rect(rect).collidepoint(mouse_position):
        return None
    point = pixel_to_bev(mouse_position, rect)
    free_slots = [item for item in (prediction.get("free_slots") or []) if not item.get("occupied")]
    containing = []
    for slot in free_slots:
        polygon = slot.get("polygon_xy") or []
        if len(polygon) >= 3 and point_in_polygon(point, polygon):
            center = slot.get("center_xy") or point
            containing.append((math.hypot(point[0] - float(center[0]), point[1] - float(center[1])), slot))
    if containing:
        containing.sort(key=lambda item: item[0])
        return containing[0][1]
    nearest = []
    for slot in free_slots:
        center = slot.get("center_xy") or []
        if len(center) >= 2:
            nearest.append((math.hypot(point[0] - float(center[0]), point[1] - float(center[1])), slot))
    if nearest:
        nearest.sort(key=lambda item: item[0])
        if nearest[0][0] <= 0.65:
            return nearest[0][1]
    return None


def polygon_in_bev(points):
    pts = np.asarray(points, dtype=np.float32).reshape((-1, 2))
    if pts.size == 0:
        return False
    return bool(
        np.max(pts[:, 0]) >= BEV_CFG["x_min"]
        and np.min(pts[:, 0]) <= BEV_CFG["x_max"]
        and np.max(pts[:, 1]) >= BEV_CFG["y_min"]
        and np.min(pts[:, 1]) <= BEV_CFG["y_max"]
    )


def draw_polygon(screen, rect, points, color, width=2, fill=None):
    pts = [bev_to_pixel(p, rect) for p in points]
    if len(pts) < 3:
        return
    if fill is not None:
        pygame.draw.polygon(screen, fill, pts)
    pygame.draw.lines(screen, color, True, pts, width)


def draw_dashed_line(screen, color, start, end, width=2, dash_px=9, gap_px=6):
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    dx, dy = ex - sx, ey - sy
    length = math.hypot(dx, dy)
    if length < 1.0:
        return
    ux, uy = dx / length, dy / length
    pos = 0.0
    while pos < length:
        dash_end = min(length, pos + float(dash_px))
        p1 = (int(round(sx + ux * pos)), int(round(sy + uy * pos)))
        p2 = (int(round(sx + ux * dash_end)), int(round(sy + uy * dash_end)))
        pygame.draw.line(screen, color, p1, p2, width)
        pos += float(dash_px + gap_px)


def draw_hybrid_plan(screen, font, rect, plan):
    if not plan:
        return
    target = plan.get("target_slot") or {}
    target_poly = target.get("polygon_xy")
    if target_poly:
        draw_polygon(screen, rect, target_poly, (80, 210, 255), width=2)

    rear_points = plan.get("rear_path_xy") or []
    if len(rear_points) >= 2:
        for idx in range(1, len(rear_points)):
            draw_dashed_line(
                screen,
                (205, 210, 225),
                bev_to_pixel(rear_points[idx - 1], rect),
                bev_to_pixel(rear_points[idx], rect),
                width=1,
                dash_px=5,
                gap_px=5,
            )

    points = plan.get("path_xy") or []
    if len(points) >= 2:
        states = plan.get("states") or []
        trajectory = plan.get("trajectory") or []
        profile = plan.get("trajectory_profile") or {}
        profile_max = max(0.1, float(profile.get("max_target_speed_kmh", 0.0)))
        for idx in range(1, len(points)):
            direction = 1
            if idx < len(states) and len(states[idx]) >= 4:
                direction = int(states[idx][3])
            planned_speed = 0.0
            if idx < len(trajectory):
                planned_speed = abs(float(trajectory[idx].get("target_speed_kmh", 0.0)))
            speed_ratio = max(0.0, min(1.0, planned_speed / profile_max))
            if direction >= 0:
                color = (35, int(125 + 105 * speed_ratio), int(155 + 100 * speed_ratio))
            else:
                color = (int(165 + 90 * speed_ratio), int(90 + 80 * speed_ratio), 55)
            pygame.draw.line(
                screen,
                color,
                bev_to_pixel(points[idx - 1], rect),
                bev_to_pixel(points[idx], rect),
                4,
            )
        pygame.draw.circle(screen, (255, 245, 80), bev_to_pixel(points[0], rect), 5)
        pygame.draw.circle(screen, (255, 95, 210), bev_to_pixel(points[-1], rect), 6)
        if profile:
            profile_text = "TRAJ vmax={:.1f}km/h ETA={:.1f}s a={:.1f}/d={:.1f} thin=rear".format(
                float(profile.get("max_target_speed_kmh", 0.0)),
                float(profile.get("duration_s", 0.0)),
                float(profile.get("max_acceleration_mps2", 0.0)),
                float(profile.get("max_deceleration_mps2", 0.0)),
            )
            screen.blit(
                font.render(profile_text, True, (170, 225, 255)),
                (rect[0] + 8, rect[1] + rect[3] - 44),
            )
    else:
        preview_points = plan.get("preview_path_xy") or []
        if len(preview_points) >= 2:
            preview_states = plan.get("states") or []
            for idx in range(1, len(preview_points)):
                direction = 1
                if idx < len(preview_states) and len(preview_states[idx]) >= 4:
                    direction = int(preview_states[idx][3])
                preview_color = (255, 205, 80) if direction >= 0 else (255, 145, 60)
                draw_dashed_line(
                    screen,
                    preview_color,
                    bev_to_pixel(preview_points[idx - 1], rect),
                    bev_to_pixel(preview_points[idx], rect),
                    width=2,
                )
            pygame.draw.circle(screen, (255, 235, 120), bev_to_pixel(preview_points[0], rect), 4)
            pygame.draw.circle(screen, (255, 130, 70), bev_to_pixel(preview_points[-1], rect), 5)

    message = str(plan.get("message", ""))
    if message:
        prefix = "TRACK" if plan.get("trackable") else "PREVIEW"
        color = (70, 235, 255) if plan.get("ok") else (255, 180, 80)
        screen.blit(
            font.render("A* {}: {}".format(prefix, message[:34]), True, color),
            (rect[0] + 8, rect[1] + rect[3] - 24),
        )


def make_seg_surface(seg_mask, size):
    if seg_mask is None:
        return None
    mask = np.asarray(seg_mask)
    if mask.ndim != 3 or mask.shape[0] < 2:
        return None
    h, w = mask.shape[1], mask.shape[2]
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    parking = mask[0] > 0
    vehicle = mask[1] > 0
    rgb[parking] = (40, 170, 80)
    rgb[vehicle] = (220, 65, 55)
    surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    surf = pygame.transform.smoothscale(surf, (size, size))
    surf.set_alpha(80)
    return surf


def make_lidar_static_surface(mask, size):
    if mask is None:
        return None
    occupancy = np.asarray(mask, dtype=np.uint8)
    if occupancy.ndim == 3:
        occupancy = occupancy[0]
    if occupancy.ndim != 2:
        return None
    h, w = occupancy.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[occupancy > 0] = (255, 165, 40)
    surf = pygame.surfarray.make_surface(
        np.transpose(rgb, (1, 0, 2))
    )
    surf = pygame.transform.scale(surf, (size, size))
    surf.set_colorkey((0, 0, 0))
    surf.set_alpha(210)
    return surf


def make_lidar_object_surface(category_labels, size):
    if category_labels is None:
        return None
    labels = np.asarray(category_labels, dtype=np.uint8)
    if labels.ndim == 3:
        labels = labels[0]
    if labels.ndim != 2:
        return None
    h, w = labels.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    # Dynamic-avoidance visualization is pedestrian-only. Vehicle/static
    # occupancy remains available internally to the parking planner.
    rgb[labels == 3] = (255, 70, 210)
    surf = pygame.surfarray.make_surface(
        np.transpose(rgb, (1, 0, 2))
    )
    surf = pygame.transform.scale(surf, (size, size))
    surf.set_colorkey((0, 0, 0))
    surf.set_alpha(225)
    return surf


def draw_ego_vehicle_in_bev(
    screen,
    font,
    rect,
    vehicle_specs=None,
    ego_pose=(0.0, 0.0, 0.0),
    label_rear_axle=True,
):
    specs = vehicle_specs or {}
    half_length = float(specs.get("half_length", 2.3))
    half_width = float(specs.get("half_width", 1.0))
    x, y, yaw = (
        float(ego_pose[0]),
        float(ego_pose[1]),
        float(ego_pose[2]),
    )
    local_polygon = np.asarray(
        [
            [half_length, -half_width],
            [half_length, half_width],
            [-half_length, half_width],
            [-half_length, -half_width],
        ],
        dtype=np.float32,
    )
    c, s = math.cos(yaw), math.sin(yaw)
    polygon = np.column_stack(
        (
            x + c * local_polygon[:, 0] - s * local_polygon[:, 1],
            y + s * local_polygon[:, 0] + c * local_polygon[:, 1],
        )
    )
    draw_polygon(
        screen,
        rect,
        polygon,
        (255, 235, 80),
        width=3,
        fill=(70, 68, 35),
    )
    rear_local_x = float(specs.get("rear_axle_x", -1.386417))
    rear_local_y = float(specs.get("rear_axle_y", 0.000002))
    rear_axle = (
        x + c * rear_local_x - s * rear_local_y,
        y + s * rear_local_x + c * rear_local_y,
    )
    rear_px = bev_to_pixel(rear_axle, rect)
    pygame.draw.circle(screen, (235, 240, 255), rear_px, 4)
    if label_rear_axle:
        screen.blit(
            font.render("RA", True, (235, 240, 255)),
            (rear_px[0] + 5, rear_px[1] - 8),
        )


def draw_bev_grid(
    screen,
    font,
    rect,
    vehicle_specs=None,
    draw_center_ego=True,
):
    left, top, width, height = rect
    pygame.draw.rect(screen, (18, 22, 24), rect)
    for meters in range(-10, 12, 2):
        p1 = bev_to_pixel((meters, BEV_CFG["y_min"]), rect)
        p2 = bev_to_pixel((meters, BEV_CFG["y_max"]), rect)
        color = (82, 88, 90) if meters == 0 else (42, 48, 50)
        pygame.draw.line(screen, color, p1, p2, 1)
        p3 = bev_to_pixel((BEV_CFG["x_min"], meters), rect)
        p4 = bev_to_pixel((BEV_CFG["x_max"], meters), rect)
        pygame.draw.line(screen, color, p3, p4, 1)
    pygame.draw.rect(screen, (120, 130, 130), rect, 1)
    if draw_center_ego:
        draw_ego_vehicle_in_bev(
            screen,
            font,
            rect,
            vehicle_specs=vehicle_specs,
        )
    screen.blit(font.render("+x front", True, (170, 180, 180)), (left + 8, top + 6))
    screen.blit(font.render("+y right", True, (170, 180, 180)), (left + width - 94, top + height - 24))


def draw_dynamic_tracks(
    screen,
    font,
    rect,
    dynamic_state,
    dynamic_info=None,
    ego_display_pose=None,
):
    tracks = list((dynamic_state or {}).get("tracks") or [])
    risky_ids = {
        int(item.get("object_id", -1))
        for item in ((dynamic_info or {}).get("risky_tracks") or [])
    }
    pose = ego_display_pose
    for track in tracks:
        x = float(track.get("x", 0.0))
        y = float(track.get("y", 0.0))
        vx = float(track.get("vx", 0.0))
        vy = float(track.get("vy", 0.0))
        yaw = float(track.get("yaw", 0.0))
        if pose is not None:
            c, s = math.cos(float(pose[2])), math.sin(float(pose[2]))
            x, y = (
                float(pose[0]) + c * x - s * y,
                float(pose[1]) + s * x + c * y,
            )
            vx, vy = c * vx - s * vy, s * vx + c * vy
            yaw += float(pose[2])
        half_l = 0.5 * float(track.get("length", 1.0))
        half_w = 0.5 * float(track.get("width", 0.8))
        local = np.asarray(
            [
                [half_l, -half_w],
                [half_l, half_w],
                [-half_l, half_w],
                [-half_l, -half_w],
            ],
            dtype=np.float32,
        )
        c, s = math.cos(yaw), math.sin(yaw)
        polygon = np.column_stack(
            (
                x + c * local[:, 0] - s * local[:, 1],
                y + s * local[:, 0] + c * local[:, 1],
            )
        )
        object_id = int(track.get("object_id", -1))
        color = (255, 65, 65) if object_id in risky_ids else (255, 165, 45)
        draw_polygon(screen, rect, polygon, color, width=3, fill=(75, 38, 22))
        centers = []
        for horizon in (0.0, 0.5, 1.0, 2.0):
            center = (x + vx * horizon, y + vy * horizon)
            centers.append(bev_to_pixel(center, rect))
        for idx in range(1, len(centers)):
            pygame.draw.line(screen, color, centers[idx - 1], centers[idx], 2)
            pygame.draw.circle(screen, color, centers[idx], 3)
        label = "{}:{} {:.1f}m/s".format(
            str(track.get("class_name", "dyn"))[:3],
            object_id,
            float(track.get("speed_mps", 0.0)),
        )
        screen.blit(font.render(label, True, color), (centers[0][0] + 4, centers[0][1] - 16))


def draw_bev_panel(
    screen,
    font,
    rect,
    prediction,
    oracle,
    show_oracle,
    hybrid_plan=None,
    vehicle_specs=None,
    selecting_slot=False,
    selected_slot=None,
    ego_display_pose=None,
    dynamic_state=None,
    dynamic_info=None,
    view_label=None,
):
    draw_bev_grid(
        screen,
        font,
        rect,
        vehicle_specs=vehicle_specs,
        draw_center_ego=ego_display_pose is None,
    )
    if prediction is not None:
        seg = make_seg_surface(prediction.get("seg_mask"), rect[2])
        if seg is not None:
            screen.blit(seg, (rect[0], rect[1]))
        lidar_objects = make_lidar_object_surface(
            prediction.get("lidar_object_category_labels"),
            rect[2],
        )
        if lidar_objects is not None:
            screen.blit(lidar_objects, (rect[0], rect[1]))
        else:
            lidar_static = make_lidar_static_surface(
                prediction.get("lidar_static_mask"),
                rect[2],
            )
            if lidar_static is not None:
                screen.blit(lidar_static, (rect[0], rect[1]))

    if prediction is not None:
        detections = prediction.get("raw_detections") or prediction.get("detections") or []
        for det in detections:
            class_name = str(det.get("class", ""))
            color = (50, 220, 95) if class_name == "parking" else (245, 70, 62)
            draw_polygon(screen, rect, det["polygon_xy"], color, width=3)
            px, py = bev_to_pixel(det.get("center_xy", det["polygon_xy"][0]), rect)
            label = "{:.2f}".format(float(det.get("score", 0.0)))
            screen.blit(font.render(label, True, color), (px + 3, py - 8))
        for slot in prediction.get("free_slots") or []:
            if slot.get("occupied"):
                continue
            is_selected = slot is selected_slot
            if not is_selected and selected_slot is not None:
                slot_id = slot.get("id") or slot.get("slot_id")
                selected_id = selected_slot.get("id") or selected_slot.get(
                    "slot_id"
                )
                if slot_id is not None and selected_id is not None:
                    is_selected = str(slot_id) == str(selected_id)
                else:
                    slot_center = slot.get("center_xy")
                    selected_center = selected_slot.get("center_xy")
                    if slot_center is not None and selected_center is not None:
                        is_selected = math.hypot(
                            float(slot_center[0]) - float(selected_center[0]),
                            float(slot_center[1]) - float(selected_center[1]),
                        ) <= 0.15
            color = (255, 235, 70) if is_selected else (55, 255, 125)
            draw_polygon(
                screen,
                rect,
                slot.get("polygon_xy") or [],
                color,
                width=5 if is_selected else 3,
            )
        lidar_summary = prediction.get("lidar_object_summary") or {}
        if lidar_summary:
            category_points = (
                lidar_summary.get("category_point_counts") or {}
            )
            lidar_text = (
                "LiDAR PEDESTRIAN ONLY points={}"
            ).format(
                int(category_points.get("pedestrian", 0)),
            )
            screen.blit(
                font.render(lidar_text, True, (65, 220, 255)),
                (rect[0] + 8, rect[1] + 30),
            )
    draw_hybrid_plan(screen, font, rect, hybrid_plan)
    draw_dynamic_tracks(
        screen,
        font,
        rect,
        dynamic_state,
        dynamic_info=dynamic_info,
        ego_display_pose=ego_display_pose,
    )
    if ego_display_pose is not None:
        draw_ego_vehicle_in_bev(
            screen,
            font,
            rect,
            vehicle_specs=vehicle_specs,
            ego_pose=ego_display_pose,
        )
        fixed_view_label = font.render(
            "BEV0 FIXED | EGO MOVES",
            True,
            (255, 235, 90),
        )
        screen.blit(
            fixed_view_label,
            (
                rect[0] + rect[2] - fixed_view_label.get_width() - 10,
                rect[1] + 8,
            ),
        )
    elif view_label:
        rolling_view_label = font.render(
            str(view_label),
            True,
            (65, 220, 255),
        )
        screen.blit(
            rolling_view_label,
            (
                rect[0] + rect[2] - rolling_view_label.get_width() - 10,
                rect[1] + 8,
            ),
        )
    if selecting_slot:
        prompt = "CLICK A GREEN FREE SLOT"
        label = font.render(prompt, True, (255, 245, 80))
        background = label.get_rect(topleft=(rect[0] + 10, rect[1] + 10)).inflate(12, 8)
        pygame.draw.rect(screen, (20, 20, 20), background)
        pygame.draw.rect(screen, (255, 235, 70), background, 2)
        screen.blit(label, (rect[0] + 10, rect[1] + 10))


def oracle_scene(vehicle, world, parked_vehicles):
    ego_transform = vehicle.get_transform()
    slots = []
    for slot in pdc.build_parking_slot_specs(pdc.LIDAR_CONFIG):
        poly_world = np.asarray(slot.get("polygon_world"), dtype=np.float32)
        if poly_world.size == 0:
            continue
        ego = pdc.world_xy_to_ego_xyz(poly_world, ego_transform, z=0.0)[:, :2]
        if polygon_in_bev(ego):
            slots.append({"id": slot.get("slot_id", ""), "polygon_xy": ego.tolist()})
    vehicles = []
    try:
        actors = pdc.collect_parking_label_vehicle_actors(
            world,
            ego_actor=vehicle,
            parked_vehicles=parked_vehicles,
            cfg=pdc.LIDAR_CONFIG,
            ego_transform=ego_transform,
            include_ego_bev_actors=True,
        )
    except Exception:
        actors = parked_vehicles
    for actor in actors:
        try:
            pts_world = pdc.actor_footprint_world_points(actor)
            ego = pdc.inverse_transform_points(pts_world, ego_transform)[:, :2]
        except Exception:
            continue
        if polygon_in_bev(ego):
            vehicles.append({"id": getattr(actor, "id", 0), "polygon_xy": ego.tolist()})
    return {"slots": slots, "vehicles": vehicles}


def make_run_logger(args):
    if not os.path.isdir(args.log_dir):
        os.makedirs(args.log_dir)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.log_dir, "caa_grid_cvt_live_{}".format(stamp))
    os.makedirs(run_dir)
    csv_path = os.path.join(run_dir, "inference_log.csv")
    f = open(csv_path, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(
        [
            "wall_time",
            "frame",
            "latency_ms",
            "raw_parking",
            "raw_vehicle",
            "reserved",
            "seg_parking_px",
            "seg_vehicle_px",
            "lidar_frame",
            "lidar_static_points",
            "lidar_static_cells",
            "lidar_blocked_slots",
            "lidar_enabled",
            "lidar_object_points",
            "lidar_object_cells",
            "lidar_vehicle_points",
            "lidar_pedestrian_points",
            "lidar_dynamic_points",
            "ego_x",
            "ego_y",
            "ego_yaw",
            "weather",
            "status",
        ]
    )
    f.flush()
    with open(os.path.join(run_dir, "args.json"), "w") as jf:
        json.dump(vars(args), jf, indent=2)
    print("[log] {}".format(csv_path), flush=True)
    return run_dir, f, writer


def set_spectator(world, vehicle):
    transform = vehicle.get_transform()
    loc = transform.location
    spectator = world.get_spectator()
    spectator.set_transform(
        carla.Transform(
            carla.Location(x=loc.x, y=loc.y, z=loc.z + 36.0),
            carla.Rotation(pitch=-90.0, yaw=transform.rotation.yaw, roll=0.0),
        )
    )


def destroy_actor(actor):
    if actor is None:
        return
    try:
        actor.destroy()
    except Exception:
        pass


def _topdown_ground_z(world, world_x, world_y, fallback_z=0.0):
    """Find road/sidewalk/ground height without moving the clicked XY."""
    try:
        hits = world.cast_ray(
            carla.Location(x=float(world_x), y=float(world_y), z=float(fallback_z) + 60.0),
            carla.Location(x=float(world_x), y=float(world_y), z=float(fallback_z) - 20.0),
        )
        allowed = {
            carla.CityObjectLabel.Roads,
            carla.CityObjectLabel.RoadLines,
            carla.CityObjectLabel.Sidewalks,
            carla.CityObjectLabel.Ground,
            carla.CityObjectLabel.Terrain,
        }
        ground_hits = [float(hit.location.z) for hit in hits if hit.label in allowed]
        if ground_hits:
            return max(ground_hits)
    except Exception:
        pass
    return float(fallback_z)


def spawn_stationary_pedestrian(world, bp_lib, world_x, world_y, fallback_z, pedestrian_index):
    """Spawn one physics-enabled walker without an AI controller."""
    blueprints = list(bp_lib.filter("walker.pedestrian.*"))
    if not blueprints:
        raise RuntimeError("no walker.pedestrian blueprint is available")
    bp = blueprints[int(pedestrian_index) % len(blueprints)]
    if bp.has_attribute("is_invincible"):
        bp.set_attribute("is_invincible", "false")
    if bp.has_attribute("role_name"):
        bp.set_attribute("role_name", "topdown_stationary_pedestrian")

    ground_z = _topdown_ground_z(world, world_x, world_y, fallback_z)
    actor = None
    for z_offset in (0.25, 0.55, 0.90):
        transform = carla.Transform(
            carla.Location(x=float(world_x), y=float(world_y), z=float(ground_z) + z_offset),
            carla.Rotation(yaw=float((int(pedestrian_index) * 47) % 360)),
        )
        actor = world.try_spawn_actor(bp, transform)
        if actor is not None:
            break
    if actor is None:
        raise RuntimeError("spawn position is blocked")

    # No controller.ai.walker actor is created.  Explicit zero targets also
    # keep the walker stationary if its physics component was initialized with
    # residual movement.
    try:
        actor.set_simulate_physics(True)
    except Exception:
        pass
    try:
        actor.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        actor.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    except Exception:
        pass
    return actor, float(ground_z)


def spawn_moving_pedestrian(
    world,
    bp_lib,
    world_x,
    world_y,
    fallback_z,
    pedestrian_index,
    heading_deg,
    speed_mps=MOVING_PEDESTRIAN_SPEED_MPS,
):
    """Spawn a walker that keeps crossing in the selected world direction."""
    actor, ground_z = spawn_stationary_pedestrian(
        world,
        bp_lib,
        world_x,
        world_y,
        fallback_z,
        pedestrian_index,
    )
    heading = math.radians(float(heading_deg))
    actor.apply_control(
        carla.WalkerControl(
            direction=carla.Vector3D(
                x=math.cos(heading),
                y=math.sin(heading),
                z=0.0,
            ),
            speed=float(speed_mps),
            jump=False,
        )
    )
    return actor, ground_z


def update_moving_pedestrian_patrols(state):
    """Reverse click-spawned walkers at both ends of a short line segment."""
    actors_by_id = {
        int(actor.id): actor
        for actor in state.get("actors", [])
        if getattr(actor, "is_alive", False)
    }
    patrols = state.get("moving_pedestrian_patrols", {})
    live_patrols = {}
    for actor_id, patrol in patrols.items():
        actor_id = int(actor_id)
        actor = actors_by_id.get(actor_id)
        if actor is None:
            continue
        try:
            location = actor.get_location()
            dx = float(location.x) - float(patrol["center_x"])
            dy = float(location.y) - float(patrol["center_y"])
            projection = (
                dx * float(patrol["axis_x"])
                + dy * float(patrol["axis_y"])
            )
            direction_sign = float(patrol.get("direction_sign", 1.0))
            half_range = float(
                patrol.get(
                    "half_range_m",
                    MOVING_PEDESTRIAN_PATROL_HALF_RANGE_M,
                )
            )
            if projection >= half_range:
                direction_sign = -1.0
            elif projection <= -half_range:
                direction_sign = 1.0
            patrol["direction_sign"] = direction_sign
            actor.apply_control(
                carla.WalkerControl(
                    direction=carla.Vector3D(
                        x=direction_sign * float(patrol["axis_x"]),
                        y=direction_sign * float(patrol["axis_y"]),
                        z=0.0,
                    ),
                    speed=float(
                        patrol.get(
                            "speed_mps",
                            MOVING_PEDESTRIAN_SPEED_MPS,
                        )
                    ),
                    jump=False,
                )
            )
            live_patrols[actor_id] = patrol
        except Exception:
            continue
    state["moving_pedestrian_patrols"] = live_patrols


def _stationary_vehicle_blueprints(bp_lib):
    """Return deterministic four-wheel blueprints suitable for click spawning."""
    blueprints = []
    for pattern in getattr(pdc, "PARKED_VEHICLE_FILTERS", ()):
        found = list(bp_lib.filter(pattern))
        if found:
            blueprints.append(found[0])
    if not blueprints:
        blueprints = list(bp_lib.filter("vehicle.*"))

    four_wheel = []
    for bp in blueprints:
        try:
            if bp.has_attribute("number_of_wheels"):
                attribute = bp.get_attribute("number_of_wheels")
                wheel_count = (
                    int(attribute.as_int())
                    if hasattr(attribute, "as_int")
                    else int(str(attribute))
                )
                if wheel_count != 4:
                    continue
        except Exception:
            pass
        four_wheel.append(bp)
    return four_wheel


def _stationary_vehicle_yaw(world_x, world_y, ego_yaw_deg):
    """Align clicks near a marked slot with that slot, otherwise with the ego."""
    try:
        slots = pdc.build_parking_slot_specs(pdc.LIDAR_CONFIG)
        nearest = min(
            slots,
            key=lambda slot: (
                (float(slot["x"]) - float(world_x)) ** 2
                + (float(slot["y"]) - float(world_y)) ** 2
            ),
        )
        distance = math.hypot(
            float(nearest["x"]) - float(world_x),
            float(nearest["y"]) - float(world_y),
        )
        if distance <= 2.5:
            return float(nearest["yaw"])
    except Exception:
        pass
    return float(ego_yaw_deg)


def spawn_stationary_vehicle(
    world,
    bp_lib,
    world_x,
    world_y,
    fallback_z,
    yaw_deg,
    vehicle_index,
):
    """Spawn one non-physical, non-autopilot vehicle at the clicked point."""
    blueprints = _stationary_vehicle_blueprints(bp_lib)
    if not blueprints:
        raise RuntimeError("no four-wheel vehicle blueprint is available")
    bp = blueprints[int(vehicle_index) % len(blueprints)]
    if bp.has_attribute("role_name"):
        bp.set_attribute("role_name", "topdown_stationary_vehicle")
    if bp.has_attribute("color"):
        colors = bp.get_attribute("color").recommended_values
        if colors:
            bp.set_attribute("color", colors[int(vehicle_index) % len(colors)])

    ground_z = _topdown_ground_z(world, world_x, world_y, fallback_z)
    transform = carla.Transform(
        carla.Location(
            x=float(world_x),
            y=float(world_y),
            z=float(ground_z) + 0.30,
        ),
        carla.Rotation(yaw=float(yaw_deg)),
    )
    actor = world.try_spawn_actor(bp, transform)
    if actor is None:
        raise RuntimeError("spawn position is blocked")

    try:
        actor.set_autopilot(False)
    except Exception:
        pass
    try:
        actor.apply_control(
            carla.VehicleControl(
                throttle=0.0,
                steer=0.0,
                brake=1.0,
                hand_brake=True,
            )
        )
    except Exception:
        pass
    try:
        actor.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        actor.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    except Exception:
        pass
    try:
        actor.set_simulate_physics(False)
    except Exception:
        pass
    return actor, float(ground_z)


def spawn_stationary_prop(
    world,
    bp_lib,
    world_x,
    world_y,
    fallback_z,
    prop_kind,
    prop_index,
):
    """Spawn a fixed box, traffic cone, or plant pot at the clicked point."""
    blueprint_ids = CLICK_PROP_BLUEPRINTS.get(str(prop_kind), ())
    blueprints = []
    for blueprint_id in blueprint_ids:
        found = list(bp_lib.filter(blueprint_id))
        if found:
            blueprints.append(found[0])
    if not blueprints:
        raise RuntimeError("no {} prop blueprint is available".format(prop_kind))

    bp = blueprints[int(prop_index) % len(blueprints)]
    if bp.has_attribute("role_name"):
        bp.set_attribute("role_name", "topdown_stationary_{}".format(prop_kind))
    ground_z = _topdown_ground_z(world, world_x, world_y, fallback_z)
    transform = carla.Transform(
        carla.Location(
            x=float(world_x),
            y=float(world_y),
            z=float(ground_z) + 0.05,
        ),
        carla.Rotation(yaw=float((int(prop_index) * 37) % 360)),
    )
    actor = world.try_spawn_actor(bp, transform)
    if actor is None:
        raise RuntimeError("spawn position is blocked")

    try:
        actor.set_simulate_physics(False)
    except Exception:
        pass
    try:
        actor.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        actor.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    except Exception:
        pass
    return actor, float(ground_z)


def _topdown_spawn_action(flags):
    """Map right-click modifier flags to one deterministic spawn action."""
    flags = int(flags)
    shift = bool(flags & int(cv2.EVENT_FLAG_SHIFTKEY))
    ctrl = bool(flags & int(cv2.EVENT_FLAG_CTRLKEY))
    alt = bool(flags & int(cv2.EVENT_FLAG_ALTKEY))
    if alt and ctrl:
        return "plant"
    if alt and shift:
        return "cone"
    if alt:
        return "person"
    if ctrl:
        return "remove"
    if shift:
        return "vehicle"
    return "moving_person"


def _remove_nearest_clicked_actor(state, world_x, world_y):
    candidates = []
    for kind, actors, max_distance in (
        ("person", state.get("actors", []), 1.35),
        ("vehicle", state.get("vehicle_actors", []), 3.0),
        ("prop", state.get("prop_actors", []), 1.75),
    ):
        for actor in list(actors):
            try:
                if not actor.is_alive:
                    continue
                location = actor.get_location()
                distance = math.hypot(
                    float(location.x) - float(world_x),
                    float(location.y) - float(world_y),
                )
                if distance <= float(max_distance):
                    display_kind = kind
                    if kind == "prop":
                        display_kind = state.get("prop_kinds", {}).get(
                            int(actor.id),
                            "prop",
                        )
                    candidates.append((distance, kind, display_kind, actor))
            except Exception:
                continue
    if not candidates:
        raise RuntimeError("no click-spawned object nearby")

    _, collection_kind, kind, actor = min(candidates, key=lambda item: item[0])
    actor_id = int(actor.id)
    destroy_actor(actor)
    if collection_kind == "person":
        state["actors"][:] = [
            item for item in state.get("actors", []) if int(item.id) != actor_id
        ]
        state.get("moving_pedestrian_ids", set()).discard(actor_id)
        state.get("moving_pedestrian_patrols", {}).pop(actor_id, None)
    elif collection_kind == "vehicle":
        state["vehicle_actors"][:] = [
            item
            for item in state.get("vehicle_actors", [])
            if int(item.id) != actor_id
        ]
        known_vehicles = state.get("known_vehicle_actors")
        if known_vehicles is not None:
            known_vehicles[:] = [
                item for item in known_vehicles if int(item.id) != actor_id
            ]
    else:
        state["prop_actors"][:] = [
            item
            for item in state.get("prop_actors", [])
            if int(item.id) != actor_id
        ]
        state.get("prop_kinds", {}).pop(actor_id, None)
    return kind, actor_id


def topdown_spawn_mouse_callback(event, x, y, flags, state):
    if event not in (cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN) or not state.get("active", False):
        return
    camera_transform = state.get("camera_transform")
    if camera_transform is None:
        state["message"] = "click action failed: top-down camera is not ready"
        return
    width = int(state.get("width", pdc.TOPDOWN_SIZE))
    height = int(state.get("height", pdc.TOPDOWN_SIZE))
    try:
        world_xyz = pdc.topdown_pixel_to_world_xyz(
            int(x),
            int(y),
            camera_transform,
            width,
            height,
            pdc.TOPDOWN_FOV,
            pdc.TOPDOWN_CLICK_GROUND_Z,
        )
        if world_xyz is None:
            raise RuntimeError("clicked ray does not intersect the ground")
        world_x = float(world_xyz[0])
        world_y = float(world_xyz[1])
        fallback_z = float(world_xyz[2])
        action = (
            "person"
            if event == cv2.EVENT_MBUTTONDOWN
            else _topdown_spawn_action(flags)
        )

        if action == "remove":
            kind, actor_id = _remove_nearest_clicked_actor(
                state,
                world_x,
                world_y,
            )
            state["last_world_xyz"] = (world_x, world_y, fallback_z)
            state["message"] = "removed {} id={} near ({:.1f},{:.1f})".format(
                kind,
                actor_id,
                world_x,
                world_y,
            )
            print("[topdown-remove] {}".format(state["message"]), flush=True)
        elif action == "vehicle":
            ego_yaw = float(
                state["ego_vehicle"].get_transform().rotation.yaw
            )
            yaw_deg = _stationary_vehicle_yaw(world_x, world_y, ego_yaw)
            actor, ground_z = spawn_stationary_vehicle(
                state["world"],
                state["bp_lib"],
                world_x,
                world_y,
                fallback_z,
                yaw_deg,
                len(state["vehicle_actors"]),
            )
            state["vehicle_actors"].append(actor)
            known_vehicles = state.get("known_vehicle_actors")
            if known_vehicles is not None:
                known_vehicles.append(actor)
            state["last_world_xyz"] = (world_x, world_y, float(ground_z))
            state["message"] = (
                "spawned stationary vehicle id={} at ({:.1f},{:.1f}) yaw={:.0f}"
            ).format(
                int(actor.id),
                world_x,
                world_y,
                yaw_deg,
            )
            print("[vehicle] {}".format(state["message"]), flush=True)
        elif action == "moving_person":
            # Walk along the top-down view's horizontal screen axis.  CARLA's
            # camera-local +Y axis points to screen-right, so it is the camera
            # yaw plus 90 degrees in world coordinates.  Basing this on the
            # camera (instead of ego yaw) keeps the patrol horizontal even
            # while the vehicle turns during parking.
            topdown_yaw = float(camera_transform.rotation.yaw)
            crossing_heading = topdown_yaw + (
                -90.0
                if int(state.get("moving_spawn_count", 0)) % 2
                else 90.0
            )
            actor, ground_z = spawn_moving_pedestrian(
                state["world"],
                state["bp_lib"],
                world_x,
                world_y,
                fallback_z,
                len(state["actors"]),
                crossing_heading,
            )
            state["actors"].append(actor)
            state.setdefault("moving_pedestrian_ids", set()).add(
                int(actor.id)
            )
            crossing_heading_rad = math.radians(crossing_heading)
            state.setdefault("moving_pedestrian_patrols", {})[
                int(actor.id)
            ] = {
                "center_x": float(world_x),
                "center_y": float(world_y),
                "axis_x": math.cos(crossing_heading_rad),
                "axis_y": math.sin(crossing_heading_rad),
                "direction_sign": 1.0,
                "speed_mps": MOVING_PEDESTRIAN_SPEED_MPS,
                "half_range_m": MOVING_PEDESTRIAN_PATROL_HALF_RANGE_M,
            }
            state["moving_spawn_count"] = int(
                state.get("moving_spawn_count", 0)
            ) + 1
            state["last_world_xyz"] = (
                world_x,
                world_y,
                float(ground_z),
            )
            state["message"] = (
                "spawned HORIZONTAL PATROL person id={} speed={:.2f}m/s range=+/-{:.1f}m"
            ).format(
                int(actor.id),
                MOVING_PEDESTRIAN_SPEED_MPS,
                MOVING_PEDESTRIAN_PATROL_HALF_RANGE_M,
            )
            print("[moving-pedestrian] {}".format(state["message"]), flush=True)
        elif action == "person":
            actor, ground_z = spawn_stationary_pedestrian(
                state["world"],
                state["bp_lib"],
                world_x,
                world_y,
                fallback_z,
                len(state["actors"]),
            )
            state["actors"].append(actor)
            state["last_world_xyz"] = (world_x, world_y, float(ground_z))
            state["message"] = "spawned stationary person id={} at ({:.1f},{:.1f})".format(
                int(actor.id),
                world_x,
                world_y,
            )
            print("[pedestrian] {}".format(state["message"]), flush=True)
        else:
            actor, ground_z = spawn_stationary_prop(
                state["world"],
                state["bp_lib"],
                world_x,
                world_y,
                fallback_z,
                action,
                len(state["prop_actors"]),
            )
            state["prop_actors"].append(actor)
            state["prop_kinds"][int(actor.id)] = action
            state["last_world_xyz"] = (world_x, world_y, float(ground_z))
            state["message"] = "spawned {} id={} at ({:.1f},{:.1f})".format(
                action,
                int(actor.id),
                world_x,
                world_y,
            )
            print("[prop] {}".format(state["message"]), flush=True)
    except Exception as exc:
        state["message"] = "click action failed: {}".format(exc)
        print("[topdown-click-error] {}".format(exc), flush=True)


# Keep the old name import-compatible for any external launcher.
topdown_pedestrian_mouse_callback = topdown_spawn_mouse_callback


def consume_console_snapshot_key():
    if msvcrt is None:
        return False
    fired = False
    try:
        while msvcrt.kbhit():
            key = msvcrt.getwch()
            if key in ("p", "P"):
                fired = True
    except Exception:
        return False
    return fired


def show_topdown_window(buffer, vehicle, control, weather_name, pedestrian_state):
    if buffer is None:
        cv2.waitKey(1)
        return
    view = legacy_camera_frame_to_display_bgr(buffer)
    h, w = view.shape[:2]
    camera_transform = pdc.topdown_camera_transform_from_vehicle(vehicle)
    pedestrian_state["camera_transform"] = camera_transform
    pedestrian_state["width"] = int(w)
    pedestrian_state["height"] = int(h)
    live_pedestrians = []
    for actor in pedestrian_state.get("actors", []):
        try:
            if actor.is_alive:
                live_pedestrians.append(actor)
        except Exception:
            pass
    pedestrian_state["actors"][:] = live_pedestrians
    live_pedestrian_ids = {int(actor.id) for actor in live_pedestrians}
    pedestrian_state["moving_pedestrian_ids"] = {
        int(actor_id)
        for actor_id in pedestrian_state.get("moving_pedestrian_ids", set())
        if int(actor_id) in live_pedestrian_ids
    }
    update_moving_pedestrian_patrols(pedestrian_state)
    live_vehicles = []
    for actor in pedestrian_state.get("vehicle_actors", []):
        try:
            if actor.is_alive:
                live_vehicles.append(actor)
        except Exception:
            pass
    pedestrian_state["vehicle_actors"][:] = live_vehicles
    live_props = []
    for actor in pedestrian_state.get("prop_actors", []):
        try:
            if actor.is_alive:
                live_props.append(actor)
        except Exception:
            pass
    pedestrian_state["prop_actors"][:] = live_props
    live_prop_ids = {int(actor.id) for actor in live_props}
    pedestrian_state["prop_kinds"] = {
        int(actor_id): kind
        for actor_id, kind in pedestrian_state.get("prop_kinds", {}).items()
        if int(actor_id) in live_prop_ids
    }

    if live_pedestrians:
        locations = [actor.get_location() for actor in live_pedestrians]
        points = [[loc.x, loc.y, loc.z + 1.0] for loc in locations]
        u, v, valid, _ = pdc.project_world_points_to_camera_pixels(
            points,
            camera_transform,
            w,
            h,
            pdc.TOPDOWN_FOV,
        )
        for actor, px, py, visible in zip(live_pedestrians, u, v, valid):
            if not bool(visible):
                continue
            point = (int(round(float(px))), int(round(float(py))))
            cv2.circle(view, point, 9, (255, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(
                view,
                "{}{}".format(
                    "M"
                    if int(actor.id)
                    in pedestrian_state.get("moving_pedestrian_ids", set())
                    else "P",
                    int(actor.id),
                ),
                (point[0] + 11, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 0, 255),
                1,
                cv2.LINE_AA,
            )
    for actor in live_vehicles:
        try:
            polygon = pdc.actor_footprint_world_points(actor)[:, :2]
            pdc.draw_topdown_world_polygon(
                view,
                polygon,
                camera_transform,
                (0, 165, 255),
                label="V{}".format(int(actor.id)),
                z=float(actor.get_location().z) + 0.25,
                thickness=2,
                fill_alpha=0.08,
            )
        except Exception:
            pass
    for actor in live_props:
        try:
            prop_kind = pedestrian_state.get("prop_kinds", {}).get(
                int(actor.id),
                "prop",
            )
            polygon = pdc.actor_footprint_world_points(actor)[:, :2]
            pdc.draw_topdown_world_polygon(
                view,
                polygon,
                camera_transform,
                (80, 220, 255),
                label="{}{}".format(prop_kind[:1].upper(), int(actor.id)),
                z=float(actor.get_location().z) + 0.10,
                thickness=2,
                fill_alpha=0.12,
            )
        except Exception:
            pass
    transform = vehicle.get_transform()
    lines = [
        "TOPDOWN | R infer | C weather: {}".format(weather_name),
        "pos=({:.2f},{:.2f}) yaw={:.1f} steer={:+.2f} th={:.2f} br={:.2f}".format(
            transform.location.x,
            transform.location.y,
            transform.rotation.yaw,
            control.steer,
            control.throttle,
            control.brake,
        ),
        "RCLICK moving person | ALT+RCLICK stationary | MCLICK stationary",
        "CTRL+RCLICK remove",
        "SHIFT+RCLICK vehicle | SHIFT+ALT cone | CTRL+ALT plant",
        "click-spawned: people={} vehicles={} props={}".format(
            len(live_pedestrians),
            len(live_vehicles),
            len(live_props),
        ),
        str(pedestrian_state.get("message", "BEV slot click starts auto park | manual keys override")),
    ]
    for idx, line in enumerate(lines):
        y = 26 + idx * 24
        cv2.putText(view, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(view, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 255, 230), 1, cv2.LINE_AA)
    cv2.drawMarker(view, (w // 2, h // 2), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.imshow(pdc.TOPDOWN_WINDOW_NAME, view)
    cv2.waitKey(1)


def main():
    args = parse_args()
    active_planner_algorithm = normalize_planner_algorithm(
        args.parking_planner
    )
    if active_planner_algorithm == PLANNER_HOPE_SAC and not str(
        args.hope_checkpoint or ""
    ).strip():
        if not os.path.isfile(DEFAULT_HOPE_CHECKPOINT):
            raise FileNotFoundError(
                "HOPE planner requires --hope-checkpoint; default not found: {}".format(
                    DEFAULT_HOPE_CHECKPOINT
                )
            )
        args.hope_checkpoint = DEFAULT_HOPE_CHECKPOINT
    worker_proc = start_worker(args)
    conn, worker_status = connect_worker(args)
    if active_planner_algorithm == PLANNER_HOPE_SAC:
        hope_status = worker_status.get("hope_original") or {}
        if not bool(hope_status.get("available", False)):
            raise RuntimeError(
                "HOPE planner is selected but its worker is unavailable: {}".format(
                    hope_status.get("error", "checkpoint was not loaded")
                )
            )
    if active_planner_algorithm == PLANNER_LI_ITERATIVE_OCP:
        li_status = worker_status.get("li_iterative_ocp") or {}
        if not bool(li_status.get("available", False)):
            raise RuntimeError(
                "Li iterative OCP planner is selected but IPOPT is unavailable: {}".format(
                    li_status.get("error", "solver was not loaded")
                )
            )
    current_model_id = str(
        worker_status.get("model_id")
        or getattr(args, "initial_cvt_model", "5")
    )
    current_model_label = CVT_MODEL_LABELS.get(
        current_model_id,
        "{}:custom".format(current_model_id),
    )
    current_model_epoch = worker_status.get("epoch")
    dynamic_q_policy, _ = load_dynamic_q_policy(args)
    dynamic_policy_active = DYNAMIC_POLICY_NAME

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    if not args.no_load_world:
        # Recover a synchronous mode left behind by a force-closed previous
        # run before load_world().  CARLA can otherwise wait for the dead
        # synchronous master's tick while loading Town05 and remain at frame
        # zero indefinitely.
        bootstrap_world = client.get_world()
        bootstrap_settings = bootstrap_world.get_settings()
        if bool(bootstrap_settings.synchronous_mode):
            # Any connected CARLA client may release a stale synchronous
            # barrier.  Advance it once before changing settings so the RPC
            # does not wait on a master process that no longer exists.
            bootstrap_world.tick()
            bootstrap_settings.synchronous_mode = False
            bootstrap_settings.fixed_delta_seconds = None
            bootstrap_world.apply_settings(bootstrap_settings)
            print(
                "[CARLA] released stale synchronous mode before world load",
                flush=True,
            )
        client.load_world(args.town)
    world = client.get_world()
    print("[CARLA] map={}".format(world.get_map().name), flush=True)
    weather_presets = available_weather_presets(carla)
    weather_index = nearest_weather_preset_index(world.get_weather(), weather_presets)
    current_weather_name = weather_presets[weather_index][0] if weather_index >= 0 else "Custom"
    print(
        "[weather] current={} presets={} | C=next Shift+C=previous".format(
            current_weather_name,
            len(weather_presets),
        ),
        flush=True,
    )

    original_settings = world.get_settings()
    if bool(original_settings.synchronous_mode):
        # A force-closed inference client cannot restore CARLA's world
        # settings in its finally block.  Recover that stale synchronous
        # session before taking ownership; otherwise a fresh process can wait
        # forever at frame zero while applying the same synchronous settings.
        recovery_settings = world.get_settings()
        recovery_settings.synchronous_mode = False
        recovery_settings.fixed_delta_seconds = None
        world.apply_settings(recovery_settings)
        original_settings = world.get_settings()
        print("[CARLA] recovered stale synchronous world settings", flush=True)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / float(args.fps)
    world.apply_settings(settings)
    world.tick()

    bp_lib = world.get_blueprint_library()
    parked_layout = "none" if args.no_spawn_parked else str(args.parked_layout)
    if parked_layout == "none":
        parked_vehicles = []
    elif parked_layout == "fixed":
        parked_vehicles = pdc.spawn_fixed_inference_parked_vehicles(
            world, bp_lib
        )
    else:
        parked_vehicles = pdc.spawn_parked_vehicles(client, world, bp_lib)
    print(
        "[PARKED LAYOUT] mode={} spawned={}".format(
            parked_layout, len(parked_vehicles)
        ),
        flush=True,
    )
    environment_vehicle_objects = (
        pdc.collect_static_car_environment_objects(
            world,
            cfg=pdc.LIDAR_CONFIG,
        )
    )
    print(
        "[LiDAR] Town05 environment vehicles cached={}".format(
            len(environment_vehicle_objects)
        ),
        flush=True,
    )
    vehicle_bp = bp_lib.filter(pdc.VEHICLE_FILTER)[0]
    spawn_point = carla.Transform(
        carla.Location(x=pdc.SPAWN_X, y=pdc.SPAWN_Y, z=pdc.SPAWN_Z),
        carla.Rotation(yaw=pdc.SPAWN_YAW),
    )
    vehicle = world.spawn_actor(vehicle_bp, spawn_point)
    collision_buffer = {"events": [], "last_event": None, "count": 0}
    collision_sensor = world.spawn_actor(
        bp_lib.find("sensor.other.collision"),
        carla.Transform(),
        attach_to=vehicle,
    )
    collision_sensor.listen(pdc.make_collision_callback(collision_buffer))
    print(
        "[benchmark] collision sensor ON id={}".format(
            int(collision_sensor.id)
        ),
        flush=True,
    )
    set_spectator(world, vehicle)
    vehicle_specs = vehicle_specs_from_actor(vehicle, pdc.LIDAR_CONFIG)
    print(
        "[planner-vehicle] source={} half_length={:.2f} half_width={:.2f} wheel_base={:.3f} bicycle_max_steer_deg={:.1f} front_wheel_max_steer_deg={:.1f} min_turn_radius={:.2f} rear_axle_x={:.3f}".format(
            str(vehicle_specs.get("spec_source", "-")),
            float(vehicle_specs.get("half_length", 0.0)),
            float(vehicle_specs.get("half_width", 0.0)),
            float(vehicle_specs.get("wheel_base", 0.0)),
            math.degrees(float(vehicle_specs.get("max_steer_rad", 0.0))),
            float(vehicle_specs.get("front_wheel_max_steer_deg", 0.0)),
            float(vehicle_specs.get("min_turning_radius", 0.0)),
            float(vehicle_specs.get("rear_axle_x", 0.0)),
        ),
        flush=True,
    )

    avm_buffers = {name: [None, None, None] for name in CAMERAS}
    avm_cameras = {}
    for name, (loc, rot) in pdc.AVM_CONFIGS.items():
        cam = pdc.spawn_rgb_camera(
            world,
            bp_lib,
            vehicle,
            carla.Transform(loc, rot),
            int(pdc.AVM_WIDTH),
            int(pdc.AVM_HEIGHT),
            str(pdc.AVM_FOV),
        )
        cam.listen(pdc.make_camera_callback(avm_buffers[name]))
        avm_cameras[name] = cam

    lidar_sensor = None
    lidar_transform = None
    lidar_buffer = {"sample": None}
    lidar_callback = make_static_semantic_lidar_callback(lidar_buffer)
    semantic_lidar_enabled = False
    lidar_enabled = False
    if not args.no_lidar_static:
        lidar_sensor, lidar_transform = spawn_static_semantic_lidar(
            world,
            bp_lib,
            vehicle,
            pdc.LIDAR_CONFIG,
        )
        semantic_lidar_enabled = set_semantic_lidar_enabled(
            lidar_sensor,
            True,
            lidar_callback,
            lidar_buffer,
        )
        lidar_enabled = bool(semantic_lidar_enabled)
        print(
            "[LiDAR] semantic all-object sensor ON id={} channels={} pps={} range={}m transform={}".format(
                int(lidar_sensor.id),
                int(pdc.LIDAR_CONFIG.get("lidar_channels", 128)),
                int(
                    pdc.LIDAR_CONFIG.get(
                        "lidar_points_per_second",
                        1280000,
                    )
                ),
                float(pdc.LIDAR_CONFIG.get("lidar_range", 36.0)),
                pdc.transform_to_dict(lidar_transform),
            ),
            flush=True,
        )

    topdown_camera = None
    topdown_buffer = [None, None, None]
    stationary_pedestrians = []
    stationary_vehicles = []
    stationary_props = []
    topdown_pedestrian_state = {
        "active": False,
        "world": world,
        "bp_lib": bp_lib,
        "ego_vehicle": vehicle,
        "actors": stationary_pedestrians,
        "moving_pedestrian_ids": set(),
        "moving_pedestrian_patrols": {},
        "moving_spawn_count": 0,
        "vehicle_actors": stationary_vehicles,
        "prop_actors": stationary_props,
        "prop_kinds": {},
        "known_vehicle_actors": parked_vehicles,
        "camera_transform": None,
        "width": int(pdc.TOPDOWN_SIZE),
        "height": int(pdc.TOPDOWN_SIZE),
        "message": "RCLICK moving person | ALT+RCLICK stationary person",
    }
    if not args.no_topdown_window:
        topdown_bp = bp_lib.find("sensor.camera.rgb")
        topdown_bp.set_attribute("image_size_x", str(pdc.TOPDOWN_SIZE))
        topdown_bp.set_attribute("image_size_y", str(pdc.TOPDOWN_SIZE))
        topdown_bp.set_attribute("fov", str(pdc.TOPDOWN_FOV))
        topdown_camera = world.spawn_actor(
            topdown_bp,
            pdc.topdown_camera_transform_from_vehicle(vehicle),
        )
        topdown_camera.listen(pdc.make_camera_callback(topdown_buffer))
        cv2.namedWindow(pdc.TOPDOWN_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(pdc.TOPDOWN_WINDOW_NAME, pdc.TOPDOWN_SIZE, pdc.TOPDOWN_SIZE)
        topdown_pedestrian_state["active"] = True
        cv2.setMouseCallback(
            pdc.TOPDOWN_WINDOW_NAME,
            topdown_spawn_mouse_callback,
            topdown_pedestrian_state,
        )

    os.environ.setdefault("SDL_VIDEO_WINDOW_POS", "40,40")
    pygame.init()
    cam_w = int(pdc.AVM_WIDTH)
    cam_h = int(pdc.AVM_HEIGHT)
    bev_size = 520
    hud_h = 86
    view_w = cam_w * 2 + bev_size
    view_h = max(cam_h * 2, bev_size)
    bev_rect = (cam_w * 2, 0, bev_size, bev_size)
    screen = pygame.display.set_mode((view_w, view_h + hud_h))
    pygame.display.set_caption(
        "CAA Grid CVT | 1 Hybrid A* | 2 HJBA* | 3 Li-FTHA-OCP | R infer"
    )
    font = pygame.font.SysFont("monospace", 15)
    big_font = pygame.font.SysFont("monospace", 18)
    clock = pygame.time.Clock()
    run_dir, log_file, log_writer = make_run_logger(args)
    benchmark_log_path = os.path.join(
        run_dir,
        "parking_benchmark_episodes.csv",
    )
    benchmark_recorder = ParkingEpisodeRecorder(
        benchmark_log_path,
        evaluation_mode=args.benchmark_evaluation_mode,
        lateral_tolerance_m=args.benchmark_lateral_tolerance_m,
        longitudinal_tolerance_m=args.benchmark_longitudinal_tolerance_m,
        yaw_tolerance_deg=args.benchmark_yaw_tolerance_deg,
        timeout_s=0.0,
    )
    print(
        (
            "[benchmark] {} mode={} success=(lateral<={:.2f}m, "
            "longitudinal<={:.2f}m, yaw<={:.1f}deg) execution_timeout=OFF"
        ).format(
            benchmark_log_path,
            args.benchmark_evaluation_mode,
            float(args.benchmark_lateral_tolerance_m),
            float(args.benchmark_longitudinal_tolerance_m),
            float(args.benchmark_yaw_tolerance_deg),
        ),
        flush=True,
    )

    def finish_benchmark(
        reason,
        completed=False,
        timed_out=False,
    ):
        if benchmark_recorder.active is None:
            return None
        snapshot = world.get_snapshot()
        row = benchmark_recorder.finish(
            vehicle.get_transform(),
            end_wall_time=time.time(),
            end_sim_time=float(snapshot.timestamp.elapsed_seconds),
            end_frame=int(snapshot.frame),
            collision_events=collision_buffer.get("events") or [],
            completed=bool(completed),
            timed_out=bool(timed_out),
            termination_reason=str(reason),
        )
        if row is not None:
            print(
                (
                    "[benchmark] episode={} outcome={} success={} "
                    "pos={:.3f}m lateral={:.3f}m longitudinal={:.3f}m "
                    "yaw={:.2f}deg time={:.2f}s collisions={}"
                ).format(
                    row["episode_id"],
                    row["outcome"],
                    bool(row["success"]),
                    float(row["position_error_m"]),
                    float(row["lateral_error_m"]),
                    float(row["longitudinal_error_m"]),
                    float(row["orientation_error_deg"]),
                    float(row["duration_s"]),
                    int(row["collision_count"]),
                ),
                flush=True,
            )
        return row

    control_log_path = os.path.join(run_dir, "autopark_control_log.csv")
    control_log_file = open(control_log_path, "w", newline="")
    control_fields = [
        "wall_time", "frame", "ego_x", "ego_y", "ego_yaw_deg", "speed_kmh",
        "phase", "path_error_m", "heading_error_deg", "final_yaw_error_deg",
        "nearest_index", "target_index", "lookahead_m", "trajectory_speed_kmh",
        "planned_speed_kmh", "desired_bicycle_steer_deg", "limited_bicycle_steer_deg",
        "hope_rs_speed_cap_kmh", "remaining_distance_m", "segment_end_distance_m",
        "segment_end_along_m", "final_along_m", "cusp_overshot",
        "steer_rate_limited", "reacquired", "carla_steer", "throttle", "brake", "reverse",
        "dynamic_policy", "dynamic_tracks", "dynamic_risks", "dynamic_min_ttc_s",
        "dynamic_clearance_m", "dynamic_speed_scale", "dynamic_steer_residual",
        "dynamic_q_stop_gate", "dynamic_q_fail_closed",
        "dynamic_pedestrian_tag_corrections", "dynamic_policy_error",
        "dynamic_q_state", "dynamic_q_action", "dynamic_q_value",
    ]
    control_log_writer = csv.DictWriter(control_log_file, fieldnames=control_fields)
    control_log_writer.writeheader()
    control_log_file.flush()
    control_log_count = 0
    print("[control-log] {}".format(control_log_path), flush=True)
    dynamic_log_path = os.path.join(run_dir, "dynamic_obstacle_log.csv")
    dynamic_log_file = open(dynamic_log_path, "w", newline="")
    dynamic_log_writer = csv.DictWriter(
        dynamic_log_file,
        fieldnames=[
            "wall_time",
            "frame",
            "lidar_timestamp",
            "point_count",
            "track_count",
            "pedestrian_count",
            "vehicle_count",
            "pedestrian_tag_corrections",
            "vehicle_tag_corrections",
            "pedestrian_tracks_json",
        ],
    )
    dynamic_log_writer.writeheader()
    dynamic_log_file.flush()
    dynamic_log_count = 0
    print("[dynamic-log] {}".format(dynamic_log_path), flush=True)
    snapshot_dir = os.path.join(run_dir, "snapshots")
    os.makedirs(snapshot_dir)

    control = carla.VehicleControl()
    path_follower = HybridPathFollower(
        vehicle_specs,
        FollowerConfig(
            forward_speed_kmh=float(args.auto_forward_speed_kmh),
            reverse_speed_kmh=float(args.auto_reverse_speed_kmh),
            terminal_speed_kmh=float(args.auto_terminal_speed_kmh),
        ),
    )
    dynamic_tracker = DynamicObstacleTracker(
        max_age_s=float(args.dynamic_track_max_age_s),
        allowed_classes=("pedestrian",),
    )
    dynamic_controller = DynamicAvoidanceController(
        clearance_m=float(args.dynamic_clearance_m),
        ego_half_length=float(vehicle_specs.get("half_length", 2.3)),
        ego_half_width=float(vehicle_specs.get("half_width", 1.0)),
    )
    dynamic_avoidance_enabled = bool(
        not args.no_dynamic_avoidance and lidar_sensor is not None
    )
    latest_dynamic_state = {"frame": -1, "timestamp": None, "tracks": []}
    latest_dynamic_info = {
        "policy": "disabled" if not dynamic_avoidance_enabled else dynamic_policy_active,
        "speed_scale": 1.0,
        "steer_residual": 0.0,
        "q_stop_gate": False,
        "policy_fail_closed": False,
        "track_count": 0,
        "risk_count": 0,
        "min_ttc_s": float("inf"),
        "nearest_clearance_m": float("inf"),
    }
    latest_lidar_sample = None
    latest_lidar_sample_synced = False
    dynamic_pedestrian_actor_ids = set()
    dynamic_actor_ids_last_frame = -100000
    print(
        "[dynamic-avoidance] {} per-frame semantic LiDAR | policy={} "
        "clearance={:.2f}m | TTC/clearance are Q-state metrics only".format(
            "ON" if dynamic_avoidance_enabled else "OFF",
            dynamic_policy_active,
            float(args.dynamic_clearance_m),
        ),
        flush=True,
    )
    latest_prediction = None
    latest_prediction_origin_pose = None
    latest_hybrid_plan = None
    latest_oracle = None
    latest_latency = 0.0
    status = "warming sensors | weather={}".format(current_weather_name)
    infer_counter = 0
    pending_snapshot = False
    pending_autopark = False
    selecting_autopark_slot = False
    selected_autopark_slot = None
    active_autopark_prediction = None
    active_parking_boundary_polygon_xy = None
    autopark_path_origin_pose = None
    online_replan_count = 0
    online_replan_error_frames = 0
    hope_live = {"active": False}

    def clear_hope_live(reason="inactive"):
        hope_live.clear()
        hope_live.update({"active": False, "reason": str(reason)})

    def stop_unsafe_hope_rs(reason, frame):
        """Fail closed, then let HOPE replan only after CARLA has stopped."""

        message = "HOPE RS SAFETY STOP: {}".format(reason)
        _invalidate_hope_live_rs(hope_live, int(frame), message)
        path_follower.clear(message)
        stop_control = carla.VehicleControl(
            throttle=0.0,
            brake=1.0,
            steer=0.0,
            reverse=bool(control.reverse),
            hand_brake=False,
        )
        # The normal control command was already applied earlier in this CARLA
        # tick. Override it now so the very next physics step is braking.
        vehicle.apply_control(stop_control)
        print("[HOPE-RS-safety] {}".format(message), flush=True)
        return stop_control, message

    snapshot_counter = 0
    last_snapshot_path = ""
    last_snapshot_key_ms = -100000
    show_oracle = False
    ignore_quit_until_ms = pygame.time.get_ticks() + 1200

    print(
        "[controls] 1=Hybrid A* 2=HJBA* 3=Li-FTHA-OCP 4=RL-OGM 5=HOPE | M=CVT Model 4/5 | R=inference, click green slot | Q-learning fixed | RCLICK=moving pedestrian | ALT+RCLICK=stationary pedestrian | L LiDAR | C/Shift+C weather | W/S/A/D/Space override | ESC quit",
        flush=True,
    )
    print(
        "[planner] active={} ({})".format(
            active_planner_algorithm,
            planner_display_name(active_planner_algorithm),
        ),
        flush=True,
    )

    try:
        while True:
            clock.tick(args.fps)
            benchmark_finish_request = None
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    if pygame.time.get_ticks() < ignore_quit_until_ms:
                        continue
                    print("[exit] pygame window close event", flush=True)
                    return 0
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return 0
                    planner_key_map = {
                        pygame.K_1: 1,
                        pygame.K_KP1: 1,
                        pygame.K_2: 2,
                        pygame.K_KP2: 2,
                        pygame.K_3: 3,
                        pygame.K_KP3: 3,
                        pygame.K_4: 4,
                        pygame.K_KP4: 4,
                        pygame.K_5: 5,
                        pygame.K_KP5: 5,
                    }
                    if event.key in planner_key_map:
                        selected_index = planner_key_map[event.key]
                        selected_algorithm = PLANNER_KEY_BINDINGS[
                            selected_index
                        ]
                        if (
                            selected_algorithm == PLANNER_HOPE_SAC
                            and not bool(
                                (worker_status.get("hope_original") or {}).get(
                                    "available", False
                                )
                            )
                        ):
                            status = (
                                "HOPE is not loaded; launch start_hope_cvt_inference.cmd"
                            )
                            print("[planner] {}".format(status), flush=True)
                            continue
                        if (
                            selected_algorithm == PLANNER_LI_ITERATIVE_OCP
                            and not bool(
                                (worker_status.get("li_iterative_ocp") or {}).get(
                                    "available", False
                                )
                            )
                        ):
                            status = "Li iterative OCP is unavailable: IPOPT worker not loaded"
                            print("[planner] {}".format(status), flush=True)
                            continue
                        if selected_algorithm != active_planner_algorithm:
                            clear_hope_live("parking planner changed")
                            finish_benchmark(
                                "cancelled: parking planner changed"
                            )
                            path_follower.clear(
                                "parking planner changed"
                            )
                            dynamic_controller.reset()
                            pending_autopark = False
                            selecting_autopark_slot = False
                            selected_autopark_slot = None
                            latest_hybrid_plan = None
                            active_planner_algorithm = selected_algorithm
                        status = "planner {}: {} selected; press R".format(
                            selected_index,
                            planner_display_name(
                                active_planner_algorithm
                            ),
                        )
                        print(
                            "[planner] {} ({})".format(
                                active_planner_algorithm,
                                planner_display_name(
                                    active_planner_algorithm
                                ),
                            ),
                            flush=True,
                        )
                    if event.key == pygame.K_m:
                        model_switch_busy = bool(
                            hope_live.get("active", False)
                            or path_follower.active
                            or pending_autopark
                            or selecting_autopark_slot
                        )
                        if model_switch_busy:
                            status = (
                                "CVT model switch blocked during active "
                                "parking/slot selection"
                            )
                            print("[CVT-model] {}".format(status), flush=True)
                        else:
                            target_model_id = (
                                "4" if current_model_id == "5" else "5"
                            )
                            try:
                                status = "loading CVT Model {}...".format(
                                    target_model_id
                                )
                                print(
                                    "[CVT-model] {}".format(status),
                                    flush=True,
                                )
                                conn.send(
                                    {
                                        "cmd": "switch_cvt_model",
                                        "model_id": target_model_id,
                                    }
                                )
                                switch_reply = conn.recv()
                                if not switch_reply.get("ok"):
                                    raise RuntimeError(
                                        switch_reply.get(
                                            "error", "worker rejected switch"
                                        )
                                    )
                                current_model_id = str(
                                    switch_reply.get(
                                        "model_id", target_model_id
                                    )
                                )
                                current_model_label = CVT_MODEL_LABELS.get(
                                    current_model_id,
                                    "{}:custom".format(current_model_id),
                                )
                                current_model_epoch = switch_reply.get(
                                    "epoch"
                                )
                                for key in (
                                    "model_id",
                                    "epoch",
                                    "val_loss",
                                    "device",
                                    "backbone",
                                    "camera",
                                    "checkpoint",
                                    "target_schema",
                                    "available_model_ids",
                                ):
                                    if key in switch_reply:
                                        worker_status[key] = switch_reply[key]
                                latest_prediction = None
                                latest_prediction_origin_pose = None
                                latest_hybrid_plan = None
                                selected_autopark_slot = None
                                active_autopark_prediction = None
                                pending_snapshot = True
                                status = (
                                    "CVT {} epoch={} selected in {:.0f}ms; "
                                    "refreshing snapshot"
                                ).format(
                                    current_model_label,
                                    current_model_epoch,
                                    float(
                                        switch_reply.get(
                                            "switch_latency_ms", 0.0
                                        )
                                    ),
                                )
                                print(
                                    "[CVT-model] {}".format(status),
                                    flush=True,
                                )
                            except Exception as exc:
                                status = "CVT model switch failed: {}".format(
                                    exc
                                )
                                print(
                                    "[CVT-model-error] {}".format(exc),
                                    flush=True,
                                )
                    if event.key == pygame.K_c:
                        try:
                            reverse_weather = bool(event.mod & pygame.KMOD_SHIFT)
                            weather_index, current_weather_name = step_weather(
                                world,
                                weather_presets,
                                weather_index,
                                reverse=reverse_weather,
                            )
                            status = "weather={} ({})".format(
                                current_weather_name,
                                "previous" if reverse_weather else "next",
                            )
                            print("[weather] {}".format(status), flush=True)
                        except Exception as exc:
                            status = "weather change failed: {}".format(exc)
                            print("[weather-error] {}".format(exc), flush=True)
                    if event.key == pygame.K_l:
                        if lidar_sensor is None:
                            status = "LiDAR unavailable: inference started with --no-lidar-static"
                            print("[LiDAR] {}".format(status), flush=True)
                        else:
                            try:
                                semantic_lidar_enabled = set_semantic_lidar_enabled(
                                    lidar_sensor,
                                    not bool(lidar_enabled),
                                    lidar_callback,
                                    lidar_buffer,
                                )
                                lidar_enabled = bool(semantic_lidar_enabled)
                                dynamic_avoidance_enabled = bool(
                                    lidar_enabled and not args.no_dynamic_avoidance
                                )
                                dynamic_tracker.reset()
                                dynamic_controller.reset()
                                latest_dynamic_state = {
                                    "frame": -1,
                                    "timestamp": None,
                                    "tracks": [],
                                }
                                latest_prediction = None
                                latest_prediction_origin_pose = None
                                latest_hybrid_plan = None
                                clear_hope_live("LiDAR state changed")
                                selected_autopark_slot = None
                                selecting_autopark_slot = False
                                pending_autopark = False
                                pending_snapshot = False
                                finish_benchmark("cancelled: LiDAR state changed")
                                path_follower.clear(
                                    "LiDAR state changed; press R to infer again"
                                )
                                status = "LiDAR {}: press R for a synchronized all-object BEV".format(
                                    "ON" if lidar_enabled else "OFF"
                                )
                                print("[LiDAR] {}".format(status), flush=True)
                            except Exception as exc:
                                status = "LiDAR toggle failed: {}".format(exc)
                                print("[LiDAR-error] {}".format(exc), flush=True)
                    if event.key == pygame.K_p:
                        if selecting_autopark_slot:
                            selecting_autopark_slot = False
                            selected_autopark_slot = None
                        now_ms = pygame.time.get_ticks()
                        if now_ms - last_snapshot_key_ms >= 600:
                            last_snapshot_key_ms = now_ms
                            pending_snapshot = True
                            status = "snapshot requested"
                            print("[snapshot] requested", flush=True)
                    if event.key == pygame.K_r:
                        if (
                            pending_autopark
                            or selecting_autopark_slot
                            or bool(hope_live.get("active", False))
                            or path_follower.active
                            or path_follower.completed
                            or path_follower.aborted
                        ):
                            finish_benchmark("cancelled by R")
                            clear_hope_live("cancelled by R")
                            path_follower.clear("auto parking cancelled by R")
                            dynamic_controller.reset()
                            pending_autopark = False
                            selecting_autopark_slot = False
                            selected_autopark_slot = None
                            status = path_follower.message
                            print("[auto-park] {}".format(status), flush=True)
                        else:
                            clear_hope_live("new auto-parking request")
                            pending_autopark = True
                            pending_snapshot = True
                            selecting_autopark_slot = False
                            selected_autopark_slot = None
                            status = "R requested: braking and CVT inference for slot selection"
                            print("[auto-park] requested", flush=True)
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and selecting_autopark_slot:
                    clicked_slot = select_clicked_free_slot(latest_prediction, event.pos, bev_rect)
                    if clicked_slot is None:
                        status = "selection rejected: click inside a GREEN free-slot polygon"
                        print("[auto-park] {}".format(status), flush=True)
                    elif args.no_hybrid_path:
                        selecting_autopark_slot = False
                        path_follower.cancel("AUTO ABORT: --no-hybrid-path disables selected-slot planning")
                        status = path_follower.message
                    else:
                        selected_autopark_slot = clicked_slot
                        center = clicked_slot.get("center_xy") or [0.0, 0.0]
                        status = (
                            "selected slot ({:.2f},{:.2f}); {} planning path "
                            "(max {:.1f}s)"
                        ).format(
                            float(center[0]),
                            float(center[1]),
                            planner_display_name(
                                active_planner_algorithm
                            ),
                            float(args.hybrid_path_time_ms) / 1000.0,
                        )
                        print("[auto-park] {}".format(status), flush=True)
                        try:
                            if benchmark_recorder.active is not None:
                                finish_benchmark("cancelled: replaced by a new selected slot")
                            benchmark_snapshot = world.get_snapshot()
                            benchmark_episode_id = benchmark_recorder.start(
                                clicked_slot,
                                vehicle.get_transform(),
                                start_wall_time=time.time(),
                                start_sim_time=float(
                                    benchmark_snapshot.timestamp.elapsed_seconds
                                ),
                                start_frame=int(benchmark_snapshot.frame),
                                model=current_model_label,
                                checkpoint_epoch=current_model_epoch,
                                weather=current_weather_name,
                                inference_time_s=float(latest_latency) / 1000.0,
                                collision_event_index=len(
                                    collision_buffer.get("events") or []
                                ),
                            )
                            print(
                                "[benchmark] episode={} selected; planning".format(
                                    benchmark_episode_id
                                ),
                                flush=True,
                            )
                            selected_boundary_polygon_xy = (
                                pdc.world_xy_to_ego_xyz(
                                    pdc.parking_lot_polygon_world(),
                                    vehicle.get_transform(),
                                    z=0.0,
                                )[:, :2].tolist()
                            )
                            latest_hybrid_plan = plan_live_selected_planner(
                                conn,
                                latest_prediction,
                                vehicle_specs=vehicle_specs,
                                bev_cfg=BEV_CFG,
                                max_time_s=max(0.01, float(args.hybrid_path_time_ms) / 1000.0),
                                start_direction=-1 if bool(control.reverse) else 1,
                                target_slot=clicked_slot,
                                forward_speed_kmh=float(args.auto_forward_speed_kmh),
                                reverse_speed_kmh=float(args.auto_reverse_speed_kmh),
                                terminal_speed_kmh=float(args.auto_terminal_speed_kmh),
                                initial_speed_kmh=vehicle_speed_kmh(vehicle),
                                parking_boundary_polygon_xy=(
                                    selected_boundary_polygon_xy
                                ),
                                planner_algorithm=(
                                    active_planner_algorithm
                                ),
                                hope_live_decision=bool(
                                    active_planner_algorithm
                                    == PLANNER_HOPE_SAC
                                ),
                                hope_decision_index=0,
                                hope_deterministic=bool(
                                    args.hope_live_deterministic
                                ),
                                stochastic_candidates=int(
                                    planner_stochastic_candidates(
                                        args, active_planner_algorithm
                                    )
                                ),
                            )
                            benchmark_recorder.update_from_plan(
                                latest_hybrid_plan
                            )
                            selecting_autopark_slot = False
                            if latest_hybrid_plan.get("arrived"):
                                clear_hope_live("target already reached")
                                path_follower.clear("AUTO PARK COMPLETE on initial HOPE frame")
                                path_follower.completed = True
                                vehicle.apply_control(
                                    carla.VehicleControl(
                                        throttle=0.0,
                                        brake=1.0,
                                        hand_brake=True,
                                    )
                                )
                                status = "AUTO PARK COMPLETE: HOPE target already reached"
                                finish_benchmark(status, completed=True)
                            elif latest_hybrid_plan.get("trackable"):
                                path_follower.start(latest_hybrid_plan, vehicle.get_transform())
                                if active_planner_algorithm == PLANNER_HOPE_SAC:
                                    hope_live.clear()
                                    hope_live.update(
                                        _new_hope_live_session(
                                            clicked_slot,
                                            latest_hybrid_plan,
                                            vehicle.get_transform(),
                                            int(benchmark_snapshot.frame),
                                            int(args.fps),
                                            vehicle_specs=vehicle_specs,
                                        )
                                    )
                                dynamic_controller.reset()
                                active_autopark_prediction = latest_prediction
                                active_parking_boundary_polygon_xy = (
                                    selected_boundary_polygon_xy
                                )
                                autopark_path_origin_pose = tuple(
                                    path_follower.bev0_origin_pose
                                )
                                online_replan_count = 0
                                online_replan_error_frames = 0
                                status = "AUTO STARTED for selected slot: {}".format(path_follower.message)
                                if bool(hope_live.get("active", False)):
                                    status = (
                                        "HOPE LIVE STARTED: fresh CVT every 0.5 s; "
                                        + path_follower.message
                                    )
                                print(
                                    "[auto-park] {} path accepted length={:.2f}m terminal_reverse={:.2f}m planner={:.2f}s/{:.2f}s".format(
                                        planner_display_name(
                                            active_planner_algorithm
                                        ),
                                        float(latest_hybrid_plan.get("path_length_m", 0.0)),
                                        float(latest_hybrid_plan.get("final_reverse_length_m", 0.0)),
                                        float(latest_hybrid_plan.get("elapsed_s", 0.0)),
                                        float(latest_hybrid_plan.get("planning_budget_s", 0.0)),
                                    ),
                                    flush=True,
                                )
                            else:
                                path_follower.cancel(
                                    "AUTO ABORT selected slot: {}".format(
                                        latest_hybrid_plan.get(
                                            "message", "no trackable path"
                                        )
                                    )
                                )
                                status = path_follower.message
                                print("[auto-park] {}".format(status), flush=True)
                                finish_benchmark(
                                    "planner abort: {}".format(status)
                                )
                        except Exception as exc:
                            selecting_autopark_slot = False
                            path_follower.cancel("AUTO ABORT selected-slot planner error: {}".format(exc))
                            status = path_follower.message
                            print("[auto-park] {}".format(status), flush=True)
                            finish_benchmark(
                                "planner error: {}".format(exc)
                            )

            keys = pygame.key.get_pressed()
            now_ms = pygame.time.get_ticks()
            if (
                (keys[pygame.K_p] or consume_console_snapshot_key())
                and now_ms - last_snapshot_key_ms >= 600
            ):
                last_snapshot_key_ms = now_ms
                pending_snapshot = True
                status = "snapshot requested"
                print("[snapshot] requested", flush=True)
            manual_override = bool(
                keys[pygame.K_w]
                or keys[pygame.K_s]
                or keys[pygame.K_a]
                or keys[pygame.K_d]
                or keys[pygame.K_SPACE]
            )
            if manual_override and pending_autopark:
                pending_autopark = False
                status = "manual override: pending auto parking cancelled"
                print("[auto-park] pending request cancelled by manual override", flush=True)
            if manual_override and selecting_autopark_slot:
                selecting_autopark_slot = False
                selected_autopark_slot = None
                status = "manual override: slot selection cancelled"
                print("[auto-park] slot selection cancelled by manual override", flush=True)
            if manual_override and (
                bool(hope_live.get("active", False))
                or path_follower.active
                or path_follower.completed
                or path_follower.aborted
            ):
                finish_benchmark("cancelled: manual override")
                clear_hope_live("manual override")
                path_follower.clear("manual override")
                status = "manual override: auto parking released"
                print("[auto-park] manual override", flush=True)

            if pending_autopark or selecting_autopark_slot:
                control = carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0, hand_brake=False)
            elif bool(hope_live.get("active", False)) and not path_follower.active:
                # A short SAC horizon or the current RS suffix may finish just
                # before the next 0.5 s sensor decision. Hold position instead
                # of dropping back to manual control.
                control = carla.VehicleControl(
                    throttle=0.0,
                    brake=1.0,
                    steer=0.0,
                    reverse=bool(control.reverse),
                    hand_brake=False,
                )
            elif path_follower.active or path_follower.completed or path_follower.aborted:
                velocity = vehicle.get_velocity()
                follower_speed = 3.6 * math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)
                follower_transform = vehicle.get_transform()
                command = path_follower.update(follower_transform, follower_speed, dt=1.0 / float(args.fps))
                active_quality = (
                    (latest_hybrid_plan or {}).get("path_quality") or {}
                )
                pathological_topology = bool(
                    int(active_quality.get("gear_switches", 0)) >= 3
                    and float(
                        active_quality.get(
                            "max_same_gear_steer_jump_deg",
                            0.0,
                        )
                    )
                    > 100.0
                )
                active_steer_utilization = (
                    ((latest_hybrid_plan or {}).get("collision_policy") or {}).get(
                        "tracking_steer_utilization"
                    )
                )
                active_plan_has_steering_reserve = bool(
                    active_steer_utilization is not None
                    and float(active_steer_utilization) <= 0.92
                )
                nominal_multi_cusp_topology = bool(
                    int(active_quality.get("gear_switches", 0)) >= 3
                    and not active_plan_has_steering_reserve
                )
                replan_risk_topology = bool(
                    pathological_topology or nominal_multi_cusp_topology
                )
                proactive_replan = bool(
                    (
                        nominal_multi_cusp_topology
                        and int(active_quality.get("gear_switches", 0)) >= 4
                        and path_follower.segment_index >= 1
                    )
                    or (
                        pathological_topology
                        and path_follower.segment_index >= 2
                    )
                )
                proactive_replan = bool(
                    proactive_replan
                    and online_replan_count == 0
                )
                current_path_error = (
                    float(command["path_error_m"])
                    if command.get("path_error_m") is not None
                    else None
                )
                emergency_replan_threshold_m = (
                    max(
                        0.85,
                        float(args.online_replan_emergency_path_error_m),
                    )
                    if active_plan_has_steering_reserve
                    else max(
                        (
                            0.80
                            if online_replan_count > 0
                            else float(
                                args.online_replan_emergency_path_error_m
                            )
                        ),
                        float(args.online_replan_emergency_path_error_m),
                    )
                )
                risk_replan_threshold_m = max(
                    (
                        0.80
                        if online_replan_count > 0
                        else float(args.online_replan_path_error_m)
                    ),
                    float(args.online_replan_path_error_m),
                )
                emergency_deviation_replan = bool(
                    current_path_error is not None
                    and current_path_error
                    >= emergency_replan_threshold_m
                )
                eligible_for_replan = bool(
                    not bool(hope_live.get("active", False))
                    and
                    active_autopark_prediction is not None
                    and autopark_path_origin_pose is not None
                    and path_follower.active
                    and not path_follower.aborted
                    and current_path_error is not None
                    and (
                        emergency_deviation_replan
                        or (
                            replan_risk_topology
                            and path_follower.segment_index
                            < len(path_follower.segments) - 1
                            and (
                                proactive_replan
                                or current_path_error
                                >= risk_replan_threshold_m
                            )
                        )
                    )
                    and online_replan_count
                    < int(args.max_online_replans)
                    and int(latest_dynamic_info.get("risk_count", 0)) == 0
                )
                online_replan_error_frames = (
                    online_replan_error_frames + 1
                    if eligible_for_replan
                    else 0
                )
                if online_replan_error_frames >= int(
                    args.online_replan_stable_frames
                ):
                    previous_direction = int(
                        path_follower.segments[
                            path_follower.segment_index
                        ]["direction"]
                    )
                    vehicle.apply_control(
                        carla.VehicleControl(
                            throttle=0.0,
                            brake=1.0,
                            hand_brake=False,
                        )
                    )
                    for _stop_tick in range(max(2, int(args.fps))):
                        world.tick()
                        if vehicle_speed_kmh(vehicle) <= 0.35:
                            break
                    replan_transform = vehicle.get_transform()
                    actor_pose = path_follower.actor_pose_in_bev0(
                        replan_transform
                    )
                    rear_axle_x = float(
                        vehicle_specs.get("rear_axle_x", -1.386417)
                    )
                    rear_axle_y = float(
                        vehicle_specs.get("rear_axle_y", 0.000002)
                    )
                    actor_c = math.cos(float(actor_pose[2]))
                    actor_s = math.sin(float(actor_pose[2]))
                    replan_start = (
                        float(actor_pose[0])
                        + actor_c * rear_axle_x
                        - actor_s * rear_axle_y,
                        float(actor_pose[1])
                        + actor_s * rear_axle_x
                        + actor_c * rear_axle_y,
                        float(actor_pose[2]),
                    )
                    recovery_candidates = []
                    direction_summaries = []
                    replan_directions = (
                        previous_direction,
                        -previous_direction,
                    )
                    # This option is a total latency budget, not a separate
                    # budget for each direction.  The previous implementation
                    # could block the synchronous CARLA loop for twice the
                    # configured time while the vehicle sat motionless.
                    replan_total_budget_s = max(
                        0.10,
                        float(args.online_replan_time_ms) / 1000.0,
                    )
                    replan_direction_budget_s = max(
                        0.05,
                        replan_total_budget_s
                        / float(len(replan_directions)),
                    )
                    for replan_direction in replan_directions:
                        direction_started = time.perf_counter()
                        candidate_plan = plan_live_selected_planner(
                            conn,
                            active_autopark_prediction,
                            vehicle_specs=vehicle_specs,
                            bev_cfg=BEV_CFG,
                            max_time_s=replan_direction_budget_s,
                            start_direction=replan_direction,
                            target_slot=(
                                (latest_hybrid_plan or {}).get(
                                    "target_slot"
                                )
                            ),
                            forward_speed_kmh=float(
                                args.auto_forward_speed_kmh
                            ),
                            reverse_speed_kmh=float(
                                args.auto_reverse_speed_kmh
                            ),
                            terminal_speed_kmh=float(
                                args.auto_terminal_speed_kmh
                            ),
                            initial_speed_kmh=0.0,
                            parking_boundary_polygon_xy=(
                                active_parking_boundary_polygon_xy
                            ),
                            start_pose=replan_start,
                            force_topology_first=True,
                            compare_opposite_start=False,
                            goal_yaw_override_deg=(
                                (latest_hybrid_plan or {}).get(
                                    "goal_yaw_deg"
                                )
                            ),
                            planner_algorithm=(
                                active_planner_algorithm
                            ),
                            stochastic_candidates=int(
                                planner_stochastic_candidates(
                                    args, active_planner_algorithm
                                )
                            ),
                        )
                        direction_summaries.append(
                            {
                                "direction": int(replan_direction),
                                "trackable": bool(
                                    candidate_plan.get("trackable")
                                ),
                                "elapsed_s": float(
                                    time.perf_counter()
                                    - direction_started
                                ),
                                "path_length_m": candidate_plan.get(
                                    "path_length_m"
                                ),
                            }
                        )
                        if candidate_plan.get("trackable"):
                            recovery_candidates.append(candidate_plan)
                    online_replan_count += 1
                    online_replan_error_frames = 0
                    if recovery_candidates:
                        recovery_plan = min(
                            recovery_candidates,
                            key=lambda item: recovery_candidate_rank(
                                item,
                                previous_direction,
                            ),
                        )
                        recovery_plan["collision_policy"] = dict(
                            recovery_plan.get("collision_policy") or {}
                        )
                        recovery_plan["collision_policy"][
                            "online_recovery"
                        ] = True
                        recovery_plan["collision_policy"][
                            "time_critical_route"
                        ] = bool(replan_risk_topology)
                        latest_hybrid_plan = recovery_plan
                        path_follower.start(
                            recovery_plan,
                            replan_transform,
                            path_origin_pose=autopark_path_origin_pose,
                        )
                        follower_transform = replan_transform
                        follower_speed = vehicle_speed_kmh(vehicle)
                        command = path_follower.update(
                            follower_transform,
                            follower_speed,
                            dt=1.0 / float(args.fps),
                        )
                        print(
                            "[auto-park] ONLINE REPLAN {} accepted {}".format(
                                online_replan_count,
                                direction_summaries,
                            ),
                            flush=True,
                        )
                    else:
                        print(
                            "[auto-park] ONLINE REPLAN {} unavailable {}".format(
                                online_replan_count,
                                direction_summaries,
                            ),
                            flush=True,
                        )
                if benchmark_finish_request is None:
                    if path_follower.completed:
                        if bool(hope_live.get("active", False)):
                            clear_hope_live(path_follower.message)
                        benchmark_finish_request = (
                            path_follower.message,
                            True,
                            False,
                        )
                    elif path_follower.aborted and not bool(
                        hope_live.get("active", False)
                    ):
                        benchmark_finish_request = (
                            path_follower.message,
                            False,
                            False,
                        )
                if dynamic_avoidance_enabled and path_follower.active:
                    last_semantic_corrections = latest_dynamic_state.get(
                        "semantic_corrections",
                        {},
                    )
                    latest_dynamic_state = dynamic_tracker.snapshot(
                        (
                            float(follower_transform.location.x),
                            float(follower_transform.location.y),
                            math.radians(float(follower_transform.rotation.yaw)),
                        )
                    )
                    latest_dynamic_state["semantic_corrections"] = (
                        last_semantic_corrections
                    )
                    dynamic_q_info = {}
                    q_observation, _ = build_policy_observation(
                        latest_dynamic_state,
                        command,
                        follower_speed,
                    )
                    dynamic_action, dynamic_q_info = (
                        dynamic_q_policy.predict(q_observation)
                    )
                    command, latest_dynamic_info = dynamic_controller.apply(
                        command,
                        latest_dynamic_state,
                        follower_speed,
                        policy_action=dynamic_action,
                    )
                    if dynamic_q_info:
                        latest_dynamic_info["q_state"] = int(
                            dynamic_q_info.get("state_index", -1)
                        )
                        latest_dynamic_info["q_action"] = str(
                            dynamic_q_info.get("action_name", "")
                        )
                        latest_dynamic_info["q_action_index"] = int(
                            dynamic_q_info.get("action_index", -1)
                        )
                        latest_dynamic_info["q_value"] = float(
                            dynamic_q_info.get("q_value", 0.0)
                        )
                else:
                    latest_dynamic_info = {
                        "policy": "disabled" if not dynamic_avoidance_enabled else "idle",
                        "speed_scale": 1.0,
                        "steer_residual": 0.0,
                        "q_stop_gate": False,
                        "policy_fail_closed": False,
                        "track_count": len(latest_dynamic_state.get("tracks") or []),
                        "risk_count": 0,
                        "min_ttc_s": float("inf"),
                        "nearest_clearance_m": float("inf"),
                    }
                control = carla.VehicleControl(
                    throttle=float(command["throttle"]),
                    brake=float(command["brake"]),
                    steer=float(command["steer"]),
                    reverse=bool(command["reverse"]),
                    hand_brake=bool(command.get("hand_brake", False)),
                    manual_gear_shift=False,
                )
                status = str(command.get("status", path_follower.message))
                control_log_writer.writerow(
                    {
                        "wall_time": "{:.6f}".format(time.time()),
                        "frame": int(world.get_snapshot().frame),
                        "ego_x": "{:.6f}".format(float(follower_transform.location.x)),
                        "ego_y": "{:.6f}".format(float(follower_transform.location.y)),
                        "ego_yaw_deg": "{:.6f}".format(float(follower_transform.rotation.yaw)),
                        "speed_kmh": "{:.6f}".format(float(follower_speed)),
                        "phase": command.get("phase", "STOP"),
                        "path_error_m": command.get("path_error_m", ""),
                        "heading_error_deg": command.get("heading_error_deg", ""),
                        "final_yaw_error_deg": command.get("final_yaw_error_deg", ""),
                        "nearest_index": command.get("nearest_index", ""),
                        "target_index": command.get("target_index", ""),
                        "lookahead_m": command.get("lookahead_m", ""),
                        "trajectory_speed_kmh": command.get("trajectory_speed_kmh", ""),
                        "planned_speed_kmh": command.get("planned_speed_kmh", ""),
                        "desired_bicycle_steer_deg": command.get("desired_bicycle_steer_deg", ""),
                        "limited_bicycle_steer_deg": command.get("limited_bicycle_steer_deg", ""),
                        "hope_rs_speed_cap_kmh": command.get("hope_rs_speed_cap_kmh", ""),
                        "remaining_distance_m": command.get("remaining_distance_m", ""),
                        "segment_end_distance_m": command.get("segment_end_distance_m", ""),
                        "segment_end_along_m": command.get("segment_end_along_m", ""),
                        "final_along_m": command.get("final_along_m", ""),
                        "cusp_overshot": command.get("cusp_overshot", ""),
                        "steer_rate_limited": command.get("steer_rate_limited", ""),
                        "reacquired": command.get("reacquired", ""),
                        "carla_steer": "{:.6f}".format(float(command["steer"])),
                        "throttle": "{:.6f}".format(float(command["throttle"])),
                        "brake": "{:.6f}".format(float(command["brake"])),
                        "reverse": bool(command["reverse"]),
                        "dynamic_policy": latest_dynamic_info.get("policy", ""),
                        "dynamic_tracks": latest_dynamic_info.get("track_count", 0),
                        "dynamic_risks": latest_dynamic_info.get("risk_count", 0),
                        "dynamic_min_ttc_s": (
                            ""
                            if not math.isfinite(float(latest_dynamic_info.get("min_ttc_s", float("inf"))))
                            else "{:.6f}".format(float(latest_dynamic_info.get("min_ttc_s")))
                        ),
                        "dynamic_clearance_m": (
                            ""
                            if not math.isfinite(float(latest_dynamic_info.get("nearest_clearance_m", float("inf"))))
                            else "{:.6f}".format(float(latest_dynamic_info.get("nearest_clearance_m")))
                        ),
                        "dynamic_speed_scale": "{:.6f}".format(
                            float(latest_dynamic_info.get("speed_scale", 1.0))
                        ),
                        "dynamic_steer_residual": "{:.6f}".format(
                            float(latest_dynamic_info.get("steer_residual", 0.0))
                        ),
                        "dynamic_q_stop_gate": bool(
                            latest_dynamic_info.get("q_stop_gate", False)
                        ),
                        "dynamic_q_fail_closed": bool(
                            latest_dynamic_info.get("policy_fail_closed", False)
                        ),
                        "dynamic_pedestrian_tag_corrections": int(
                            (
                                latest_dynamic_state.get(
                                    "semantic_corrections",
                                    {},
                                )
                                or {}
                            ).get("pedestrian", 0)
                        ),
                        "dynamic_policy_error": latest_dynamic_info.get(
                            "policy_error",
                            "",
                        ),
                        "dynamic_q_state": latest_dynamic_info.get(
                            "q_state",
                            "",
                        ),
                        "dynamic_q_action": latest_dynamic_info.get(
                            "q_action",
                            "",
                        ),
                        "dynamic_q_value": latest_dynamic_info.get(
                            "q_value",
                            "",
                        ),
                    }
                )
                control_log_count += 1
                if control_log_count % max(1, int(args.fps)) == 0:
                    control_log_file.flush()
            else:
                control = manual_control(vehicle, control, keys)
                control = apply_speed_guard(vehicle, control)
            vehicle.apply_control(control)
            if topdown_camera is not None:
                pdc.update_topdown_camera(topdown_camera, vehicle)

            tick_frame = world.tick()
            if bool(hope_live.get("active", False)):
                _record_hope_live_actor_pose(
                    hope_live,
                    vehicle.get_transform(),
                    max_states=20,
                )
            wait_for_camera_frame(tick_frame, avm_buffers, timeout_s=1.5)
            latest_lidar_sample = None
            latest_lidar_sample_synced = False
            if lidar_sensor is not None and semantic_lidar_enabled:
                latest_lidar_sample, latest_lidar_sample_synced = (
                    wait_for_lidar_sample(
                        tick_frame,
                        lidar_buffer,
                        timeout_s=float(
                            pdc.LIDAR_CONFIG.get("simulation", {}).get(
                                "sensor_wait_timeout_s",
                                1.0,
                            )
                        ),
                    )
                )
                if (
                    dynamic_avoidance_enabled
                    and latest_lidar_sample is not None
                    and latest_lidar_sample_synced
                ):
                    lidar_points_ego = pdc.lidar_points_to_ego(
                        latest_lidar_sample.get("points"),
                        lidar_transform,
                    )
                    if int(tick_frame) - int(dynamic_actor_ids_last_frame) >= max(
                        1, int(args.fps) // 2
                    ):
                        (
                            _ignored_vehicle_actor_ids,
                            dynamic_pedestrian_actor_ids,
                        ) = semantic_lidar_actor_id_sets(
                            world,
                            ego_vehicle=vehicle,
                            known_vehicles=parked_vehicles + stationary_vehicles,
                            known_pedestrians=stationary_pedestrians,
                        )
                        dynamic_actor_ids_last_frame = int(tick_frame)
                    dynamic_pedestrian_actor_ids.update(
                        int(actor.id)
                        for actor in stationary_pedestrians
                        if getattr(actor, "is_alive", False)
                    )
                    corrected_dynamic_tags, semantic_corrections = (
                        correct_semantic_tags_for_actor_ids(
                            latest_lidar_sample.get("semantic_tags"),
                            latest_lidar_sample.get("object_indices"),
                            vehicle_actor_ids=None,
                            pedestrian_actor_ids=dynamic_pedestrian_actor_ids,
                        )
                    )
                    lidar_ego_transform = vehicle.get_transform()
                    latest_dynamic_state = dynamic_tracker.update(
                        lidar_points_ego,
                        corrected_dynamic_tags,
                        latest_lidar_sample.get("object_indices"),
                        (
                            float(lidar_ego_transform.location.x),
                            float(lidar_ego_transform.location.y),
                            math.radians(float(lidar_ego_transform.rotation.yaw)),
                        ),
                        timestamp=latest_lidar_sample.get("timestamp"),
                        frame=latest_lidar_sample.get("carla_frame", tick_frame),
                    )
                    latest_dynamic_state["semantic_corrections"] = (
                        semantic_corrections
                    )
                    latest_dynamic_info["track_count"] = len(
                        latest_dynamic_state.get("tracks") or []
                    )
                    dynamic_tracks = latest_dynamic_state.get("tracks") or []
                    pedestrian_tracks = [
                        track
                        for track in dynamic_tracks
                        if track.get("class_name") == "pedestrian"
                    ]
                    dynamic_log_writer.writerow(
                        {
                            "wall_time": "{:.6f}".format(time.time()),
                            "frame": int(tick_frame),
                            "lidar_timestamp": latest_lidar_sample.get(
                                "timestamp",
                                "",
                            ),
                            "point_count": latest_lidar_sample.get(
                                "point_count",
                                0,
                            ),
                            "track_count": len(dynamic_tracks),
                            "pedestrian_count": len(pedestrian_tracks),
                            "vehicle_count": sum(
                                1
                                for track in dynamic_tracks
                                if track.get("class_name") == "vehicle"
                            ),
                            "pedestrian_tag_corrections": semantic_corrections.get(
                                "pedestrian",
                                0,
                            ),
                            "vehicle_tag_corrections": semantic_corrections.get(
                                "vehicle",
                                0,
                            ),
                            "pedestrian_tracks_json": json.dumps(
                                pedestrian_tracks,
                                separators=(",", ":"),
                            ),
                        }
                    )
                    dynamic_log_count += 1
                    if dynamic_log_count % max(1, int(args.fps)) == 0:
                        dynamic_log_file.flush()
            if benchmark_recorder.active is not None:
                collision_begin = int(
                    benchmark_recorder.active.get(
                        "collision_event_index",
                        0,
                    )
                )
                if len(collision_buffer.get("events") or []) > collision_begin:
                    clear_hope_live("collision detected")
                    path_follower.cancel(
                        "AUTO ABORT: collision detected by benchmark sensor"
                    )
                    vehicle.apply_control(
                        carla.VehicleControl(
                            throttle=0.0,
                            brake=1.0,
                            hand_brake=True,
                        )
                    )
                    benchmark_finish_request = (
                        path_follower.message,
                        False,
                        False,
                    )
            if benchmark_finish_request is not None:
                finish_benchmark(
                    benchmark_finish_request[0],
                    completed=benchmark_finish_request[1],
                    timed_out=benchmark_finish_request[2],
                )
            sensors_ready = all(avm_buffers[name][0] is not None for name in CAMERAS)
            if sensors_ready:
                infer_counter += 1
                hope_vehicle_stopped = bool(vehicle_speed_kmh(vehicle) <= 0.35)
                hope_live_due = bool(
                    active_planner_algorithm == PLANNER_HOPE_SAC
                    and _hope_live_decision_due(
                        hope_live,
                        int(tick_frame),
                        path_active=bool(path_follower.active),
                        vehicle_stopped=hope_vehicle_stopped,
                    )
                )
                # Baseline 18:54 behaviour: a latched RS suffix owns control
                # until the follower completes it; there is no mid-route CVT
                # safety refresh or policy replacement.
                hope_rs_safety_due = False
                should_infer = (
                    bool(pending_snapshot)
                    or hope_live_due
                    or hope_rs_safety_due
                    or (
                    bool(args.continuous_inference)
                    and not selecting_autopark_slot
                    and not path_follower.active
                    and infer_counter % max(1, int(args.infer_every)) == 0
                    )
                )
                if should_infer:
                    autopark_this_inference = bool(pending_autopark)
                    hope_decision_this_inference = bool(hope_live_due)
                    hope_rs_safety_this_inference = bool(hope_rs_safety_due)
                    lidar_layer = None
                    lidar_sample = None
                    lidar_sample_synced = False
                    try:
                        if lidar_sensor is not None and semantic_lidar_enabled:
                            lidar_sample = latest_lidar_sample
                            lidar_sample_synced = latest_lidar_sample_synced
                            (
                                lidar_vehicle_ids,
                                lidar_pedestrian_ids,
                            ) = semantic_lidar_actor_id_sets(
                                world,
                                ego_vehicle=vehicle,
                                known_vehicles=parked_vehicles,
                                known_pedestrians=stationary_pedestrians,
                            )
                            lidar_layer = lidar_layer_for_sample(
                                lidar_sample,
                                lidar_transform,
                                args,
                                vehicle_object_ids=lidar_vehicle_ids,
                                pedestrian_object_ids=lidar_pedestrian_ids,
                                environment_vehicle_boxes_ego=(
                                    environment_vehicle_boxes_in_ego(
                                        environment_vehicle_objects,
                                        vehicle.get_transform(),
                                    )
                                ),
                            )
                        conn.send(
                            {
                                "cmd": "predict",
                                "frame": int(tick_frame),
                                "images_bgr": stack_camera_frames(avm_buffers),
                                "make_visualization": bool(pending_snapshot),
                                "lidar_static_mask": (
                                    lidar_layer["occupancy"].tolist()
                                    if (
                                        bool(pending_snapshot)
                                        and lidar_layer is not None
                                    )
                                    else None
                                ),
                                "lidar_object_category_labels": (
                                    lidar_layer["all_objects"][
                                        "category_labels"
                                    ].tolist()
                                    if (
                                        bool(pending_snapshot)
                                        and lidar_layer is not None
                                    )
                                    else None
                                ),
                            }
                        )
                        reply = conn.recv()
                        if not reply.get("ok"):
                            status = "worker error: {}".format(reply.get("error"))
                            if autopark_this_inference:
                                selecting_autopark_slot = False
                                path_follower.cancel("AUTO ABORT: {}".format(status))
                            if hope_decision_this_inference:
                                clear_hope_live(status)
                                path_follower.cancel(
                                    "AUTO ABORT HOPE live: {}".format(status)
                                )
                                finish_benchmark(path_follower.message)
                            if hope_rs_safety_this_inference:
                                control, status = stop_unsafe_hope_rs(
                                    "fresh CVT worker failed: {}".format(
                                        reply.get("error", "unknown")
                                    ),
                                    tick_frame,
                                )
                            print("[worker-error]\n{}".format(reply.get("traceback", reply)), flush=True)
                        else:
                            latest_prediction = reply
                            prediction_origin_transform = vehicle.get_transform()
                            latest_prediction_origin_pose = (
                                float(prediction_origin_transform.location.x),
                                float(prediction_origin_transform.location.y),
                                math.radians(
                                    float(prediction_origin_transform.rotation.yaw)
                                ),
                            )
                            lidar_summary = {}
                            lidar_object_summary = {}
                            if lidar_layer is not None:
                                lidar_summary = (
                                    attach_static_layer_to_prediction(
                                        latest_prediction,
                                        lidar_layer,
                                        pdc.LIDAR_CONFIG,
                                        slot_min_cells=int(
                                            args.lidar_static_slot_min_cells
                                        ),
                                    )
                                )
                                lidar_object_summary = (
                                    attach_object_layer_to_prediction(
                                        latest_prediction,
                                        lidar_layer["all_objects"],
                                        pdc.LIDAR_CONFIG,
                                        slot_min_cells=int(
                                            args.lidar_static_slot_min_cells
                                        ),
                                    )
                                )
                            latest_latency = float(reply.get("latency_ms", 0.0))
                            latest_hybrid_plan = None
                            raw = reply.get("raw_detections") or []
                            raw_parking = sum(1 for item in raw if item.get("class") == "parking")
                            raw_vehicle = sum(1 for item in raw if item.get("class") == "vehicle")
                            status = "snapshot latency={:.1f}ms raw parking={} vehicle={}".format(
                                latest_latency,
                                raw_parking,
                                raw_vehicle,
                            )
                            if lidar_layer is not None:
                                category_points = (
                                    lidar_object_summary.get(
                                        "category_point_counts",
                                        {},
                                    )
                                )
                                status += (
                                    " LiDAR pedestrian-only P={} synced={}"
                                ).format(
                                    int(category_points.get("pedestrian", 0)),
                                    bool(lidar_sample_synced),
                                )
                            elif lidar_enabled:
                                status += " LiDAR=unavailable"
                            else:
                                status += " LiDAR=OFF"
                            if hope_rs_safety_this_inference:
                                safety_transform = vehicle.get_transform()
                                current_target, _current_goal_yaw_deg = (
                                    _hope_live_target_in_current_ego(
                                        hope_live,
                                        safety_transform,
                                    )
                                )
                                current_plan = path_follower.plan_in_current_ego(
                                    safety_transform
                                )
                                current_states = list(
                                    (current_plan or {}).get("states") or []
                                )
                                remaining_begin = max(
                                    0,
                                    min(
                                        int(path_follower.progress_index),
                                        max(0, len(current_states) - 1),
                                    ),
                                )
                                remaining_states = current_states[remaining_begin:]
                                rs_safety = validate_live_hope_rs_path(
                                    latest_prediction,
                                    current_target,
                                    vehicle_specs,
                                    BEV_CFG,
                                    remaining_states,
                                )
                                hope_live["last_cvt_frame"] = int(tick_frame)
                                hope_live["rs_safety_refresh_count"] = int(
                                    hope_live.get("rs_safety_refresh_count", 0)
                                ) + 1
                                hope_live["last_rs_safety"] = dict(rs_safety)
                                selected_autopark_slot = current_target
                                active_autopark_prediction = latest_prediction
                                if rs_safety.get("safe"):
                                    hope_live["next_decision_frame"] = (
                                        int(tick_frame)
                                        + int(hope_live.get("interval_frames", 10))
                                    )
                                    status = (
                                        "HOPE RS SAFE refresh={} frame={} "
                                        "remaining={:.2f}m clearance={:.2f}m"
                                    ).format(
                                        int(
                                            hope_live.get(
                                                "rs_safety_refresh_count", 0
                                            )
                                        ),
                                        int(tick_frame),
                                        float(
                                            rs_safety.get(
                                                "checked_path_length_m", 0.0
                                            )
                                        ),
                                        float(
                                            rs_safety.get(
                                                "minimum_clearance_m", 0.0
                                            )
                                        ),
                                    )
                                    print(
                                        "[HOPE-RS-safety] {}".format(status),
                                        flush=True,
                                    )
                                else:
                                    control, status = stop_unsafe_hope_rs(
                                        "{} collision_index={}".format(
                                            rs_safety.get(
                                                "message",
                                                "remaining path invalid",
                                            ),
                                            rs_safety.get(
                                                "first_collision_index"
                                            ),
                                        ),
                                        tick_frame,
                                    )
                            if hope_decision_this_inference:
                                decision_transform = vehicle.get_transform()
                                current_target, current_goal_yaw_deg = (
                                    _hope_live_target_in_current_ego(
                                        hope_live,
                                        decision_transform,
                                    )
                                )
                                hope_render_context = (
                                    _hope_live_render_context_in_current_ego(
                                        hope_live,
                                        decision_transform,
                                    )
                                )
                                decision_index = int(
                                    hope_live.get("decision_index", 1)
                                )
                                latest_hybrid_plan = plan_live_selected_planner(
                                    conn,
                                    latest_prediction,
                                    vehicle_specs=vehicle_specs,
                                    bev_cfg=BEV_CFG,
                                    target_slot=current_target,
                                    forward_speed_kmh=float(
                                        args.auto_forward_speed_kmh
                                    ),
                                    reverse_speed_kmh=float(
                                        args.auto_reverse_speed_kmh
                                    ),
                                    initial_speed_kmh=vehicle_speed_kmh(
                                        vehicle
                                    ),
                                    planner_algorithm=PLANNER_HOPE_SAC,
                                    hope_live_decision=True,
                                    hope_decision_index=decision_index,
                                    hope_deterministic=bool(
                                        args.hope_live_deterministic
                                    ),
                                    goal_yaw_override_deg=(
                                        current_goal_yaw_deg
                                    ),
                                    hope_render_start_rear_pose=(
                                        hope_render_context[
                                            "render_start_rear_pose"
                                        ]
                                    ),
                                    hope_trajectory_history=(
                                        hope_render_context[
                                            "trajectory_history"
                                        ]
                                    ),
                                )
                                benchmark_recorder.update_from_plan(
                                    latest_hybrid_plan,
                                    plan_origin_transform=decision_transform,
                                )
                                hope_live["last_cvt_frame"] = int(tick_frame)
                                hope_live["decision_index"] = decision_index + 1
                                hope_live["next_decision_frame"] = (
                                    int(tick_frame)
                                    + int(hope_live.get("interval_frames", 10))
                                )
                                selected_autopark_slot = current_target
                                active_autopark_prediction = latest_prediction
                                if latest_hybrid_plan.get("arrived"):
                                    completion_message = (
                                        "AUTO PARK COMPLETE: HOPE live target "
                                        "confirmed by fresh CVT"
                                    )
                                    clear_hope_live(completion_message)
                                    path_follower.clear(completion_message)
                                    path_follower.completed = True
                                    vehicle.apply_control(
                                        carla.VehicleControl(
                                            throttle=0.0,
                                            brake=1.0,
                                            hand_brake=True,
                                        )
                                    )
                                    status = completion_message
                                    finish_benchmark(
                                        completion_message,
                                        completed=True,
                                    )
                                    print(
                                        "[HOPE-live] {}".format(status),
                                        flush=True,
                                    )
                                elif latest_hybrid_plan.get("trackable"):
                                    hope_live["consecutive_failures"] = 0
                                    rs_latched = _accept_hope_live_plan(
                                        hope_live,
                                        latest_hybrid_plan,
                                        int(tick_frame),
                                    )
                                    path_follower.start(
                                        latest_hybrid_plan,
                                        decision_transform,
                                    )
                                    status = (
                                        "HOPE LIVE decision={} frame={} mode={} "
                                        "cvt={:.1f}ms policy={:.1f}ms "
                                        "rs_latched={}"
                                    ).format(
                                        decision_index,
                                        int(tick_frame),
                                        str(
                                            latest_hybrid_plan.get(
                                                "live_mode", "-"
                                            )
                                        ),
                                        float(latest_latency),
                                        float(
                                            latest_hybrid_plan.get(
                                                "worker_latency_ms", 0.0
                                            )
                                        ),
                                        bool(rs_latched),
                                    )
                                    print(
                                        "[HOPE-live] {}".format(status),
                                        flush=True,
                                    )
                                else:
                                    failures = int(
                                        hope_live.get(
                                            "consecutive_failures", 0
                                        )
                                    ) + 1
                                    hope_live["consecutive_failures"] = failures
                                    path_follower.clear(
                                        "HOPE live unsafe decision; holding"
                                    )
                                    status = (
                                        "HOPE LIVE HOLD {}/{}: {}"
                                    ).format(
                                        failures,
                                        int(
                                            args.hope_live_max_consecutive_failures
                                        ),
                                        latest_hybrid_plan.get(
                                            "message", "no safe action"
                                        ),
                                    )
                                    print(
                                        "[HOPE-live] {}".format(status),
                                        flush=True,
                                    )
                                    if failures >= max(
                                        1,
                                        int(
                                            args.hope_live_max_consecutive_failures
                                        ),
                                    ):
                                        clear_hope_live(status)
                                        path_follower.cancel(
                                            "AUTO ABORT HOPE live after {} unsafe decisions: {}".format(
                                                failures,
                                                latest_hybrid_plan.get(
                                                    "message", "no safe action"
                                                ),
                                            )
                                        )
                                        status = path_follower.message
                                        finish_benchmark(status)
                            if (
                                not args.no_hybrid_path
                                and not autopark_this_inference
                                and not hope_decision_this_inference
                                and not hope_rs_safety_this_inference
                            ):
                                try:
                                    latest_hybrid_plan = plan_live_selected_planner(
                                        conn,
                                        latest_prediction,
                                        vehicle_specs=vehicle_specs,
                                        bev_cfg=BEV_CFG,
                                        max_time_s=max(0.01, float(args.hybrid_path_time_ms) / 1000.0),
                                        start_direction=-1 if bool(control.reverse) else 1,
                                        forward_speed_kmh=float(args.auto_forward_speed_kmh),
                                        reverse_speed_kmh=float(args.auto_reverse_speed_kmh),
                                        terminal_speed_kmh=float(args.auto_terminal_speed_kmh),
                                        initial_speed_kmh=vehicle_speed_kmh(vehicle),
                                        parking_boundary_polygon_xy=pdc.world_xy_to_ego_xyz(
                                            pdc.parking_lot_polygon_world(),
                                            vehicle.get_transform(),
                                            z=0.0,
                                        )[:, :2].tolist(),
                                        planner_algorithm=(
                                            active_planner_algorithm
                                        ),
                                        stochastic_candidates=int(
                                            planner_stochastic_candidates(
                                                args, active_planner_algorithm
                                            )
                                        ),
                                    )
                                    astar_mode = "track" if latest_hybrid_plan.get("trackable") else "preview"
                                    status += " PLAN[{}]={} {}".format(
                                        planner_display_name(
                                            active_planner_algorithm
                                        ),
                                        astar_mode,
                                        str(latest_hybrid_plan.get("message", "-"))[:20],
                                    )
                                except Exception as exc:
                                    latest_hybrid_plan = {
                                        "ok": False,
                                        "trackable": False,
                                        "message": "planner error: {}".format(exc),
                                        "path_xy": [],
                                    }
                                    status += " A*=error"
                                    print("[planner-error] {}".format(exc), flush=True)
                            if autopark_this_inference:
                                if args.no_hybrid_path:
                                    selecting_autopark_slot = False
                                    path_follower.cancel("AUTO ABORT: --no-hybrid-path disables R auto parking")
                                    status = path_follower.message
                                elif reply.get("free_slots"):
                                    path_follower.clear("waiting for slot click")
                                    selecting_autopark_slot = True
                                    selected_autopark_slot = None
                                    status = "CVT ready: CLICK A GREEN FREE SLOT in the BEV panel"
                                    print(
                                        "[auto-park] CVT found {} free slots; click one in BEV".format(
                                            len(reply.get("free_slots") or [])
                                        ),
                                        flush=True,
                                    )
                                else:
                                    selecting_autopark_slot = False
                                    path_follower.cancel("AUTO ABORT: CVT found no free parking slot")
                                    status = path_follower.message
                                    print("[auto-park] {}".format(status), flush=True)
                            if pending_snapshot and "snapshot_png" in reply:
                                snapshot_counter += 1
                                snapshot_png = bytes(reply["snapshot_png"])
                                last_snapshot_path = os.path.join(
                                    snapshot_dir,
                                    "snapshot_{:04d}_frame_{}.png".format(snapshot_counter, int(tick_frame)),
                                )
                                with open(last_snapshot_path, "wb") as f:
                                    f.write(snapshot_png)
                                try:
                                    png_array = np.frombuffer(snapshot_png, dtype=np.uint8)
                                    snap_bgr = cv2.imdecode(png_array, cv2.IMREAD_COLOR)
                                    if snap_bgr is not None:
                                        cv2.imshow("CAA Grid CVT Snapshot", snap_bgr)
                                        cv2.waitKey(1)
                                except Exception as exc:
                                    print("[snapshot-window-warning] {}".format(exc), flush=True)
                                print("[snapshot] saved {}".format(last_snapshot_path), flush=True)
                                status += " saved={}".format(os.path.basename(last_snapshot_path))
                            log_writer.writerow(
                                [
                                    time.time(),
                                    tick_frame,
                                    round(latest_latency, 3),
                                    raw_parking,
                                    raw_vehicle,
                                    0,
                                    int((reply.get("seg_positive_pixels") or [0, 0])[0]),
                                    int((reply.get("seg_positive_pixels") or [0, 0])[1]),
                                    (
                                        lidar_summary.get("frame", "")
                                        if lidar_layer is not None
                                        else ""
                                    ),
                                    int(
                                        lidar_summary.get(
                                            "static_point_count",
                                            0,
                                        )
                                    ),
                                    int(
                                        lidar_summary.get(
                                            "static_cell_count",
                                            0,
                                        )
                                    ),
                                    int(
                                        lidar_summary.get(
                                            "blocked_slot_count",
                                            0,
                                        )
                                    ),
                                    int(bool(lidar_enabled)),
                                    int(
                                        lidar_object_summary.get(
                                            "object_point_count",
                                            0,
                                        )
                                    ),
                                    int(
                                        lidar_object_summary.get(
                                            "object_cell_count",
                                            0,
                                        )
                                    ),
                                    int(
                                        (
                                            lidar_object_summary.get(
                                                "category_point_counts",
                                                {},
                                            )
                                            or {}
                                        ).get("vehicle", 0)
                                    ),
                                    int(
                                        (
                                            lidar_object_summary.get(
                                                "category_point_counts",
                                                {},
                                            )
                                            or {}
                                        ).get("pedestrian", 0)
                                    ),
                                    int(
                                        (
                                            lidar_object_summary.get(
                                                "category_point_counts",
                                                {},
                                            )
                                            or {}
                                        ).get("dynamic", 0)
                                    ),
                                    round(vehicle.get_transform().location.x, 3),
                                    round(vehicle.get_transform().location.y, 3),
                                    round(vehicle.get_transform().rotation.yaw, 3),
                                    current_weather_name,
                                    status,
                                ]
                            )
                            log_file.flush()
                    except Exception as exc:
                        status = "worker comm error: {}".format(exc)
                        if autopark_this_inference:
                            selecting_autopark_slot = False
                            path_follower.cancel("AUTO ABORT: {}".format(status))
                        if hope_decision_this_inference:
                            clear_hope_live(status)
                            path_follower.cancel(
                                "AUTO ABORT HOPE live: {}".format(status)
                            )
                            finish_benchmark(path_follower.message)
                        if hope_rs_safety_this_inference:
                            control, status = stop_unsafe_hope_rs(
                                "fresh CVT communication failed: {}".format(exc),
                                tick_frame,
                            )
                        print("[worker-comm-error] {}".format(exc), flush=True)
                    finally:
                        pending_snapshot = False
                        if autopark_this_inference:
                            pending_autopark = False

            screen.fill((20, 22, 24))
            blit_cam(screen, font, avm_buffers["front"][0], 0, 0, cam_w, cam_h, CAM_LABELS["front"])
            blit_cam(screen, font, avm_buffers["rear"][0], cam_w, 0, cam_w, cam_h, CAM_LABELS["rear"])
            blit_cam(screen, font, avm_buffers["left"][0], 0, cam_h, cam_w, cam_h, CAM_LABELS["left"])
            blit_cam(screen, font, avm_buffers["right"][0], cam_w, cam_h, cam_w, cam_h, CAM_LABELS["right"])
            pygame.draw.line(screen, (85, 88, 90), (cam_w, 0), (cam_w, cam_h * 2), 1)
            pygame.draw.line(screen, (85, 88, 90), (0, cam_h), (cam_w * 2, cam_h), 1)

            display_hybrid_plan = latest_hybrid_plan
            display_ego_pose = None
            display_prediction = latest_prediction
            display_selected_slot = selected_autopark_slot
            bev_view_label = None
            if (
                active_planner_algorithm == PLANNER_HOPE_SAC
                and latest_prediction is not None
                and latest_prediction_origin_pose is not None
            ):
                current_display_transform = vehicle.get_transform()
                source_pose_in_current = source_actor_pose_in_current_ego(
                    latest_prediction_origin_pose,
                    current_display_transform,
                )
                display_prediction = prediction_in_current_ego(
                    latest_prediction,
                    latest_prediction_origin_pose,
                    current_display_transform,
                    pdc.LIDAR_CONFIG,
                )
                if selected_autopark_slot is not None:
                    display_selected_slot = transform_ego_geometry_item(
                        selected_autopark_slot,
                        source_pose_in_current,
                    )
                bev_view_label = "HOPE EGO-CENTERED | +X FRONT"
            if path_follower.has_path and (
                path_follower.active or path_follower.completed or path_follower.aborted
            ):
                # Every CVT prediction is a fresh ego-centred rolling BEV.
                # Render the retained path in that same current frame.  The
                # old display mixed a fresh rolling prediction with BEV0 path
                # coordinates and made the CVT look frozen at the first pose.
                display_hybrid_plan = path_follower.plan_in_current_ego(
                    vehicle.get_transform()
                )
            draw_bev_panel(
                screen,
                font,
                bev_rect,
                display_prediction,
                latest_oracle,
                show_oracle,
                hybrid_plan=display_hybrid_plan,
                vehicle_specs=vehicle_specs,
                selecting_slot=selecting_autopark_slot,
                selected_slot=display_selected_slot,
                ego_display_pose=display_ego_pose,
                dynamic_state=latest_dynamic_state,
                dynamic_info=latest_dynamic_info,
                view_label=bev_view_label,
            )

            transform = vehicle.get_transform()
            vel = vehicle.get_velocity()
            speed = 3.6 * math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
            lidar_summary = {}
            if latest_prediction is not None:
                lidar_summary = (
                    latest_prediction.get("lidar_object_summary") or {}
                )
            lidar_category_points = (
                lidar_summary.get("category_point_counts") or {}
            )
            planner_status = "-"
            if display_hybrid_plan is not None:
                astar_mode = "track" if display_hybrid_plan.get("trackable") else "preview"
                planner_status = "{} {} {} rev={:.1f}m Rmin={:.1f}m".format(
                    str(
                        display_hybrid_plan.get(
                            "planner_display_name",
                            planner_display_name(
                                active_planner_algorithm
                            ),
                        )
                    ),
                    astar_mode,
                    str(display_hybrid_plan.get("message", "-")),
                    float(display_hybrid_plan.get("final_reverse_length_m", 0.0)),
                    float(display_hybrid_plan.get("min_turning_radius_m", 0.0)),
                )
            hud_y = view_h + 8
            lidar_hud = (
                "1/2/3/4/5 planner={} | M=CVT4/5 | R=infer -> click GREEN | L=LiDAR {} PEDESTRIAN-ONLY P={} "
                "blocked={} | PLAN={}"
            ).format(
                planner_display_name(active_planner_algorithm),
                "ON" if lidar_enabled else "OFF",
                int(lidar_category_points.get("pedestrian", 0)),
                int(lidar_summary.get("blocked_slot_count", 0)),
                planner_status[:32],
            )
            dynamic_ttc = float(
                latest_dynamic_info.get("min_ttc_s", float("inf"))
            )
            dynamic_clearance = float(
                latest_dynamic_info.get(
                    "nearest_clearance_m",
                    float("inf"),
                )
            )
            dynamic_hud = (
                "DYN={} selected={} applied={} q={} tracks={} risk={} pedfix={} TTC={} clear={} speed={:.0f}% steer_res={:+.3f}{}"
            ).format(
                "ON" if dynamic_avoidance_enabled else "OFF",
                str(dynamic_policy_active),
                str(latest_dynamic_info.get("policy", "-")),
                str(latest_dynamic_info.get("q_action", "-")),
                int(latest_dynamic_info.get("track_count", 0)),
                int(latest_dynamic_info.get("risk_count", 0)),
                int(
                    (
                        latest_dynamic_state.get(
                            "semantic_corrections",
                            {},
                        )
                        or {}
                    ).get("pedestrian", 0)
                ),
                "-" if not math.isfinite(dynamic_ttc) else "{:.1f}s".format(dynamic_ttc),
                "-" if not math.isfinite(dynamic_clearance) else "{:.1f}m".format(dynamic_clearance),
                100.0 * float(latest_dynamic_info.get("speed_scale", 1.0)),
                float(latest_dynamic_info.get("steer_residual", 0.0)),
                " STOP" if latest_dynamic_info.get("q_stop_gate") else "",
            )
            text_lines = [
                (
                    "CAA-GRID-CVT SNAPSHOT | model {} | weather {}".format(
                        current_model_label,
                        current_weather_name,
                    ),
                    (85, 240, 120),
                ),
                (
                    "status={} speed={:.1f}km/h pose=({:.2f},{:.2f},{:.1f})".format(
                        status,
                        speed,
                        transform.location.x,
                        transform.location.y,
                        transform.rotation.yaw,
                    ),
                    (225, 225, 225),
                ),
                (
                    "{} | {}".format(lidar_hud, dynamic_hud),
                    (185, 195, 198),
                ),
            ]
            for idx, (text, color) in enumerate(text_lines):
                screen.blit((big_font if idx == 0 else font).render(text, True, color), (12, hud_y + idx * 24))
            pygame.display.flip()
            if topdown_camera is not None:
                show_topdown_window(
                    topdown_buffer[0],
                    vehicle,
                    control,
                    current_weather_name,
                    topdown_pedestrian_state,
                )

    finally:
        topdown_pedestrian_state["active"] = False
        try:
            finish_benchmark("cancelled: application exit")
        except Exception as exc:
            print(
                "[benchmark-warning] failed to close active episode: {}".format(
                    exc
                ),
                flush=True,
            )
        benchmark_recorder.close()
        try:
            conn.send({"cmd": "close"})
            conn.close()
        except Exception:
            pass
        if worker_proc is not None:
            try:
                worker_proc.terminate()
            except Exception:
                pass
        try:
            vehicle.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
        except Exception:
            pass
        for cam in avm_cameras.values():
            destroy_actor(cam)
        destroy_actor(lidar_sensor)
        destroy_actor(collision_sensor)
        destroy_actor(topdown_camera)
        for pedestrian in stationary_pedestrians:
            destroy_actor(pedestrian)
        for prop in stationary_props:
            destroy_actor(prop)
        for parked in parked_vehicles:
            destroy_actor(parked)
        destroy_actor(vehicle)
        world.apply_settings(original_settings)
        log_file.close()
        control_log_file.close()
        dynamic_log_file.close()
        try:
            cv2.destroyWindow("CAA Grid CVT Snapshot")
        except Exception:
            pass
        try:
            cv2.destroyWindow(pdc.TOPDOWN_WINDOW_NAME)
        except Exception:
            pass
        pygame.quit()
        print("[done] log_dir={}".format(run_dir), flush=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException:
        crash_text = traceback.format_exc()
        try:
            crash_dir = os.path.join(ROOT, "run-logs")
            if not os.path.isdir(crash_dir):
                os.makedirs(crash_dir)
            crash_path = os.path.join(
                crash_dir,
                "caa_grid_cvt_main_fatal_{}.log".format(
                    datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                ),
            )
            with open(crash_path, "w") as crash_file:
                crash_file.write(crash_text)
            print("[fatal] traceback saved to {}".format(crash_path), flush=True)
        except Exception:
            pass
        sys.stderr.write(crash_text)
        sys.stderr.flush()
        raise
