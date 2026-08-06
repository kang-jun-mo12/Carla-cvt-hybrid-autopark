#!/usr/bin/env python
"""Run paper-style parking protocols on the CVT multi-planner system.

Core protocol:

* 16 fixed target slots;
* six fixed initial poses per target (96 episodes per repeat);
* 40 simulated seconds per episode;
* collision, outbound, target/non-target and timeout outcomes;
* E2E Parking v2 target-success thresholds;
* APE, AOE, APT and neural-network AIT reporting.

The default map remains this project's deployment environment, CARLA 0.9.15
Town05. This makes the metric definitions and task layout paper-compatible,
but it is not a direct leaderboard comparison with CARLA 0.9.11 Town04-Opt.

``collection-fixed`` scene mode reproduces the fixed Town05 scene used to
collect the final CVT dataset: CARLA's baked-in parked vehicles remain enabled
and the collector's deterministic 12 parked actors are spawned once.  Only the
weather and ego/target poses change; no seeded scene randomization is used.
"""

from __future__ import print_function

import argparse
import datetime
import json
import math
import os
import random
import sys
import time

import numpy as np

import carla
import parking_data_collector as pdc
import run_caa_grid_cvt_parking_inference as live
from advanced_parking_planners import (
    PLANNER_HYBRID_ASTAR,
    PLANNER_HJBA_STAR,
    PLANNER_LA3T_STAR,
    PLANNER_LI_ITERATIVE_OCP,
    PLANNER_RL_OGM,
)
from carla_hybrid_path_follower import FollowerConfig, HybridPathFollower
from hybrid_astar_bev_planner import vehicle_specs_from_actor
from lidar_static_bev import (
    attach_object_layer_to_prediction,
    attach_static_layer_to_prediction,
)
from live_cvt_hybrid_astar import (
    obstacle_mask_from_prediction,
    plan_live_cvt_prediction,
    recovery_candidate_rank,
    vehicle_config_from_live_specs,
)
from parking_benchmark_metrics import (
    DEFAULT_LATERAL_TOLERANCE_M,
    DEFAULT_LONGITUDINAL_TOLERANCE_M,
    DEFAULT_ORIENTATION_TOLERANCE_DEG,
    DEFAULT_TIMEOUT_S,
    PROTOCOL_NAME,
    append_episode_csv,
    classify_outcome,
    format_markdown_summary,
    pose_errors,
    summarize_rows,
    write_summary_json,
)


ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
CAMERAS = live.CAMERAS
INITIAL_POSES = (
    ("far_left", -7.5),
    ("middle_left", -5.0),
    ("near_left", -2.5),
    ("near_right", 2.5),
    ("middle_right", 5.0),
    ("far_right", 7.5),
)
REVERSE_RANDOM_POSE_COUNT = 6
REVERSE_RANDOM_MIN_CENTER_SEPARATION_M = 0.10
REVERSE_RANDOM_MAX_SLOT_OVERHANG_AREA_M2 = 0.35
REVERSE_RANDOM_BEARING_BINS_DEG = (
    (-30.0, -20.0),
    (-20.0, -10.0),
    (-10.0, -3.0),
    (3.0, 10.0),
    (10.0, 20.0),
    (20.0, 30.0),
)
DEFAULT_TEST_SLOT_IDS = (
    "lot0_front_03",
    "lot0_front_05",
    "lot0_front_06",
    "lot0_back_03",
    "lot0_back_05",
    "lot0_back_06",
    "lot1_front_03",
    "lot1_front_05",
    "lot1_front_06",
    "lot1_back_03",
    "lot1_back_05",
    "lot1_back_06",
    "lot2_front_03",
    "lot2_front_05",
    "lot2_back_03",
    "lot2_back_05",
)
COLLECTION_FIXED_FREE_SLOT_IDS = (
    # The 31 free slots recorded in the final 2026-07-19 collection scene.
    # The other 29 of the 60 Town05 slots were occupied by 12 deterministic
    # spawned actors and 17 baked-in static vehicle objects.
    "lot0_front_04",
    "lot0_back_08",
    "lot0_back_09",
    "lot1_front_02",
    "lot1_front_03",
    "lot1_front_05",
    "lot1_front_06",
    "lot1_front_08",
    "lot1_front_09",
    "lot1_back_00",
    "lot1_back_01",
    "lot1_back_02",
    "lot1_back_03",
    "lot1_back_05",
    "lot1_back_06",
    "lot1_back_07",
    "lot1_back_08",
    "lot2_front_00",
    "lot2_front_01",
    "lot2_front_02",
    "lot2_front_06",
    "lot2_front_07",
    "lot2_front_08",
    "lot2_front_09",
    "lot2_back_00",
    "lot2_back_02",
    "lot2_back_03",
    "lot2_back_04",
    "lot2_back_05",
    "lot2_back_06",
    "lot2_back_07",
)
WEATHER_VALUES = {
    # DDP paper order: cloudiness, sun azimuth, sun altitude, fog, wetness,
    # precipitation, precipitation deposits.
    "Same": (15.0, 0.0, 75.0, 0.0, 0.0, 0.0, 0.0),
    "Mild": (35.0, 20.0, 25.0, 2.0, 20.0, 30.0, 20.0),
    "Large": (45.0, 30.0, 5.0, 3.0, 30.0, 45.0, 30.0),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--town", default="Town05")
    parser.add_argument("--no-load-world", action="store_true")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--checkpoint", default=live.DEFAULT_MODEL5_CHECKPOINT)
    parser.add_argument("--rl-ogm-checkpoint", default="")
    parser.add_argument("--rl-ogm-stochastic-candidates", type=int, default=0)
    parser.add_argument("--worker-mode", choices=("wsl", "windows"), default="windows")
    parser.add_argument("--wsl-distro", default="Ubuntu-24.04")
    parser.add_argument("--wsl-user", default="root")
    parser.add_argument("--worker-python", default="/root/.venvs/carla-cvae/bin/python")
    parser.add_argument(
        "--windows-worker-python",
        default=os.environ.get(
            "CVT_WORKER_PYTHON",
            live.default_windows_worker_python(),
        ),
    )
    parser.add_argument("--worker-host", default="127.0.0.1")
    parser.add_argument("--worker-bind-host", default="")
    parser.add_argument("--worker-port", type=int, default=47673)
    parser.add_argument("--worker-device", default="auto")
    parser.add_argument("--authkey", default="caa-grid-cvt")
    parser.add_argument("--no-auto-start-worker", action="store_true")

    parser.add_argument("--score-threshold", type=float, default=0.18)
    parser.add_argument("--parking-threshold", type=float, default=0.22)
    parser.add_argument("--vehicle-threshold", type=float, default=0.18)
    parser.add_argument("--nms-iou", type=float, default=0.18)
    parser.add_argument("--top-k", type=int, default=48)
    parser.add_argument("--seg-threshold", type=float, default=0.50)
    parser.add_argument("--min-parking-support", type=float, default=0.0)
    parser.add_argument("--min-vehicle-support", type=float, default=0.0)
    parser.add_argument("--occupancy-overlap", type=float, default=0.06)
    parser.add_argument("--no-shape-filter", action="store_true")
    parser.add_argument("--no-seg-fallback", action="store_true", default=True)
    parser.add_argument("--no-seg-refine", action="store_true", default=True)
    parser.add_argument("--seg-fallback-threshold", type=float, default=0.60)
    parser.add_argument("--seg-fallback-min-mean", type=float, default=0.62)
    parser.add_argument("--seg-fallback-min-area", type=float, default=3.0)
    parser.add_argument("--seg-fallback-max-area", type=float, default=34.0)
    parser.add_argument("--seg-fallback-max-candidates", type=int, default=8)
    parser.add_argument("--seg-fallback-merge-overlap", type=float, default=0.18)
    parser.add_argument("--seg-fallback-vehicle-overlap", type=float, default=0.10)
    parser.add_argument("--seg-refine-threshold", type=float, default=0.50)
    parser.add_argument("--seg-refine-grow-ratio", type=float, default=1.35)
    parser.add_argument("--seg-refine-min-support", type=float, default=0.45)
    parser.add_argument("--seg-refine-max-area", type=float, default=34.0)

    parser.add_argument("--no-lidar-static", action="store_true")
    parser.add_argument("--lidar-static-min-z", type=float, default=0.08)
    parser.add_argument("--lidar-static-max-z", type=float, default=2.80)
    parser.add_argument("--lidar-static-min-component-points", type=int, default=3)
    parser.add_argument("--lidar-static-safety-margin-m", type=float, default=0.10)
    parser.add_argument("--lidar-static-slot-min-cells", type=int, default=6)
    parser.add_argument("--hybrid-path-time-ms", type=float, default=30000.0)
    parser.add_argument(
        "--parking-planner",
        choices=(
            PLANNER_HYBRID_ASTAR,
            PLANNER_HJBA_STAR,
            PLANNER_LI_ITERATIVE_OCP,
            PLANNER_LA3T_STAR,
            PLANNER_RL_OGM,
        ),
        default=PLANNER_HYBRID_ASTAR,
    )
    parser.add_argument(
        "--initial-start-direction",
        type=int,
        choices=(-1, 1),
        default=1,
        help="Initial planner gear; -1 is useful for topology diagnostics.",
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
    parser.add_argument("--online-replan-time-ms", type=float, default=20000.0)

    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--weather-set",
        choices=("core", "ood"),
        default="core",
        help="core=ClearNoon 96-task protocol; ood=Same/Mild/Large, 288 tasks.",
    )
    parser.add_argument(
        "--test-slot-ids",
        default="",
        help=(
            "Comma-separated Town05 target slot IDs. Defaults to the paper-style "
            "16-slot set in seeded mode and all 31 recorded free slots in "
            "collection-fixed mode."
        ),
    )
    parser.add_argument("--lane-offset-m", type=float, default=4.5)
    parser.add_argument(
        "--start-pose-protocol",
        choices=("lane-fixed", "reverse-random-six"),
        default="lane-fixed",
        help=(
            "lane-fixed uses the legacy six aisle poses; reverse-random-six "
            "samples six reproducible nearby poses with the vehicle rear "
            "facing the target slot."
        ),
    )
    parser.add_argument(
        "--reverse-start-min-radius-m",
        type=float,
        default=4.70,
    )
    parser.add_argument(
        "--reverse-start-max-radius-m",
        type=float,
        default=6.50,
    )
    parser.add_argument(
        "--reverse-start-yaw-noise-deg",
        type=float,
        default=4.0,
    )
    parser.add_argument(
        "--reverse-start-boundary-clearance-m",
        type=float,
        default=0.10,
        help="Minimum ego-footprint corner distance from the lot/fence boundary.",
    )
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--stable-frames", type=int, default=20)
    parser.add_argument(
        "--target-match-max-distance-m",
        type=float,
        default=1.25,
    )
    parser.add_argument(
        "--lateral-tolerance-m",
        type=float,
        default=DEFAULT_LATERAL_TOLERANCE_M,
    )
    parser.add_argument(
        "--longitudinal-tolerance-m",
        type=float,
        default=DEFAULT_LONGITUDINAL_TOLERANCE_M,
    )
    parser.add_argument(
        "--orientation-tolerance-deg",
        type=float,
        default=DEFAULT_ORIENTATION_TOLERANCE_DEG,
    )
    parser.add_argument("--scene-occupancy-probability", type=float, default=0.65)
    parser.add_argument(
        "--scene-mode",
        choices=("seeded", "collection-fixed"),
        default="seeded",
        help=(
            "seeded=randomized reproducible parked actors; collection-fixed="
            "the exact non-random parked-vehicle layout used for data collection."
        ),
    )
    parser.add_argument(
        "--keep-map-vehicles",
        action="store_true",
        help="Keep CARLA's baked-in parked vehicle objects instead of using only the seeded scene.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-frames", type=int, default=5)
    parser.add_argument("--log-dir", default=os.path.join(ROOT, "run-logs"))
    parser.add_argument(
        "--episode-limit",
        type=int,
        default=0,
        help="Diagnostic-only prefix length; 0 runs the complete fixed protocol.",
    )
    parser.add_argument(
        "--episode-offset",
        type=int,
        default=0,
        help="Skip this many manifest tasks before the diagnostic subset.",
    )
    parser.add_argument(
        "--episode-ids",
        default="",
        help="Diagnostic-only comma-separated fixed-protocol episode IDs.",
    )
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument(
        "--validate-start-poses-only",
        action="store_true",
        help=(
            "Build the fixed CARLA scene, validate every requested reverse "
            "start footprint, write the protocol, and exit before driving."
        ),
    )
    return parser.parse_args()


def slot_by_id():
    return {
        str(slot["slot_id"]): slot
        for slot in pdc.build_parking_slot_specs(pdc.LIDAR_CONFIG)
    }


def selected_test_slots(args, slots):
    default_ids = (
        COLLECTION_FIXED_FREE_SLOT_IDS
        if str(args.scene_mode) == "collection-fixed"
        else DEFAULT_TEST_SLOT_IDS
    )
    raw_slot_ids = str(args.test_slot_ids).strip()
    slot_ids = [
        value.strip()
        for value in (raw_slot_ids.split(",") if raw_slot_ids else default_ids)
        if value.strip()
    ]
    if len(slot_ids) != len(set(slot_ids)):
        raise ValueError("--test-slot-ids must not contain duplicates")
    if str(args.scene_mode) == "seeded" and len(slot_ids) != 16:
        raise ValueError("seeded mode requires exactly 16 unique target slots")
    if str(args.scene_mode) == "collection-fixed" and not slot_ids:
        raise ValueError("collection-fixed mode requires at least one target slot")
    selected = []
    for slot_id in slot_ids:
        if slot_id not in slots:
            raise KeyError("test slot is not defined: {}".format(slot_id))
        selected.append(slots[slot_id])
    if str(args.scene_mode) == "seeded" and len(selected) != 16:
        raise AssertionError("paper protocol requires 16 target slots")
    return selected


def slot_axes(slot):
    inward, _outward, right, reverse_yaw = pdc.auto_collection_slot_axes(slot)
    return (
        np.asarray(inward, dtype=np.float64),
        np.asarray(right, dtype=np.float64),
        float(reverse_yaw),
    )


def initial_transform(slot, pose_name, lateral_offset_m, lane_offset_m):
    del pose_name
    inward, right, _target_yaw = slot_axes(slot)
    center = np.asarray([float(slot["x"]), float(slot["y"])], dtype=np.float64)
    position = center + inward * float(lane_offset_m) + right * float(lateral_offset_m)
    heading = -math.copysign(1.0, float(lateral_offset_m)) * right
    yaw = math.degrees(math.atan2(float(heading[1]), float(heading[0])))
    return carla.Transform(
        carla.Location(
            x=float(position[0]),
            y=float(position[1]),
            z=float(pdc.SPAWN_Z),
        ),
        carla.Rotation(yaw=float(yaw)),
    )


def _stable_slot_seed(slot_id):
    return int(
        sum(
            (index + 1) * ord(char)
            for index, char in enumerate(str(slot_id))
        )
    )


def reverse_random_transform(
    slot,
    radius_m,
    bearing_offset_deg,
    yaw_noise_deg,
):
    """Place the ego in an aisle fan with its rear facing the target slot."""
    _inward, _right, target_yaw_deg = slot_axes(slot)
    # The collector's calibrated target yaw is the parked vehicle's visual
    # heading toward the driving aisle.  Extending this ray from the slot
    # center therefore places the ego in the correct aisle, with its rear
    # pointing back through the selected slot entrance.
    bearing_deg = float(target_yaw_deg) + float(bearing_offset_deg)
    bearing = math.radians(bearing_deg)
    center = np.asarray(
        [float(slot["x"]), float(slot["y"])],
        dtype=np.float64,
    )
    outward = np.asarray(
        [math.cos(bearing), math.sin(bearing)],
        dtype=np.float64,
    )
    position = center + float(radius_m) * outward
    # The vehicle nose follows the outward radial ray.  Consequently its rear
    # direction (-heading) points back at the selected slot.
    yaw_deg = bearing_deg + float(yaw_noise_deg)
    return carla.Transform(
        carla.Location(
            x=float(position[0]),
            y=float(position[1]),
            z=float(pdc.SPAWN_Z),
        ),
        carla.Rotation(yaw=float(yaw_deg)),
    )


def reverse_random_pose_spec(args, slot, repeat_index, pose_index, attempt=0):
    """Return one deterministic random fan sample, independent of weather."""
    seed = (
        int(args.seed) * 1000003
        + int(repeat_index) * 10007
        + _stable_slot_seed(slot.get("slot_id", "")) * 101
        + int(pose_index) * 1009
        + int(attempt) * 9176
    )
    rng = random.Random(seed)
    radius_min = float(args.reverse_start_min_radius_m)
    radius_max = max(radius_min, float(args.reverse_start_max_radius_m))
    if int(attempt) < 80:
        low, high = REVERSE_RANDOM_BEARING_BINS_DEG[int(pose_index)]
    elif int(attempt) < 220:
        # End-of-row slots may lose one side of the nominal fan to a fence.
        # Search both sides while keeping the vehicle rear directed at the
        # slot and preferring positions close to the perpendicular axis.
        low, high = (-26.0, 26.0)
    else:
        low, high = (-16.0, 16.0)
    bearing_offset_deg = rng.uniform(float(low), float(high))
    yaw_noise_limit = abs(float(args.reverse_start_yaw_noise_deg))
    yaw_noise_deg = rng.uniform(-yaw_noise_limit, yaw_noise_limit)
    return {
        "radius_m": rng.uniform(radius_min, radius_max),
        "bearing_offset_deg": float(bearing_offset_deg),
        "yaw_noise_deg": float(yaw_noise_deg),
        "sample_seed": int(seed),
    }


def task_manifest(args, test_slots):
    weather_names = ["ClearNoon"] if args.weather_set == "core" else ["Same", "Mild", "Large"]
    tasks = []
    episode_id = 0
    for repeat_index in range(int(args.repeats)):
        for weather_name in weather_names:
            for slot_index, slot in enumerate(test_slots):
                scene_seed = int(args.seed) + repeat_index * 1000 + slot_index
                if str(args.start_pose_protocol) == "reverse-random-six":
                    pose_items = []
                    for pose_index in range(REVERSE_RANDOM_POSE_COUNT):
                        spec = reverse_random_pose_spec(
                            args,
                            slot,
                            repeat_index,
                            pose_index,
                        )
                        transform = reverse_random_transform(
                            slot,
                            spec["radius_m"],
                            spec["bearing_offset_deg"],
                            spec["yaw_noise_deg"],
                        )
                        pose_items.append(
                            (
                                "reverse_random_{:02d}".format(pose_index + 1),
                                pose_index,
                                transform,
                                spec,
                            )
                        )
                else:
                    pose_items = []
                    for pose_index, (pose_name, lateral_offset) in enumerate(
                        INITIAL_POSES
                    ):
                        pose_items.append(
                            (
                                pose_name,
                                pose_index,
                                initial_transform(
                                    slot,
                                    pose_name,
                                    lateral_offset,
                                    args.lane_offset_m,
                                ),
                                {
                                    "radius_m": None,
                                    "bearing_offset_deg": None,
                                    "yaw_noise_deg": None,
                                    "lateral_offset_m": float(
                                        lateral_offset
                                    ),
                                },
                            )
                        )
                for pose_name, pose_index, transform, spec in pose_items:
                    episode_id += 1
                    _inward, _right, target_yaw = slot_axes(slot)
                    tasks.append(
                        {
                            "episode_id": int(episode_id),
                            "repeat_index": int(repeat_index + 1),
                            "weather": weather_name,
                            "target_slot_id": str(slot["slot_id"]),
                            "initial_pose_name": pose_name,
                            "initial_pose_index": int(pose_index),
                            "start_pose_protocol": str(
                                args.start_pose_protocol
                            ),
                            "initial_lateral_offset_m": spec.get(
                                "lateral_offset_m"
                            ),
                            "initial_radius_m": spec.get("radius_m"),
                            "initial_bearing_offset_deg": spec.get(
                                "bearing_offset_deg"
                            ),
                            "initial_yaw_noise_deg": spec.get(
                                "yaw_noise_deg"
                            ),
                            "initial_sample_seed": spec.get("sample_seed"),
                            "initial_start_direction": (
                                -1
                                if str(args.start_pose_protocol)
                                == "reverse-random-six"
                                else int(args.initial_start_direction)
                            ),
                            "scene_seed": int(scene_seed),
                            "initial_x": float(transform.location.x),
                            "initial_y": float(transform.location.y),
                            "initial_yaw_deg": float(transform.rotation.yaw),
                            "target_x": float(slot["x"]),
                            "target_y": float(slot["y"]),
                            "target_yaw_deg": float(target_yaw),
                        }
                    )
    return tasks


def footprint_boundary_clearance(candidate_polygon, lot_polygon):
    candidate = np.asarray(candidate_polygon, dtype=np.float64).reshape((-1, 2))
    boundary = np.asarray(lot_polygon, dtype=np.float64).reshape((-1, 2))
    best = float("inf")
    for point in candidate:
        for index in range(len(boundary)):
            best = min(
                best,
                pdc.point_segment_distance_xy(
                    point,
                    boundary[index],
                    boundary[(index + 1) % len(boundary)],
                ),
            )
    return float(best)


def resolve_reverse_random_tasks(
    args,
    tasks,
    slots_by_id,
    vehicle,
    obstacle_polygons,
):
    """Resolve six exact, collision-free starts per slot/repeat.

    This runs after the fixed collection scene exists, so baked-in cars,
    spawned cars, the exact ego bounding box, and the lot/fence boundary all
    participate in validation.  Weather reuses the same six poses.
    """
    lot_polygon = pdc.parking_lot_polygon_world()
    slot_polygons = [
        np.asarray(slot["polygon_world"], dtype=np.float32).reshape((-1, 2))
        for slot in slots_by_id.values()
    ]
    boundary_required = max(
        0.0,
        float(args.reverse_start_boundary_clearance_m),
    )
    resolved_groups = {}
    for task in tasks:
        group_key = (
            int(task["repeat_index"]),
            str(task["target_slot_id"]),
        )
        if group_key in resolved_groups:
            continue
        slot = slots_by_id[str(task["target_slot_id"])]
        accepted = []
        reject_counts = {}
        for pose_index in range(REVERSE_RANDOM_POSE_COUNT):
            chosen = None
            for attempt in range(600):
                spec = reverse_random_pose_spec(
                    args,
                    slot,
                    int(task["repeat_index"]) - 1,
                    pose_index,
                    attempt=attempt,
                )
                transform = reverse_random_transform(
                    slot,
                    spec["radius_m"],
                    spec["bearing_offset_deg"],
                    spec["yaw_noise_deg"],
                )
                footprint = pdc.actor_footprint_world_points_at_transform(
                    vehicle,
                    transform,
                )[:, :2]
                # The measured aisle between two labelled stall rows can be
                # a few centimetres shorter than the Model 3 footprint.  Keep
                # the ego centre in the aisle and cap bumper overhang across a
                # painted slot line, while retaining exact zero-overlap checks
                # against vehicles and the lot/fence polygon.
                safe, reason = pdc.auto_candidate_is_safe(
                    footprint,
                    slot_polygons,
                    obstacle_polygons,
                    lot_polygon,
                    allow_slot_overlap=True,
                )
                if not safe:
                    reject_counts[reason] = reject_counts.get(reason, 0) + 1
                    continue
                center_xy = np.asarray(
                    [
                        float(transform.location.x),
                        float(transform.location.y),
                    ],
                    dtype=np.float64,
                )
                slot_overhang_area = 0.0
                center_inside_slot = False
                for slot_polygon in slot_polygons:
                    if pdc.point_in_polygon_xy(center_xy, slot_polygon):
                        center_inside_slot = True
                        break
                    slot_overhang_area = max(
                        slot_overhang_area,
                        float(
                            pdc.convex_polygon_overlap_area(
                                footprint,
                                slot_polygon,
                            )
                        ),
                    )
                if center_inside_slot:
                    reject_counts["center_inside_slot"] = (
                        reject_counts.get("center_inside_slot", 0) + 1
                    )
                    continue
                if (
                    slot_overhang_area
                    > REVERSE_RANDOM_MAX_SLOT_OVERHANG_AREA_M2 + 1e-6
                ):
                    reject_counts["excessive_slot_line_overhang"] = (
                        reject_counts.get(
                            "excessive_slot_line_overhang",
                            0,
                        )
                        + 1
                    )
                    continue
                boundary_clearance = footprint_boundary_clearance(
                    footprint,
                    lot_polygon,
                )
                if boundary_clearance + 1e-6 < boundary_required:
                    reject_counts["near_lot_or_fence_boundary"] = (
                        reject_counts.get(
                            "near_lot_or_fence_boundary",
                            0,
                        )
                        + 1
                    )
                    continue
                if any(
                    float(np.linalg.norm(center_xy - old["center_xy"]))
                    < REVERSE_RANDOM_MIN_CENTER_SEPARATION_M
                    for old in accepted
                ):
                    reject_counts["duplicate_start_pose"] = (
                        reject_counts.get("duplicate_start_pose", 0) + 1
                    )
                    continue
                chosen = {
                    "transform": transform,
                    "center_xy": center_xy,
                    "radius_m": float(spec["radius_m"]),
                    "bearing_offset_deg": float(
                        spec["bearing_offset_deg"]
                    ),
                    "yaw_noise_deg": float(spec["yaw_noise_deg"]),
                    "sample_seed": int(spec["sample_seed"]),
                    "boundary_clearance_m": float(boundary_clearance),
                    "maximum_slot_overhang_area_m2": float(
                        slot_overhang_area
                    ),
                    "sampling_attempt": int(attempt + 1),
                }
                break
            if chosen is None:
                raise RuntimeError(
                    "could not sample six safe reverse starts for {} pose={} "
                    "rejects={}".format(
                        slot["slot_id"],
                        pose_index + 1,
                        reject_counts,
                    )
                )
            accepted.append(chosen)
        resolved_groups[group_key] = accepted

    for task in tasks:
        group_key = (
            int(task["repeat_index"]),
            str(task["target_slot_id"]),
        )
        resolved = resolved_groups[group_key][int(task["initial_pose_index"])]
        transform = resolved["transform"]
        task.update(
            {
                "initial_x": float(transform.location.x),
                "initial_y": float(transform.location.y),
                "initial_yaw_deg": float(transform.rotation.yaw),
                "initial_radius_m": float(resolved["radius_m"]),
                "initial_bearing_offset_deg": float(
                    resolved["bearing_offset_deg"]
                ),
                "initial_yaw_noise_deg": float(resolved["yaw_noise_deg"]),
                "initial_sample_seed": int(resolved["sample_seed"]),
                "initial_boundary_clearance_m": float(
                    resolved["boundary_clearance_m"]
                ),
                "initial_maximum_slot_overhang_area_m2": float(
                    resolved["maximum_slot_overhang_area_m2"]
                ),
                "initial_sampling_attempt": int(
                    resolved["sampling_attempt"]
                ),
                "initial_pose_validated": True,
                "initial_start_direction": -1,
            }
        )
    return {
        "group_count": int(len(resolved_groups)),
        "pose_count": int(len(resolved_groups) * REVERSE_RANDOM_POSE_COUNT),
        "minimum_boundary_clearance_m": float(
            min(
                item["boundary_clearance_m"]
                for group in resolved_groups.values()
                for item in group
            )
        ),
        "minimum_pose_center_separation_m": float(
            REVERSE_RANDOM_MIN_CENTER_SEPARATION_M
        ),
        "maximum_allowed_slot_overhang_area_m2": float(
            REVERSE_RANDOM_MAX_SLOT_OVERHANG_AREA_M2
        ),
        "maximum_observed_slot_overhang_area_m2": float(
            max(
                item["maximum_slot_overhang_area_m2"]
                for group in resolved_groups.values()
                for item in group
            )
        ),
    }


def set_weather(world, name):
    if name == "ClearNoon":
        world.set_weather(carla.WeatherParameters.ClearNoon)
        return
    values = WEATHER_VALUES[name]
    weather = carla.WeatherParameters(
        cloudiness=float(values[0]),
        precipitation=float(values[5]),
        precipitation_deposits=float(values[6]),
        wind_intensity=0.0,
        sun_azimuth_angle=float(values[1]),
        sun_altitude_angle=float(values[2]),
        fog_density=float(values[3]),
        fog_distance=1000.0,
        wetness=float(values[4]),
    )
    world.set_weather(weather)


def _vehicle_blueprints(bp_lib):
    output = []
    for pattern in pdc.PARKED_VEHICLE_FILTERS:
        found = list(bp_lib.filter(pattern))
        if found:
            output.append(found[0])
    if not output:
        output = list(bp_lib.filter("vehicle.*"))
    return output


def destroy_actors(actors):
    for actor in list(actors or []):
        live.destroy_actor(actor)


def spawn_scene_vehicles(world, bp_lib, all_slots, target_slot, seed, probability):
    rng = random.Random(int(seed))
    blueprints = _vehicle_blueprints(bp_lib)
    if not blueprints:
        raise RuntimeError("no parked-vehicle blueprints")
    target_row_prefix = "lot1_" if str(target_slot["row"]).startswith("lot1_") else str(target_slot["row"]).split("_")[0] + "_"
    scene_slots = [
        slot
        for slot in all_slots.values()
        if str(slot.get("row", "")).startswith(target_row_prefix)
    ]
    target_index = int(target_slot.get("slot_index", target_slot.get("offset", -99)))
    actors = []
    for slot in scene_slots:
        if str(slot["slot_id"]) == str(target_slot["slot_id"]):
            continue
        slot_index = int(slot.get("slot_index", slot.get("offset", -99)))
        adjacent = (
            str(slot.get("row")) == str(target_slot.get("row"))
            and abs(slot_index - target_index) == 1
        )
        if not adjacent and rng.random() > float(probability):
            continue
        blueprint = blueprints[rng.randrange(len(blueprints))]
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", "benchmark_parked_obstacle")
        if blueprint.has_attribute("color"):
            colors = blueprint.get_attribute("color").recommended_values
            if colors:
                blueprint.set_attribute("color", colors[rng.randrange(len(colors))])
        actor = world.try_spawn_actor(
            blueprint,
            carla.Transform(
                carla.Location(
                    x=float(slot["x"]),
                    y=float(slot["y"]),
                    z=float(pdc.PARKED_Z),
                ),
                carla.Rotation(yaw=float(slot["yaw"])),
            ),
        )
        if actor is None:
            continue
        actor.set_simulate_physics(False)
        actor.set_autopilot(False)
        actor.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
        actors.append(actor)
    return actors


def teleport_vehicle(vehicle, transform):
    vehicle.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
    try:
        vehicle.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        vehicle.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    except Exception:
        pass
    vehicle.set_transform(transform)


def ego_to_world_xy(point, transform):
    x, y = float(point[0]), float(point[1])
    yaw = math.radians(float(transform.rotation.yaw))
    return (
        float(transform.location.x) + math.cos(yaw) * x - math.sin(yaw) * y,
        float(transform.location.y) + math.sin(yaw) * x + math.cos(yaw) * y,
    )


def match_target_prediction(prediction, target_slot, ego_transform, max_distance_m):
    candidates = []
    for slot in prediction.get("free_slots") or []:
        center = slot.get("center_xy") or []
        if len(center) < 2:
            continue
        world_x, world_y = ego_to_world_xy(center, ego_transform)
        distance = math.hypot(
            world_x - float(target_slot["x"]),
            world_y - float(target_slot["y"]),
        )
        candidates.append((distance, slot, world_x, world_y))
    if not candidates:
        return None, None
    candidates.sort(key=lambda item: item[0])
    distance, slot, world_x, world_y = candidates[0]
    if float(distance) > float(max_distance_m):
        return None, float(distance)
    selected = dict(slot)
    selected["benchmark_target_slot_id"] = str(target_slot["slot_id"])
    selected["benchmark_world_center"] = [float(world_x), float(world_y)]
    return selected, float(distance)


def nearest_slot_result(transform, slots):
    x = float(transform.location.x)
    y = float(transform.location.y)
    yaw = float(transform.rotation.yaw)
    candidates = []
    for slot in slots.values():
        _inward, _right, target_yaw = slot_axes(slot)
        errors = pose_errors(
            x,
            y,
            yaw,
            float(slot["x"]),
            float(slot["y"]),
            target_yaw,
        )
        candidates.append(
            (
                float(errors["position_error_m"]),
                str(slot["slot_id"]),
                slot,
                errors,
            )
        )
    return min(candidates, key=lambda item: item[0])


def center_inside_slot(transform, slot):
    return bool(
        pdc.point_in_polygon_xy(
            (float(transform.location.x), float(transform.location.y)),
            np.asarray(slot["polygon_world"], dtype=np.float32),
        )
    )


def vehicle_inside_parking_area(vehicle, lot_polygon):
    # E2E Parking includes edge cases initialized with part of the body on
    # the road.  OR therefore follows the ego reference position leaving the
    # parking area, rather than rejecting a valid turn when one body corner
    # briefly crosses the hand-drawn Town05 lot polygon.
    location = vehicle.get_transform().location
    return bool(
        pdc.point_in_polygon_xy(
            (float(location.x), float(location.y)),
            lot_polygon,
        )
    )


def max_collision_impulse(events):
    return max(
        [float(event.get("impulse_norm", 0.0)) for event in events] or [0.0]
    )


def evaluation_mode(args):
    return (
        "diagnostic_subset"
        if (
            int(getattr(args, "episode_limit", 0)) > 0
            or bool(str(getattr(args, "episode_ids", "")).strip())
        )
        else "fixed_protocol"
    )


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("not JSON serializable: {}".format(type(value).__name__))


def make_timeout_row(
    task,
    args,
    target_slot,
    transform,
    worker_status,
    map_name,
    reason,
    inference_time_s=None,
    planner_time_s=None,
    collision_events=None,
    plan=None,
):
    collision_events = list(collision_events or [])
    plan = dict(plan or {})
    quality = dict(plan.get("path_quality") or {})
    _inward, _right, target_yaw = slot_axes(target_slot)
    errors = pose_errors(
        float(transform.location.x),
        float(transform.location.y),
        float(transform.rotation.yaw),
        float(target_slot["x"]),
        float(target_slot["y"]),
        target_yaw,
    )
    return {
        "protocol": PROTOCOL_NAME,
        "evaluation_mode": evaluation_mode(args),
        **task,
        "start_frame": "",
        "end_frame": "",
        "start_sim_time_s": "",
        "end_sim_time_s": "",
        "duration_s": float(args.timeout_s),
        "target_x": float(target_slot["x"]),
        "target_y": float(target_slot["y"]),
        "target_yaw_deg": float(target_yaw),
        "final_x": float(transform.location.x),
        "final_y": float(transform.location.y),
        "final_yaw_deg": float(transform.rotation.yaw),
        "nearest_slot_id": "",
        "nearest_slot_position_error_m": "",
        **errors,
        "inference_time_s": "" if inference_time_s is None else float(inference_time_s),
        "planner_time_s": "" if planner_time_s is None else float(planner_time_s),
        "planner_algorithm": str(
            plan.get(
                "planner_algorithm",
                getattr(args, "parking_planner", PLANNER_HYBRID_ASTAR),
            )
        ),
        "planner_kind": str(plan.get("planner_kind", "")),
        "planning_budget_s": plan.get("planning_budget_s", ""),
        "planner_expansions": plan.get("planner_expansions", ""),
        "analytic_expansions": plan.get("analytic_expansions", ""),
        "path_length_m": plan.get("path_length_m", ""),
        "min_clearance_m": plan.get("min_clearance_m", ""),
        "gear_switches": quality.get("gear_switches", ""),
        "steering_total_variation_deg": quality.get(
            "steering_total_variation_deg", ""
        ),
        "planner_diagnostics_json": json.dumps(
            plan.get("planner_diagnostics") or {},
            sort_keys=True,
            separators=(",", ":"),
        ),
        "collision_count": int(len(collision_events)),
        "max_collision_impulse": max_collision_impulse(collision_events),
        "outcome": "collision" if collision_events else "timeout",
        "success": 0,
        "termination_reason": str(reason),
        "model_label": "5:fullweather-stage3",
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": worker_status.get("epoch", ""),
        "checkpoint_val_loss": worker_status.get("val_loss", ""),
        "carla_version": getattr(carla, "__version__", "unknown"),
        "map_name": str(map_name),
    }


def infer_prediction(
    args,
    conn,
    world,
    vehicle,
    avm_buffers,
    lidar_sensor,
    lidar_buffer,
    lidar_transform,
    parked_vehicles,
    environment_vehicle_objects,
):
    tick_frame = world.tick()
    if not live.wait_for_camera_frame(tick_frame, avm_buffers, timeout_s=2.0):
        raise RuntimeError("camera frame timeout")
    lidar_layer = None
    if lidar_sensor is not None:
        sample, _synced = live.wait_for_lidar_sample(
            tick_frame,
            lidar_buffer,
            timeout_s=1.0,
        )
        vehicle_ids, pedestrian_ids = live.semantic_lidar_actor_id_sets(
            world,
            ego_vehicle=vehicle,
            known_vehicles=parked_vehicles,
        )
        lidar_layer = live.lidar_layer_for_sample(
            sample,
            lidar_transform,
            args,
            vehicle_object_ids=vehicle_ids,
            pedestrian_object_ids=pedestrian_ids,
            environment_vehicle_boxes_ego=live.environment_vehicle_boxes_in_ego(
                environment_vehicle_objects,
                vehicle.get_transform(),
            ),
        )
    conn.send(
        {
            "cmd": "predict",
            "frame": int(tick_frame),
            "images_bgr": live.stack_camera_frames(avm_buffers),
            "make_visualization": False,
            "lidar_static_mask": None,
            "lidar_object_category_labels": None,
        }
    )
    reply = conn.recv()
    if not reply.get("ok"):
        raise RuntimeError(reply.get("error", reply))
    if lidar_layer is not None:
        attach_static_layer_to_prediction(
            reply,
            lidar_layer,
            pdc.LIDAR_CONFIG,
            slot_min_cells=int(args.lidar_static_slot_min_cells),
        )
        attach_object_layer_to_prediction(
            reply,
            lidar_layer["all_objects"],
            pdc.LIDAR_CONFIG,
            slot_min_cells=int(args.lidar_static_slot_min_cells),
        )
    return reply, int(tick_frame)


def run_driving_episode(
    args,
    world,
    vehicle,
    follower,
    plan,
    target_slot,
    all_slots,
    collision_buffer,
    prediction=None,
    vehicle_specs=None,
    parking_boundary_polygon_xy=None,
    lidar_sensor=None,
    lidar_buffer=None,
    lidar_transform=None,
    parked_vehicles=None,
    environment_vehicle_objects=None,
):
    follower.start(plan, vehicle.get_transform())
    path_origin_pose = tuple(follower.bev0_origin_pose)
    active_plan = plan
    start_snapshot = world.get_snapshot()
    start_frame = int(start_snapshot.frame)
    start_sim_time = float(start_snapshot.timestamp.elapsed_seconds)
    stable_frames = 0
    timed_out = False
    outbound = False
    termination_reason = ""
    last_reverse = False
    collision_buffer["events"] = []
    collision_buffer["last_event"] = None
    collision_buffer["count"] = 0
    lot_polygon = pdc.parking_lot_polygon_world()
    tracking_trace = []
    replan_error_frames = 0
    online_replan_count = 0
    replan_planner_time_s = 0.0
    replan_attempts = []

    while True:
        snapshot = world.get_snapshot()
        sim_time = float(snapshot.timestamp.elapsed_seconds)
        elapsed = sim_time - start_sim_time
        if elapsed >= float(args.timeout_s):
            timed_out = True
            termination_reason = "40s_timeout"
            break
        if collision_buffer.get("events"):
            last_collision = collision_buffer["events"][-1]
            termination_reason = "collision:{}:{}".format(
                last_collision.get("other_actor_type", "unknown") or "unknown",
                "reverse" if last_reverse else "forward",
            )
            break

        transform = vehicle.get_transform()
        speed = live.vehicle_speed_kmh(vehicle)
        command = follower.update(transform, speed, dt=1.0 / float(args.fps))
        active_quality = (active_plan or {}).get("path_quality") or {}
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
            ((active_plan or {}).get("collision_policy") or {}).get(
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
        proactive_multi_cusp_replan = bool(
            (
                nominal_multi_cusp_topology
                and int(active_quality.get("gear_switches", 0)) >= 4
                and follower.segment_index >= 1
            )
            or (
                pathological_topology
                and follower.segment_index >= 2
            )
        )
        proactive_multi_cusp_replan = bool(
            proactive_multi_cusp_replan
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
                    else float(args.online_replan_emergency_path_error_m)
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
            prediction is not None
            and vehicle_specs is not None
            and follower.active
            and not follower.aborted
            and current_path_error is not None
            and (
                emergency_deviation_replan
                or (
                    replan_risk_topology
                    and follower.segment_index
                    < len(follower.segments) - 1
                    and (
                        proactive_multi_cusp_replan
                        or current_path_error
                            >= risk_replan_threshold_m
                    )
                )
            )
            and online_replan_count < int(args.max_online_replans)
        )
        replan_error_frames = (
            replan_error_frames + 1
            if eligible_for_replan
            else 0
        )
        if replan_error_frames >= int(args.online_replan_stable_frames):
            previous_direction = int(
                follower.segments[follower.segment_index]["direction"]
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
                if live.vehicle_speed_kmh(vehicle) <= 0.35:
                    break
            replan_transform = vehicle.get_transform()
            actor_pose = follower.actor_pose_in_bev0(replan_transform)
            rear_axle_x = float(vehicle_specs.get("rear_axle_x", -1.386417))
            rear_axle_y = float(vehicle_specs.get("rear_axle_y", 0.000002))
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
            direction_attempts = []
            recovery_candidates = []
            replan_started = time.perf_counter()
            for replan_direction in (
                previous_direction,
                -previous_direction,
            ):
                direction_started = time.perf_counter()
                candidate_plan = live.plan_live_selected_planner(
                    conn,
                    prediction,
                    vehicle_specs=vehicle_specs,
                    bev_cfg=live.BEV_CFG,
                    max_time_s=max(
                        0.01,
                        float(args.online_replan_time_ms) / 1000.0,
                    ),
                    start_direction=replan_direction,
                    target_slot=active_plan.get("target_slot"),
                    forward_speed_kmh=float(args.auto_forward_speed_kmh),
                    reverse_speed_kmh=float(args.auto_reverse_speed_kmh),
                    terminal_speed_kmh=float(args.auto_terminal_speed_kmh),
                    initial_speed_kmh=0.0,
                    parking_boundary_polygon_xy=(
                        parking_boundary_polygon_xy
                    ),
                    start_pose=replan_start,
                    force_topology_first=True,
                    compare_opposite_start=False,
                    goal_yaw_override_deg=active_plan.get(
                        "goal_yaw_deg"
                    ),
                    planner_algorithm=getattr(
                        args,
                        "parking_planner",
                        PLANNER_HYBRID_ASTAR,
                    ),
                    stochastic_candidates=int(
                        args.rl_ogm_stochastic_candidates
                    ),
                )
                direction_attempts.append(
                    {
                        "strategy": "topology_first",
                        "start_direction": int(replan_direction),
                        "elapsed_s": float(
                            time.perf_counter() - direction_started
                        ),
                        "trackable": bool(
                            candidate_plan.get("trackable")
                        ),
                        "message": str(
                            candidate_plan.get("message", "")
                        ),
                        "search_profile": candidate_plan.get(
                            "search_profile"
                        ),
                        "path_length_m": candidate_plan.get(
                            "path_length_m"
                        ),
                        "path_quality_score": candidate_plan.get(
                            "path_quality_score"
                        ),
                        "gear_switches": (
                            (candidate_plan.get("path_quality") or {}).get(
                                "gear_switches"
                            )
                        ),
                    }
                )
                if candidate_plan.get("trackable"):
                    recovery_candidates.append(candidate_plan)
            recovery_plan = (
                min(
                    recovery_candidates,
                    key=lambda item: recovery_candidate_rank(
                        item,
                        previous_direction,
                    ),
                )
                if recovery_candidates
                else direction_attempts[-1]
            )
            replan_elapsed = float(time.perf_counter() - replan_started)
            replan_planner_time_s += replan_elapsed
            online_replan_count += 1
            replan_attempts.append(
                {
                    "index": int(online_replan_count),
                    "elapsed_s": replan_elapsed,
                    "trigger_path_error_m": float(
                        command.get("path_error_m", 0.0)
                    ),
                    "start_pose": list(replan_start),
                    "trackable": bool(recovery_candidates),
                    "message": str(recovery_plan.get("message", "")),
                    "search_profile": recovery_plan.get("search_profile"),
                    "path_length_m": recovery_plan.get("path_length_m"),
                    "direction_attempts": direction_attempts,
                }
            )
            print(
                "[ONLINE REPLAN {}] error={:.3f}m accepted={} attempts={}".format(
                    online_replan_count,
                    float(command.get("path_error_m", 0.0)),
                    bool(recovery_candidates),
                    [
                        {
                            "direction": row["start_direction"],
                            "ok": row["trackable"],
                            "time_s": round(row["elapsed_s"], 3),
                        }
                        for row in direction_attempts
                    ],
                ),
                flush=True,
            )
            replan_error_frames = 0
            if recovery_candidates:
                recovery_plan["collision_policy"] = dict(
                    recovery_plan.get("collision_policy") or {}
                )
                recovery_plan["collision_policy"][
                    "online_recovery"
                ] = True
                recovery_plan["collision_policy"][
                    "time_critical_route"
                ] = bool(replan_risk_topology)
                active_plan = recovery_plan
                follower.start(
                    recovery_plan,
                    replan_transform,
                    path_origin_pose=path_origin_pose,
                )
                tracking_trace.append(
                    {
                        "elapsed_s": float(
                            world.get_snapshot().timestamp.elapsed_seconds
                            - start_sim_time
                        ),
                        "x": float(replan_transform.location.x),
                        "y": float(replan_transform.location.y),
                        "yaw_deg": float(replan_transform.rotation.yaw),
                        "speed_kmh": float(live.vehicle_speed_kmh(vehicle)),
                        "reverse": bool(previous_direction < 0),
                        "steer": 0.0,
                        "throttle": 0.0,
                        "brake": 1.0,
                        "path_error_m": command.get("path_error_m"),
                        "nearest_index": None,
                        "target_index": None,
                        "planned_speed_kmh": 0.0,
                        "status": "ONLINE REPLAN {} ACCEPTED".format(
                            online_replan_count
                        ),
                    }
                )
                continue
        last_reverse = bool(command["reverse"])
        control = carla.VehicleControl(
            throttle=float(command["throttle"]),
            brake=float(command["brake"]),
            steer=float(command["steer"]),
            reverse=bool(command["reverse"]),
            hand_brake=bool(command.get("hand_brake", False)),
            manual_gear_shift=False,
        )
        vehicle.apply_control(control)
        world.tick()

        transform = vehicle.get_transform()
        tracking_trace.append(
            {
                "elapsed_s": float(
                    world.get_snapshot().timestamp.elapsed_seconds
                    - start_sim_time
                ),
                "x": float(transform.location.x),
                "y": float(transform.location.y),
                "yaw_deg": float(transform.rotation.yaw),
                "speed_kmh": float(live.vehicle_speed_kmh(vehicle)),
                "reverse": bool(command["reverse"]),
                "steer": float(command["steer"]),
                "throttle": float(command["throttle"]),
                "brake": float(command["brake"]),
                "path_error_m": command.get("path_error_m"),
                "nearest_index": command.get("nearest_index"),
                "target_index": command.get("target_index"),
                "planned_speed_kmh": command.get("planned_speed_kmh"),
                "heading_error_deg": command.get("heading_error_deg"),
                "desired_bicycle_steer_deg": command.get(
                    "desired_bicycle_steer_deg"
                ),
                "limited_bicycle_steer_deg": command.get(
                    "limited_bicycle_steer_deg"
                ),
                "status": command.get("status", ""),
            }
        )
        if not vehicle_inside_parking_area(vehicle, lot_polygon):
            outbound = True
            termination_reason = "left_parking_area"
            break

        _distance, nearest_id, nearest_slot, nearest_errors = nearest_slot_result(
            transform,
            all_slots,
        )
        stopped_in_slot = bool(
            live.vehicle_speed_kmh(vehicle) <= 0.35
            and center_inside_slot(transform, nearest_slot)
            and nearest_errors["lateral_error_m"] <= float(args.lateral_tolerance_m)
            and nearest_errors["longitudinal_error_m"]
            <= float(args.longitudinal_tolerance_m)
            and nearest_errors["orientation_error_deg"]
            <= float(args.orientation_tolerance_deg)
        )
        stable_frames = stable_frames + 1 if stopped_in_slot else 0
        if stable_frames >= int(args.stable_frames):
            termination_reason = (
                "stable_target_slot"
                if nearest_id == str(target_slot["slot_id"])
                else "stable_non_target_slot"
            )
            break
        if follower.aborted:
            timed_out = True
            termination_reason = str(follower.message)
            break

    vehicle.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
    end_snapshot = world.get_snapshot()
    return {
        "start_frame": start_frame,
        "end_frame": int(end_snapshot.frame),
        "start_sim_time_s": start_sim_time,
        "end_sim_time_s": float(end_snapshot.timestamp.elapsed_seconds),
        "duration_s": float(end_snapshot.timestamp.elapsed_seconds) - start_sim_time,
        "timed_out": bool(timed_out),
        "outbound": bool(outbound),
        "termination_reason": termination_reason,
        "collision_events": list(collision_buffer.get("events", [])),
        "tracking_trace": tracking_trace,
        "online_replan_count": int(online_replan_count),
        "replan_planner_time_s": float(replan_planner_time_s),
        "replan_attempts": replan_attempts,
    }


def complete_episode_row(
    task,
    args,
    target_slot,
    all_slots,
    vehicle,
    run_result,
    inference_time_s,
    planner_time_s,
    worker_status,
    map_name,
    plan=None,
):
    plan = dict(plan or {})
    quality = dict(plan.get("path_quality") or {})
    transform = vehicle.get_transform()
    _inward, _right, target_yaw = slot_axes(target_slot)
    target_errors = pose_errors(
        float(transform.location.x),
        float(transform.location.y),
        float(transform.rotation.yaw),
        float(target_slot["x"]),
        float(target_slot["y"]),
        float(target_yaw),
    )
    nearest_distance, nearest_id, nearest_slot, nearest_errors = nearest_slot_result(
        transform,
        all_slots,
    )
    collision_events = list(run_result["collision_events"])
    outcome = classify_outcome(
        target_errors,
        nearest_slot_is_target=nearest_id == str(target_slot["slot_id"]),
        nearest_slot_errors=nearest_errors,
        collision_count=len(collision_events),
        outbound=run_result["outbound"],
        # The vehicle must satisfy the configured stable-frame requirement
        # before the deadline. Merely being stopped in a slot at 40 s does not
        # turn an expired attempt into a success.
        timed_out=bool(run_result["timed_out"]),
        lateral_tolerance_m=args.lateral_tolerance_m,
        longitudinal_tolerance_m=args.longitudinal_tolerance_m,
        orientation_tolerance_deg=args.orientation_tolerance_deg,
    )
    return {
        "protocol": PROTOCOL_NAME,
        "evaluation_mode": evaluation_mode(args),
        **task,
        **run_result,
        "target_x": float(target_slot["x"]),
        "target_y": float(target_slot["y"]),
        "target_yaw_deg": float(target_yaw),
        "final_x": float(transform.location.x),
        "final_y": float(transform.location.y),
        "final_yaw_deg": float(transform.rotation.yaw),
        "nearest_slot_id": str(nearest_id),
        "nearest_slot_position_error_m": float(nearest_distance),
        **target_errors,
        "inference_time_s": float(inference_time_s),
        "planner_time_s": float(planner_time_s),
        "planner_algorithm": str(
            plan.get(
                "planner_algorithm",
                getattr(args, "parking_planner", PLANNER_HYBRID_ASTAR),
            )
        ),
        "planner_kind": str(plan.get("planner_kind", "")),
        "planning_budget_s": plan.get("planning_budget_s", ""),
        "planner_expansions": plan.get("planner_expansions", ""),
        "analytic_expansions": plan.get("analytic_expansions", ""),
        "path_length_m": plan.get("path_length_m", ""),
        "min_clearance_m": plan.get("min_clearance_m", ""),
        "gear_switches": quality.get("gear_switches", ""),
        "steering_total_variation_deg": quality.get(
            "steering_total_variation_deg", ""
        ),
        "planner_diagnostics_json": json.dumps(
            plan.get("planner_diagnostics") or {},
            sort_keys=True,
            separators=(",", ":"),
        ),
        "collision_count": int(len(collision_events)),
        "max_collision_impulse": max_collision_impulse(collision_events),
        "outcome": outcome,
        "success": int(outcome == "target_success"),
        "termination_reason": str(run_result["termination_reason"]),
        "model_label": "5:fullweather-stage3",
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": worker_status.get("epoch", ""),
        "checkpoint_val_loss": worker_status.get("val_loss", ""),
        "carla_version": getattr(carla, "__version__", "unknown"),
        "map_name": str(map_name),
    }


def build_run_dir(args):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(
        os.path.abspath(args.log_dir),
        "caa_grid_cvt_benchmark_{}".format(stamp),
    )
    if not os.path.isdir(run_dir):
        os.makedirs(run_dir)
    return run_dir


def write_protocol_manifest(
    protocol_path,
    args,
    test_slots,
    full_task_count,
    tasks,
    start_pose_validation=None,
):
    initial_pose_definition = (
        {
            "mode": "reverse-random-six",
            "count_per_slot": REVERSE_RANDOM_POSE_COUNT,
            "bearing_bins_deg": list(REVERSE_RANDOM_BEARING_BINS_DEG),
            "rear_faces_target": True,
            "initial_start_direction": -1,
            "boundary_and_obstacle_validated": bool(start_pose_validation),
        }
        if str(args.start_pose_protocol) == "reverse-random-six"
        else list(INITIAL_POSES)
    )
    with open(protocol_path, "w") as stream:
        json.dump(
            {
                "protocol": PROTOCOL_NAME,
                "args": vars(args),
                "initial_poses": initial_pose_definition,
                "start_pose_validation": start_pose_validation,
                "test_slots": [str(slot["slot_id"]) for slot in test_slots],
                "full_task_count": int(full_task_count),
                "task_count": len(tasks),
                "tasks": tasks,
            },
            stream,
            indent=2,
        )
        stream.write("\n")


def main():
    args = parse_args()
    if int(args.repeats) <= 0:
        raise ValueError("--repeats must be positive")
    if str(args.start_pose_protocol) == "reverse-random-six":
        if str(args.scene_mode) != "collection-fixed":
            raise ValueError(
                "reverse-random-six requires --scene-mode collection-fixed "
                "so the six starts can be validated against the data-collection scene"
            )
        if float(args.reverse_start_min_radius_m) <= 0.0:
            raise ValueError("--reverse-start-min-radius-m must be positive")
        if (
            float(args.reverse_start_max_radius_m)
            < float(args.reverse_start_min_radius_m)
        ):
            raise ValueError(
                "--reverse-start-max-radius-m must be >= the minimum"
            )
    all_slots = slot_by_id()
    test_slots = selected_test_slots(args, all_slots)
    tasks = task_manifest(args, test_slots)
    full_task_count = len(tasks)
    requested_episode_ids = [
        int(value.strip())
        for value in str(args.episode_ids).split(",")
        if value.strip()
    ]
    if requested_episode_ids:
        if len(requested_episode_ids) != len(set(requested_episode_ids)):
            raise ValueError("--episode-ids must not contain duplicates")
        requested_set = set(requested_episode_ids)
        tasks_by_id = {
            int(task["episode_id"]): task
            for task in tasks
        }
        missing = [
            episode_id
            for episode_id in requested_episode_ids
            if episode_id not in tasks_by_id
        ]
        if missing:
            raise ValueError("unknown --episode-ids: {}".format(missing))
        tasks = [
            tasks_by_id[episode_id]
            for episode_id in requested_episode_ids
        ]
    else:
        episode_offset = max(0, int(args.episode_offset))
        end = (
            episode_offset + int(args.episode_limit)
            if int(args.episode_limit) > 0
            else None
        )
        if episode_offset > 0 or end is not None:
            tasks = tasks[episode_offset:end]
    run_dir = build_run_dir(args)
    episodes_path = os.path.join(run_dir, "benchmark_episodes.csv")
    protocol_path = os.path.join(run_dir, "benchmark_protocol.json")
    summary_path = os.path.join(run_dir, "benchmark_summary.json")
    write_protocol_manifest(
        protocol_path,
        args,
        test_slots,
        full_task_count,
        tasks,
    )
    print(
        "[BENCHMARK] protocol={} tasks={} repeats={} weather_set={} run_dir={}".format(
            PROTOCOL_NAME,
            len(tasks),
            args.repeats,
            args.weather_set,
            run_dir,
        ),
        flush=True,
    )
    if args.manifest_only:
        print("[BENCHMARK] manifest-only complete: {}".format(protocol_path), flush=True)
        return 0

    worker_proc = None
    conn = None
    world = None
    original_settings = None
    vehicle = None
    avm_cameras = {}
    lidar_sensor = None
    collision_sensor = None
    scene_vehicles = []
    disabled_environment_vehicle_ids = set()
    rows = []
    try:
        worker_proc = live.start_worker(args)
        conn, worker_status = live.connect_worker(args)
        client = carla.Client(args.host, args.port)
        client.set_timeout(30.0)
        world = client.get_world() if args.no_load_world else client.load_world(args.town)
        map_name = world.get_map().name
        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / float(args.fps)
        world.apply_settings(settings)
        bp_lib = world.get_blueprint_library()
        keep_map_vehicles = bool(
            args.keep_map_vehicles
            or str(args.scene_mode) == "collection-fixed"
        )
        if not keep_map_vehicles:
            try:
                # CARLA label names differ by packaged build.  The 0.9.15
                # Windows package exposes Car/Truck/Bus/Motorcycle rather than
                # the newer aggregate Vehicles label.
                label_names = (
                    "Vehicles",
                    "Car",
                    "Truck",
                    "Bus",
                    "Motorcycle",
                    "Bicycle",
                )
                environment_vehicle_objects = []
                seen_environment_ids = set()
                for label_name in label_names:
                    label = getattr(carla.CityObjectLabel, label_name, None)
                    if label is None:
                        continue
                    for item in world.get_environment_objects(label):
                        item_id = int(item.id)
                        if item_id in seen_environment_ids:
                            continue
                        seen_environment_ids.add(item_id)
                        environment_vehicle_objects.append(item)
                disabled_environment_vehicle_ids = {
                    int(item.id) for item in environment_vehicle_objects
                }
                if disabled_environment_vehicle_ids:
                    world.enable_environment_objects(
                        disabled_environment_vehicle_ids,
                        False,
                    )
                environment_vehicle_objects = []
                print(
                    "[BENCHMARK] disabled baked-in vehicle objects={}".format(
                        len(disabled_environment_vehicle_ids)
                    ),
                    flush=True,
                )
            except Exception as exc:
                print(
                    "[BENCHMARK WARNING] could not disable baked-in vehicles: {}".format(
                        exc
                    ),
                    flush=True,
                )
                environment_vehicle_objects = pdc.collect_static_car_environment_objects(
                    world,
                    cfg=pdc.LIDAR_CONFIG,
                )
        else:
            environment_vehicle_objects = pdc.collect_static_car_environment_objects(
                world,
                cfg=pdc.LIDAR_CONFIG,
            )

        if str(args.scene_mode) == "collection-fixed":
            scene_vehicles = pdc.spawn_parked_vehicles(client, world, bp_lib)
            print(
                "[BENCHMARK] collection-fixed scene: spawned={} baked-in={} "
                "randomized=0".format(
                    len(scene_vehicles),
                    len(environment_vehicle_objects),
                ),
                flush=True,
            )
            if len(scene_vehicles) != 12:
                raise RuntimeError(
                    "collection-fixed scene expected 12 spawned parked vehicles, got {}".format(
                        len(scene_vehicles)
                    )
                )

        vehicle_bp = bp_lib.filter(pdc.VEHICLE_FILTER)[0]
        vehicle = world.spawn_actor(
            vehicle_bp,
            initial_transform(test_slots[0], INITIAL_POSES[0][0], INITIAL_POSES[0][1], args.lane_offset_m),
        )
        vehicle_specs = vehicle_specs_from_actor(vehicle, pdc.LIDAR_CONFIG)
        if str(args.start_pose_protocol) == "reverse-random-six":
            start_obstacle_polygons = (
                pdc.collect_auto_collection_obstacle_polygons(
                    world,
                    vehicle,
                    scene_vehicles,
                    pdc.LIDAR_CONFIG,
                    static_vehicle_objects=environment_vehicle_objects,
                )
            )
            start_pose_validation = resolve_reverse_random_tasks(
                args,
                tasks,
                all_slots,
                vehicle,
                start_obstacle_polygons,
            )
            write_protocol_manifest(
                protocol_path,
                args,
                test_slots,
                full_task_count,
                tasks,
                start_pose_validation=start_pose_validation,
            )
            print(
                "[BENCHMARK] safe reverse starts resolved poses={} "
                "min_boundary_clearance={:.3f}m obstacles={}".format(
                    start_pose_validation["pose_count"],
                    start_pose_validation[
                        "minimum_boundary_clearance_m"
                    ],
                    len(start_obstacle_polygons),
                ),
                flush=True,
            )
            if args.validate_start_poses_only:
                print(
                    "[BENCHMARK] reverse start-pose validation complete: {}".format(
                        protocol_path
                    ),
                    flush=True,
                )
                return 0
        follower = HybridPathFollower(
            vehicle_specs,
            FollowerConfig(
                forward_speed_kmh=float(args.auto_forward_speed_kmh),
                reverse_speed_kmh=float(args.auto_reverse_speed_kmh),
                terminal_speed_kmh=float(args.auto_terminal_speed_kmh),
            ),
        )

        avm_buffers = {name: [None, None, None] for name in CAMERAS}
        for name, (location, rotation) in pdc.AVM_CONFIGS.items():
            camera = pdc.spawn_rgb_camera(
                world,
                bp_lib,
                vehicle,
                carla.Transform(location, rotation),
                int(pdc.AVM_WIDTH),
                int(pdc.AVM_HEIGHT),
                str(pdc.AVM_FOV),
            )
            camera.listen(pdc.make_camera_callback(avm_buffers[name]))
            avm_cameras[name] = camera

        lidar_buffer = {"sample": None}
        lidar_transform = None
        if not args.no_lidar_static:
            lidar_sensor, lidar_transform = live.spawn_static_semantic_lidar(
                world,
                bp_lib,
                vehicle,
                pdc.LIDAR_CONFIG,
            )
            live.set_semantic_lidar_enabled(
                lidar_sensor,
                True,
                live.make_static_semantic_lidar_callback(lidar_buffer),
                lidar_buffer,
            )

        collision_buffer = {"events": [], "last_event": None, "count": 0}
        collision_sensor = world.spawn_actor(
            bp_lib.find("sensor.other.collision"),
            carla.Transform(),
            attach_to=vehicle,
        )
        collision_sensor.listen(pdc.make_collision_callback(collision_buffer))

        test_slots_by_id = {str(slot["slot_id"]): slot for slot in test_slots}
        active_scene_key = None
        total = len(tasks)
        for task_index, task in enumerate(tasks, start=1):
            target_slot = test_slots_by_id[str(task["target_slot_id"])]
            start_transform = carla.Transform(
                carla.Location(
                    x=float(task["initial_x"]),
                    y=float(task["initial_y"]),
                    z=float(pdc.SPAWN_Z),
                ),
                carla.Rotation(yaw=float(task["initial_yaw_deg"])),
            )
            if str(args.scene_mode) == "collection-fixed":
                scene_key = (
                    "collection-fixed",
                    int(task["repeat_index"]),
                    str(task["weather"]),
                )
            else:
                scene_key = (
                    "seeded",
                    int(task["repeat_index"]),
                    str(task["weather"]),
                    str(task["target_slot_id"]),
                    int(task["scene_seed"]),
                )
            if scene_key != active_scene_key:
                # Move the ego out of the parking rows before spawning the next
                # deterministic scene. Otherwise its previous final pose can
                # make an intended parked obstacle fail to spawn.
                teleport_vehicle(vehicle, start_transform)
                world.tick()
                set_weather(world, task["weather"])
                if str(args.scene_mode) == "seeded":
                    destroy_actors(scene_vehicles)
                    scene_vehicles = spawn_scene_vehicles(
                        world,
                        bp_lib,
                        all_slots,
                        target_slot,
                        task["scene_seed"],
                        args.scene_occupancy_probability,
                    )
                active_scene_key = scene_key
                world.tick()

            follower.clear("episode_reset")
            collision_buffer["events"] = []
            collision_buffer["last_event"] = None
            collision_buffer["count"] = 0
            teleport_vehicle(vehicle, start_transform)
            for buffer in avm_buffers.values():
                buffer[:] = [None, None, None]
            lidar_buffer["sample"] = None
            for _ in range(max(1, int(args.warmup_frames))):
                frame = world.tick()
                live.wait_for_camera_frame(frame, avm_buffers, timeout_s=2.0)
            collision_buffer["events"] = []
            collision_buffer["last_event"] = None
            collision_buffer["count"] = 0
            print(
                "[BENCH {:03d}/{:03d} START] repeat={} weather={} target={} "
                "pose={} scene={} radius={}m bearing={}deg boundary={}m gear={}".format(
                    task_index,
                    total,
                    task["repeat_index"],
                    task["weather"],
                    task["target_slot_id"],
                    task["initial_pose_name"],
                    (
                        "collection-fixed"
                        if str(args.scene_mode) == "collection-fixed"
                        else "seed:{}".format(task["scene_seed"])
                    ),
                    (
                        "{:.2f}".format(float(task["initial_radius_m"]))
                        if task.get("initial_radius_m") is not None
                        else "N/A"
                    ),
                    (
                        "{:.1f}".format(
                            float(task["initial_bearing_offset_deg"])
                        )
                        if task.get("initial_bearing_offset_deg") is not None
                        else "N/A"
                    ),
                    (
                        "{:.2f}".format(
                            float(task["initial_boundary_clearance_m"])
                        )
                        if task.get("initial_boundary_clearance_m") is not None
                        else "N/A"
                    ),
                    "R"
                    if int(
                        task.get(
                            "initial_start_direction",
                            args.initial_start_direction,
                        )
                    )
                    < 0
                    else "D",
                ),
                flush=True,
            )

            try:
                prediction, _frame = infer_prediction(
                    args,
                    conn,
                    world,
                    vehicle,
                    avm_buffers,
                    lidar_sensor,
                    lidar_buffer,
                    lidar_transform,
                    scene_vehicles,
                    environment_vehicle_objects,
                )
                inference_time_s = float(prediction.get("latency_ms", 0.0)) / 1000.0
                matched_slot, match_distance = match_target_prediction(
                    prediction,
                    target_slot,
                    vehicle.get_transform(),
                    args.target_match_max_distance_m,
                )
                matched_center = (
                    matched_slot.get("center_xy")
                    if matched_slot is not None
                    else None
                )
                print(
                    "[BENCH {:03d}/{:03d} PERCEPTION] free_slots={} "
                    "target_match_m={} matched_center_ego={}".format(
                        task_index,
                        total,
                        len(prediction.get("free_slots") or []),
                        (
                            "{:.3f}".format(float(match_distance))
                            if match_distance is not None
                            else "N/A"
                        ),
                        matched_center,
                    ),
                    flush=True,
                )
                if (
                    matched_slot is not None
                    and evaluation_mode(args) == "diagnostic_subset"
                ):
                    debug_vehicle = vehicle_config_from_live_specs(vehicle_specs)
                    safety_mask = obstacle_mask_from_prediction(
                        prediction,
                        matched_slot,
                        debug_vehicle,
                        live.BEV_CFG,
                    )
                    physical_mask = obstacle_mask_from_prediction(
                        prediction,
                        matched_slot,
                        debug_vehicle,
                        live.BEV_CFG,
                        lidar_clearance_mode="physical",
                    )
                    np.save(
                        os.path.join(
                            run_dir,
                            "episode_{:03d}_obstacle_safety.npy".format(task_index),
                        ),
                        safety_mask,
                    )
                    np.save(
                        os.path.join(
                            run_dir,
                            "episode_{:03d}_obstacle_physical.npy".format(task_index),
                        ),
                        physical_mask,
                    )
                if matched_slot is None:
                    row = make_timeout_row(
                        task,
                        args,
                        target_slot,
                        vehicle.get_transform(),
                        worker_status,
                        map_name,
                        "target_detection_failure nearest_m={}".format(match_distance),
                        inference_time_s=inference_time_s,
                    )
                else:
                    parking_boundary_polygon_xy = (
                        pdc.world_xy_to_ego_xyz(
                            pdc.parking_lot_polygon_world(),
                            vehicle.get_transform(),
                            z=0.0,
                        )[:, :2].tolist()
                    )
                    plan = live.plan_live_selected_planner(
                        conn,
                        prediction,
                        vehicle_specs=vehicle_specs,
                        bev_cfg=live.BEV_CFG,
                        max_time_s=max(0.01, float(args.hybrid_path_time_ms) / 1000.0),
                        start_direction=int(
                            task.get(
                                "initial_start_direction",
                                args.initial_start_direction,
                            )
                        ),
                        target_slot=matched_slot,
                        forward_speed_kmh=float(args.auto_forward_speed_kmh),
                        reverse_speed_kmh=float(args.auto_reverse_speed_kmh),
                        terminal_speed_kmh=float(args.auto_terminal_speed_kmh),
                        initial_speed_kmh=0.0,
                        parking_boundary_polygon_xy=(
                            parking_boundary_polygon_xy
                        ),
                        planner_algorithm=getattr(
                            args,
                            "parking_planner",
                            PLANNER_HYBRID_ASTAR,
                        ),
                        stochastic_candidates=int(
                            args.rl_ogm_stochastic_candidates
                        ),
                    )
                    planner_time_s = float(plan.get("elapsed_s", 0.0))
                    if evaluation_mode(args) == "diagnostic_subset":
                        with open(
                            os.path.join(
                                run_dir,
                                "episode_{:03d}_plan.json".format(task_index),
                            ),
                            "w",
                        ) as stream:
                            json.dump(
                                {
                                    "matched_slot": matched_slot,
                                    "vehicle_specs": vehicle_specs,
                                    "plan": plan,
                                },
                                stream,
                                indent=2,
                                sort_keys=True,
                                default=json_default,
                            )
                    if not plan.get("trackable"):
                        row = make_timeout_row(
                            task,
                            args,
                            target_slot,
                            vehicle.get_transform(),
                            worker_status,
                            map_name,
                            "planner_failure: {}".format(plan.get("message", "")),
                            inference_time_s=inference_time_s,
                            planner_time_s=planner_time_s,
                            plan=plan,
                        )
                    else:
                        run_result = run_driving_episode(
                            args,
                            world,
                            vehicle,
                            follower,
                            plan,
                            target_slot,
                            all_slots,
                            collision_buffer,
                            prediction=prediction,
                            vehicle_specs=vehicle_specs,
                            parking_boundary_polygon_xy=(
                                parking_boundary_polygon_xy
                            ),
                            lidar_sensor=lidar_sensor,
                            lidar_buffer=lidar_buffer,
                            lidar_transform=lidar_transform,
                            parked_vehicles=scene_vehicles,
                            environment_vehicle_objects=(
                                environment_vehicle_objects
                            ),
                        )
                        planner_time_s += float(
                            run_result.get("replan_planner_time_s", 0.0)
                        )
                        if evaluation_mode(args) == "diagnostic_subset":
                            with open(
                                os.path.join(
                                    run_dir,
                                    "episode_{:03d}_tracking.json".format(
                                        task_index
                                    ),
                                ),
                                "w",
                            ) as stream:
                                json.dump(
                                    run_result.get("tracking_trace", []),
                                    stream,
                                    indent=2,
                                    sort_keys=True,
                                    default=json_default,
                                )
                            with open(
                                os.path.join(
                                    run_dir,
                                    "episode_{:03d}_replans.json".format(
                                        task_index
                                    ),
                                ),
                                "w",
                            ) as stream:
                                json.dump(
                                    run_result.get("replan_attempts", []),
                                    stream,
                                    indent=2,
                                    sort_keys=True,
                                    default=json_default,
                                )
                        row = complete_episode_row(
                            task,
                            args,
                            target_slot,
                            all_slots,
                            vehicle,
                            run_result,
                            inference_time_s,
                            planner_time_s,
                            worker_status,
                            map_name,
                            plan=plan,
                        )
            except Exception as exc:
                row = make_timeout_row(
                    task,
                    args,
                    target_slot,
                    vehicle.get_transform(),
                    worker_status,
                    map_name,
                    "episode_exception: {}".format(exc),
                    collision_events=collision_buffer.get("events", []),
                )
                print("[BENCH ERROR] {}".format(exc), flush=True)

            append_episode_csv(episodes_path, row)
            rows.append(row)
            print(
                "[BENCH {:03d}/{:03d} RESULT] outcome={} duration={:.2f}s pos={:.3f}m yaw={:.3f}deg infer={}".format(
                    task_index,
                    total,
                    row["outcome"],
                    float(row.get("duration_s") or 0.0),
                    float(row.get("position_error_m") or 0.0),
                    float(row.get("orientation_error_deg") or 0.0),
                    row.get("inference_time_s", ""),
                ),
                flush=True,
            )

        summary = summarize_rows(rows)
        write_summary_json(summary_path, summary)
        print("[BENCHMARK COMPLETE]\n{}".format(format_markdown_summary(summary)), flush=True)
        print("[BENCHMARK] episodes={}".format(episodes_path), flush=True)
        print("[BENCHMARK] summary={}".format(summary_path), flush=True)
        return 0
    finally:
        if vehicle is not None:
            try:
                vehicle.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
            except Exception:
                pass
        destroy_actors(scene_vehicles)
        for camera in avm_cameras.values():
            live.destroy_actor(camera)
        live.destroy_actor(lidar_sensor)
        live.destroy_actor(collision_sensor)
        live.destroy_actor(vehicle)
        if world is not None and original_settings is not None:
            if disabled_environment_vehicle_ids:
                try:
                    world.enable_environment_objects(
                        disabled_environment_vehicle_ids,
                        True,
                    )
                except Exception:
                    pass
            world.apply_settings(original_settings)
        if conn is not None:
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


if __name__ == "__main__":
    raise SystemExit(main())
