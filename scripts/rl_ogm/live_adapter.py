"""Python 3.7 live-process bridge to the Python 3.11 RL-OGM worker."""

from __future__ import annotations

import math
import time

import numpy as np

from hybrid_astar_8ch_bev import (
    build_trajectory_records,
    path_quality_metrics,
    point_in_polygon,
)
from .collision import FastCollisionChecker
from live_cvt_hybrid_astar import (
    _goal_center_candidates,
    _select_reverse_parking_yaw,
    obstacle_mask_from_prediction,
    vehicle_config_from_live_specs,
)


def _terminal_reverse_length(states):
    rows = np.asarray(states, dtype=np.float64)
    length = 0.0
    for index in range(len(rows) - 1, 0, -1):
        if rows[index, 3] >= 0.0 or abs(rows[index, 4]) > 1e-5:
            break
        length += math.hypot(rows[index, 0] - rows[index - 1, 0], rows[index, 1] - rows[index - 1, 1])
    return float(length)


def plan_live_rl_ogm(
    connection,
    prediction,
    target_slot,
    vehicle_specs,
    bev_cfg,
    forward_speed_kmh=7.5,
    reverse_speed_kmh=7.5,
    stochastic_candidates=0,
    start_rear_pose=None,
    goal_yaw_override_deg=None,
):
    started = time.perf_counter()
    target = target_slot
    if target is None or bool(target.get("occupied", False)):
        return {"ok": False, "trackable": False, "message": "RL-OGM requires a selected free slot", "states": []}
    polygon = target.get("polygon_xy") or []
    center = target.get("center_xy") or []
    if len(polygon) < 3 or len(center) < 2:
        return {"ok": False, "trackable": False, "message": "selected slot has invalid geometry", "states": []}

    vehicle = vehicle_config_from_live_specs(vehicle_specs)
    vehicle.forward_speed_limit_kmh = float(forward_speed_kmh)
    vehicle.reverse_speed_limit_kmh = float(reverse_speed_kmh)
    start = (
        vehicle.center_to_rear(vehicle.bbox_center_x, vehicle.bbox_center_y, 0.0)
        if start_rear_pose is None
        else tuple(map(float, start_rear_pose[:3]))
    )
    start_center = vehicle.rear_to_center(*start)
    approach_side = "right" if float(center[1]) < float(start_center[1]) else "left"
    target_range = math.hypot(float(center[0]) - start_center[0], float(center[1]) - start_center[1])
    vehicle.safety_margin = 0.35 if target_range >= 7.5 else (0.25 if approach_side == "right" else 0.18)
    physical = obstacle_mask_from_prediction(
        prediction, target, vehicle, bev_cfg, lidar_clearance_mode="physical"
    )
    safety = obstacle_mask_from_prediction(
        prediction, target, vehicle, bev_cfg, lidar_clearance_mode="safety"
    )
    collision = FastCollisionChecker(safety, vehicle)
    if goal_yaw_override_deg is None:
        goal_yaw, yaw_info = _select_reverse_parking_yaw(target, center, start_center[:2])
    else:
        goal_yaw = math.radians(float(goal_yaw_override_deg))
        yaw_info = {"reverse_parking_enforced": True, "goal_yaw_override_deg": float(goal_yaw_override_deg)}
    goal_center = None
    goal_rear = None
    for candidate in _goal_center_candidates(center, goal_yaw, vehicle):
        rear = vehicle.center_to_rear(float(candidate[0]), float(candidate[1]), goal_yaw)
        valid, _ = collision.pose_ok(rear)
        inside = all(point_in_polygon(corner, polygon, tolerance=1e-6) for corner in vehicle.corners_from_rear(*rear))
        if valid and inside:
            goal_center = candidate
            goal_rear = rear
            break
    if goal_rear is None:
        goal_center = tuple(map(float, center[:2]))
        goal_rear = vehicle.center_to_rear(goal_center[0], goal_center[1], goal_yaw)

    observed = prediction.get("lidar_observed_mask")
    if observed is None:
        observed = np.ones_like(np.asarray(physical, dtype=np.uint8))
    observed = np.asarray(observed, dtype=np.uint8)
    if observed.ndim == 3:
        observed = observed[0]
    request = {
        "cmd": "rl_ogm_plan",
        "scenario_id": "live-frame-{}".format(prediction.get("frame", "unknown")),
        "physical_occupancy": np.asarray(physical, dtype=np.uint8),
        "safety_occupancy": np.asarray(safety, dtype=np.uint8),
        "observed_space": np.asarray(observed, dtype=np.uint8),
        "start_rear_pose": list(start),
        "goal_rear_pose": list(goal_rear),
        "goal_polygon": polygon,
        "stochastic_candidates": int(stochastic_candidates),
        "vehicle_config": {
            key: getattr(vehicle, key)
            for key in vehicle.__dataclass_fields__
        },
    }
    connection.send(request)
    reply = connection.recv()
    if not reply.get("ok"):
        return {
            "ok": False,
            "trackable": False,
            "message": "RL-OGM worker error: {}".format(reply.get("error", "unknown")),
            "states": [],
            "worker_traceback": reply.get("traceback"),
        }
    states = np.asarray(reply.get("states") or [], dtype=np.float64).reshape((-1, 5))
    valid = False
    clearance = -float("inf")
    if len(states) >= 2:
        valid, clearance = collision.check_poses(states[:, 0], states[:, 1], states[:, 2])
    trackable = bool(reply.get("success", False) and valid and len(states) >= 2)
    centers = [vehicle.rear_to_center(float(row[0]), float(row[1]), float(row[2]))[:2] for row in states]
    trajectory = build_trajectory_records(states, vehicle) if len(states) else []
    quality = path_quality_metrics(states, vehicle)
    metadata = dict(reply.get("metadata") or {})
    return {
        "ok": True,
        "trackable": trackable,
        "planner_kind": "rl_ogm_sac_rs_static",
        "planner_algorithm": "rl_ogm",
        "planner_display_name": "RL-OGM (SAC+RS)",
        "planner_diagnostics": metadata,
        "parking_mode": "reverse_only",
        "reference_point": "rear_axle",
        "message": reply.get("message", "RL-OGM result"),
        "path_xy": [[float(x), float(y)] for x, y in centers],
        "rear_path_xy": states[:, :2].tolist() if len(states) else [],
        "states": states.tolist(),
        "trajectory": trajectory,
        "trajectory_profile": {"source": "rl_ogm_exact_bicycle", "simulation_hz": vehicle.simulation_hz},
        "target_slot": target,
        "selected_slot_center_xy": [float(center[0]), float(center[1])],
        "goal_center_xy": [float(goal_center[0]), float(goal_center[1])],
        "goal_yaw_deg": math.degrees(goal_yaw),
        "path_length_m": float(quality.get("path_length_m", 0.0)),
        "final_reverse_length_m": _terminal_reverse_length(states),
        "terminal_dock": (metadata.get("connector") or {}),
        "min_clearance_m": float(clearance),
        "tracking_safety_margin_m": float(vehicle.safety_margin),
        "vehicle_specs": dict(vehicle_specs or {}),
        "path_quality": quality,
        "elapsed_s": float(time.perf_counter() - started),
        "planning_budget_s": None,
        "worker_latency_ms": float(reply.get("worker_latency_ms", 0.0)),
        "checkpoint_sha256": reply.get("checkpoint_sha256"),
        **yaw_info
    }
