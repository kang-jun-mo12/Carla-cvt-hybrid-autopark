#!/usr/bin/env python
"""Python 3.7 bridge from live CVT data to the standalone HOPE worker."""

from __future__ import print_function

import math
import time

import numpy as np

from hybrid_astar_8ch_bev import point_in_polygon
from live_cvt_hybrid_astar import (
    _goal_center_candidates,
    _select_reverse_parking_yaw,
    obstacle_mask_from_prediction,
    vehicle_config_from_live_specs,
)
from rl_ogm.collision import FastCollisionChecker


def plan_live_hope_town05(
    connection,
    prediction,
    target_slot,
    vehicle_specs,
    bev_cfg,
    start_rear_pose=None,
    actor_origin_pose=(0.0, 0.0, 0.0),
    semantic_lidar_points_ego=None,
    semantic_lidar_tags=None,
    semantic_lidar_object_ids=None,
    ego_object_id=None,
    dynamic_object_ids=(),
    obstacle_lidar_points_ego=None,
    family="perpendicular_complex",
    stochastic_candidates=4,
    episode_id="live-parking",
    reset_episode=False,
):
    """Return a plan dictionary accepted directly by HybridPathFollower."""

    started = time.perf_counter()
    target = target_slot
    if target is None or bool(target.get("occupied", False)):
        return {"ok": False, "trackable": False, "message": "HOPE requires a selected free slot", "states": []}
    polygon = target.get("polygon_xy") or []
    center = target.get("center_xy") or []
    if len(polygon) < 3 or len(center) < 2:
        return {"ok": False, "trackable": False, "message": "selected slot has invalid geometry", "states": []}

    vehicle = vehicle_config_from_live_specs(vehicle_specs)
    start = (
        vehicle.center_to_rear(vehicle.bbox_center_x, vehicle.bbox_center_y, 0.0)
        if start_rear_pose is None
        else tuple(map(float, start_rear_pose[:3]))
    )
    start_center = vehicle.rear_to_center(*start)
    if str(family).startswith("parallel"):
        slot_axis, _ = _select_reverse_parking_yaw(target, center, start_center[:2])
        candidates = (float(slot_axis), float(slot_axis) + math.pi)
        goal_yaw = min(
            candidates,
            key=lambda value: abs((value - float(start[2]) + math.pi) % (2.0 * math.pi) - math.pi),
        )
    else:
        goal_yaw, _ = _select_reverse_parking_yaw(target, center, start_center[:2])

    safety = obstacle_mask_from_prediction(
        prediction, target, vehicle, bev_cfg, lidar_clearance_mode="safety"
    )
    collision = FastCollisionChecker(safety, vehicle)
    goal_center = None
    goal_rear = None
    for candidate in _goal_center_candidates(center, goal_yaw, vehicle):
        rear = vehicle.center_to_rear(float(candidate[0]), float(candidate[1]), goal_yaw)
        valid, _ = collision.pose_ok(rear)
        inside = all(
            point_in_polygon(corner, polygon, tolerance=1.0e-6)
            for corner in vehicle.corners_from_rear(*rear)
        )
        if valid and inside:
            goal_center, goal_rear = candidate, rear
            break
    if goal_rear is None:
        goal_center = tuple(map(float, center[:2]))
        goal_rear = vehicle.center_to_rear(goal_center[0], goal_center[1], goal_yaw)

    request = {
        "cmd": "hope_town05_plan",
        "scenario_id": "live-frame-{}".format((prediction or {}).get("frame", "unknown")),
        "episode_id": str(episode_id),
        "reset_episode": bool(reset_episode),
        "family": str(family),
        "safety_occupancy": np.asarray(safety, dtype=np.uint8),
        "start_rear_pose": list(start),
        "goal_rear_pose": list(goal_rear),
        "goal_polygon": polygon,
        "actor_origin_pose": list(actor_origin_pose),
        "obstacle_lidar_points_ego": (
            None
            if obstacle_lidar_points_ego is None
            else np.asarray(obstacle_lidar_points_ego, dtype=np.float32)
        ),
        "semantic_lidar_points_ego": (
            None
            if semantic_lidar_points_ego is None
            else np.asarray(semantic_lidar_points_ego, dtype=np.float32)
        ),
        "semantic_lidar_tags": (
            None if semantic_lidar_tags is None else np.asarray(semantic_lidar_tags)
        ),
        "semantic_lidar_object_ids": (
            None
            if semantic_lidar_object_ids is None
            else np.asarray(semantic_lidar_object_ids)
        ),
        "ego_object_id": ego_object_id,
        "dynamic_object_ids": list(map(int, dynamic_object_ids)),
        "stochastic_candidates": int(stochastic_candidates),
    }
    connection.send(request)
    reply = connection.recv()
    if not reply.get("ok"):
        return {
            "ok": False, "trackable": False,
            "message": "HOPE worker error: {}".format(reply.get("error", "unknown")),
            "states": [], "worker_traceback": reply.get("traceback"),
        }
    plan = dict(reply.get("plan") or {})
    states = np.asarray(plan.get("states") or [], dtype=np.float64).reshape((-1, 5))
    valid, clearance = (False, -float("inf"))
    if len(states) >= 2:
        valid, clearance = collision.check_poses(states[:, 0], states[:, 1], states[:, 2])
    plan.update({
        "ok": True,
        "trackable": bool(reply.get("success", False) and valid and len(states) >= 2),
        "planner_kind": "town05_hope_enhanced",
        "planner_algorithm": "hope_town05",
        "planner_display_name": "HOPE-Town05 (SAC+Transformer)",
        "target_slot": target,
        "selected_slot_center_xy": [float(center[0]), float(center[1])],
        "goal_center_xy": [float(goal_center[0]), float(goal_center[1])],
        "goal_yaw_deg": math.degrees(goal_yaw),
        "min_clearance_m": float(clearance),
        "elapsed_s": time.perf_counter() - started,
        "worker_latency_ms": float(reply.get("worker_latency_ms", 0.0)),
        "checkpoint_sha256": reply.get("checkpoint_sha256"),
    })
    if not valid:
        plan["message"] = "HOPE path failed live exact collision validation"
    return plan


__all__ = ["plan_live_hope_town05"]
