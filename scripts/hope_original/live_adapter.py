#!/usr/bin/env python
"""Python 3.7 bridge from live CVT data to original-HOPE worker planning."""

from __future__ import print_function

import math
import time

import numpy as np
import reeds_shepp_path as rs

from hybrid_astar_8ch_bev import (
    angle_error,
    build_trajectory_records,
    path_quality_metrics,
    point_in_polygon,
    polygon_long_axis_yaw,
    wrap_pi,
)
from live_cvt_hybrid_astar import (
    _goal_center_candidates,
    _select_reverse_parking_yaw,
    obstacle_mask_from_prediction,
    vehicle_config_from_live_specs,
)
from rl_ogm.collision import ExactRasterFootprintCollisionChecker


# The live CVT grid has a 0.10 m cell size.  Requiring every Tesla corner to
# lie inside the detected slot with zero geometric tolerance rejects otherwise
# valid HOPE RS suffixes for one- or two-cell perception/raster differences.
# Keep the deployment containment gate, but make its tolerance explicit and
# commensurate with the sensor representation.
LIVE_SLOT_BOUNDARY_TOLERANCE_M = 0.20

# The released 2-D simulator can execute the exact action without controller
# error.  CARLA cannot: the 0.10 m raster, CVT box jitter and the low-level
# follower all need a small deployment reserve.  Taper it only in the final
# slot so tight but physically valid parking remains possible.
LIVE_APPROACH_CLEARANCE_M = 0.15
LIVE_TERMINAL_CLEARANCE_M = 0.05
LIVE_CLEARANCE_TAPER_DISTANCE_M = 1.50
LIVE_CLEARANCE_ESCAPE_GAIN_M = 0.05
LIVE_CLEARANCE_ESCAPE_DIP_M = 0.02


def _validate_exact_live_path(collision, states):
    """The 18:54 deployment gate: exact body/raster collision only."""

    rows = np.asarray(states, dtype=np.float64)
    rows = rows.reshape((-1, rows.shape[-1])) if rows.size else np.empty((0, 5))
    if len(rows) < 2 or rows.shape[1] < 3:
        return False, -float("inf")
    return collision.check_poses(rows[:, 0], rows[:, 1], rows[:, 2])

# CARLA CityObjectLabel IDs that can represent a solid object.  Road, lane,
# sidewalk, ground, terrain, sky and water are intentionally absent.
LIVE_LIDAR_SOLID_TAGS = (
    1,
    2,
    3,
    4,
    5,
    9,
    10,
    11,
    12,
    15,
    16,
    17,
    18,
    19,
    20,
)


def _required_live_clearance(pose, goal_rear):
    if goal_rear is None:
        return float(LIVE_APPROACH_CLEARANCE_M)
    distance = math.hypot(
        float(pose[0]) - float(goal_rear[0]),
        float(pose[1]) - float(goal_rear[1]),
    )
    ratio = min(
        1.0,
        max(0.0, distance / float(LIVE_CLEARANCE_TAPER_DISTANCE_M)),
    )
    return float(
        LIVE_TERMINAL_CLEARANCE_M
        + ratio * (LIVE_APPROACH_CLEARANCE_M - LIVE_TERMINAL_CLEARANCE_M)
    )


def _validate_live_path_clearance(collision, states, goal_rear=None):
    """Validate physical collision and the CARLA deployment clearance reserve.

    A start pose may already be closer than the reserve.  In that case a
    monotonic escape action is permitted, while an action that consumes still
    more clearance is rejected.  This is important when HOPE must reverse away
    from a close front vehicle instead of becoming permanently trapped.
    """

    rows = np.asarray(states, dtype=np.float64)
    rows = rows.reshape((-1, rows.shape[-1])) if rows.size else np.empty((0, 5))
    if len(rows) < 2 or rows.shape[1] < 3:
        return False, -float("inf"), {
            "deployment_clearance_valid": False,
            "deployment_clearance_reason": "path_too_short",
            "first_clearance_violation_index": None,
        }

    clearances = []
    for row in rows:
        pose_safe, clearance = collision.pose_ok(row[:3])
        clearances.append(float(clearance))
        if not pose_safe:
            return False, float(min(clearances)), {
                "deployment_clearance_valid": False,
                "deployment_clearance_reason": "physical_collision",
                "first_clearance_violation_index": int(len(clearances) - 1),
                "deployment_clearance_escape": False,
            }

    requirements = [
        _required_live_clearance(row, goal_rear) for row in rows
    ]
    violations = [
        index
        for index, (clearance, required) in enumerate(
            zip(clearances, requirements)
        )
        if clearance + 1.0e-9 < required
    ]
    escape = False
    if violations and clearances[0] < requirements[0]:
        escape = bool(
            clearances[-1]
            >= clearances[0] + float(LIVE_CLEARANCE_ESCAPE_GAIN_M)
            and min(clearances)
            >= clearances[0] - float(LIVE_CLEARANCE_ESCAPE_DIP_M)
        )
    valid = bool(not violations or escape)
    return valid, float(min(clearances)), {
        "deployment_clearance_valid": bool(valid),
        "deployment_clearance_reason": (
            "clear"
            if not violations
            else "escaping_close_start"
            if escape
            else "clearance_reserve_violation"
        ),
        "deployment_clearance_escape": bool(escape),
        "deployment_approach_clearance_m": float(
            LIVE_APPROACH_CLEARANCE_M
        ),
        "deployment_terminal_clearance_m": float(
            LIVE_TERMINAL_CLEARANCE_M
        ),
        "minimum_required_clearance_m": float(min(requirements)),
        "maximum_required_clearance_m": float(max(requirements)),
        "first_clearance_violation_index": (
            int(violations[0]) if violations and not escape else None
        ),
        "start_clearance_m": float(clearances[0]),
        "end_clearance_m": float(clearances[-1]),
    }


def live_static_lidar_emergency_stop(
    points_ego,
    semantic_tags,
    command,
    speed_kmh,
    vehicle_specs,
    goal_distance_m=None,
    min_points=2,
):
    """Return a direction-aware 20 Hz fail-safe for nearby solid objects.

    This consumes the raw synchronized semantic-LiDAR sample rather than the
    CVT occupancy, so it remains independent of the 2 Hz policy/action cycle
    and of any ego-mask cleanup used to render HOPE's observation.
    """

    points = np.asarray(points_ego, dtype=np.float32)
    tags = np.asarray(semantic_tags, dtype=np.int32).reshape(-1)
    count = min(len(points) if points.ndim == 2 else 0, len(tags))
    if count <= 0 or points.shape[1] < 3:
        return {
            "stop": False,
            "reason": "no_synchronized_solid_lidar",
            "point_count": 0,
            "minimum_gap_m": float("inf"),
        }
    points = points[:count]
    tags = tags[:count]
    specs = dict(vehicle_specs or {})
    half_length = float(specs.get("half_length", 2.39588975))
    half_width = float(specs.get("half_width", 1.081725))
    center_x = float(specs.get("bbox_center_x", 0.0))
    center_y = float(specs.get("bbox_center_y", 0.0))
    direction = -1.0 if bool((command or {}).get("reverse", False)) else 1.0
    leading_face_x = center_x + direction * half_length
    speed_mps = max(0.0, float(speed_kmh) / 3.6)
    if goal_distance_m is None:
        goal_ratio = 1.0
    else:
        goal_ratio = min(1.0, max(0.0, float(goal_distance_m) / 1.50))
    base_clearance = 0.12 + 0.18 * goal_ratio
    # 0.10 s sensing/control allowance plus a conservative 5 m/s^2 stop.
    stop_distance = (
        base_clearance
        + 0.10 * speed_mps
        + speed_mps * speed_mps / 10.0
    )
    steering = abs(float((command or {}).get("steer", 0.0)))
    lateral_limit = half_width + 0.20 + 0.35 * min(1.0, steering)
    longitudinal_gap = direction * (points[:, 0] - leading_face_x)
    lateral = np.abs(points[:, 1] - center_y)
    solid = np.isin(tags, np.asarray(LIVE_LIDAR_SOLID_TAGS, dtype=np.int32))
    candidate = (
        solid
        & (points[:, 2] >= 0.08)
        & (points[:, 2] <= 2.80)
        & (longitudinal_gap >= -0.05)
        & (longitudinal_gap <= float(stop_distance))
        & (lateral <= float(lateral_limit))
    )
    candidate_count = int(np.count_nonzero(candidate))
    minimum_gap = (
        float(np.min(longitudinal_gap[candidate]))
        if candidate_count
        else float("inf")
    )
    stop = bool(candidate_count >= max(1, int(min_points)))
    return {
        "stop": stop,
        "reason": (
            "solid_object_inside_directional_stopping_envelope"
            if stop
            else "clear"
        ),
        "point_count": candidate_count,
        "minimum_gap_m": minimum_gap,
        "stopping_envelope_m": float(stop_distance),
        "lateral_envelope_m": float(lateral_limit),
        "direction": "reverse" if direction < 0.0 else "forward",
    }


def _vehicle_inside_slot(vehicle, rear_pose, polygon, tolerance=0.0):
    return all(
        point_in_polygon(corner, polygon, tolerance=float(tolerance))
        for corner in vehicle.corners_from_rear(*rear_pose)
    )


def _select_collision_free_goal(center, goal_yaw, vehicle, collision, polygon):
    """Select a goal while separating CVT boundary noise from real collisions."""

    attempts = []
    for index, candidate in enumerate(_goal_center_candidates(center, goal_yaw, vehicle)):
        rear = vehicle.center_to_rear(float(candidate[0]), float(candidate[1]), goal_yaw)
        collision_free, clearance = collision.pose_ok(rear)
        inside_strict = _vehicle_inside_slot(
            vehicle, rear, polygon, tolerance=1.0e-6
        )
        inside_cvt_tolerance = _vehicle_inside_slot(
            vehicle,
            rear,
            polygon,
            tolerance=LIVE_SLOT_BOUNDARY_TOLERANCE_M,
        )
        attempts.append(
            {
                "candidate_index": int(index),
                "center_xy": [float(candidate[0]), float(candidate[1])],
                "collision_free": bool(collision_free),
                "clearance_m": float(clearance),
                "inside_slot_strict": bool(inside_strict),
                "inside_slot_cvt_tolerance": bool(inside_cvt_tolerance),
            }
        )
        # Slot containment allows only the CVT raster/perception tolerance.
        # Collision validation remains exact and is never relaxed here.
        if collision_free and inside_cvt_tolerance:
            return (
                tuple(map(float, candidate[:2])),
                tuple(map(float, rear[:3])),
                attempts,
            )
    return None, None, attempts


def _goal_candidate_diagnostics(attempts):
    return {
        "goal_candidate_count": int(len(attempts)),
        "goal_collision_free_candidates": int(
            sum(bool(item["collision_free"]) for item in attempts)
        ),
        "goal_inside_strict_candidates": int(
            sum(bool(item["inside_slot_strict"]) for item in attempts)
        ),
        "goal_inside_cvt_tolerance_candidates": int(
            sum(bool(item["inside_slot_cvt_tolerance"]) for item in attempts)
        ),
        "slot_boundary_tolerance_m": float(LIVE_SLOT_BOUNDARY_TOLERANCE_M),
        "goal_candidate_attempts": list(attempts),
        "collision_validation": "exact_vehicle_obb_vs_occupied_cells",
        "collision_footprint_margin_m": 0.0,
    }


def validate_live_hope_rs_path(
    prediction,
    target_slot,
    vehicle_specs,
    bev_cfg,
    remaining_states,
):
    """Revalidate a latched RS suffix against a fresh CVT/LiDAR occupancy."""

    started = time.perf_counter()
    rows = np.asarray(
        [] if remaining_states is None else remaining_states,
        dtype=np.float64,
    )
    if rows.size == 0:
        return {
            "safe": False,
            "message": "latched RS suffix has no remaining states",
            "cvt_frame": (prediction or {}).get("frame"),
            "checked_pose_count": 0,
            "first_collision_index": None,
            "minimum_clearance_m": -float("inf"),
            "elapsed_ms": 1000.0 * float(time.perf_counter() - started),
        }
    rows = rows.reshape((-1, rows.shape[-1]))
    if rows.shape[1] < 3:
        return {
            "safe": False,
            "message": "latched RS suffix states have invalid geometry",
            "cvt_frame": (prediction or {}).get("frame"),
            "checked_pose_count": int(len(rows)),
            "first_collision_index": None,
            "minimum_clearance_m": -float("inf"),
            "elapsed_ms": 1000.0 * float(time.perf_counter() - started),
        }

    target = target_slot or {}
    vehicle = vehicle_config_from_live_specs(vehicle_specs)
    safety = obstacle_mask_from_prediction(
        prediction or {},
        target,
        vehicle,
        bev_cfg,
        lidar_clearance_mode="safety",
        legacy_hope_ego_cleanup=True,
    )
    collision = ExactRasterFootprintCollisionChecker(safety, vehicle)
    safe, minimum_clearance, clearance_diagnostics = (
        _validate_live_path_clearance(
            collision,
            rows,
            goal_rear=rows[-1, :3],
        )
    )
    first_collision_index = clearance_diagnostics.get(
        "first_clearance_violation_index"
    )
    path_length = 0.0
    if len(rows) >= 2:
        path_length = float(
            np.hypot(
                np.diff(rows[:, 0]),
                np.diff(rows[:, 1]),
            ).sum()
        )
    return {
        "safe": bool(safe),
        "message": (
            "fresh CVT/LiDAR confirms the remaining RS suffix and clearance"
            if safe
            else "fresh CVT/LiDAR blocks the remaining RS suffix or reserve"
        ),
        "cvt_frame": (prediction or {}).get("frame"),
        "checked_pose_count": int(len(rows)),
        "checked_path_length_m": float(path_length),
        "first_collision_index": first_collision_index,
        "minimum_clearance_m": float(minimum_clearance),
        "collision_validation": "exact_vehicle_obb_vs_fresh_cvt_lidar_cells",
        "elapsed_ms": 1000.0 * float(time.perf_counter() - started),
        **clearance_diagnostics
    }


def _terminal_reverse_length(states):
    rows = np.asarray(states, dtype=np.float64)
    length = 0.0
    for index in range(len(rows) - 1, 0, -1):
        if rows[index, 3] >= 0.0:
            break
        length += math.hypot(
            rows[index, 0] - rows[index - 1, 0],
            rows[index, 1] - rows[index - 1, 1],
        )
    return float(length)


def _append_precision_terminal_tail(
    states,
    goal_rear,
    vehicle,
    collision,
    goal_polygon=None,
):
    """Append a tiny, exact-goal RS tail after HOPE's 95% arrival gate.

    Original HOPE intentionally stops its simulated suffix as soon as target
    box overlap exceeds 95%.  That is a correct success condition, but the
    corresponding pose can still be a few centimetres off the slot centre.
    This helper is deliberately unavailable during the learned-policy horizon
    and normal RS approach.  It accepts only a short, same-gear, collision-free
    connector from the already-arrived pose to the exact selected goal.  A
    small forward/reverse correction is permitted because a car cannot change
    yaw in place, but every correction pose must stay inside the selected slot
    envelope and remain collision-free.
    """

    rows = np.asarray(states, dtype=np.float64)
    rows = (
        rows.reshape((-1, rows.shape[-1]))
        if rows.size
        else np.empty((0, 5), dtype=np.float64)
    )
    diagnostics = {
        "precision_tail_appended": False,
        "precision_tail_start_index": None,
        "precision_tail_pose_count": 0,
        "precision_tail_length_m": 0.0,
        "precision_tail_reason": "not_evaluated",
    }
    if len(rows) < 2 or rows.shape[1] < 5:
        diagnostics["precision_tail_reason"] = "path_too_short"
        return rows, diagnostics

    goal = np.asarray(goal_rear[:3], dtype=np.float64)
    start = rows[-1, :3]
    position_error = float(np.hypot(*(start[:2] - goal[:2])))
    yaw_error = abs(wrap_pi(float(start[2] - goal[2])))
    diagnostics.update(
        {
            "precision_tail_initial_position_error_m": position_error,
            "precision_tail_initial_yaw_error_deg": math.degrees(yaw_error),
        }
    )
    if position_error <= 0.03 and yaw_error <= math.radians(0.75):
        diagnostics["precision_tail_reason"] = "already_exact"
        return rows, diagnostics
    if position_error > 0.45 or yaw_error > math.radians(8.0):
        diagnostics["precision_tail_reason"] = "outside_final_alignment_gate"
        return rows, diagnostics

    terminal_direction = 1 if float(rows[-1, 3]) >= 0.0 else -1
    candidates = rs.calc_paths(
        start,
        goal,
        vehicle.max_curvature,
        step_size=0.05,
        max_length_m=1.20,
        max_steer=vehicle.max_steer,
    )
    ranked = rs.sorted_paths(
        candidates,
        reverse_multiplier=1.0,
        gear_switch_cost=4.0,
        steer_cost=0.10,
        steer_change_cost=0.35,
    )
    polygon = np.asarray(
        [] if goal_polygon is None else goal_polygon,
        dtype=np.float64,
    ).reshape((-1, 2))
    accepted = []
    for path in ranked:
        if float(path.total_length) > 1.20 or len(path.x) < 2:
            continue
        directions = np.where(
            np.asarray(path.directions, dtype=np.int8) >= 0,
            1,
            -1,
        )
        moving_directions = directions[1:] if len(directions) > 1 else directions
        if not len(moving_directions):
            continue
        internal_switches = int(
            np.count_nonzero(
                moving_directions[1:] != moving_directions[:-1]
            )
        )
        entry_switch = int(moving_directions[0] != terminal_direction)
        total_switches = int(entry_switch + internal_switches)
        # Two controlled changes are enough for the tiny yaw correction that
        # remains after 95% overlap.  Reject longer parking shuffles.
        if total_switches > 2:
            continue
        tail = np.column_stack(
            (
                np.asarray(path.x, dtype=np.float64),
                np.asarray(path.y, dtype=np.float64),
                np.asarray(path.yaw, dtype=np.float64),
                directions.astype(np.float64),
                np.asarray(path.steers, dtype=np.float64),
            )
        )
        combined = np.vstack((rows, tail[1:]))
        valid, clearance = _validate_exact_live_path(collision, combined)
        if not valid:
            continue
        if len(polygon) >= 3 and not all(
            _vehicle_inside_slot(
                vehicle,
                row[:3],
                polygon,
                tolerance=LIVE_SLOT_BOUNDARY_TOLERANCE_M,
            )
            for row in tail
        ):
            continue
        score = (
            float(path.total_length)
            + 0.35 * float(total_switches)
            + 0.10 * abs(
            float(tail[1, 4]) - float(rows[-1, 4])
        )
        )
        accepted.append(
            (
                score,
                combined,
                path,
                float(clearance),
                total_switches,
                bool(entry_switch),
            )
        )

    if not accepted:
        diagnostics["precision_tail_reason"] = (
            "no_short_slot-contained_collision-free_tail"
        )
        return rows, diagnostics

    (
        _score,
        combined,
        path,
        clearance,
        gear_switches,
        entry_gear_change,
    ) = min(accepted, key=lambda item: item[0])
    start_index = int(len(rows) - 1)
    diagnostics.update(
        {
            "precision_tail_appended": True,
            "precision_tail_start_index": start_index,
            "precision_tail_pose_count": int(len(combined) - len(rows)),
            "precision_tail_length_m": float(path.total_length),
            "precision_tail_minimum_clearance_m": float(clearance),
            "precision_tail_gear_switches": int(gear_switches),
            "precision_tail_entry_gear_change": bool(entry_gear_change),
            "precision_tail_reason": (
                "exact_slot-contained_collision-free_tail_validated"
            ),
        }
    )
    return combined, diagnostics


def _goal_yaw_for_selected_slot(target, start_yaw, center, start_center):
    """Keep parallel-slot heading aligned with the current vehicle heading."""

    axis = polygon_long_axis_yaw(target.get("polygon_xy") or [])
    axes = (wrap_pi(axis), wrap_pi(axis + math.pi))
    aligned = min(axes, key=lambda value: angle_error(value, float(start_yaw)))
    if angle_error(aligned, float(start_yaw)) <= math.radians(45.0):
        return float(aligned), {
            "parking_geometry": "parallel",
            "goal_heading_rule": "slot_axis_nearest_start_heading",
        }
    goal_yaw, details = _select_reverse_parking_yaw(
        target,
        center,
        start_center,
    )
    output = dict(details or {})
    output.update(
        {
            "parking_geometry": "perpendicular_or_diagonal",
            "goal_heading_rule": "reverse_entry_orientation",
        }
    )
    return float(goal_yaw), output


def _failed(message, target=None, **extra):
    result = {
        "ok": False,
        "trackable": False,
        "planner_kind": "hope_original_pygame_tesla",
        "planner_algorithm": "hope_sac",
        "planner_display_name": "HOPE Original (SAC+RS)",
        "message": str(message),
        "states": [],
        "path_xy": [],
        "rear_path_xy": [],
        "target_slot": target,
    }
    result.update(extra)
    return result


def plan_live_hope_original(
    connection,
    prediction,
    target_slot,
    vehicle_specs,
    bev_cfg,
    forward_speed_kmh=7.5,
    reverse_speed_kmh=7.5,
    stochastic_candidates=3,
    start_rear_pose=None,
    goal_yaw_override_deg=None,
    max_time_s=4.0,
):
    """Return a collision-validated plan accepted by HybridPathFollower."""

    started = time.perf_counter()
    target = target_slot
    if target is None or bool(target.get("occupied", False)):
        return _failed("HOPE requires a selected free slot", target)
    polygon = np.asarray(target.get("polygon_xy") or [], dtype=np.float64).reshape((-1, 2))
    center = np.asarray(target.get("center_xy") or [], dtype=np.float64).reshape(-1)
    if len(polygon) < 3 or len(center) < 2:
        return _failed("selected slot has invalid geometry", target)

    vehicle = vehicle_config_from_live_specs(vehicle_specs)
    vehicle.forward_speed_limit_kmh = float(forward_speed_kmh)
    vehicle.reverse_speed_limit_kmh = float(reverse_speed_kmh)
    start = (
        vehicle.center_to_rear(vehicle.bbox_center_x, vehicle.bbox_center_y, 0.0)
        if start_rear_pose is None
        else tuple(map(float, start_rear_pose[:3]))
    )
    start_center = vehicle.rear_to_center(*start)
    if goal_yaw_override_deg is None:
        goal_yaw, yaw_info = _goal_yaw_for_selected_slot(
            target,
            start[2],
            center,
            start_center[:2],
        )
    else:
        goal_yaw = math.radians(float(goal_yaw_override_deg))
        yaw_info = {
            "goal_heading_rule": "online_replan_preserved_heading",
            "goal_yaw_override_deg": float(goal_yaw_override_deg),
        }

    safety = obstacle_mask_from_prediction(
        prediction,
        target,
        vehicle,
        bev_cfg,
        lidar_clearance_mode="safety",
        legacy_hope_ego_cleanup=True,
    )
    collision = ExactRasterFootprintCollisionChecker(safety, vehicle)
    goal_center, goal_rear, goal_attempts = _select_collision_free_goal(
        center, goal_yaw, vehicle, collision, polygon
    )
    goal_diagnostics = _goal_candidate_diagnostics(goal_attempts)
    if goal_rear is None:
        return _failed(
            "selected CVT slot cannot contain a collision-free Tesla target box",
            target,
            goal_yaw_deg=math.degrees(goal_yaw),
            planner_diagnostics=goal_diagnostics,
        )

    request = {
        "cmd": "hope_original_plan",
        "scenario_id": "live-frame-{}".format((prediction or {}).get("frame", "unknown")),
        "safety_occupancy": np.asarray(safety, dtype=np.uint8),
        "start_rear_pose": list(start),
        "goal_rear_pose": list(goal_rear),
        "goal_polygon": polygon.tolist(),
        "bev_config": dict(bev_cfg or {}),
        "vehicle_specs": dict(vehicle_specs or {}),
        "stochastic_candidates": int(stochastic_candidates),
    }
    connection.send(request)
    reply = connection.recv()
    if not reply.get("ok"):
        return _failed(
            "HOPE worker error: {}".format(reply.get("error", "unknown")),
            target,
            worker_traceback=reply.get("traceback"),
        )

    states = np.asarray(reply.get("states") or [], dtype=np.float64)
    if states.size:
        states = states.reshape((-1, 5))
    else:
        states = np.empty((0, 5), dtype=np.float64)
    path_valid = False
    minimum_clearance = -float("inf")
    clearance_diagnostics = {}
    final_inside_strict = False
    final_inside = False
    if len(states) >= 2:
        path_valid, minimum_clearance, clearance_diagnostics = (
            _validate_live_path_clearance(
                collision,
                states,
                goal_rear=goal_rear,
            )
        )
        final_pose = (
            float(states[-1, 0]),
            float(states[-1, 1]),
            float(states[-1, 2]),
        )
        final_inside_strict = _vehicle_inside_slot(
            vehicle, final_pose, polygon, tolerance=1.0e-6
        )
        final_inside = _vehicle_inside_slot(
            vehicle,
            final_pose,
            polygon,
            tolerance=LIVE_SLOT_BOUNDARY_TOLERANCE_M,
        )
    success = bool(reply.get("success", False))
    trackable = bool(success and path_valid and final_inside and len(states) >= 2)
    centers = [
        vehicle.rear_to_center(float(row[0]), float(row[1]), float(row[2]))[:2]
        for row in states
    ]
    trajectory = list(reply.get("trajectory") or [])
    if len(trajectory) != len(states):
        trajectory = build_trajectory_records(states, vehicle) if len(states) else []
    quality = path_quality_metrics(states, vehicle)
    diagnostics = dict(reply.get("metadata") or {})
    diagnostics.update(goal_diagnostics)
    diagnostics.update(clearance_diagnostics)
    diagnostics.update(
        {
            "final_inside_slot_strict": bool(final_inside_strict),
            "final_inside_slot": bool(final_inside),
        }
    )
    message = str(reply.get("message", "original HOPE result"))
    if success and not path_valid:
        message = "HOPE path failed CARLA safety-mask collision validation"
    elif success and not final_inside:
        message = "HOPE final Tesla box is not fully inside the selected slot"
    result = {
        "ok": True,
        "trackable": trackable,
        "planner_kind": "hope_original_pygame_tesla",
        "planner_algorithm": "hope_sac",
        "planner_display_name": "HOPE Original (SAC+RS)",
        "planner_diagnostics": diagnostics,
        "parking_mode": "policy_plus_rs_suffix",
        "reference_point": "rear_axle",
        "message": message,
        "path_xy": [[float(x), float(y)] for x, y in centers],
        "rear_path_xy": states[:, :2].tolist() if len(states) else [],
        "states": states.tolist(),
        "trajectory": trajectory,
        "trajectory_profile": {
            "source": "original_hope_tactics2d_20hz",
            "simulation_hz": 20.0,
            "policy_decision_dt_s": 0.5,
        },
        "target_slot": target,
        "selected_slot_center_xy": [float(center[0]), float(center[1])],
        "goal_center_xy": [float(goal_center[0]), float(goal_center[1])],
        "goal_yaw_deg": math.degrees(goal_yaw),
        "path_length_m": float(quality.get("path_length_m", 0.0)),
        "final_reverse_length_m": _terminal_reverse_length(states),
        "terminal_dock": {
            "mode": "original_hope_reeds_shepp_suffix",
            "rs_decisions": int(diagnostics.get("rs_decisions", 0)),
            "rs_usage_rate": float(diagnostics.get("rs_usage_rate", 0.0)),
        },
        "min_clearance_m": float(minimum_clearance),
        "tracking_safety_margin_m": float(vehicle.safety_margin),
        "vehicle_specs": dict(vehicle_specs or {}),
        "path_quality": quality,
        "elapsed_s": float(time.perf_counter() - started),
        "planning_budget_s": float(max_time_s),
        "worker_latency_ms": float(reply.get("worker_latency_ms", 0.0)),
        "checkpoint_sha256": reply.get("checkpoint_sha256"),
    }
    result.update(yaw_info)
    return result


def decide_live_hope_original(
    connection,
    prediction,
    target_slot,
    vehicle_specs,
    bev_cfg,
    forward_speed_kmh=7.5,
    reverse_speed_kmh=7.5,
    start_rear_pose=None,
    goal_yaw_override_deg=None,
    decision_index=0,
    deterministic=False,
    render_start_rear_pose=None,
    trajectory_history=None,
    allow_rs=None,
):
    """Generate one 0.5 s HOPE action or a freshly validated RS suffix."""

    started = time.perf_counter()
    target = target_slot
    if target is None or bool(target.get("occupied", False)):
        return _failed("HOPE live mode requires a selected free slot", target)
    polygon = np.asarray(target.get("polygon_xy") or [], dtype=np.float64).reshape((-1, 2))
    center = np.asarray(target.get("center_xy") or [], dtype=np.float64).reshape(-1)
    if len(polygon) < 3 or len(center) < 2:
        return _failed("selected live HOPE slot has invalid geometry", target)

    vehicle = vehicle_config_from_live_specs(vehicle_specs)
    vehicle.forward_speed_limit_kmh = float(forward_speed_kmh)
    vehicle.reverse_speed_limit_kmh = float(reverse_speed_kmh)
    start = (
        vehicle.center_to_rear(vehicle.bbox_center_x, vehicle.bbox_center_y, 0.0)
        if start_rear_pose is None
        else tuple(map(float, start_rear_pose[:3]))
    )
    start_center = vehicle.rear_to_center(*start)
    if goal_yaw_override_deg is None:
        goal_yaw, yaw_info = _goal_yaw_for_selected_slot(
            target,
            start[2],
            center,
            start_center[:2],
        )
    else:
        goal_yaw = math.radians(float(goal_yaw_override_deg))
        yaw_info = {
            "goal_heading_rule": "live_world_goal_reprojected",
            "goal_yaw_override_deg": float(goal_yaw_override_deg),
        }

    safety = obstacle_mask_from_prediction(
        prediction,
        target,
        vehicle,
        bev_cfg,
        lidar_clearance_mode="safety",
        legacy_hope_ego_cleanup=True,
    )
    collision = ExactRasterFootprintCollisionChecker(safety, vehicle)
    goal_center, goal_rear, goal_attempts = _select_collision_free_goal(
        center, goal_yaw, vehicle, collision, polygon
    )
    goal_diagnostics = _goal_candidate_diagnostics(goal_attempts)
    if goal_rear is None:
        return _failed(
            "fresh CVT frame has no collision-free Tesla goal box inside the selected slot",
            target,
            goal_yaw_deg=math.degrees(goal_yaw),
            planner_diagnostics=goal_diagnostics,
        )

    request = {
        "cmd": "hope_original_decide",
        "scenario_id": "live-frame-{}".format((prediction or {}).get("frame", "unknown")),
        "safety_occupancy": np.asarray(safety, dtype=np.uint8),
        "start_rear_pose": list(start),
        "goal_rear_pose": list(goal_rear),
        "goal_polygon": polygon.tolist(),
        "bev_config": dict(bev_cfg or {}),
        "vehicle_specs": dict(vehicle_specs or {}),
        "decision_index": int(decision_index),
        # Match the released HOPE ordering: the first policy action precedes
        # RS inspection; every later fresh snapshot may enter RS mode first.
        "allow_rs": bool(
            int(decision_index) > 0
            if allow_rs is None
            else allow_rs
        ),
        "deterministic": bool(deterministic),
        # Match the released RGB observation, which contains the original
        # episode-start outline and up to 20 recent ego boxes. These poses are
        # already reprojected from CARLA world coordinates into this fresh BEV.
        "render_start_rear_pose": (
            list(map(float, render_start_rear_pose[:3]))
            if render_start_rear_pose is not None
            else list(start)
        ),
        "trajectory_history": [
            list(map(float, row[:3]))
            for row in list(trajectory_history or [])[-20:]
            if len(row) >= 3
        ],
    }
    connection.send(request)
    reply = connection.recv()
    if not reply.get("ok"):
        return _failed(
            "HOPE live worker error: {}".format(reply.get("error", "unknown")),
            target,
            worker_traceback=reply.get("traceback"),
        )

    states = np.asarray(reply.get("states") or [], dtype=np.float64)
    states = states.reshape((-1, 5)) if states.size else np.empty((0, 5), dtype=np.float64)
    worker_state_count = int(len(states))
    diagnostics = dict(reply.get("metadata") or {})
    mode = str(reply.get("mode", "policy"))
    precision_tail = {
        "precision_tail_appended": False,
        "precision_tail_start_index": None,
        "precision_tail_pose_count": 0,
        "precision_tail_length_m": 0.0,
        "precision_tail_reason": "not_an_arrived_rs_suffix",
    }
    if (
        mode == "rs"
        and bool(reply.get("arrived", False))
        and bool(diagnostics.get("rs_arrival_gate_reached", False))
    ):
        states, precision_tail = _append_precision_terminal_tail(
            states,
            goal_rear,
            vehicle,
            collision,
            goal_polygon=polygon,
        )
    path_valid = False
    minimum_clearance = -float("inf")
    if len(states) >= 2:
        path_valid, minimum_clearance = _validate_exact_live_path(
            collision,
            states,
        )
    diagnostics.update(goal_diagnostics)
    diagnostics.update(precision_tail)
    current_inside_strict = _vehicle_inside_slot(
        vehicle, start, polygon, tolerance=1.0e-6
    )
    current_inside = _vehicle_inside_slot(
        vehicle,
        start,
        polygon,
        tolerance=LIVE_SLOT_BOUNDARY_TOLERANCE_M,
    )
    current_valid, current_clearance = collision.pose_ok(start)
    # reply['arrived'] can describe the end of a simulated 2D RS suffix.  It
    # must never be treated as the current CARLA vehicle having already
    # arrived.  The worker reports the reset-pose overlap independently.
    initial_hope_arrived = bool(diagnostics.get("initial_arrived", False))
    arrived = bool(initial_hope_arrived and current_inside and current_valid)
    final_inside_strict = False
    final_inside = False
    if len(states):
        final_pose = (
            float(states[-1, 0]),
            float(states[-1, 1]),
            float(states[-1, 2]),
        )
        final_inside_strict = _vehicle_inside_slot(
            vehicle, final_pose, polygon, tolerance=1.0e-6
        )
        final_inside = _vehicle_inside_slot(
            vehicle,
            final_pose,
            polygon,
            tolerance=LIVE_SLOT_BOUNDARY_TOLERANCE_M,
        )
    trackable = bool(
        not arrived
        and reply.get("success", False)
        and path_valid
        and len(states) >= 2
        and (mode != "rs" or (reply.get("arrived", False) and final_inside))
    )
    centers = [
        vehicle.rear_to_center(float(row[0]), float(row[1]), float(row[2]))[:2]
        for row in states
    ]
    trajectory = list(reply.get("trajectory") or [])
    if (
        bool(precision_tail.get("precision_tail_appended", False))
        and len(trajectory) == worker_state_count
    ):
        elapsed = float(trajectory[-1].get("time_s", 0.0)) if trajectory else 0.0
        for index in range(worker_state_count, len(states)):
            elapsed += 0.05
            trajectory.append(
                {
                    "target_speed_kmh": (
                        0.0 if index == len(states) - 1 else 1.0
                    ),
                    "time_s": float(elapsed),
                    "precision_terminal_alignment": True,
                }
            )
    if len(trajectory) != len(states):
        trajectory = build_trajectory_records(states, vehicle) if len(states) else []
    quality = path_quality_metrics(states, vehicle) if len(states) else {}
    diagnostics.update(
        {
            "cvt_frame": (prediction or {}).get("frame"),
            "decision_index": int(decision_index),
            "initial_hope_arrived": bool(initial_hope_arrived),
            "current_inside_slot_strict": bool(current_inside_strict),
            "current_inside_slot": bool(current_inside),
            "final_inside_slot_strict": bool(final_inside_strict),
            "final_inside_slot": bool(final_inside),
            "slot_boundary_tolerance_m": float(
                LIVE_SLOT_BOUNDARY_TOLERANCE_M
            ),
            "collision_validation": (
                "exact_vehicle_obb_vs_occupied_cells"
            ),
            "collision_footprint_margin_m": 0.0,
        }
    )
    message = str(reply.get("message", "HOPE live decision"))
    if initial_hope_arrived and not arrived:
        message = "current HOPE overlap reached but CARLA deployment gate failed"
    elif len(states) >= 2 and not path_valid:
        message = "fresh HOPE decision failed exact physical collision validation"
    elif mode == "rs" and not final_inside:
        message = "fresh HOPE RS suffix misses the CVT slot beyond raster tolerance"
    result = {
        "ok": True,
        "trackable": trackable,
        "arrived": arrived,
        "live_closed_loop": True,
        "live_decision_index": int(decision_index),
        "live_mode": mode,
        "planner_kind": "hope_original_live_pygame_tesla",
        "planner_algorithm": "hope_sac",
        "planner_display_name": "HOPE Original Live (2 Hz CVT)",
        "planner_diagnostics": diagnostics,
        "parking_mode": "live_{}_decision".format(mode),
        "reference_point": "rear_axle",
        "message": message,
        "path_xy": [[float(x), float(y)] for x, y in centers],
        "rear_path_xy": states[:, :2].tolist() if len(states) else [],
        "states": states.tolist(),
        "trajectory": trajectory,
        "trajectory_profile": {
            "source": "original_hope_live_fresh_cvt",
            "simulation_hz": 20.0,
            "policy_decision_dt_s": 0.5,
        },
        "target_slot": target,
        "selected_slot_center_xy": [float(center[0]), float(center[1])],
        "goal_center_xy": [float(goal_center[0]), float(goal_center[1])],
        "goal_yaw_deg": math.degrees(goal_yaw),
        "path_length_m": float(quality.get("path_length_m", 0.0)),
        "final_reverse_length_m": _terminal_reverse_length(states),
        "terminal_dock": {
            "mode": "fresh_reeds_shepp" if mode == "rs" else "not_active",
            "rs_action_count": int(diagnostics.get("rs_action_count", 0)),
            "arrival_gate_reached": bool(
                diagnostics.get("rs_arrival_gate_reached", False)
            ),
            **precision_tail
        },
        "min_clearance_m": float(
            min(minimum_clearance, current_clearance)
            if len(states) >= 2
            else current_clearance
        ),
        "tracking_safety_margin_m": float(vehicle.safety_margin),
        "vehicle_specs": dict(vehicle_specs or {}),
        "path_quality": quality,
        "elapsed_s": float(time.perf_counter() - started),
        "planning_budget_s": 0.5,
        "worker_latency_ms": float(reply.get("worker_latency_ms", 0.0)),
        "checkpoint_sha256": reply.get("checkpoint_sha256"),
        "normalized_action": reply.get("normalized_action"),
        "physical_action": reply.get("physical_action"),
    }
    result.update(yaw_info)
    return result


__all__ = [
    "plan_live_hope_original",
    "decide_live_hope_original",
    "validate_live_hope_rs_path",
    "live_static_lidar_emergency_stop",
    "_goal_yaw_for_selected_slot",
]
