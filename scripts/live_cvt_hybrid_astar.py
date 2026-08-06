#!/usr/bin/env python3
"""Adapt one live CAA-grid CVT prediction to the precise Hybrid A* planner."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from advanced_parking_planners import (
    PLANNER_HYBRID_ASTAR,
    PLANNER_LI_ITERATIVE_OCP,
    create_parking_planner,
    normalize_planner_algorithm,
    planner_display_name,
)
from hybrid_astar_8ch_bev import (
    BEV_SIZE,
    PlannerConfig,
    VehicleConfig,
    angle_error,
    path_quality_metrics,
    point_in_polygon,
    polygon_long_axis_yaw,
    wrap_pi,
)
from hybrid_astar_bev_planner import select_target_slot
from speed_trajectory import SpeedTrajectoryConfig, time_parameterize_trajectory


DEFAULT_BEV_CFG = {
    "x_min": -10.0,
    "x_max": 10.0,
    "y_min": -10.0,
    "y_max": 10.0,
    "output_h": 200,
    "output_w": 200,
}

# A path that continuously consumes the nominal 98% steering lattice leaves
# almost no authority for the closed-loop controller to reject the small pose
# error accumulated after a cusp.  Reserve ten percent of the physical wheel
# range for feedback.  The nominal 98% solution remains a last-resort
# geometric fallback for a genuinely tight initial pose; online recovery can
# switch to the robust envelope after that pose has been cleared.
TRACKABLE_STEER_UTILIZATION = 0.90


def vehicle_config_from_live_specs(specs=None):
    specs = dict(specs or {})
    cfg = VehicleConfig()
    if specs:
        cfg.length = 2.0 * float(specs.get("half_length", 0.5 * cfg.length))
        cfg.width = 2.0 * float(specs.get("half_width", 0.5 * cfg.width))
        cfg.wheel_base = float(specs.get("wheel_base", cfg.wheel_base))
        cfg.bbox_center_x = float(specs.get("bbox_center_x", cfg.bbox_center_x))
        cfg.bbox_center_y = float(specs.get("bbox_center_y", cfg.bbox_center_y))
        cfg.rear_axle_to_center = float(specs.get("rear_axle_to_center", cfg.rear_axle_to_center))
        cfg.rear_axle_lateral_offset = float(
            specs.get("rear_axle_lateral_offset", cfg.rear_axle_lateral_offset)
        )
        cfg.front_axle_x = float(specs.get("front_axle_x", cfg.front_axle_x))
        cfg.rear_axle_x = float(specs.get("rear_axle_x", cfg.rear_axle_x))
        track = float(specs.get("track_width", cfg.front_track))
        if track > 0.5:
            cfg.front_track = track
            cfg.rear_track = track
        cfg.front_wheel_max_steer_deg = float(
            specs.get("front_wheel_max_steer_deg", cfg.front_wheel_max_steer_deg)
        )
        cfg.forward_speed_limit_kmh = float(
            specs.get("forward_speed_limit_kmh", cfg.forward_speed_limit_kmh)
        )
        cfg.reverse_speed_limit_kmh = float(
            specs.get("reverse_speed_limit_kmh", cfg.reverse_speed_limit_kmh)
        )
    # Reserve a small controller-tracking envelope around the real body.
    # Collision-free paths with essentially zero raster clearance can still
    # touch a parked car once closed-loop tracking error is introduced.
    cfg.safety_margin = 0.18
    cfg.collision_circles = 9
    # A 10 cm cell used to be treated as a full half-diagonal disc (7.1 cm)
    # even after LiDAR dilation.  Keep only half of that raster uncertainty in
    # the precision recovery tier; the physical vehicle dimensions themselves
    # are never reduced.
    cfg.raster_cell_margin_scale = 0.50
    return cfg


def _polygon_pixels(points, bev_cfg, height, width):
    pts = np.asarray(points, dtype=np.float64).reshape((-1, 2))
    if len(pts) < 3:
        return None
    cols = (pts[:, 1] - float(bev_cfg["y_min"])) / (
        float(bev_cfg["y_max"]) - float(bev_cfg["y_min"])
    ) * float(width - 1)
    rows = (float(bev_cfg["x_max"]) - pts[:, 0]) / (
        float(bev_cfg["x_max"]) - float(bev_cfg["x_min"])
    ) * float(height - 1)
    return np.rint(np.column_stack((cols, rows))).astype(np.int32)


def _fill_polygon(mask, points, bev_cfg, value=1):
    pixels = _polygon_pixels(points, bev_cfg, mask.shape[0], mask.shape[1])
    if pixels is not None:
        image = Image.fromarray(mask, mode="L")
        draw = ImageDraw.Draw(image)
        draw.polygon([tuple(map(int, point)) for point in pixels], fill=int(value))
        mask[:, :] = np.asarray(image, dtype=mask.dtype)


def obstacle_mask_from_prediction(
    prediction,
    target,
    vehicle,
    bev_cfg=None,
    lidar_clearance_mode="safety",
    legacy_hope_ego_cleanup=False,
):
    bev_cfg = dict(DEFAULT_BEV_CFG if bev_cfg is None else bev_cfg)
    seg = prediction.get("seg_mask")
    if seg is None:
        obstacle = np.zeros((BEV_SIZE, BEV_SIZE), dtype=np.uint8)
    else:
        seg = np.asarray(seg, dtype=np.uint8)
        if seg.ndim != 3 or seg.shape[0] < 2:
            raise ValueError("CVT seg_mask must have parking and vehicle channels")
        obstacle = np.asarray(seg[1] > 0, dtype=np.uint8)
        if obstacle.shape != (BEV_SIZE, BEV_SIZE):
            obstacle = np.asarray(
                Image.fromarray(obstacle, mode="L").resize((BEV_SIZE, BEV_SIZE), Image.NEAREST),
                dtype=np.uint8,
            )
        if str(lidar_clearance_mode) == "physical" and np.any(obstacle):
            obstacle = cv2.erode(
                obstacle,
                np.ones((3, 3), dtype=np.uint8),
                iterations=1,
            )

    # Remove the ego vehicle only from the dense CVT segmentation channel.
    # This must happen *before* explicit CVT boxes and semantic-LiDAR returns
    # are restored below.  Clearing the same rectangle at the end used to
    # erase the bumper of a genuinely separate vehicle parked within roughly
    # half a metre of the ego body, making a forward HOPE action look safe.
    rows = np.linspace(
        float(bev_cfg["x_max"]),
        float(bev_cfg["x_min"]),
        BEV_SIZE,
        endpoint=False,
    )
    cols = np.linspace(
        float(bev_cfg["y_min"]),
        float(bev_cfg["y_max"]),
        BEV_SIZE,
        endpoint=False,
    )
    ego_dense_self = (
        (
            np.abs(rows[:, None] - float(vehicle.bbox_center_x))
            <= 0.5 * float(vehicle.length) + 0.15
        )
        & (
            np.abs(cols[None, :] - float(vehicle.bbox_center_y))
            <= 0.5 * float(vehicle.width) + 0.15
        )
    )
    if not bool(legacy_hope_ego_cleanup):
        obstacle[ego_dense_self] = 0

    target_polygon = np.asarray(target.get("polygon_xy") or [], dtype=np.float64).reshape((-1, 2))
    # A slot classified as free can still contain a thin vehicle-segmentation
    # halo from the cars parked on either side.  Remove only that dense-mask
    # bleed before restoring every explicit vehicle polygon below.  This keeps
    # real detected vehicles as hard obstacles while preventing a few noisy
    # pixels from making the exact goal pose impossible.
    if len(target_polygon) >= 3 and not bool(target.get("occupied", False)):
        _fill_polygon(obstacle, target_polygon, bev_cfg, 0)
    seen = set()
    for source in ("vehicles", "detections", "raw_detections"):
        for item in prediction.get(source) or []:
            if str(item.get("class", "")) != "vehicle":
                continue
            polygon = np.asarray(item.get("polygon_xy") or [], dtype=np.float64).reshape((-1, 2))
            if len(polygon) < 3:
                continue
            center = polygon.mean(axis=0)
            # Suppress only a box centred on the ego actor itself.  The former
            # half-body-plus-0.8 m test could discard a real vehicle whose
            # centre happened to be close during a bumper-to-bumper start.
            if bool(legacy_hope_ego_cleanup):
                is_ego_box = bool(
                    abs(float(center[0])) <= 0.5 * vehicle.length + 0.8
                    and abs(float(center[1])) <= 0.5 * vehicle.width + 0.8
                )
            else:
                is_ego_box = bool(
                    abs(float(center[0]) - float(vehicle.bbox_center_x)) <= 0.75
                    and abs(float(center[1]) - float(vehicle.bbox_center_y)) <= 0.60
                )
            if is_ego_box:
                continue
            key = tuple(np.round(polygon.reshape(-1), 2).tolist())
            if key in seen:
                continue
            seen.add(key)
            if str(lidar_clearance_mode) == "physical":
                polygon_center = polygon.mean(axis=0, keepdims=True)
                # CVT boxes carry class/anchor uncertainty and are commonly
                # visibly larger than the rendered car. Pull their boundary
                # inward by 8% while preserving centre and orientation.
                polygon = polygon_center + 0.92 * (
                    polygon - polygon_center
                )
            _fill_polygon(obstacle, polygon, bev_cfg, 1)

    # Non-vehicle structure detected by synchronized semantic LiDAR is a
    # separate hard-obstacle layer. Merge LiDAR only after target-slot cleanup
    # so a person or prop inside that slot can never be erased.
    if str(lidar_clearance_mode) == "physical":
        lidar_obstacles = prediction.get(
            "lidar_nonvehicle_filtered_obstacle_mask"
        )
        if lidar_obstacles is None:
            lidar_obstacles = prediction.get("lidar_static_mask")
        if lidar_obstacles is None:
            lidar_obstacles = prediction.get("lidar_static_obstacle_mask")
    else:
        lidar_obstacles = prediction.get(
            "lidar_nonvehicle_obstacle_mask"
        )
        if lidar_obstacles is None:
            lidar_obstacles = prediction.get("lidar_static_obstacle_mask")
    if lidar_obstacles is not None:
        lidar_obstacles = np.asarray(lidar_obstacles, dtype=np.uint8)
        if lidar_obstacles.ndim == 3:
            lidar_obstacles = lidar_obstacles[0]
        if lidar_obstacles.shape != (BEV_SIZE, BEV_SIZE):
            lidar_obstacles = np.asarray(
                Image.fromarray(lidar_obstacles, mode="L").resize(
                    (BEV_SIZE, BEV_SIZE),
                    Image.NEAREST,
                ),
                dtype=np.uint8,
            )
        obstacle = np.maximum(
            obstacle,
            np.asarray(lidar_obstacles > 0, dtype=np.uint8),
        )

    # CVT polygons provide filled vehicle geometry, while semantic LiDAR
    # contributes the measured body surface that CVT can shift or truncate.
    # Clear only vehicle-labelled returns inside the selected free slot so
    # adjacent-car edge bleed cannot make the exact goal impossible.
    category_labels = prediction.get("lidar_object_category_labels")
    if category_labels is not None:
        category_labels = np.asarray(category_labels, dtype=np.uint8)
        if category_labels.ndim == 3:
            category_labels = category_labels[0]
        if category_labels.shape != (BEV_SIZE, BEV_SIZE):
            category_labels = np.asarray(
                Image.fromarray(category_labels, mode="L").resize(
                    (BEV_SIZE, BEV_SIZE),
                    Image.NEAREST,
                ),
                dtype=np.uint8,
            )
        vehicle_lidar = np.asarray(category_labels == 2, dtype=np.uint8)
        if str(lidar_clearance_mode) == "physical":
            filtered = prediction.get("lidar_object_filtered_mask")
            if filtered is not None:
                filtered = np.asarray(filtered, dtype=np.uint8)
                if filtered.ndim == 3:
                    filtered = filtered[0]
                if filtered.shape != (BEV_SIZE, BEV_SIZE):
                    filtered = np.asarray(
                        Image.fromarray(filtered, mode="L").resize(
                            (BEV_SIZE, BEV_SIZE),
                            Image.NEAREST,
                        ),
                        dtype=np.uint8,
                    )
                vehicle_lidar &= np.asarray(filtered > 0, dtype=np.uint8)
        elif np.any(vehicle_lidar):
            vehicle_lidar = cv2.dilate(
                vehicle_lidar,
                np.ones((3, 3), dtype=np.uint8),
                iterations=1,
            )
        if len(target_polygon) >= 3 and not bool(target.get("occupied", False)):
            _fill_polygon(vehicle_lidar, target_polygon, bev_cfg, 0)
        obstacle = np.maximum(obstacle, vehicle_lidar)

    if bool(legacy_hope_ego_cleanup):
        # Exact self-mask order used by caa_grid_cvt_live_20260802_185424.
        # It intentionally clears the broad ego footprint after all explicit
        # CVT and semantic-LiDAR layers have been merged.
        ego_clear = (
            (
                np.abs(rows[:, None] - vehicle.bbox_center_x)
                <= 0.5 * vehicle.length + 0.55
            )
            & (
                np.abs(cols[None, :] - vehicle.bbox_center_y)
                <= 0.5 * vehicle.width + 0.45
            )
        )
        obstacle[ego_clear] = 0
    return obstacle.astype(bool)


def _goal_yaw_candidates(target):
    polygon = target.get("polygon_xy") or []
    axis = polygon_long_axis_yaw(polygon)
    output = [wrap_pi(axis), wrap_pi(axis + math.pi)]
    raw_yaw = target.get("yaw_deg")
    if raw_yaw is not None:
        raw = wrap_pi(math.radians(float(raw_yaw)))
        if min(angle_error(raw, value) for value in output) > math.radians(5.0):
            output.extend((raw, wrap_pi(raw + math.pi)))
    unique = []
    for value in output:
        if all(angle_error(value, old) > math.radians(3.0) for old in unique):
            unique.append(value)
    return unique


MIN_REVERSE_PARK_TERMINAL_M = 1.15


def _select_reverse_parking_yaw(target, center, ego_center):
    """Resolve the slot's 180-degree ambiguity for reverse-only parking.

    A reverse-parked vehicle must finish with its nose pointing out of the
    slot, toward the aisle.  In a live ego BEV the current ego position is a
    reliable aisle-side reference, so choose only the slot long-axis heading
    whose forward vector points from the slot centre toward the ego.  Raw CVT
    yaw is intentionally not allowed to reintroduce the opposite orientation.
    """
    axis = polygon_long_axis_yaw(target.get("polygon_xy") or [])
    candidates = (wrap_pi(axis), wrap_pi(axis + math.pi))
    aisle_x = float(ego_center[0]) - float(center[0])
    aisle_y = float(ego_center[1]) - float(center[1])

    scored = []
    for yaw in candidates:
        aisle_score = aisle_x * math.cos(yaw) + aisle_y * math.sin(yaw)
        # The secondary key prefers the reverse-docking approach point that
        # is nearer to ego if the aisle projection is numerically tied.
        approach_x = float(center[0]) + 2.4 * math.cos(yaw)
        approach_y = float(center[1]) + 2.4 * math.sin(yaw)
        approach_distance = math.hypot(approach_x - float(ego_center[0]), approach_y - float(ego_center[1]))
        scored.append((float(aisle_score), -float(approach_distance), float(yaw)))

    selected = max(scored, key=lambda item: (item[0], item[1]))
    rejected = min(scored, key=lambda item: (item[0], item[1]))
    return selected[2], {
        "reverse_parking_enforced": True,
        "reverse_aisle_score_m": float(selected[0]),
        "reverse_goal_yaw_candidates_deg": [math.degrees(float(value)) for value in candidates],
        "rejected_front_in_yaw_deg": math.degrees(float(rejected[2])),
    }


def _goal_center_candidates(center, yaw, vehicle):
    """Small live-perception goal offsets, including an inward BEV-boundary clamp."""
    cx, cy = float(center[0]), float(center[1])
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    half_l = 0.5 * float(vehicle.length)
    half_w = 0.5 * float(vehicle.width)
    extent_x = abs(c) * half_l + abs(s) * half_w + float(vehicle.safety_margin)
    extent_y = abs(s) * half_l + abs(c) * half_w + float(vehicle.safety_margin)
    clamped = (
        max(-10.0 + extent_x, min(10.0 - extent_x, cx)),
        max(-10.0 + extent_y, min(10.0 - extent_y, cy)),
    )
    bases = [clamped] if math.hypot(clamped[0] - cx, clamped[1] - cy) > 1e-3 else [(cx, cy)]
    heading = (c, s)
    normal = (-s, c)
    offsets = (
        (0.0, 0.0),
        (0.12 * normal[0], 0.12 * normal[1]),
        (-0.12 * normal[0], -0.12 * normal[1]),
        (0.15 * heading[0], 0.15 * heading[1]),
        (-0.15 * heading[0], -0.15 * heading[1]),
    )
    output = []
    for base in bases:
        for dx, dy in offsets:
            candidate = (float(base[0] + dx), float(base[1] + dy))
            if all(math.hypot(candidate[0] - old[0], candidate[1] - old[1]) > 0.025 for old in output):
                output.append(candidate)
    return output


def _failed(message, target=None, planner_algorithm=PLANNER_HYBRID_ASTAR):
    planner_algorithm = normalize_planner_algorithm(planner_algorithm)
    return {
        "ok": False,
        "trackable": False,
        "planner_kind": "precise_hybrid_astar_terminal_dock",
        "planner_algorithm": planner_algorithm,
        "planner_display_name": planner_display_name(planner_algorithm),
        "message": str(message),
        "path_xy": [],
        "rear_path_xy": [],
        "preview_path_xy": [],
        "states": [],
        "target_slot": target,
    }


def _trailing_reverse_length(states):
    states = np.asarray(states, dtype=np.float64)
    total = 0.0
    for index in range(len(states) - 1, 0, -1):
        if float(states[index, 3]) >= 0.0:
            break
        total += math.hypot(
            float(states[index, 0] - states[index - 1, 0]),
            float(states[index, 1] - states[index - 1, 1]),
        )
    return float(total)


def _opposite_lateral_excursion(states, target_y):
    """Measure how far a path swings away from the target-side aisle."""
    states = np.asarray(states, dtype=np.float64)
    if states.size == 0:
        return 0.0
    lateral = states[:, 1]
    if float(target_y) >= 0.0:
        return float(max(0.0, -float(np.min(lateral))))
    return float(max(0.0, float(np.max(lateral))))


def _opposite_vehicle_center_excursion(states, vehicle, target_y):
    centers = [
        vehicle.rear_to_center(
            float(state[0]),
            float(state[1]),
            float(state[2]),
        )
        for state in np.asarray(states, dtype=np.float64)
    ]
    if not centers:
        return 0.0
    return _opposite_lateral_excursion(
        np.asarray(
            [[center[0], center[1]] for center in centers],
            dtype=np.float64,
        ),
        target_y,
    )


def _with_opposite_lateral_guard(
    obstacle_mask,
    target_y,
    bev_cfg,
    boundary_m=3.0,
):
    """Add a virtual lot-edge band opposite the selected parking slot."""
    guarded = np.asarray(obstacle_mask, dtype=np.uint8).copy()
    width = int(guarded.shape[1])
    y_min = float(bev_cfg["y_min"])
    y_max = float(bev_cfg["y_max"])
    cell_y = np.linspace(y_min, y_max, width, endpoint=False)
    limit = abs(float(boundary_m))
    if float(target_y) >= 0.0:
        guarded[:, cell_y < -limit] = 1
    else:
        guarded[:, cell_y > limit] = 1
    return guarded


def _with_parking_center_guard(
    obstacle_mask,
    parking_polygon_xy,
    vehicle,
    bev_cfg,
    center_buffer_m=0.80,
):
    """Constrain the actor centre to the real lot polygon during search."""
    guarded = np.asarray(obstacle_mask, dtype=np.uint8).copy()
    height, width = guarded.shape
    inside = np.zeros((height, width), dtype=np.uint8)
    _fill_polygon(
        inside,
        np.asarray(parking_polygon_xy, dtype=np.float64),
        bev_cfg,
        1,
    )
    resolution = (
        float(bev_cfg["y_max"]) - float(bev_cfg["y_min"])
    ) / float(width)
    expansion_m = max(
        1.0,
        0.5 * float(vehicle.length) - float(center_buffer_m),
    )
    radius = max(1, int(round(expansion_m / resolution)))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * radius + 1, 2 * radius + 1),
    )
    expanded_inside = cv2.dilate(inside, kernel, iterations=1)
    guarded[expanded_inside == 0] = 1
    return guarded.astype(bool)


def _vehicle_center_path_inside_polygon(
    states,
    vehicle,
    polygon_xy,
    tolerance=0.02,
):
    polygon = np.asarray(
        polygon_xy if polygon_xy is not None else [],
        dtype=np.float64,
    ).reshape((-1, 2))
    if len(polygon) < 3:
        return True
    for state in np.asarray(states, dtype=np.float64):
        center = vehicle.rear_to_center(
            float(state[0]),
            float(state[1]),
            float(state[2]),
        )
        if not point_in_polygon(
            (float(center[0]), float(center[1])),
            polygon,
            tolerance=float(tolerance),
        ):
            return False
    return True


def _opposite_lateral_boundary_distance(polygon_xy, target_y):
    """Intersect the opposite lateral ray from ego with a local boundary."""
    polygon = np.asarray(
        polygon_xy if polygon_xy is not None else [],
        dtype=np.float64,
    ).reshape((-1, 2))
    if len(polygon) < 3:
        return None
    direction = -1.0 if float(target_y) >= 0.0 else 1.0
    intersections = []
    for first, second in zip(polygon, np.roll(polygon, -1, axis=0)):
        x0, y0 = float(first[0]), float(first[1])
        x1, y1 = float(second[0]), float(second[1])
        if (x0 < 0.0 and x1 < 0.0) or (x0 > 0.0 and x1 > 0.0):
            continue
        dx = x1 - x0
        if abs(dx) <= 1e-9:
            for value in (y0, y1):
                if direction * value > 0.0:
                    intersections.append(abs(value))
            continue
        ratio = -x0 / dx
        if ratio < -1e-9 or ratio > 1.0 + 1e-9:
            continue
        y = y0 + ratio * (y1 - y0)
        if direction * y > 0.0:
            intersections.append(abs(y))
    return float(min(intersections)) if intersections else None


def _candidate_quality(result, states, vehicle, goal_offset_m):
    metrics = path_quality_metrics(states, vehicle)
    clearance = float(result.min_clearance_m)
    if not math.isfinite(clearance):
        clearance = 0.0
    max_steer = max(1e-6, float(vehicle.max_steer_deg))
    score = (
        float(metrics["path_length_m"])
        + 2.75 * float(metrics["gear_switches"])
        + 0.035 * float(metrics["steering_total_variation_deg"])
        + 2.25 * float(metrics["max_same_gear_steer_jump_deg"]) / max_steer
        + 0.20 * float(metrics["steering_effort_m"])
        + 5.0 * float(goal_offset_m)
        - 0.20 * min(2.0, max(0.0, clearance))
    )
    return float(score), metrics


def recovery_candidate_rank(plan, previous_direction):
    """Rank an online-recovery path by executable time and tracking risk.

    Keeping the current gear direction is only a tie-breaker.  A route with
    fewer cusps, lower predicted duration, and steering feedback reserve is
    normally faster in CARLA and is less likely to cut into a parked vehicle
    than a same-direction high-curvature path.
    """
    if not bool((plan or {}).get("trackable")):
        return (float("inf"),) * 6
    quality = (plan or {}).get("path_quality") or {}
    policy = (plan or {}).get("collision_policy") or {}
    profile = str((plan or {}).get("search_profile") or "")
    gear_switches = int(quality.get("gear_switches", 999))
    duration_s = float(
        ((plan or {}).get("trajectory_profile") or {}).get(
            "duration_s",
            float("inf"),
        )
    )
    if not math.isfinite(duration_s):
        # A conservative 2.5 km/h fallback makes older saved plans rankable.
        duration_s = float(
            quality.get(
                "path_length_m",
                (plan or {}).get("path_length_m", float("inf")),
            )
        ) / (2.5 / 3.6)
    steer_utilization = policy.get("tracking_steer_utilization")
    has_feedback_reserve = bool(
        steer_utilization is not None
        and float(steer_utilization) <= 0.92
    )
    steer_jump_deg = float(
        quality.get("max_same_gear_steer_jump_deg", 0.0)
    )
    high_curvature_profile = "high_curvature" in profile
    if has_feedback_reserve:
        tracking_risk_penalty_s = 0.0
    elif high_curvature_profile:
        tracking_risk_penalty_s = 6.0
    elif steer_jump_deg > 100.0:
        tracking_risk_penalty_s = 4.0
    else:
        tracking_risk_penalty_s = 1.5
    direction_penalty_s = (
        0.0
        if int((plan or {}).get("initial_start_direction", 0))
        == int(previous_direction)
        else 0.25
    )
    execution_score = (
        duration_s
        + 3.0 * float(gear_switches)
        + tracking_risk_penalty_s
        + direction_penalty_s
    )
    return (
        float(execution_score),
        float(tracking_risk_penalty_s),
        int(gear_switches),
        float(duration_s),
        float(direction_penalty_s),
        float((plan or {}).get("path_quality_score", float("inf"))),
    )


def _wide_detour_planner_config(time_budget_s, terminal_dock_enabled=True):
    """A feasibility-first Hybrid A* profile for long obstacle detours.

    The normal profile deliberately spends search time refining a smooth,
    near-optimal parking manoeuvre.  If that search cannot reach the staging
    pose, this coarser weighted lattice follows the obstacle-aware Dijkstra
    heuristic much more aggressively.  Exact collision checking and the
    constrained straight reverse terminal segment remain unchanged.
    """
    return PlannerConfig(
        xy_resolution=0.30,
        yaw_resolution_deg=8.0,
        primitive_length=0.70,
        integration_step=0.07,
        steering_samples=9,
        max_steer_index_delta=1,
        gear_switch_steer_bins=1,
        heuristic_weight=4.0,
        heuristic_downsample=2,
        heuristic_inflation=0.18,
        # Reeds-Shepp generation at every lattice node is expensive and does
        # not know about obstacles.  Use it as an exact connector, while the
        # 2-D Dijkstra field guides the large-scale route around obstacles.
        nonholonomic_heuristic_radius_m=0.0,
        analytic_distance=10.0,
        relaxed_analytic_distance=10.0,
        analytic_interval=3,
        analytic_min_expansions=10,
        analytic_refine_expansions=120,
        # Do not lock the refinement corridor to the first relaxed connector;
        # allow enough weighted-search expansion to settle on a sensible
        # obstacle homotopy first.
        relaxed_refine_expansions=600,
        analytic_connector_opt_iterations=30,
        max_time_s=max(0.05, float(time_budget_s)),
        max_expansions=300000,
        terminal_dock_enabled=bool(terminal_dock_enabled),
        terminal_candidate_total_time_multiplier=1.0,
        terminal_dock_distances_m=(2.40, 1.20),
        terminal_dock_min_length_m=MIN_REVERSE_PARK_TERMINAL_M,
        terminal_first_candidate_fraction=0.85,
        terminal_candidate_min_time_s=0.45,
    )


def _physical_clearance_detour_config(time_budget_s):
    """Recovery profile using the true rasterized footprint, not LiDAR dilation."""
    config = _wide_detour_planner_config(
        time_budget_s,
        terminal_dock_enabled=True,
    )
    # The collision checker still uses the complete real vehicle rectangle,
    # its 2 cm physical margin, and the raster-cell half diagonal.  Removing
    # heuristic inflation here only prevents the 2-D guide from declaring a
    # genuinely traversable narrow corridor disconnected.
    config.heuristic_inflation = 0.0
    config.proximity_distance = 0.45
    config.proximity_cost = 0.25
    config.heuristic_weight = 3.25
    config.max_expansions = 420000
    return config


def _topology_first_detour_config(time_budget_s):
    """Fast coarse-lattice search for distant, constrained parking routes.

    The precision lattice is intentionally conservative about how quickly the
    steering index may change and at which steering angles a gear change may
    occur.  In a dense fixed parking scene that can disconnect a valid
    multi-point route before any useful topology is found.  This profile uses
    a coarser state key and broader physically valid controls to discover the
    route first; every propagated pose and terminal dock is still checked with
    the exact vehicle collision model.
    """
    config = _physical_clearance_detour_config(time_budget_s)
    config.xy_resolution = 0.40
    config.yaw_resolution_deg = 10.0
    config.primitive_length = 0.80
    config.integration_step = 0.05
    config.steering_samples = 11
    config.max_steer_index_delta = 3
    config.gear_switch_steer_bins = 5
    config.heuristic_weight = 6.0
    config.analytic_distance = 12.0
    config.relaxed_analytic_distance = 14.0
    config.analytic_interval = 2
    config.analytic_min_expansions = 4
    config.relaxed_refine_expansions = 180
    config.terminal_dock_distances_m = (3.20, 2.40, 1.60, 1.20)
    config.terminal_first_candidate_fraction = 0.72
    config.terminal_candidate_min_time_s = 0.80
    config.terminal_continue_after_gear_switches = 2
    return config


def _guided_quality_planner_config(time_budget_s):
    """High-resolution, smooth and clearance-aware refinement profile."""
    budget = max(0.10, float(time_budget_s))
    return PlannerConfig(
        xy_resolution=0.20,
        yaw_resolution_deg=4.0,
        primitive_length=0.45,
        integration_step=0.05,
        steering_samples=13,
        max_steer_index_delta=1,
        gear_switch_steer_bins=1,
        reverse_multiplier=1.30,
        gear_switch_cost=5.50,
        steer_cost=0.28,
        steer_change_cost=1.70,
        proximity_distance=1.15,
        proximity_cost=1.20,
        heuristic_weight=1.10,
        heuristic_downsample=2,
        heuristic_inflation=0.30,
        nonholonomic_heuristic_radius_m=4.5,
        analytic_distance=4.5,
        relaxed_analytic_distance=6.5,
        analytic_interval=5,
        analytic_min_expansions=24,
        analytic_refine_expansions=max(1200, min(3600, int(round(300.0 * budget)))),
        analytic_steer_transition_cost=5.0,
        analytic_short_segment_m=0.85,
        analytic_short_segment_cost=3.0,
        analytic_max_steer_jump_bins=2.0,
        max_time_s=budget,
        max_expansions=260000,
        terminal_dock_enabled=True,
        terminal_dock_distances_m=(2.40, 1.20),
        terminal_dock_min_length_m=MIN_REVERSE_PARK_TERMINAL_M,
        terminal_first_candidate_fraction=0.85,
        terminal_candidate_min_time_s=0.45,
    )


def plan_live_cvt_prediction(
    prediction,
    vehicle_specs=None,
    bev_cfg=None,
    max_time_s=3.5,
    start_direction=1,
    target_slot=None,
    forward_speed_kmh=7.5,
    reverse_speed_kmh=5.0,
    terminal_speed_kmh=2.8,
    terminal_alignment_speed_kmh=2.2,
    initial_speed_kmh=0.0,
    parking_boundary_polygon_xy=None,
    start_pose=None,
    force_topology_first=False,
    compare_opposite_start=True,
    goal_yaw_override_deg=None,
    planner_algorithm=PLANNER_HYBRID_ASTAR,
):
    """Generate an exact ego-frame parking path with the selected planner."""
    planner_algorithm = normalize_planner_algorithm(planner_algorithm)

    def make_planner(vehicle, config, obstacle_mask, **kwargs):
        return create_parking_planner(
            planner_algorithm,
            vehicle,
            config,
            obstacle_mask,
            **kwargs
        )

    if prediction is None:
        return _failed("no CVT prediction", planner_algorithm=planner_algorithm)
    target = target_slot if target_slot is not None else select_target_slot(prediction)
    if target is None:
        return _failed("no free parking slot", planner_algorithm=planner_algorithm)
    if bool(target.get("occupied", False)):
        return _failed(
            "no free parking slot; occupied fallback is forbidden for auto parking",
            target,
            planner_algorithm,
        )
    polygon = target.get("polygon_xy") or []
    center = target.get("center_xy") or []
    if len(polygon) < 3 or len(center) < 2:
        return _failed("target slot has no valid geometry", target, planner_algorithm)

    bev_cfg = dict(DEFAULT_BEV_CFG if bev_cfg is None else bev_cfg)
    vehicle = vehicle_config_from_live_specs(vehicle_specs)
    start = (
        vehicle.center_to_rear(
            vehicle.bbox_center_x,
            vehicle.bbox_center_y,
            0.0,
        )
        if start_pose is None
        else (
            float(start_pose[0]),
            float(start_pose[1]),
            wrap_pi(float(start_pose[2])),
        )
    )
    start_center = vehicle.rear_to_center(
        float(start[0]),
        float(start[1]),
        float(start[2]),
    )
    target_range_m = math.hypot(
        float(center[0]) - float(start_center[0]),
        float(center[1]) - float(start_center[1]),
    )
    far_edge_route = bool(force_topology_first) or target_range_m >= 7.50
    prefer_shortest_terminal = (
        True if force_topology_first else target_range_m < 7.25
    )
    opposite_boundary_m = _opposite_lateral_boundary_distance(
        parking_boundary_polygon_xy,
        float(center[1]),
    )
    lateral_guard_m = (
        float(opposite_boundary_m) + 0.10
        if opposite_boundary_m is not None
        and float(opposite_boundary_m) < 9.5
        else None
    )
    approach_side = (
        "right"
        if float(center[1]) < float(start_center[1])
        else "left"
    )
    # CARLA's closed-loop steering response is measurably asymmetric in the
    # reverse arc. Keep the smaller envelope on left approaches so Hybrid A*
    # does not choose an outbound detour, and reserve the empirically required
    # extra clearance on right approaches where the controller cuts inward.
    vehicle.safety_margin = (
        0.35
        if far_edge_route
        else (0.25 if approach_side == "right" else 0.18)
    )
    obstacle = obstacle_mask_from_prediction(prediction, target, vehicle, bev_cfg)
    physical_obstacle = obstacle_mask_from_prediction(
        prediction,
        target,
        vehicle,
        bev_cfg,
        lidar_clearance_mode="physical",
    )
    ego_center = (float(start_center[0]), float(start_center[1]))
    if goal_yaw_override_deg is None:
        reverse_yaw, reverse_yaw_info = _select_reverse_parking_yaw(
            target,
            center,
            ego_center,
        )
    else:
        reverse_yaw = wrap_pi(
            math.radians(float(goal_yaw_override_deg))
        )
        reverse_yaw_info = {
            "reverse_parking_enforced": True,
            "reverse_aisle_score_m": None,
            "reverse_goal_yaw_candidates_deg": [
                math.degrees(float(reverse_yaw)),
                math.degrees(wrap_pi(float(reverse_yaw) + math.pi)),
            ],
            "rejected_front_in_yaw_deg": math.degrees(
                wrap_pi(float(reverse_yaw) + math.pi)
            ),
            "goal_yaw_override_deg": math.degrees(float(reverse_yaw)),
        }
    yaw_candidates = [reverse_yaw]
    dock_distance = 2.4
    yaw_candidates.sort(
        key=lambda yaw: math.hypot(
            float(center[0]) + dock_distance * math.cos(yaw),
            float(center[1]) + dock_distance * math.sin(yaw),
        )
    )

    started = time.perf_counter()
    total_budget_s = max(0.50, float(max_time_s))
    hard_deadline = started + total_budget_s
    # Straight terminal docking is preferred, but it must not consume the
    # entire global budget before the collision-checked curved fallback gets a
    # chance.  The previously unreachable fallback solves tight diagonal
    # starts in roughly 9 seconds (topology plus guided refinement).
    fallback_reserve_s = (
        max(15.0, 0.50 * total_budget_s)
        if (
            not force_topology_first
            and not far_edge_route
            and approach_side == "right"
            and total_budget_s >= 15.0
        )
        else 0.0
    )
    fallback_reserve_s = min(
        fallback_reserve_s,
        max(0.0, total_budget_s - 2.0),
    )
    search_deadline = hard_deadline - fallback_reserve_s

    def remaining_budget_s():
        return max(0.0, search_deadline - time.perf_counter())

    def remaining_hard_budget_s():
        """Return this call's unspent global wall-clock budget."""
        return max(0.0, hard_deadline - time.perf_counter())

    planning_candidates = []
    for yaw in yaw_candidates:
        for candidate_center in _goal_center_candidates(center, yaw, vehicle):
            approach_distance = math.hypot(
                float(candidate_center[0]) + dock_distance * math.cos(yaw),
                float(candidate_center[1]) + dock_distance * math.sin(yaw),
            )
            offset = math.hypot(float(candidate_center[0]) - float(center[0]), float(candidate_center[1]) - float(center[1]))
            planning_candidates.append((approach_distance + 2.0 * offset, yaw, candidate_center, offset))
    planning_candidates.sort(key=lambda item: item[0])

    # The slot orientation is already fixed to the reverse-parking direction.
    # Compare centre candidates only; the rejected 180-degree orientation
    # would produce a front-in final pose and must never re-enter competition.
    primary_candidates = []
    secondary_candidates = []
    seen_yaws = []
    for candidate in planning_candidates:
        yaw = float(candidate[1])
        if all(angle_error(yaw, old) > math.radians(2.0) for old in seen_yaws):
            primary_candidates.append(candidate)
            seen_yaws.append(yaw)
        else:
            secondary_candidates.append(candidate)
    ordered_candidates = primary_candidates + secondary_candidates[:6]

    failures = []
    successes = []
    for candidate_index, (_, yaw, candidate_center, goal_offset) in enumerate(ordered_candidates):
        if candidate_index >= len(primary_candidates) and successes:
            break
        remaining = remaining_budget_s()
        if remaining <= 0.05:
            break
        goal = vehicle.center_to_rear(float(candidate_center[0]), float(candidate_center[1]), float(yaw))
        if planner_algorithm == PLANNER_LI_ITERATIVE_OCP:
            # Algorithm 3 needs one coherent budget shared by FTHA and all
            # warm-started corridor/OCP iterations.  Splitting the common
            # near-slot pass into 0.65--1.25 s fragments prevents the NLP
            # from reaching its periodic terminal-yaw constraint.
            candidate_budget = max(0.20, remaining)
            config = PlannerConfig(
                max_time_s=candidate_budget,
                max_expansions=120000,
                analytic_refine_expansions=max(
                    80,
                    min(1200, int(round(240.0 * candidate_budget))),
                ),
                terminal_dock_enabled=False,
                terminal_candidate_total_time_multiplier=1.0,
            )
            planner = make_planner(
                vehicle,
                config,
                physical_obstacle,
                terminal_obstacle_mask=physical_obstacle,
            )
            result = planner.plan_with_terminal_dock(
                start,
                goal,
                start_direction=start_direction,
            )
            search_profile = "li_ftha_iterative_corridor_ocp"
            collision_policy = {
                "approach": "paper_two_disc_corridor_plus_exact_rectangle_validation",
                "terminal": "paper_ocp_exact_endpoint",
                "physical_vehicle_footprint_preserved": True,
                "paper_algorithm_3": True,
            }
        elif far_edge_route:
            candidate_budget = min(
                remaining,
                max(15.0, 0.50 * total_budget_s),
            )
            config = _topology_first_detour_config(candidate_budget)
            config.terminal_prefer_shortest_first = (
                prefer_shortest_terminal
            )
            topology_obstacle = cv2.erode(
                np.asarray(physical_obstacle, dtype=np.uint8),
                np.ones((3, 3), dtype=np.uint8),
                iterations=1,
            ).astype(bool)
            planner = make_planner(
                vehicle,
                config,
                topology_obstacle,
                terminal_obstacle_mask=topology_obstacle,
            )
            result = planner.plan_with_terminal_dock(
                start,
                goal,
                start_direction=start_direction,
            )
            search_profile = "topology_first_raster_shell"
            collision_policy = {
                "approach": "exact_vehicle_on_filtered_lidar_cells",
                "terminal": "exact_vehicle_on_filtered_lidar_cells",
                "physical_vehicle_footprint_preserved": True,
                "tsr_first_far_edge_topology": True,
                "coarse_topology_exact_collision_checked": True,
                "removed_outer_raster_shell_m": 0.10,
            }
        else:
            # Common near/middle poses retain the fast, precise first pass.
            candidate_budget = min(
                remaining,
                1.25,
                max(0.65, 0.16 * total_budget_s),
            )
            config = PlannerConfig(
                max_time_s=candidate_budget,
                max_expansions=120000,
                analytic_refine_expansions=max(240, min(3000, int(round(450.0 * candidate_budget)))),
                terminal_candidate_total_time_multiplier=1.0,
                terminal_dock_distances_m=(2.40, 1.20),
                terminal_dock_min_length_m=MIN_REVERSE_PARK_TERMINAL_M,
                terminal_first_candidate_fraction=0.85,
                terminal_candidate_min_time_s=0.45,
                terminal_prefer_shortest_first=prefer_shortest_terminal,
            )
            planner = make_planner(vehicle, config, obstacle)
            result = planner.plan_with_terminal_dock(start, goal, start_direction=start_direction)
            search_profile = "quality_precise"
            collision_policy = {
                "approach": "conservative_lidar_safety_dilation",
                "terminal": "conservative_lidar_safety_dilation",
                "physical_vehicle_footprint_preserved": True,
            }
        if not result.success:
            failures.append("{} search: {}".format(search_profile, result.message))

            # Do not spend the remaining budget on several almost-identical
            # 12 cm goal offsets when the central staging pose merely timed
            # out.  Concentrate it on one wider, feasibility-first Hybrid A*
            # search.  This is the case that previously reported no route
            # even when a longer path around a vehicle or LiDAR obstacle
            # existed.
            detour_remaining = remaining_budget_s()
            if candidate_index == 0 and detour_remaining > 0.10:
                detour_budget = min(
                    detour_remaining,
                    (
                        max(4.0, 0.20 * total_budget_s)
                        if far_edge_route
                        else max(2.50, 0.50 * total_budget_s)
                    ),
                )
                config = _wide_detour_planner_config(
                    detour_budget,
                    terminal_dock_enabled=True,
                )
                config.terminal_prefer_shortest_first = (
                    prefer_shortest_terminal
                )
                planner = make_planner(vehicle, config, obstacle)
                result = planner.plan_with_terminal_dock(start, goal, start_direction=start_direction)
                if result.success:
                    search_profile = "wide_detour_feasible"
                if not result.success:
                    failures.append("wide detour search: {}".format(result.message))
                    # Last feasibility tier: remove only the artificial 10 cm
                    # LiDAR dilation during the approach.  The vehicle is not
                    # shrunk: exact body geometry, the 2 cm physical margin,
                    # and raster-cell coverage remain active.  Terminal
                    # staging and straight reverse docking still use the
                    # original conservative obstacle mask.
                    recovery_remaining = remaining_budget_s()
                    if recovery_remaining <= 0.10:
                        continue
                    recovery_budget = min(
                        recovery_remaining,
                        max(0.75, 0.25 * total_budget_s),
                    )
                    config = _physical_clearance_detour_config(
                        recovery_budget,
                    )
                    config.terminal_prefer_shortest_first = (
                        prefer_shortest_terminal
                    )
                    recovery_obstacle = physical_obstacle
                    if far_edge_route:
                        # The filtered LiDAR/CVT union can retain a single
                        # 10 cm raster shell that disconnects a genuinely
                        # traversable aisle.  Remove only that outer shell;
                        # the complete vehicle rectangle and 35 cm tracking
                        # margin remain in the collision checker.
                        recovery_obstacle = cv2.erode(
                            np.asarray(
                                physical_obstacle,
                                dtype=np.uint8,
                            ),
                            np.ones((3, 3), dtype=np.uint8),
                            iterations=1,
                        ).astype(bool)
                    planner = make_planner(
                        vehicle,
                        config,
                        recovery_obstacle,
                        terminal_obstacle_mask=recovery_obstacle,
                    )
                    result = planner.plan_with_terminal_dock(
                        start,
                        goal,
                        start_direction=start_direction,
                    )
                    if not result.success:
                        failures.append(
                            "physical-clearance detour: {}".format(
                                result.message
                            )
                        )
                        continue
                    search_profile = "physical_clearance_detour"
                    collision_policy = {
                        "approach": "exact_vehicle_on_filtered_lidar_cells",
                        "terminal": "exact_vehicle_on_filtered_lidar_cells",
                        "physical_vehicle_footprint_preserved": True,
                        "removed_lidar_dilation_m": float(
                            (prediction.get("lidar_object_summary") or {}).get(
                                "safety_margin_m",
                                0.10,
                            )
                        ),
                    }
                    if far_edge_route:
                        search_profile = (
                            "physical_clearance_raster_shell_recovery"
                        )
                        collision_policy[
                            "removed_outer_raster_shell_m"
                        ] = 0.10

                # The weighted coarse result decides only the homotopy (which
                # side of the obstacle to use).  It is never accepted blindly
                # as the final controller path.  Re-run a high-resolution,
                # low-weight search inside a soft corridor around that route
                # and explicitly minimize gear changes, steering variation,
                # steering effort and obstacle proximity.
                topology_result = result
                refinement_remaining = remaining_budget_s()
                if (
                    search_profile
                    == "physical_clearance_raster_shell_recovery"
                ):
                    failures.append(
                        "quality refinement omitted for raster-shell recovery; "
                        "retaining validated topology"
                    )
                elif total_budget_s < 10.0:
                    failures.append(
                        "quality refinement omitted in latency-bounded live mode; "
                        "retaining validated topology"
                    )
                elif refinement_remaining <= 0.10:
                    failures.append(
                        "quality refinement skipped: global planning deadline"
                    )
                else:
                    if search_profile == "physical_clearance_detour":
                        refinement_budget = min(
                            refinement_remaining,
                            max(1.25, 0.30 * total_budget_s),
                        )
                    else:
                        refinement_budget = min(
                            refinement_remaining,
                            max(1.50, 0.40 * total_budget_s),
                        )
                    refinement_config = _guided_quality_planner_config(refinement_budget)
                    refinement_config.terminal_candidate_total_time_multiplier = 1.0
                    refinement_config.terminal_prefer_shortest_first = (
                        prefer_shortest_terminal
                    )
                    refinement_obstacle = obstacle
                    terminal_obstacle = None
                    if search_profile == "physical_clearance_detour":
                        refinement_obstacle = physical_obstacle
                        terminal_obstacle = physical_obstacle
                        refinement_config.heuristic_inflation = 0.0
                        refinement_config.proximity_distance = 0.55
                        refinement_config.proximity_cost = 0.40
                    refinement_planner = make_planner(
                        vehicle,
                        refinement_config,
                        refinement_obstacle,
                        guide_states=topology_result.states,
                        guide_weight=4.0,
                        guide_free_radius_m=0.80,
                        terminal_obstacle_mask=terminal_obstacle,
                    )
                    refined_result = refinement_planner.plan_with_terminal_dock(
                        start,
                        goal,
                        start_direction=start_direction,
                    )
                    if refined_result.success:
                        topology_score, _ = _candidate_quality(
                            topology_result,
                            np.asarray(topology_result.states, dtype=np.float64),
                            vehicle,
                            goal_offset,
                        )
                        refined_score, _ = _candidate_quality(
                            refined_result,
                            np.asarray(refined_result.states, dtype=np.float64),
                            vehicle,
                            goal_offset,
                        )
                        if (
                            search_profile == "physical_clearance_detour"
                            or refined_score <= topology_score + 1e-6
                        ):
                            result = refined_result
                            config = refinement_config
                            search_profile = (
                                "physical_clearance_detour_refined"
                                if search_profile == "physical_clearance_detour"
                                else "wide_detour_quality_refined"
                            )
                        else:
                            failures.append(
                                "wide detour quality refinement did not improve the topology path "
                                "({:.2f} >= {:.2f}); retaining validated topology".format(
                                    refined_score,
                                    topology_score,
                                )
                            )
                    else:
                        failures.append(
                            "wide detour quality refinement: {}; retaining validated topology".format(
                                refined_result.message
                            )
                        )
            else:
                continue

        # Most far-edge scenes are solved by the shorter 35 cm envelope.  A
        # small subset needs more closed-loop tracking room because the route
        # spends a long distance at high steering.  Escalate only those paths
        # to 41 cm instead of forcing every far scene onto a long homotopy.
        if (
            result.success
            and far_edge_route
            and remaining_budget_s() > 0.10
        ):
            raster_recovery_path = (
                search_profile
                in (
                    "physical_clearance_raster_shell_recovery",
                    "topology_first_raster_shell",
                )
            )
            far_metrics = path_quality_metrics(
                np.asarray(result.states, dtype=np.float64),
                vehicle,
            )
            far_boundary_risk = (
                parking_boundary_polygon_xy is not None
                and not _vehicle_center_path_inside_polygon(
                    result.states,
                    vehicle,
                    parking_boundary_polygon_xy,
                )
            )
            if (
                float(far_metrics["steering_effort_m"]) > 5.5
                and not far_boundary_risk
            ):
                safer_vehicle = vehicle_config_from_live_specs(vehicle_specs)
                safer_vehicle.safety_margin = (
                    0.50 if approach_side == "right" else 0.41
                )
                safer_obstacle = obstacle_mask_from_prediction(
                    prediction,
                    target,
                    safer_vehicle,
                    bev_cfg,
                    lidar_clearance_mode="physical",
                )
                if raster_recovery_path:
                    safer_obstacle = cv2.erode(
                        np.asarray(safer_obstacle, dtype=np.uint8),
                        np.ones((3, 3), dtype=np.uint8),
                        iterations=1,
                    ).astype(bool)
                safer_budget = min(
                    remaining_budget_s(),
                    max(
                        8.0,
                        (
                            (
                                0.25
                                if raster_recovery_path
                                else 0.85
                            )
                            if approach_side == "right"
                            else 0.35
                        )
                        * total_budget_s,
                    ),
                )
                safer_config = _physical_clearance_detour_config(safer_budget)
                # A far-edge safety search must not trade clearance for a
                # multi-cusp route that cannot finish inside the 40 s closed-
                # loop protocol.  Keep the 50/41 cm envelope, but strongly
                # prefer the one-switch approach-plus-dock topology.
                safer_config.gear_switch_cost = 12.0
                safer_config.terminal_prefer_shortest_first = (
                    prefer_shortest_terminal
                )
                safer_result = make_planner(
                    safer_vehicle,
                    safer_config,
                    safer_obstacle,
                    terminal_obstacle_mask=safer_obstacle,
                ).plan_with_terminal_dock(
                    start,
                    goal,
                    start_direction=start_direction,
                )
                safer_center_inside = (
                    safer_result.success
                    and (
                        parking_boundary_polygon_xy is None
                        or _vehicle_center_path_inside_polygon(
                            safer_result.states,
                            safer_vehicle,
                            parking_boundary_polygon_xy,
                        )
                    )
                )
                if safer_result.success and safer_center_inside:
                    result = safer_result
                    vehicle = safer_vehicle
                    config = safer_config
                    search_profile = (
                        "physical_clearance_high_curvature_raster_safety"
                        if raster_recovery_path
                        else "physical_clearance_high_curvature_safety"
                    )
                    collision_policy = {
                        "approach": "exact_vehicle_on_filtered_lidar_cells",
                        "terminal": "exact_vehicle_on_filtered_lidar_cells",
                        "physical_vehicle_footprint_preserved": True,
                        "high_curvature_margin_escalation": True,
                    }
                    if raster_recovery_path:
                        collision_policy[
                            "removed_outer_raster_shell_m"
                        ] = 0.10
                else:
                    raster_safer_result = None
                    if (
                        approach_side == "right"
                        and not raster_recovery_path
                        and remaining_budget_s() > 0.10
                    ):
                        raster_safer_obstacle = cv2.erode(
                            np.asarray(
                                safer_obstacle,
                                dtype=np.uint8,
                            ),
                            np.ones((3, 3), dtype=np.uint8),
                            iterations=1,
                        ).astype(bool)
                        raster_safer_config = (
                            _physical_clearance_detour_config(
                                min(
                                    remaining_budget_s(),
                                    max(
                                        4.0,
                                        0.25 * total_budget_s,
                                    ),
                                )
                            )
                        )
                        raster_safer_config.terminal_prefer_shortest_first = (
                            prefer_shortest_terminal
                        )
                        raster_safer_config.gear_switch_cost = 12.0
                        raster_safer_result = make_planner(
                            safer_vehicle,
                            raster_safer_config,
                            raster_safer_obstacle,
                            terminal_obstacle_mask=raster_safer_obstacle,
                        ).plan_with_terminal_dock(
                            start,
                            goal,
                            start_direction=start_direction,
                        )
                    raster_safer_center_inside = (
                        raster_safer_result is not None
                        and raster_safer_result.success
                        and (
                            parking_boundary_polygon_xy is None
                            or _vehicle_center_path_inside_polygon(
                                raster_safer_result.states,
                                safer_vehicle,
                                parking_boundary_polygon_xy,
                            )
                        )
                    )
                    if raster_safer_center_inside:
                        result = raster_safer_result
                        vehicle = safer_vehicle
                        config = raster_safer_config
                        search_profile = (
                            "physical_clearance_high_curvature_raster_safety"
                        )
                        collision_policy = {
                            "approach": "exact_vehicle_on_filtered_lidar_cells",
                            "terminal": "exact_vehicle_on_filtered_lidar_cells",
                            "physical_vehicle_footprint_preserved": True,
                            "high_curvature_margin_escalation": True,
                            "removed_outer_raster_shell_m": 0.10,
                        }
                    else:
                        safer_failure = (
                            safer_result.message
                            if not safer_result.success
                            else "candidate path exited parking polygon"
                        )
                        failures.append(
                            "high-curvature clearance escalation: {}; "
                            "retaining validated 0.35 m path".format(
                                safer_failure
                            )
                        )

        # A short precise solution can still make an unnecessarily deep swing
        # into the aisle opposite the selected slot.  That geometry was the
        # remaining source of boundary exits in near-slot evaluation.  Spend
        # extra search time only for this risky shape, then keep the route
        # with the smaller opposite-side excursion.
        opposite_excursion = _opposite_lateral_excursion(
            result.states,
            float(center[1]),
        )
        opposite_center_excursion = (
            _opposite_vehicle_center_excursion(
                result.states,
                vehicle,
                float(center[1]),
            )
        )
        shape_rescue_remaining = remaining_budget_s()
        if (
            result.success
            and lateral_guard_m is not None
            and (
                opposite_excursion > 2.0
                or opposite_center_excursion + 0.10
                >= float(opposite_boundary_m)
            )
            and shape_rescue_remaining > 0.10
        ):
            rescue_vehicle = vehicle_config_from_live_specs(vehicle_specs)
            rescue_vehicle.safety_margin = (
                0.35
                if far_edge_route
                else float(vehicle.safety_margin)
            )
            rescue_obstacle = obstacle_mask_from_prediction(
                prediction,
                target,
                rescue_vehicle,
                bev_cfg,
                lidar_clearance_mode="physical",
            )
            if parking_boundary_polygon_xy is not None:
                rescue_obstacle = _with_parking_center_guard(
                    rescue_obstacle,
                    parking_boundary_polygon_xy,
                    rescue_vehicle,
                    bev_cfg,
                    center_buffer_m=(
                        0.0 if far_edge_route else 0.80
                    ),
                )
            else:
                rescue_obstacle = _with_opposite_lateral_guard(
                    rescue_obstacle,
                    float(center[1]),
                    bev_cfg,
                    boundary_m=lateral_guard_m,
                )
            rescue_budget = min(
                shape_rescue_remaining,
                max(
                    12.00 if far_edge_route else 3.00,
                    (
                        0.40 if far_edge_route else 0.25
                    )
                    * total_budget_s,
                ),
            )
            rescue_config = _physical_clearance_detour_config(rescue_budget)
            rescue_config.terminal_prefer_shortest_first = (
                prefer_shortest_terminal
            )
            rescue_planner = make_planner(
                rescue_vehicle,
                rescue_config,
                rescue_obstacle,
                terminal_obstacle_mask=rescue_obstacle,
            )
            rescue_result = rescue_planner.plan_with_terminal_dock(
                start,
                goal,
                start_direction=start_direction,
            )
            if rescue_result.success:
                shape_margin_escalated = False
                rescue_metrics = path_quality_metrics(
                    np.asarray(
                        rescue_result.states,
                        dtype=np.float64,
                    ),
                    rescue_vehicle,
                )
                if (
                    not far_edge_route
                    and
                    float(rescue_metrics["steering_effort_m"]) > 4.5
                    and remaining_budget_s() > 0.10
                ):
                    safer_rescue_vehicle = (
                        vehicle_config_from_live_specs(vehicle_specs)
                    )
                    safer_rescue_vehicle.safety_margin = (
                        0.45
                        if approach_side == "right"
                        else 0.35
                    )
                    safer_rescue_obstacle = (
                        obstacle_mask_from_prediction(
                            prediction,
                            target,
                            safer_rescue_vehicle,
                            bev_cfg,
                            lidar_clearance_mode="physical",
                        )
                    )
                    if parking_boundary_polygon_xy is not None:
                        safer_rescue_obstacle = (
                            _with_parking_center_guard(
                                safer_rescue_obstacle,
                                parking_boundary_polygon_xy,
                                safer_rescue_vehicle,
                                bev_cfg,
                                center_buffer_m=0.80,
                            )
                        )
                    else:
                        safer_rescue_obstacle = (
                            _with_opposite_lateral_guard(
                                safer_rescue_obstacle,
                                float(center[1]),
                                bev_cfg,
                                boundary_m=lateral_guard_m,
                            )
                        )
                    safer_rescue_config = (
                        _physical_clearance_detour_config(
                            min(
                                remaining_budget_s(),
                                max(
                                    3.0,
                                    (
                                        0.50
                                        if approach_side == "right"
                                        else 0.25
                                    )
                                    * total_budget_s,
                                ),
                            )
                        )
                    )
                    safer_rescue_config.terminal_prefer_shortest_first = (
                        prefer_shortest_terminal
                    )
                    safer_rescue_result = make_planner(
                        safer_rescue_vehicle,
                        safer_rescue_config,
                        safer_rescue_obstacle,
                        terminal_obstacle_mask=safer_rescue_obstacle,
                    ).plan_with_terminal_dock(
                        start,
                        goal,
                        start_direction=start_direction,
                    )
                    if safer_rescue_result.success:
                        rescue_result = safer_rescue_result
                        rescue_vehicle = safer_rescue_vehicle
                        rescue_config = safer_rescue_config
                        shape_margin_escalated = True
                    else:
                        failures.append(
                            "shape-rescue margin escalation: {}; retaining "
                            "validated boundary path".format(
                                safer_rescue_result.message
                            )
                        )
                rescue_excursion = _opposite_lateral_excursion(
                    rescue_result.states,
                    float(center[1]),
                )
                original_center_inside = (
                    _vehicle_center_path_inside_polygon(
                        result.states,
                        vehicle,
                        parking_boundary_polygon_xy,
                    )
                )
                rescue_center_inside = (
                    _vehicle_center_path_inside_polygon(
                        rescue_result.states,
                        rescue_vehicle,
                        parking_boundary_polygon_xy,
                    )
                )
                if (
                    (
                        rescue_center_inside
                        and not original_center_inside
                    )
                    or rescue_excursion + 0.05
                    < opposite_excursion
                ):
                    result = rescue_result
                    vehicle = rescue_vehicle
                    config = rescue_config
                    search_profile = "physical_clearance_shape_rescue"
                    collision_policy = {
                        "approach": "exact_vehicle_on_filtered_lidar_cells",
                        "terminal": "exact_vehicle_on_filtered_lidar_cells",
                        "physical_vehicle_footprint_preserved": True,
                        "opposite_lateral_excursion_rescue": True,
                        "opposite_lateral_guard_m": float(
                            lateral_guard_m
                        ),
                        "parking_center_polygon_guard": bool(
                            parking_boundary_polygon_xy is not None
                        ),
                        "shape_margin_escalated": bool(
                            shape_margin_escalated
                        ),
                    }
                    opposite_excursion = rescue_excursion
                    opposite_center_excursion = (
                        _opposite_vehicle_center_excursion(
                            result.states,
                            vehicle,
                            float(center[1]),
                        )
                    )
                else:
                    failures.append(
                        "shape rescue retained original path: lateral excursion "
                        "{:.2f} m >= {:.2f} m".format(
                            rescue_excursion,
                            opposite_excursion - 0.05,
                        )
                    )
            else:
                failures.append(
                    "physical-clearance shape rescue: {}".format(
                        rescue_result.message
                    )
                )

        # Closed-loop CARLA tracking is unreliable when a lattice path spends
        # several metres at 98% of the physical steering limit, especially
        # across multiple cusps.  Search the same exact collision map with a
        # measured steering envelope and prefer that trackable route whenever one
        # exists.  The 98% result remains the fallback for genuinely tight
        # scenes, so planning TSR is not reduced by the trackability pass.
        tracking_metrics = path_quality_metrics(
            np.asarray(result.states, dtype=np.float64),
            vehicle,
        )
        original_gear_switches = int(tracking_metrics["gear_switches"])
        original_path_length_m = float(tracking_metrics["path_length_m"])
        trackability_risk = (
            original_gear_switches >= 3
            or float(tracking_metrics["steering_effort_m"]) > 5.5
        )
        trackability_remaining = remaining_budget_s()
        if trackability_risk and trackability_remaining > 0.10:
            trackable_vehicle = vehicle_config_from_live_specs(vehicle_specs)
            trackable_vehicle.safety_margin = float(vehicle.safety_margin)
            trackable_vehicle.planning_steer_utilization = (
                TRACKABLE_STEER_UTILIZATION
            )
            trackable_obstacle = obstacle_mask_from_prediction(
                prediction,
                target,
                trackable_vehicle,
                bev_cfg,
                lidar_clearance_mode="physical",
            )
            removed_raster_shell = bool(
                far_edge_route
                or collision_policy.get(
                    "removed_outer_raster_shell_m",
                    0.0,
                )
            )
            if removed_raster_shell:
                trackable_obstacle = cv2.erode(
                    np.asarray(trackable_obstacle, dtype=np.uint8),
                    np.ones((3, 3), dtype=np.uint8),
                    iterations=1,
                ).astype(bool)
            if (
                parking_boundary_polygon_xy is not None
                and collision_policy.get(
                    "parking_center_polygon_guard",
                    False,
                )
            ):
                trackable_obstacle = _with_parking_center_guard(
                    trackable_obstacle,
                    parking_boundary_polygon_xy,
                    trackable_vehicle,
                    bev_cfg,
                    center_buffer_m=0.80,
                )
            trackability_budget = min(
                trackability_remaining,
                max(14.0, 0.55 * total_budget_s),
            )
            trackability_config = _topology_first_detour_config(
                trackability_budget
            )
            # Penalize extra cusps heavily in the execution-oriented pass.
            # The geometric solution remains available as the fallback when a
            # simpler route cannot be found within this pass's time budget.
            trackability_config.gear_switch_cost = 16.0
            # Prefer the short dock in a constrained aisle, but use the long
            # alignment corridor when the opposite side is genuinely open.
            # The latter adds useful closed-loop clearance and prevents a
            # geometrically valid 1.2 m staging solution from grazing a car
            # while tracking a high-curvature reverse arc.
            trackability_config.terminal_prefer_shortest_first = not (
                opposite_boundary_m is not None
                and float(opposite_boundary_m) > 25.0
            )
            trackability_result = make_planner(
                trackable_vehicle,
                trackability_config,
                trackable_obstacle,
                terminal_obstacle_mask=trackable_obstacle,
            ).plan_with_terminal_dock(
                start,
                goal,
                start_direction=start_direction,
            )
            trackable_center_inside = (
                trackability_result.success
                and (
                    parking_boundary_polygon_xy is None
                    or _vehicle_center_path_inside_polygon(
                        trackability_result.states,
                        trackable_vehicle,
                        parking_boundary_polygon_xy,
                    )
                )
            )
            trackability_metrics = (
                path_quality_metrics(
                    np.asarray(trackability_result.states, dtype=np.float64),
                    trackable_vehicle,
                )
                if trackability_result.success
                else None
            )
            # Robust execution is more valuable than a short nominal path.
            # The old 15% length cap rejected collision-free reduced-steer
            # detours and then sent an uncorrectable full-lock path to CARLA.
            # A 60% detour at parking speed still fits the 40 s protocol for
            # the route lengths in this benchmark.  Permit one extra cusp only
            # as a last geometric trade-off; the elevated cusp cost keeps it
            # from winning when an equally robust simpler route exists.
            trackability_shape_ok = bool(
                trackability_metrics is not None
                and int(trackability_metrics["gear_switches"])
                <= original_gear_switches + 1
                and float(trackability_metrics["path_length_m"])
                <= 1.60 * original_path_length_m
            )
            if trackable_center_inside and trackability_shape_ok:
                result = trackability_result
                vehicle = trackable_vehicle
                config = trackability_config
                search_profile = "reduced_steer_trackability"
                collision_policy = dict(collision_policy)
                collision_policy.update(
                    {
                        "approach": "exact_vehicle_on_filtered_lidar_cells",
                        "terminal": "exact_vehicle_on_filtered_lidar_cells",
                        "physical_vehicle_footprint_preserved": True,
                        "tracking_steer_utilization": float(
                            TRACKABLE_STEER_UTILIZATION
                        ),
                        "trackability_replan": True,
                    }
                )
                if removed_raster_shell:
                    collision_policy[
                        "removed_outer_raster_shell_m"
                    ] = 0.10
            else:
                failures.append(
                    "reduced-steer trackability search: {}".format(
                        trackability_result.message
                        if not trackability_result.success
                        else "candidate added gear switches or excessive length"
                        if not trackability_shape_ok
                        else "candidate path exited parking polygon"
                    )
                )

        final = result.states[-1]
        final_corners = vehicle.corners_from_rear(float(final[0]), float(final[1]), float(final[2]))
        inside = all(point_in_polygon(corner, polygon, tolerance=0.18) for corner in final_corners)
        dock_ok = bool(
            (
                planner_algorithm == PLANNER_LI_ITERATIVE_OCP
                and result.terminal_dock.get("mode") == "paper_ocp_endpoint"
                and float((result.validation or {}).get("position_error_m", float("inf")))
                <= max(0.05, float(config.goal_xy_tolerance))
                and float((result.validation or {}).get("yaw_error_deg", float("inf")))
                <= max(3.0, float(config.goal_yaw_tolerance_deg))
            )
            or (
                result.terminal_dock.get("mode") == "aligned_zero_steer_reverse"
                and float(result.terminal_dock.get("distance_m", 0.0)) + 1e-6
                >= config.terminal_dock_min_length_m
            )
        )
        if not dock_ok:
            failures.append("terminal docking constraint was not satisfied")
            continue

        states = np.asarray(result.states, dtype=np.float64)
        trajectory_config = SpeedTrajectoryConfig(
            forward_speed_kmh=float(forward_speed_kmh),
            reverse_speed_kmh=float(reverse_speed_kmh),
            terminal_speed_kmh=float(terminal_speed_kmh),
            terminal_alignment_speed_kmh=float(terminal_alignment_speed_kmh),
        )
        if (
            search_profile == "physical_clearance_shape_rescue"
            and not far_edge_route
            and (
                opposite_excursion > 1.5
                or (
                    approach_side == "right"
                    and float(vehicle.safety_margin) >= 0.44
                )
            )
        ):
            # Full-lock near-boundary arcs are particularly sensitive to the
            # real CARLA steering transient.  Slow only this risky profile so
            # the closed-loop vehicle stays on the collision-checked curve.
            trajectory_config.forward_speed_kmh = min(
                trajectory_config.forward_speed_kmh,
                5.0,
            )
            trajectory_config.reverse_speed_kmh = min(
                trajectory_config.reverse_speed_kmh,
                5.0,
            )
            trajectory_config.max_lateral_acceleration_mps2 = 0.45
            trajectory_config.steering_slowdown_gain = 2.40
        if (
            search_profile
            in (
                "physical_clearance_high_curvature_safety",
                "physical_clearance_high_curvature_raster_safety",
            )
            and approach_side == "right"
        ):
            if float(vehicle.safety_margin) >= 0.49:
                trajectory_config.forward_speed_kmh = min(
                    trajectory_config.forward_speed_kmh,
                    7.5,
                )
                trajectory_config.reverse_speed_kmh = min(
                    trajectory_config.reverse_speed_kmh,
                    6.0,
                )
                trajectory_config.max_lateral_acceleration_mps2 = 0.70
                trajectory_config.steering_slowdown_gain = 1.80
            else:
                trajectory_config.forward_speed_kmh = min(
                    trajectory_config.forward_speed_kmh,
                    6.0,
                )
                trajectory_config.reverse_speed_kmh = min(
                    trajectory_config.reverse_speed_kmh,
                    4.0,
                )
                trajectory_config.max_lateral_acceleration_mps2 = 0.50
                trajectory_config.steering_slowdown_gain = 2.20
            collision_policy[
                "right_high_curvature_tracking_slowdown"
            ] = True
        trajectory, trajectory_profile = time_parameterize_trajectory(
            states,
            vehicle,
            trajectory_config,
            initial_speed_kmh=float(initial_speed_kmh),
        )
        centers = [vehicle.rear_to_center(float(row[0]), float(row[1]), float(row[2]))[:2] for row in states]
        quality_score, quality_metrics = _candidate_quality(result, states, vehicle, goal_offset)
        planner_kind = (
            "hybrid_astar_reduced_steer_trackability"
            if search_profile == "reduced_steer_trackability"
            else
            "hybrid_astar_topology_first_exact_collision"
            if search_profile == "topology_first_raster_shell"
            else
            "precise_hybrid_astar_physical_clearance_detour_refined"
            if search_profile == "physical_clearance_detour_refined"
            else
            "precise_hybrid_astar_physical_clearance_shape_rescue"
            if search_profile == "physical_clearance_shape_rescue"
            else
            "precise_hybrid_astar_physical_clearance_high_curvature"
            if search_profile
            in (
                "physical_clearance_high_curvature_safety",
                "physical_clearance_high_curvature_raster_safety",
            )
            else
            "precise_hybrid_astar_physical_clearance_raster_recovery"
            if search_profile
            == "physical_clearance_raster_shell_recovery"
            else
            "precise_hybrid_astar_terminal_dock_detour_refined"
            if search_profile == "wide_detour_quality_refined"
            else "precise_hybrid_astar_terminal_dock_detour"
            if search_profile.startswith("wide_detour_")
            else "precise_hybrid_astar_terminal_dock"
        )
        if planner_algorithm != PLANNER_HYBRID_ASTAR:
            planner_kind = "{}_parking_developed_terminal_dock".format(
                planner_algorithm
            )
        payload = {
            "ok": True,
            "trackable": True,
            "planner_kind": planner_kind,
            "planner_algorithm": planner_algorithm,
            "planner_display_name": planner_display_name(
                planner_algorithm
            ),
            "planner_diagnostics": dict(result.validation or {}),
            "parking_mode": "reverse_only",
            "reference_point": "rear_axle",
            "message": "{}: {}; quality={:.2f}".format(search_profile, result.message, quality_score),
            "search_profile": search_profile,
            "collision_policy": collision_policy,
            "path_xy": [[float(x), float(y)] for x, y in centers],
            "rear_path_xy": states[:, :2].tolist(),
            "states": states.tolist(),
            "trajectory": trajectory,
            "trajectory_profile": trajectory_profile,
            "target_slot": target,
            "selected_slot_center_xy": [float(center[0]), float(center[1])],
            "goal_center_xy": [float(candidate_center[0]), float(candidate_center[1])],
            "goal_offset_m": float(goal_offset),
            "goal_yaw_deg": math.degrees(float(yaw)),
            **reverse_yaw_info,
            "path_length_m": float(np.hypot(np.diff(states[:, 0]), np.diff(states[:, 1])).sum()),
            "final_reverse_length_m": float(result.terminal_dock.get("distance_m", 0.0)),
            "terminal_dock": dict(result.terminal_dock),
            "min_clearance_m": float(result.min_clearance_m),
            "tracking_safety_margin_m": float(vehicle.safety_margin),
            "approach_side": approach_side,
            "target_range_m": float(target_range_m),
            "far_edge_route": bool(far_edge_route),
            "prefer_shortest_terminal": bool(prefer_shortest_terminal),
            "opposite_lateral_excursion_m": float(opposite_excursion),
            "opposite_vehicle_center_excursion_m": float(
                opposite_center_excursion
            ),
            "opposite_lateral_boundary_m": (
                float(opposite_boundary_m)
                if opposite_boundary_m is not None
                else None
            ),
            "min_turning_radius_m": float(vehicle.min_turning_radius),
            "vehicle_specs": dict(vehicle_specs or {}),
            "final_vehicle_corners": final_corners,
            "vehicle_inside_selected_slot": bool(inside),
            "slot_fit_enforced": False,
            "path_quality_score": float(quality_score),
            "path_quality": quality_metrics,
            "planner_expansions": int(result.expansions),
            "analytic_expansions": int(result.analytic_expansions),
            "elapsed_s": float(time.perf_counter() - started),
            "planning_budget_s": float(total_budget_s),
        }
        successes.append((float(quality_score), payload))

    if successes:
        successes.sort(key=lambda item: item[0])
        selected = successes[0][1]
        selected["evaluated_candidate_count"] = len(successes)
        selected["elapsed_s"] = float(time.perf_counter() - started)
        selected["initial_start_direction"] = int(start_direction)
        selected_quality = selected.get("path_quality") or {}
        opposite_budget_s = remaining_hard_budget_s()
        retry_opposite = bool(
            compare_opposite_start
            and start_pose is None
            and not force_topology_first
            and total_budget_s >= 10.0
            and opposite_budget_s >= 0.50
            and int(selected_quality.get("gear_switches", 0)) >= 3
        )
        if retry_opposite:
            opposite = plan_live_cvt_prediction(
                prediction,
                vehicle_specs=vehicle_specs,
                bev_cfg=bev_cfg,
                # The opposite direction shares the original global
                # deadline.  It must not start a second full-duration search.
                max_time_s=opposite_budget_s,
                start_direction=-int(start_direction),
                target_slot=target,
                forward_speed_kmh=forward_speed_kmh,
                reverse_speed_kmh=reverse_speed_kmh,
                terminal_speed_kmh=terminal_speed_kmh,
                terminal_alignment_speed_kmh=(
                    terminal_alignment_speed_kmh
                ),
                initial_speed_kmh=initial_speed_kmh,
                parking_boundary_polygon_xy=(
                    parking_boundary_polygon_xy
                ),
                start_pose=None,
                force_topology_first=False,
                compare_opposite_start=False,
                goal_yaw_override_deg=goal_yaw_override_deg,
                planner_algorithm=planner_algorithm,
            )

            def execution_rank(plan):
                quality = (plan or {}).get("path_quality") or {}
                if not bool((plan or {}).get("trackable")):
                    return float("inf")
                return (
                    float(quality.get("path_length_m", float("inf")))
                    + 5.0 * float(quality.get("gear_switches", 0))
                    + 0.02
                    * float(
                        quality.get(
                            "steering_total_variation_deg",
                            0.0,
                        )
                    )
                )

            candidate_summaries = []
            for candidate_index, candidate in enumerate(
                (selected, opposite)
            ):
                quality = (candidate or {}).get("path_quality") or {}
                candidate_summaries.append(
                    {
                        "start_direction": int(
                            candidate.get(
                                "initial_start_direction",
                                (
                                    int(start_direction)
                                    if candidate_index == 0
                                    else -int(start_direction)
                                ),
                            )
                        ),
                        "trackable": bool(candidate.get("trackable")),
                        "path_length_m": candidate.get("path_length_m"),
                        "gear_switches": quality.get("gear_switches"),
                        "execution_rank": execution_rank(candidate),
                    }
                )
            if execution_rank(opposite) + 1e-6 < execution_rank(selected):
                selected = opposite
            selected_quality = selected.get("path_quality") or {}
            selected["dual_start_direction_selection"] = True
            selected["start_direction_candidates"] = candidate_summaries
            selected["collision_policy"] = dict(
                selected.get("collision_policy") or {}
            )
            if float(
                selected_quality.get(
                    "max_same_gear_steer_jump_deg",
                    0.0,
                )
            ) > 100.0:
                selected["collision_policy"][
                    "time_critical_route"
                ] = True
            selected["elapsed_s"] = float(time.perf_counter() - started)
            selected["planning_budget_s"] = float(total_budget_s)
        return selected

    # The selected slot is authoritative.  If the staged terminal approach is
    # too constrained or consumes its search budget, make one final direct
    # collision-checked Hybrid A*/Reeds-Shepp attempt to the same selected
    # slot.  This deliberately relaxes only the perfectly straight docking
    # shape.  It still requires the selected reverse-only yaw and a continuous
    # final reverse segment, in addition to hard collision checking.
    search_deadline = hard_deadline
    fallback_deadline = hard_deadline
    vehicle = vehicle_config_from_live_specs(vehicle_specs)
    vehicle.safety_margin = 0.15
    direct_fallback_obstacle = cv2.erode(
        np.asarray(physical_obstacle, dtype=np.uint8),
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
    ).astype(bool)
    for _, yaw, candidate_center, goal_offset in planning_candidates[:6]:
        remaining = fallback_deadline - time.perf_counter()
        if remaining <= 0.05:
            break
        config = _wide_detour_planner_config(
            remaining,
            terminal_dock_enabled=False,
        )
        # The conservative LiDAR layer already failed every straight staging
        # topology.  Remove its artificial 10 cm dilation and one outer raster
        # shell for this final direct route.  The full vehicle rectangle, a
        # 15 cm tracking margin, measured cells, and continuous collision
        # checks remain active.
        planner = make_planner(
            vehicle,
            config,
            direct_fallback_obstacle,
        )
        goal = vehicle.center_to_rear(float(candidate_center[0]), float(candidate_center[1]), float(yaw))
        result = planner.plan(start, goal, start_direction=start_direction)
        if not result.success:
            failures.append("direct fallback: {}".format(result.message))
            continue

        # The direct fallback also uses its weighted result only as a topology
        # seed.  Never hand a coarse feasibility path to the controller.
        topology_result = result
        direct_fallback_guided_refined = False
        refinement_remaining = remaining_budget_s()
        if refinement_remaining <= 0.10:
            failures.append(
                "direct fallback quality refinement skipped: global planning deadline"
            )
            break
        refinement_config = _guided_quality_planner_config(
            min(
                refinement_remaining,
                max(1.50, 0.40 * total_budget_s),
            )
        )
        refinement_config.terminal_dock_enabled = False
        refinement_planner = make_planner(
            vehicle,
            refinement_config,
            direct_fallback_obstacle,
            guide_states=topology_result.states,
            guide_weight=4.0,
            guide_free_radius_m=0.80,
        )
        refined_result = refinement_planner.plan(start, goal, start_direction=start_direction)
        if not refined_result.success:
            failures.append(
                "direct fallback quality refinement: {}; retaining the "
                "continuous collision-checked topology".format(
                    refined_result.message
                )
            )
            result = topology_result
        else:
            topology_score, _ = _candidate_quality(
                topology_result,
                np.asarray(topology_result.states, dtype=np.float64),
                vehicle,
                goal_offset,
            )
            refined_score, _ = _candidate_quality(
                refined_result,
                np.asarray(refined_result.states, dtype=np.float64),
                vehicle,
                goal_offset,
            )
            if refined_score > topology_score + 1e-6:
                failures.append(
                    "direct fallback quality refinement did not improve the topology path "
                    "({:.2f} > {:.2f}); accepting the validated guided path".format(
                        refined_score,
                        topology_score,
                    )
                )
            result = refined_result
            config = refinement_config
            direct_fallback_guided_refined = True
        states = np.asarray(result.states, dtype=np.float64)
        trailing_reverse_m = _trailing_reverse_length(states)
        if int(states[-1, 3]) >= 0 or trailing_reverse_m + 1e-6 < MIN_REVERSE_PARK_TERMINAL_M:
            failures.append(
                "direct fallback rejected: reverse-only terminal segment {:.2f}m < {:.2f}m".format(
                    trailing_reverse_m,
                    MIN_REVERSE_PARK_TERMINAL_M,
                )
            )
            continue
        trajectory, trajectory_profile = time_parameterize_trajectory(
            states,
            vehicle,
            SpeedTrajectoryConfig(
                forward_speed_kmh=float(forward_speed_kmh),
                reverse_speed_kmh=float(reverse_speed_kmh),
                terminal_speed_kmh=float(terminal_speed_kmh),
                terminal_alignment_speed_kmh=float(terminal_alignment_speed_kmh),
            ),
            initial_speed_kmh=float(initial_speed_kmh),
        )
        final = states[-1]
        final_corners = vehicle.corners_from_rear(float(final[0]), float(final[1]), float(final[2]))
        inside = all(point_in_polygon(corner, polygon, tolerance=0.18) for corner in final_corners)
        centers = [vehicle.rear_to_center(float(row[0]), float(row[1]), float(row[2]))[:2] for row in states]
        quality_score, quality_metrics = _candidate_quality(result, states, vehicle, goal_offset)
        fallback_info = {
            "enabled": False,
            "mode": "reverse_only_selected_slot_fallback",
            "direction": int(states[-1, 3]),
            "distance_m": float(trailing_reverse_m),
            "reason": "staged terminal docking was unavailable",
        }
        return {
            "ok": True,
            "trackable": True,
            "planner_kind": (
                "precise_hybrid_astar_selected_slot_fallback"
                if planner_algorithm == PLANNER_HYBRID_ASTAR
                else "{}_parking_developed_selected_slot_fallback".format(
                    planner_algorithm
                )
            ),
            "planner_algorithm": planner_algorithm,
            "planner_display_name": planner_display_name(
                planner_algorithm
            ),
            "planner_diagnostics": dict(result.validation or {}),
            "search_profile": (
                "selected_slot_direct_guided_physical_clearance"
                if direct_fallback_guided_refined
                else "selected_slot_direct_topology_physical_clearance"
            ),
            "parking_mode": "reverse_only",
            "reference_point": "rear_axle",
            "message": "selected-slot direct fallback: {}".format(result.message),
            "path_xy": [[float(x), float(y)] for x, y in centers],
            "rear_path_xy": states[:, :2].tolist(),
            "states": states.tolist(),
            "trajectory": trajectory,
            "trajectory_profile": trajectory_profile,
            "target_slot": target,
            "selected_slot_center_xy": [float(center[0]), float(center[1])],
            "goal_center_xy": [float(candidate_center[0]), float(candidate_center[1])],
            "goal_offset_m": float(
                math.hypot(float(candidate_center[0]) - float(center[0]), float(candidate_center[1]) - float(center[1]))
            ),
            "goal_yaw_deg": math.degrees(float(yaw)),
            **reverse_yaw_info,
            "path_length_m": float(np.hypot(np.diff(states[:, 0]), np.diff(states[:, 1])).sum()),
            "final_reverse_length_m": float(trailing_reverse_m),
            "terminal_dock": fallback_info,
            "min_clearance_m": float(result.min_clearance_m),
            "tracking_safety_margin_m": float(vehicle.safety_margin),
            "collision_policy": {
                "approach": "exact_vehicle_on_filtered_lidar_cells",
                "terminal": "exact_vehicle_on_filtered_lidar_cells",
                "physical_vehicle_footprint_preserved": True,
                "removed_lidar_dilation_m": float(
                    (prediction.get("lidar_object_summary") or {}).get(
                        "safety_margin_m",
                        0.10,
                    )
                ),
                "removed_outer_raster_shell_m": 0.10,
                "direct_fallback_guided_refinement": bool(
                    direct_fallback_guided_refined
                ),
            },
            "approach_side": approach_side,
            "target_range_m": float(target_range_m),
            "far_edge_route": bool(far_edge_route),
            "prefer_shortest_terminal": bool(prefer_shortest_terminal),
            "min_turning_radius_m": float(vehicle.min_turning_radius),
            "vehicle_specs": dict(vehicle_specs or {}),
            "final_vehicle_corners": final_corners,
            "vehicle_inside_selected_slot": bool(inside),
            "slot_fit_enforced": False,
            "path_quality_score": float(quality_score),
            "path_quality": quality_metrics,
            "planner_expansions": int(result.expansions),
            "analytic_expansions": int(result.analytic_expansions),
            "elapsed_s": float(time.perf_counter() - started),
            "planning_budget_s": float(total_budget_s),
        }

    # A fixed forward start is not complete in tight lots: some valid routes
    # are reachable only when the first motion is reverse.  Retry that
    # topology only after the full primary search fails, so common cases keep
    # their original latency while failure recovery gains a second homotopy.
    opposite_budget_s = remaining_hard_budget_s()
    if (
        compare_opposite_start
        and start_pose is None
        and not force_topology_first
        and total_budget_s >= 10.0
        and opposite_budget_s >= 0.50
    ):
        opposite = plan_live_cvt_prediction(
            prediction,
            vehicle_specs=vehicle_specs,
            bev_cfg=bev_cfg,
            # Failure recovery used to allocate up to twice the original
            # budget after the primary search, turning a nominal 30 s click
            # into a 90 s freeze.  Consume only time left before the original
            # hard deadline.
            max_time_s=opposite_budget_s,
            start_direction=-int(start_direction),
            target_slot=target,
            forward_speed_kmh=forward_speed_kmh,
            reverse_speed_kmh=reverse_speed_kmh,
            terminal_speed_kmh=terminal_speed_kmh,
            terminal_alignment_speed_kmh=terminal_alignment_speed_kmh,
            initial_speed_kmh=initial_speed_kmh,
            parking_boundary_polygon_xy=parking_boundary_polygon_xy,
            start_pose=None,
            force_topology_first=False,
            compare_opposite_start=False,
            goal_yaw_override_deg=goal_yaw_override_deg,
            planner_algorithm=planner_algorithm,
        )
        if opposite.get("trackable"):
            opposite["dual_start_direction_selection"] = True
            opposite["start_direction_candidates"] = [
                {
                    "start_direction": int(start_direction),
                    "trackable": False,
                    "failure": "primary topology exhausted",
                },
                {
                    "start_direction": -int(start_direction),
                    "trackable": True,
                    "path_length_m": opposite.get("path_length_m"),
                    "gear_switches": (
                        opposite.get("path_quality") or {}
                    ).get("gear_switches"),
                },
            ]
            opposite["elapsed_s"] = float(
                time.perf_counter() - started
            )
            opposite["planning_budget_s"] = float(total_budget_s)
            return opposite

    detail = " | ".join(failures[-3:]) if failures else "planning time limit"
    failed = _failed(
        "reverse-only precise terminal docking failed: {}".format(detail),
        target,
        planner_algorithm,
    )
    failed["elapsed_s"] = float(time.perf_counter() - started)
    failed["planning_budget_s"] = float(total_budget_s)
    return failed
