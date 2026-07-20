#!/usr/bin/env python3
"""Adapt one live CAA-grid CVT prediction to the precise Hybrid A* planner."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from hybrid_astar_8ch_bev import (
    BEV_SIZE,
    HybridAStarPlanner,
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
            if abs(float(center[0])) <= 0.5 * vehicle.length + 0.8 and abs(float(center[1])) <= 0.5 * vehicle.width + 0.8:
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

    rows = np.linspace(float(bev_cfg["x_max"]), float(bev_cfg["x_min"]), BEV_SIZE, endpoint=False)
    cols = np.linspace(float(bev_cfg["y_min"]), float(bev_cfg["y_max"]), BEV_SIZE, endpoint=False)
    ego_clear = (
        (np.abs(rows[:, None] - vehicle.bbox_center_x) <= 0.5 * vehicle.length + 0.55)
        & (np.abs(cols[None, :] - vehicle.bbox_center_y) <= 0.5 * vehicle.width + 0.45)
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


def _failed(message, target=None):
    return {
        "ok": False,
        "trackable": False,
        "planner_kind": "precise_hybrid_astar_terminal_dock",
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
    terminal_speed_kmh=1.5,
    terminal_alignment_speed_kmh=1.0,
    initial_speed_kmh=0.0,
):
    """Generate an exact ego-frame parking path from one live CVT result."""
    if prediction is None:
        return _failed("no CVT prediction")
    target = target_slot if target_slot is not None else select_target_slot(prediction)
    if target is None:
        return _failed("no free parking slot")
    if bool(target.get("occupied", False)):
        return _failed("no free parking slot; occupied fallback is forbidden for auto parking", target)
    polygon = target.get("polygon_xy") or []
    center = target.get("center_xy") or []
    if len(polygon) < 3 or len(center) < 2:
        return _failed("target slot has no valid geometry", target)

    bev_cfg = dict(DEFAULT_BEV_CFG if bev_cfg is None else bev_cfg)
    vehicle = vehicle_config_from_live_specs(vehicle_specs)
    approach_side = (
        "right"
        if float(center[1]) < float(vehicle.bbox_center_y)
        else "left"
    )
    # CARLA's closed-loop steering response is measurably asymmetric in the
    # reverse arc. Keep the smaller envelope on left approaches so Hybrid A*
    # does not choose an outbound detour, and reserve the empirically required
    # extra clearance on right approaches where the controller cuts inward.
    vehicle.safety_margin = 0.25 if approach_side == "right" else 0.18
    obstacle = obstacle_mask_from_prediction(prediction, target, vehicle, bev_cfg)
    physical_obstacle = obstacle_mask_from_prediction(
        prediction,
        target,
        vehicle,
        bev_cfg,
        lidar_clearance_mode="physical",
    )
    start = vehicle.center_to_rear(vehicle.bbox_center_x, vehicle.bbox_center_y, 0.0)
    ego_center = (float(vehicle.bbox_center_x), float(vehicle.bbox_center_y))
    reverse_yaw, reverse_yaw_info = _select_reverse_parking_yaw(target, center, ego_center)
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

    def remaining_budget_s():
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
        # Give the smooth high-resolution profile one short chance on simple
        # scenes, then preserve most of the wall-clock budget for the much
        # faster obstacle-detour search.  Difficult live scenes used to spend
        # five seconds here before the feasible search even started.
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
        )
        planner = HybridAStarPlanner(vehicle, config, obstacle)
        goal = vehicle.center_to_rear(float(candidate_center[0]), float(candidate_center[1]), float(yaw))
        result = planner.plan_with_terminal_dock(start, goal, start_direction=start_direction)
        search_profile = "quality_precise"
        collision_policy = {
            "approach": "conservative_lidar_safety_dilation",
            "terminal": "conservative_lidar_safety_dilation",
            "physical_vehicle_footprint_preserved": True,
        }
        if not result.success:
            failures.append("quality search: {}".format(result.message))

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
                    max(2.50, 0.50 * total_budget_s),
                )
                config = _wide_detour_planner_config(
                    detour_budget,
                    terminal_dock_enabled=True,
                )
                planner = HybridAStarPlanner(vehicle, config, obstacle)
                result = planner.plan_with_terminal_dock(start, goal, start_direction=start_direction)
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
                    planner = HybridAStarPlanner(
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

                # The weighted coarse result decides only the homotopy (which
                # side of the obstacle to use).  It is never accepted blindly
                # as the final controller path.  Re-run a high-resolution,
                # low-weight search inside a soft corridor around that route
                # and explicitly minimize gear changes, steering variation,
                # steering effort and obstacle proximity.
                topology_result = result
                refinement_remaining = remaining_budget_s()
                if total_budget_s < 10.0:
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
                    refinement_obstacle = obstacle
                    terminal_obstacle = None
                    if search_profile == "physical_clearance_detour":
                        refinement_obstacle = physical_obstacle
                        terminal_obstacle = physical_obstacle
                        refinement_config.heuristic_inflation = 0.0
                        refinement_config.proximity_distance = 0.55
                        refinement_config.proximity_cost = 0.40
                    refinement_planner = HybridAStarPlanner(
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

        final = result.states[-1]
        final_corners = vehicle.corners_from_rear(float(final[0]), float(final[1]), float(final[2]))
        inside = all(point_in_polygon(corner, polygon, tolerance=0.18) for corner in final_corners)
        dock_ok = (
            result.terminal_dock.get("mode") == "aligned_zero_steer_reverse"
            and float(result.terminal_dock.get("distance_m", 0.0)) + 1e-6 >= config.terminal_dock_min_length_m
        )
        if not dock_ok:
            failures.append("terminal docking constraint was not satisfied")
            continue

        states = np.asarray(result.states, dtype=np.float64)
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
        centers = [vehicle.rear_to_center(float(row[0]), float(row[1]), float(row[2]))[:2] for row in states]
        quality_score, quality_metrics = _candidate_quality(result, states, vehicle, goal_offset)
        planner_kind = (
            "precise_hybrid_astar_physical_clearance_detour_refined"
            if search_profile == "physical_clearance_detour_refined"
            else
            "precise_hybrid_astar_terminal_dock_detour_refined"
            if search_profile == "wide_detour_quality_refined"
            else "precise_hybrid_astar_terminal_dock_detour"
            if search_profile.startswith("wide_detour_")
            else "precise_hybrid_astar_terminal_dock"
        )
        payload = {
            "ok": True,
            "trackable": True,
            "planner_kind": planner_kind,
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
        return selected

    # The selected slot is authoritative.  If the staged terminal approach is
    # too constrained or consumes its search budget, make one final direct
    # collision-checked Hybrid A*/Reeds-Shepp attempt to the same selected
    # slot.  This deliberately relaxes only the perfectly straight docking
    # shape.  It still requires the selected reverse-only yaw and a continuous
    # final reverse segment, in addition to hard collision checking.
    fallback_deadline = hard_deadline
    for _, yaw, candidate_center, goal_offset in planning_candidates[:6]:
        remaining = fallback_deadline - time.perf_counter()
        if remaining <= 0.05:
            break
        config = _wide_detour_planner_config(
            remaining,
            terminal_dock_enabled=False,
        )
        planner = HybridAStarPlanner(vehicle, config, obstacle)
        goal = vehicle.center_to_rear(float(candidate_center[0]), float(candidate_center[1]), float(yaw))
        result = planner.plan(start, goal, start_direction=start_direction)
        if not result.success:
            failures.append("direct fallback: {}".format(result.message))
            continue

        # The direct fallback also uses its weighted result only as a topology
        # seed.  Never hand a coarse feasibility path to the controller.
        topology_result = result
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
        refinement_planner = HybridAStarPlanner(
            vehicle,
            refinement_config,
            obstacle,
            guide_states=topology_result.states,
            guide_weight=4.0,
            guide_free_radius_m=0.80,
        )
        refined_result = refinement_planner.plan(start, goal, start_direction=start_direction)
        if not refined_result.success:
            failures.append("direct fallback quality refinement: {}".format(refined_result.message))
            continue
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
                "({:.2f} > {:.2f})".format(refined_score, topology_score)
            )
            continue
        result = refined_result
        config = refinement_config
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
            "planner_kind": "precise_hybrid_astar_selected_slot_fallback",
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
            "approach_side": approach_side,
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

    detail = " | ".join(failures[-3:]) if failures else "planning time limit"
    failed = _failed(
        "reverse-only precise terminal docking failed: {}".format(detail),
        target,
    )
    failed["elapsed_s"] = float(time.perf_counter() - started)
    failed["planning_budget_s"] = float(total_budget_s)
    return failed
