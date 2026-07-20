#!/usr/bin/env python3
"""Lightweight Hybrid A* style planner for ego-frame BEV parking visualization.

The planner operates in the same BEV convention used by the CAA-grid CVT
inference UI:

    x+ is ego-forward, y+ is ego-right, yaw=0 points along x+.

It is intentionally dependency-light so it can run inside the CARLA Python
process. This is not the full CAA planner: it has no 2D obstacle heuristic,
Reeds-Shepp analytic expansion, or smoothing pass. The planning state uses the
rear-center reference point, while path_xy is converted back to vehicle-center
points for drawing on the BEV panel.
"""

import heapq
import math
import time

import numpy as np


DEFAULT_BEV_CFG = {
    "x_min": -10.0,
    "x_max": 10.0,
    "y_min": -10.0,
    "y_max": 10.0,
    "output_h": 200,
    "output_w": 200,
}


def wrap_pi(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def angle_diff(a, b):
    return abs(wrap_pi(float(a) - float(b)))


def ordered_polygon(points):
    pts = np.asarray(points, dtype=np.float32).reshape((-1, 2))
    if len(pts) < 3:
        return pts
    center = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))
    return pts[order]


def point_in_polygon(point, polygon):
    x, y = float(point[0]), float(point[1])
    pts = np.asarray(polygon, dtype=np.float32).reshape((-1, 2))
    if len(pts) < 3:
        return False
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        xi, yi = float(pts[i, 0]), float(pts[i, 1])
        xj, yj = float(pts[j, 0]), float(pts[j, 1])
        crosses = (yi > y) != (yj > y)
        if crosses:
            denom = yj - yi
            if abs(denom) < 1e-9:
                denom = 1e-9
            x_at_y = (xj - xi) * (y - yi) / denom + xi
            if x < x_at_y:
                inside = not inside
        j = i
    return inside


def polygon_yaw_rad(points):
    pts = ordered_polygon(points)
    if len(pts) < 2:
        return 0.0
    best_len = -1.0
    best_vec = None
    for i in range(len(pts)):
        d = pts[(i + 1) % len(pts)] - pts[i]
        length = float(np.linalg.norm(d))
        if length > best_len:
            best_len = length
            best_vec = d
    if best_vec is None:
        return 0.0
    return math.atan2(float(best_vec[1]), float(best_vec[0]))


def _unique_yaws(yaws, tol=math.radians(8.0)):
    out = []
    for yaw in yaws:
        value = wrap_pi(float(yaw))
        if all(angle_diff(value, existing) > tol for existing in out):
            out.append(value)
    return out


def _candidate_goal_yaws(target, polygon):
    yaws = []
    if target is not None and target.get("yaw_deg") is not None:
        try:
            yaws.append(math.radians(float(target.get("yaw_deg"))))
        except Exception:
            pass
    poly_yaw = polygon_yaw_rad(polygon)
    yaws.extend([poly_yaw, poly_yaw + 0.5 * math.pi])
    return _unique_yaws(yaws)


def _dedupe_goals(goals, xy_tol=0.05, yaw_tol=math.radians(8.0)):
    out = []
    for gx, gy, gyaw in goals:
        duplicate = False
        for ox, oy, oyaw in out:
            if math.hypot(float(gx) - float(ox), float(gy) - float(oy)) <= xy_tol and angle_diff(gyaw, oyaw) <= yaw_tol:
                duplicate = True
                break
        if not duplicate:
            out.append((float(gx), float(gy), wrap_pi(float(gyaw))))
    return out


def polygon_dims(points):
    pts = ordered_polygon(points)
    if len(pts) < 4:
        return 0.0, 0.0
    edges = []
    for i in range(len(pts)):
        edges.append(float(np.linalg.norm(pts[(i + 1) % len(pts)] - pts[i])))
    if len(edges) < 4:
        return max(edges), min(edges)
    a = 0.5 * (edges[0] + edges[2])
    b = 0.5 * (edges[1] + edges[3])
    return max(a, b), min(a, b)


def _wheel_position_meters(wheel):
    pos = getattr(wheel, "position", None)
    if pos is None:
        return None
    try:
        x = float(getattr(pos, "x"))
        y = float(getattr(pos, "y"))
        z = float(getattr(pos, "z"))
    except Exception:
        return None
    # CARLA wheel positions have appeared as centimeters in several versions.
    # Bounding boxes are meters, so normalize obviously-centimeter values.
    scale = 0.01 if max(abs(x), abs(y), abs(z)) > 20.0 else 1.0
    return x * scale, y * scale, z * scale


def _wheel_axle_metrics(wheels):
    positions = []
    for wheel in wheels or []:
        item = _wheel_position_meters(wheel)
        if item is not None:
            positions.append(item)
    if len(positions) < 2:
        return None

    positions = sorted(positions, key=lambda item: item[0])
    xs = [item[0] for item in positions]
    if max(xs) - min(xs) < 0.50:
        return None

    split = max(1, len(positions) // 2)
    rear = positions[:split]
    front = positions[-split:]
    rear_x = float(np.mean([item[0] for item in rear]))
    front_x = float(np.mean([item[0] for item in front]))
    rear_y = float(np.mean([item[1] for item in rear]))
    front_y = float(np.mean([item[1] for item in front]))
    track_width = 0.0
    if len(positions) >= 4:
        track_width = float(max(item[1] for item in positions) - min(item[1] for item in positions))
    wheel_base = float(front_x - rear_x)
    if not (1.0 <= wheel_base <= 5.0):
        return None
    return {
        "front_axle_x": front_x,
        "front_axle_y": front_y,
        "rear_axle_x": rear_x,
        "rear_axle_y": rear_y,
        "wheel_base": wheel_base,
        "track_width": track_width,
    }


def vehicle_specs_from_actor(vehicle, cfg=None):
    cfg = cfg or {}
    ego_cfg = (cfg.get("ego_filter") or {}) if isinstance(cfg, dict) else {}
    actor_type = str(getattr(vehicle, "type_id", ""))
    documented_model3 = actor_type == "vehicle.tesla.model3"
    half_length = 2.3958897590637207 if documented_model3 else 2.3
    half_width = 1.081725001335144 if documented_model3 else 1.0
    bbox_center_x = 0.029219968244433403 if documented_model3 else 0.0
    bbox_center_y = 0.000005 if documented_model3 else 0.0
    wheel_base = 3.004647 if documented_model3 else 2.85
    # CARLA stores 70 deg per front wheel.  Convert 98% of the inner-wheel
    # limit through the measured 1.666828 m front track to an equivalent
    # rear-axle bicycle angle used by this planner.
    if documented_model3:
        inner_steer = math.radians(70.0 * 0.98)
        inner_radius = wheel_base / math.tan(inner_steer)
        max_steer_rad = math.atan(wheel_base / (inner_radius + 0.5 * 1.666828))
    else:
        max_steer_rad = math.radians(35.0)
    front_axle_x = 1.618230 if documented_model3 else None
    front_axle_y = -0.000002 if documented_model3 else 0.0
    rear_axle_x = -1.386417 if documented_model3 else None
    rear_axle_y = 0.000002 if documented_model3 else 0.0
    track_width = 1.666828 if documented_model3 else 0.0
    spec_source = "tesla_model3_runtime_spec_20260712" if documented_model3 else "fallback"

    try:
        extent = vehicle.bounding_box.extent
        location = vehicle.bounding_box.location
        half_length = max(0.5, float(abs(extent.x)))
        half_width = max(0.35, float(abs(extent.y)))
        bbox_center_x = float(getattr(location, "x", 0.0))
        bbox_center_y = float(getattr(location, "y", 0.0))
        spec_source = "tesla_model3_runtime_spec_20260712+bbox" if documented_model3 else "bbox"
    except Exception:
        if ego_cfg:
            half_length = 0.5 * (
                abs(float(ego_cfg.get("x_min", -2.8))) + abs(float(ego_cfg.get("x_max", 2.8)))
            )
            half_width = 0.5 * (
                abs(float(ego_cfg.get("y_min", -1.2))) + abs(float(ego_cfg.get("y_max", 1.2)))
            )

    try:
        physics = vehicle.get_physics_control()
        wheels = list(getattr(physics, "wheels", []) or [])
        if not documented_model3:
            steer_angles = [
                abs(float(getattr(wheel, "max_steer_angle", 0.0)))
                for wheel in wheels
            ]
            steer_angles = [value for value in steer_angles if value > 0.0]
            if steer_angles:
                max_steer_rad = math.radians(max(steer_angles))
            axle_metrics = _wheel_axle_metrics(wheels)
            if axle_metrics is not None:
                wheel_base = float(axle_metrics["wheel_base"])
                front_axle_x = float(axle_metrics["front_axle_x"])
                front_axle_y = float(axle_metrics["front_axle_y"])
                rear_axle_x = float(axle_metrics["rear_axle_x"])
                rear_axle_y = float(axle_metrics["rear_axle_y"])
                track_width = float(axle_metrics.get("track_width", 0.0))
                spec_source = "bbox+wheels"
    except Exception:
        pass

    if rear_axle_x is None or front_axle_x is None:
        wheel_base = max(1.8, min(3.4, half_length * 1.25))
        rear_axle_to_bbox_center = max(0.45, min(half_length - 0.10, 0.5 * wheel_base))
        rear_axle_x = bbox_center_x - rear_axle_to_bbox_center
        rear_axle_y = bbox_center_y
        front_axle_x = rear_axle_x + wheel_base
        front_axle_y = bbox_center_y

    rear_axle_to_center = float(bbox_center_x - rear_axle_x)
    rear_axle_lateral_offset = float(bbox_center_y - rear_axle_y)
    max_steer_rad = max(math.radians(5.0), min(math.radians(75.0), float(max_steer_rad)))
    min_turning_radius = float(wheel_base / max(1e-6, math.tan(max_steer_rad)))

    return {
        "half_length": float(half_length),
        "half_width": float(half_width),
        "wheel_base": float(wheel_base),
        "max_steer_rad": float(max_steer_rad),
        "min_turning_radius": float(abs(min_turning_radius)),
        "bbox_center_x": float(bbox_center_x),
        "bbox_center_y": float(bbox_center_y),
        "front_axle_x": float(front_axle_x),
        "front_axle_y": float(front_axle_y),
        "rear_axle_x": float(rear_axle_x),
        "rear_axle_y": float(rear_axle_y),
        "rear_axle_to_center": float(rear_axle_to_center),
        "rear_axle_lateral_offset": float(rear_axle_lateral_offset),
        "track_width": float(track_width),
        "front_wheel_max_steer_deg": 70.0 if documented_model3 else math.degrees(max_steer_rad),
        "steering_curve": [[0.0, 1.0], [20.0, 0.9], [60.0, 0.8], [120.0, 0.7]],
        "forward_speed_limit_kmh": 12.0,
        "reverse_speed_limit_kmh": 10.0,
        "safety_margin": 0.18,
        "collision_sample_spacing": 0.22,
        "spec_source": spec_source,
    }


def _normalize_specs(vehicle_specs):
    specs = dict(vehicle_specs or {})
    specs.setdefault("half_length", 2.3)
    specs.setdefault("half_width", 1.0)
    specs.setdefault("wheel_base", 2.85)
    specs.setdefault("max_steer_rad", math.radians(35.0))
    specs.setdefault("safety_margin", 0.18)
    specs.setdefault("collision_sample_spacing", 0.22)
    specs.setdefault("bbox_center_x", 0.0)
    specs.setdefault("bbox_center_y", 0.0)
    specs.setdefault("rear_axle_y", 0.0)
    if "rear_axle_to_center" not in specs:
        half_l = float(specs.get("half_length", 2.3))
        wheel_base = float(specs.get("wheel_base", 2.85))
        specs["rear_axle_to_center"] = max(0.45, min(half_l - 0.10, 0.5 * wheel_base))
    specs.setdefault("rear_axle_lateral_offset", 0.0)
    if "rear_axle_x" not in specs:
        specs["rear_axle_x"] = float(specs.get("bbox_center_x", 0.0)) - float(specs["rear_axle_to_center"])
    if "front_axle_x" not in specs:
        specs["front_axle_x"] = float(specs["rear_axle_x"]) + float(specs.get("wheel_base", 2.85))
    specs.setdefault(
        "min_turning_radius",
        abs(float(specs.get("wheel_base", 2.85)) / max(1e-6, math.tan(float(specs.get("max_steer_rad", math.radians(35.0)))))),
    )
    return specs


def _rear_axle_to_center(specs):
    return float(_normalize_specs(specs).get("rear_axle_to_center", 1.35))


def _rear_to_bbox_offset(specs):
    normalized = _normalize_specs(specs)
    return (
        float(normalized.get("rear_axle_to_center", 1.35)),
        float(normalized.get("rear_axle_lateral_offset", 0.0)),
    )


def _rear_pose_to_center(x, y, yaw, specs):
    offset_x, offset_y = _rear_to_bbox_offset(specs)
    c = math.cos(float(yaw))
    s = math.sin(float(yaw))
    return (
        float(x) + c * offset_x - s * offset_y,
        float(y) + s * offset_x + c * offset_y,
        wrap_pi(float(yaw)),
    )


def _center_pose_to_rear(x, y, yaw, specs):
    offset_x, offset_y = _rear_to_bbox_offset(specs)
    c = math.cos(float(yaw))
    s = math.sin(float(yaw))
    return (
        float(x) - c * offset_x + s * offset_y,
        float(y) - s * offset_x - c * offset_y,
        wrap_pi(float(yaw)),
    )


def _reference_pose_to_rear(x, y, yaw, specs):
    normalized = _normalize_specs(specs)
    local_x = float(normalized.get("rear_axle_x", -_rear_axle_to_center(normalized)))
    local_y = float(normalized.get("rear_axle_y", 0.0))
    c = math.cos(float(yaw))
    s = math.sin(float(yaw))
    return (
        float(x) + c * local_x - s * local_y,
        float(y) + s * local_x + c * local_y,
        wrap_pi(float(yaw)),
    )


def _states_to_center_points(states, specs):
    points = []
    for state in states or []:
        if len(state) < 3:
            continue
        cx, cy, _ = _rear_pose_to_center(state[0], state[1], state[2], specs)
        points.append([float(cx), float(cy)])
    return points


def _grid_index_from_xy(x, y, mask, bev_cfg):
    h, w = mask.shape[:2]
    x_min, x_max = float(bev_cfg["x_min"]), float(bev_cfg["x_max"])
    y_min, y_max = float(bev_cfg["y_min"]), float(bev_cfg["y_max"])
    if x < x_min or x >= x_max or y < y_min or y >= y_max:
        return None
    row = int((x_max - x) / max(1e-6, (x_max - x_min)) * h)
    col = int((y - y_min) / max(1e-6, (y_max - y_min)) * w)
    row = max(0, min(h - 1, row))
    col = max(0, min(w - 1, col))
    return row, col


def _point_in_bev(point, bev_cfg, margin=0.0):
    x, y = float(point[0]), float(point[1])
    return bool(
        float(bev_cfg["x_min"]) + margin <= x <= float(bev_cfg["x_max"]) - margin
        and float(bev_cfg["y_min"]) + margin <= y <= float(bev_cfg["y_max"]) - margin
    )


def _vehicle_sample_points(x, y, yaw, specs, spacing=None):
    if spacing is None:
        spacing = float(specs.get("collision_sample_spacing", 0.22))
    margin = float(specs.get("safety_margin", 0.0))
    half_l = float(specs.get("half_length", 2.3)) + margin
    half_w = float(specs.get("half_width", 1.0)) + margin
    nx = max(3, int(math.ceil((half_l * 2.0) / spacing)) + 1)
    ny = max(3, int(math.ceil((half_w * 2.0) / spacing)) + 1)
    xs = np.linspace(-half_l, half_l, nx)
    ys = np.linspace(-half_w, half_w, ny)
    c = math.cos(yaw)
    s = math.sin(yaw)
    out = []
    for lx in xs:
        for ly in ys:
            out.append((x + c * lx - s * ly, y + s * lx + c * ly))
    return out


def _vehicle_corners(x, y, yaw, specs):
    margin = float(specs.get("safety_margin", 0.0))
    half_l = float(specs.get("half_length", 2.3)) + margin
    half_w = float(specs.get("half_width", 1.0)) + margin
    local = [(-half_l, -half_w), (-half_l, half_w), (half_l, half_w), (half_l, -half_w)]
    c = math.cos(yaw)
    s = math.sin(yaw)
    return [(x + c * lx - s * ly, y + s * lx + c * ly) for lx, ly in local]


def _cross(a, b, c):
    return (float(b[0]) - float(a[0])) * (float(c[1]) - float(a[1])) - (float(b[1]) - float(a[1])) * (float(c[0]) - float(a[0]))


def _segments_intersect(a, b, c, d, eps=1e-7):
    ab_c = _cross(a, b, c)
    ab_d = _cross(a, b, d)
    cd_a = _cross(c, d, a)
    cd_b = _cross(c, d, b)
    if abs(ab_c) <= eps and min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps:
        return True
    if abs(ab_d) <= eps and min(a[0], b[0]) - eps <= d[0] <= max(a[0], b[0]) + eps and min(a[1], b[1]) - eps <= d[1] <= max(a[1], b[1]) + eps:
        return True
    if abs(cd_a) <= eps and min(c[0], d[0]) - eps <= a[0] <= max(c[0], d[0]) + eps and min(c[1], d[1]) - eps <= a[1] <= max(c[1], d[1]) + eps:
        return True
    if abs(cd_b) <= eps and min(c[0], d[0]) - eps <= b[0] <= max(c[0], d[0]) + eps and min(c[1], d[1]) - eps <= b[1] <= max(c[1], d[1]) + eps:
        return True
    return (ab_c * ab_d < 0.0) and (cd_a * cd_b < 0.0)


def _polygons_intersect(poly_a, poly_b):
    a = [tuple(item) for item in np.asarray(poly_a, dtype=np.float32).reshape((-1, 2)).tolist()]
    b = [tuple(item) for item in np.asarray(poly_b, dtype=np.float32).reshape((-1, 2)).tolist()]
    if len(a) < 3 or len(b) < 3:
        return False
    for idx in range(len(a)):
        a1, a2 = a[idx], a[(idx + 1) % len(a)]
        for jdx in range(len(b)):
            if _segments_intersect(a1, a2, b[jdx], b[(jdx + 1) % len(b)]):
                return True
    if point_in_polygon(a[0], b) or point_in_polygon(b[0], a):
        return True
    return False


def _pose_collides(x, y, yaw, obstacle_mask, obstacle_polygons, specs, bev_cfg):
    cx, cy, cyaw = _rear_pose_to_center(x, y, yaw, specs)
    corners = _vehicle_corners(cx, cy, cyaw, specs)
    x_min, x_max = float(bev_cfg["x_min"]), float(bev_cfg["x_max"])
    y_min, y_max = float(bev_cfg["y_min"]), float(bev_cfg["y_max"])
    for px, py in corners:
        if px < x_min or px > x_max or py < y_min or py > y_max:
            return True

    for polygon in obstacle_polygons:
        if _polygons_intersect(corners, polygon):
            return True

    samples = _vehicle_sample_points(cx, cy, cyaw, specs)
    for px, py in samples:
        if obstacle_mask is not None:
            idx = _grid_index_from_xy(px, py, obstacle_mask, bev_cfg)
            if idx is not None and obstacle_mask[idx] > 0:
                return True
        for polygon in obstacle_polygons:
            if point_in_polygon((px, py), polygon):
                return True
    return False


def _make_obstacle_data(prediction, vehicle_specs=None, bev_cfg=None, target_polygon=None):
    specs = dict(vehicle_specs or {})
    half_l = float(specs.get("half_length", 2.3))
    half_w = float(specs.get("half_width", 1.0))
    target_poly = ordered_polygon(target_polygon) if target_polygon is not None else None
    if target_poly is not None and len(target_poly) < 3:
        target_poly = None

    obstacle_polygons = []
    seen = set()
    for source_key in ("vehicles", "detections", "raw_detections"):
        for det in prediction.get(source_key) or []:
            if str(det.get("class", "")) != "vehicle":
                continue
            pts = det.get("polygon_xy")
            if not pts:
                continue
            arr = ordered_polygon(pts)
            if len(arr) < 3:
                continue
            center = arr.mean(axis=0)
            # The perception model can occasionally produce a vehicle blob on
            # the ego footprint. Treating that as a hard obstacle prevents any
            # path from being shown, so ignore near-ego vehicle polygons.
            if abs(float(center[0])) <= half_l + 0.7 and abs(float(center[1])) <= half_w + 0.7:
                continue
            if target_poly is not None and point_in_polygon(center, target_poly):
                continue
            key = tuple(np.round(arr.reshape(-1), 2).tolist())
            if key in seen:
                continue
            seen.add(key)
            obstacle_polygons.append(arr)

    obstacle_mask = None
    seg_mask = prediction.get("seg_mask")
    if seg_mask is not None:
        arr = np.asarray(seg_mask, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[0] >= 2:
            obstacle_mask = (arr[1] > 0).astype(np.uint8)
            if bev_cfg is not None:
                # Clear the ego footprint from the model vehicle mask. This is
                # deliberately a little larger than the car body because the UI
                # planner is a visualization aid and should not die on self-mask
                # noise.
                h, w = obstacle_mask.shape[:2]
                xs = np.linspace(float(bev_cfg["x_max"]), float(bev_cfg["x_min"]), h, endpoint=False)
                ys = np.linspace(float(bev_cfg["y_min"]), float(bev_cfg["y_max"]), w, endpoint=False)
                x_grid = xs[:, None]
                y_grid = ys[None, :]
                ego_clear = (
                    (np.abs(x_grid) <= half_l + 0.8)
                    & (np.abs(y_grid) <= half_w + 0.8)
                )
                obstacle_mask[ego_clear] = 0
    return obstacle_mask, obstacle_polygons


def _slot_score(slot):
    center = slot.get("center_xy") or [0.0, 0.0]
    distance = math.hypot(float(center[0]), float(center[1]))
    score = float(slot.get("score", 0.0))
    return distance - 0.15 * score


def select_target_slot(prediction):
    occupied_fallback = []
    for key in ("free_slots", "slots", "detections", "raw_detections"):
        items = prediction.get(key) or []
        candidates = []
        for item in items:
            if str(item.get("class", "parking")) != "parking":
                continue
            if not item.get("center_xy") or not item.get("polygon_xy"):
                continue
            if item.get("occupied"):
                occupied_fallback.append(item)
                continue
            candidates.append(item)
        if candidates:
            return sorted(candidates, key=_slot_score)[0]
    if occupied_fallback:
        return sorted(occupied_fallback, key=_slot_score)[0]
    return None


def _node_key(x, y, yaw, direction, xy_res, yaw_res):
    return (
        int(round(x / xy_res)),
        int(round(y / xy_res)),
        int(round(wrap_pi(yaw) / yaw_res)),
        int(direction),
    )


def _simulate_motion(x, y, yaw, direction, steer, step_m, wheel_base, substeps):
    cx, cy, cyaw = float(x), float(y), float(yaw)
    ds = float(step_m) / float(max(1, substeps))
    curvature = math.tan(float(steer)) / max(1e-6, float(wheel_base))
    trace = []
    for _ in range(max(1, substeps)):
        signed_ds = float(direction) * ds
        if abs(curvature) < 1e-8:
            cx += signed_ds * math.cos(cyaw)
            cy += signed_ds * math.sin(cyaw)
        else:
            next_yaw = cyaw + curvature * signed_ds
            cx += (math.sin(next_yaw) - math.sin(cyaw)) / curvature
            cy += (math.cos(cyaw) - math.cos(next_yaw)) / curvature
            cyaw = wrap_pi(next_yaw)
        trace.append((cx, cy, cyaw))
    return cx, cy, cyaw, trace


def _heuristic(x, y, yaw, goals):
    best = None
    for gx, gy, gyaw in goals:
        value = math.hypot(x - gx, y - gy) + 0.45 * angle_diff(yaw, gyaw)
        if best is None or value < best:
            best = value
    return float(best if best is not None else 0.0)


def _reconstruct(nodes, node_index):
    states = []
    idx = node_index
    while idx is not None:
        node = nodes[idx]
        states.append([node["x"], node["y"], node["yaw"], node["direction"], node.get("steer", 0.0)])
        idx = node["parent"]
    states.reverse()
    points = [[float(item[0]), float(item[1])] for item in states]
    return states, points


def _line_states(start_xy_yaw, end_xy_yaw, direction=1, spacing=0.35):
    sx, sy, syaw = float(start_xy_yaw[0]), float(start_xy_yaw[1]), float(start_xy_yaw[2])
    ex, ey, eyaw = float(end_xy_yaw[0]), float(end_xy_yaw[1]), float(end_xy_yaw[2])
    dist = max(1e-6, math.hypot(ex - sx, ey - sy))
    steps = max(2, int(math.ceil(dist / max(0.05, spacing))) + 1)
    states = []
    for idx in range(steps):
        t = float(idx) / float(steps - 1)
        x = sx + (ex - sx) * t
        y = sy + (ey - sy) * t
        yaw = wrap_pi(syaw + wrap_pi(eyaw - syaw) * t)
        states.append([x, y, yaw, int(direction)])
    return states, [[float(item[0]), float(item[1])] for item in states]


def _merge_paths(first, second):
    states_a, points_a = first
    states_b, points_b = second
    if states_a and states_b:
        states = states_a + states_b[1:]
        points = points_a + points_b[1:]
    else:
        states = states_a + states_b
        points = points_a + points_b
    return states, points


def _path_distance(states):
    total = 0.0
    for idx in range(1, len(states or [])):
        total += math.hypot(float(states[idx][0]) - float(states[idx - 1][0]), float(states[idx][1]) - float(states[idx - 1][1]))
    return total


def _final_reverse_distance(states):
    total = 0.0
    items = states or []
    for idx in range(len(items) - 1, 0, -1):
        if len(items[idx]) < 4 or int(items[idx][3]) >= 0:
            break
        total += math.hypot(float(items[idx][0]) - float(items[idx - 1][0]), float(items[idx][1]) - float(items[idx - 1][1]))
    return total


def _path_collision_free(states, obstacle_mask, obstacle_polygons, specs, bev_cfg):
    for state in states or []:
        if len(state) < 3:
            return False
        if _pose_collides(state[0], state[1], state[2], obstacle_mask, obstacle_polygons, specs, bev_cfg):
            return False
    return True


def _pack_plan(
    ok,
    message,
    states,
    rear_points,
    target,
    goal_center_xy,
    goal_yaw,
    specs,
    extra=None,
    trackable=None,
):
    states = states or []
    rear_points = rear_points or []
    is_trackable = bool(ok) if trackable is None else bool(trackable)
    center_points = _states_to_center_points(states, specs)
    rear_points_out = [[float(p[0]), float(p[1])] for p in rear_points]
    plan = {
        "ok": bool(ok),
        "trackable": is_trackable,
        "planner_kind": "lightweight_hybrid_astar",
        "parking_mode": "reverse",
        "reference_point": "rear_center",
        "message": str(message),
        "path_xy": center_points if is_trackable else [],
        "rear_path_xy": rear_points_out if is_trackable else [],
        "preview_path_xy": center_points if not is_trackable else [],
        "preview_rear_path_xy": rear_points_out if not is_trackable else [],
        "states": states,
        "target_slot": target,
        "goal_xy": [float(goal_center_xy[0]), float(goal_center_xy[1])],
        "goal_center_xy": [float(goal_center_xy[0]), float(goal_center_xy[1])],
        "goal_yaw_deg": math.degrees(float(goal_yaw)),
        "rear_axle_to_center": _rear_axle_to_center(specs),
        "path_length_m": float(_path_distance(states)),
        "final_reverse_length_m": float(_final_reverse_distance(states)),
        "min_turning_radius_m": float(_normalize_specs(specs).get("min_turning_radius", 0.0)),
        "vehicle_specs": dict(specs or {}),
    }
    if extra:
        plan.update(extra)
    return plan


def _failed_plan(message):
    return {
        "ok": False,
        "trackable": False,
        "planner_kind": "lightweight_hybrid_astar",
        "parking_mode": "reverse",
        "reference_point": "rear_center",
        "message": str(message),
        "path_xy": [],
        "rear_path_xy": [],
        "states": [],
    }


def _make_staged_candidates(center, yaw, polygon, bev_cfg, specs):
    gx, gy = float(center[0]), float(center[1])
    length, width = polygon_dims(polygon)
    if length <= 0.0:
        length = 5.0
    if width <= 0.0:
        width = 2.5

    candidates = []
    for final_yaw in (wrap_pi(yaw), wrap_pi(yaw + math.pi)):
        h = np.asarray([math.cos(final_yaw), math.sin(final_yaw)], dtype=np.float32)
        n = np.asarray([-math.sin(final_yaw), math.cos(final_yaw)], dtype=np.float32)
        final_center = np.asarray([gx, gy], dtype=np.float32)
        final_rear = final_center - h * float(_rear_axle_to_center(specs))
        for final_direction in (-1,):
            # Reverse-parking policy: approach from ahead and back into the slot.
            for dist in (max(2.8, length * 0.65), max(4.2, length * 0.95), max(5.8, length * 1.25)):
                base = final_rear - float(final_direction) * h * float(dist)
                for lateral in (0.0, width * 0.35, -width * 0.35, width * 0.7, -width * 0.7):
                    approach = base + n * float(lateral)
                    if not _point_in_bev(approach, bev_cfg, margin=0.6):
                        continue
                    approach_center = _rear_pose_to_center(approach[0], approach[1], final_yaw, specs)
                    if not _point_in_bev(approach_center, bev_cfg, margin=0.6):
                        continue
                    candidates.append(
                        {
                            "approach": [float(approach[0]), float(approach[1]), float(final_yaw)],
                            "final": [float(final_rear[0]), float(final_rear[1]), float(final_yaw)],
                            "final_center": [gx, gy],
                            "final_direction": int(final_direction),
                            "distance": float(dist),
                            "lateral": float(lateral),
                        }
                    )
    candidates.sort(key=lambda item: math.hypot(item["approach"][0], item["approach"][1]))
    return candidates


def _staged_geometric_preview(center, yaw, polygon, bev_cfg, specs):
    candidates = _make_staged_candidates(center, yaw, polygon, bev_cfg, specs)
    gx, gy = float(center[0]), float(center[1])
    final_yaw = float(wrap_pi(yaw))
    start = _reference_pose_to_rear(0.0, 0.0, 0.0, specs)
    if candidates:
        cand = candidates[0]
        ax, ay, ayaw = cand["approach"]
        mid1 = [max(-8.5, min(8.5, ax * 0.45)), 0.0, 0.0]
        mid2 = [ax, ay, ayaw]
        chunks = [
            _line_states(start, mid1, direction=1),
            _line_states(mid1, mid2, direction=1),
            _line_states(mid2, cand["final"], direction=cand["final_direction"]),
        ]
    else:
        final = _center_pose_to_rear(gx, gy, final_yaw, specs)
        length, _ = polygon_dims(polygon)
        h = np.asarray([math.cos(final_yaw), math.sin(final_yaw)], dtype=np.float32)
        approach = np.asarray([final[0], final[1]], dtype=np.float32) + h * max(4.2, length * 0.95)
        approach[0] = max(float(bev_cfg["x_min"]) + 0.6, min(float(bev_cfg["x_max"]) - 0.6, float(approach[0])))
        approach[1] = max(float(bev_cfg["y_min"]) + 0.6, min(float(bev_cfg["y_max"]) - 0.6, float(approach[1])))
        approach_pose = [float(approach[0]), float(approach[1]), final_yaw]
        mid = [max(-8.5, min(8.5, approach_pose[0] * 0.45)), max(-8.5, min(8.5, approach_pose[1] * 0.25)), final_yaw]
        chunks = [
            _line_states(start, mid, direction=1),
            _line_states(mid, approach_pose, direction=1),
            _line_states(approach_pose, final, direction=-1),
        ]

    merged = chunks[0]
    for chunk in chunks[1:]:
        merged = _merge_paths(merged, chunk)
    return merged


def hybrid_astar_plan(
    start,
    goals,
    obstacle_mask,
    obstacle_polygons,
    vehicle_specs,
    bev_cfg=None,
    max_time_s=0.25,
    goal_polygon=None,
    start_direction=1,
    allowed_directions=None,
):
    bev_cfg = dict(DEFAULT_BEV_CFG if bev_cfg is None else bev_cfg)
    specs = _normalize_specs(vehicle_specs)

    sx, sy, syaw = float(start[0]), float(start[1]), float(start[2])
    goals = [(float(g[0]), float(g[1]), wrap_pi(float(g[2]))) for g in goals]
    if not goals:
        return None, "no goal"
    goal_poly = ordered_polygon(goal_polygon) if goal_polygon is not None else None
    if goal_poly is not None and len(goal_poly) < 3:
        goal_poly = None

    if _pose_collides(sx, sy, syaw, obstacle_mask, obstacle_polygons, specs, bev_cfg):
        return None, "start in collision"

    xy_res = 0.25
    yaw_res = math.radians(5.0)
    step_m = 0.30
    substeps = 5
    max_expand = 22000
    goal_xy_tol = 0.42
    goal_yaw_tol = math.radians(12.0)
    goal_poly_tol = goal_xy_tol
    if goal_poly is not None:
        edge_lengths = []
        for i in range(len(goal_poly)):
            edge_lengths.append(float(np.linalg.norm(goal_poly[(i + 1) % len(goal_poly)] - goal_poly[i])))
        if edge_lengths:
            goal_poly_tol = max(goal_xy_tol, min(1.10, 0.45 * min(edge_lengths)))
    steer_limit = float(specs.get("max_steer_rad", math.radians(35.0)))
    steer_values = np.linspace(-steer_limit, steer_limit, 13).tolist()
    if allowed_directions is None:
        directions = (1, -1)
    else:
        directions = tuple(-1 if int(item) < 0 else 1 for item in allowed_directions)
        directions = tuple(dict.fromkeys(directions))
        if not directions:
            directions = (1, -1)

    start_direction = 1 if int(start_direction) >= 0 else -1
    start_node = {"x": sx, "y": sy, "yaw": syaw, "direction": start_direction, "steer": 0.0, "parent": None, "cost": 0.0}
    nodes = [start_node]
    counter = 0
    heap = []
    start_h = _heuristic(sx, sy, syaw, goals)
    heapq.heappush(heap, (start_h, counter, 0))
    best_cost = {_node_key(sx, sy, syaw, start_direction, xy_res, yaw_res): 0.0}
    start_t = time.time()
    expansions = 0
    best_idx = 0
    best_h = start_h

    while heap:
        if time.time() - start_t > float(max_time_s):
            break
        _, _, idx = heapq.heappop(heap)
        node = nodes[idx]
        expansions += 1

        h = _heuristic(node["x"], node["y"], node["yaw"], goals)
        if h < best_h:
            best_h = h
            best_idx = idx

        yaw_ok = any(angle_diff(node["yaw"], gyaw) <= goal_yaw_tol for _, _, gyaw in goals)
        in_goal_xy = any(math.hypot(node["x"] - gx, node["y"] - gy) <= goal_xy_tol for gx, gy, _ in goals)
        in_goal_poly = bool(
            goal_poly is not None
            and point_in_polygon((node["x"], node["y"]), goal_poly)
            and any(math.hypot(node["x"] - gx, node["y"] - gy) <= goal_poly_tol for gx, gy, _ in goals)
        )
        if yaw_ok and (in_goal_xy or in_goal_poly):
            return _reconstruct(nodes, idx), "ok expansions={}".format(expansions)

        if expansions >= max_expand:
            break

        for direction in directions:
            for steer in steer_values:
                nx, ny, nyaw, trace = _simulate_motion(
                    node["x"],
                    node["y"],
                    node["yaw"],
                    direction,
                    float(steer),
                    step_m,
                    float(specs["wheel_base"]),
                    substeps,
                )
                blocked = False
                for tx, ty, tyaw in trace:
                    if _pose_collides(tx, ty, tyaw, obstacle_mask, obstacle_polygons, specs, bev_cfg):
                        blocked = True
                        break
                if blocked:
                    continue

                key = _node_key(nx, ny, nyaw, direction, xy_res, yaw_res)
                gear_switch = 1.2 if int(direction) != int(node["direction"]) else 0.0
                reverse_cost = 0.25 if int(direction) < 0 else 0.0
                steer_cost = 0.15 * abs(float(steer)) / max(1e-6, steer_limit)
                new_cost = float(node["cost"]) + step_m + gear_switch + reverse_cost + steer_cost
                if key in best_cost and best_cost[key] <= new_cost:
                    continue
                best_cost[key] = new_cost
                child = {
                    "x": nx,
                    "y": ny,
                    "yaw": nyaw,
                    "direction": int(direction),
                    "steer": float(steer),
                    "parent": idx,
                    "cost": new_cost,
                }
                nodes.append(child)
                child_idx = len(nodes) - 1
                counter += 1
                priority = new_cost + 1.35 * _heuristic(nx, ny, nyaw, goals)
                heapq.heappush(heap, (priority, counter, child_idx))

    if best_idx != 0:
        return _reconstruct(nodes, best_idx), "partial best_error={:.2f}m".format(best_h)
    return None, "no path"


def plan_from_prediction(prediction, vehicle_specs=None, bev_cfg=None, max_time_s=0.8):
    if prediction is None:
        return _failed_plan("no prediction")

    bev_cfg = dict(DEFAULT_BEV_CFG if bev_cfg is None else bev_cfg)
    specs = _normalize_specs(vehicle_specs)
    target = select_target_slot(prediction)
    if target is None:
        return _failed_plan("no free parking slot")

    center = target.get("center_xy")
    polygon = target.get("polygon_xy")
    if not center or not polygon:
        return _failed_plan("target missing geometry")

    goal_yaw_candidates = _candidate_goal_yaws(target, polygon)
    if not goal_yaw_candidates:
        goal_yaw_candidates = [polygon_yaw_rad(polygon)]
    goal_yaw = goal_yaw_candidates[0]
    gx, gy = float(center[0]), float(center[1])
    goal_center_xy = [gx, gy]

    obstacle_mask, obstacle_polygons = _make_obstacle_data(
        prediction,
        vehicle_specs=specs,
        bev_cfg=bev_cfg,
        target_polygon=polygon,
    )
    start = _reference_pose_to_rear(0.0, 0.0, 0.0, specs)
    max_time_s = max(0.05, float(max_time_s))
    deadline = time.time() + max_time_s
    best_partial = None

    # Reverse-parking policy: plan to an approach pose in front of the slot and
    # then run a second Hybrid A* search that only expands reverse primitives
    # into the final rear-center parking pose.
    staged_candidates = []
    for candidate_yaw in goal_yaw_candidates:
        staged_candidates.extend(_make_staged_candidates(goal_center_xy, candidate_yaw, polygon, bev_cfg, specs))
    staged_candidates.sort(key=lambda item: math.hypot(item["approach"][0], item["approach"][1]))

    for cand in staged_candidates[:18]:
        remaining = deadline - time.time()
        if remaining <= 0.05:
            break
        approach = cand["approach"]
        approach_goals = [(approach[0], approach[1], approach[2])]
        first_budget = max(0.18, min(0.90, remaining * 0.45))
        first_result, first_message = hybrid_astar_plan(
            start,
            approach_goals,
            obstacle_mask,
            obstacle_polygons,
            specs,
            bev_cfg=bev_cfg,
            max_time_s=first_budget,
            goal_polygon=None,
        )
        if first_result is None:
            continue
        first_states, first_rear_points = first_result
        if not first_states:
            continue
        if not str(first_message).startswith("ok"):
            continue

        final_start = first_states[-1]
        final_goal = [(cand["final"][0], cand["final"][1], cand["final"][2])]
        remaining = deadline - time.time()
        if remaining <= 0.05:
            break
        second_budget = max(0.18, min(1.15, remaining))
        second_result, second_message = hybrid_astar_plan(
            (final_start[0], final_start[1], final_start[2]),
            final_goal,
            obstacle_mask,
            obstacle_polygons,
            specs,
            bev_cfg=bev_cfg,
            max_time_s=second_budget,
            goal_polygon=polygon,
            start_direction=int(final_start[3]) if len(final_start) >= 4 else 1,
            allowed_directions=(-1,),
        )
        if second_result is None:
            continue

        second_states, second_rear_points = second_result
        states, rear_points = _merge_paths((first_states, first_rear_points), (second_states, second_rear_points))
        if str(second_message).startswith("ok"):
            if _final_reverse_distance(states) < 0.75:
                continue
            if not _path_collision_free(states, obstacle_mask, obstacle_polygons, specs, bev_cfg):
                continue
            acx, acy, _ = _rear_pose_to_center(approach[0], approach[1], approach[2], specs)
            return _pack_plan(
                True,
                "reverse staged ok final {}".format(second_message),
                states,
                rear_points,
                target,
                goal_center_xy,
                goal_yaw,
                specs,
                extra={
                    "approach_xy": [float(acx), float(acy)],
                    "approach_rear_xy": [float(approach[0]), float(approach[1])],
                },
                trackable=True,
            )
        if best_partial is None or len(rear_points) > len(best_partial[1]):
            best_partial = (states, rear_points, "staged final {}".format(second_message))

    if (
        best_partial is not None
        and len(best_partial[1]) >= 2
        and any(len(state) >= 4 and int(state[3]) < 0 for state in best_partial[0])
    ):
        states, rear_points, partial_message = best_partial
        return _pack_plan(
            False,
            partial_message,
            states,
            rear_points,
            target,
            goal_center_xy,
            goal_yaw,
            specs,
            trackable=False,
        )

    states, rear_points = _staged_geometric_preview(goal_center_xy, goal_yaw, polygon, bev_cfg, specs)
    return _pack_plan(
        False,
        "fallback reverse preview",
        states,
        rear_points,
        target,
        goal_center_xy,
        goal_yaw,
        specs,
        trackable=False,
    )
