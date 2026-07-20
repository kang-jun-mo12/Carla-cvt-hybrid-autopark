#!/usr/bin/env python3
"""Build a static-obstacle BEV layer from CARLA semantic LiDAR points."""

import math

import cv2
import numpy as np


# CARLA 0.9.15 CityObjectLabel values. Vehicles, pedestrians, roads, road
# lines, sidewalks, ground, terrain, sky, water, and generic dynamic objects
# are intentionally excluded. Vehicles remain represented by the CVT vehicle
# channel, while this layer contributes scene structure and static props.
STATIC_SEMANTIC_TAG_NAMES = {
    1: "Buildings",
    2: "Fences",
    3: "Other",
    5: "Poles",
    9: "Vegetation",
    11: "Walls",
    12: "TrafficSigns",
    15: "Bridge",
    16: "RailTrack",
    17: "GuardRail",
    18: "TrafficLight",
    19: "Static",
}
STATIC_SEMANTIC_TAG_IDS = frozenset(STATIC_SEMANTIC_TAG_NAMES)
LIDAR_OBJECT_CATEGORY_IDS = {
    "static": STATIC_SEMANTIC_TAG_IDS,
    "vehicle": frozenset((10,)),
    "pedestrian": frozenset((4,)),
    "dynamic": frozenset((20,)),
}
LIDAR_OBJECT_CATEGORY_LABELS = {
    "static": 1,
    "vehicle": 2,
    "pedestrian": 3,
    "dynamic": 4,
}
LIDAR_OBJECT_TAG_NAMES = dict(STATIC_SEMANTIC_TAG_NAMES)
LIDAR_OBJECT_TAG_NAMES.update(
    {
        4: "Pedestrians",
        10: "Vehicles",
        20: "Dynamic",
    }
)
LIDAR_OBJECT_TAG_IDS = frozenset(LIDAR_OBJECT_TAG_NAMES)


def _grid_spec(cfg):
    bounds = cfg.get("bev_bounds", cfg)
    x_min = float(bounds.get("x_min", -10.0))
    x_max = float(bounds.get("x_max", 10.0))
    y_min = float(bounds.get("y_min", -10.0))
    y_max = float(bounds.get("y_max", 10.0))
    resolution = float(cfg.get("bev_resolution", 0.1))
    height = int(
        cfg.get(
            "output_h",
            cfg.get(
                "output_height",
                int(math.ceil((x_max - x_min) / resolution)),
            ),
        )
    )
    width = int(
        cfg.get(
            "output_w",
            cfg.get(
                "output_width",
                int(math.ceil((y_max - y_min) / resolution)),
            ),
        )
    )
    return {
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "resolution": resolution,
        "height": height,
        "width": width,
    }


def _points_to_indices(x, y, spec):
    grid_x = np.floor(
        (x - float(spec["x_min"])) / float(spec["resolution"])
    ).astype(np.int32)
    grid_y = np.floor(
        (y - float(spec["y_min"])) / float(spec["resolution"])
    ).astype(np.int32)
    valid = (
        (grid_x >= 0)
        & (grid_x < int(spec["height"]))
        & (grid_y >= 0)
        & (grid_y < int(spec["width"]))
    )
    row = int(spec["height"]) - 1 - grid_x
    col = grid_y
    return row, col, valid


def _component_filter(occupancy, counts, min_component_points):
    if not np.any(occupancy):
        return occupancy
    min_points = max(1, int(min_component_points))
    component_count, labels = cv2.connectedComponents(
        occupancy.astype(np.uint8),
        connectivity=8,
    )
    keep = np.zeros_like(occupancy, dtype=np.uint8)
    for component in range(1, int(component_count)):
        component_mask = labels == component
        if int(counts[component_mask].sum()) >= min_points:
            keep[component_mask] = 1
    return keep


def build_static_obstacle_layer(
    points_ego,
    semantic_tags,
    cfg,
    min_z=0.08,
    max_z=2.80,
    min_component_points=3,
    safety_margin_m=0.10,
    ego_filter=None,
    frame=None,
    timestamp=None,
):
    """Create raw and safety-inflated static-obstacle masks.

    ``points_ego`` uses the inference vehicle frame: +x forward, +y right,
    +z up. Only CARLA semantic labels known to represent static structure are
    accepted.
    """
    spec = _grid_spec(cfg)
    height = int(spec["height"])
    width = int(spec["width"])
    counts = np.zeros((height, width), dtype=np.uint16)
    points = np.asarray(points_ego, dtype=np.float32)
    tags = np.asarray(semantic_tags, dtype=np.int32).reshape(-1)
    if points.ndim != 2 or points.shape[1] < 3:
        points = np.zeros((0, 3), dtype=np.float32)
    if len(tags) != len(points):
        raise ValueError(
            "semantic tag count {} does not match point count {}".format(
                len(tags),
                len(points),
            )
        )

    tag_counts = {}
    retained_points = 0
    if len(points):
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]
        static_ids = np.fromiter(
            sorted(STATIC_SEMANTIC_TAG_IDS),
            dtype=np.int32,
        )
        keep = (
            np.isin(tags, static_ids)
            & (x >= float(spec["x_min"]))
            & (x < float(spec["x_max"]))
            & (y >= float(spec["y_min"]))
            & (y < float(spec["y_max"]))
            & (z >= float(min_z))
            & (z <= float(max_z))
        )
        ego = dict(ego_filter or {})
        if ego.get("enabled", False):
            self_mask = (
                (x >= float(ego.get("x_min", -2.8)))
                & (x <= float(ego.get("x_max", 2.8)))
                & (y >= float(ego.get("y_min", -1.2)))
                & (y <= float(ego.get("y_max", 1.2)))
                & (z >= float(ego.get("z_min", -0.5)))
                & (z <= float(ego.get("z_max", 1.8)))
            )
            keep &= ~self_mask

        if np.any(keep):
            kept_tags = tags[keep]
            unique_tags, unique_counts = np.unique(
                kept_tags,
                return_counts=True,
            )
            tag_counts = {
                STATIC_SEMANTIC_TAG_NAMES.get(
                    int(tag),
                    str(int(tag)),
                ): int(count)
                for tag, count in zip(unique_tags, unique_counts)
            }
            row, col, valid = _points_to_indices(x[keep], y[keep], spec)
            row = row[valid]
            col = col[valid]
            np.add.at(counts, (row, col), 1)
            retained_points = int(len(row))

    raw_occupancy = _component_filter(
        counts > 0,
        counts,
        min_component_points,
    )
    retained_mask = raw_occupancy > 0
    retained_points = int(counts[retained_mask].sum())

    radius_cells = int(
        math.ceil(
            max(0.0, float(safety_margin_m))
            / max(float(spec["resolution"]), 1e-6)
        )
    )
    if radius_cells > 0 and np.any(raw_occupancy):
        kernel_size = radius_cells * 2 + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        safety_occupancy = cv2.dilate(
            raw_occupancy,
            kernel,
            iterations=1,
        )
    else:
        safety_occupancy = raw_occupancy.copy()

    return {
        "occupancy": raw_occupancy.astype(np.uint8),
        "safety_occupancy": safety_occupancy.astype(np.uint8),
        "point_counts": counts,
        "frame": None if frame is None else int(frame),
        "timestamp": None if timestamp is None else float(timestamp),
        "input_point_count": int(len(points)),
        "static_point_count": int(retained_points),
        "static_cell_count": int(np.count_nonzero(raw_occupancy)),
        "safety_cell_count": int(np.count_nonzero(safety_occupancy)),
        "safety_margin_m": float(safety_margin_m),
        "min_component_points": int(min_component_points),
        "semantic_tag_counts": tag_counts,
    }


def build_lidar_object_layer(
    points_ego,
    semantic_tags,
    cfg,
    object_indices=None,
    vehicle_object_ids=None,
    pedestrian_object_ids=None,
    min_z=0.08,
    max_z=2.80,
    min_component_points=3,
    safety_margin_m=0.10,
    ego_filter=None,
    frame=None,
    timestamp=None,
):
    """Rasterize every meaningful semantic LiDAR object in the live BEV.

    Drivable/ground-like labels are intentionally omitted; otherwise roads,
    sidewalks and terrain would paint virtually the entire BEV. Buildings,
    props, vehicles, pedestrians and generic dynamic objects are retained.
    The raw label mask contains every valid return for visualization, while
    the planner safety mask still removes tiny isolated components.
    """
    spec = _grid_spec(cfg)
    height = int(spec["height"])
    width = int(spec["width"])
    counts = np.zeros((height, width), dtype=np.uint16)
    nonvehicle_counts = np.zeros((height, width), dtype=np.uint16)
    labels = np.zeros((height, width), dtype=np.uint8)
    points = np.asarray(points_ego, dtype=np.float32)
    tags = np.asarray(semantic_tags, dtype=np.int32).reshape(-1)
    if object_indices is None:
        indices = np.zeros(len(points), dtype=np.uint32)
    else:
        indices = np.asarray(
            object_indices,
            dtype=np.uint32,
        ).reshape(-1)
    if points.ndim != 2 or points.shape[1] < 3:
        points = np.zeros((0, 3), dtype=np.float32)
    if len(tags) != len(points):
        raise ValueError(
            "semantic tag count {} does not match point count {}".format(
                len(tags),
                len(points),
            )
        )
    if len(indices) != len(points):
        raise ValueError(
            "object index count {} does not match point count {}".format(
                len(indices),
                len(points),
            )
        )

    tag_counts = {}
    actor_reclassified_counts = {
        "vehicle": 0,
        "pedestrian": 0,
    }
    category_point_counts = {
        name: 0 for name in LIDAR_OBJECT_CATEGORY_IDS
    }
    if len(points):
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]
        vehicle_ids = np.asarray(
            list(vehicle_object_ids or []),
            dtype=np.uint32,
        )
        pedestrian_ids = np.asarray(
            list(pedestrian_object_ids or []),
            dtype=np.uint32,
        )
        vehicle_by_actor = (
            np.isin(indices, vehicle_ids)
            if len(vehicle_ids)
            else np.zeros(len(indices), dtype=bool)
        )
        pedestrian_by_actor = (
            np.isin(indices, pedestrian_ids)
            if len(pedestrian_ids)
            else np.zeros(len(indices), dtype=bool)
        )
        keep = (
            (
                np.isin(
                    tags,
                    np.fromiter(
                        sorted(LIDAR_OBJECT_TAG_IDS),
                        dtype=np.int32,
                    ),
                )
                | vehicle_by_actor
                | pedestrian_by_actor
            )
            & (x >= float(spec["x_min"]))
            & (x < float(spec["x_max"]))
            & (y >= float(spec["y_min"]))
            & (y < float(spec["y_max"]))
            & (z >= float(min_z))
            & (z <= float(max_z))
        )
        ego = dict(ego_filter or {})
        if ego.get("enabled", False):
            self_mask = (
                (x >= float(ego.get("x_min", -2.8)))
                & (x <= float(ego.get("x_max", 2.8)))
                & (y >= float(ego.get("y_min", -1.2)))
                & (y <= float(ego.get("y_max", 1.2)))
                & (z >= float(ego.get("z_min", -0.5)))
                & (z <= float(ego.get("z_max", 1.8)))
            )
            keep &= ~self_mask

        if np.any(keep):
            kept_tags = tags[keep]
            kept_indices = indices[keep]
            kept_vehicle_by_actor = vehicle_by_actor[keep]
            kept_pedestrian_by_actor = pedestrian_by_actor[keep]
            unique_tags, unique_counts = np.unique(
                kept_tags,
                return_counts=True,
            )
            tag_counts = {
                LIDAR_OBJECT_TAG_NAMES.get(
                    int(tag),
                    str(int(tag)),
                ): int(count)
                for tag, count in zip(unique_tags, unique_counts)
            }
            kept_x = x[keep]
            kept_y = y[keep]
            row, col, valid = _points_to_indices(
                kept_x,
                kept_y,
                spec,
            )
            row = row[valid]
            col = col[valid]
            kept_tags = kept_tags[valid]
            kept_indices = kept_indices[valid]
            kept_vehicle_by_actor = kept_vehicle_by_actor[valid]
            kept_pedestrian_by_actor = (
                kept_pedestrian_by_actor[valid]
            )
            np.add.at(counts, (row, col), 1)
            for category, category_ids in LIDAR_OBJECT_CATEGORY_IDS.items():
                category_keep = np.isin(
                    kept_tags,
                    np.fromiter(sorted(category_ids), dtype=np.int32),
                )
                if category == "vehicle":
                    category_keep |= kept_vehicle_by_actor
                elif category == "pedestrian":
                    category_keep |= kept_pedestrian_by_actor
                elif category in ("static", "dynamic"):
                    category_keep &= ~(
                        kept_vehicle_by_actor
                        | kept_pedestrian_by_actor
                    )
                category_point_counts[category] = int(
                    np.count_nonzero(category_keep)
                )
                if np.any(category_keep):
                    if category != "vehicle":
                        np.add.at(
                            nonvehicle_counts,
                            (
                                row[category_keep],
                                col[category_keep],
                            ),
                            1,
                        )
                    labels[
                        row[category_keep],
                        col[category_keep],
                    ] = int(LIDAR_OBJECT_CATEGORY_LABELS[category])
            actor_reclassified_counts["vehicle"] = int(
                np.count_nonzero(
                    kept_vehicle_by_actor & (kept_tags != 10)
                )
            )
            actor_reclassified_counts["pedestrian"] = int(
                np.count_nonzero(
                    kept_pedestrian_by_actor & (kept_tags != 4)
                )
            )

    raw_occupancy = np.asarray(counts > 0, dtype=np.uint8)
    filtered_occupancy = _component_filter(
        raw_occupancy,
        counts,
        min_component_points,
    )
    nonvehicle_occupancy = np.asarray(
        nonvehicle_counts > 0,
        dtype=np.uint8,
    )
    nonvehicle_filtered_occupancy = _component_filter(
        nonvehicle_occupancy,
        nonvehicle_counts,
        min_component_points,
    )
    radius_cells = int(
        math.ceil(
            max(0.0, float(safety_margin_m))
            / max(float(spec["resolution"]), 1e-6)
        )
    )
    kernel = None
    if radius_cells > 0:
        size = radius_cells * 2 + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (size, size),
        )
    if kernel is not None and np.any(filtered_occupancy):
        safety_occupancy = cv2.dilate(
            filtered_occupancy,
            kernel,
            iterations=1,
        )
    else:
        safety_occupancy = filtered_occupancy.copy()
    if kernel is not None and np.any(nonvehicle_filtered_occupancy):
        nonvehicle_safety_occupancy = cv2.dilate(
            nonvehicle_filtered_occupancy,
            kernel,
            iterations=1,
        )
    else:
        nonvehicle_safety_occupancy = (
            nonvehicle_filtered_occupancy.copy()
        )

    category_cell_counts = {
        category: int(
            np.count_nonzero(
                labels == int(LIDAR_OBJECT_CATEGORY_LABELS[category])
            )
        )
        for category in LIDAR_OBJECT_CATEGORY_IDS
    }
    return {
        "occupancy": raw_occupancy,
        "filtered_occupancy": filtered_occupancy.astype(np.uint8),
        "safety_occupancy": safety_occupancy.astype(np.uint8),
        "nonvehicle_occupancy": nonvehicle_occupancy.astype(np.uint8),
        "nonvehicle_filtered_occupancy": (
            nonvehicle_filtered_occupancy.astype(np.uint8)
        ),
        "nonvehicle_safety_occupancy": (
            nonvehicle_safety_occupancy.astype(np.uint8)
        ),
        "category_labels": labels,
        "point_counts": counts,
        "nonvehicle_point_counts": nonvehicle_counts,
        "frame": None if frame is None else int(frame),
        "timestamp": None if timestamp is None else float(timestamp),
        "input_point_count": int(len(points)),
        "object_point_count": int(counts.sum()),
        "object_cell_count": int(np.count_nonzero(raw_occupancy)),
        "filtered_object_cell_count": int(
            np.count_nonzero(filtered_occupancy)
        ),
        "safety_cell_count": int(
            np.count_nonzero(safety_occupancy)
        ),
        "nonvehicle_object_point_count": int(
            nonvehicle_counts.sum()
        ),
        "nonvehicle_object_cell_count": int(
            np.count_nonzero(nonvehicle_occupancy)
        ),
        "nonvehicle_filtered_object_cell_count": int(
            np.count_nonzero(nonvehicle_filtered_occupancy)
        ),
        "nonvehicle_safety_cell_count": int(
            np.count_nonzero(nonvehicle_safety_occupancy)
        ),
        "safety_margin_m": float(safety_margin_m),
        "min_component_points": int(min_component_points),
        "semantic_tag_counts": tag_counts,
        "category_point_counts": category_point_counts,
        "category_cell_counts": category_cell_counts,
        "actor_reclassified_counts": actor_reclassified_counts,
    }


def _polygon_mask(polygon_xy, cfg, erode_margin_m=0.0):
    spec = _grid_spec(cfg)
    polygon = np.asarray(polygon_xy, dtype=np.float32).reshape((-1, 2))
    mask = np.zeros(
        (int(spec["height"]), int(spec["width"])),
        dtype=np.uint8,
    )
    if len(polygon) < 3:
        return mask
    row, col, _ = _points_to_indices(
        polygon[:, 0],
        polygon[:, 1],
        spec,
    )
    pixels = np.stack([col, row], axis=1)
    pixels[:, 0] = np.clip(pixels[:, 0], 0, int(spec["width"]) - 1)
    pixels[:, 1] = np.clip(pixels[:, 1], 0, int(spec["height"]) - 1)
    cv2.fillPoly(mask, [pixels.astype(np.int32)], 1)
    erode_cells = int(
        math.ceil(
            max(0.0, float(erode_margin_m))
            / max(float(spec["resolution"]), 1e-6)
        )
    )
    if erode_cells > 0:
        size = erode_cells * 2 + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (size, size),
        )
        mask = cv2.erode(mask, kernel, iterations=1)
    return mask


def overlay_environment_vehicle_lidar_points(
    category_labels,
    points_ego,
    environment_vehicle_boxes_ego,
    cfg,
    min_z=0.08,
    max_z=2.80,
    ego_filter=None,
    xy_tolerance_m=0.08,
    z_tolerance_m=0.12,
):
    """Recover real LiDAR returns that fall inside environment-car 3D boxes.

    Town maps contain parked cars as environment StaticMeshActors instead of
    CARLA vehicle actors. Their semantic tag/object index can therefore be
    unusable even when ray-cast LiDAR returned real surface points. This
    function classifies those raw returns geometrically and changes only the
    category-label visualization, never occupancy or planner safety masks.
    """
    spec = _grid_spec(cfg)
    labels = np.asarray(category_labels, dtype=np.uint8)
    if labels.ndim == 3 and labels.shape[0] == 1:
        labels = labels[0]
    expected_shape = (int(spec["height"]), int(spec["width"]))
    if labels.shape != expected_shape:
        raise ValueError(
            "category label shape {} does not match BEV shape {}".format(
                labels.shape,
                expected_shape,
            )
        )

    output = labels.copy()
    points = np.asarray(points_ego, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3 or not len(points):
        return output, {
            "environment_vehicle_count": int(
                len(environment_vehicle_boxes_ego or [])
            ),
            "environment_vehicle_lidar_point_count": 0,
            "environment_vehicle_lidar_cell_count": 0,
        }

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    recovered = np.zeros(len(points), dtype=bool)
    box_count = 0
    xy_tolerance = max(0.0, float(xy_tolerance_m))
    z_tolerance = max(0.0, float(z_tolerance_m))
    point_xy = points[:, :2]
    for box in environment_vehicle_boxes_ego or []:
        corners = np.asarray(box, dtype=np.float32).reshape((-1, 3))
        if len(corners) < 8 or not np.all(np.isfinite(corners)):
            continue
        box_count += 1
        polygon = corners[:4, :2]
        z_min = float(np.min(corners[:, 2])) - z_tolerance
        z_max = float(np.max(corners[:, 2])) + z_tolerance
        candidate = (
            (x >= float(np.min(polygon[:, 0])) - xy_tolerance)
            & (x <= float(np.max(polygon[:, 0])) + xy_tolerance)
            & (y >= float(np.min(polygon[:, 1])) - xy_tolerance)
            & (y <= float(np.max(polygon[:, 1])) + xy_tolerance)
            & (z >= z_min)
            & (z <= z_max)
        )
        candidate_indices = np.flatnonzero(candidate)
        if not len(candidate_indices):
            continue
        candidate_xy = point_xy[candidate_indices]
        edge = np.roll(polygon, -1, axis=0) - polygon
        relative = (
            candidate_xy[:, None, :]
            - polygon[None, :, :]
        )
        cross = (
            edge[None, :, 0] * relative[:, :, 1]
            - edge[None, :, 1] * relative[:, :, 0]
        )
        edge_length = np.linalg.norm(edge, axis=1)[None, :]
        tolerance = xy_tolerance * edge_length
        inside = (
            np.all(cross >= -tolerance, axis=1)
            | np.all(cross <= tolerance, axis=1)
        )
        recovered[candidate_indices[inside]] = True

    recovered &= (
        (x >= float(spec["x_min"]))
        & (x < float(spec["x_max"]))
        & (y >= float(spec["y_min"]))
        & (y < float(spec["y_max"]))
        & (z >= float(min_z))
        & (z <= float(max_z))
    )
    ego = dict(ego_filter or {})
    if ego.get("enabled", False):
        self_mask = (
            (x >= float(ego.get("x_min", -2.8)))
            & (x <= float(ego.get("x_max", 2.8)))
            & (y >= float(ego.get("y_min", -1.2)))
            & (y <= float(ego.get("y_max", 1.2)))
            & (z >= float(ego.get("z_min", -0.5)))
            & (z <= float(ego.get("z_max", 1.8)))
        )
        recovered &= ~self_mask

    recovered_xy = point_xy[recovered]
    row, col, valid = _points_to_indices(
        recovered_xy[:, 0],
        recovered_xy[:, 1],
        spec,
    )
    row = row[valid]
    col = col[valid]
    if len(row):
        output[row, col] = int(LIDAR_OBJECT_CATEGORY_LABELS["vehicle"])
        unique_cells = np.unique(
            np.stack([row, col], axis=1),
            axis=0,
        )
        recovered_cells = int(len(unique_cells))
    else:
        recovered_cells = 0
    return output, {
        "environment_vehicle_count": int(box_count),
        "environment_vehicle_lidar_point_count": int(
            np.count_nonzero(recovered)
        ),
        "environment_vehicle_lidar_cell_count": int(recovered_cells),
    }


def attach_static_layer_to_prediction(
    prediction,
    layer,
    cfg,
    slot_min_cells=6,
    slot_border_margin_m=0.15,
):
    """Attach LiDAR masks and remove statically blocked free slots."""
    occupancy = np.asarray(layer["occupancy"], dtype=np.uint8)
    safety = np.asarray(layer["safety_occupancy"], dtype=np.uint8)
    prediction["lidar_static_mask"] = occupancy
    prediction["lidar_static_obstacle_mask"] = safety

    summary = {
        "frame": layer.get("frame"),
        "timestamp": layer.get("timestamp"),
        "input_point_count": int(layer.get("input_point_count", 0)),
        "static_point_count": int(layer.get("static_point_count", 0)),
        "static_cell_count": int(layer.get("static_cell_count", 0)),
        "safety_cell_count": int(layer.get("safety_cell_count", 0)),
        "safety_margin_m": float(layer.get("safety_margin_m", 0.0)),
        "blocked_slot_count": 0,
        "semantic_tag_counts": dict(
            layer.get("semantic_tag_counts", {})
        ),
    }

    slot_min_cells = max(1, int(slot_min_cells))
    blocked_keys = set()

    def slot_key(slot):
        identifier = slot.get("id")
        if identifier is not None:
            return ("id", str(identifier))
        polygon = np.asarray(
            slot.get("polygon_xy") or [],
            dtype=np.float32,
        )
        return ("poly", tuple(np.round(polygon.reshape(-1), 2).tolist()))

    def evaluate(slot):
        key = slot_key(slot)
        polygon = slot.get("polygon_xy") or []
        interior = _polygon_mask(
            polygon,
            cfg,
            erode_margin_m=slot_border_margin_m,
        )
        overlap_cells = int(
            np.count_nonzero((occupancy > 0) & (interior > 0))
        )
        slot["lidar_static_overlap_cells"] = overlap_cells
        if overlap_cells >= slot_min_cells:
            slot["occupied"] = True
            slot["occupied_by_lidar_static"] = True
            blocked_keys.add(key)
        return key

    for slot in prediction.get("slots") or []:
        evaluate(slot)
    for slot in prediction.get("free_slots") or []:
        evaluate(slot)

    prediction["free_slots"] = [
        slot
        for slot in prediction.get("free_slots") or []
        if not bool(slot.get("occupied", False))
        and slot_key(slot) not in blocked_keys
    ]
    summary["blocked_slot_count"] = int(len(blocked_keys))
    prediction["lidar_static_summary"] = summary
    return summary


def attach_object_layer_to_prediction(
    prediction,
    layer,
    cfg,
    slot_min_cells=6,
    slot_border_margin_m=0.15,
):
    """Attach all-object display masks and non-vehicle planning masks.

    Vehicle returns stay in the all-object/category masks so the UI can draw
    them, but only static, pedestrian and dynamic LiDAR returns may block a
    slot or enter the Hybrid A* obstacle mask. CVT remains the single source
    of vehicle collision geometry.
    """
    occupancy = np.asarray(layer["occupancy"], dtype=np.uint8)
    filtered = np.asarray(
        layer.get("filtered_occupancy", occupancy),
        dtype=np.uint8,
    )
    safety = np.asarray(layer["safety_occupancy"], dtype=np.uint8)
    nonvehicle_occupancy = np.asarray(
        layer.get("nonvehicle_occupancy", occupancy),
        dtype=np.uint8,
    )
    nonvehicle_filtered = np.asarray(
        layer.get(
            "nonvehicle_filtered_occupancy",
            nonvehicle_occupancy,
        ),
        dtype=np.uint8,
    )
    nonvehicle_safety = np.asarray(
        layer.get(
            "nonvehicle_safety_occupancy",
            nonvehicle_filtered,
        ),
        dtype=np.uint8,
    )
    labels = np.asarray(layer["category_labels"], dtype=np.uint8)
    prediction["lidar_object_mask"] = occupancy
    prediction["lidar_object_filtered_mask"] = filtered
    prediction["lidar_object_obstacle_mask"] = safety
    prediction["lidar_nonvehicle_object_mask"] = nonvehicle_occupancy
    prediction["lidar_nonvehicle_filtered_obstacle_mask"] = (
        nonvehicle_filtered
    )
    prediction["lidar_nonvehicle_obstacle_mask"] = nonvehicle_safety
    prediction["lidar_object_category_labels"] = labels

    summary = {
        "frame": layer.get("frame"),
        "timestamp": layer.get("timestamp"),
        "input_point_count": int(layer.get("input_point_count", 0)),
        "object_point_count": int(layer.get("object_point_count", 0)),
        "object_cell_count": int(layer.get("object_cell_count", 0)),
        "filtered_object_cell_count": int(
            layer.get("filtered_object_cell_count", 0)
        ),
        "safety_cell_count": int(layer.get("safety_cell_count", 0)),
        "nonvehicle_object_point_count": int(
            layer.get("nonvehicle_object_point_count", 0)
        ),
        "nonvehicle_object_cell_count": int(
            layer.get("nonvehicle_object_cell_count", 0)
        ),
        "nonvehicle_filtered_object_cell_count": int(
            layer.get("nonvehicle_filtered_object_cell_count", 0)
        ),
        "nonvehicle_safety_cell_count": int(
            layer.get("nonvehicle_safety_cell_count", 0)
        ),
        "lidar_vehicle_collision_enabled": False,
        "safety_margin_m": float(layer.get("safety_margin_m", 0.0)),
        "blocked_slot_count": 0,
        "semantic_tag_counts": dict(
            layer.get("semantic_tag_counts", {})
        ),
        "category_point_counts": dict(
            layer.get("category_point_counts", {})
        ),
        "category_cell_counts": dict(
            layer.get("category_cell_counts", {})
        ),
        "actor_reclassified_counts": dict(
            layer.get("actor_reclassified_counts", {})
        ),
        "environment_vehicle_count": int(
            layer.get("environment_vehicle_count", 0)
        ),
        "environment_vehicle_lidar_point_count": int(
            layer.get("environment_vehicle_lidar_point_count", 0)
        ),
        "environment_vehicle_lidar_cell_count": int(
            layer.get("environment_vehicle_lidar_cell_count", 0)
        ),
    }

    slot_min_cells = max(1, int(slot_min_cells))
    blocked_keys = set()

    def slot_key(slot):
        identifier = slot.get("id")
        if identifier is not None:
            return ("id", str(identifier))
        polygon = np.asarray(
            slot.get("polygon_xy") or [],
            dtype=np.float32,
        )
        return (
            "poly",
            tuple(np.round(polygon.reshape(-1), 2).tolist()),
        )

    def evaluate(slot):
        key = slot_key(slot)
        interior = _polygon_mask(
            slot.get("polygon_xy") or [],
            cfg,
            erode_margin_m=slot_border_margin_m,
        )
        overlap_cells = int(
            np.count_nonzero(
                (nonvehicle_occupancy > 0) & (interior > 0)
            )
        )
        slot["lidar_object_overlap_cells"] = overlap_cells
        if overlap_cells >= slot_min_cells:
            slot["occupied"] = True
            slot["occupied_by_lidar_object"] = True
            blocked_keys.add(key)
        return key

    for slot in prediction.get("slots") or []:
        evaluate(slot)
    for slot in prediction.get("free_slots") or []:
        evaluate(slot)
    prediction["free_slots"] = [
        slot
        for slot in prediction.get("free_slots") or []
        if not bool(slot.get("occupied", False))
        and slot_key(slot) not in blocked_keys
    ]
    summary["blocked_slot_count"] = int(len(blocked_keys))
    prediction["lidar_object_summary"] = summary
    return summary
