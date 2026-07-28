#!/usr/bin/env python
"""Per-frame semantic-LiDAR tracking and residual dynamic avoidance.

The module deliberately has no CARLA dependency.  The live CARLA client feeds
ego-frame point clouds and an ego world pose into the tracker, then applies the
controller output on top of the existing Hybrid A* follower command.
"""

from __future__ import print_function

import math
import time

import numpy as np


DYNAMIC_SEMANTIC_TAGS = (4, 10, 20)  # pedestrian, vehicle, dynamic
TAG_TO_CLASS = {4: "pedestrian", 10: "vehicle", 20: "dynamic"}
CLASS_TO_ID = {"pedestrian": 0, "vehicle": 1, "dynamic": 2}
OBS_TRACK_COUNT = 8
OBS_GLOBAL_SIZE = 9
OBS_TRACK_SIZE = 9
OBSERVATION_SIZE = OBS_GLOBAL_SIZE + OBS_TRACK_COUNT * OBS_TRACK_SIZE


def correct_semantic_tags_for_actor_ids(
    semantic_tags,
    object_indices,
    vehicle_actor_ids=None,
    pedestrian_actor_ids=None,
):
    """Correct unreliable CARLA semantic tags with authoritative actor IDs."""
    tags = np.asarray(semantic_tags, dtype=np.int32).reshape(-1).copy()
    indices = np.asarray(object_indices, dtype=np.int64).reshape(-1)
    count = min(len(tags), len(indices))
    tags = tags[:count]
    indices = indices[:count]
    summary = {"vehicle": 0, "pedestrian": 0}
    vehicle_ids = np.asarray(
        list(vehicle_actor_ids or []), dtype=np.int64
    )
    pedestrian_ids = np.asarray(
        list(pedestrian_actor_ids or []), dtype=np.int64
    )
    if vehicle_ids.size:
        mask = np.isin(indices, vehicle_ids)
        summary["vehicle"] = int(np.count_nonzero(mask & (tags != 10)))
        tags[mask] = 10
    if pedestrian_ids.size:
        mask = np.isin(indices, pedestrian_ids)
        summary["pedestrian"] = int(np.count_nonzero(mask & (tags != 4)))
        tags[mask] = 4
    return tags, summary


def _wrap_pi(angle):
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _world_from_ego(point_xy, ego_pose):
    x, y = float(point_xy[0]), float(point_xy[1])
    ex, ey, yaw = [float(v) for v in ego_pose]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray([ex + c * x - s * y, ey + s * x + c * y], dtype=np.float32)


def _ego_from_world(point_xy, ego_pose):
    dx = float(point_xy[0]) - float(ego_pose[0])
    dy = float(point_xy[1]) - float(ego_pose[1])
    yaw = float(ego_pose[2])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray([c * dx + s * dy, -s * dx + c * dy], dtype=np.float32)


def _vector_ego_from_world(vector_xy, ego_pose):
    vx, vy = float(vector_xy[0]), float(vector_xy[1])
    yaw = float(ego_pose[2])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray([c * vx + s * vy, -s * vx + c * vy], dtype=np.float32)


def _robust_center(points_xy):
    points_xy = np.asarray(points_xy, dtype=np.float32)
    if len(points_xy) <= 4:
        return np.mean(points_xy, axis=0)
    median = np.median(points_xy, axis=0)
    distances = np.linalg.norm(points_xy - median[None, :], axis=1)
    keep = distances <= np.percentile(distances, 80.0)
    return np.mean(points_xy[keep], axis=0)


def _class_dimensions(class_name, points_xy):
    extents = np.ptp(np.asarray(points_xy, dtype=np.float32), axis=0)
    measured_length = float(max(extents[0], extents[1]))
    measured_width = float(min(extents[0], extents[1]))
    if class_name == "vehicle":
        return max(3.8, measured_length), max(1.75, measured_width)
    if class_name == "pedestrian":
        return max(0.75, measured_length), max(0.65, measured_width)
    return max(1.0, measured_length), max(0.8, measured_width)


class DynamicTrack(object):
    def __init__(
        self,
        object_id,
        class_name,
        center_world,
        length,
        width,
        timestamp,
        frame,
    ):
        self.object_id = int(object_id)
        self.class_name = str(class_name)
        self.center_world = np.asarray(center_world, dtype=np.float32)
        self.velocity_world = np.zeros(2, dtype=np.float32)
        self.length = float(length)
        self.width = float(width)
        self.last_timestamp = float(timestamp)
        self.last_frame = int(frame)
        self.age = 1
        self.hits = 1

    def update(
        self,
        center_world,
        class_name,
        length,
        width,
        timestamp,
        frame,
        position_alpha=0.72,
        velocity_alpha=0.45,
    ):
        center_world = np.asarray(center_world, dtype=np.float32)
        dt = float(timestamp) - float(self.last_timestamp)
        if 0.01 <= dt <= 0.75:
            measured_velocity = (center_world - self.center_world) / dt
            speed = float(np.linalg.norm(measured_velocity))
            if speed <= 25.0:
                self.velocity_world = (
                    float(velocity_alpha) * measured_velocity
                    + (1.0 - float(velocity_alpha)) * self.velocity_world
                ).astype(np.float32)
        self.center_world = (
            float(position_alpha) * center_world
            + (1.0 - float(position_alpha)) * self.center_world
        ).astype(np.float32)
        self.class_name = str(class_name)
        self.length = 0.65 * float(self.length) + 0.35 * float(length)
        self.width = 0.65 * float(self.width) + 0.35 * float(width)
        self.last_timestamp = float(timestamp)
        self.last_frame = int(frame)
        self.age += 1
        self.hits += 1

    def as_ego(self, ego_pose):
        center = _ego_from_world(self.center_world, ego_pose)
        velocity = _vector_ego_from_world(self.velocity_world, ego_pose)
        speed = float(np.linalg.norm(self.velocity_world))
        if speed > 0.25:
            yaw_world = math.atan2(float(self.velocity_world[1]), float(self.velocity_world[0]))
            yaw_ego = _wrap_pi(yaw_world - float(ego_pose[2]))
        else:
            yaw_ego = 0.0
        return {
            "object_id": int(self.object_id),
            "class_name": self.class_name,
            "class_id": int(CLASS_TO_ID.get(self.class_name, 2)),
            "x": float(center[0]),
            "y": float(center[1]),
            "vx": float(velocity[0]),
            "vy": float(velocity[1]),
            "speed_mps": speed,
            "length": float(self.length),
            "width": float(self.width),
            "yaw": float(yaw_ego),
            "hits": int(self.hits),
        }


class DynamicObstacleTracker(object):
    """Track CARLA semantic-LiDAR actor IDs in world coordinates."""

    def __init__(
        self,
        max_age_s=0.45,
        min_points=3,
        allowed_classes=None,
    ):
        self.max_age_s = float(max_age_s)
        self.min_points = int(min_points)
        self.allowed_classes = (
            None
            if allowed_classes is None
            else {str(value) for value in allowed_classes}
        )
        self.tracks = {}
        self.last_timestamp = None
        self.last_frame = -1

    def reset(self):
        self.tracks = {}
        self.last_timestamp = None
        self.last_frame = -1

    def update(
        self,
        points_ego,
        semantic_tags,
        object_indices,
        ego_pose,
        timestamp=None,
        frame=0,
    ):
        if timestamp is None:
            timestamp = time.time()
        timestamp = float(timestamp)
        points = np.asarray(points_ego, dtype=np.float32)
        tags = np.asarray(semantic_tags, dtype=np.int32).reshape(-1)
        indices = np.asarray(object_indices, dtype=np.int64).reshape(-1)
        if points.ndim != 2 or points.shape[1] < 2:
            points = np.empty((0, 3), dtype=np.float32)
        count = min(len(points), len(tags), len(indices))
        points, tags, indices = points[:count], tags[:count], indices[:count]
        dynamic_mask = np.isin(tags, np.asarray(DYNAMIC_SEMANTIC_TAGS, dtype=np.int32))

        seen = set()
        for object_id in np.unique(indices[dynamic_mask]):
            if int(object_id) <= 0:
                continue
            mask = dynamic_mask & (indices == object_id)
            object_points = points[mask, :2]
            object_tags = tags[mask]
            if len(object_points) < self.min_points:
                continue
            tag_values, tag_counts = np.unique(object_tags, return_counts=True)
            class_name = TAG_TO_CLASS.get(int(tag_values[np.argmax(tag_counts)]), "dynamic")
            if (
                self.allowed_classes is not None
                and class_name not in self.allowed_classes
            ):
                continue
            center_ego = _robust_center(object_points)
            center_world = _world_from_ego(center_ego, ego_pose)
            length, width = _class_dimensions(class_name, object_points)
            object_id = int(object_id)
            seen.add(object_id)
            track = self.tracks.get(object_id)
            if track is None:
                self.tracks[object_id] = DynamicTrack(
                    object_id,
                    class_name,
                    center_world,
                    length,
                    width,
                    timestamp,
                    frame,
                )
            else:
                track.update(
                    center_world,
                    class_name,
                    length,
                    width,
                    timestamp,
                    frame,
                )

        stale = [
            object_id
            for object_id, track in self.tracks.items()
            if timestamp - float(track.last_timestamp) > self.max_age_s
        ]
        for object_id in stale:
            del self.tracks[object_id]
        self.last_timestamp = timestamp
        self.last_frame = int(frame)
        return self.snapshot(ego_pose)

    def snapshot(self, ego_pose):
        tracks = [track.as_ego(ego_pose) for track in self.tracks.values()]
        tracks.sort(key=lambda item: math.hypot(item["x"], item["y"]))
        return {
            "frame": int(self.last_frame),
            "timestamp": self.last_timestamp,
            "tracks": tracks,
        }


def analyze_dynamic_risk(
    tracks,
    speed_mps,
    reverse=False,
    ego_half_length=2.3,
    ego_half_width=1.0,
    clearance_m=0.65,
    horizon_s=4.0,
    time_step_s=0.10,
):
    """Conservative swept-box collision prediction in the travel frame."""
    direction = -1.0 if reverse else 1.0
    speed_mps = max(0.0, float(speed_mps))
    best_ttc = float("inf")
    nearest = float("inf")
    risky = []
    for track in tracks or []:
        travel_x = direction * float(track["x"])
        lateral_y = float(track["y"])
        relative_vx = direction * float(track.get("vx", 0.0)) - speed_mps
        relative_vy = float(track.get("vy", 0.0))
        half_l = 0.5 * float(track.get("length", 1.0))
        half_w = 0.5 * float(track.get("width", 0.8))
        longitudinal_limit = float(ego_half_length) + half_l + float(clearance_m)
        lateral_limit = float(ego_half_width) + half_w + float(clearance_m)
        box_dx = max(0.0, abs(travel_x) - longitudinal_limit)
        box_dy = max(0.0, abs(lateral_y) - lateral_limit)
        clearance = math.hypot(box_dx, box_dy)
        nearest = min(nearest, clearance)
        track_ttc = float("inf")
        steps = max(1, int(math.ceil(float(horizon_s) / float(time_step_s))))
        for step in range(steps + 1):
            t = min(float(horizon_s), step * float(time_step_s))
            x_t = travel_x + relative_vx * t
            y_t = lateral_y + relative_vy * t
            if -0.35 * longitudinal_limit <= x_t <= longitudinal_limit and abs(y_t) <= lateral_limit:
                track_ttc = t
                break
        if math.isfinite(track_ttc):
            best_ttc = min(best_ttc, track_ttc)
            risk_score = max(0.0, 1.0 - track_ttc / max(0.1, float(horizon_s)))
            risky.append(
                {
                    "object_id": int(track.get("object_id", -1)),
                    "ttc_s": float(track_ttc),
                    "clearance_m": float(clearance),
                    "risk": float(risk_score),
                    "x": float(track["x"]),
                    "y": float(track["y"]),
                }
            )
    risky.sort(key=lambda item: (item["ttc_s"], item["clearance_m"]))
    return {
        "min_ttc_s": float(best_ttc),
        "nearest_clearance_m": float(nearest),
        "risky_tracks": risky,
        "risk_count": len(risky),
    }


def _track_sort_key(track, direction):
    travel_x = direction * float(track["x"])
    lateral = abs(float(track["y"]))
    behind_penalty = 20.0 if travel_x < -2.0 else 0.0
    return behind_penalty + max(0.0, travel_x) + 0.35 * lateral


def build_policy_observation(dynamic_state, command, speed_kmh):
    tracks = list((dynamic_state or {}).get("tracks", []))
    reverse = bool((command or {}).get("reverse", False))
    direction = -1.0 if reverse else 1.0
    risk = analyze_dynamic_risk(tracks, float(speed_kmh) / 3.6, reverse=reverse)
    ttc = risk["min_ttc_s"]
    nearest = risk["nearest_clearance_m"]
    obs = np.zeros((OBSERVATION_SIZE,), dtype=np.float32)
    obs[:OBS_GLOBAL_SIZE] = np.asarray(
        [
            np.clip(float(speed_kmh) / 15.0, 0.0, 2.0),
            -1.0 if reverse else 1.0,
            np.clip(float((command or {}).get("path_error_m", 0.0)) / 2.0, -2.0, 2.0),
            np.clip(float((command or {}).get("heading_error_deg", 0.0)) / 90.0, -2.0, 2.0),
            np.clip(float((command or {}).get("planned_speed_kmh", 0.0)) / 10.0, 0.0, 2.0),
            np.clip(float((command or {}).get("steer", 0.0)), -1.0, 1.0),
            min(1.0, len(tracks) / float(OBS_TRACK_COUNT)),
            1.0 if not math.isfinite(nearest) else np.clip(nearest / 10.0, 0.0, 1.0),
            1.0 if not math.isfinite(ttc) else np.clip(ttc / 4.0, 0.0, 1.0),
        ],
        dtype=np.float32,
    )
    tracks.sort(key=lambda track: _track_sort_key(track, direction))
    for index, track in enumerate(tracks[:OBS_TRACK_COUNT]):
        offset = OBS_GLOBAL_SIZE + index * OBS_TRACK_SIZE
        class_one_hot = [0.0, 0.0, 0.0]
        class_one_hot[int(np.clip(track.get("class_id", 2), 0, 2))] = 1.0
        obs[offset : offset + OBS_TRACK_SIZE] = np.asarray(
            [
                np.clip(direction * float(track["x"]) / 12.0, -1.5, 1.5),
                np.clip(float(track["y"]) / 8.0, -1.5, 1.5),
                np.clip(direction * float(track.get("vx", 0.0)) / 8.0, -1.5, 1.5),
                np.clip(float(track.get("vy", 0.0)) / 8.0, -1.5, 1.5),
                np.clip(float(track.get("length", 1.0)) / 6.0, 0.0, 1.5),
                np.clip(float(track.get("width", 0.8)) / 3.0, 0.0, 1.5),
            ]
            + class_one_hot,
            dtype=np.float32,
        )
    return obs, risk


class DynamicAvoidanceController(object):
    """Apply only the binary Q-learning normal/stop gate."""

    def __init__(
        self,
        clearance_m=0.65,
        ego_half_length=2.3,
        ego_half_width=1.0,
    ):
        self.clearance_m = float(clearance_m)
        self.ego_half_length = float(ego_half_length)
        self.ego_half_width = float(ego_half_width)

    def reset(self):
        return None

    def apply(self, command, dynamic_state, speed_kmh, policy_action):
        adjusted = dict(command)
        tracks = list((dynamic_state or {}).get("tracks", []))
        reverse = bool(command.get("reverse", False))
        risk = analyze_dynamic_risk(
            tracks,
            float(speed_kmh) / 3.6,
            reverse=reverse,
            ego_half_length=self.ego_half_length,
            ego_half_width=self.ego_half_width,
            clearance_m=self.clearance_m,
        )
        raw = np.asarray(
            [] if policy_action is None else policy_action,
            dtype=np.float32,
        ).reshape(-1)
        valid_q_action = bool(
            len(raw) >= 2
            and np.all(np.isfinite(raw[:2]))
            and abs(float(raw[1])) <= 1e-6
            and (
                abs(float(raw[0]) - 1.0) <= 1e-6
                or abs(float(raw[0]) + 1.0) <= 1e-6
            )
        )
        if valid_q_action:
            action = np.asarray(
                [0.5 * (float(raw[0]) + 1.0), 0.0],
                dtype=np.float32,
            )
        else:
            # There is no alternative-policy fallback.  Missing or malformed Q output
            # closes the gate so the vehicle cannot silently continue under
            # a different policy.
            action = np.asarray([0.0, 0.0], dtype=np.float32)

        # TTC and clearance remain observation/telemetry features only. They
        # never override the Q-table's normal/stop decision.
        ttc = float(risk["min_ttc_s"])
        speed_scale = float(np.clip(action[0], 0.0, 1.0))
        q_stop_gate = bool(speed_scale < 0.02)
        residual = 0.0
        adjusted["steer"] = float(np.clip(float(command.get("steer", 0.0)) + residual, -1.0, 1.0))
        adjusted["throttle"] = float(np.clip(float(command.get("throttle", 0.0)) * speed_scale, 0.0, 1.0))
        planned_speed = max(0.0, float(command.get("planned_speed_kmh", 0.0)))
        desired_speed = planned_speed * speed_scale
        overspeed = max(0.0, float(speed_kmh) - desired_speed)
        if speed_scale < 0.98 and overspeed > 0.20:
            adjusted["brake"] = max(
                float(command.get("brake", 0.0)),
                min(0.72, 0.15 + 0.12 * overspeed + 0.35 * (1.0 - speed_scale)),
            )
        if q_stop_gate:
            # STOP is a gate, not a low speed request.  Hold the vehicle with
            # a full brake even when it is already moving very slowly.
            adjusted["throttle"] = 0.0
            adjusted["brake"] = max(
                1.0,
                float(command.get("brake", 0.0)),
            )
            adjusted["steer"] = float(command.get("steer", 0.0))

        if not valid_q_action:
            status = "DYN qlearning FAIL-CLOSED"
        elif q_stop_gate:
            status = "DYN qlearning STOP ttc={}".format(
                "{:.1f}s".format(ttc) if math.isfinite(ttc) else "n/a"
            )
        else:
            status = "DYN qlearning normal tracks={}".format(len(tracks))
        adjusted["status"] = "{} | {}".format(command.get("status", "AUTO"), status)
        info = {
            "policy": "qlearning",
            "policy_action_valid": bool(valid_q_action),
            "policy_fail_closed": bool(not valid_q_action),
            "speed_scale": speed_scale,
            "q_stop_gate": bool(q_stop_gate),
            "steer_residual": residual,
            "track_count": len(tracks),
            "min_ttc_s": ttc,
            "nearest_clearance_m": float(risk["nearest_clearance_m"]),
            "risk_count": int(risk["risk_count"]),
            "risky_tracks": list(risk["risky_tracks"]),
            "observation": build_policy_observation(dynamic_state, command, speed_kmh)[0],
        }
        return adjusted, info


def rasterize_predicted_occupancy(
    tracks,
    bev_cfg,
    horizons=(0.0, 0.5, 1.0, 2.0),
):
    """Return uint8 [T,H,W] actor footprints in the current ego BEV."""
    import cv2

    height = int(bev_cfg["output_h"])
    width = int(bev_cfg["output_w"])
    x_min, x_max = float(bev_cfg["x_min"]), float(bev_cfg["x_max"])
    y_min, y_max = float(bev_cfg["y_min"]), float(bev_cfg["y_max"])
    layers = np.zeros((len(horizons), height, width), dtype=np.uint8)

    def to_pixel(points):
        points = np.asarray(points, dtype=np.float32)
        cols = (points[:, 1] - y_min) / (y_max - y_min) * float(width - 1)
        rows = (x_max - points[:, 0]) / (x_max - x_min) * float(height - 1)
        return np.round(np.column_stack((cols, rows))).astype(np.int32)

    for horizon_index, horizon in enumerate(horizons):
        for track in tracks or []:
            cx = float(track["x"]) + float(track.get("vx", 0.0)) * float(horizon)
            cy = float(track["y"]) + float(track.get("vy", 0.0)) * float(horizon)
            yaw = float(track.get("yaw", 0.0))
            half_l = 0.5 * float(track.get("length", 1.0))
            half_w = 0.5 * float(track.get("width", 0.8))
            local = np.asarray(
                [[half_l, -half_w], [half_l, half_w], [-half_l, half_w], [-half_l, -half_w]],
                dtype=np.float32,
            )
            c, s = math.cos(yaw), math.sin(yaw)
            polygon = np.column_stack(
                (cx + c * local[:, 0] - s * local[:, 1], cy + s * local[:, 0] + c * local[:, 1])
            )
            cv2.fillConvexPoly(layers[horizon_index], to_pixel(polygon), 1)
    return layers
