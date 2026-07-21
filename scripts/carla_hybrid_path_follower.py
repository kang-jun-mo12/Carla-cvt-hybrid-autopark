#!/usr/bin/env python3
"""Rolling-BEV forward/reverse path follower for CARLA parking trajectories."""

from __future__ import annotations

import math
from dataclasses import dataclass


def wrap_pi(value):
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


def clamp(value, low, high):
    return max(float(low), min(float(high), float(value)))


def _pose_from_transform(transform):
    return (
        float(transform.location.x),
        float(transform.location.y),
        math.radians(float(transform.rotation.yaw)),
    )


def _local_to_world(point, origin):
    x, y = float(point[0]), float(point[1])
    ox, oy, yaw = origin
    c, s = math.cos(yaw), math.sin(yaw)
    return ox + c * x - s * y, oy + s * x + c * y


def _world_to_local(point, origin):
    dx = float(point[0]) - float(origin[0])
    dy = float(point[1]) - float(origin[1])
    c, s = math.cos(float(origin[2])), math.sin(float(origin[2]))
    return c * dx + s * dy, -s * dx + c * dy


@dataclass
class FollowerConfig:
    forward_speed_kmh: float = 7.5
    reverse_speed_kmh: float = 5.0
    terminal_speed_kmh: float = 2.0
    terminal_alignment_speed_kmh: float = 1.4
    terminal_approach_distance_m: float = 1.25
    terminal_lookahead_m: float = 0.45
    lookahead_min_m: float = 0.65
    lookahead_max_m: float = 1.35
    nearest_search_forward_m: float = 2.0
    nearest_search_backward_points: int = 3
    cusp_position_tolerance_m: float = 0.38
    # Stop comfortably inside the public benchmark contract (0.6/1.0 m and
    # 10 deg) without spending several seconds chasing sub-degree alignment.
    final_position_tolerance_m: float = 0.30
    final_yaw_tolerance_deg: float = 7.5
    max_path_deviation_m: float = 1.35
    gear_hold_ticks: int = 4
    tracking_frame: str = "rolling_bev"


class HybridPathFollower:
    def __init__(self, vehicle_specs, config=None):
        self.specs = dict(vehicle_specs or {})
        self.config = config or FollowerConfig()
        self.bev0_states = []
        self.bev0_target_polygon = []
        self.bev0_origin_pose = None
        self.source_plan = None
        self.trajectory_profile = {}
        self.segments = []
        self.segment_index = 0
        self.progress_index = 0
        self.gear_hold_ticks = 0
        self.active_cusp_position_tolerance_m = float(
            self.config.cusp_position_tolerance_m
        )
        self.active_gear_hold_ticks = int(self.config.gear_hold_ticks)
        self.active = False
        self.completed = False
        self.aborted = False
        self.message = "idle"

    @property
    def wheel_base(self):
        return float(self.specs.get("wheel_base", 3.004647))

    @property
    def max_bicycle_steer(self):
        return float(self.specs.get("max_steer_rad", math.radians(56.206763)))

    @property
    def has_path(self):
        return bool(self.bev0_states) and self.bev0_origin_pose is not None

    def _rear_pose(self, transform):
        x, y, yaw = _pose_from_transform(transform)
        local_x = float(self.specs.get("rear_axle_x", -1.386417))
        local_y = float(self.specs.get("rear_axle_y", 0.000002))
        c, s = math.cos(yaw), math.sin(yaw)
        return x + c * local_x - s * local_y, y + s * local_x + c * local_y, yaw

    def _build_segments(self, states):
        groups = []
        if len(states) < 2:
            return groups
        edge_start = 1
        direction = 1 if float(states[1][3]) >= 0.0 else -1
        for edge in range(2, len(states)):
            edge_direction = 1 if float(states[edge][3]) >= 0.0 else -1
            if edge_direction != direction:
                groups.append({"start": edge_start - 1, "end": edge - 1, "direction": direction})
                edge_start = edge
                direction = edge_direction
        groups.append({"start": edge_start - 1, "end": len(states) - 1, "direction": direction})
        return groups

    def _current_bev_states(self, vehicle_transform):
        """Express the immutable BEV0 path in the current moving ego BEV."""
        if not self.has_path:
            return []
        current = _pose_from_transform(vehicle_transform)
        delta_x, delta_y = _world_to_local(current[:2], self.bev0_origin_pose)
        delta_yaw = wrap_pi(current[2] - self.bev0_origin_pose[2])
        c, s = math.cos(delta_yaw), math.sin(delta_yaw)
        output = []
        for state in self.bev0_states:
            dx = float(state[0]) - delta_x
            dy = float(state[1]) - delta_y
            row = [
                    c * dx + s * dy,
                    -s * dx + c * dy,
                    wrap_pi(float(state[2]) - delta_yaw),
                    int(state[3]),
                    float(state[4]),
                ]
            row.extend(state[5:])
            output.append(row)
        return output

    def _current_bev_target(self, vehicle_transform):
        if not self.has_path:
            return []
        current = _pose_from_transform(vehicle_transform)
        delta_x, delta_y = _world_to_local(current[:2], self.bev0_origin_pose)
        delta_yaw = wrap_pi(current[2] - self.bev0_origin_pose[2])
        c, s = math.cos(delta_yaw), math.sin(delta_yaw)
        output = []
        for point in self.bev0_target_polygon:
            dx = float(point[0]) - delta_x
            dy = float(point[1]) - delta_y
            output.append([c * dx + s * dy, -s * dx + c * dy])
        return output

    def actor_pose_in_bev0(self, vehicle_transform):
        """Return the current CARLA actor-origin pose in the fixed BEV0."""
        if not self.has_path:
            return None
        current = _pose_from_transform(vehicle_transform)
        x, y = _world_to_local(current[:2], self.bev0_origin_pose)
        yaw = wrap_pi(current[2] - self.bev0_origin_pose[2])
        return float(x), float(y), float(yaw)

    def start(self, plan, vehicle_transform):
        states = list((plan or {}).get("states") or [])
        if not bool((plan or {}).get("trackable")) or len(states) < 2:
            raise ValueError("only a trackable Hybrid A* plan can be followed")
        self.bev0_origin_pose = _pose_from_transform(vehicle_transform)
        self.bev0_states = []
        trajectory = list((plan or {}).get("trajectory") or [])
        for index, state in enumerate(states):
            if len(state) < 4:
                raise ValueError("path state must contain x, y, yaw and direction")
            row = [
                    float(state[0]),
                    float(state[1]),
                    wrap_pi(float(state[2])),
                    1 if float(state[3]) >= 0.0 else -1,
                    float(state[4]) if len(state) >= 5 else 0.0,
                ]
            if len(trajectory) == len(states):
                record = trajectory[index]
                row.extend(
                    [
                        abs(float(record.get("target_speed_kmh", 0.0))),
                        float(record.get("time_s", 0.0)),
                    ]
                )
            self.bev0_states.append(row)
        target = (plan.get("target_slot") or {}).get("polygon_xy") or []
        self.bev0_target_polygon = [[float(point[0]), float(point[1])] for point in target]
        self.source_plan = dict(plan)
        self.trajectory_profile = dict((plan or {}).get("trajectory_profile") or {})
        self.segments = self._build_segments(self.bev0_states)
        if not self.segments:
            raise ValueError("path has no drivable segment")
        self.segment_index = 0
        self.progress_index = int(self.segments[0]["start"])
        self.gear_hold_ticks = 0
        guarded_multi_cusp = bool(
            ((plan or {}).get("collision_policy") or {}).get(
                "parking_center_polygon_guard",
                False,
            )
            and int(
                ((plan or {}).get("path_quality") or {}).get(
                    "gear_switches",
                    0,
                )
            )
            >= 3
        )
        self.active_cusp_position_tolerance_m = (
            0.62
            if guarded_multi_cusp
            else float(self.config.cusp_position_tolerance_m)
        )
        self.active_gear_hold_ticks = (
            2
            if guarded_multi_cusp
            else int(self.config.gear_hold_ticks)
        )
        self.active = True
        self.completed = False
        self.aborted = False
        self.message = "rolling-BEV tracking segment 1/{}".format(len(self.segments))
        return self.message

    def cancel(self, reason="cancelled"):
        self.active = False
        self.completed = False
        self.aborted = True
        self.message = str(reason)

    def clear(self, reason="manual mode"):
        self.active = False
        self.completed = False
        self.aborted = False
        self.message = str(reason)
        self.bev0_states = []
        self.bev0_target_polygon = []
        self.bev0_origin_pose = None
        self.source_plan = None
        self.trajectory_profile = {}
        self.segments = []
        self.segment_index = 0
        self.progress_index = 0
        self.active_cusp_position_tolerance_m = float(
            self.config.cusp_position_tolerance_m
        )
        self.active_gear_hold_ticks = int(self.config.gear_hold_ticks)

    def _steering_scale(self, speed_kmh):
        curve = self.specs.get("steering_curve") or [[0.0, 1.0], [20.0, 0.9], [60.0, 0.8], [120.0, 0.7]]
        curve = sorted((float(item[0]), float(item[1])) for item in curve)
        speed = max(0.0, float(speed_kmh))
        if speed <= curve[0][0]:
            return curve[0][1]
        for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
            if speed <= x1:
                ratio = (speed - x0) / max(1e-9, x1 - x0)
                return y0 + ratio * (y1 - y0)
        return curve[-1][1]

    def _carla_steer(self, bicycle_steer, speed_kmh):
        bicycle = clamp(bicycle_steer, -self.max_bicycle_steer, self.max_bicycle_steer)
        if abs(bicycle) < 1e-9:
            return 0.0
        track = float(self.specs.get("track_width", 1.666828))
        radius = self.wheel_base / max(1e-9, math.tan(abs(bicycle)))
        inner_radius = max(1e-6, radius - 0.5 * track)
        inner = math.atan(self.wheel_base / inner_radius)
        inner = inner if bicycle >= 0.0 else -inner
        wheel_limit = math.radians(float(self.specs.get("front_wheel_max_steer_deg", 70.0)))
        available = wheel_limit * self._steering_scale(speed_kmh)
        return clamp(inner / max(1e-9, available), -1.0, 1.0)

    def _nearest_index(self, rear_pose, segment, states):
        segment_start = int(segment["start"])
        segment_end = int(segment["end"])
        begin = max(segment_start, int(self.progress_index) - int(self.config.nearest_search_backward_points))

        # Only inspect a short arc in front of the current progress. Parking
        # paths frequently pass close to themselves; searching the complete
        # segment can otherwise snap progress to a much later branch.
        end = min(segment_end, max(segment_start, int(self.progress_index)))
        arc_distance = 0.0
        while end < segment_end and arc_distance < float(self.config.nearest_search_forward_m):
            first = states[end]
            second = states[end + 1]
            arc_distance += math.hypot(float(second[0]) - float(first[0]), float(second[1]) - float(first[1]))
            end += 1
        best = begin
        best_distance = float("inf")
        for index in range(begin, end + 1):
            state = states[index]
            distance = math.hypot(float(state[0]) - rear_pose[0], float(state[1]) - rear_pose[1])
            if distance < best_distance:
                best = index
                best_distance = distance
        self.progress_index = max(int(self.progress_index), int(best))
        return int(best), float(best_distance)

    def _lookahead_index(self, nearest, segment, lookahead, states):
        distance = 0.0
        index = int(nearest)
        end = int(segment["end"])
        while index < end and distance < float(lookahead):
            first = states[index]
            second = states[index + 1]
            distance += math.hypot(float(second[0]) - float(first[0]), float(second[1]) - float(first[1]))
            index += 1
        return index

    def _remaining_distance(self, begin, end, states):
        total = 0.0
        for index in range(max(1, int(begin) + 1), int(end) + 1):
            first = states[index - 1]
            second = states[index]
            total += math.hypot(float(second[0]) - float(first[0]), float(second[1]) - float(first[1]))
        return float(total)

    @staticmethod
    def _stop_control(reverse, message, hand_brake=False):
        return {
            "throttle": 0.0,
            "brake": 1.0,
            "steer": 0.0,
            "reverse": bool(reverse),
            "hand_brake": bool(hand_brake),
            "status": str(message),
        }

    def update(self, vehicle_transform, speed_kmh, dt=0.05):
        del dt
        if self.completed:
            return self._stop_control(True, self.message, hand_brake=True)
        if not self.active:
            return self._stop_control(False, self.message)

        states = self._current_bev_states(vehicle_transform)
        if len(states) < 2:
            self.cancel("AUTO ABORT: rolling-BEV path is unavailable")
            return self._stop_control(False, self.message)
        # In the current ego BEV the actor origin/yaw are always (0,0,0), so
        # the measured rear axle remains at its documented local coordinate.
        rear = (
            float(self.specs.get("rear_axle_x", -1.386417)),
            float(self.specs.get("rear_axle_y", 0.000002)),
            0.0,
        )
        segment = self.segments[self.segment_index]
        direction = int(segment["direction"])
        nearest, path_error = self._nearest_index(rear, segment, states)
        if path_error > float(self.config.max_path_deviation_m):
            self.cancel("AUTO ABORT: path deviation {:.2f}m".format(path_error))
            return self._stop_control(direction < 0, self.message)

        segment_end = states[int(segment["end"])]
        end_distance = math.hypot(float(segment_end[0]) - rear[0], float(segment_end[1]) - rear[1])
        last_segment = self.segment_index == len(self.segments) - 1
        if (
            not last_segment
            and end_distance
            <= float(self.active_cusp_position_tolerance_m)
        ):
            next_direction = int(self.segments[self.segment_index + 1]["direction"])
            if float(speed_kmh) > 0.35:
                self.message = "stopping for gear change"
                return self._stop_control(direction < 0, self.message)
            self.segment_index += 1
            segment = self.segments[self.segment_index]
            direction = int(segment["direction"])
            self.progress_index = int(segment["start"])
            self.gear_hold_ticks = int(self.active_gear_hold_ticks)
            self.message = "gear {} segment {}/{}".format(
                "R" if direction < 0 else "D", self.segment_index + 1, len(self.segments)
            )

        if self.gear_hold_ticks > 0:
            self.gear_hold_ticks -= 1
            return self._stop_control(direction < 0, self.message)

        final = states[-1]
        final_distance = math.hypot(float(final[0]) - rear[0], float(final[1]) - rear[1])
        final_yaw_error = abs(math.degrees(wrap_pi(float(final[2]) - rear[2])))
        remaining = self._remaining_distance(nearest, int(segment["end"]), states)
        final_progress_ready = remaining <= max(0.45, float(self.config.final_position_tolerance_m))
        final_position_ready = final_distance <= float(self.config.final_position_tolerance_m)
        final_yaw_ready = final_yaw_error <= float(self.config.final_yaw_tolerance_deg)
        if last_segment and final_progress_ready and final_position_ready and final_yaw_ready:
            if float(speed_kmh) <= 0.35:
                self.active = False
                self.completed = True
                self.message = "AUTO PARK COMPLETE pos={:.2f}m yaw={:.1f}deg".format(final_distance, final_yaw_error)
                return self._stop_control(direction < 0, self.message, hand_brake=True)
            self.message = "final pose reached; braking pos={:.2f}m yaw={:.1f}deg".format(final_distance, final_yaw_error)
            return self._stop_control(direction < 0, self.message)

        terminal_zone = last_segment and remaining <= float(self.config.terminal_approach_distance_m)
        lookahead = clamp(
            float(self.config.lookahead_min_m) + 0.07 * float(speed_kmh),
            float(self.config.lookahead_min_m),
            float(self.config.lookahead_max_m),
        )
        if terminal_zone:
            lookahead = min(lookahead, float(self.config.terminal_lookahead_m))
        target_index = self._lookahead_index(nearest, segment, lookahead, states)
        target = states[target_index]
        local_x, local_y = _world_to_local(target[:2], rear)
        distance_sq = max(0.10, local_x * local_x + local_y * local_y)
        pursuit = math.atan2(2.0 * self.wheel_base * local_y, distance_sq)
        heading_error = wrap_pi(float(target[2]) - rear[2])
        planned_steer = float(target[4]) if len(target) >= 5 else 0.0
        desired_bicycle_steer = (
            0.72 * pursuit
            + 0.18 * planned_steer
            + 0.38 * float(direction) * heading_error
        )
        bicycle_steer = clamp(
            desired_bicycle_steer,
            -self.max_bicycle_steer,
            self.max_bicycle_steer,
        )
        if abs(bicycle_steer) < 1e-3:
            bicycle_steer = 0.0
        carla_steer = self._carla_steer(bicycle_steer, speed_kmh)

        has_planned_speed = len(target) >= 6
        target_speed = (
            abs(float(target[5]))
            if has_planned_speed
            else float(self.config.forward_speed_kmh if direction > 0 else self.config.reverse_speed_kmh)
        )
        software_limit = float(
            self.specs.get("forward_speed_limit_kmh" if direction > 0 else "reverse_speed_limit_kmh", 12.0 if direction > 0 else 10.0)
        )
        target_speed = min(target_speed, software_limit)
        if not has_planned_speed:
            steer_ratio = abs(bicycle_steer) / max(1e-6, self.max_bicycle_steer)
            target_speed /= 1.0 + 1.6 * steer_ratio
        if terminal_zone:
            target_speed = min(target_speed, float(self.config.terminal_speed_kmh))
            if not final_yaw_ready:
                target_speed = min(target_speed, float(self.config.terminal_alignment_speed_kmh))
        target_speed = max(0.8, target_speed)

        speed_error = target_speed - float(speed_kmh)
        if speed_error < -0.25:
            throttle = 0.0
            brake = clamp(0.14 + 0.12 * (-speed_error), 0.0, 0.65)
        else:
            throttle = clamp(0.12 + 0.11 * speed_error, 0.0, 0.55)
            brake = 0.0
        phase = "ALIGN" if terminal_zone and not final_yaw_ready else ("INSERT" if terminal_zone else "TRACK")
        self.message = "AUTO-BEV {} {} seg={}/{} idx={}/{} err={:.2f}m yaw={:.1f}deg v={:.1f}/{:.1f}".format(
            "R" if direction < 0 else "D",
            phase,
            self.segment_index + 1,
            len(self.segments),
            nearest,
            int(segment["end"]),
            path_error,
            final_yaw_error,
            float(speed_kmh),
            target_speed,
        )
        return {
            "throttle": float(throttle),
            "brake": float(brake),
            "steer": float(carla_steer),
            "reverse": bool(direction < 0),
            "hand_brake": False,
            "status": self.message,
            "phase": phase,
            "path_error_m": float(path_error),
            "heading_error_deg": math.degrees(float(heading_error)),
            "final_yaw_error_deg": float(final_yaw_error),
            "nearest_index": int(nearest),
            "target_index": int(target_index),
            "lookahead_m": float(lookahead),
            "trajectory_speed_kmh": (
                abs(float(target[5]))
                if has_planned_speed
                else float(target_speed)
            ),
            "planned_speed_kmh": float(target_speed),
            "desired_bicycle_steer_deg": math.degrees(
                float(desired_bicycle_steer)
            ),
            "limited_bicycle_steer_deg": math.degrees(
                float(bicycle_steer)
            ),
            "steer_rate_limited": False,
            "reacquired": False,
        }

    def plan_in_current_ego(self, vehicle_transform):
        if not self.has_path or self.source_plan is None:
            return self.source_plan
        rear_to_center_x = float(self.specs.get("rear_axle_to_center", 1.41563697))
        rear_to_center_y = float(self.specs.get("rear_axle_lateral_offset", 0.000003))
        states = self._current_bev_states(vehicle_transform)
        centers = []
        for state in states:
            x, y, yaw = float(state[0]), float(state[1]), float(state[2])
            c, s = math.cos(yaw), math.sin(yaw)
            centers.append([x + c * rear_to_center_x - s * rear_to_center_y, y + s * rear_to_center_x + c * rear_to_center_y])
        plan = dict(self.source_plan)
        plan["states"] = states
        plan["rear_path_xy"] = [[float(row[0]), float(row[1])] for row in states]
        plan["path_xy"] = centers
        target = dict(plan.get("target_slot") or {})
        polygon = self._current_bev_target(vehicle_transform)
        if polygon:
            target["polygon_xy"] = polygon
            target["center_xy"] = [
                sum(point[0] for point in polygon) / float(len(polygon)),
                sum(point[1] for point in polygon) / float(len(polygon)),
            ]
        plan["target_slot"] = target
        plan["tracking_frame"] = "rolling_current_ego_bev"
        return plan
