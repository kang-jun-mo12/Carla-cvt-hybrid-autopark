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
    terminal_speed_kmh: float = 2.8
    terminal_alignment_speed_kmh: float = 2.2
    terminal_approach_distance_m: float = 3.00
    terminal_lookahead_m: float = 0.35
    lookahead_min_m: float = 0.65
    lookahead_max_m: float = 1.35
    nearest_search_forward_m: float = 2.0
    nearest_search_backward_points: int = 3
    cusp_position_tolerance_m: float = 0.38
    cusp_yaw_tolerance_deg: float = 12.0
    # Execution no longer has a wall-clock parking timeout, so do not trade
    # final-pose quality for an early benchmark completion.  Require the rear
    # axle and CARLA actor origin to settle close to the planned slot-centre
    # pose before engaging the hand brake.
    final_position_tolerance_m: float = 0.30
    final_lateral_tolerance_m: float = 0.24
    final_longitudinal_tolerance_m: float = 0.30
    final_actor_lateral_tolerance_m: float = 0.28
    final_actor_longitudinal_tolerance_m: float = 0.38
    final_yaw_tolerance_deg: float = 5.0
    final_settle_ticks: int = 8
    max_path_deviation_m: float = 1.35
    deviation_slowdown_start_m: float = 0.22
    deviation_slowdown_gain: float = 2.0
    deviation_min_speed_factor: float = 0.45
    minimum_tracking_speed_kmh: float = 1.15
    terminal_minimum_speed_kmh: float = 0.95
    hope_precision_speed_kmh: float = 0.85
    hope_precision_lookahead_m: float = 0.22
    hope_precision_position_tolerance_m: float = 0.16
    hope_precision_lateral_tolerance_m: float = 0.10
    hope_precision_longitudinal_tolerance_m: float = 0.16
    hope_precision_actor_lateral_tolerance_m: float = 0.12
    hope_precision_actor_longitudinal_tolerance_m: float = 0.20
    hope_precision_yaw_tolerance_deg: float = 2.5
    hope_rs_straight_speed_cap_kmh: float = 6.0
    hope_rs_full_steer_speed_cap_kmh: float = 3.2
    hope_rs_lookahead_max_m: float = 0.90
    hope_rs_path_error_slowdown_start_m: float = 0.12
    hope_rs_path_error_slowdown_gain: float = 1.8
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
        self.final_settle_count = 0
        self.active_cusp_position_tolerance_m = float(
            self.config.cusp_position_tolerance_m
        )
        self.active_cusp_yaw_tolerance_deg = float(
            self.config.cusp_yaw_tolerance_deg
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

    def start(self, plan, vehicle_transform, path_origin_pose=None):
        states = list((plan or {}).get("states") or [])
        if not bool((plan or {}).get("trackable")) or len(states) < 2:
            raise ValueError("only a trackable Hybrid A* plan can be followed")
        self.bev0_origin_pose = (
            _pose_from_transform(vehicle_transform)
            if path_origin_pose is None
            else tuple(float(value) for value in path_origin_pose)
            if isinstance(path_origin_pose, (tuple, list))
            else _pose_from_transform(path_origin_pose)
        )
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
        gear_switches = int(
            ((plan or {}).get("path_quality") or {}).get(
                "gear_switches",
                0,
            )
        )
        guarded_multi_cusp = bool(gear_switches >= 2)
        online_recovery = bool(
            (((plan or {}).get("collision_policy") or {}).get(
                "online_recovery"
            ))
        )
        self.active_cusp_position_tolerance_m = (
            0.95
            if guarded_multi_cusp and online_recovery
            else 0.55
            if guarded_multi_cusp
            else float(self.config.cusp_position_tolerance_m)
        )
        self.active_cusp_yaw_tolerance_deg = (
            15.5
            if gear_switches >= 3 and online_recovery
            else float(self.config.cusp_yaw_tolerance_deg)
        )
        self.active_gear_hold_ticks = (
            2
            if guarded_multi_cusp
            else int(self.config.gear_hold_ticks)
        )
        self.gear_hold_ticks = 0
        self.final_settle_count = 0
        self.active = True
        self.completed = False
        self.aborted = False
        self.message = "rolling-BEV tracking segment 1/{}".format(len(self.segments))
        return self.message

    def cancel(self, reason="cancelled"):
        self.active = False
        self.completed = False
        self.aborted = True
        self.final_settle_count = 0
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
        self.final_settle_count = 0
        self.active_cusp_position_tolerance_m = float(
            self.config.cusp_position_tolerance_m
        )
        self.active_cusp_yaw_tolerance_deg = float(
            self.config.cusp_yaw_tolerance_deg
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
    def _stop_control(reverse, message, hand_brake=False, **diagnostics):
        result = {
            "throttle": 0.0,
            "brake": 1.0,
            "steer": 0.0,
            "reverse": bool(reverse),
            "hand_brake": bool(hand_brake),
            "status": str(message),
        }
        result.update(diagnostics)
        return result

    @staticmethod
    def _point_in_polygon(point, polygon):
        if len(polygon) < 3:
            return True
        x, y = float(point[0]), float(point[1])
        inside = False
        previous = polygon[-1]
        for current in polygon:
            x0, y0 = float(previous[0]), float(previous[1])
            x1, y1 = float(current[0]), float(current[1])
            if (y0 > y) != (y1 > y):
                crossing_x = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
                if x < crossing_x:
                    inside = not inside
            previous = current
        return bool(inside)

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
        source_plan = self.source_plan or {}
        terminal_dock = source_plan.get("terminal_dock") or {}
        hope_precision_tail = bool(
            str(source_plan.get("planner_algorithm", "")) == "hope_sac"
            and source_plan.get("live_closed_loop")
            and str(source_plan.get("live_mode", "")) == "rs"
            and terminal_dock.get("arrival_gate_reached")
            and terminal_dock.get("precision_tail_appended")
        )
        hope_rs_tracking = bool(
            str(source_plan.get("planner_algorithm", "")) == "hope_sac"
            and source_plan.get("live_closed_loop")
            and str(source_plan.get("live_mode", "")) == "rs"
        )
        precision_tail_start_index = int(
            terminal_dock.get("precision_tail_start_index")
            if terminal_dock.get("precision_tail_start_index") is not None
            else len(states)
        )
        segment = self.segments[self.segment_index]
        direction = int(segment["direction"])
        nearest, path_error = self._nearest_index(rear, segment, states)
        if path_error > float(self.config.max_path_deviation_m):
            self.cancel("AUTO ABORT: path deviation {:.2f}m".format(path_error))
            return self._stop_control(direction < 0, self.message)

        segment_end = states[int(segment["end"])]
        end_distance = math.hypot(float(segment_end[0]) - rear[0], float(segment_end[1]) - rear[1])
        end_yaw_error_deg = abs(
            math.degrees(wrap_pi(float(segment_end[2]) - rear[2]))
        )
        last_segment = self.segment_index == len(self.segments) - 1
        precision_tail_segment = bool(
            hope_precision_tail
            and int(segment["end"]) >= precision_tail_start_index
        )
        cusp_position_tolerance_m = (
            min(float(self.active_cusp_position_tolerance_m), 0.035)
            if precision_tail_segment
            else float(self.active_cusp_position_tolerance_m)
        )
        cusp_yaw_tolerance_deg = (
            min(float(self.active_cusp_yaw_tolerance_deg), 0.75)
            if precision_tail_segment
            else float(self.active_cusp_yaw_tolerance_deg)
        )
        end_dx = float(segment_end[0]) - rear[0]
        end_dy = float(segment_end[1]) - rear[1]
        end_c = math.cos(float(segment_end[2]))
        end_s = math.sin(float(segment_end[2]))
        segment_end_along_m = float(
            direction * (end_c * end_dx + end_s * end_dy)
        )
        cusp_overshoot_threshold_m = -(
            0.015 if precision_tail_segment else 0.05
        )
        cusp_overshot = bool(
            not last_segment
            and hope_rs_tracking
            and nearest >= max(int(segment["start"]), int(segment["end"]) - 1)
            and segment_end_along_m < cusp_overshoot_threshold_m
        )
        cusp_nominal_ready = bool(
            not last_segment
            and end_distance
            <= cusp_position_tolerance_m
            and end_yaw_error_deg
            <= cusp_yaw_tolerance_deg
        )
        cusp_overshoot_ready = bool(
            cusp_overshot
            and end_distance <= (0.16 if precision_tail_segment else 0.85)
            and end_yaw_error_deg
            <= (2.0 if precision_tail_segment else 15.0)
        )
        if cusp_overshot and not cusp_nominal_ready:
            self.message = (
                "RS cusp passed; braking end={:.2f}m along={:.2f}m "
                "yaw={:.1f}deg"
            ).format(
                end_distance,
                segment_end_along_m,
                end_yaw_error_deg,
            )
            if float(speed_kmh) > 0.35:
                return self._stop_control(
                    direction < 0,
                    self.message,
                    phase="RS_CUSP_BRAKE",
                    path_error_m=float(path_error),
                    segment_end_distance_m=float(end_distance),
                    segment_end_along_m=float(segment_end_along_m),
                    cusp_overshot=True,
                )
            if not cusp_overshoot_ready:
                self.cancel(
                    "AUTO ABORT: RS cusp overshoot requires fresh HOPE plan "
                    "end={:.2f}m yaw={:.1f}deg".format(
                        end_distance,
                        end_yaw_error_deg,
                    )
                )
                return self._stop_control(
                    direction < 0,
                    self.message,
                    phase="RS_CUSP_REPLAN",
                    path_error_m=float(path_error),
                    segment_end_distance_m=float(end_distance),
                    segment_end_along_m=float(segment_end_along_m),
                    cusp_overshot=True,
                )
        if cusp_nominal_ready or cusp_overshoot_ready:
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
        final_heading_error = wrap_pi(float(final[2]) - rear[2])
        final_yaw_error = abs(math.degrees(final_heading_error))
        remaining = self._remaining_distance(nearest, int(segment["end"]), states)
        live_policy_horizon = bool(
            source_plan.get("live_closed_loop")
            and str(source_plan.get("live_mode", "")) == "policy"
        )
        target_polygon = self._current_bev_target(vehicle_transform)
        completion_tolerance_m = (
            float(self.config.final_position_tolerance_m)
            if len(target_polygon) >= 3
            else min(0.30, float(self.config.final_position_tolerance_m))
        )
        if hope_precision_tail:
            completion_tolerance_m = min(
                completion_tolerance_m,
                float(self.config.hope_precision_position_tolerance_m),
            )
        final_progress_ready = remaining <= max(
            0.22 if hope_precision_tail else 0.45,
            completion_tolerance_m,
        )
        final_position_ready = final_distance <= completion_tolerance_m
        final_yaw_tolerance_deg = (
            min(
                float(self.config.final_yaw_tolerance_deg),
                float(self.config.hope_precision_yaw_tolerance_deg),
            )
            if hope_precision_tail
            else float(self.config.final_yaw_tolerance_deg)
        )
        final_yaw_ready = final_yaw_error <= final_yaw_tolerance_deg
        final_dx = float(final[0]) - rear[0]
        final_dy = float(final[1]) - rear[1]
        final_c = math.cos(float(final[2]))
        final_s = math.sin(float(final[2]))
        final_longitudinal_error = abs(
            final_c * final_dx + final_s * final_dy
        )
        final_lateral_error = abs(
            -final_s * final_dx + final_c * final_dy
        )
        final_lateral_tolerance_m = float(self.config.final_lateral_tolerance_m)
        final_longitudinal_tolerance_m = float(
            self.config.final_longitudinal_tolerance_m
        )
        if hope_precision_tail:
            final_lateral_tolerance_m = min(
                final_lateral_tolerance_m,
                float(self.config.hope_precision_lateral_tolerance_m),
            )
            final_longitudinal_tolerance_m = min(
                final_longitudinal_tolerance_m,
                float(self.config.hope_precision_longitudinal_tolerance_m),
            )
        final_axis_ready = (
            final_lateral_error
            <= final_lateral_tolerance_m
            and final_longitudinal_error
            <= final_longitudinal_tolerance_m
        )
        # The planner tracks the rear axle, while the public benchmark scores
        # the CARLA actor origin.  At an allowed non-zero yaw error the
        # rear-axle offset contributes up to about 0.2 m of actor lateral
        # error, so validate that reference explicitly before stopping.
        rear_axle_x = float(
            self.specs.get("rear_axle_x", -1.386417)
        )
        rear_axle_y = float(
            self.specs.get("rear_axle_y", 0.000002)
        )
        goal_actor_x = float(final[0]) - (
            final_c * rear_axle_x - final_s * rear_axle_y
        )
        goal_actor_y = float(final[1]) - (
            final_s * rear_axle_x + final_c * rear_axle_y
        )
        final_actor_longitudinal_error = abs(
            final_c * goal_actor_x + final_s * goal_actor_y
        )
        final_actor_lateral_error = abs(
            -final_s * goal_actor_x + final_c * goal_actor_y
        )
        final_actor_lateral_tolerance_m = float(
            self.config.final_actor_lateral_tolerance_m
        )
        final_actor_longitudinal_tolerance_m = float(
            self.config.final_actor_longitudinal_tolerance_m
        )
        if hope_precision_tail:
            final_actor_lateral_tolerance_m = min(
                final_actor_lateral_tolerance_m,
                float(self.config.hope_precision_actor_lateral_tolerance_m),
            )
            final_actor_longitudinal_tolerance_m = min(
                final_actor_longitudinal_tolerance_m,
                float(self.config.hope_precision_actor_longitudinal_tolerance_m),
            )
        final_actor_axis_ready = (
            final_actor_lateral_error
            <= final_actor_lateral_tolerance_m
            and final_actor_longitudinal_error
            <= final_actor_longitudinal_tolerance_m
        )
        actor_center = (
            float(self.specs.get("bbox_center_x", 0.0)),
            float(self.specs.get("bbox_center_y", 0.0)),
        )
        final_slot_ready = self._point_in_polygon(
            actor_center,
            target_polygon,
        )
        final_pose_ready = bool(
            last_segment
            and final_progress_ready
            and final_position_ready
            and final_yaw_ready
            and final_axis_ready
            and final_actor_axis_ready
            and final_slot_ready
        )
        if final_pose_ready:
            if float(speed_kmh) <= 0.35:
                self.final_settle_count += 1
                required_settle_ticks = max(
                    1,
                    int(self.config.final_settle_ticks),
                )
                if self.final_settle_count < required_settle_ticks:
                    self.message = (
                        "final pose settling {}/{} pos={:.2f}m yaw={:.1f}deg"
                    ).format(
                        self.final_settle_count,
                        required_settle_ticks,
                        final_distance,
                        final_yaw_error,
                    )
                    return self._stop_control(direction < 0, self.message)
                self.active = False
                self.completed = True
                self.message = (
                    "AUTO PARK COMPLETE settled={} pos={:.2f}m yaw={:.1f}deg"
                ).format(
                    required_settle_ticks,
                    final_distance,
                    final_yaw_error,
                )
                return self._stop_control(direction < 0, self.message, hand_brake=True)
            self.final_settle_count = 0
            self.message = "final pose reached; braking pos={:.2f}m yaw={:.1f}deg".format(final_distance, final_yaw_error)
            return self._stop_control(direction < 0, self.message)
        self.final_settle_count = 0

        final_along_m = float(
            direction * (final_c * final_dx + final_s * final_dy)
        )
        final_overshot = bool(
            hope_rs_tracking
            and last_segment
            and nearest >= max(int(segment["start"]), int(segment["end"]) - 1)
            and final_along_m < -(0.025 if hope_precision_tail else 0.08)
        )
        if final_overshot:
            self.message = (
                "RS endpoint passed; braking pos={:.2f}m along={:.2f}m "
                "yaw={:.1f}deg"
            ).format(final_distance, final_along_m, final_yaw_error)
            if float(speed_kmh) <= 0.35:
                self.cancel(
                    "AUTO ABORT: RS endpoint overshoot requires fresh HOPE plan "
                    "pos={:.2f}m yaw={:.1f}deg".format(
                        final_distance,
                        final_yaw_error,
                    )
                )
            return self._stop_control(
                direction < 0,
                self.message,
                phase="RS_ENDPOINT_REPLAN" if self.aborted else "RS_ENDPOINT_BRAKE",
                path_error_m=float(path_error),
                segment_end_distance_m=float(end_distance),
                segment_end_along_m=float(segment_end_along_m),
                remaining_distance_m=float(remaining),
                final_along_m=float(final_along_m),
            )

        # A live HOPE policy decision contains only the next 0.5 seconds of
        # motion.  Its final sample is a receding-horizon endpoint, not the
        # parking goal.  Treating every such short horizon as the terminal
        # docking segment suppresses the learned speed and overweights the
        # endpoint heading.  Once HOPE switches to a Reeds-Shepp suffix the
        # normal terminal controller is intentionally restored.
        terminal_zone = bool(
            not live_policy_horizon
            and last_segment
            and remaining
            <= float(self.config.terminal_approach_distance_m)
        )
        hope_precision_active = bool(
            hope_precision_tail
            and nearest >= precision_tail_start_index
            and final_distance <= 0.55
        )
        cusp_alignment_zone = bool(
            not last_segment and remaining <= 0.80
        )
        collision_policy = (
            (self.source_plan or {}).get("collision_policy") or {}
        )
        online_recovery = bool(collision_policy.get("online_recovery"))
        recovery_gear_switches = int(
            ((self.source_plan or {}).get("path_quality") or {}).get(
                "gear_switches",
                0,
            )
        )
        lookahead = clamp(
            float(self.config.lookahead_min_m) + 0.07 * float(speed_kmh),
            float(self.config.lookahead_min_m),
            float(self.config.lookahead_max_m),
        )
        if hope_precision_active:
            lookahead = min(
                lookahead,
                float(self.config.hope_precision_lookahead_m),
            )
        elif terminal_zone:
            lookahead = min(lookahead, float(self.config.terminal_lookahead_m))
        if cusp_alignment_zone:
            lookahead = min(lookahead, 0.35)
        elif hope_rs_tracking and not terminal_zone:
            lookahead = min(
                lookahead,
                float(self.config.hope_rs_lookahead_max_m),
            )
        target_index = self._lookahead_index(nearest, segment, lookahead, states)
        target = states[target_index]
        local_x, local_y = _world_to_local(target[:2], rear)
        distance_sq = max(0.10, local_x * local_x + local_y * local_y)
        pursuit = math.atan2(2.0 * self.wheel_base * local_y, distance_sq)
        heading_error = wrap_pi(float(target[2]) - rear[2])
        planned_steer = float(target[4]) if len(target) >= 5 else 0.0
        if live_policy_horizon:
            # Preserve the original HOPE action over this short receding
            # horizon while retaining enough pursuit feedback for CARLA's
            # dynamic vehicle to follow the kinematic training trajectory.
            pursuit_gain = 0.62
            planned_steer_gain = 0.30
            heading_gain = 0.28
        elif hope_precision_active:
            # This branch is reachable only after HOPE's 95% overlap gate and
            # after progress enters the appended exact-goal tail.  It remains
            # active through the tail's tightly bounded gear changes.  No
            # earlier path sample is slowed or redirected by this controller.
            pursuit_gain = 0.48
            planned_steer_gain = 0.42
            heading_gain = 2.20
        elif terminal_zone:
            # Enter the straight docking corridor aligned.  Position-only
            # pursuit can otherwise reach the staging point with a large yaw
            # error that a straight reverse segment cannot remove.
            pursuit_gain = 0.36
            planned_steer_gain = 0.30
            heading_gain = 2.40
        elif cusp_alignment_zone:
            # At a direction-change endpoint, position-only pursuit can keep
            # steering around the old arc even after the heading error changes
            # sign.  That spirals around the cusp and never satisfies the gear
            # transition gate.  Make heading alignment dominant in the final
            # 0.8 m while retaining a small positional/feed-forward term.
            pursuit_gain = 0.30
            planned_steer_gain = 0.08
            heading_gain = 2.20
        elif hope_rs_tracking:
            pursuit_gain = 0.82
            planned_steer_gain = 0.28
            heading_gain = 0.55
        else:
            pursuit_gain = 0.72
            planned_steer_gain = 0.18
            heading_gain = 0.38
        desired_bicycle_steer = (
            pursuit_gain * pursuit
            + planned_steer_gain * planned_steer
            + heading_gain * float(direction) * heading_error
        )
        if terminal_zone and online_recovery:
            # The local path tangent can briefly point away from the final
            # slot heading at the beginning of a tight docking arc.  Waiting
            # until the final look-ahead point appears caused a late steering
            # reversal and left 12--16 degrees of yaw error at the endpoint.
            # Blend the signed goal heading throughout the last 3 m of an
            # online recovery path so the vehicle reaches the endpoint already
            # aligned instead of driving past it to manufacture additional
            # yaw.  Nominal paths retain their planned tangent tracking; this
            # correction can otherwise sacrifice straight insertion distance.
            desired_bicycle_steer += (
                1.30 * float(direction) * final_heading_error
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
        if has_planned_speed:
            # The look-ahead point is used for steering, but its speed may be
            # on the straight immediately after a full-lock curve.  Taking
            # that faster value made CARLA accelerate before the rear axle had
            # left the curve.  Preserve the most restrictive speed between
            # the measured progress and steering target instead.
            speed_begin = min(
                int(target_index),
                int(nearest) + 1,
            )
            target_speed = min(
                abs(float(states[index][5]))
                for index in range(speed_begin, int(target_index) + 1)
            )
        else:
            target_speed = float(
                self.config.forward_speed_kmh
                if direction > 0
                else self.config.reverse_speed_kmh
            )
        software_limit = float(
            self.specs.get("forward_speed_limit_kmh" if direction > 0 else "reverse_speed_limit_kmh", 12.0 if direction > 0 else 10.0)
        )
        target_speed = min(target_speed, software_limit)
        steer_utilization = collision_policy.get(
            "tracking_steer_utilization"
        )
        has_steering_feedback_reserve = bool(
            steer_utilization is not None
            and float(steer_utilization) <= 0.92
        )
        deviation_min_speed_factor = (
            max(
                float(self.config.deviation_min_speed_factor),
                0.62,
            )
            if online_recovery and has_steering_feedback_reserve
            else float(self.config.deviation_min_speed_factor)
        )
        if (
            direction < 0
            and path_error
            > float(self.config.deviation_slowdown_start_m)
        ):
            target_speed *= clamp(
                1.0
                - float(self.config.deviation_slowdown_gain)
                * (
                    path_error
                    - float(self.config.deviation_slowdown_start_m)
                ),
                deviation_min_speed_factor,
                1.0,
            )
        if not has_planned_speed:
            steer_ratio = abs(bicycle_steer) / max(1e-6, self.max_bicycle_steer)
            target_speed /= 1.0 + 1.6 * steer_ratio
        hope_rs_speed_cap_kmh = None
        if hope_rs_tracking and not hope_precision_active:
            rs_steer_ratio = clamp(
                max(abs(planned_steer), abs(bicycle_steer))
                / max(1.0e-6, self.max_bicycle_steer),
                0.0,
                1.0,
            )
            hope_rs_speed_cap_kmh = (
                float(self.config.hope_rs_straight_speed_cap_kmh)
                + (
                    float(self.config.hope_rs_full_steer_speed_cap_kmh)
                    - float(self.config.hope_rs_straight_speed_cap_kmh)
                )
                * math.sqrt(rs_steer_ratio)
            )
            error_excess = max(
                0.0,
                float(path_error)
                - float(self.config.hope_rs_path_error_slowdown_start_m),
            )
            hope_rs_speed_cap_kmh *= clamp(
                1.0
                - float(self.config.hope_rs_path_error_slowdown_gain)
                * error_excess,
                0.45,
                1.0,
            )
            target_speed = min(target_speed, hope_rs_speed_cap_kmh)
        if terminal_zone:
            target_speed = min(target_speed, float(self.config.terminal_speed_kmh))
            if not final_yaw_ready:
                target_speed = min(target_speed, float(self.config.terminal_alignment_speed_kmh))
        if hope_precision_active:
            target_speed = min(
                target_speed,
                float(self.config.hope_precision_speed_kmh),
            )
        minimum_speed_kmh = 0.0 if live_policy_horizon else (
            float(
                self.config.terminal_minimum_speed_kmh
                if terminal_zone
                else self.config.minimum_tracking_speed_kmh
            )
            if has_steering_feedback_reserve and not cusp_alignment_zone
            else 1.0
            if (
                online_recovery
                and cusp_alignment_zone
                and recovery_gear_switches >= 3
            )
            else 0.8
        )
        target_speed = max(minimum_speed_kmh, target_speed)

        speed_error = target_speed - float(speed_kmh)
        if speed_error < -0.25:
            throttle = 0.0
            if (
                online_recovery
                and last_segment
                and not cusp_alignment_zone
                and (
                    terminal_zone
                    or recovery_gear_switches >= 3
                )
                and float(speed_kmh) <= 3.2
                and (
                    remaining > max(1.05, completion_tolerance_m)
                    or (
                        terminal_zone
                        and remaining > 0.20
                        and float(speed_kmh) <= 1.6
                    )
                )
            ):
                # CARLA's low-speed service brake stops the Model 3 in one
                # 50 ms tick and creates an expensive stop/start cycle.  Coast
                # only while more than a full completion radius remains.  The
                # The final metre normally retains braking.  Below 1.6 km/h,
                # continue coasting to the last 20 cm so CARLA cannot alternate
                # a one-tick stop with a restart before the scored pose is
                # reached.  The endpoint and every higher-speed approach keep
                # normal braking, preventing unrestricted-coast overruns.
                brake = 0.0
            else:
                brake = clamp(
                    0.14 + 0.12 * (-speed_error),
                    0.0,
                    0.65,
                )
        else:
            # The 1.8-ton Model 3 followed only 53--71% of the already
            # curvature-limited trajectory speed with the legacy 0.12
            # feed-forward.  Track the collision-aware speed profile more
            # closely without raising any of its geometric speed limits.
            source_quality = (
                (self.source_plan or {}).get("path_quality") or {}
            )
            multi_cusp_route = bool(
                int(source_quality.get("gear_switches", 0)) >= 3
            )
            pathological_topology = bool(
                multi_cusp_route
                and float(
                    source_quality.get(
                        "max_same_gear_steer_jump_deg",
                        0.0,
                    )
                )
                > 100.0
            )
            time_critical_selection = bool(
                ((self.source_plan or {}).get("collision_policy") or {}).get(
                    "time_critical_route",
                    False,
                )
            )
            # Multi-cusp routes spend several seconds accelerating again from
            # zero.  Their generated speed profile is already curvature and
            # steering limited, so close the low-speed actuator gap for the
            # entire class instead of only the pathological steer-jump subset.
            # This changes actuator tracking, not the collision-aware speed
            # limit.  Ordinary one/two-cusp paths keep conservative gains.
            time_critical_route = bool(
                multi_cusp_route
                or pathological_topology
                or time_critical_selection
            )
            if direction > 0:
                throttle_feed_forward = 0.34 if time_critical_route else 0.28
                throttle_gain = 0.22 if time_critical_route else 0.19
                throttle_limit = 0.80 if time_critical_route else 0.72
            else:
                throttle_feed_forward = 0.28 if time_critical_route else 0.22
                throttle_gain = 0.20 if time_critical_route else 0.16
                throttle_limit = 0.72 if time_critical_route else 0.65
            tracking_factor = (
                clamp(
                    1.0 - 1.40 * max(0.0, path_error - 0.12),
                    0.45,
                    1.0,
                )
                if direction > 0
                else 1.0
            )
            throttle = tracking_factor * clamp(
                throttle_feed_forward + throttle_gain * speed_error,
                0.0,
                throttle_limit,
            )
            if (
                online_recovery
                and terminal_zone
                and target_speed <= 1.10
            ):
                # A 0.28 feed-forward command accelerates CARLA's Model 3 from
                # standstill to nearly 2 km/h before the next measured update,
                # causing a stop/restart limit cycle around a 0.8 km/h docking
                # target.  Keep enough torque to roll continuously without
                # overshooting into another service-brake stop.
                throttle = min(throttle, 0.18)
            brake = 0.0
        phase = (
            "HOPE_FINAL_ALIGN"
            if hope_precision_active
            else "ALIGN"
            if terminal_zone and not final_yaw_ready
            else "INSERT"
            if terminal_zone
            else "CUSP_ALIGN"
            if cusp_alignment_zone
            else "TRACK"
        )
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
            "final_heading_error_deg": math.degrees(
                float(final_heading_error)
            ),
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
            "hope_precision_tail": bool(hope_precision_tail),
            "hope_precision_active": bool(hope_precision_active),
            "hope_rs_tracking": bool(hope_rs_tracking),
            "hope_rs_speed_cap_kmh": hope_rs_speed_cap_kmh,
            "remaining_distance_m": float(remaining),
            "segment_end_distance_m": float(end_distance),
            "segment_end_along_m": float(segment_end_along_m),
            "cusp_overshot": bool(cusp_overshot),
            "final_along_m": float(final_along_m),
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
