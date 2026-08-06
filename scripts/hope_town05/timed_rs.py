"""Timed, actuator-aware Reeds-Shepp connector for teacher and inference use."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from scripts.reeds_shepp_path import ReedsSheppPath, calc_paths

from .config import SystemConfig
from .contracts import ActionCommand, KinematicState, ParkingScene, TimedControlSequence, wrap_pi
from .dynamics import RateLimitedBicycle
from .geometry import PolygonCollisionWorld, vehicle_polygon
from .vehicle import TeslaModel3Spec


class TimedReedsSheppConnector:
    def __init__(
        self,
        config: SystemConfig,
        vehicle: TeslaModel3Spec,
        dynamics: RateLimitedBicycle,
    ):
        self.config = config
        self.vehicle = vehicle
        self.dynamics = dynamics

    def _geometric_clearance(
        self, path: ReedsSheppPath, world: PolygonCollisionWorld
    ) -> Tuple[bool, float]:
        minimum = float("inf")
        previous = None
        for x, y, yaw in zip(path.x, path.y, path.yaw):
            footprint = vehicle_polygon(self.vehicle, (x, y, yaw))
            swept = footprint if previous is None else previous.union(footprint).convex_hull
            result = world.check_polygon(swept)
            if not result.valid:
                return False, 0.0
            minimum = min(minimum, result.min_clearance_m)
            previous = footprint
        return True, float(minimum)

    def _score(self, path: ReedsSheppPath, clearance: float, current_steer: float) -> float:
        cfg = self.config.rs
        length = sum(abs(value) for value in path.lengths)
        gear_switches = path.gear_switches
        controls = [0.0 if kind == "S" else self.vehicle.max_steer_rad * (1.0 if kind == "L" else -1.0) for kind in path.ctypes]
        steering_change = sum(abs(b - a) for a, b in zip(controls, controls[1:]))
        continuity = abs((controls[0] if controls else 0.0) - current_steer)
        return float(
            cfg.length_weight * length
            + cfg.gear_switch_weight * gear_switches
            + cfg.clearance_weight / max(0.05, clearance)
            + cfg.steering_change_weight * steering_change
            + cfg.continuity_weight * continuity
        )

    def _append_rollout(
        self,
        state: KinematicState,
        command: ActionCommand,
        commands: List[ActionCommand],
        state_rows: List[np.ndarray],
        world: PolygonCollisionWorld,
    ) -> Optional[KinematicState]:
        rollout = self.dynamics.rollout(state, command)
        if not world.check_rollout(rollout).valid:
            return None
        commands.append(command)
        state_rows.extend(rollout.samples[1:].copy())
        return rollout.final_state

    @staticmethod
    def _rollout_distance(samples: np.ndarray) -> float:
        delta = np.diff(samples[:, 1:3], axis=0)
        return float(np.linalg.norm(delta, axis=1).sum())

    def _preview_then_stop(
        self,
        state: KinematicState,
        target_steer: float,
        first_speed: Optional[float],
    ) -> Tuple[float, List[ActionCommand]]:
        commands: List[ActionCommand] = []
        current = state
        distance = 0.0
        if first_speed is not None:
            commands.append(ActionCommand(target_steer, first_speed, self.config.dynamics.decision_dt_s))
        for index in range(12):
            if index >= len(commands):
                if abs(current.speed_mps) <= self.config.dynamics.stopped_speed_mps:
                    break
                commands.append(ActionCommand(target_steer, 0.0, self.config.dynamics.decision_dt_s))
            rollout = self.dynamics.rollout(current, commands[index])
            distance += self._rollout_distance(rollout.samples)
            current = rollout.final_state
        return distance, commands

    def _time_parameterize(
        self,
        path: ReedsSheppPath,
        initial: KinematicState,
        world: PolygonCollisionWorld,
    ) -> Optional[Tuple[Tuple[ActionCommand, ...], np.ndarray, float]]:
        state = initial
        commands: List[ActionCommand] = []
        rows: List[np.ndarray] = [np.asarray([
            0.0, state.x, state.y, state.yaw, state.speed_mps, state.steering_rad,
            state.acceleration_mps2, state.steering_rate_rad_s, state.direction,
            state.gear_dwell_remaining_s,
        ], dtype=np.float64)]
        elapsed = 0.0
        minimum = float("inf")
        for segment_length, kind in zip(path.lengths, path.ctypes):
            direction = 1 if segment_length >= 0.0 else -1
            target_steer = 0.0 if kind == "S" else self.vehicle.max_steer_rad * (1.0 if kind == "L" else -1.0)

            # Stop and pre-position the steering actuator at every word boundary.
            for _ in range(8):
                if abs(state.speed_mps) <= self.config.dynamics.stopped_speed_mps:
                    break
                command = ActionCommand(target_steer, 0.0, self.config.dynamics.decision_dt_s)
                next_state = self._append_rollout(state, command, commands, rows, world)
                if next_state is None:
                    return None
                state = next_state
            settle_steps = max(1, int(math.ceil(
                abs(target_steer - state.steering_rad)
                / max(1.0e-6, math.radians(self.config.dynamics.max_steering_rate_deg_s) * self.config.dynamics.decision_dt_s)
            )))
            for _ in range(settle_steps):
                command = ActionCommand(target_steer, 0.0, self.config.dynamics.decision_dt_s)
                next_state = self._append_rollout(state, command, commands, rows, world)
                if next_state is None:
                    return None
                state = next_state

            remaining = abs(float(segment_length))
            cruise = min(0.60, self.config.dynamics.forward_speed_mps if direction > 0 else self.config.dynamics.reverse_speed_mps)
            for _ in range(240):
                if remaining <= 0.012 and abs(state.speed_mps) <= self.config.dynamics.stopped_speed_mps:
                    break
                stop_distance, stop_commands = self._preview_then_stop(state, target_steer, None)
                cruise_distance, _ = self._preview_then_stop(state, target_steer, direction * cruise)
                if remaining + 0.012 < stop_distance:
                    return None
                if remaining <= cruise_distance + 0.012:
                    low, high = 0.0, cruise
                    selected_commands = stop_commands
                    for _ in range(14):
                        middle = 0.5 * (low + high)
                        distance, preview = self._preview_then_stop(state, target_steer, direction * middle)
                        selected_commands = preview
                        if distance < remaining:
                            low = middle
                        else:
                            high = middle
                    _, selected_commands = self._preview_then_stop(state, target_steer, direction * (0.5 * (low + high)))
                    traveled = 0.0
                    for command in selected_commands:
                        previous = state
                        next_state = self._append_rollout(state, command, commands, rows, world)
                        if next_state is None:
                            return None
                        # Use integrated distance rather than endpoint chord.
                        appended = self.dynamics.rollout(previous, command)
                        traveled += self._rollout_distance(appended.samples)
                        state = next_state
                    remaining = abs(remaining - traveled)
                    break
                command = ActionCommand(target_steer, direction * cruise, self.config.dynamics.decision_dt_s)
                preview = self.dynamics.rollout(state, command)
                traveled = self._rollout_distance(preview.samples)
                next_state = self._append_rollout(state, command, commands, rows, world)
                if next_state is None:
                    return None
                remaining = max(0.0, remaining - traveled)
                state = next_state
            else:
                return None

        for _ in range(8):
            if abs(state.speed_mps) <= self.config.dynamics.stopped_speed_mps:
                break
            command = ActionCommand(0.0, 0.0, self.config.dynamics.decision_dt_s)
            next_state = self._append_rollout(state, command, commands, rows, world)
            if next_state is None:
                return None
            state = next_state
        settle_final = max(1, int(math.ceil(
            abs(state.steering_rad)
            / max(1.0e-6, math.radians(self.config.dynamics.max_steering_rate_deg_s) * self.config.dynamics.decision_dt_s)
        )))
        for _ in range(settle_final):
            command = ActionCommand(0.0, 0.0, self.config.dynamics.decision_dt_s)
            next_state = self._append_rollout(state, command, commands, rows, world)
            if next_state is None:
                return None
            state = next_state
        gx, gy, gyaw = self._goal
        if (
            math.hypot(state.x - gx, state.y - gy) > self.config.rs.terminal_xy_tolerance_m
            or abs(wrap_pi(state.yaw - gyaw)) > math.radians(self.config.rs.terminal_yaw_tolerance_deg)
        ):
            return None
        if rows:
            array = np.vstack(rows)
            array[:, 0] = np.arange(len(array), dtype=np.float64) * self.config.dynamics.integration_dt_s
        else:
            array = np.empty((0, 10), dtype=np.float64)
        return tuple(commands), array, minimum

    def connect(
        self,
        scene: ParkingScene,
        initial: KinematicState,
        world: PolygonCollisionWorld | None = None,
    ) -> Optional[TimedControlSequence]:
        world = world or PolygonCollisionWorld(scene, self.vehicle, self.config.shield.obstacle_margin_m)
        self._goal = tuple(scene.goal_rear_pose)
        paths = calc_paths(
            initial.pose,
            scene.goal_rear_pose,
            max_curvature=math.tan(self.vehicle.max_steer_rad) / self.vehicle.wheelbase_m,
            step_size=self.config.rs.sample_step_m,
            max_length_m=80.0,
            max_steer=self.vehicle.max_steer_rad,
        )
        if not paths:
            return None
        shortest = min(path.total_length for path in paths)
        candidates = [
            path for path in paths
            if path.total_length <= shortest * self.config.rs.length_ratio_limit + 1.0e-9
        ]
        ranked = []
        for path in candidates:
            valid, clearance = self._geometric_clearance(path, world)
            if valid:
                ranked.append((self._score(path, clearance, initial.steering_rad), clearance, path))
        ranked.sort(key=lambda item: item[0])
        for score, geometric_clearance, path in ranked:
            timed = self._time_parameterize(path, initial, world)
            if timed is None:
                continue
            commands, states, _ = timed
            return TimedControlSequence(
                commands=commands,
                states=states,
                score=score,
                min_clearance_m=geometric_clearance,
                metadata={
                    "geometric_length_m": path.total_length,
                    "shortest_length_m": shortest,
                    "gear_switches": path.gear_switches,
                    "word": "".join(path.ctypes),
                },
            )
        return None
