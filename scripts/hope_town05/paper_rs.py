"""Lightweight geometric Reeds--Shepp suffix used by the public HOPE path."""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from scripts.reeds_shepp_path import ReedsSheppPath, calc_paths

from .config import SystemConfig
from .contracts import ActionCommand, KinematicState, ParkingScene, TimedControlSequence
from .dynamics import InstantBicycle
from .geometry import PolygonCollisionWorld
from .vehicle import TeslaModel3Spec


class PaperReedsSheppConnector:
    """HOPE-style shortest geometric connector without timed optimization.

    Only the two shortest analytic candidates are inspected.  A candidate is
    accepted when every sampled vehicle pose is collision-free; its geometric
    words are then split into the same 0.5 s controls used by the simulator.
    """

    def __init__(
        self,
        config: SystemConfig,
        vehicle: TeslaModel3Spec,
        dynamics: InstantBicycle,
    ):
        self.config = config
        self.vehicle = vehicle
        self.dynamics = dynamics

    def _valid(self, path: ReedsSheppPath, world: PolygonCollisionWorld) -> tuple[bool, float]:
        minimum = float("inf")
        for pose in zip(path.x, path.y, path.yaw):
            result = world.check_pose(pose)
            if not result.valid:
                return False, 0.0
            minimum = min(minimum, result.min_clearance_m)
        return True, minimum

    def _commands(self, path: ReedsSheppPath) -> tuple[ActionCommand, ...]:
        dt = self.config.dynamics.decision_dt_s
        maximum_speed = self.config.dynamics.forward_speed_mps
        step_distance = maximum_speed * dt
        commands: List[ActionCommand] = []
        for signed_length, kind in zip(path.lengths, path.ctypes):
            direction = 1.0 if signed_length >= 0.0 else -1.0
            steering = 0.0
            if kind == "L":
                steering = self.vehicle.max_steer_rad
            elif kind == "R":
                steering = -self.vehicle.max_steer_rad
            remaining = abs(float(signed_length))
            while remaining > 1.0e-7:
                distance = min(step_distance, remaining)
                speed = direction * distance / dt
                commands.append(ActionCommand(steering, speed, dt))
                remaining -= distance
        return tuple(commands)

    def _rollout_rows(
        self, initial: KinematicState, commands: tuple[ActionCommand, ...]
    ) -> np.ndarray:
        state = initial
        rows = [np.asarray([
            0.0, state.x, state.y, state.yaw, state.speed_mps,
            state.steering_rad, state.acceleration_mps2,
            state.steering_rate_rad_s, state.direction,
            state.gear_dwell_remaining_s,
        ], dtype=np.float64)]
        elapsed = 0.0
        for command in commands:
            rollout = self.dynamics.rollout(state, command)
            block = rollout.samples[1:].copy()
            block[:, 0] += elapsed
            rows.extend(block)
            elapsed += command.duration_s
            state = rollout.final_state
        return np.vstack(rows)

    def connect(
        self,
        scene: ParkingScene,
        initial: KinematicState,
        world: PolygonCollisionWorld | None = None,
    ) -> Optional[TimedControlSequence]:
        world = world or PolygonCollisionWorld(
            scene, self.vehicle, self.config.shield.obstacle_margin_m
        )
        paths = calc_paths(
            initial.pose,
            scene.goal_rear_pose,
            max_curvature=math.tan(self.vehicle.max_steer_rad) / self.vehicle.wheelbase_m,
            step_size=0.1,
            max_length_m=80.0,
            max_steer=self.vehicle.max_steer_rad,
        )
        ranked = sorted(paths, key=lambda path: path.total_length)
        inspected = 0
        for path in ranked[: self.config.rs.paper_candidate_count]:
            inspected += 1
            valid, clearance = self._valid(path, world)
            if not valid:
                continue
            commands = self._commands(path)
            if not commands:
                continue
            return TimedControlSequence(
                commands=commands,
                states=self._rollout_rows(initial, commands),
                score=float(path.total_length),
                min_clearance_m=float(clearance),
                metadata={
                    "connector": "hope_geometric_top2",
                    "geometric_length_m": float(path.total_length),
                    "gear_switches": int(path.gear_switches),
                    "word": "".join(path.ctypes),
                    "candidates_inspected": inspected,
                },
            )
        return None
