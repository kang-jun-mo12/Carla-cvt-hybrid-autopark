"""Exact Reeds-Shepp-to-straight-reverse terminal connector."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

import reeds_shepp_path as rs
from hybrid_astar_8ch_bev import CollisionChecker, VehicleConfig, wrap_pi

from .config import EnvConfig


@dataclass(frozen=True)
class ConnectorResult:
    success: bool
    states: np.ndarray
    score: float
    min_clearance_m: float
    metadata: Dict[str, object]
    message: str = ""


@dataclass(frozen=True)
class TerminalDockResult:
    """Exact straight-reverse suffix feasibility for one staging distance."""

    distance_m: float
    approach_pose: Tuple[float, float, float]
    states: np.ndarray
    success: bool
    min_clearance_m: float


def _straight_reverse(approach: Sequence[float], goal: Sequence[float], spacing: float) -> np.ndarray:
    distance = math.hypot(float(approach[0]) - float(goal[0]), float(approach[1]) - float(goal[1]))
    steps = max(1, int(math.ceil(distance / max(1e-4, spacing))))
    rows = []
    for index in range(steps + 1):
        ratio = index / float(steps)
        rows.append(
            [
                (1.0 - ratio) * float(approach[0]) + ratio * float(goal[0]),
                (1.0 - ratio) * float(approach[1]) + ratio * float(goal[1]),
                wrap_pi(float(goal[2])),
                -1.0,
                0.0,
            ]
        )
    rows[-1][:3] = [float(goal[0]), float(goal[1]), wrap_pi(float(goal[2]))]
    return np.asarray(rows, dtype=np.float64)


def evaluate_terminal_docks(
    collision: CollisionChecker,
    goal_rear_pose: Sequence[float],
    config: EnvConfig = EnvConfig(),
) -> Tuple[TerminalDockResult, ...]:
    """Evaluate every terminal suffix with the same checker used at runtime.

    A scenario is learnable under the hybrid RL+RS contract only if at least
    one of these complete vehicle sweeps is collision-free.  Checking merely
    the goal pose or the staging pose is insufficient: an obstacle can sit in
    the swept corridor between them and make success impossible for every
    policy state.
    """

    goal = tuple(map(float, goal_rear_pose[:3]))
    results = []
    for value in config.terminal_reverse_candidates:
        distance = float(value)
        approach = (
            goal[0] + distance * math.cos(goal[2]),
            goal[1] + distance * math.sin(goal[2]),
            goal[2],
        )
        states = _straight_reverse(approach, goal, config.connector_sample_m)
        success, clearance = collision.check_poses(
            states[:, 0], states[:, 1], states[:, 2]
        )
        results.append(
            TerminalDockResult(
                distance_m=distance,
                approach_pose=tuple(map(float, approach)),
                states=np.ascontiguousarray(states),
                success=bool(success),
                min_clearance_m=float(clearance),
            )
        )
    return tuple(results)


def _path_states(path: rs.ReedsSheppPath) -> np.ndarray:
    return np.column_stack(
        (
            np.asarray(path.x, dtype=np.float64),
            np.asarray(path.y, dtype=np.float64),
            np.asarray(path.yaw, dtype=np.float64),
            np.asarray(path.directions, dtype=np.float64),
            np.asarray(path.steers, dtype=np.float64),
        )
    )


class ReedsSheppGoalConnector:
    def __init__(
        self,
        vehicle: VehicleConfig,
        collision: CollisionChecker,
        config: EnvConfig = EnvConfig(),
    ):
        self.vehicle = vehicle
        self.collision = collision
        self.config = config
        # The collision grid and goal are static for the lifetime of one
        # environment episode. Cache the terminal contract so the connector,
        # which may be queried at every policy decision, does not repeat four
        # identical swept-volume checks.
        self._terminal_cache_goal: Optional[Tuple[float, float, float]] = None
        self._terminal_cache: Tuple[TerminalDockResult, ...] = ()

    def connect(
        self,
        start_rear_pose: Sequence[float],
        goal_rear_pose: Sequence[float],
        current_steer_rad: float = 0.0,
    ) -> ConnectorResult:
        start = tuple(map(float, start_rear_pose[:3]))
        goal = tuple(map(float, goal_rear_pose[:3]))
        distance = math.hypot(goal[0] - start[0], goal[1] - start[1])
        empty = np.empty((0, 5), dtype=np.float64)
        if distance > self.config.connector_check_distance_m:
            return ConnectorResult(False, empty, float("inf"), -float("inf"), {}, "goal outside connector radius")
        start_ok, _ = self.collision.pose_ok(start)
        goal_ok, _ = self.collision.pose_ok(goal)
        if not start_ok or not goal_ok:
            return ConnectorResult(False, empty, float("inf"), -float("inf"), {}, "start or goal is in collision")

        if self._terminal_cache_goal != goal:
            self._terminal_cache_goal = goal
            self._terminal_cache = evaluate_terminal_docks(
                self.collision,
                goal,
                self.config,
            )
        terminal_docks = self._terminal_cache
        feasible_docks = tuple(item for item in terminal_docks if item.success)
        if not feasible_docks:
            return ConnectorResult(
                False,
                empty,
                float("inf"),
                -float("inf"),
                {
                    "terminal_docks": [
                        {
                            "distance_m": item.distance_m,
                            "min_clearance_m": item.min_clearance_m,
                        }
                        for item in terminal_docks
                    ]
                },
                "no collision-free terminal dock",
            )

        ranked = []
        for dock in feasible_docks:
            terminal_distance = dock.distance_m
            approach = dock.approach_pose
            candidates = rs.calc_paths(
                start,
                approach,
                self.vehicle.max_curvature,
                step_size=self.config.connector_sample_m,
                max_length_m=max(20.0, 2.5 * distance + 8.0),
                max_steer=self.vehicle.max_steer,
            )
            terminal = dock.states
            for path in candidates:
                prefix = _path_states(path)
                if len(prefix) == 0:
                    continue
                states = np.vstack((prefix, terminal[1:]))
                gear_switches = int(np.count_nonzero(states[1:, 3] != states[:-1, 3]))
                first_steer_delta = abs(float(prefix[0, 4]) - float(current_steer_rad))
                base_cost = rs.path_cost(
                    path,
                    reverse_multiplier=1.15,
                    gear_switch_cost=2.5,
                    steer_cost=0.20,
                    steer_change_cost=0.75,
                )
                score_without_clearance = (
                    base_cost
                    + float(terminal_distance)
                    + 1.5 * gear_switches
                    + 0.75 * first_steer_delta / max(1e-6, self.vehicle.max_steer)
                )
                ranked.append(
                    (
                        float(score_without_clearance),
                        states,
                        path,
                        float(terminal_distance),
                        gear_switches,
                        int(len(prefix) - 1),
                        float(dock.min_clearance_m),
                    )
                )

        # Exact checking dominates connector latency in dense OGMs. Rank all
        # analytic words first, then stop only when the remaining candidate's
        # theoretical best clearance bonus cannot beat the incumbent. This is
        # an exact branch-and-bound for the score below, not a top-K heuristic.
        ranked.sort(key=lambda item: item[0])
        best: Optional[ConnectorResult] = None
        evaluated = 0
        for (
            base_score,
            states,
            path,
            terminal_distance,
            gear_switches,
            handoff_index,
            terminal_clearance,
        ) in ranked:
            if best is not None and base_score - 0.40 >= best.score:
                break
            evaluated += 1
            collision_free, clearance = self.collision.check_poses(
                states[:, 0], states[:, 1], states[:, 2]
            )
            if not collision_free:
                continue
            score = base_score - 0.20 * min(max(float(clearance), 0.0), 2.0)
            result = ConnectorResult(
                True,
                states,
                float(score),
                float(clearance),
                {
                    "terminal_reverse_m": float(terminal_distance),
                    "terminal_clearance_m": float(terminal_clearance),
                    "gear_switches": gear_switches,
                    "rs_word": list(path.ctypes),
                    "rs_lengths_m": [float(item) for item in path.lengths],
                    "handoff_index": int(handoff_index),
                    "terminal_mode": "aligned_zero_steer_reverse",
                    "generated_candidates": int(len(ranked)),
                    "exact_candidates_evaluated": int(evaluated),
                },
                "ok",
            )
            if best is None or result.score < best.score:
                best = result
        if best is None:
            return ConnectorResult(False, empty, float("inf"), -float("inf"), {}, "no collision-free terminal connector")
        return best
