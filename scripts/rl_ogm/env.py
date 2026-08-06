"""Static parking MDP with automatic exact RS completion."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from hybrid_astar_8ch_bev import (
    VehicleConfig,
    angle_error,
    point_in_polygon,
)

from .action_mask import ActionEnvelope, SweptActionShield
from .collision import FastCollisionChecker
from .config import EnvConfig
from .contract import StaticScenario, state_vector
from .kinematics import KinematicState, integrate_action
from .rs_connector import ConnectorResult, ReedsSheppGoalConnector


class StaticParkingEnv:
    """Dependency-free Gymnasium-compatible static parking environment.

    The actor controls only the learned manoeuvring prefix.  As soon as the
    exact terminal connector is feasible the environment executes that suffix,
    which matches the hybrid policy used at inference.
    """

    def __init__(
        self,
        vehicle: Optional[VehicleConfig] = None,
        config: EnvConfig = EnvConfig(),
    ):
        self.vehicle = vehicle or VehicleConfig()
        self.config = config
        self.shield = SweptActionShield(self.vehicle, config.shield)
        self.scenario: Optional[StaticScenario] = None
        self.collision: Optional[FastCollisionChecker] = None
        self.connector: Optional[ReedsSheppGoalConnector] = None
        self.state: Optional[KinematicState] = None
        self.envelope: Optional[ActionEnvelope] = None
        self.steps = 0
        self.last_speed_fraction = 0.0
        self.terminated = False
        self.truncated = False
        self.connector_result: Optional[ConnectorResult] = None
        self._connector_cache_key: Optional[Tuple[float, float, float, float]] = None
        self._connector_cache_result: Optional[ConnectorResult] = None
        self._path = np.empty((0, 5), dtype=np.float64)
        self._expert_route = np.empty((0, 5), dtype=np.float64)
        self._expert_route_arc = np.empty((0,), dtype=np.float64)
        self._route_index = 0

    def reset(self, scenario: StaticScenario, defer_observation: bool = False):
        self.scenario = scenario
        self.collision = FastCollisionChecker(scenario.ogm.hard_safety, self.vehicle)
        self.connector = ReedsSheppGoalConnector(self.vehicle, self.collision, self.config)
        self.state = KinematicState(
            float(scenario.start_rear_pose[0]),
            float(scenario.start_rear_pose[1]),
            float(scenario.start_rear_pose[2]),
            float(scenario.start_steer_rad),
            1,
        )
        ok, clearance = self.collision.pose_ok(self.state.pose)
        if not ok:
            raise ValueError("scenario start pose is not collision-free")
        self.steps = 0
        self.last_speed_fraction = 0.0
        self.terminated = False
        self.truncated = False
        self.connector_result = None
        self._connector_cache_key = None
        self._connector_cache_result = None
        self._path = np.asarray(
            [[self.state.x, self.state.y, self.state.yaw, self.state.direction, self.state.steer]],
            dtype=np.float64,
        )
        route = np.asarray(
            (scenario.metadata or {}).get("known_route_states_local", ()),
            dtype=np.float64,
        )
        if route.ndim == 2 and route.shape[1] >= 5 and len(route) >= 2:
            self._expert_route = np.ascontiguousarray(route[:, :5])
            increments = np.hypot(
                np.diff(self._expert_route[:, 0]),
                np.diff(self._expert_route[:, 1]),
            )
            self._expert_route_arc = np.concatenate(
                (np.zeros((1,), dtype=np.float64), np.cumsum(increments))
            )
        else:
            self._expert_route = np.empty((0, 5), dtype=np.float64)
            self._expert_route_arc = np.empty((0,), dtype=np.float64)
        self._route_index = 0
        observation = None if defer_observation else self._observation()
        return observation, {
            "scenario_id": scenario.scenario_id,
            "start_clearance_m": float(clearance),
            "connector_available": None,
        }

    def observation(self) -> Dict[str, np.ndarray]:
        """Materialize the policy input after an optional deferred reset."""

        return self._observation()

    def _require_ready(self) -> None:
        if self.scenario is None or self.collision is None or self.connector is None or self.state is None:
            raise RuntimeError("reset() must be called first")

    def _observation(self) -> Dict[str, np.ndarray]:
        self._require_ready()
        self.envelope = self.shield.compute(self.collision, self.state)
        return {
            "raster": self.scenario.ogm.raster,
            "vector": state_vector(
                self.state.pose,
                self.state.steer,
                self.scenario.goal_rear_pose,
                self.vehicle,
                last_speed_fraction=self.last_speed_fraction,
                step_fraction=self.steps / float(max(1, self.config.max_decisions)),
                grid=self.scenario.ogm.grid,
            ),
            "envelope": self.envelope.model_input,
            "obstacle_distance": self.envelope.obstacle_model_input,
        }

    def _goal_potential(self, state: KinematicState) -> float:
        goal = self.scenario.goal_rear_pose
        distance = math.hypot(float(goal[0]) - state.x, float(goal[1]) - state.y)
        yaw = angle_error(float(goal[2]), state.yaw)
        steer = abs(state.steer) / max(1e-6, self.vehicle.max_steer)
        return -(distance + 1.75 * yaw + 0.15 * steer)

    def _route_projection(
        self,
        state: KinematicState,
        anchor_index: int,
        direction_active: bool,
    ) -> Dict[str, float]:
        """Project a state onto the time-ordered constructive witness.

        The search is local in route arclength.  That prevents a self-crossing
        multi-cusp witness from granting false progress by jumping to a later
        branch that happens to occupy the same XY position.
        """

        if len(self._expert_route) < 2:
            return {
                "index": 0,
                "arc_m": 0.0,
                "cross_track_m": 0.0,
                "heading_error_rad": 0.0,
                "direction_mismatch": 0.0,
                "potential": self._goal_potential(state),
            }
        anchor = int(np.clip(anchor_index, 0, len(self._expert_route) - 1))
        anchor_arc = float(self._expert_route_arc[anchor])
        low = int(
            np.searchsorted(
                self._expert_route_arc,
                anchor_arc - float(self.config.reward.route_projection_backtrack_m),
                side="left",
            )
        )
        high = int(
            np.searchsorted(
                self._expert_route_arc,
                anchor_arc + float(self.config.reward.route_projection_lookahead_m),
                side="right",
            )
        )
        high = max(low + 1, min(high, len(self._expert_route)))
        candidates = self._expert_route[low:high]
        dx = candidates[:, 0] - float(state.x)
        dy = candidates[:, 1] - float(state.y)
        distance = np.hypot(dx, dy)
        yaw_delta = np.arctan2(
            np.sin(candidates[:, 2] - float(state.yaw)),
            np.cos(candidates[:, 2] - float(state.yaw)),
        )
        heading_error = np.abs(yaw_delta)
        mismatch = np.asarray(
            candidates[:, 3] * float(state.direction) < 0.0,
            dtype=np.float64,
        )
        if not direction_active:
            mismatch.fill(0.0)
        score = (
            np.square(distance)
            + 0.20 * np.square(heading_error)
            + float(self.config.reward.route_direction_mismatch_weight) * mismatch
        )
        local_index = int(np.argmin(score))
        index = low + local_index
        cross_track = float(distance[local_index])
        yaw_error = float(heading_error[local_index])
        direction_mismatch = float(mismatch[local_index])
        potential = (
            float(self._expert_route_arc[index])
            - float(self.config.reward.route_cross_track_weight) * cross_track
            - float(self.config.reward.route_heading_weight) * yaw_error
            - float(self.config.reward.route_direction_mismatch_weight)
            * direction_mismatch
        )
        return {
            "index": int(index),
            "arc_m": float(self._expert_route_arc[index]),
            "cross_track_m": cross_track,
            "heading_error_rad": yaw_error,
            "direction_mismatch": direction_mismatch,
            "potential": float(potential),
        }

    def _vehicle_inside_goal(self, pose: Sequence[float]) -> bool:
        polygon = self.scenario.goal_polygon
        if len(polygon) < 3:
            return True
        return all(
            point_in_polygon(corner, polygon, tolerance=1e-6)
            for corner in self.vehicle.corners_from_rear(float(pose[0]), float(pose[1]), float(pose[2]))
        )

    def try_connector(self, commit: bool = False) -> ConnectorResult:
        self._require_ready()
        cache_key = (
            float(self.state.x),
            float(self.state.y),
            float(self.state.yaw),
            float(self.state.steer),
        )
        if self._connector_cache_key == cache_key and self._connector_cache_result is not None:
            result = self._connector_cache_result
        else:
            result = self.connector.connect(
                self.state.pose,
                self.scenario.goal_rear_pose,
                current_steer_rad=self.state.steer,
            )
            if result.success and not self._vehicle_inside_goal(result.states[-1, :3]):
                result = ConnectorResult(
                    False,
                    np.empty((0, 5), dtype=np.float64),
                    float("inf"),
                    -float("inf"),
                    {},
                    "final vehicle footprint is outside the target polygon",
                )
            self._connector_cache_key = cache_key
            self._connector_cache_result = result
        if commit and result.success:
            self.connector_result = result
            self._path = np.vstack((self._path, result.states[1:]))
            end = result.states[-1]
            self.state = KinematicState(float(end[0]), float(end[1]), float(end[2]), float(end[4]), int(end[3]))
            self.terminated = True
        return result

    def step(self, action: np.ndarray):
        self._require_ready()
        if self.terminated or self.truncated:
            raise RuntimeError("episode already finished")
        if self.envelope is None:
            self.envelope = self.shield.compute(self.collision, self.state)
        before = self.state
        before_route = None
        if len(self._expert_route) >= 2:
            before_route = self._route_projection(
                before,
                self._route_index,
                direction_active=abs(float(self.last_speed_fraction)) > 0.10,
            )
            before_potential = float(before_route["potential"])
        else:
            before_potential = self._goal_potential(before)
        previous_direction = before.direction
        shielded = self.shield.apply(action, self.envelope)
        next_state, segment = integrate_action(
            before,
            shielded.steer_rad,
            shielded.speed_mps,
            self.vehicle,
            self.config.shield,
        )
        collision_free, clearance = self.collision.check_poses(
            segment[:, 0], segment[:, 1], segment[:, 2]
        )
        exact_speed_scale = 1.0
        if not collision_free and abs(shielded.speed_mps) >= self.config.shield.minimum_motion_mps:
            # The paper mask is deliberately cheap. Resolve only its selected
            # primitive against the exact swept footprint and shorten it when
            # the radial approximation was optimistic.
            for candidate_scale in (0.75, 0.50, 0.25, 0.0):
                candidate_speed = shielded.speed_mps * candidate_scale
                candidate_state, candidate_segment = integrate_action(
                    before,
                    shielded.steer_rad,
                    candidate_speed,
                    self.vehicle,
                    self.config.shield,
                )
                candidate_ok, candidate_clearance = self.collision.check_poses(
                    candidate_segment[:, 0],
                    candidate_segment[:, 1],
                    candidate_segment[:, 2],
                )
                if candidate_ok:
                    exact_speed_scale = float(candidate_scale)
                    next_state = candidate_state
                    segment = candidate_segment
                    collision_free = True
                    clearance = candidate_clearance
                    shielded = replace(
                        shielded,
                        speed_mps=float(candidate_speed),
                        stopped_by_shield=abs(candidate_speed)
                        < self.config.shield.minimum_motion_mps,
                    )
                    break
        self.steps += 1
        reward = float(self.config.reward.step)
        info = {
            "shielded_action": {
                "steer_normalized": shielded.steer_normalized,
                "speed_fraction": shielded.speed_fraction,
                "steer_rad": shielded.steer_rad,
                "speed_mps": shielded.speed_mps,
                "safe_speed_mps": shielded.safe_speed_mps,
                "stopped_by_shield": shielded.stopped_by_shield,
            },
            "collision_free": bool(collision_free),
            "exact_speed_scale": float(exact_speed_scale),
            "min_clearance_m": float(clearance),
            "connector": None,
            "success": False,
            "route_guidance": None,
        }
        if not collision_free:
            reward += float(self.config.reward.collision)
            self.terminated = True
            info["failure_reason"] = "exact footprint collision or OGM boundary"
        else:
            self.state = next_state
            self._path = np.vstack((self._path, segment[1:]))
            self.last_speed_fraction = shielded.speed_fraction
            if before_route is not None:
                next_route = self._route_projection(
                    next_state,
                    int(before_route["index"]),
                    direction_active=abs(float(shielded.speed_mps))
                    >= self.config.shield.minimum_motion_mps,
                )
                progress = float(next_route["potential"]) - before_potential
                reward += self.config.reward.route_progress_scale * progress
                arc_regression = max(
                    0.0,
                    float(before_route["arc_m"]) - float(next_route["arc_m"]),
                )
                reward -= self.config.reward.route_regression_scale * arc_regression
                self._route_index = int(next_route["index"])
                info["route_guidance"] = {
                    "index": int(next_route["index"]),
                    "progress_m": float(next_route["arc_m"]),
                    "remaining_m": max(
                        0.0,
                        float(self._expert_route_arc[-1])
                        - float(next_route["arc_m"]),
                    ),
                    "cross_track_m": float(next_route["cross_track_m"]),
                    "heading_error_deg": math.degrees(
                        float(next_route["heading_error_rad"])
                    ),
                    "direction_mismatch": bool(
                        next_route["direction_mismatch"] > 0.5
                    ),
                }
            else:
                progress = self._goal_potential(next_state) - before_potential
                reward += self.config.reward.potential_scale * progress
            if clearance < self.config.reward.clearance_threshold_m:
                deficit = self.config.reward.clearance_threshold_m - max(float(clearance), 0.0)
                reward -= self.config.reward.clearance_scale * deficit
            steer_change = abs(next_state.steer - before.steer) / max(1e-6, self.vehicle.max_steer)
            reward -= self.config.reward.steer_rate_scale * steer_change
            if next_state.direction != previous_direction and abs(shielded.speed_mps) > 1e-6:
                reward += self.config.reward.gear_switch
            if shielded.speed_mps == 0.0:
                goal_distance = math.hypot(
                    self.scenario.goal_rear_pose[0] - next_state.x,
                    self.scenario.goal_rear_pose[1] - next_state.y,
                )
                if goal_distance > self.config.goal_xy_tolerance_m:
                    reward += self.config.reward.stopped_away_from_goal
            if self.steps >= int(self.config.connector_min_decisions):
                connector = self.try_connector(commit=True)
                if connector.success:
                    reward += self.config.reward.success
                    info["success"] = True
                    info["connector"] = connector.metadata
                    info["connector_score"] = connector.score
        if not self.terminated and self.steps >= self.config.max_decisions:
            self.truncated = True
            reward += self.config.reward.timeout
            info["failure_reason"] = "decision timeout"
        observation = self._observation() if not (self.terminated or self.truncated) else self._terminal_observation()
        return observation, float(reward), bool(self.terminated), bool(self.truncated), info

    def _terminal_observation(self) -> Dict[str, np.ndarray]:
        self.envelope = self.shield.compute(self.collision, self.state)
        return {
            "raster": self.scenario.ogm.raster,
            "vector": state_vector(
                self.state.pose,
                self.state.steer,
                self.scenario.goal_rear_pose,
                self.vehicle,
                self.last_speed_fraction,
                1.0,
                self.scenario.ogm.grid,
            ),
            "envelope": self.envelope.model_input,
            "obstacle_distance": self.envelope.obstacle_model_input,
        }

    @property
    def reference_states(self) -> np.ndarray:
        return np.asarray(self._path, dtype=np.float64).copy()
