"""Full virtual policy rollout and follower-compatible receding-horizon plan."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import SystemConfig
from .contracts import (
    ActionCommand,
    EpisodeMemory,
    ParkingScene,
    PlanResult,
    PolicyObservation,
    wrap_pi,
)
from .environment import HOPEParkingEnv
from .sac import ShieldedSAC


def _world_state_to_local(row: np.ndarray, origin: Tuple[float, float, float]) -> List[float]:
    dx, dy = float(row[1]) - origin[0], float(row[2]) - origin[1]
    cosine, sine = math.cos(origin[2]), math.sin(origin[2])
    direction = int(np.sign(row[4]))
    if direction == 0:
        direction = int(np.sign(row[8])) or 1
    return [
        cosine * dx + sine * dy,
        -sine * dx + cosine * dy,
        wrap_pi(float(row[3]) - origin[2]),
        direction,
        float(row[5]),
    ]


class HOPEPolicyPlanner:
    """Prove a complete virtual route before authorizing one 0.5-s chunk."""

    def __init__(self, agent: ShieldedSAC, environment: HOPEParkingEnv, config: SystemConfig):
        self.agent = agent
        self.environment = environment
        self.config = config
        self.previous_successful_states: Optional[np.ndarray] = None

    def _continuity_cost(self, states: np.ndarray) -> float:
        previous = self.previous_successful_states
        if previous is None or len(previous) < 2 or len(states) < 2:
            return 0.0
        start_xy = states[0, 1:3]
        start_index = int(np.argmin(np.linalg.norm(previous[:, 1:3] - start_xy, axis=1)))
        previous_suffix = previous[start_index:]
        count = min(200, len(previous_suffix), len(states))
        if count < 2:
            return 0.0
        old_indices = np.linspace(0, len(previous_suffix) - 1, count).astype(np.int64)
        new_indices = np.linspace(0, len(states) - 1, count).astype(np.int64)
        return float(np.linalg.norm(
            previous_suffix[old_indices, 1:3] - states[new_indices, 1:3], axis=1
        ).mean())

    def _rollout(
        self,
        scene: ParkingScene,
        deterministic: bool,
        initial_lidar: Optional[np.ndarray] = None,
        initial_memory: Optional[EpisodeMemory] = None,
    ) -> PlanResult:
        started = time.perf_counter()
        observation, _ = self.environment.reset(scene=scene, memory=initial_memory)
        if initial_lidar is not None:
            observation = PolicyObservation(
                bev=observation.bev,
                lidar=np.asarray(initial_lidar, dtype=np.float32),
                target=observation.target,
                action_mask=observation.action_mask,
                vehicle_state=observation.vehicle_state,
            )
        controls: List[ActionCommand] = []
        rows: List[np.ndarray] = []
        origin = scene.start.pose
        initial = np.asarray([
            0.0, scene.start.x, scene.start.y, scene.start.yaw,
            scene.start.speed_mps, scene.start.steering_rad,
            scene.start.acceleration_mps2, scene.start.steering_rate_rad_s,
            scene.start.direction, scene.start.gear_dwell_remaining_s,
        ], dtype=np.float64)
        rows.append(initial)
        final_info: Dict[str, object] = {}
        rs_decisions = 0
        shield_overrides = 0
        minimum_clearance = float("inf")
        for _ in range(self.config.scenario.max_decisions):
            raw = self.environment.rs_suffix_action()
            raw_valid = raw is None
            if raw is None:
                raw = self.agent.act(observation.as_dict(), deterministic=deterministic)
            else:
                rs_decisions += 1
            result = self.environment.step(raw, raw_action_valid=raw_valid, stage="carla_virtual")
            final_info = result.info
            shield_overrides += int(bool(result.info["shield_override"]))
            minimum_clearance = min(
                minimum_clearance, float(result.info["min_clearance_m"])
            )
            assert self.environment.shield is not None
            executed = np.asarray(result.info["executed_unit_action"], dtype=np.float32)
            speed_limit = (
                self.config.dynamics.forward_speed_mps
                if executed[1] >= 0.0 else self.config.dynamics.reverse_speed_mps
            )
            controls.append(ActionCommand(
                float(executed[0]) * self.environment.vehicle.max_steer_rad,
                float(executed[1]) * speed_limit,
                self.config.dynamics.decision_dt_s,
            ))
            # The exact dynamics rollout that produced this transition is
            # reconstructed from the previous terminal state and command.
            rollout = self.environment.last_rollout or self.environment.dynamics.rollout(
                self._state_from_row(rows[-1]), controls[-1]
            )
            appended = rollout.samples[1:].copy()
            appended[:, 0] += float(rows[-1][0])
            rows.extend(appended)
            observation = result.observation
            if result.done:
                break
        success = bool(final_info.get("success", False))
        states = np.vstack(rows)
        path_length = float(
            np.linalg.norm(np.diff(states[:, 1:3], axis=0), axis=1).sum()
        ) if len(states) > 1 else 0.0
        moving_directions = [
            int(np.sign(command.signed_target_speed_mps)) for command in controls
            if abs(command.signed_target_speed_mps) > 1.0e-6
        ]
        gear_switches = sum(
            left != right for left, right in zip(moving_directions, moving_directions[1:])
        )
        steering_change = sum(
            abs(left.target_steering_rad - right.target_steering_rad)
            for left, right in zip(controls, controls[1:])
        )
        continuity = self._continuity_cost(states)
        clearance = 10.0 if not math.isfinite(minimum_clearance) else max(0.0, minimum_clearance)
        completion_time = len(controls) * self.config.dynamics.decision_dt_s
        planning_cost = (
            path_length
            + 0.15 * completion_time
            + 2.0 * gear_switches
            + 0.50 / max(0.05, clearance)
            + 0.25 * steering_change
            + 1.0 * shield_overrides
            + 0.50 * continuity
            + (0.0 if success else 1_000.0)
        )
        return PlanResult(
            success=success,
            controls=tuple(controls),
            states=states,
            message="policy reached configured HOPE goal" if success else "virtual policy rollout did not reach goal",
            metadata={
                "deterministic": deterministic,
                "decisions": len(controls),
                "elapsed_s": time.perf_counter() - started,
                "final": final_info,
                "origin": origin,
                "rs_decisions": rs_decisions,
                "rs_usage_rate": rs_decisions / float(max(1, len(controls))),
                "planning_cost": planning_cost,
                "cost_components": {
                    "path_length_m": path_length,
                    "completion_time_s": completion_time,
                    "gear_switches": gear_switches,
                    "min_clearance_m": clearance,
                    "steering_change_rad": steering_change,
                    "shield_overrides": shield_overrides,
                    "previous_path_continuity_m": continuity,
                },
            },
        )

    @staticmethod
    def _state_from_row(row: np.ndarray):
        from .contracts import KinematicState
        return KinematicState(
            x=float(row[1]), y=float(row[2]), yaw=float(row[3]), speed_mps=float(row[4]),
            steering_rad=float(row[5]), acceleration_mps2=float(row[6]),
            steering_rate_rad_s=float(row[7]), direction=int(row[8]),
            gear_dwell_remaining_s=float(row[9]),
        )

    def plan(
        self,
        scene: ParkingScene,
        stochastic_candidates: Optional[int] = None,
        initial_lidar: Optional[np.ndarray] = None,
        actual_episode_memory: Optional[EpisodeMemory] = None,
    ) -> PlanResult:
        candidates = [self._rollout(
            scene,
            deterministic=True,
            initial_lidar=initial_lidar,
            initial_memory=(actual_episode_memory.copy() if actual_episode_memory else None),
        )]
        candidate_count = (
            self.config.training.stochastic_inference_candidates
            if stochastic_candidates is None else int(stochastic_candidates)
        )
        for _ in range(max(0, candidate_count)):
            candidates.append(self._rollout(
                scene,
                deterministic=False,
                initial_lidar=initial_lidar,
                initial_memory=(actual_episode_memory.copy() if actual_episode_memory else None),
            ))
        successful = [candidate for candidate in candidates if candidate.success]
        if successful:
            best = min(
                successful,
                key=lambda candidate: float(candidate.metadata["planning_cost"]),
            )
            self.previous_successful_states = np.asarray(best.states, dtype=np.float64).copy()
        else:
            best = min(
                candidates,
                key=lambda candidate: (
                    float((candidate.metadata.get("final") or {}).get(
                        "position_error_m", float("inf")
                    )),
                    float(candidate.metadata["planning_cost"]),
                ),
            )
        metadata = dict(best.metadata)
        metadata.update({
            "candidate_count": len(candidates),
            "successful_candidate_count": len(successful),
            "candidate_costs": [
                float(candidate.metadata["planning_cost"]) for candidate in candidates
            ],
            "selected_candidate_index": next(
                index for index, candidate in enumerate(candidates) if candidate is best
            ),
        })
        return PlanResult(
            success=best.success,
            controls=best.controls,
            states=best.states,
            message=best.message,
            metadata=metadata,
        )

    def follower_payload(
        self,
        scene: ParkingScene,
        plan: PlanResult,
        path_origin_pose: Optional[Tuple[float, float, float]] = None,
    ) -> Dict[str, object]:
        # HybridPathFollower anchors states at the CARLA actor origin, whereas
        # policy/dynamics states use rear axle. The caller supplies that actor
        # origin explicitly in live CARLA use.
        origin = scene.start.pose if path_origin_pose is None else tuple(map(float, path_origin_pose))
        local_states = [_world_state_to_local(row, origin) for row in plan.states]
        target_local = []
        cosine, sine = math.cos(origin[2]), math.sin(origin[2])
        for x, y in scene.slot_polygon:
            dx, dy = x - origin[0], y - origin[1]
            target_local.append([cosine * dx + sine * dy, -sine * dx + cosine * dy])
        trajectory = []
        for index, state in enumerate(local_states):
            speed_mps = abs(float(plan.states[index, 4]))
            trajectory.append({
                "target_speed_kmh": speed_mps * 3.6,
                "time_s": float(plan.states[index, 0]),
            })
        xy = np.asarray(local_states, dtype=np.float64)[:, :2]
        length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if len(xy) > 1 else 0.0
        switches = sum(
            a[3] != b[3] for a, b in zip(local_states, local_states[1:])
            if abs(a[3]) > 0 and abs(b[3]) > 0
        )
        return {
            "ok": bool(plan.success),
            "trackable": bool(plan.success and len(local_states) >= 2),
            "planner_kind": "hope_paper_tesla" if self.config.network.mode == "reference" else "hope_carla_enhanced",
            "planner_algorithm": "hope_sac_transformer",
            "message": plan.message,
            "reference_point": "rear_axle",
            "states": local_states,
            "rear_path_xy": [row[:2] for row in local_states],
            "path_xy": [row[:2] for row in local_states],
            "trajectory": trajectory,
            "trajectory_profile": {
                "source": "hope_sac_transformer",
                "decision_dt_s": self.config.dynamics.decision_dt_s,
            },
            "target_slot": {"polygon_xy": target_local},
            "path_length_m": length,
            "path_quality": {"gear_switches": switches},
            "collision_policy": {"online_recovery": True},
            "execute_until_s": self.config.dynamics.decision_dt_s,
            "requires_sensor_resync_and_replan": True,
            "virtual_plan_metadata": dict(plan.metadata),
        }
