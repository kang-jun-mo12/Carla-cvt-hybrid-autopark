"""Policy rollout plus exact RS suffix producing the live Nx5 path contract."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from hybrid_astar_8ch_bev import VehicleConfig

from .config import EnvConfig
from .collision import FastCollisionChecker
from .contract import StaticScenario
from .env import StaticParkingEnv


@dataclass(frozen=True)
class PlannerResult:
    success: bool
    states: np.ndarray
    message: str
    metadata: Dict[str, object]


def _path_score(states: np.ndarray, min_clearance: float) -> float:
    if len(states) < 2:
        return float("inf")
    distance = np.hypot(np.diff(states[:, 0]), np.diff(states[:, 1]))
    moving = distance > 1e-6
    gear_switches = int(np.count_nonzero((states[1:, 3] != states[:-1, 3]) & moving))
    steer_variation = float(np.abs(np.diff(states[:, 4]))[moving].sum()) if np.any(moving) else 0.0
    return (
        float(distance.sum())
        + 2.0 * gear_switches
        + 0.45 * steer_variation
        - 0.20 * min(max(float(min_clearance), 0.0), 2.0)
    )


class RLOGMPlanner:
    def __init__(
        self,
        policy,
        vehicle: Optional[VehicleConfig] = None,
        config: EnvConfig = EnvConfig(),
    ):
        if not hasattr(policy, "act") and not callable(policy):
            raise TypeError("policy must expose act(observation) or be callable")
        self.policy = policy
        self.vehicle = vehicle or VehicleConfig()
        self.config = config

    def _action(self, observation, deterministic: bool) -> np.ndarray:
        if hasattr(self.policy, "act"):
            return np.asarray(self.policy.act(observation, deterministic=deterministic), dtype=np.float32)
        try:
            return np.asarray(self.policy(observation, deterministic=deterministic), dtype=np.float32)
        except TypeError:
            return np.asarray(self.policy(observation), dtype=np.float32)

    def _rollout(self, scenario: StaticScenario, deterministic: bool) -> PlannerResult:
        started = time.perf_counter()
        env = StaticParkingEnv(self.vehicle, self.config)
        observation, reset_info = env.reset(scenario, defer_observation=True)
        direct = env.try_connector(commit=True)
        if direct.success:
            states = env.reference_states
            collision = FastCollisionChecker(scenario.ogm.hard_safety, self.vehicle)
            valid, clearance = collision.check_poses(states[:, 0], states[:, 1], states[:, 2])
            return PlannerResult(
                bool(valid),
                states,
                "ok" if valid else "direct connector failed final exact validation",
                {
                    "policy_decisions": 0,
                    "handoff_index": 0,
                    "connector": direct.metadata,
                    "min_clearance_m": float(clearance),
                    "planning_latency_ms": 1000.0 * (time.perf_counter() - started),
                },
            )
        observation = env.observation()
        last_info = {}
        for decision in range(self.config.max_decisions):
            action = self._action(observation, deterministic=deterministic)
            observation, _reward, terminated, truncated, info = env.step(action)
            last_info = info
            if terminated or truncated:
                break
        states = env.reference_states
        collision = FastCollisionChecker(scenario.ogm.hard_safety, self.vehicle)
        valid, clearance = collision.check_poses(states[:, 0], states[:, 1], states[:, 2])
        success = bool(last_info.get("success", False) and valid)
        handoff_index = None
        connector = last_info.get("connector")
        if connector is not None:
            suffix_handoff = int(connector.get("handoff_index", 0))
            handoff_index = max(0, len(states) - len(env.connector_result.states) + suffix_handoff)
        message = "ok" if success else str(last_info.get("failure_reason", "policy did not reach a valid RS handoff"))
        return PlannerResult(
            success,
            states,
            message,
            {
                "policy_decisions": int(env.steps),
                "handoff_index": handoff_index,
                "connector": connector,
                "min_clearance_m": float(clearance),
                "exact_validation": bool(valid),
                "path_score": _path_score(states, clearance),
                "planning_latency_ms": 1000.0 * (time.perf_counter() - started),
                "reset": reset_info,
            },
        )

    def plan(self, scenario: StaticScenario, stochastic_candidates: int = 0) -> PlannerResult:
        results = [self._rollout(scenario, deterministic=True)]
        for _ in range(max(0, int(stochastic_candidates))):
            results.append(self._rollout(scenario, deterministic=False))
        successful = [item for item in results if item.success]
        if successful:
            return min(successful, key=lambda item: float(item.metadata.get("path_score", 0.0)))
        return min(results, key=lambda item: len(item.states), default=results[0])
