#!/usr/bin/env python3
"""Inference adapter for PPO constrained-parking reference-path generation.

The policy is intentionally isolated behind a small ``predict`` contract.  An
SB3 checkpoint can run in the Python 3.11 sidecar, while this module and the
path-generation logic remain importable by the CARLA Python 3.7 process.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from ppo_parking_core import (
    ActionChunkingWrapper,
    ConstrainedParkingCoreEnv,
    EnvironmentConfig,
    ObservationConfig,
    ParkingScenario,
    VehicleGeometry,
    mask_boundary_points,
    points_in_convex_polygon,
    rear_pose_from_center,
    vehicle_polygon_from_rear,
)


@dataclass
class PPOPlanResult:
    """Duck-typed counterpart of ``hybrid_astar_8ch_bev.PlanResult``."""

    success: bool
    message: str
    states: np.ndarray
    expansions: int
    elapsed_s: float
    analytic_expansions: int
    min_clearance_m: float = float("nan")
    validation: dict = field(default_factory=dict)
    terminal_dock: dict = field(default_factory=dict)


def scenario_from_bev_mask(
    obstacle_mask,
    goal_center_pose,
    start_rear_pose=(0.0, 0.0, 0.0),
    vehicle=None,
    scenario_id="carla_live_bev",
    x_min=-10.0,
    x_max=10.0,
    y_min=-10.0,
    y_max=10.0,
    max_obstacle_points=4096,
    clear_goal_footprint=True,
):
    """Build a policy scenario from this project's metric ego-frame BEV mask.

    ``goal_center_pose`` must use the same BEV frame and geometric-center
    convention as ``plan_live_cvt_prediction``.  Returned reference states use
    the rear-axle convention expected by the existing path follower.
    """

    vehicle = vehicle or VehicleGeometry.carla_tesla_model3()
    goal = tuple(float(value) for value in goal_center_pose[:3])
    start = tuple(float(value) for value in start_rear_pose[:3])
    points = mask_boundary_points(
        obstacle_mask,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        max_points=max_obstacle_points,
    )
    if bool(clear_goal_footprint) and len(points):
        goal_rear = rear_pose_from_center(goal, vehicle)
        goal_polygon = vehicle_polygon_from_rear(goal_rear, vehicle, margin_m=0.0)
        points = points[~points_in_convex_polygon(points, goal_polygon)]
    return ParkingScenario(
        scenario_id=str(scenario_id),
        start_rear_pose=start,
        goal_center_pose=goal,
        obstacle_points=points,
        obstacle_polylines=[],
        bounds_xy=(float(x_min), float(x_max), float(y_min), float(y_max)),
    )


def _action_chunk_from_policy(policy, observation, chunk_length, deterministic):
    if hasattr(policy, "predict"):
        prediction = policy.predict(observation, deterministic=bool(deterministic))
        action = prediction[0] if isinstance(prediction, tuple) else prediction
    elif callable(policy):
        action = policy(observation)
    else:
        raise TypeError("policy must be callable or expose predict(observation)")
    chunk = np.asarray(action, dtype=np.int64).reshape((-1,))
    if len(chunk) != int(chunk_length):
        raise ValueError(
            "policy returned {} actions; expected chunk length {}".format(
                len(chunk),
                chunk_length,
            )
        )
    if np.any(chunk < 0) or np.any(chunk >= 8):
        raise ValueError("policy action indices must be in [0, 7]")
    return chunk


def _path_metrics(states):
    states = np.asarray(states, dtype=np.float64)
    if len(states) < 2:
        return {"path_length_m": 0.0, "pivot_points": 0}
    path_length = float(np.hypot(np.diff(states[:, 0]), np.diff(states[:, 1])).sum())
    moving = states[:, 3].astype(np.int64)
    moving = moving[moving != 0]
    pivots = int(np.count_nonzero(moving[1:] != moving[:-1])) if len(moving) > 1 else 0
    return {"path_length_m": path_length, "pivot_points": pivots}


class PPOReferencePathPlanner(object):
    """Roll out a chunked PPO policy and emit the shared Nx5 path contract."""

    def __init__(
        self,
        policy,
        vehicle=None,
        observation_config=None,
        environment_config=None,
        deterministic=True,
    ):
        self.policy = policy
        self.vehicle = vehicle or VehicleGeometry.carla_tesla_model3()
        self.observation_config = observation_config or ObservationConfig()
        self.environment_config = environment_config or EnvironmentConfig()
        self.deterministic = bool(deterministic)

    @classmethod
    def from_sb3_checkpoint(cls, checkpoint_path, device="cpu", **kwargs):
        """Load an SB3 checkpoint in the Python 3.11 training/sidecar process."""

        try:
            from stable_baselines3 import PPO
        except ImportError as exc:
            raise ImportError(
                "loading an SB3 checkpoint requires stable-baselines3 in the "
                "Python 3.11 environment"
            ) from exc
        model = PPO.load(str(checkpoint_path), device=str(device))
        return cls(model, **kwargs)

    def plan(self, scenario, start_rear_pose=None, max_primitive_steps=None):
        started = time.perf_counter()
        env = ConstrainedParkingCoreEnv(
            vehicle=self.vehicle,
            observation=self.observation_config,
            config=self.environment_config,
        )
        limit = (
            1000 if max_primitive_steps is None else max(1, int(max_primitive_steps))
        )
        observation, reset_info = env.reset(
            scenario,
            start_rear_pose=start_rear_pose,
            max_episode_steps=limit,
        )
        wrapper = ActionChunkingWrapper(
            env,
            chunk_length=int(self.environment_config.action_chunk_length),
        )
        total_reward = 0.0
        policy_calls = 0
        policy_inference_s = 0.0
        last_info = dict(reset_info)
        failure = None

        if bool(reset_info.get("reset_collision")):
            failure = "initial pose is in collision"
        elif env.out_of_bounds(env.state):
            failure = "initial pose is out of bounds"
        elif env.goal_reached(env.state):
            last_info["goal_reached"] = True

        while failure is None and not bool(last_info.get("goal_reached")) and not env.done:
            try:
                policy_started = time.perf_counter()
                action_chunk = _action_chunk_from_policy(
                    self.policy,
                    observation,
                    self.environment_config.action_chunk_length,
                    self.deterministic,
                )
                policy_inference_s += time.perf_counter() - policy_started
                policy_calls += 1
                observation, reward, _done, last_info = wrapper.step(action_chunk)
                total_reward += float(reward)
            except Exception as exc:  # Return a debuggable failed plan to CARLA.
                failure = "policy inference failed: {}".format(exc)

        success = bool(last_info.get("goal_reached", False)) and failure is None
        if failure is not None:
            message = failure
        elif success:
            message = "PPO policy reached the goal"
        elif last_info.get("collision"):
            message = "PPO path collided"
        elif last_info.get("out_of_bounds"):
            message = "PPO path left the planning bounds"
        elif last_info.get("truncated"):
            message = "PPO path exceeded {} primitive steps".format(limit)
        else:
            message = "PPO rollout stopped without reaching the goal"

        states = env.reference_states()
        metrics = _path_metrics(states)
        validation = {
            "valid": bool(success),
            "planner_algorithm": "ppo_curriculum_action_chunking",
            "paper": "arXiv:2601.22545v1",
            "chunk_length": int(self.environment_config.action_chunk_length),
            "primitive_steps": int(env.step_count),
            "policy_calls": int(policy_calls),
            "policy_inference_s": float(policy_inference_s),
            "total_reward": float(total_reward),
            "goal_position_error_m": float(
                last_info.get("goal_position_error_m", env.goal_errors()["position_m"])
            ),
            "goal_heading_error_deg": float(
                last_info.get("goal_heading_error_deg", env.goal_errors()["heading_deg"])
            ),
            **metrics
        }
        if not success:
            validation["failure_reasons"] = [message]
        return PPOPlanResult(
            success=success,
            message=message,
            states=states,
            expansions=0,
            elapsed_s=float(time.perf_counter() - started),
            analytic_expansions=0,
            min_clearance_m=float("nan"),
            validation=validation,
            terminal_dock={},
        )


__all__ = [
    "PPOPlanResult",
    "PPOReferencePathPlanner",
    "scenario_from_bev_mask",
]
