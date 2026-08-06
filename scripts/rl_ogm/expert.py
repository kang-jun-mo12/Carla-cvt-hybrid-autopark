"""Training-only demonstrations extracted from certified constructive routes."""

from __future__ import annotations

from typing import Optional

import numpy as np

from hybrid_astar_8ch_bev import VehicleConfig

from .env import StaticParkingEnv
from .kinematics import KinematicState


def _route_array(scenario) -> np.ndarray:
    route = np.asarray(
        (scenario.metadata or {}).get("known_route_states_local", ()),
        dtype=np.float64,
    )
    if route.ndim != 2 or route.shape[1] < 5 or len(route) < 2:
        return np.empty((0, 5), dtype=np.float64)
    return np.ascontiguousarray(route[:, :5])


def route_expert_indices(route: np.ndarray, max_samples: int) -> np.ndarray:
    """Cover the whole route while always retaining both sides of every cusp."""

    route = np.asarray(route, dtype=np.float64)
    count = max(0, int(max_samples))
    if count == 0 or len(route) < 2:
        return np.empty((0,), dtype=np.int64)
    last_action_index = len(route) - 2
    cusp_edges = np.flatnonzero(route[1:, 3] != route[:-1, 3])
    priority = {0, last_action_index}
    for edge in cusp_edges:
        priority.update((max(0, int(edge) - 1), int(edge), min(last_action_index, int(edge) + 1)))
    priority = {item for item in priority if 0 <= item <= last_action_index}
    if len(priority) >= count:
        ordered = np.asarray(sorted(priority), dtype=np.int64)
        selected = np.linspace(0, len(ordered) - 1, count).round().astype(np.int64)
        return np.unique(ordered[selected])

    arc = np.concatenate(
        (
            np.zeros((1,), dtype=np.float64),
            np.cumsum(np.hypot(np.diff(route[:, 0]), np.diff(route[:, 1]))),
        )
    )
    remaining = count - len(priority)
    targets = np.linspace(0.0, float(arc[last_action_index]), remaining + 2)[1:-1]
    uniform = np.searchsorted(arc, targets, side="left")
    selected = set(priority)
    selected.update(int(np.clip(item, 0, last_action_index)) for item in uniform)
    if len(selected) < count:
        candidates = np.linspace(0, last_action_index, count * 3 + 2).round().astype(int)
        for item in candidates:
            selected.add(int(item))
            if len(selected) >= count:
                break
    return np.asarray(sorted(selected)[:count], dtype=np.int64)


def _expert_action(route: np.ndarray, index: int, vehicle, env_config) -> np.ndarray:
    """Infer one constant-control decision from the fine-grained witness."""

    index = int(np.clip(index, 0, len(route) - 2))
    direction = 1 if float(route[index + 1, 3]) >= 0.0 else -1
    speed = (
        float(env_config.shield.forward_speed_mps)
        if direction > 0
        else float(env_config.shield.reverse_speed_mps)
    )
    desired_arc = speed * float(env_config.shield.decision_dt_s)
    target = index + 1
    accumulated = 0.0
    while target + 1 < len(route):
        if (1 if float(route[target + 1, 3]) >= 0.0 else -1) != direction:
            break
        accumulated += float(
            np.hypot(
                route[target + 1, 0] - route[target, 0],
                route[target + 1, 1] - route[target, 1],
            )
        )
        target += 1
        if accumulated >= desired_arc:
            break
    steer = float(route[target, 4]) / max(1e-6, float(vehicle.max_steer))
    return np.asarray(
        [np.clip(steer, -1.0, 1.0), float(direction)],
        dtype=np.float32,
    )


def add_scenario_expert_samples(
    replay,
    scenario,
    env_config,
    max_samples: int,
    vehicle: Optional[VehicleConfig] = None,
) -> int:
    """Materialize state/action pairs from a scene's certified route."""

    route = _route_array(scenario)
    indices = route_expert_indices(route, max_samples)
    if len(indices) == 0:
        return 0
    vehicle = vehicle or VehicleConfig()
    env = StaticParkingEnv(vehicle=vehicle, config=env_config)
    env.reset(scenario, defer_observation=True)
    arc = np.concatenate(
        (
            np.zeros((1,), dtype=np.float64),
            np.cumsum(np.hypot(np.diff(route[:, 0]), np.diff(route[:, 1]))),
        )
    )
    nominal_decision_motion = max(
        1e-3,
        0.5
        * (
            float(env_config.shield.forward_speed_mps)
            + float(env_config.shield.reverse_speed_mps)
        )
        * float(env_config.shield.decision_dt_s),
    )
    added = 0
    for index in indices:
        row = route[int(index)]
        direction = 1 if float(row[3]) >= 0.0 else -1
        env.state = KinematicState(
            float(row[0]),
            float(row[1]),
            float(row[2]),
            float(row[4]),
            direction,
        )
        env.steps = int(
            np.clip(
                round(float(arc[int(index)]) / nominal_decision_motion),
                0,
                max(0, int(env_config.max_decisions) - 1),
            )
        )
        env.last_speed_fraction = 0.0 if int(index) == 0 else float(direction)
        env.envelope = None
        observation = env.observation()
        replay.add(
            observation,
            _expert_action(route, int(index), vehicle, env_config),
        )
        added += 1
    return added
