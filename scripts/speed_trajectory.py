#!/usr/bin/env python3
"""Time-parameterize a geometric Hybrid A* parking path."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class SpeedTrajectoryConfig:
    forward_speed_kmh: float = 7.5
    reverse_speed_kmh: float = 5.0
    terminal_speed_kmh: float = 1.5
    terminal_alignment_speed_kmh: float = 1.0
    terminal_approach_distance_m: float = 1.8
    max_acceleration_mps2: float = 1.0
    max_deceleration_mps2: float = 1.3
    max_lateral_acceleration_mps2: float = 0.85
    steering_slowdown_gain: float = 1.6
    gear_change_hold_s: float = 0.20


def _final_segment_remaining(ds, directions):
    count = len(directions)
    remaining = np.full(count, np.inf, dtype=np.float64)
    if count == 0:
        return remaining
    start = 0
    changes = np.nonzero(directions[1:] != directions[:-1])[0]
    if len(changes):
        start = int(changes[-1] + 1)
    remaining[-1] = 0.0
    for index in range(count - 2, start - 1, -1):
        remaining[index] = remaining[index + 1] + float(ds[index + 1])
    return remaining


def time_parameterize_trajectory(states, vehicle, config=None, initial_speed_kmh=0.0):
    """Return per-state speed/time records and a profile summary.

    The spatial path remains exactly collision-checked Hybrid A*.  This pass
    adds a dynamically feasible longitudinal profile with curvature limits,
    acceleration/deceleration envelopes, zero-speed gear cusps and a slow
    terminal insertion zone.
    """

    cfg = config or SpeedTrajectoryConfig()
    rows = np.asarray(states, dtype=np.float64)
    if rows.ndim != 2 or len(rows) == 0 or rows.shape[1] < 5:
        return [], {"kind": "speed_time_parameterized_v1", "state_count": 0, **asdict(cfg)}

    count = len(rows)
    ds = np.zeros(count, dtype=np.float64)
    if count > 1:
        ds[1:] = np.hypot(np.diff(rows[:, 0]), np.diff(rows[:, 1]))
    directions = np.where(rows[:, 3] >= 0.0, 1, -1)
    curvature = np.tan(rows[:, 4]) / max(1e-9, float(vehicle.wheel_base))
    max_steer = max(1e-9, float(vehicle.max_steer))

    base_kmh = np.where(
        directions > 0,
        min(float(cfg.forward_speed_kmh), float(vehicle.forward_speed_limit_kmh)),
        min(float(cfg.reverse_speed_kmh), float(vehicle.reverse_speed_limit_kmh)),
    )
    steer_ratio = np.abs(rows[:, 4]) / max_steer
    speed_limit_kmh = base_kmh / (1.0 + float(cfg.steering_slowdown_gain) * steer_ratio)

    lateral_limit_kmh = np.full(count, np.inf, dtype=np.float64)
    curved = np.abs(curvature) > 1e-7
    lateral_limit_kmh[curved] = (
        np.sqrt(float(cfg.max_lateral_acceleration_mps2) / np.abs(curvature[curved])) * 3.6
    )
    speed_limit_kmh = np.minimum(speed_limit_kmh, lateral_limit_kmh)

    steering_limit_kmh = np.asarray(
        [
            float(vehicle.max_speed_for_bicycle_steer_kmh(float(steer), int(direction)))
            for steer, direction in zip(rows[:, 4], directions)
        ],
        dtype=np.float64,
    )
    speed_limit_kmh = np.minimum(speed_limit_kmh, steering_limit_kmh)

    remaining = _final_segment_remaining(ds, directions)
    terminal = remaining <= float(cfg.terminal_approach_distance_m) + 1e-9
    speed_limit_kmh[terminal] = np.minimum(speed_limit_kmh[terminal], float(cfg.terminal_speed_kmh))
    speed_limit_mps = np.maximum(0.0, speed_limit_kmh / 3.6)

    stop_indices = {count - 1}
    for index in range(1, count):
        if directions[index] != directions[index - 1]:
            stop_indices.add(index - 1)
            stop_indices.add(index)

    speed = speed_limit_mps.copy()
    speed[0] = min(speed[0], max(0.0, float(initial_speed_kmh)) / 3.6)
    for index in stop_indices:
        speed[index] = 0.0

    acceleration = float(cfg.max_acceleration_mps2)
    for index in range(1, count):
        if index in stop_indices:
            continue
        reachable = math.sqrt(max(0.0, speed[index - 1] ** 2 + 2.0 * acceleration * ds[index]))
        speed[index] = min(speed[index], reachable)

    deceleration = float(cfg.max_deceleration_mps2)
    for index in range(count - 2, -1, -1):
        if index in stop_indices:
            continue
        reachable = math.sqrt(max(0.0, speed[index + 1] ** 2 + 2.0 * deceleration * ds[index + 1]))
        speed[index] = min(speed[index], reachable)

    records = []
    elapsed = 0.0
    distance = 0.0
    for index, state in enumerate(rows):
        target_acceleration = 0.0
        if index > 0:
            edge_distance = float(ds[index])
            distance += edge_distance
            speed_sum = float(speed[index - 1] + speed[index])
            if edge_distance > 1e-9:
                elapsed += 2.0 * edge_distance / max(0.20, speed_sum)
                target_acceleration = (speed[index] ** 2 - speed[index - 1] ** 2) / (2.0 * edge_distance)
            if directions[index] != directions[index - 1]:
                elapsed += float(cfg.gear_change_hold_s)
        phase = "TERMINAL_INSERT" if terminal[index] else "TRACK"
        if index in stop_indices:
            phase = "FINAL_STOP" if index == count - 1 else "GEAR_STOP"
        target_speed_kmh = float(speed[index] * 3.6)
        records.append(
            {
                "index": int(index),
                "x_m": float(state[0]),
                "y_m": float(state[1]),
                "yaw_rad": float(state[2]),
                "direction": int(directions[index]),
                "steer_rad": float(state[4]),
                "distance_m": float(distance),
                "remaining_distance_m": float(remaining[index]) if np.isfinite(remaining[index]) else None,
                "time_s": float(elapsed),
                "target_speed_kmh": target_speed_kmh,
                "signed_target_speed_kmh": float(directions[index] * target_speed_kmh),
                "target_acceleration_mps2": float(target_acceleration),
                "curvature_1pm": float(curvature[index]),
                "lateral_acceleration_mps2": float(speed[index] ** 2 * abs(curvature[index])),
                "phase": phase,
            }
        )

    positive = speed[speed > 1e-6]
    summary = {
        "kind": "speed_time_parameterized_v1",
        "state_count": int(count),
        "duration_s": float(elapsed),
        "path_length_m": float(ds.sum()),
        "max_target_speed_kmh": float(speed.max(initial=0.0) * 3.6),
        "mean_moving_speed_kmh": float(positive.mean() * 3.6) if len(positive) else 0.0,
        "initial_speed_kmh": float(max(0.0, initial_speed_kmh)),
        "gear_stops": int(np.count_nonzero(directions[1:] != directions[:-1])),
        **asdict(cfg),
    }
    return records, summary
