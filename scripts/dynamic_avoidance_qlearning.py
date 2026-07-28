#!/usr/bin/env python
"""Tabular Q-learning stop gate for the live dynamic-avoidance contract.

The live controller exposes an 81-value continuous observation and expects a
two-value raw residual action.  Classical Q-learning needs finite state and
action sets, so this module bins the safety-relevant observation values and
learns only whether the nominal controller may continue or must stop.  It
deliberately has no CARLA or PyTorch dependency.
"""

from __future__ import print_function

import json
import os

import numpy as np


Q_TABLE_FORMAT = "dynamic_avoidance_tabular_q_stop_gate_v2"

# Raw actions use the live controller contract.  The first value maps raw
# speed in [-1, 1] to a speed scale in [0, 1]; Q-learning keeps the second
# steering value fixed at zero so it never changes the planned parking path.
ACTION_NAMES = ("normal", "stop")
ACTION_VALUES = np.asarray(
    [
        [1.00, 0.00],
        [-1.00, 0.00],
    ],
    dtype=np.float32,
)

# These thresholds deliberately coincide with boundaries in STATE_SHAPE.
# Therefore every stop/no-stop label is representable by the tabular state;
# the learner never has to separate two differently labelled samples that
# have already collapsed into the same discrete state.
STOP_GATE_TTC_S = 3.0
STOP_GATE_FORWARD_DISTANCE_M = 6.0
STOP_GATE_LATERAL_M = 1.5
STOP_GATE_CLEARANCE_M = 2.0

# TTC, longitudinal distance, lateral position, lateral-motion phase, ego
# speed, direction, nearest clearance and track count.
STATE_SHAPE = (4, 4, 5, 4, 3, 2, 3, 3)
STATE_COUNT = int(np.prod(np.asarray(STATE_SHAPE, dtype=np.int64)))


def _bin(value, upper_bounds):
    value = float(value)
    for index, upper in enumerate(upper_bounds):
        if value <= float(upper):
            return int(index)
    return int(len(upper_bounds))


def discretize_observation(observation):
    """Convert the 81-value live observation into eight categorical values."""
    obs = np.asarray(observation, dtype=np.float32).reshape(-1)
    if len(obs) < 18:
        raise ValueError("dynamic observation must contain at least 18 values")

    speed_kmh = max(0.0, float(obs[0]) * 15.0)
    reverse = float(obs[1]) < 0.0
    track_count = int(round(max(0.0, float(obs[6])) * 8.0))
    clearance_m = max(0.0, float(obs[7]) * 10.0)
    ttc_s = max(0.0, float(obs[8]) * 4.0)

    # The first encoded track is the most travel-relevant one.  Its x and vx
    # are already expressed in the current forward/reverse travel direction.
    travel_x_m = float(obs[9]) * 12.0
    lateral_y_m = float(obs[10]) * 8.0
    lateral_v_mps = float(obs[12]) * 8.0

    if track_count <= 0:
        motion_phase = 0  # no tracked object
    elif abs(lateral_v_mps) <= 0.15:
        motion_phase = 1  # stationary/lateral speed is negligible
    elif lateral_y_m * lateral_v_mps < -0.10:
        motion_phase = 2  # moving toward the path centre
    else:
        motion_phase = 3  # moving away or passing along the same side

    state = (
        _bin(ttc_s, (1.15, 2.0, 3.0)),
        _bin(travel_x_m, (0.0, 3.0, 6.0)),
        _bin(lateral_y_m, (-1.5, -0.35, 0.35, 1.5)),
        int(motion_phase),
        _bin(speed_kmh, (0.5, 3.0)),
        1 if reverse else 0,
        _bin(clearance_m, (0.75, 2.0)),
        0 if track_count <= 0 else 1 if track_count == 1 else 2,
    )
    return state


def state_to_index(state):
    state = tuple(int(value) for value in state)
    if len(state) != len(STATE_SHAPE):
        raise ValueError("invalid Q-learning state rank")
    return int(np.ravel_multi_index(state, STATE_SHAPE))


def observation_to_state_index(observation):
    return state_to_index(discretize_observation(observation))


def stop_gate_hazard(observation):
    """Return whether a tracked pedestrian should close the stop gate.

    TTC catches an approaching/crossing pedestrian.  The proximity corridor
    is the low-speed fallback for a stationary pedestrian, for which TTC is
    infinite even though the parking path is blocked.  Track coordinates are
    already normalized to the vehicle's current travel direction.
    """
    obs = np.asarray(observation, dtype=np.float32).reshape(-1)
    if len(obs) < 18:
        raise ValueError("dynamic observation must contain at least 18 values")

    track_count = int(round(max(0.0, float(obs[6])) * 8.0))
    if track_count <= 0:
        return False

    clearance_m = max(0.0, float(obs[7]) * 10.0)
    ttc_s = max(0.0, float(obs[8]) * 4.0)
    travel_x_m = float(obs[9]) * 12.0
    lateral_y_m = float(obs[10]) * 8.0
    in_path_corridor = (
        travel_x_m <= STOP_GATE_FORWARD_DISTANCE_M
        and abs(lateral_y_m) <= STOP_GATE_LATERAL_M
    )
    ttc_hazard = ttc_s <= STOP_GATE_TTC_S
    proximity_hazard = (
        in_path_corridor and clearance_m <= STOP_GATE_CLEARANCE_M
    )
    return bool(ttc_hazard or proximity_hazard)


def discrete_state_requires_stop(state):
    """Conservative stop label using only the eight tabular state bins."""
    state = tuple(int(value) for value in state)
    if len(state) != len(STATE_SHAPE):
        raise ValueError("invalid Q-learning state rank")
    ttc_bin, travel_x_bin, lateral_bin = state[:3]
    clearance_bin = state[6]
    track_count_bin = state[7]
    if track_count_bin <= 0:
        return False
    ttc_hazard = ttc_bin <= 2
    proximity_hazard = (
        travel_x_bin <= 2
        and 1 <= lateral_bin <= 3
        and clearance_bin <= 1
    )
    return bool(ttc_hazard or proximity_hazard)


def initialize_stop_gate_q_prior(policy, value=0.05):
    """Seed every unseen state with a small safe normal/stop preference.

    Real transitions quickly dominate this deliberately tiny prior, while an
    out-of-distribution TTC state no longer defaults to NORMAL merely because
    both action values are tied at zero.
    """
    prior = abs(float(value))
    for state_index in range(STATE_COUNT):
        state = np.unravel_index(state_index, STATE_SHAPE)
        action_index = 1 if discrete_state_requires_stop(state) else 0
        policy.q_values[state_index, action_index] = np.float32(prior)
    return policy


def nearest_action_index(raw_action):
    raw = np.clip(
        np.asarray(raw_action, dtype=np.float32).reshape(1, 2),
        -1.0,
        1.0,
    )
    delta = ACTION_VALUES - raw
    cost = np.square(delta[:, 0]) + np.square(delta[:, 1])
    return int(np.argmin(cost))


class TabularQPolicy(object):
    def __init__(self, q_values=None, visit_counts=None):
        if q_values is None:
            q_values = np.zeros(
                (STATE_COUNT, len(ACTION_NAMES)),
                dtype=np.float32,
            )
        values = np.asarray(q_values, dtype=np.float32)
        expected = (STATE_COUNT, len(ACTION_NAMES))
        if values.shape != expected:
            raise ValueError(
                "Q-table shape {} does not match {}".format(
                    values.shape,
                    expected,
                )
            )
        self.q_values = values
        if visit_counts is None:
            visit_counts = np.zeros((STATE_COUNT,), dtype=np.int64)
        counts = np.asarray(visit_counts, dtype=np.int64)
        if counts.shape != (STATE_COUNT,):
            raise ValueError("invalid Q-table visitation count shape")
        self.visit_counts = counts

    def action_index(self, observation, epsilon=0.0, random=None):
        state_index = observation_to_state_index(observation)
        if float(epsilon) > 0.0:
            random = random if random is not None else np.random
            if float(random.rand()) < float(epsilon):
                return int(random.randint(0, len(ACTION_NAMES))), state_index
        row = self.q_values[state_index]
        # np.argmax is deterministic.  Training seeds a tiny conservative
        # prior so unseen TTC states prefer STOP instead of tying at zero.
        return int(np.argmax(row)), state_index

    def predict(self, observation):
        action_index, state_index = self.action_index(observation)
        return ACTION_VALUES[action_index].copy(), {
            "action_index": int(action_index),
            "action_name": ACTION_NAMES[action_index],
            "state_index": int(state_index),
            "state": discretize_observation(observation),
            "q_value": float(self.q_values[state_index, action_index]),
        }

    def update(
        self,
        observation,
        action_index,
        reward,
        next_observation,
        done,
        learning_rate=0.16,
        discount=0.99,
    ):
        state_index = observation_to_state_index(observation)
        next_index = observation_to_state_index(next_observation)
        old = float(self.q_values[state_index, int(action_index)])
        bootstrap = 0.0 if bool(done) else float(
            np.max(self.q_values[next_index])
        )
        target = float(reward) + float(discount) * bootstrap
        updated = old + float(learning_rate) * (target - old)
        self.q_values[state_index, int(action_index)] = np.float32(updated)
        self.visit_counts[state_index] += 1
        return updated - old

    def save(self, path, metadata=None):
        path = os.path.abspath(path)
        directory = os.path.dirname(path)
        if directory and not os.path.isdir(directory):
            os.makedirs(directory)
        np.savez_compressed(
            path,
            q_values=self.q_values,
            visit_counts=self.visit_counts,
            action_values=ACTION_VALUES,
            state_shape=np.asarray(STATE_SHAPE, dtype=np.int32),
            format=np.asarray([Q_TABLE_FORMAT]),
        )
        if metadata is not None:
            metadata_path = os.path.splitext(path)[0] + ".json"
            with open(metadata_path, "w") as handle:
                json.dump(dict(metadata), handle, indent=2)

    @classmethod
    def load(cls, path):
        path = os.path.abspath(path)
        with np.load(path, allow_pickle=False) as checkpoint:
            q_values = checkpoint["q_values"].astype(
                np.float32,
                copy=False,
            )
            if "state_shape" in checkpoint:
                shape = tuple(
                    int(value) for value in checkpoint["state_shape"]
                )
                if shape != STATE_SHAPE:
                    raise ValueError(
                        "checkpoint state shape {} does not match {}".format(
                            shape,
                            STATE_SHAPE,
                        )
                    )
            visit_counts = (
                checkpoint["visit_counts"].astype(np.int64, copy=False)
                if "visit_counts" in checkpoint
                else None
            )
        metadata = {}
        metadata_path = os.path.splitext(path)[0] + ".json"
        if os.path.isfile(metadata_path):
            with open(metadata_path, "r") as handle:
                metadata = json.load(handle)
        return cls(q_values, visit_counts=visit_counts), metadata
