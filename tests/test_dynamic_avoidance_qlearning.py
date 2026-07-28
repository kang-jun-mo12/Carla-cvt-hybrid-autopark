import os
import sys
import tempfile

import numpy as np


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from dynamic_avoidance_qlearning import (  # noqa: E402
    ACTION_NAMES,
    ACTION_VALUES,
    STATE_COUNT,
    TabularQPolicy,
    discrete_state_requires_stop,
    discretize_observation,
    initialize_stop_gate_q_prior,
    nearest_action_index,
    observation_to_state_index,
    stop_gate_hazard,
)
from dynamic_obstacle_avoidance import OBSERVATION_SIZE  # noqa: E402


def _observation(
    speed_kmh=0.0,
    reverse=False,
    track_count=0,
    clearance_m=10.0,
    ttc_s=4.0,
    travel_x_m=0.0,
    lateral_y_m=0.0,
    lateral_v_mps=0.0,
):
    obs = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
    obs[0] = float(speed_kmh) / 15.0
    obs[1] = -1.0 if reverse else 1.0
    obs[6] = min(1.0, int(track_count) / 8.0)
    obs[7] = min(1.0, float(clearance_m) / 10.0)
    obs[8] = min(1.0, float(ttc_s) / 4.0)
    obs[9] = float(travel_x_m) / 12.0
    obs[10] = float(lateral_y_m) / 8.0
    obs[12] = float(lateral_v_mps) / 8.0
    return obs


def test_q_state_discretizes_ttc_side_motion_and_direction():
    observation = _observation(
        speed_kmh=4.0,
        reverse=True,
        track_count=1,
        clearance_m=0.5,
        ttc_s=1.0,
        travel_x_m=2.0,
        lateral_y_m=1.0,
        lateral_v_mps=-1.0,
    )
    state = discretize_observation(observation)
    assert state == (0, 1, 3, 2, 2, 1, 0, 1)
    index = observation_to_state_index(observation)
    assert 0 <= index < STATE_COUNT


def test_discrete_actions_are_only_normal_and_stop():
    assert ACTION_NAMES == ("normal", "stop")
    assert np.array_equal(ACTION_VALUES[0], [1.0, 0.0])
    assert np.array_equal(ACTION_VALUES[1], [-1.0, 0.0])
    assert nearest_action_index([-1.0, 0.0]) == ACTION_NAMES.index("stop")


def test_stop_gate_uses_ttc_and_stationary_proximity_corridor():
    ttc_hazard = _observation(
        track_count=1,
        clearance_m=4.0,
        ttc_s=2.5,
        travel_x_m=7.0,
        lateral_y_m=2.0,
    )
    stationary_path_hazard = _observation(
        track_count=1,
        clearance_m=1.5,
        ttc_s=4.0,
        travel_x_m=4.0,
        lateral_y_m=0.5,
    )
    clear_side = _observation(
        track_count=1,
        clearance_m=1.5,
        ttc_s=4.0,
        travel_x_m=4.0,
        lateral_y_m=2.0,
    )
    assert stop_gate_hazard(ttc_hazard)
    assert stop_gate_hazard(stationary_path_hazard)
    assert not stop_gate_hazard(clear_side)
    assert not stop_gate_hazard(_observation(track_count=0, ttc_s=0.5))


def test_q_prior_stops_unvisited_ttc_state_without_stopping_clear_state():
    policy = initialize_stop_gate_q_prior(TabularQPolicy())
    ttc_observation = _observation(
        speed_kmh=4.0,
        track_count=1,
        clearance_m=0.5,
        ttc_s=1.0,
        travel_x_m=2.0,
    )
    clear_observation = _observation(track_count=0, ttc_s=4.0)
    assert policy.predict(ttc_observation)[1]["action_name"] == "stop"
    assert policy.predict(clear_observation)[1]["action_name"] == "normal"
    assert discrete_state_requires_stop(
        discretize_observation(ttc_observation)
    )


def test_classical_q_update_changes_only_selected_state_action():
    policy = TabularQPolicy()
    observation = _observation(track_count=1, ttc_s=2.5, travel_x_m=4.0)
    next_observation = _observation(track_count=0, ttc_s=4.0)
    action_index = ACTION_NAMES.index("stop")
    delta = policy.update(
        observation,
        action_index,
        reward=2.0,
        next_observation=next_observation,
        done=True,
        learning_rate=0.5,
    )
    state_index = observation_to_state_index(observation)
    assert delta == 1.0
    assert policy.q_values[state_index, action_index] == 1.0
    assert np.count_nonzero(policy.q_values) == 1


def test_q_checkpoint_roundtrip_preserves_policy_and_metadata():
    policy = TabularQPolicy()
    observation = _observation(track_count=1, ttc_s=2.5, travel_x_m=4.0)
    state_index = observation_to_state_index(observation)
    selected = ACTION_NAMES.index("stop")
    policy.q_values[state_index, selected] = 7.5
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "best.npz")
        policy.save(path, {"step": 123})
        restored, metadata = TabularQPolicy.load(path)
    action, info = restored.predict(observation)
    assert info["action_name"] == "stop"
    assert np.array_equal(action, ACTION_VALUES[selected])
    assert metadata["step"] == 123
