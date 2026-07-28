import math
import os
import sys

import numpy as np


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from dynamic_obstacle_avoidance import (  # noqa: E402
    OBSERVATION_SIZE,
    DynamicAvoidanceController,
    DynamicObstacleTracker,
    analyze_dynamic_risk,
    build_policy_observation,
    correct_semantic_tags_for_actor_ids,
    rasterize_predicted_occupancy,
)


def _object_cloud(center, object_id=17, tag=10, count=20):
    rng = np.random.RandomState(object_id)
    points = rng.normal(0.0, 0.05, size=(count, 3)).astype(np.float32)
    points[:, 0] += float(center[0])
    points[:, 1] += float(center[1])
    points[:, 2] += 0.8
    return (
        points,
        np.full((count,), int(tag), dtype=np.int32),
        np.full((count,), int(object_id), dtype=np.int64),
    )


def test_actor_ids_correct_unreliable_semantic_tags_before_tracking():
    tags, summary = correct_semantic_tags_for_actor_ids(
        np.asarray([0, 1, 10, 3], dtype=np.int32),
        np.asarray([41, 42, 43, 44], dtype=np.int64),
        vehicle_actor_ids={44},
        pedestrian_actor_ids={41, 42},
    )
    assert tags.tolist() == [4, 4, 10, 10]
    assert summary == {"vehicle": 1, "pedestrian": 2}


def test_stationary_world_object_does_not_inherit_ego_velocity():
    tracker = DynamicObstacleTracker(max_age_s=0.5)
    points, tags, ids = _object_cloud((8.0, 1.0))
    tracker.update(points, tags, ids, (0.0, 0.0, 0.0), timestamp=0.0, frame=1)

    # The ego moved 1 m toward the same stationary world object.
    points_next, tags, ids = _object_cloud((7.0, 1.0))
    state = tracker.update(points_next, tags, ids, (1.0, 0.0, 0.0), timestamp=0.1, frame=2)
    assert len(state["tracks"]) == 1
    assert abs(state["tracks"][0]["vx"]) < 0.15
    assert abs(state["tracks"][0]["vy"]) < 0.15


def test_tracker_estimates_world_motion_and_expires_track():
    tracker = DynamicObstacleTracker(max_age_s=0.25)
    points, tags, ids = _object_cloud((4.0, -1.0), object_id=33, tag=4)
    tracker.update(points, tags, ids, (0.0, 0.0, 0.0), timestamp=1.0, frame=1)
    points, tags, ids = _object_cloud((4.2, -1.0), object_id=33, tag=4)
    state = tracker.update(points, tags, ids, (0.0, 0.0, 0.0), timestamp=1.1, frame=2)
    assert state["tracks"][0]["class_name"] == "pedestrian"
    assert state["tracks"][0]["vx"] > 0.5

    empty = np.empty((0,), dtype=np.int32)
    state = tracker.update(
        np.empty((0, 3), dtype=np.float32), empty, empty, (0.0, 0.0, 0.0), timestamp=1.5, frame=3
    )
    assert state["tracks"] == []


def test_pedestrian_only_tracker_excludes_every_vehicle_track():
    tracker = DynamicObstacleTracker(
        max_age_s=0.5,
        allowed_classes=("pedestrian",),
    )
    pedestrian = _object_cloud((4.0, 0.5), object_id=51, tag=4)
    vehicle = _object_cloud((3.0, -0.5), object_id=52, tag=10)
    state = tracker.update(
        np.concatenate((pedestrian[0], vehicle[0]), axis=0),
        np.concatenate((pedestrian[1], vehicle[1]), axis=0),
        np.concatenate((pedestrian[2], vehicle[2]), axis=0),
        (0.0, 0.0, 0.0),
        timestamp=1.0,
        frame=1,
    )
    assert len(state["tracks"]) == 1
    assert state["tracks"][0]["object_id"] == 51
    assert state["tracks"][0]["class_name"] == "pedestrian"


def test_low_ttc_is_telemetry_only_when_qlearning_selects_normal():
    track = {
        "object_id": 9,
        "class_name": "vehicle",
        "class_id": 1,
        "x": 4.5,
        "y": 0.0,
        "vx": 0.0,
        "vy": 0.0,
        "length": 3.8,
        "width": 1.8,
        "yaw": 0.0,
    }
    risk = analyze_dynamic_risk([track], speed_mps=2.0, reverse=False)
    assert risk["min_ttc_s"] <= 1.15

    controller = DynamicAvoidanceController()
    command = {
        "throttle": 0.4,
        "brake": 0.0,
        "steer": 0.1,
        "reverse": False,
        "planned_speed_kmh": 6.0,
        "status": "AUTO",
    }
    adjusted, info = controller.apply(
        command,
        {"tracks": [track]},
        speed_kmh=7.2,
        policy_action=np.asarray([1.0, 0.0], dtype=np.float32),
    )
    assert adjusted["throttle"] == command["throttle"]
    assert adjusted["brake"] == command["brake"]
    assert adjusted["steer"] == command["steer"]
    assert info["min_ttc_s"] <= 1.15
    assert not info["q_stop_gate"]


def test_reverse_risk_uses_rear_travel_direction():
    rear_track = {
        "object_id": 5,
        "class_name": "pedestrian",
        "class_id": 0,
        "x": -3.0,
        "y": 0.0,
        "vx": 0.0,
        "vy": 0.0,
        "length": 0.8,
        "width": 0.7,
        "yaw": 0.0,
    }
    reverse_risk = analyze_dynamic_risk([rear_track], speed_mps=1.0, reverse=True)
    forward_risk = analyze_dynamic_risk([rear_track], speed_mps=1.0, reverse=False)
    assert math.isfinite(reverse_risk["min_ttc_s"])
    assert not math.isfinite(forward_risk["min_ttc_s"])


def test_qlearning_normal_is_neutral_when_path_is_clear():
    controller = DynamicAvoidanceController()
    command = {
        "throttle": 0.4,
        "brake": 0.0,
        "steer": 0.12,
        "reverse": False,
        "planned_speed_kmh": 6.0,
        "status": "AUTO",
    }
    adjusted, info = controller.apply(
        command,
        {"tracks": []},
        speed_kmh=4.0,
        policy_action=np.asarray([1.0, 0.0], dtype=np.float32),
    )
    assert adjusted["throttle"] == command["throttle"]
    assert adjusted["brake"] == command["brake"]
    assert adjusted["steer"] == command["steer"]
    assert info["speed_scale"] == 1.0
    assert info["steer_residual"] == 0.0


def test_near_pedestrian_does_not_override_qlearning_normal():
    controller = DynamicAvoidanceController()
    pedestrian = {
        "object_id": 71,
        "class_name": "pedestrian",
        "class_id": 0,
        "x": 5.0,
        "y": 1.5,
        "vx": 0.0,
        "vy": 0.0,
        "length": 0.8,
        "width": 0.7,
        "yaw": 0.0,
    }
    command = {
        "throttle": 0.5,
        "brake": 0.0,
        "steer": 0.2,
        "reverse": False,
        "planned_speed_kmh": 5.0,
        "status": "AUTO",
    }
    adjusted, info = controller.apply(
        command,
        {"tracks": [pedestrian]},
        speed_kmh=0.0,
        policy_action=np.asarray([1.0, 0.0], dtype=np.float32),
    )
    assert adjusted["throttle"] == command["throttle"]
    assert adjusted["brake"] == command["brake"]
    assert adjusted["steer"] == command["steer"]
    assert not info["q_stop_gate"]


def test_controller_info_has_q_flags_and_no_safety_shield_fields():
    controller = DynamicAvoidanceController()
    pedestrian = {
        "object_id": 72,
        "class_name": "pedestrian",
        "class_id": 0,
        "x": 5.0,
        "y": 1.5,
        "vx": 0.0,
        "vy": 0.0,
        "length": 0.8,
        "width": 0.7,
        "yaw": 0.0,
    }
    command = {
        "throttle": 0.5,
        "brake": 0.0,
        "steer": 0.2,
        "reverse": False,
        "planned_speed_kmh": 5.0,
        "status": "AUTO",
    }
    adjusted, info = controller.apply(
        command,
        {"tracks": [pedestrian]},
        speed_kmh=7.2,
        policy_action=np.asarray([1.0, 0.0], dtype=np.float32),
    )
    assert adjusted["throttle"] == command["throttle"]
    assert math.isfinite(info["min_ttc_s"])
    assert info["risk_count"] >= 1
    assert not info["q_stop_gate"]
    for removed_key in (
        "emergency_stop",
        "pedestrian_hard_stop",
        "pedestrian_hazard_detected",
        "ttc_hazard_detected",
        "safety_shield_enabled",
        "safety_reason",
        "safety_hazard_reason",
    ):
        assert removed_key not in info


def test_qlearning_stop_gate_is_immediate_for_stationary_proximity():
    controller = DynamicAvoidanceController()
    pedestrian = {
        "object_id": 73,
        "class_name": "pedestrian",
        "class_id": 0,
        "x": 4.0,
        "y": 0.5,
        "vx": 0.0,
        "vy": 0.0,
        "length": 0.8,
        "width": 0.7,
        "yaw": 0.0,
    }
    command = {
        "throttle": 0.5,
        "brake": 0.0,
        "steer": 0.2,
        "reverse": False,
        "planned_speed_kmh": 5.0,
        "status": "AUTO",
    }
    adjusted, info = controller.apply(
        command,
        {"tracks": [pedestrian]},
        speed_kmh=0.0,
        policy_action=np.asarray([-1.0, 0.0], dtype=np.float32),
    )
    assert adjusted["throttle"] == 0.0
    assert adjusted["brake"] == 1.0
    assert info["speed_scale"] == 0.0
    assert info["q_stop_gate"]
    assert "qlearning STOP" in adjusted["status"]


def test_invalid_q_action_fails_closed_without_policy_fallback():
    controller = DynamicAvoidanceController()
    command = {
        "throttle": 0.5,
        "brake": 0.0,
        "steer": 0.2,
        "reverse": False,
        "planned_speed_kmh": 5.0,
        "status": "AUTO",
    }
    adjusted, info = controller.apply(
        command,
        {"tracks": []},
        speed_kmh=2.0,
        policy_action=np.asarray([0.0, 0.5], dtype=np.float32),
    )
    assert adjusted["throttle"] == 0.0
    assert adjusted["brake"] == 1.0
    assert adjusted["steer"] == command["steer"]
    assert info["policy"] == "qlearning"
    assert info["policy_fail_closed"]
    assert "FAIL-CLOSED" in adjusted["status"]


def test_policy_observation_and_predicted_bev_have_fixed_shapes():
    track = {
        "object_id": 2,
        "class_name": "vehicle",
        "class_id": 1,
        "x": 5.0,
        "y": 1.0,
        "vx": -0.5,
        "vy": 0.0,
        "length": 4.2,
        "width": 1.9,
        "yaw": 0.0,
    }
    observation, _ = build_policy_observation(
        {"tracks": [track]}, {"reverse": False, "planned_speed_kmh": 5.0}, 4.0
    )
    assert observation.shape == (OBSERVATION_SIZE,)
    assert np.all(np.isfinite(observation))

    layers = rasterize_predicted_occupancy(
        [track],
        {"x_min": -10.0, "x_max": 10.0, "y_min": -10.0, "y_max": 10.0, "output_h": 200, "output_w": 200},
    )
    assert layers.shape == (4, 200, 200)
    assert layers[0].sum() > 0
    assert not np.array_equal(layers[0], layers[-1])
