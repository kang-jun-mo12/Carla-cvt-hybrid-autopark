import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from ppo_parking_core import (  # noqa: E402
    ActionChunkingWrapper,
    ConstrainedParkingCoreEnv,
    EnvironmentConfig,
    PAPER_ACTIONS,
    PAPER_CURRICULUM_STAGES,
    ParkingScenario,
    ReverseCurriculumSampler,
    VehicleGeometry,
    bicycle_step,
    build_observation,
    curriculum_stage,
    load_parkbench_scenario,
    mask_boundary_points,
    rear_pose_from_center,
)
from ppo_parking_inference import (  # noqa: E402
    PPOReferencePathPlanner,
    scenario_from_bev_mask,
)


def empty_scenario(goal=(10.0, 0.0, 0.0)):
    return ParkingScenario(
        scenario_id="empty",
        start_rear_pose=(0.0, 0.0, 0.0),
        goal_center_pose=goal,
        obstacle_points=np.empty((0, 2), dtype=np.float32),
        obstacle_polylines=[],
        bounds_xy=(-20.0, 20.0, -20.0, 20.0),
    )


class PPOParkingCoreTests(unittest.TestCase):
    def test_paper_action_table_is_exact_and_excludes_idle_noop(self):
        self.assertEqual(len(PAPER_ACTIONS), 8)
        pairs = [(row.steering_delta_deg, row.speed_mps) for row in PAPER_ACTIONS]
        self.assertEqual(
            pairs,
            [
                (-8.0, 0.8),
                (0.0, 0.8),
                (8.0, 0.8),
                (-8.0, -0.8),
                (0.0, -0.8),
                (8.0, -0.8),
                (-8.0, 0.0),
                (8.0, 0.0),
            ],
        )
        self.assertNotIn((0.0, 0.0), pairs)

    def test_curriculum_matches_figure_and_appendix(self):
        self.assertEqual(len(PAPER_CURRICULUM_STAGES), 8)
        self.assertEqual(
            [row.rollout_distance_m for row in PAPER_CURRICULUM_STAGES],
            [1.6, 4.8, 6.4, 8.0, 8.0, 9.6, 12.8, None],
        )
        self.assertEqual(
            [row.heading_range_deg for row in PAPER_CURRICULUM_STAGES],
            [18.0, 52.0, 57.0, 90.0, 120.0, 120.0, 180.0, None],
        )
        self.assertEqual(
            [row.max_episode_steps for row in PAPER_CURRICULUM_STAGES],
            [100, 200, 400, 400, 800, 800, 800, 1000],
        )
        self.assertTrue(curriculum_stage(8).use_logged_start)

    def test_bicycle_step_accumulates_steering_increment(self):
        vehicle = VehicleGeometry.paper()
        state = np.asarray([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        next_state = bicycle_step(state, 2, vehicle, time_step_s=0.1)
        self.assertAlmostEqual(next_state[0], 0.08, places=8)
        self.assertAlmostEqual(next_state[1], 0.0, places=8)
        self.assertAlmostEqual(math.degrees(next_state[3]), 8.0, places=8)
        self.assertGreater(next_state[2], 0.0)

    def test_reward_has_time_idle_and_gear_change_terms(self):
        env = ConstrainedParkingCoreEnv(vehicle=VehicleGeometry.paper())
        env.reset(empty_scenario())
        _obs, reward, done, _info = env.step(1)
        self.assertAlmostEqual(reward, -0.01)
        self.assertFalse(done)
        _obs, reward, done, info = env.step(4)
        self.assertAlmostEqual(reward, -0.02)
        self.assertTrue(info["direction_change"])
        self.assertFalse(done)
        _obs, reward, done, info = env.step(6)
        self.assertAlmostEqual(reward, -0.21)
        self.assertTrue(info["idle"])
        self.assertFalse(done)

    def test_action_chunk_stops_at_primitive_terminal(self):
        env = ConstrainedParkingCoreEnv(vehicle=VehicleGeometry.paper())
        env.reset(empty_scenario(), max_episode_steps=2)
        wrapper = ActionChunkingWrapper(env, chunk_length=4)
        _obs, reward, done, info = wrapper.step([1, 1, 1, 1])
        self.assertTrue(done)
        self.assertTrue(info["truncated"])
        self.assertEqual(info["chunk_length_executed"], 2)
        self.assertAlmostEqual(reward, -0.02)

    def test_reference_states_match_existing_follower_contract(self):
        env = ConstrainedParkingCoreEnv(vehicle=VehicleGeometry.paper())
        env.reset(empty_scenario())
        env.step(1)
        env.step(2)
        states = env.reference_states()
        self.assertEqual(states.shape, (3, 5))
        self.assertEqual(int(states[0, 3]), 1)
        self.assertEqual(int(states[1, 3]), 1)
        self.assertAlmostEqual(math.degrees(states[-1, 4]), 8.0)

    def test_attention_observation_has_fixed_shapes_and_ego_frame(self):
        vehicle = VehicleGeometry.paper()
        state = np.asarray([1.0, 2.0, math.pi / 2.0, 0.0])
        observation = build_observation(
            state,
            goal_center_pose=(1.0, 3.0, math.pi / 2.0),
            obstacle_points=np.asarray([[1.0, 4.0], [2.0, 2.0]], dtype=np.float32),
            vehicle=vehicle,
        )
        self.assertEqual(observation["ego"].shape, (4,))
        self.assertEqual(observation["target"].shape, (4,))
        self.assertEqual(observation["obstacles"].shape, (1024, 2))
        self.assertEqual(observation["obstacle_mask"].shape, (1024,))
        self.assertEqual(int(observation["obstacle_mask"].sum()), 2)
        self.assertAlmostEqual(float(observation["target"][0]), 1.0 / 25.0)
        self.assertAlmostEqual(float(observation["target"][1]), 0.0, places=7)

    def test_reverse_curriculum_has_known_feasible_target_outward_route(self):
        vehicle = VehicleGeometry.paper()
        scenario = empty_scenario(goal=(0.0, 0.0, 0.0))
        sampler = ReverseCurriculumSampler(vehicle=vehicle, seed=7)
        pose, info = sampler.sample(scenario, 1)
        center_x = pose[0] + vehicle.rear_axle_to_center_m * math.cos(pose[2])
        center_y = pose[1] + vehicle.rear_axle_to_center_m * math.sin(pose[2])
        self.assertGreaterEqual(math.hypot(center_x, center_y), 1.6 - 0.08)
        self.assertTrue(info["rollout_reached_distance"])

    def test_mask_conversion_returns_only_boundary_cells(self):
        mask = np.ones((3, 3), dtype=np.uint8)
        points = mask_boundary_points(
            mask,
            x_min=-1.5,
            x_max=1.5,
            y_min=-1.5,
            y_max=1.5,
        )
        self.assertEqual(points.shape, (8, 2))
        self.assertFalse(np.any(np.all(np.isclose(points, [0.0, 0.0]), axis=1)))

    def test_parkbench_loader_does_not_depend_on_undefined_public_globals(self):
        payload = {
            "Frames": {
                "0": {
                    "PlanningRequest": {
                        "m_origin": [0.0, 0.0],
                        "m_startPosture": {"m_pose": [0.0, 0.0, 0.0]},
                        "m_targetArea": {
                            "m_targetPosture": {"m_pose": [0.0, 5.0, 0.0]}
                        },
                    },
                    "m_nfmOrigin": [0.0, 0.0],
                    "NfmAggregatedPolygonObjects": [
                        {
                            "nfmPolygonObjectNodes": [
                                {"m_x": -5.0, "m_y": -5.0},
                                {"m_x": -5.0, "m_y": 10.0},
                            ]
                        }
                    ],
                }
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "scenario.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            scenario = load_parkbench_scenario(path)
        self.assertEqual(scenario.scenario_id, "scenario")
        self.assertEqual(scenario.start_rear_pose, (0.0, 0.0, 0.0))
        self.assertEqual(scenario.goal_center_pose, (0.0, 5.0, 0.0))
        self.assertGreater(len(scenario.obstacle_points), 100)

    def test_inference_adapter_emits_plan_result_and_shared_states(self):
        class FixedPolicy(object):
            def __init__(self):
                self.calls = 0

            def predict(self, _observation, deterministic=True):
                self.calls += 1
                return np.asarray([1, 1, 1, 1], dtype=np.int64), None

        vehicle = VehicleGeometry.paper()
        policy = FixedPolicy()
        planner = PPOReferencePathPlanner(policy, vehicle=vehicle)
        result = planner.plan(
            empty_scenario(goal=(1.77, 0.0, 0.0)),
            max_primitive_steps=20,
        )
        self.assertTrue(result.success, result.message)
        self.assertEqual(result.states.shape, (3, 5))
        self.assertEqual(policy.calls, 1)
        self.assertEqual(result.validation["primitive_steps"], 2)
        self.assertEqual(result.validation["chunk_length"], 4)

    def test_inference_adapter_returns_diagnostic_failure_for_bad_policy(self):
        planner = PPOReferencePathPlanner(lambda _observation: [8, 0, 0, 0])
        result = planner.plan(empty_scenario(), max_primitive_steps=4)
        self.assertFalse(result.success)
        self.assertIn("indices must be in [0, 7]", result.message)
        self.assertEqual(result.states.shape, (1, 5))

    def test_live_bev_scenario_adapter_uses_metric_mask_frame(self):
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[0, 0] = 1
        scenario = scenario_from_bev_mask(
            mask,
            goal_center_pose=(2.0, -1.0, 0.25),
            start_rear_pose=(-1.0, 0.5, 0.0),
            vehicle=VehicleGeometry.paper(),
            x_min=-2.0,
            x_max=2.0,
            y_min=-2.0,
            y_max=2.0,
            clear_goal_footprint=False,
        )
        self.assertEqual(scenario.start_rear_pose, (-1.0, 0.5, 0.0))
        self.assertEqual(scenario.goal_center_pose, (2.0, -1.0, 0.25))
        self.assertEqual(scenario.bounds_xy, (-2.0, 2.0, -2.0, 2.0))
        np.testing.assert_allclose(scenario.obstacle_points[0], [1.5, -1.5])


if __name__ == "__main__":
    unittest.main()
