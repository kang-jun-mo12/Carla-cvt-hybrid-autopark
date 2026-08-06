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

from advanced_parking_planners import PLANNER_RL_OGM, normalize_planner_algorithm  # noqa: E402
from hybrid_astar_8ch_bev import CollisionChecker, VehicleConfig  # noqa: E402
from rl_ogm.action_mask import SweptActionShield  # noqa: E402
from rl_ogm.collision import fast_distance_transform  # noqa: E402
from rl_ogm.config import EnvConfig  # noqa: E402
from rl_ogm.contract import StaticOGM, StaticScenario, state_vector  # noqa: E402
from rl_ogm.env import StaticParkingEnv  # noqa: E402
from rl_ogm.expert import add_scenario_expert_samples, route_expert_indices  # noqa: E402
from rl_ogm.kinematics import KinematicState, integrate_action  # noqa: E402
from rl_ogm.global_map import load_full_parking_map  # noqa: E402
from rl_ogm.planner import RLOGMPlanner  # noqa: E402
from rl_ogm.procedural import (  # noqa: E402
    CURRICULUM,
    PARKED_VEHICLE_SPECS,
    PEDESTRIAN_RADIUS_M,
    ProceduralParkingSampler,
)
from rl_ogm.replay import ExpertReplay, PrioritizedReplay  # noqa: E402
from rl_ogm.training import (  # noqa: E402
    CurriculumManager,
    ScenarioPrefetcher,
    TrainingConfig,
)
from rl_ogm.rs_connector import (  # noqa: E402
    ReedsSheppGoalConnector,
    evaluate_terminal_docks,
)


def empty_ogm():
    zeros = np.zeros((200, 200), dtype=np.uint8)
    return StaticOGM.from_layers(zeros)


class ContractTests(unittest.TestCase):
    def test_single_channel_uint8_contract_and_unknown_is_hard_obstacle(self):
        zeros = np.zeros((200, 200), dtype=np.uint8)
        observed = np.ones_like(zeros)
        observed[0:10] = 0
        ogm = StaticOGM.from_layers(zeros, observed_space=observed)
        self.assertEqual(ogm.raster.shape, (1, 200, 200))
        self.assertEqual(ogm.raster.dtype, np.uint8)
        self.assertTrue(np.all(ogm.raster[0, 0:10] == 127))
        self.assertTrue(np.all(ogm.raster[0, 20:] == 0))
        self.assertTrue(np.all(ogm.hard_safety[0:10]))
        self.assertFalse(np.any(ogm.hard_safety[20:]))

    def test_safety_dilation_is_external_to_policy_raster(self):
        physical = np.zeros((200, 200), dtype=np.uint8)
        safety = np.zeros_like(physical)
        physical[100, 100] = 1
        safety[99:102, 99:102] = 1
        ogm = StaticOGM.from_layers(physical, safety_occupancy=safety)
        self.assertEqual(int(np.count_nonzero(ogm.raster)), 1)
        self.assertEqual(int(np.count_nonzero(ogm.physical)), 1)
        self.assertEqual(int(np.count_nonzero(ogm.hard_safety)), 9)

    def test_state_vector_shape_and_relative_goal_sign(self):
        vehicle = VehicleConfig()
        vector = state_vector((0.0, 0.0, 0.0), 0.0, (5.0, -2.0, math.pi / 2), vehicle)
        self.assertEqual(vector.shape, (16,))
        self.assertGreater(vector[5], 0.0)
        self.assertLess(vector[6], 0.0)
        self.assertAlmostEqual(vector[10], 0.0, places=6)
        self.assertAlmostEqual(vector[11], 1.0, places=6)


class DynamicsAndShieldTests(unittest.TestCase):
    def test_vectorized_distance_transform_matches_exact_reference(self):
        from hybrid_astar_8ch_bev import euclidean_distance_transform

        rng = np.random.default_rng(73)
        mask = rng.random((200, 200)) < 0.03
        expected = euclidean_distance_transform(mask, 0.1)
        actual = fast_distance_transform(mask, 0.1)
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=1e-6)

    def test_bicycle_forward_and_reverse_are_opposites(self):
        vehicle = VehicleConfig()
        start = KinematicState(0.0, 0.0, 0.0)
        forward, _ = integrate_action(start, 0.0, 1.0, vehicle, StaticParkingEnv().config.shield)
        reverse, _ = integrate_action(start, 0.0, -1.0, vehicle, StaticParkingEnv().config.shield)
        self.assertAlmostEqual(forward.x, -reverse.x, places=8)
        self.assertAlmostEqual(forward.y, reverse.y, places=8)

    def test_front_wall_reduces_forward_envelope_but_not_reverse(self):
        vehicle = VehicleConfig()
        mask = np.zeros((200, 200), dtype=np.uint8)
        # x is row-reversed: this wall begins about 0.2 m ahead of the front bumper.
        mask[71:73, 65:135] = 1
        checker = CollisionChecker(mask, vehicle)
        start = vehicle.center_to_rear(vehicle.bbox_center_x, vehicle.bbox_center_y, 0.0)
        envelope = SweptActionShield(vehicle).compute(checker, KinematicState(*start))
        centre = len(envelope.steer_normalized) // 2
        self.assertLess(envelope.safe_speed_mps[0, centre], envelope.safe_speed_mps[1, centre])
        self.assertGreater(envelope.safe_speed_mps[1, centre], 0.5)


class ConnectorAndEnvironmentTests(unittest.TestCase):
    def test_route_progress_rewards_a_required_move_away_from_goal(self):
        route = np.asarray(
            (
                (1.0, 0.0, 0.0, 1.0, 0.0),
                (2.0, 0.0, 0.0, 1.0, 0.0),
                (1.0, 1.0, math.pi / 2.0, 1.0, 0.0),
                (0.0, 0.0, math.pi, -1.0, 0.0),
            ),
            dtype=np.float64,
        )
        scenario = StaticScenario(
            "move-away-witness",
            empty_ogm(),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, math.pi),
            metadata={"known_route_states_local": route.tolist()},
        )
        env = StaticParkingEnv()
        env.reset(scenario, defer_observation=True)
        start = KinematicState(1.0, 0.0, 0.0, 0.0, 1)
        away = KinematicState(2.0, 0.0, 0.0, 0.0, 1)
        self.assertLess(env._goal_potential(away), env._goal_potential(start))
        start_route = env._route_projection(start, 0, direction_active=True)
        away_route = env._route_projection(away, 0, direction_active=True)
        self.assertGreater(away_route["potential"], start_route["potential"])

    def test_terminal_dock_contract_accepts_empty_map_and_rejects_fully_blocked_map(self):
        vehicle = VehicleConfig()
        goal = vehicle.center_to_rear(3.0, 0.0, 0.0)
        clear = CollisionChecker(np.zeros((200, 200), dtype=np.uint8), vehicle)
        blocked = CollisionChecker(np.ones((200, 200), dtype=np.uint8), vehicle)
        clear_results = evaluate_terminal_docks(clear, goal)
        blocked_results = evaluate_terminal_docks(blocked, goal)
        self.assertEqual(len(clear_results), len(EnvConfig().terminal_reverse_candidates))
        self.assertTrue(all(item.success for item in clear_results))
        self.assertFalse(any(item.success for item in blocked_results))

    def test_connector_finishes_exact_goal_with_straight_reverse(self):
        vehicle = VehicleConfig()
        checker = CollisionChecker(np.zeros((200, 200), dtype=np.uint8), vehicle)
        goal = vehicle.center_to_rear(3.0, 0.0, 0.0)
        start = vehicle.center_to_rear(0.0, 0.0, 0.0)
        result = ReedsSheppGoalConnector(vehicle, checker).connect(start, goal)
        self.assertTrue(result.success, result.message)
        np.testing.assert_allclose(result.states[-1, :3], goal, atol=1e-6)
        self.assertEqual(int(result.states[-1, 3]), -1)
        self.assertAlmostEqual(float(result.states[-1, 4]), 0.0, places=10)
        self.assertGreaterEqual(result.metadata["terminal_reverse_m"], 1.25)

    def test_procedural_scenarios_are_valid_and_environment_connects(self):
        sampler = ProceduralParkingSampler(seed=11)
        scenario = sampler.sample(1)
        env = StaticParkingEnv()
        observation, _ = env.reset(scenario)
        self.assertEqual(observation["envelope"].shape, (2, 21))
        self.assertEqual(observation["obstacle_distance"].shape, (120,))
        connector = env.try_connector(commit=True)
        if connector.success:
            self.assertGreater(len(env.reference_states), 2)

    def test_training_connector_gate_requires_policy_prefix(self):
        scenario = ProceduralParkingSampler(seed=123).sample(0)
        env = StaticParkingEnv(config=EnvConfig(connector_min_decisions=3))
        env.reset(scenario, defer_observation=True)
        self.assertTrue(env.try_connector(commit=False).success)
        observation = env.observation()
        for expected_step in (1, 2):
            observation, _reward, terminated, truncated, info = env.step(
                np.asarray([0.0, 0.0], dtype=np.float32)
            )
            self.assertEqual(env.steps, expected_step)
            self.assertFalse(terminated)
            self.assertFalse(truncated)
            self.assertFalse(info["success"])
        _observation, _reward, terminated, truncated, info = env.step(
            np.asarray([0.0, 0.0], dtype=np.float32)
        )
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["success"])

    def test_planner_emits_exact_shared_nx5_contract(self):
        class ReversePolicy:
            def act(self, _observation, deterministic=True):
                return np.asarray([0.0, -0.5], dtype=np.float32)

        scenario = ProceduralParkingSampler(seed=9).sample(0)
        result = RLOGMPlanner(ReversePolicy()).plan(scenario)
        self.assertTrue(result.success, result.message)
        self.assertEqual(result.states.ndim, 2)
        self.assertEqual(result.states.shape[1], 5)
        self.assertTrue(result.metadata.get("min_clearance_m", 0.0) >= 0.0)


class FullMapGroundTruthTests(unittest.TestCase):
    def test_curriculum_learns_geometry_before_stationary_pedestrians(self):
        self.assertEqual(CURRICULUM[0].pedestrian_max_count, 0)
        self.assertEqual(CURRICULUM[1].pedestrian_max_count, 0)
        self.assertEqual(CURRICULUM[2].pedestrian_max_count, 0)
        self.assertEqual(CURRICULUM[3].pedestrian_max_count, 0)
        self.assertEqual(CURRICULUM[1].parallel_probability, 0.0)
        self.assertEqual(CURRICULUM[2].parallel_probability, 0.0)
        self.assertEqual(CURRICULUM[3].paper_difficulty, "Normal")
        self.assertGreater(CURRICULUM[3].parallel_probability, 0.0)
        self.assertGreater(CURRICULUM[4].pedestrian_max_count, 0)
        self.assertEqual(CURRICULUM[-1].paper_difficulty, "Extreme")
        self.assertEqual(
            CURRICULUM[-1].parallel_omnidirectional_probability,
            0.45,
        )
        for stage_index in range(4):
            scenario = ProceduralParkingSampler(
                seed=9100 + stage_index
            ).sample(stage_index)
            self.assertEqual(scenario.metadata["pedestrian_count"], 0)

    def test_loader_uses_complete_town05_cvt_slot_ground_truth(self):
        parking_map = load_full_parking_map()
        self.assertIn("Town05", parking_map.carla_map)
        self.assertEqual(len(parking_map.slots), 60)
        self.assertEqual(len(parking_map.rows), 6)
        self.assertEqual(len(parking_map.source_sha256), 64)
        self.assertTrue(all(abs(slot.length_m - 5.0) < 1e-7 for slot in parking_map.slots))
        self.assertTrue(all(abs(slot.width_m - 2.55) < 1e-7 for slot in parking_map.slots))

    def test_full_map_sampling_is_deterministic_diverse_and_uses_carla_specs(self):
        first = ProceduralParkingSampler(seed=20260730)
        second = ProceduralParkingSampler(seed=20260730)
        scenario_a = first.sample(len(CURRICULUM) - 1)
        scenario_b = second.sample(len(CURRICULUM) - 1)
        self.assertEqual(scenario_a.scenario_id, scenario_b.scenario_id)
        self.assertEqual(scenario_a.ogm.content_hash, scenario_b.ogm.content_hash)
        metadata = scenario_a.metadata
        self.assertEqual(metadata["source"], "cvt_full_map_gt")
        self.assertEqual(metadata["gt_slot_count"], 60)
        self.assertEqual(metadata["slot_length_m"], 5.0)
        self.assertEqual(metadata["slot_width_m"], 2.55)
        self.assertGreaterEqual(metadata["pedestrian_count"], 1)
        self.assertLessEqual(metadata["pedestrian_count"], 6)
        self.assertAlmostEqual(metadata["pedestrian_radius_m"], PEDESTRIAN_RADIUS_M)
        occupied = {item["slot_id"] for item in metadata["parked_vehicles"]}
        self.assertNotIn(metadata["target_slot_id"], occupied)
        expected_specs = {
            (spec.blueprint, spec.length_m, spec.width_m) for spec in PARKED_VEHICLE_SPECS
        }
        actual_specs = {
            (item["blueprint"], item["length_m"], item["width_m"])
            for item in metadata["parked_vehicles"]
        }
        self.assertTrue(actual_specs.issubset(expected_specs))

        targets = {metadata["target_slot_id"]}
        rows = {metadata["target_row"]}
        yaws = {round(metadata["ego_start_world_pose"][2], 2)}
        for stage in range(len(CURRICULUM)):
            for _ in range(3):
                sampled = first.sample(stage)
                targets.add(sampled.metadata["target_slot_id"])
                rows.add(sampled.metadata["target_row"])
                yaws.add(round(sampled.metadata["ego_start_world_pose"][2], 2))
        self.assertGreaterEqual(len(targets), 8)
        self.assertGreaterEqual(len(rows), 4)
        self.assertGreaterEqual(len(yaws), 10)

    def test_every_curriculum_stage_enforces_exact_terminal_dock_feasibility(self):
        vehicle = VehicleConfig()
        config = EnvConfig()
        sampler = ProceduralParkingSampler(
            vehicle=vehicle,
            env_config=config,
            seed=20260731,
        )
        for stage in range(len(CURRICULUM)):
            for _ in range(3):
                scenario = sampler.sample(stage)
                checker = CollisionChecker(scenario.ogm.hard_safety, vehicle)
                docks = evaluate_terminal_docks(
                    checker,
                    scenario.goal_rear_pose,
                    config,
                )
                self.assertTrue(any(item.success for item in docks))
                self.assertTrue(scenario.metadata["terminal_dock_feasible"])
                self.assertEqual(
                    scenario.metadata["terminal_dock_contract"],
                    "exact_hard_safety_straight_reverse_v1",
                )

    def test_route_certified_hard_sample_has_a_complete_kinematic_witness(self):
        scenario = ProceduralParkingSampler(seed=88419).sample(
            len(CURRICULUM) - 1,
            ensure_route=True,
            direct_connector_required=False,
            parking_type="perpendicular",
            start_pose_mode="standard",
        )
        metadata = scenario.metadata
        self.assertTrue(metadata["known_route_certified"])
        self.assertEqual(
            metadata["known_route_contract"],
            "exact_kinematic_start_to_terminal_dock_v1",
        )
        self.assertIn(
            metadata["known_route_kind"],
            (
                "constructive_reverse_rollout_all_obstacles_v2",
                "constructive_pedestrian_induced_detour_v3",
            ),
        )
        self.assertEqual(
            metadata["static_obstacle_order"],
            "vehicles_and_pedestrians_before_outward_rollout",
        )
        self.assertEqual(
            metadata["witness_obstacle_contract"],
            "all_static_obstacles_present_during_generation",
        )
        self.assertFalse(metadata["initial_direct_connector"])
        self.assertGreater(metadata["known_route_length_m"], 0.0)
        self.assertGreaterEqual(metadata["known_route_min_clearance_m"], 0.0)

    def test_pedestrian_route_blocker_forces_a_certified_detour(self):
        scenario = ProceduralParkingSampler(seed=50000).sample(
            len(CURRICULUM) - 1,
            ensure_route=True,
            direct_connector_required=False,
            parking_type="perpendicular",
            start_pose_mode="standard",
        )
        metadata = scenario.metadata
        self.assertTrue(metadata["pedestrian_route_blocker_required"])
        self.assertTrue(metadata["pedestrian_route_blocker_placed"])
        self.assertTrue(metadata["counterfactual_without_pedestrians_rs_success"])
        self.assertTrue(metadata["pedestrian_induced_detour_certified"])
        self.assertFalse(metadata["initial_direct_connector"])
        self.assertGreaterEqual(metadata["actual_start_goal_yaw_change_deg"], 70.0)
        self.assertGreater(
            len(metadata["counterfactual_without_pedestrians_rs_states_local"]),
            1,
        )
        self.assertTrue(
            any(
                item.get("placement_mode") == "nominal_route_edge_blocker"
                for item in metadata["pedestrians"]
            )
        )

    def test_paper_parallel_extreme_is_feasible_without_hybrid_astar_gate(self):
        vehicle = VehicleConfig()
        scenario = ProceduralParkingSampler(seed=6204).sample(
            len(CURRICULUM) - 1,
            ensure_route=True,
            direct_connector_required=False,
            parking_type="parallel",
            start_pose_mode="standard",
        )
        metadata = scenario.metadata
        self.assertEqual(metadata["parking_type"], "parallel")
        self.assertEqual(metadata["paper_difficulty"], "Extreme")
        self.assertFalse(metadata["hybrid_astar_generation_gate"])
        self.assertFalse(metadata["initial_direct_connector"])
        self.assertTrue(metadata["known_route_certified"])
        self.assertEqual(
            metadata["known_route_contract"],
            "exact_kinematic_start_to_goal_v1",
        )
        raw_min, raw_max = metadata["paper_physical_gap_range_m"]
        equivalent_gap = metadata["paper_equivalent_physical_gap_m"]
        self.assertGreaterEqual(equivalent_gap, raw_min)
        self.assertLessEqual(equivalent_gap, raw_max)
        self.assertGreater(metadata["deployment_gap_envelope_added_m"], 0.0)
        roles = {
            item.get("placement_role")
            for item in metadata["parked_vehicles"]
        }
        self.assertTrue({"gap_front", "gap_back"}.issubset(roles))
        self.assertGreaterEqual(metadata["known_route_gear_switches"], 2)
        route = np.asarray(metadata["known_route_states_local"], dtype=np.float64)
        checker = CollisionChecker(scenario.ogm.hard_safety, vehicle)
        clear, clearance = checker.check_poses(
            route[:, 0],
            route[:, 1],
            route[:, 2],
        )
        self.assertTrue(clear)
        self.assertGreaterEqual(clearance, 0.0)

    def test_omnidirectional_start_independently_covers_position_and_yaw(self):
        vehicle = VehicleConfig()
        scenario = ProceduralParkingSampler(seed=7701).sample(
            2,
            ensure_route=True,
            parking_type="perpendicular",
            start_pose_mode="omnidirectional",
            start_position_sector=7,
            start_yaw_sector=9,
        )
        metadata = scenario.metadata
        self.assertEqual(metadata["scenario_family"], "perpendicular_omnidirectional")
        self.assertEqual(
            metadata["start_pose_distribution"],
            "12x12_position_bearing_and_yaw",
        )
        self.assertEqual(metadata["start_position_sector"], 7)
        self.assertEqual(metadata["requested_start_pose"]["position_sector"], 7)
        self.assertEqual(metadata["requested_start_pose"]["yaw_sector"], 9)
        yaw_sector_error = min(
            (metadata["start_yaw_sector"] - 9) % 12,
            (9 - metadata["start_yaw_sector"]) % 12,
        )
        self.assertLessEqual(yaw_sector_error, 1)
        self.assertGreater(abs(metadata["start_relative_yaw_deg"]), 60.0)
        self.assertGreaterEqual(metadata["known_route_gear_switches"], 1)
        self.assertFalse(metadata["hybrid_astar_generation_gate"])
        route = np.asarray(metadata["known_route_states_local"], dtype=np.float64)
        checker = CollisionChecker(scenario.ogm.hard_safety, vehicle)
        clear, clearance = checker.check_poses(
            route[:, 0],
            route[:, 1],
            route[:, 2],
        )
        self.assertTrue(clear)
        self.assertGreaterEqual(clearance, 0.0)


class ReplayAndRegistryTests(unittest.TestCase):
    def test_expert_route_keeps_cusps_and_builds_supervised_actions(self):
        route = np.asarray(
            (
                (0.0, 0.0, 0.0, 1.0, 0.0),
                (0.2, 0.0, 0.0, 1.0, 0.1),
                (0.4, 0.0, 0.0, 1.0, 0.2),
                (0.2, 0.0, 0.0, -1.0, -0.1),
                (0.0, 0.0, 0.0, -1.0, -0.2),
            ),
            dtype=np.float64,
        )
        indices = route_expert_indices(route, 5)
        self.assertIn(1, indices)
        self.assertIn(2, indices)
        scenario = StaticScenario(
            "expert-cusp",
            empty_ogm(),
            (0.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            metadata={"known_route_states_local": route.tolist()},
        )
        replay = ExpertReplay(16, 16, (2, 21), obstacle_dim=120, seed=4)
        added = add_scenario_expert_samples(
            replay,
            scenario,
            EnvConfig(),
            max_samples=5,
        )
        self.assertGreaterEqual(added, 4)
        self.assertTrue(np.any(replay.action[:added, 1] > 0.0))
        self.assertTrue(np.any(replay.action[:added, 1] < 0.0))
        self.assertLess(float(replay.vector[:added, 15].max()), 0.05)
        batch = replay.sample(added)
        self.assertEqual(batch["raster"].shape[1:], (1, 200, 200))

    def test_resume_can_start_from_the_requested_curriculum_stage(self):
        curriculum = CurriculumManager(TrainingConfig(curriculum_start_stage=3))
        self.assertEqual(curriculum.stage, 3)

    def test_small_window_rounds_97_percent_up_and_requires_all_omni_sectors(self):
        curriculum = CurriculumManager(
            TrainingConfig(curriculum_start_stage=2, curriculum_window=12)
        )
        for _ in range(12):
            self.assertFalse(
                curriculum.record(True, "perpendicular_standard")
            )
        for sector in range(12):
            self.assertFalse(
                curriculum.record(
                    sector != 0,
                    "perpendicular_omnidirectional",
                    position_sector=sector,
                    yaw_sector=sector,
                )
            )
        status = curriculum.mastery_status
        self.assertEqual(curriculum.stage, 2)
        self.assertEqual(
            status["groups"]["perpendicular_omnidirectional"][
                "position_sector_coverage"
            ],
            12,
        )
        self.assertEqual(
            status["groups"]["perpendicular_omnidirectional"][
                "yaw_sector_coverage"
            ],
            12,
        )
        self.assertFalse(status["mastered"])
        self.assertTrue(
            curriculum.record(
                True,
                "perpendicular_omnidirectional",
                position_sector=0,
                yaw_sector=0,
            )
        )
        self.assertEqual(curriculum.stage, 3)

    def test_intermediate_stage_advances_at_configured_97_percent(self):
        curriculum = CurriculumManager(
            TrainingConfig(
                curriculum_start_stage=1,
                curriculum_window=100,
                curriculum_success_threshold=0.97,
            )
        )
        for index in range(99):
            self.assertFalse(
                curriculum.record(index >= 3, "perpendicular_standard")
            )
        status = curriculum.mastery_status
        self.assertEqual(status["required_successes"], 97)
        self.assertEqual(
            status["groups"]["perpendicular_standard"]["successes"],
            96,
        )
        self.assertTrue(curriculum.record(True, "perpendicular_standard"))
        self.assertEqual(curriculum.stage, 2)

    def test_final_stage_stays_active_until_every_group_is_100_percent(self):
        curriculum = CurriculumManager(
            TrainingConfig(
                curriculum_start_stage=len(CURRICULUM) - 1,
                curriculum_window=12,
            )
        )
        for group in curriculum.required_groups:
            for sector in range(12):
                curriculum.record(
                    True,
                    group,
                    position_sector=sector,
                    yaw_sector=sector,
                )
        self.assertTrue(curriculum.mastered)
        self.assertTrue(curriculum.final_mastered)

    def test_prefetcher_replaces_one_exhausted_certified_seed(self):
        class ReadyFuture:
            def __init__(self, result=None, error=None):
                self._result = result
                self._error = error

            def done(self):
                return True

            def result(self):
                if self._error is not None:
                    raise self._error
                return self._result

        expected = object()
        prefetcher = ScenarioPrefetcher(
            TrainingConfig(scenario_workers=0, scenario_prefetch=0),
            EnvConfig(),
        )
        prefetcher.executor = object()
        prefetcher.stage = 0
        prefetcher.pending.extend(
            (
                (
                    0,
                    False,
                    ReadyFuture(
                        error=RuntimeError(
                            "failed to sample a route-certified Town05 GT scenario "
                            "after 1024 attempts"
                        )
                    ),
                ),
                (0, False, ReadyFuture(result=expected)),
            )
        )
        prefetcher._fill = lambda _stage: None
        try:
            self.assertIs(prefetcher.get(0, None), expected)
            self.assertEqual(prefetcher.failed_scenarios, 1)
        finally:
            prefetcher.executor = None

    def test_replay_deduplicates_static_rasters_and_samples_priorities(self):
        replay = PrioritizedReplay(8, 16, (2, 21), obstacle_dim=120, seed=3)
        observation = {
            "raster": np.zeros((1, 200, 200), dtype=np.uint8),
            "vector": np.zeros(16, dtype=np.float32),
            "envelope": np.ones((2, 21), dtype=np.float32),
            "obstacle_distance": np.ones(120, dtype=np.float32),
        }
        for index in range(8):
            replay.add(observation, [0.0, 0.5], index, observation, False, 0.99)
        self.assertEqual(replay.storage_stats["unique_rasters"], 1)
        batch = replay.sample(4, beta=0.4)
        self.assertEqual(batch["raster"].shape, (4, 1, 200, 200))
        replay.update_priorities(batch["indices"], np.arange(1, 5))

    def test_rl_ogm_is_a_selectable_but_worker_owned_planner(self):
        self.assertEqual(normalize_planner_algorithm("4"), PLANNER_RL_OGM)
        self.assertEqual(normalize_planner_algorithm("rl-ogm"), PLANNER_RL_OGM)


class TorchModelTests(unittest.TestCase):
    def test_actor_and_critics_have_expected_shapes(self):
        try:
            import torch
            from rl_ogm.model import SquashedGaussianActor, TwinQCritic
        except ImportError:
            self.skipTest("PyTorch is not installed")
        observation = {
            "raster": torch.zeros((1, 1, 200, 200), dtype=torch.uint8),
            "vector": torch.zeros((1, 16)),
            "envelope": torch.ones((1, 2, 21)),
            "obstacle_distance": torch.ones((1, 120)),
        }
        actor = SquashedGaussianActor(1, 16, 21, latent_dim=64)
        critic = TwinQCritic(1, 16, 21, latent_dim=64)
        spatial_tokens = actor.encoder.encode_raster(observation["raster"])
        self.assertEqual(tuple(spatial_tokens.shape), (1, 1, 128))
        conditioned = actor.encoder.conditioned_tokens(
            spatial_tokens,
            observation["vector"],
            observation["envelope"],
            observation["obstacle_distance"],
        )
        self.assertEqual(tuple(conditioned.shape), (1, 4, 128))
        self.assertEqual(len(actor.encoder.transformer), 1)
        self.assertEqual(actor.encoder.transformer[0].attention.heads, 8)
        action, log_probability, _ = actor.sample(observation)
        q1, q2 = critic(observation, action)
        self.assertEqual(tuple(action.shape), (1, 2))
        self.assertEqual(tuple(log_probability.shape), (1, 1))
        self.assertEqual(tuple(q1.shape), (1, 1))
        self.assertEqual(tuple(q2.shape), (1, 1))

    def test_critic_cached_feature_matches_direct_q_values(self):
        try:
            import torch
            from rl_ogm.model import TwinQCritic
        except ImportError:
            self.skipTest("PyTorch is not installed")
        torch.manual_seed(11)
        critic = TwinQCritic(1, 16, 21, latent_dim=64).eval()
        observation = {
            "raster": torch.randint(0, 2, (1, 1, 200, 200), dtype=torch.uint8) * 255,
            "vector": torch.randn((1, 16)),
            "envelope": torch.rand((1, 2, 21)),
            "obstacle_distance": torch.rand((1, 120)),
        }
        action = torch.rand((1, 2)).mul(2.0).sub(1.0)
        with torch.inference_mode():
            q1, q2, feature = critic(
                observation, action, return_encoded=True
            )
            cached_q1, cached_q2 = critic(
                None, action, encoded=feature
            )
        torch.testing.assert_close(q1, cached_q1, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(q2, cached_q2, atol=1e-6, rtol=1e-6)

    def test_cached_spatial_tokens_match_direct_transformer_actor(self):
        try:
            import torch
            from rl_ogm.model import SquashedGaussianActor
        except ImportError:
            self.skipTest("PyTorch is not installed")
        torch.manual_seed(7)
        actor = SquashedGaussianActor(1, 16, 21, latent_dim=64).eval()
        observation = {
            "raster": torch.randint(0, 2, (1, 1, 200, 200), dtype=torch.uint8) * 255,
            "vector": torch.randn((1, 16)),
            "envelope": torch.rand((1, 2, 21)),
            "obstacle_distance": torch.rand((1, 120)),
        }
        with torch.inference_mode():
            direct = actor.distribution(observation)
            tokens = actor.encoder.encode_raster(observation["raster"])
            cached = actor.distribution_from_raster_feature(
                tokens,
                observation["vector"],
                observation["envelope"],
                observation["obstacle_distance"],
            )
        torch.testing.assert_close(direct[0], cached[0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(direct[1], cached[1], atol=1e-6, rtol=1e-6)

    def test_sac_policy_delay_updates_actor_every_second_critic_step(self):
        try:
            import torch
            from rl_ogm.config import SACConfig, ShieldConfig
            from rl_ogm.sac import SACAgent
        except ImportError:
            self.skipTest("PyTorch is not installed")
        config = SACConfig(
            latent_dim=64,
            transformer_dim=32,
            transformer_layers=1,
            transformer_heads=4,
            transformer_token_grid=1,
            batch_size=1,
            policy_delay=2,
            amp=False,
            compile_model=False,
        )
        agent = SACAgent(config, ShieldConfig(), device="cpu")
        rng = np.random.default_rng(19)
        raster = rng.integers(0, 2, size=(1, 1, 200, 200), dtype=np.uint8) * 255
        batch = {
            "indices": np.asarray([0], dtype=np.int64),
            "weights": np.ones((1, 1), dtype=np.float32),
            "raster": raster,
            "vector": rng.normal(size=(1, 16)).astype(np.float32),
            "envelope": rng.random((1, 2, 21), dtype=np.float32),
            "obstacle_distance": rng.random((1, 120), dtype=np.float32),
            "action": rng.uniform(-1.0, 1.0, size=(1, 2)).astype(np.float32),
            "reward": np.zeros((1, 1), dtype=np.float32),
            "discount": np.full((1, 1), 0.99 ** 3, dtype=np.float32),
            "done": np.zeros((1, 1), dtype=np.float32),
            "next_raster": raster.copy(),
            "next_vector": rng.normal(size=(1, 16)).astype(np.float32),
            "next_envelope": rng.random((1, 2, 21), dtype=np.float32),
            "next_obstacle_distance": rng.random((1, 120), dtype=np.float32),
        }
        expert_batch = {
            "raster": raster.copy(),
            "vector": batch["vector"].copy(),
            "envelope": batch["envelope"].copy(),
            "obstacle_distance": batch["obstacle_distance"].copy(),
            "action": np.asarray([[0.75, -1.0]], dtype=np.float32),
        }
        first = agent.update(
            batch,
            expert_batch=expert_batch,
            expert_bc_weight=2.0,
            collect_metrics=True,
        )
        second = agent.update(batch, collect_metrics=True)
        third = agent.update(batch, collect_metrics=True)
        self.assertTrue(first["actor_updated"])
        self.assertGreater(first["expert_bc_loss"], 0.0)
        self.assertEqual(first["expert_bc_weight"], 2.0)
        self.assertFalse(second["actor_updated"])
        self.assertTrue(third["actor_updated"])

    def test_planning_pretrain_initializes_actor_and_twin_critic_encoders(self):
        try:
            import torch
            from rl_ogm.config import SACConfig, ShieldConfig
            from rl_ogm.pretraining import encoder_config
            from rl_ogm.sac import SACAgent
        except ImportError:
            self.skipTest("PyTorch is not installed")
        config = SACConfig(
            latent_dim=64,
            transformer_dim=32,
            transformer_layers=1,
            transformer_heads=4,
            transformer_token_grid=1,
            compile_model=False,
            amp=False,
        )
        shield = ShieldConfig()
        source = SACAgent(config, shield, device="cpu")
        with torch.no_grad():
            for parameter in source.actor.encoder.parameters():
                parameter.fill_(0.0125)
        checkpoint = {
            "format": "rl-ogm-encoder-pretrain-v1",
            "encoder_config": encoder_config(config, shield),
            "encoder": source.actor.encoder.state_dict(),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "encoder.pt")
            torch.save(checkpoint, path)
            loaded = SACAgent(
                config,
                shield,
                device="cpu",
                pretrained_encoder_path=path,
            )
        actor_parameter = next(loaded.actor.encoder.parameters())
        critic_parameter = next(loaded.critic.encoder.parameters())
        target_parameter = next(loaded.target_critic.encoder.parameters())
        torch.testing.assert_close(actor_parameter, critic_parameter)
        torch.testing.assert_close(actor_parameter, target_parameter)
        self.assertEqual(len(loaded.actor_optimizer.param_groups), 2)
        self.assertAlmostEqual(
            loaded.actor_optimizer.param_groups[0]["lr"],
            config.actor_lr * config.encoder_lr_scale,
        )
        self.assertEqual(len(loaded.pretrained_encoder_sha256), 64)


if __name__ == "__main__":
    unittest.main()
