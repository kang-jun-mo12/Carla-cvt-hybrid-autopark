from __future__ import annotations

import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from shapely.geometry import box


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.hope_town05.action_mask import DynamicActionMask, PrecomputedLidarActionMask
from scripts.hope_town05.carla_adapter import (
    optimize_goal_rear_pose,
    semantic_lidar_120,
    semantic_lidar_obstacles_120,
)
from scripts.hope_town05.config import SystemConfig
from scripts.hope_town05.contracts import (
    ActionCommand,
    EpisodeMemory,
    KinematicState,
    ParkingScene,
    PlanResult,
)
from scripts.hope_town05.dynamics import InstantBicycle, RateLimitedBicycle
from scripts.hope_town05.environment import HOPEParkingEnv
from scripts.hope_town05.geometry import (
    PolygonCollisionWorld,
    deployment_success,
    goal_metrics,
    vehicle_polygon,
    world_to_local,
)
from scripts.hope_town05.models import SquashedGaussianActor, TwinQCritic
from scripts.hope_town05.observation import ObservationBuilder
from scripts.hope_town05.planner import HOPEPolicyPlanner
from scripts.hope_town05.paper_rs import PaperReedsSheppConnector
from scripts.hope_town05.replay import FAMILIES, StratifiedPrioritizedReplay
from scripts.hope_town05.sac import ShieldedSAC
from scripts.hope_town05.scenario import HOPEScenarioGenerator
from scripts.hope_town05.procedural import HOPEProceduralScenarioGenerator
from scripts.hope_town05.scheduler import VulnerabilityFamilyScheduler
from scripts.hope_town05.semantic_autoencoder import SemanticBEVAutoencoder
from scripts.hope_town05.bev_dataset import semantic_labels_from_bev
from scripts.hope_town05.shield import (
    conservative_directional_limits,
    differentiable_shield_units,
)
from scripts.hope_town05.timed_rs import TimedReedsSheppConnector
from scripts.hope_town05.train import (
    choose_decision_action,
    is_better_validation,
    load_resume,
    save_checkpoint,
)
from scripts.hope_town05.vehicle import TeslaModel3Spec
from scripts.hope_town05.worker_api import occupancy_runs_to_polygons


def open_scene(start=(0.0, 0.0, 0.0), goal=(4.0, 0.0, 0.0)):
    vehicle = TeslaModel3Spec()
    goal_box = tuple(vehicle_polygon(vehicle, goal).exterior.coords)[:-1]
    slot = tuple(vehicle_polygon(vehicle, goal).buffer(0.12, join_style=2).exterior.coords)[:-1]
    return ParkingScene(
        "unit", "procedural_normal", KinematicState(*start), goal,
        slot, goal_box, (), ((-20, -20), (20, -20), (20, 20), (-20, 20)),
    )


def small_config(batch_size=4, policy_delay=1):
    base = SystemConfig()
    return replace(
        base,
        network=replace(
            base.network, token_dim=32, transformer_heads=4,
            transformer_mlp_dim=32, hidden_dim=32,
        ),
        sac=replace(
            base.sac, batch_size=batch_size, warmup_transitions=0,
            replay_capacity=256, amp=False, policy_delay=policy_delay,
        ),
    )


class UpdateScheduleTests(unittest.TestCase):
    def test_training_uses_paper_episode_target_with_transition_guard(self):
        training = SystemConfig().training
        self.assertEqual(training.maximum_episodes, 100_000)
        self.assertEqual(training.maximum_transitions, 10_000_000)

    def test_replay_capacity_is_separate_for_enhanced_and_reference(self):
        self.assertEqual(SystemConfig().sac.replay_capacity, 131_072)
        self.assertEqual(SystemConfig.reference().sac.replay_capacity, 10_240)
        self.assertEqual(SystemConfig.reference().sac.batch_size, 32)

    def test_reference_runtime_matches_public_hope_contract(self):
        config = SystemConfig.reference()
        self.assertEqual(config.dynamics.decision_dt_s, 0.5)
        self.assertEqual(config.dynamics.integration_dt_s, 0.05)
        self.assertEqual(config.dynamics.forward_speed_mps, 2.5)
        self.assertEqual(config.dynamics.reverse_speed_mps, 2.5)
        self.assertEqual(config.sac.warmup_transitions, 10_240)
        self.assertEqual(config.sac.update_interval_transitions, 10)
        self.assertFalse(config.training.online_validation)
        self.assertEqual(config.training.episode_checkpoint_interval, 2_000)

    def test_default_matches_one_update_per_ten_global_transitions(self):
        from scripts.hope_town05.train import scheduled_update_count

        self.assertEqual(SystemConfig().sac.update_interval_transitions, 10)
        self.assertEqual(scheduled_update_count(9_998, 10_006, 10_000, 10), 0)
        self.assertEqual(scheduled_update_count(10_006, 10_014, 10_000, 10), 1)
        self.assertEqual(scheduled_update_count(10_008, 10_028, 10_000, 10), 2)


def policy_observation(config=None):
    config = config or SystemConfig()
    return ObservationBuilder(config, TeslaModel3Spec()).build(
        open_scene(), KinematicState(0.0, 0.0, 0.0),
        EpisodeMemory(0, 200, 0.0, 4.0, [(0.0, 0.0)]),
        np.ones((2, 21), dtype=np.float32),
    )


def add_replay_transition(
    replay, observation, family="procedural_normal", source="rl",
    raw_valid=True, override=False, executed=(0.0, 0.0), intervention=0.0,
):
    replay.add(
        observation, np.asarray((0.1, 0.9), dtype=np.float32), raw_valid,
        np.asarray(executed, dtype=np.float32), 0.1, observation, False,
        family, source, "unit", override, True, False, intervention,
    )


class DynamicsGeometryTests(unittest.TestCase):
    def setUp(self):
        self.config = SystemConfig()
        self.vehicle = TeslaModel3Spec()
        self.dynamics = RateLimitedBicycle(self.vehicle, self.config.dynamics)

    def test_measured_vehicle_geometry(self):
        self.assertAlmostEqual(self.vehicle.length_m, 4.7917795)
        self.assertAlmostEqual(self.vehicle.width_m, 2.16345)
        self.assertAlmostEqual(self.vehicle.wheelbase_m, 3.004647)
        self.assertAlmostEqual(self.vehicle.rear_axle_to_center_m, 1.41563697)
        self.assertAlmostEqual(self.vehicle.front_track_m, 1.666828)
        self.assertAlmostEqual(self.vehicle.inner_wheel_max_steer_deg, 70.0)
        self.assertAlmostEqual(self.vehicle.planning_steer_utilization, 0.98)
        self.assertGreater(self.vehicle.max_steer_rad, math.radians(50.0))

    def test_rate_limited_dynamics_and_gear_dwell(self):
        state = KinematicState(0, 0, 0, speed_mps=0.5, direction=1)
        rollout = self.dynamics.rollout(state, ActionCommand(0.0, -0.5))
        self.assertEqual(rollout.samples.shape, (21, 10))
        self.assertLess(abs(rollout.final_state.speed_mps), 0.10)
        self.assertGreater(rollout.final_state.x, 0.0)

    def test_goal_contracts_are_distinct(self):
        scene = open_scene(goal=(0.0, 0.0, 0.0), start=(0.0, 0.0, 0.0))
        metrics = goal_metrics(scene, scene.start, self.vehicle)
        self.assertAlmostEqual(metrics.goal_coverage, 1.0, places=6)
        self.assertAlmostEqual(metrics.goal_iou, 1.0, places=6)
        self.assertTrue(deployment_success(metrics, 0.0, self.config.goal))

    def test_reward_uses_previous_best_coverage_before_memory_update(self):
        scene = open_scene(start=(0.3, 0.0, 0.0), goal=(0.0, 0.0, 0.0))
        environment = HOPEParkingEnv(None, self.config, self.vehicle)
        environment.reset(scene=scene)
        previous_best = environment.memory.best_goal_coverage
        result = environment.step(np.asarray((0.0, -1.0), dtype=np.float32))
        self.assertGreater(result.info["goal_coverage"], previous_best)
        self.assertAlmostEqual(
            environment.memory.best_goal_coverage,
            result.info["goal_coverage"],
            places=7,
        )
        expected_coverage_gain = result.info["goal_coverage"] - previous_best
        progress = self.config.reward.distance_weight * (
            0.3 - result.info["position_error_m"]
        ) / 10.0
        time_penalty = -self.config.reward.time_weight * math.tanh(1.0 / 2000.0)
        intervention = -self.config.reward.intervention_weight * result.info["intervention_ratio"]
        self.assertAlmostEqual(
            result.reward,
            progress + expected_coverage_gain + time_penalty + intervention,
            places=6,
        )

    def test_timed_rs_is_actuator_valid(self):
        scene = open_scene(start=(5.0, 5.0, -math.pi / 2.0), goal=(0.0, 0.0, 0.0))
        world = PolygonCollisionWorld(scene, self.vehicle, 0.10)
        result = TimedReedsSheppConnector(
            self.config, self.vehicle, self.dynamics
        ).connect(scene, scene.start, world)
        self.assertIsNotNone(result)
        self.assertLess(np.linalg.norm(result.states[-1, 1:3]), 0.12)
        self.assertTrue(all(
            world.check_rollout(self.dynamics.rollout(
                KinematicState(
                    *result.states[index * 20, 1:4],
                    speed_mps=result.states[index * 20, 4],
                    steering_rad=result.states[index * 20, 5],
                    acceleration_mps2=result.states[index * 20, 6],
                    steering_rate_rad_s=result.states[index * 20, 7],
                    direction=int(result.states[index * 20, 8]),
                    gear_dwell_remaining_s=result.states[index * 20, 9],
                ), command
            )).valid
            for index, command in enumerate(result.commands)
        ))


class ObservationPolicyTests(unittest.TestCase):
    def test_target_vector_matches_distance_bearing_and_relative_yaw_contract(self):
        config, vehicle = SystemConfig(), TeslaModel3Spec()
        scene = open_scene(start=(0.0, 0.0, math.pi / 2.0), goal=(3.0, 4.0, math.pi))
        value = ObservationBuilder(config, vehicle).target_vector(scene, scene.start)
        local_x, local_y = 4.0, -3.0
        bearing = math.atan2(local_y, local_x)
        yaw_error = math.pi / 2.0
        expected = np.asarray((
            5.0 / config.goal.max_distance_normalizer_m,
            math.cos(bearing), math.sin(bearing),
            math.cos(yaw_error), math.sin(yaw_error),
        ), dtype=np.float32)
        np.testing.assert_allclose(value, expected, rtol=0.0, atol=1.0e-6)

    def test_vehicle_state_has_all_nine_normalized_markov_values(self):
        config, vehicle = SystemConfig(), TeslaModel3Spec()
        state = KinematicState(
            0.0, 0.0, 0.0,
            speed_mps=-0.5,
            steering_rad=0.5 * vehicle.max_steer_rad,
            acceleration_mps2=-1.25,
            steering_rate_rad_s=0.5 * math.radians(config.dynamics.max_steering_rate_deg_s),
            direction=-1,
            gear_dwell_remaining_s=0.125,
        )
        memory = EpisodeMemory(50, 200, 0.6, 7.5, [])
        value = ObservationBuilder(config, vehicle).vehicle_vector(state, memory)
        self.assertEqual(value.shape, (9,))
        np.testing.assert_allclose(
            value,
            np.asarray((-0.5, 0.5, -0.5, 0.5, -1.0, 0.5, 0.25, 0.6, 0.5)),
            rtol=0.0,
            atol=1.0e-6,
        )

    def test_observation_and_network_shapes(self):
        config, vehicle = SystemConfig(), TeslaModel3Spec()
        scene = open_scene()
        memory = EpisodeMemory(0, 200, 0.0, 4.0, [(0.0, 0.0)])
        observation = ObservationBuilder(config, vehicle).build(
            scene, scene.start, memory, np.ones((2, 21), dtype=np.float32)
        )
        batch = {key: torch.as_tensor(value[None]) for key, value in observation.as_dict().items()}
        actor, critic = SquashedGaussianActor(config.network), TwinQCritic(config.network)
        action, logp, _ = actor.sample(batch)
        q1, q2 = critic(batch, action)
        self.assertEqual(tuple(action.shape), (1, 2))
        self.assertEqual(tuple(logp.shape), (1, 2))
        self.assertEqual(tuple(q1.shape), (1, 1))
        self.assertEqual(tuple(q2.shape), (1, 1))
        self.assertIsNot(critic.q1.encoder, critic.q2.encoder)
        q1_parameters = {parameter.data_ptr() for parameter in critic.q1.parameters()}
        q2_parameters = {parameter.data_ptr() for parameter in critic.q2.parameters()}
        self.assertTrue(q1_parameters.isdisjoint(q2_parameters))

    def test_differentiable_shield_zero_is_exact_zero(self):
        raw = torch.tensor([[0.25, 0.0]], requires_grad=True)
        mask = torch.ones((1, 2, 21))
        safe, available, blocked = differentiable_shield_units(raw, mask, 0.01)
        self.assertEqual(float(safe[0, 1].detach()), 0.0)
        self.assertTrue(bool(available[0]))
        self.assertFalse(bool(blocked[0]))
        safe.sum().backward()
        self.assertIsNotNone(raw.grad)

    def test_fully_blocked_mask_forces_exact_zero_speed(self):
        raw = torch.tensor([[0.75, 0.9]], requires_grad=True)
        safe, available, blocked = differentiable_shield_units(
            raw, torch.zeros((1, 2, 21)), 0.01
        )
        self.assertEqual(float(safe[0, 1].detach()), 0.0)
        self.assertFalse(bool(available[0]))
        self.assertTrue(bool(blocked[0]))

    def test_action_mask_uses_conservative_adjacent_minimum(self):
        mask = torch.ones((1, 2, 21))
        mask[0, 0, 0] = 0.20
        mask[0, 0, 1] = 0.80
        steering_between_first_bins = torch.tensor([-0.95])
        limits = conservative_directional_limits(steering_between_first_bins, mask)
        self.assertAlmostEqual(float(limits[0, 0]), 0.20, places=6)

    def test_entropy_target_is_two_or_one_by_motion_availability(self):
        config = small_config()
        agent = ShieldedSAC(config, "cpu")
        raw = torch.tensor([[0.0, 0.8], [0.0, 0.8]])
        logp = torch.zeros((2, 2))
        masks = torch.stack((torch.ones((2, 21)), torch.zeros((2, 21))))
        _, effective, target, blocked = agent._shield_policy(raw, logp, masks)
        self.assertEqual(tuple(effective.shape), (2, 1))
        self.assertEqual(float(target[0]), 2.0)
        self.assertEqual(float(target[1]), 1.0)
        self.assertEqual(float(-target[0]), -2.0)
        self.assertEqual(float(-target[1]), -1.0)
        self.assertFalse(bool(blocked[0]))
        self.assertTrue(bool(blocked[1]))

    def test_lidar_bin_contract(self):
        lidar = semantic_lidar_120(np.asarray([[5.0, 0.0, 0.0], [0.0, 2.5, 0.0]]))
        self.assertAlmostEqual(float(lidar[0]), 0.5, places=5)
        self.assertAlmostEqual(float(lidar[30]), 0.25, places=5)

    def test_semantic_lidar_filters_ground_ego_and_height(self):
        points = np.asarray([
            [2.0, 0.0, 0.0],   # road tag: excluded
            [1.0, 0.0, 0.0],   # ego vehicle: excluded
            [5.0, 0.0, 0.0],   # valid static vehicle
            [1.5, 0.0, 3.0],   # above z contract
            [0.5, 0.0, 0.0],   # dynamic actor: emergency validator only
        ], dtype=np.float32)
        lidar = semantic_lidar_obstacles_120(
            points,
            np.asarray((7, 10, 10, 10, 10)),
            np.asarray((0, 42, 7, 8, 99)),
            ego_object_id=42,
            dynamic_object_ids=(99,),
        )
        self.assertAlmostEqual(float(lidar[0]), 0.5, places=6)

    def test_reference_actor_has_four_tokens(self):
        config = SystemConfig.reference()
        self.assertEqual(config.network.state_token_count, 4)
        actor = SquashedGaussianActor(config.network)
        observation = {
            "bev": torch.zeros(2, 3, 64, 64, dtype=torch.uint8),
            "lidar": torch.zeros(2, 120), "target": torch.zeros(2, 5),
            "action_mask": torch.ones(2, 2, 21),
            "vehicle_state": torch.zeros(2, 9),
        }
        action, _, _ = actor.sample(observation)
        self.assertEqual(tuple(action.shape), (2, 2))

    def test_reference_environment_uses_lightweight_hope_components(self):
        config, vehicle = SystemConfig.reference(), TeslaModel3Spec()
        environment = HOPEParkingEnv(None, config, vehicle)
        self.assertIsInstance(environment.dynamics, InstantBicycle)
        self.assertIsInstance(environment.masker, PrecomputedLidarActionMask)
        self.assertIsInstance(environment.connector, PaperReedsSheppConnector)
        observation, _ = environment.reset(scene=open_scene())
        self.assertEqual(observation.action_mask.shape, (2, 21))
        self.assertEqual(environment.mask.exact_rollouts, 0)
        self.assertEqual(environment.mask.broad_phase_rollouts, 0)

    def test_reference_planner_accepts_original_hope_coverage_goal(self):
        config, vehicle = SystemConfig.reference(), TeslaModel3Spec()
        environment = HOPEParkingEnv(None, config, vehicle)
        agent = ShieldedSAC(config, "cpu")
        planner = HOPEPolicyPlanner(agent, environment, config)
        result = planner.plan(
            open_scene(start=(5.0, 5.0, -math.pi / 2.0), goal=(0.0, 0.0, 0.0))
        )
        self.assertTrue(result.success)
        self.assertEqual(result.metadata["candidate_count"], 1)

    def test_reference_bev_encoder_has_public_hope_4_8_channels(self):
        actor = SquashedGaussianActor(SystemConfig.reference().network)
        first = actor.encoder.bev.features[0]
        second = actor.encoder.bev.features[1]
        self.assertEqual(first.main[0].out_channels, 4)
        self.assertEqual(second.main[0].out_channels, 8)
        self.assertIsNotNone(actor.global_log_std)

    def test_reference_collection_uses_masked_discrete_candidates(self):
        base = SystemConfig.reference()
        config = replace(
            base,
            network=replace(
                base.network, token_dim=32, transformer_heads=4,
                transformer_mlp_dim=32, hidden_dim=32,
            ),
            sac=replace(base.sac, amp=False),
        )
        agent = ShieldedSAC(config, "cpu")
        observation = policy_observation(config).as_dict()
        action = agent.act(observation, deterministic=True)
        self.assertIn(round(abs(float(action[1])), 6), (1.0,))
        steering_grid = np.linspace(-1.0, 1.0, 21)
        self.assertLess(float(np.min(np.abs(steering_grid - action[0]))), 1.0e-6)
        blocked = dict(observation)
        blocked["action_mask"] = np.zeros((2, 21), dtype=np.float32)
        stopped = agent.act(blocked, deterministic=True)
        self.assertEqual(float(stopped[1]), 0.0)

    def test_worker_raster_vectorization(self):
        mask = np.zeros((200, 200), dtype=np.uint8)
        mask[10:20, 30:40] = 1
        polygons = occupancy_runs_to_polygons(mask)
        self.assertEqual(len(polygons), 1)
        from shapely.geometry import Polygon
        self.assertAlmostEqual(Polygon(polygons[0]).area, 1.0, places=6)

    def test_semantic_pretraining_labels_and_weight_loading_freeze_schedule(self):
        bev = np.zeros((3, 64, 64), dtype=np.uint8)
        colors = ((255, 255, 255), (105, 105, 105), (0, 210, 70),
                  (255, 210, 0), (30, 110, 255))
        for index, color in enumerate(colors, start=1):
            bev[:, index, index] = np.asarray(color, dtype=np.uint8)
        labels = semantic_labels_from_bev(bev)
        self.assertEqual([int(labels[i, i]) for i in range(1, 6)], [1, 2, 3, 4, 5])

        base = small_config()
        autoencoder = SemanticBEVAutoencoder(3, base.network.token_dim)
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "semantic.pt"
            torch.save({"encoder": autoencoder.encoder.state_dict()}, checkpoint)
            config = replace(
                base,
                network=replace(
                    base.network,
                    bev_pretrained_checkpoint=str(checkpoint),
                    bev_freeze_updates=2,
                ),
            )
            agent = ShieldedSAC(config, "cpu")
        actor_state = agent.actor.encoder.bev.state_dict()
        for critic_encoder in (
            agent.critic.q1.encoder.bev,
            agent.critic.q2.encoder.bev,
            agent.target_critic.q1.encoder.bev,
            agent.target_critic.q2.encoder.bev,
        ):
            for key, value in actor_state.items():
                self.assertTrue(torch.equal(value, critic_encoder.state_dict()[key]))
        self.assertFalse(any(
            parameter.requires_grad for parameter in agent.actor.encoder.bev.parameters()
        ))
        agent.update_step = 2
        agent._apply_bev_finetune_schedule()
        self.assertTrue(any(
            parameter.requires_grad for parameter in agent.actor.encoder.bev.features[9:12].parameters()
        ))
        self.assertFalse(any(
            parameter.requires_grad for parameter in agent.actor.encoder.bev.features[:9].parameters()
        ))


class ReplayAndSACContractTests(unittest.TestCase):
    def test_replay_preserves_raw_and_executed_rs_contract(self):
        config = small_config(batch_size=1)
        observation = policy_observation(config)
        replay = StratifiedPrioritizedReplay(16, seed=3, stratified=False)
        add_replay_transition(
            replay, observation, source="rs", raw_valid=False,
            override=True, executed=(0.0, 0.25), intervention=0.6,
        )
        batch = replay.sample(1, beta=0.4)
        self.assertEqual(float(batch.raw_action_valid[0, 0]), 0.0)
        self.assertEqual(float(batch.rs_source[0, 0]), 1.0)
        self.assertTrue(np.allclose(batch.raw_action[0], (0.1, 0.9)))
        self.assertTrue(np.allclose(batch.action[0], (0.0, 0.25)))
        self.assertEqual(batch.stages, ("unit",))
        self.assertAlmostEqual(float(batch.intervention_ratio[0, 0]), 0.6, places=6)

    def test_stratified_batch_is_family_balanced_and_70_30_source_mixed(self):
        config = small_config(batch_size=128)
        observation = policy_observation(config)
        replay = StratifiedPrioritizedReplay(1024, seed=5, stratified=True)
        for family in FAMILIES:
            for source in ("rl", "rs"):
                for _ in range(80):
                    add_replay_transition(
                        replay, observation, family=family, source=source,
                        raw_valid=(source == "rl"),
                    )
        batch = replay.sample(128, beta=0.6, rs_fraction=0.30)
        transitions = [replay.storage[index] for index in batch.indices]
        family_counts = {family: sum(item.family == family for item in transitions) for family in FAMILIES}
        self.assertEqual(sum(family_counts.values()), 128)
        self.assertLessEqual(max(family_counts.values()) - min(family_counts.values()), 1)
        self.assertEqual(sum(item.source == "rs" for item in transitions), 38)
        self.assertTrue(np.isfinite(batch.weights).all())
        self.assertAlmostEqual(float(batch.weights.max()), 1.0, places=6)

    def test_per_importance_sampling_weights_respond_to_priority(self):
        config = small_config(batch_size=10)
        observation = policy_observation(config)
        replay = StratifiedPrioritizedReplay(32, alpha=1.0, seed=17, stratified=False)
        for _ in range(10):
            add_replay_transition(replay, observation)
        replay.update_priorities(np.arange(10), np.arange(1.0, 11.0))
        batch = replay.sample(10, beta=1.0)
        self.assertGreater(float(batch.weights.max() - batch.weights.min()), 0.1)

    def test_historical_intervention_auxiliary_is_active_on_overridden_replay_rows(self):
        torch.manual_seed(7)
        config = small_config(batch_size=4)
        agent = ShieldedSAC(config, "cpu")
        with torch.no_grad():
            agent.actor.mean.weight.zero_()
            agent.actor.mean.bias.copy_(torch.tensor((0.0, 2.0)))
            agent.actor.log_std.weight.zero_()
            agent.actor.log_std.bias.fill_(-7.0)
        observation = policy_observation(config)
        replay = StratifiedPrioritizedReplay(32, seed=7, stratified=False)
        for _ in range(4):
            add_replay_transition(
                replay, observation, raw_valid=True, override=True,
                executed=(0.0, 0.0), intervention=1.0,
            )
        metrics = agent.update(replay, beta=0.4)
        self.assertGreater(metrics["historical_intervention_loss"], 0.5)

    def test_target_critic_updates_on_critic_only_policy_delay_step(self):
        torch.manual_seed(11)
        config = small_config(batch_size=4, policy_delay=2)
        agent = ShieldedSAC(config, "cpu")
        agent.update_step = 1  # actor is skipped on this update
        observation = policy_observation(config)
        replay = StratifiedPrioritizedReplay(32, seed=11, stratified=False)
        for _ in range(4):
            add_replay_transition(replay, observation, executed=(0.2, 0.3))
        before = [parameter.detach().clone() for parameter in agent.target_critic.parameters()]
        metrics = agent.update(replay, beta=0.4)
        after = list(agent.target_critic.parameters())
        self.assertEqual(metrics["actor_loss"], 0.0)
        self.assertTrue(any(not torch.equal(left, right) for left, right in zip(before, after)))

    def test_selected_checkpoint_loads_its_own_paired_replay(self):
        config = small_config(batch_size=1)
        observation = policy_observation(config)
        replay = StratifiedPrioritizedReplay(16, seed=9, stratified=False)
        add_replay_transition(replay, observation)
        agent = ShieldedSAC(config, "cpu")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "checkpoints").mkdir()
            checkpoint = save_checkpoint(
                output, "best", 123, 7, agent, replay, True,
                {"marker": "paired"}, update_latest=False,
            )
            restored_agent = ShieldedSAC(config, "cpu")
            step, episode, restored_replay, state = load_resume(
                str(checkpoint), restored_agent
            )
        self.assertEqual((step, episode), (123, 7))
        self.assertEqual(len(restored_replay), 1)
        self.assertEqual(state["marker"], "paired")


class FusionSchedulerAndValidationTests(unittest.TestCase):
    def test_rs_is_checked_and_prioritized_at_every_decision(self):
        class FakeEnvironment:
            def __init__(self):
                self.values = [np.asarray((0.2, 0.4)), None, np.asarray((-0.2, -0.4))]
                self.calls = 0

            def rs_suffix_action(self):
                value = self.values[self.calls]
                self.calls += 1
                return value

        class FakeAgent:
            def __init__(self):
                self.calls = 0

            def act(self, observation, deterministic=False):
                self.calls += 1
                return np.asarray((0.9, 0.9), dtype=np.float32)

        class FakeObservation:
            def as_dict(self):
                return {}

        environment, agent, observation = FakeEnvironment(), FakeAgent(), FakeObservation()
        outputs = [
            choose_decision_action(environment, observation, agent, True)
            for _ in range(3)
        ]
        self.assertEqual([item[1] for item in outputs], ["rs", "rl", "rs"])
        self.assertEqual([item[2] for item in outputs], [False, True, False])
        self.assertEqual(environment.calls, 3)
        self.assertEqual(agent.calls, 1)

    def test_environment_keeps_active_rs_sequence_without_replanning(self):
        config, vehicle = SystemConfig(), TeslaModel3Spec()
        scene = open_scene(start=(5.0, 5.0, -math.pi / 2.0), goal=(0.0, 0.0, 0.0))
        environment = HOPEParkingEnv(None, config, vehicle)
        environment.reset(scene=scene)
        delegate = environment.connector

        class CountingConnector:
            def __init__(self):
                self.calls = 0

            def connect(self, *args, **kwargs):
                self.calls += 1
                return delegate.connect(*args, **kwargs)

        counting = CountingConnector()
        environment.connector = counting
        first = environment.rs_suffix_action()
        self.assertIsNotNone(first)
        environment.step(first, raw_action_valid=False)
        second = environment.rs_suffix_action()
        self.assertIsNotNone(second)
        self.assertEqual(counting.calls, 1)

        result = environment.step(second, raw_action_valid=False)
        for _ in range(config.scenario.max_decisions - 2):
            if result.done:
                break
            action = environment.rs_suffix_action()
            self.assertIsNotNone(action)
            result = environment.step(action, raw_action_valid=False)
        self.assertTrue(result.info["deployment_success"])
        self.assertFalse(result.info["policy_action_mask_applied"])
        self.assertEqual(counting.calls, 1)

    def test_rs_bypasses_policy_mask_but_still_uses_exact_shield(self):
        config, vehicle = SystemConfig(), TeslaModel3Spec()
        scene = open_scene(start=(5.0, 5.0, -math.pi / 2.0), goal=(0.0, 0.0, 0.0))
        environment = HOPEParkingEnv(None, config, vehicle)
        environment.reset(scene=scene)
        action = environment.rs_suffix_action()
        self.assertIsNotNone(action)
        environment.mask = replace(
            environment.mask,
            safe_speed_fraction=np.zeros_like(environment.mask.safe_speed_fraction),
            globally_blocked=True,
        )
        result = environment.step(action, raw_action_valid=False)
        np.testing.assert_allclose(result.info["executed_unit_action"], action, atol=1.0e-6)
        self.assertFalse(result.info["shield_override"])
        self.assertFalse(result.info["policy_action_mask_applied"])

    def test_scheduler_balances_warmup_then_prioritizes_recent_failures(self):
        scheduler = VulnerabilityFamilyScheduler(FAMILIES, uniform_probability=0.5, seed=1)
        warmup = [scheduler.sample_family() for _ in range(200)]
        self.assertEqual(set(warmup), set(FAMILIES))
        counts = [warmup.count(family) for family in FAMILIES]
        self.assertLessEqual(max(counts) - min(counts), 1)
        for _ in range(250):
            for family in FAMILIES:
                scheduler.record_episode(family, False)
        samples = [scheduler.sample_family() for _ in range(500)]
        self.assertEqual(set(samples), set(FAMILIES))
        self.assertEqual(scheduler.target_success["procedural_extreme"], 0.90)

    def test_validation_selection_is_deployment_first_then_lexicographic(self):
        incumbent = {
            "deployment_success": 0.95, "strict_success": 0.70,
            "collision_rate": 0.02, "completion_time_s": 20.0, "path_cost": 12.0,
        }
        close_but_stricter = dict(incumbent, deployment_success=0.947, strict_success=0.80)
        worse_collision = dict(incumbent, collision_rate=0.03)
        materially_better = dict(incumbent, deployment_success=0.96, strict_success=0.0)
        self.assertTrue(is_better_validation(close_but_stricter, incumbent))
        self.assertFalse(is_better_validation(worse_collision, incumbent))
        self.assertTrue(is_better_validation(materially_better, incumbent))


class ScenarioTests(unittest.TestCase):
    def test_configuration_and_generator_are_procedural_only(self):
        config, vehicle = SystemConfig(), TeslaModel3Spec()
        self.assertEqual(config.scenario.families, (
            "procedural_normal", "procedural_complex",
            "procedural_extreme",
        ))
        generator = HOPEScenarioGenerator(config, vehicle, seed=42, split="train")
        scene = generator.generate("procedural_normal")
        self.assertEqual(
            scene.metadata["source"],
            "hope_tactics2d_procedural_carla_adapted",
        )
        self.assertEqual(scene.metadata["dataset_split"], "train")
        self.assertIn("no_path_precheck", scene.metadata["generation_mode"])
        self.assertFalse(scene.metadata["route_precomputed"])
        self.assertEqual(scene.metadata["route_certification"], "none")
        self.assertEqual(scene.metadata["sampling_case_count"], "unbounded_procedural")
        for forbidden in (
            "witness_path", "teacher_controls", "feasibility_solver",
            "initial_rs_connectable", "hybrid_astar_success",
            "parking_map_sha256", "dlp_case_id",
        ):
            self.assertNotIn(forbidden, scene.metadata)
        world = PolygonCollisionWorld(
            scene, vehicle, config.shield.obstacle_margin_m
        )
        self.assertTrue(world.check_pose(scene.start.pose).valid)
        self.assertTrue(world.check_pose(scene.goal_rear_pose).valid)
        self.assertGreaterEqual(len(scene.obstacle_polygons), 1)

        with self.assertRaises(ValueError):
            generator.generate("dlp_bank")

    def test_procedural_categories_follow_hope_ranges_without_route_precheck(self):
        config, vehicle = SystemConfig(), TeslaModel3Spec()
        generator = HOPEProceduralScenarioGenerator(
            config, vehicle, seed=91, split="train"
        )
        specifications = (
            ("procedural_normal", "vertical"),
            ("procedural_normal", "parallel"),
            ("procedural_complex", "vertical"),
            ("procedural_complex", "parallel"),
            ("procedural_extreme", "parallel"),
        )
        for family, parking_type in specifications:
            scene = generator.generate(family, parking_type=parking_type)
            self.assertEqual(scene.family, family)
            self.assertEqual(scene.metadata["parking_type"], parking_type)
            low, high = scene.metadata["parking_space_range_m"]
            self.assertGreaterEqual(scene.metadata["parking_space_m"], low)
            self.assertLessEqual(scene.metadata["parking_space_m"], high)
            self.assertEqual(
                scene.metadata["source"],
                "hope_tactics2d_procedural_carla_adapted",
            )
            self.assertFalse(scene.metadata["route_precomputed"])
            self.assertEqual(scene.metadata["route_certification"], "none")
            self.assertTrue(scene.metadata["target_slot_fully_visible_at_reset"])
            local_slot = world_to_local(scene.slot_polygon, scene.start.pose)
            self.assertTrue(np.all(np.abs(local_slot) <= 9.5 + 1.0e-9))
            self.assertNotIn("witness_path", scene.metadata)
            world = PolygonCollisionWorld(
                scene, vehicle, config.shield.obstacle_margin_m
            )
            self.assertTrue(world.check_pose(scene.start.pose).valid)
            self.assertTrue(world.check_pose(scene.goal_rear_pose).valid)
            if parking_type == "vertical":
                self.assertLessEqual(
                    abs(abs(scene.goal_rear_pose[2]) - math.pi / 2.0), math.pi / 12.0
                )
            else:
                heading = min(
                    abs(scene.goal_rear_pose[2]),
                    abs(abs(scene.goal_rear_pose[2]) - math.pi),
                )
                self.assertLessEqual(heading, math.pi / 12.0)

    def test_normal_and_complex_randomly_include_both_parking_types(self):
        config, vehicle = SystemConfig(), TeslaModel3Spec()
        generator = HOPEScenarioGenerator(config, vehicle, seed=123, split="train")
        for family in ("procedural_normal", "procedural_complex"):
            observed = {generator.generate(family).metadata["parking_type"] for _ in range(40)}
            self.assertEqual(observed, {"vertical", "parallel"})
        observed_extreme = {
            generator.generate("procedural_extreme").metadata["parking_type"]
            for _ in range(20)
        }
        self.assertEqual(observed_extreme, {"parallel"})

class CarlaAdapterTests(unittest.TestCase):
    def test_planner_evaluates_all_stochastic_candidates_and_selects_lowest_cost(self):
        config = small_config()
        planner = HOPEPolicyPlanner(None, None, config)
        states = np.zeros((2, 10), dtype=np.float64)
        returned = [
            PlanResult(True, (), states, "first", {"planning_cost": 5.0, "final": {}}),
            PlanResult(True, (), states, "best", {"planning_cost": 2.0, "final": {}}),
            PlanResult(False, (), states, "failed", {
                "planning_cost": 1.0, "final": {"position_error_m": 1.0}
            }),
        ]
        calls = []

        def fake_rollout(*args, **kwargs):
            calls.append(bool(kwargs["deterministic"]))
            return returned[len(calls) - 1]

        planner._rollout = fake_rollout
        result = planner.plan(open_scene(), stochastic_candidates=2)
        self.assertEqual(calls, [True, False, False])
        self.assertEqual(result.message, "best")
        self.assertEqual(result.metadata["candidate_costs"], [5.0, 2.0, 1.0])
        self.assertEqual(result.metadata["selected_candidate_index"], 1)

    def test_goal_pose_optimizer_moves_away_from_nearby_obstacle(self):
        vehicle = TeslaModel3Spec()
        slot = box(
            -0.5 * (vehicle.length_m + 1.0),
            -0.5 * (vehicle.width_m + 0.4),
            0.5 * (vehicle.length_m + 1.0),
            0.5 * (vehicle.width_m + 0.4),
        )
        obstacle = box(2.70, -2.0, 3.5, 2.0)
        rear = optimize_goal_rear_pose(
            tuple(slot.exterior.coords[:-1]), 0.0,
            (tuple(obstacle.exterior.coords[:-1]),), vehicle,
        )
        selected_center_x = rear[0] + vehicle.rear_axle_to_center_m
        self.assertLess(selected_center_x, -0.1)

    def test_virtual_rollout_does_not_mutate_actual_episode_memory(self):
        config = replace(
            small_config(),
            scenario=replace(small_config().scenario, max_decisions=20),
        )
        vehicle = TeslaModel3Spec()
        scene = open_scene(start=(3.0, 0.0, math.pi), goal=(0.0, 0.0, 0.0))
        environment = HOPEParkingEnv(None, config, vehicle)

        class ZeroAgent:
            def act(self, observation, deterministic=False):
                return np.zeros(2, dtype=np.float32)

        planner = HOPEPolicyPlanner(ZeroAgent(), environment, config)
        actual = EpisodeMemory(7, 200, 0.2, 8.0, [(9.0, 9.0)])
        before = actual.copy()
        planner.plan(scene, stochastic_candidates=0, actual_episode_memory=actual)
        self.assertEqual(actual.decision, before.decision)
        self.assertEqual(actual.best_goal_coverage, before.best_goal_coverage)
        self.assertEqual(actual.history_world, before.history_world)


if __name__ == "__main__":
    unittest.main()
