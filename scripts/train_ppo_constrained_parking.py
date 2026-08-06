#!/usr/bin/env python3
"""Train paper-style PPO + curriculum + action chunking on ParkBench.

This is a reproducible training entry point, not a claim that an unpublished
author implementation was recovered.  Paper-specified values are defaults;
unpublished choices (network widths, PPO rollout length and stage duration)
are saved in the run configuration.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ppo_parking_core import (  # noqa: E402
    ActionChunkingWrapper,
    ConstrainedParkingCoreEnv,
    EnvironmentConfig,
    ObservationConfig,
    PAPER_ACTIONS,
    PAPER_CURRICULUM_STAGES,
    ReverseCurriculumSampler,
    RewardConfig,
    VehicleGeometry,
    curriculum_stage,
    load_parkbench_directory,
)


def _require_training_dependencies():
    try:
        import gymnasium as gym
        from stable_baselines3 import PPO
        from stable_baselines3.common.utils import set_random_seed
    except ImportError as exc:
        raise RuntimeError(
            "Install requirements-ppo-parking.txt into .venv-train311 before "
            "training (missing: {}).".format(exc)
        )
    from ppo_parking_model import SB3PaperParkingFeatureExtractor

    return gym, PPO, set_random_seed, SB3PaperParkingFeatureExtractor


class PPOParkingGymEnv(object):
    """Factory facade; ``build`` creates the Gym subclass after import checks."""

    @staticmethod
    def build(
        gym,
        scenarios,
        vehicle,
        observation_config,
        environment_config,
        seed,
        initial_stage=1,
    ):
        class _Env(gym.Env):
            metadata = {"render_modes": []}

            def __init__(self):
                super().__init__()
                self.scenarios = list(scenarios)
                self.vehicle = vehicle
                self.observation_config = observation_config
                self.environment_config = environment_config
                self.seed_value = int(seed)
                self.rng = np.random.RandomState(self.seed_value)
                self.curriculum = ReverseCurriculumSampler(
                    vehicle=self.vehicle,
                    seed=self.seed_value,
                )
                self.stage_index = int(initial_stage)
                self.core = ConstrainedParkingCoreEnv(
                    vehicle=self.vehicle,
                    reward=RewardConfig(),
                    observation=self.observation_config,
                    config=self.environment_config,
                )
                self.chunked = ActionChunkingWrapper(
                    self.core,
                    chunk_length=self.environment_config.action_chunk_length,
                )
                count = int(self.observation_config.max_obstacle_points)
                self.observation_space = gym.spaces.Dict(
                    {
                        "ego": gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32),
                        "target": gym.spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32),
                        "obstacles": gym.spaces.Box(
                            -1.0,
                            1.0,
                            shape=(count, 2),
                            dtype=np.float32,
                        ),
                        "obstacle_mask": gym.spaces.Box(
                            0.0,
                            1.0,
                            shape=(count,),
                            dtype=np.float32,
                        ),
                    }
                )
                self.action_space = gym.spaces.MultiDiscrete(
                    np.full(
                        int(self.environment_config.action_chunk_length),
                        len(PAPER_ACTIONS),
                        dtype=np.int64,
                    )
                )

            def set_stage(self, stage_index):
                self.stage_index = int(stage_index)

            def reset(self, seed=None, options=None):
                super().reset(seed=seed)
                if seed is not None:
                    self.rng = np.random.RandomState(int(seed))
                scenario = self.scenarios[int(self.rng.randint(len(self.scenarios)))]
                start_pose, curriculum_info = self.curriculum.sample(
                    scenario,
                    self.stage_index,
                )
                stage = curriculum_stage(self.stage_index)
                observation, info = self.core.reset(
                    scenario,
                    start_rear_pose=start_pose,
                    max_episode_steps=stage.max_episode_steps,
                )
                info.update(curriculum_info)
                info["scenario_id"] = scenario.scenario_id
                return observation, info

            def step(self, action):
                observation, reward, done, info = self.chunked.step(action)
                truncated = bool(info.get("truncated", False))
                terminated = bool(done and not truncated)
                return observation, reward, terminated, truncated, info

        return _Env()


def _parse_steps(value, smoke_test):
    if smoke_test:
        return [2048] + [0] * 7
    if not value:
        raise ValueError(
            "--steps-per-stage is required because the paper does not publish "
            "stage training durations"
        )
    parts = [int(item.strip()) for item in str(value).split(",") if item.strip()]
    if len(parts) == 1:
        parts = parts * 8
    if len(parts) != 8 or any(item < 0 for item in parts):
        raise ValueError("--steps-per-stage must contain one value or 8 nonnegative values")
    return parts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parkbench-dir",
        required=True,
        help="Path to the official Constrained_Parking_Scenarios/rear_in directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "checkpoints" / "ppo_constrained_parking"),
    )
    parser.add_argument(
        "--vehicle-profile",
        choices=("paper", "carla-tesla-model3"),
        default="carla-tesla-model3",
        help="Use paper geometry for reproduction or the project Tesla for CARLA transfer.",
    )
    parser.add_argument(
        "--steps-per-stage",
        default="",
        help="One value or 8 comma-separated PPO timesteps; not specified by the paper.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-obstacle-points", type=int, default=1024)
    parser.add_argument("--observation-horizon-m", type=float, default=25.0)
    parser.add_argument("--chunk-length", type=int, default=4)
    parser.add_argument("--ppo-rollout-steps", type=int, default=1024)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        gym, PPO, set_random_seed, extractor_class = _require_training_dependencies()
        stage_steps = _parse_steps(args.steps_per_stage, args.smoke_test)
    except (RuntimeError, ValueError) as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 2

    vehicle = (
        VehicleGeometry.paper()
        if args.vehicle_profile == "paper"
        else VehicleGeometry.carla_tesla_model3()
    )
    observation_config = ObservationConfig(
        horizon_m=float(args.observation_horizon_m),
        max_obstacle_points=int(args.max_obstacle_points),
    )
    environment_config = EnvironmentConfig(
        action_chunk_length=int(args.chunk_length)
    )
    scenarios = load_parkbench_directory(
        args.parkbench_dir,
        vehicle=vehicle,
        interpolation_m=0.10,
    )
    set_random_seed(int(args.seed))
    env = PPOParkingGymEnv.build(
        gym,
        scenarios,
        vehicle,
        observation_config,
        environment_config,
        seed=int(args.seed),
        initial_stage=1,
    )

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "paper": "arXiv:2601.22545v1",
        "method": "PPO+Curriculum+ActionChunking",
        "parkbench_dir": str(Path(args.parkbench_dir).resolve()),
        "scenario_count": len(scenarios),
        "vehicle_profile": args.vehicle_profile,
        "vehicle": vehicle.__dict__,
        "reward": RewardConfig().__dict__,
        "observation": observation_config.__dict__,
        "environment": environment_config.__dict__,
        "curriculum": [stage.__dict__ for stage in PAPER_CURRICULUM_STAGES],
        "stage_timesteps_reproduction_choice": stage_steps,
        "ppo": {
            "learning_rate": 3e-4,
            "batch_size": 256,
            "n_steps_reproduction_choice": int(args.ppo_rollout_steps),
            "n_epochs": 10,
            "gamma": 1.0,
            "ent_coef": 0.001,
        },
        "network_reproduction_choice": {
            "hidden_dim": 128,
            "attention_dim": 128,
            "attention_heads": 4,
            "features_dim": 256,
        },
        "seed": int(args.seed),
    }
    (output_dir / "config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    model = PPO(
        "MultiInputPolicy",
        env,
        learning_rate=3e-4,
        n_steps=int(args.ppo_rollout_steps),
        batch_size=256,
        n_epochs=10,
        gamma=1.0,
        ent_coef=0.001,
        policy_kwargs={
            "features_extractor_class": extractor_class,
            "features_extractor_kwargs": {
                "features_dim": 256,
                "hidden_dim": 128,
                "attention_dim": 128,
                "attention_heads": 4,
            },
        },
        verbose=1,
        seed=int(args.seed),
        device=args.device,
    )
    for stage, timesteps in zip(PAPER_CURRICULUM_STAGES, stage_steps):
        if int(timesteps) <= 0:
            continue
        env.set_stage(stage.index)
        print(
            "[PPO] stage={} steps={} max_episode_steps={}".format(
                stage.index,
                timesteps,
                stage.max_episode_steps,
            ),
            flush=True,
        )
        model.learn(total_timesteps=int(timesteps), reset_num_timesteps=False)
        model.save(str(output_dir / "stage_{:02d}".format(stage.index)))
    model.save(str(output_dir / "last"))
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

