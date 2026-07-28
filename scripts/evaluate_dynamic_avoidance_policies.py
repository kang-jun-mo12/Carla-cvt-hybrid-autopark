#!/usr/bin/env python
"""Evaluate SAC and tabular Q-learning on identical pedestrian scenarios."""

from __future__ import print_function

import argparse
import datetime
import json
import os

import numpy as np
import torch

from dynamic_avoidance_qlearning import TabularQPolicy
from dynamic_avoidance_training_env import DynamicParkingResidualEnv


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sac-checkpoint",
        default=os.path.join(
            ROOT,
            "checkpoints",
            "dynamic_avoidance_sac",
            "actor.ts",
        ),
    )
    parser.add_argument(
        "--q-checkpoint",
        default=os.path.join(
            ROOT,
            "checkpoints",
            "dynamic_avoidance_qlearning_stop_gate",
            "best.npz",
        ),
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument(
        "--output",
        default=os.path.join(
            ROOT,
            "reports",
            "dynamic_avoidance_policy_comparison.json",
        ),
    )
    return parser.parse_args()


def evaluate(name, action_fn, seed, episodes):
    env = DynamicParkingResidualEnv(
        seed=int(seed),
        obstacle_classes=("pedestrian",),
    )
    successes = 0
    collisions = 0
    timed_out = 0
    returns = []
    for _ in range(int(episodes)):
        observation = env.reset()
        episode_return = 0.0
        while True:
            observation, reward, done, info = env.step(
                action_fn(observation)
            )
            episode_return += float(reward)
            if done:
                successes += int(bool(info["success"]))
                collisions += int(bool(info["collision"]))
                timed_out += int(bool(info["timed_out"]))
                returns.append(episode_return)
                break
    denominator = float(max(1, int(episodes)))
    return {
        "policy": str(name),
        "episodes": int(episodes),
        "seed": int(seed),
        "success_rate": successes / denominator,
        "collision_rate": collisions / denominator,
        "timeout_rate": timed_out / denominator,
        "mean_return": float(np.mean(returns)),
    }


def main():
    args = parse_args()
    q_policy, q_metadata = TabularQPolicy.load(args.q_checkpoint)
    with open(args.sac_checkpoint, "rb") as handle:
        sac_actor = torch.jit.load(handle, map_location="cpu").eval()

    def sac_action(observation):
        with torch.no_grad():
            tensor = torch.as_tensor(
                observation,
                dtype=torch.float32,
            ).reshape(1, -1)
            return sac_actor(tensor).cpu().numpy()[0]

    results = [
        evaluate("sac", sac_action, args.seed, args.episodes),
        evaluate(
            "qlearning",
            lambda observation: q_policy.predict(observation)[0],
            args.seed,
            args.episodes,
        ),
    ]
    report = {
        "generated_at": datetime.datetime.now().isoformat(),
        "environment": "DynamicParkingResidualEnv pedestrian-only",
        "safety_shield_applied": False,
        "note": (
            "This compares raw learned actions in the synthetic environment. "
            "Live CARLA applies the same independent safety shield to both."
        ),
        "sac_checkpoint": os.path.abspath(args.sac_checkpoint),
        "q_checkpoint": os.path.abspath(args.q_checkpoint),
        "q_metadata": q_metadata,
        "results": results,
    }
    directory = os.path.dirname(os.path.abspath(args.output))
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    with open(args.output, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
