#!/usr/bin/env python
"""Train the tabular dynamic-avoidance policy with classical Q-learning."""

from __future__ import print_function

import argparse
import csv
import json
import os
import time

import numpy as np

from dynamic_avoidance_qlearning import (
    ACTION_NAMES,
    ACTION_VALUES,
    Q_TABLE_FORMAT,
    STATE_COUNT,
    TabularQPolicy,
    initialize_stop_gate_q_prior,
    stop_gate_hazard,
)
from dynamic_avoidance_training_env import DynamicParkingResidualEnv


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=os.path.join(
            ROOT,
            "checkpoints",
            "dynamic_avoidance_qlearning_stop_gate",
        ),
    )
    parser.add_argument("--steps", type=int, default=300000)
    parser.add_argument("--expert-steps", type=int, default=30000)
    parser.add_argument("--learning-rate", type=float, default=0.16)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.04)
    parser.add_argument("--epsilon-decay-fraction", type=float, default=0.80)
    parser.add_argument(
        "--extra-collision-penalty",
        type=float,
        default=55.0,
        help="Additional Q-learning reward penalty on top of the environment collision penalty.",
    )
    parser.add_argument("--stop-hazard-reward", type=float, default=8.0)
    parser.add_argument("--go-hazard-penalty", type=float, default=18.0)
    parser.add_argument(
        "--unnecessary-stop-penalty",
        type=float,
        default=1.0,
    )
    parser.add_argument("--clear-go-reward", type=float, default=0.15)
    parser.add_argument("--eval-every", type=int, default=25000)
    parser.add_argument("--eval-episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--resume", default="")
    parser.add_argument(
        "--mixed-obstacles",
        action="store_true",
        help=(
            "Train on pedestrian, vehicle and generic dynamic classes. "
            "The default matches the pedestrian-only live tracker."
        ),
    )
    return parser.parse_args()


def epsilon_at_step(args, step):
    decay_steps = max(
        1,
        int(float(args.steps) * float(args.epsilon_decay_fraction)),
    )
    progress = min(1.0, float(step) / float(decay_steps))
    return float(args.epsilon_start) + progress * (
        float(args.epsilon_end) - float(args.epsilon_start)
    )


def stop_gate_action_index(observation):
    return int(1 if stop_gate_hazard(observation) else 0)


def stop_gate_shaping_reward(observation, action_index, args):
    hazard = bool(stop_gate_hazard(observation))
    stopped = ACTION_NAMES[int(action_index)] == "stop"
    if hazard:
        return float(
            args.stop_hazard_reward
            if stopped
            else -args.go_hazard_penalty
        )
    return float(
        -args.unnecessary_stop_penalty
        if stopped
        else args.clear_go_reward
    )


def expert_prefill(policy, env, steps, learning_rate, discount, args):
    observation = env.reset()
    episodes = 0
    for _ in range(int(steps)):
        action_index = stop_gate_action_index(observation)
        next_observation, reward, done, _ = env.step(
            ACTION_VALUES[action_index]
        )
        reward += stop_gate_shaping_reward(
            observation,
            action_index,
            args,
        )
        policy.update(
            observation,
            action_index,
            reward,
            next_observation,
            done,
            learning_rate=learning_rate,
            discount=discount,
        )
        observation = env.reset() if done else next_observation
        episodes += int(bool(done))
    return episodes


def environment_for_args(args, seed):
    return DynamicParkingResidualEnv(
        seed=int(seed),
        max_steps=300,
        obstacle_classes=(
            None if bool(args.mixed_obstacles) else ("pedestrian",)
        ),
    )


def evaluate(policy, args, seed, episodes):
    env = environment_for_args(args, seed)
    successes = 0
    collisions = 0
    timed_out = 0
    returns = []
    action_counts = np.zeros(len(ACTION_NAMES), dtype=np.int64)
    hazard_steps = 0
    hazard_stop_steps = 0
    clear_steps = 0
    clear_go_steps = 0
    for _ in range(int(episodes)):
        observation = env.reset()
        episode_return = 0.0
        while True:
            action_index, _ = policy.action_index(observation)
            action_counts[action_index] += 1
            hazard = bool(stop_gate_hazard(observation))
            if hazard:
                hazard_steps += 1
                hazard_stop_steps += int(ACTION_NAMES[action_index] == "stop")
            else:
                clear_steps += 1
                clear_go_steps += int(ACTION_NAMES[action_index] == "normal")
            next_observation, reward, done, info = env.step(
                ACTION_VALUES[action_index]
            )
            reward += stop_gate_shaping_reward(
                observation,
                action_index,
                args,
            )
            episode_return += float(reward)
            observation = next_observation
            if done:
                successes += int(bool(info["success"]))
                collisions += int(bool(info["collision"]))
                timed_out += int(bool(info["timed_out"]))
                returns.append(episode_return)
                break
    denominator = float(max(1, int(episodes)))
    return {
        "success_rate": successes / denominator,
        "collision_rate": collisions / denominator,
        "timeout_rate": timed_out / denominator,
        "mean_return": float(np.mean(returns)),
        "hazard_recall": hazard_stop_steps / float(max(1, hazard_steps)),
        "clear_go_rate": clear_go_steps / float(max(1, clear_steps)),
        "stop_gate_accuracy": (
            hazard_stop_steps + clear_go_steps
        ) / float(max(1, hazard_steps + clear_steps)),
        "action_counts": {
            name: int(action_counts[index])
            for index, name in enumerate(ACTION_NAMES)
        },
    }


def checkpoint_metadata(args, step, episodes, epsilon, evaluation, elapsed):
    visited_states = 0
    metadata = {
        "format": Q_TABLE_FORMAT,
        "algorithm": "classical_tabular_q_learning_stop_gate",
        "step": int(step),
        "episodes": int(episodes),
        "success_rate": float(evaluation["success_rate"]),
        "collision_rate": float(evaluation["collision_rate"]),
        "timeout_rate": float(evaluation["timeout_rate"]),
        "mean_return": float(evaluation["mean_return"]),
        "hazard_recall": float(evaluation["hazard_recall"]),
        "clear_go_rate": float(evaluation["clear_go_rate"]),
        "stop_gate_accuracy": float(evaluation["stop_gate_accuracy"]),
        "epsilon": float(epsilon),
        "elapsed_s": float(elapsed),
        "seed": int(args.seed),
        "state_count": int(STATE_COUNT),
        "action_names": list(ACTION_NAMES),
        "observation_contract": "live_dynamic_v1_discretized",
        "action_contract": "[-1,1]: speed_scale, steer_residual",
        "training_config": {
            "steps": int(args.steps),
            "expert_steps": int(args.expert_steps),
            "learning_rate": float(args.learning_rate),
            "discount": float(args.discount),
            "epsilon_start": float(args.epsilon_start),
            "epsilon_end": float(args.epsilon_end),
            "epsilon_decay_fraction": float(
                args.epsilon_decay_fraction
            ),
            "eval_every": int(args.eval_every),
            "eval_episodes": int(args.eval_episodes),
            "extra_collision_penalty": float(
                args.extra_collision_penalty
            ),
            "stop_hazard_reward": float(args.stop_hazard_reward),
            "go_hazard_penalty": float(args.go_hazard_penalty),
            "unnecessary_stop_penalty": float(
                args.unnecessary_stop_penalty
            ),
            "clear_go_reward": float(args.clear_go_reward),
            "obstacle_classes": (
                ["pedestrian", "vehicle", "dynamic"]
                if bool(args.mixed_obstacles)
                else ["pedestrian"]
            ),
        },
        "evaluation_action_counts": evaluation["action_counts"],
    }
    return metadata


def main():
    args = parse_args()
    random = np.random.RandomState(int(args.seed))
    env = environment_for_args(args, args.seed)
    resume_metadata = {}
    if args.resume:
        policy, resume_metadata = TabularQPolicy.load(args.resume)
        print(
            "[q-train] resumed {} metadata={}".format(
                args.resume,
                resume_metadata,
            ),
            flush=True,
        )
    else:
        policy = TabularQPolicy()
        initialize_stop_gate_q_prior(policy)
    if not os.path.isdir(args.output_dir):
        os.makedirs(args.output_dir)

    expert_episodes = expert_prefill(
        policy,
        env,
        args.expert_steps,
        args.learning_rate,
        args.discount,
        args,
    )
    print(
        "[q-train] expert_steps={} episodes={}".format(
            args.expert_steps,
            expert_episodes,
        ),
        flush=True,
    )

    metrics_path = os.path.join(args.output_dir, "training_metrics.csv")
    metrics_file = open(metrics_path, "w", newline="")
    writer = csv.DictWriter(
        metrics_file,
        fieldnames=[
            "step",
            "episodes",
            "success_rate",
            "collision_rate",
            "timeout_rate",
            "mean_return",
            "hazard_recall",
            "clear_go_rate",
            "stop_gate_accuracy",
            "epsilon",
            "visited_states",
            "elapsed_s",
        ],
    )
    writer.writeheader()
    observation = env.reset()
    episodes = 0
    best_score = float(
        resume_metadata.get("selection_score", -float("inf"))
    )
    started = time.time()
    try:
        for step in range(1, int(args.steps) + 1):
            epsilon = epsilon_at_step(args, step)
            action_index, _ = policy.action_index(
                observation,
                epsilon=epsilon,
                random=random,
            )
            next_observation, reward, done, info = env.step(
                ACTION_VALUES[action_index]
            )
            reward += stop_gate_shaping_reward(
                observation,
                action_index,
                args,
            )
            if bool(info.get("collision", False)):
                reward -= float(args.extra_collision_penalty)
            policy.update(
                observation,
                action_index,
                reward,
                next_observation,
                done,
                learning_rate=args.learning_rate,
                discount=args.discount,
            )
            observation = env.reset() if done else next_observation
            episodes += int(bool(done))

            if (
                step % int(args.eval_every) == 0
                or step == int(args.steps)
            ):
                evaluation = evaluate(
                    policy,
                    args,
                    int(args.seed) + 100000 + step,
                    args.eval_episodes,
                )
                elapsed = time.time() - started
                visited_states = int(
                    np.count_nonzero(policy.visit_counts)
                )
                row = {
                    "step": int(step),
                    "episodes": int(episodes),
                    "success_rate": evaluation["success_rate"],
                    "collision_rate": evaluation["collision_rate"],
                    "timeout_rate": evaluation["timeout_rate"],
                    "mean_return": evaluation["mean_return"],
                    "hazard_recall": evaluation["hazard_recall"],
                    "clear_go_rate": evaluation["clear_go_rate"],
                    "stop_gate_accuracy": evaluation[
                        "stop_gate_accuracy"
                    ],
                    "epsilon": epsilon,
                    "visited_states": visited_states,
                    "elapsed_s": elapsed,
                }
                writer.writerow(row)
                metrics_file.flush()
                metadata = checkpoint_metadata(
                    args,
                    step,
                    episodes,
                    epsilon,
                    evaluation,
                    elapsed,
                )
                metadata["visited_states"] = visited_states
                policy.save(
                    os.path.join(args.output_dir, "latest.npz"),
                    metadata,
                )
                score = (
                    evaluation["success_rate"]
                    - 3.0 * evaluation["collision_rate"]
                    - 0.25 * evaluation["timeout_rate"]
                    + 0.25 * evaluation["hazard_recall"]
                    + 0.10 * evaluation["clear_go_rate"]
                )
                if score > best_score:
                    best_score = score
                    metadata["selection_score"] = float(score)
                    policy.save(
                        os.path.join(args.output_dir, "best.npz"),
                        metadata,
                    )
                    with open(
                        os.path.join(args.output_dir, "metadata.json"),
                        "w",
                    ) as handle:
                        json.dump(metadata, handle, indent=2)
                print(
                    "[q-eval] {} actions={}".format(
                        row,
                        evaluation["action_counts"],
                    ),
                    flush=True,
                )
    finally:
        metrics_file.close()
    print(
        "[q-done] best={} metrics={}".format(
            os.path.join(args.output_dir, "best.npz"),
            metrics_path,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
