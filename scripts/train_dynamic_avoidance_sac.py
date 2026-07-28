#!/usr/bin/env python
"""Pre-train the live residual dynamic-avoidance policy with Soft Actor-Critic."""

from __future__ import print_function

import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from dynamic_avoidance_sac import ReplayBuffer, SACAgent, seed_everything
from dynamic_avoidance_training_env import DynamicParkingResidualEnv


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=os.path.join(ROOT, "checkpoints", "dynamic_avoidance_sac"),
    )
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--expert-prefill", type=int, default=12000)
    parser.add_argument("--bc-updates", type=int, default=1200)
    parser.add_argument("--start-random-steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=300000)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--eval-episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", default="")
    return parser.parse_args()


def collect_expert(env, replay, steps):
    observations = []
    actions = []
    observation = env.reset()
    for _ in range(int(steps)):
        action = env.expert_action()
        next_observation, reward, done, _ = env.step(action)
        replay.add(observation, action, reward, next_observation, done)
        observations.append(observation.copy())
        actions.append(action.copy())
        observation = env.reset() if done else next_observation
    return np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.float32)


def behavior_clone(agent, observations, actions, updates, batch_size, seed):
    random = np.random.RandomState(int(seed) + 31)
    count = len(observations)
    last_loss = 0.0
    for _ in range(int(updates)):
        indices = random.randint(0, count, size=int(batch_size))
        obs = torch.as_tensor(observations[indices], device=agent.device)
        target = torch.as_tensor(actions[indices], device=agent.device)
        predicted = agent.actor(obs)
        loss = F.mse_loss(predicted, target)
        agent.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        agent.actor_optimizer.step()
        last_loss = float(loss.detach().cpu())
    return last_loss


def evaluate(agent, seed, episodes):
    env = DynamicParkingResidualEnv(seed=int(seed) + 10000)
    successes = 0
    collisions = 0
    returns = []
    for _ in range(int(episodes)):
        observation = env.reset()
        episode_return = 0.0
        while True:
            action = agent.act(observation, deterministic=True)
            observation, reward, done, info = env.step(action)
            episode_return += reward
            if done:
                successes += int(bool(info["success"]))
                collisions += int(bool(info["collision"]))
                returns.append(episode_return)
                break
    return {
        "success_rate": successes / float(max(1, episodes)),
        "collision_rate": collisions / float(max(1, episodes)),
        "mean_return": float(np.mean(returns)),
    }


def main():
    args = parse_args()
    seed_everything(args.seed)
    if not os.path.isdir(args.output_dir):
        os.makedirs(args.output_dir)
    env = DynamicParkingResidualEnv(seed=args.seed)
    replay = ReplayBuffer(
        args.buffer_size,
        env.observation_dim,
        env.action_dim,
        seed=args.seed,
    )
    if args.resume:
        agent, resume_metadata = SACAgent.load(
            args.resume, device=args.device, load_optimizers=True
        )
        print("[train] resumed {} metadata={}".format(args.resume, resume_metadata), flush=True)
    else:
        agent = SACAgent(env.observation_dim, env.action_dim, device=args.device)

    expert_observations, expert_actions = collect_expert(
        env, replay, args.expert_prefill
    )
    bc_loss = behavior_clone(
        agent,
        expert_observations,
        expert_actions,
        args.bc_updates,
        args.batch_size,
        args.seed,
    )
    print(
        "[train] expert prefill={} behavior-cloning loss={:.6f}".format(
            replay.size, bc_loss
        ),
        flush=True,
    )

    metrics_path = os.path.join(args.output_dir, "training_metrics.csv")
    metrics_file = open(metrics_path, "w", newline="")
    writer = csv.DictWriter(
        metrics_file,
        fieldnames=[
            "step", "episodes", "success_rate", "collision_rate", "mean_return",
            "critic_loss", "actor_loss", "alpha", "elapsed_s",
        ],
    )
    writer.writeheader()
    observation = env.reset()
    episodes = 0
    best_score = -float("inf")
    latest_losses = {"critic_loss": 0.0, "actor_loss": 0.0, "alpha": 0.15}
    started = time.time()
    try:
        for step in range(1, int(args.steps) + 1):
            if step <= int(args.start_random_steps):
                action = np.random.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)
            else:
                action = agent.act(observation, deterministic=False)
            next_observation, reward, done, _ = env.step(action)
            replay.add(observation, action, reward, next_observation, done)
            observation = env.reset() if done else next_observation
            episodes += int(bool(done))
            if replay.size >= int(args.batch_size):
                latest_losses = agent.update(replay, args.batch_size)

            if step % int(args.eval_every) == 0 or step == int(args.steps):
                evaluation = evaluate(agent, args.seed + step, args.eval_episodes)
                elapsed = time.time() - started
                row = {
                    "step": step,
                    "episodes": episodes,
                    "success_rate": evaluation["success_rate"],
                    "collision_rate": evaluation["collision_rate"],
                    "mean_return": evaluation["mean_return"],
                    "critic_loss": latest_losses["critic_loss"],
                    "actor_loss": latest_losses["actor_loss"],
                    "alpha": latest_losses["alpha"],
                    "elapsed_s": elapsed,
                }
                writer.writerow(row)
                metrics_file.flush()
                print("[eval] {}".format(row), flush=True)
                metadata = dict(row)
                metadata.update(
                    {
                        "observation_contract": "live_dynamic_v1",
                        "action_contract": "[-1,1]: speed_scale, steer_residual",
                        "seed": int(args.seed),
                    }
                )
                agent.save(os.path.join(args.output_dir, "latest.pt"), metadata)
                score = evaluation["success_rate"] - 2.0 * evaluation["collision_rate"]
                if score > best_score:
                    best_score = score
                    agent.save(os.path.join(args.output_dir, "best.pt"), metadata)
                    agent.export_actor(os.path.join(args.output_dir, "actor.ts"))
                    with open(os.path.join(args.output_dir, "metadata.json"), "w") as handle:
                        json.dump(metadata, handle, indent=2)
    finally:
        metrics_file.close()
    print(
        "[done] actor={} metrics={}".format(
            os.path.join(args.output_dir, "actor.ts"), metrics_path
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
