"""Distributed direct-CARLA training protocol.

CARLA 0.9.15 stays in Python 3.7 and sends real sensor transitions.  This
session owns PyTorch, replay, and optimization in Python 3.11.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import EnvConfig, SACConfig
from .replay import NStepAccumulator, PrioritizedReplay, RawTransition
from .sac import SACAgent


class RemoteSACTrainingSession:
    def __init__(
        self,
        output_dir,
        sac_config: SACConfig = SACConfig(),
        env_config: EnvConfig = EnvConfig(),
        device: str = "auto",
        resume: str = "",
        checkpoint_every: int = 25000,
        seed: int = 42,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sac_config = sac_config
        self.env_config = env_config
        self.agent = SACAgent(sac_config, env_config.shield, device=device)
        if resume:
            self.agent.load(resume, load_optimizers=True)
        self.replay = PrioritizedReplay(
            sac_config.replay_capacity,
            sac_config.vector_dim,
            (2, env_config.shield.steering_bins),
            alpha=sac_config.per_alpha,
            seed=seed,
        )
        self.nstep = NStepAccumulator(sac_config.n_step, sac_config.gamma)
        self.checkpoint_every = int(checkpoint_every)
        self.observation = None
        self.action = None
        self.episode = 0
        self.episode_reward = 0.0
        self.last_metrics = {}
        self.started = time.perf_counter()

    def _select_action(self, observation):
        if self.agent.environment_steps < self.sac_config.warmup_steps:
            action = np.random.uniform(-1.0, 1.0, size=2).astype(np.float32)
        else:
            action = self.agent.act(observation, deterministic=False)
        return action

    def reset(self, message):
        self.nstep.clear()
        self.observation = {
            "raster": np.asarray(message["raster"], dtype=np.uint8),
            "vector": np.asarray(message["vector"], dtype=np.float32),
            "envelope": np.asarray(message["envelope"], dtype=np.float32),
        }
        self.action = self._select_action(self.observation)
        self.episode_reward = 0.0
        return {"ok": True, "action": self.action.tolist(), "environment_steps": self.agent.environment_steps}

    def transition(self, message):
        if self.observation is None or self.action is None:
            raise RuntimeError("rl_ogm_train_reset is required before a transition")
        next_observation = {
            "raster": np.asarray(message["raster"], dtype=np.uint8),
            "vector": np.asarray(message["vector"], dtype=np.float32),
            "envelope": np.asarray(message["envelope"], dtype=np.float32),
        }
        reward = float(message["reward"])
        ended = bool(message.get("terminated", False) or message.get("truncated", False))
        for item in self.nstep.append(
            RawTransition(self.observation, self.action, reward, next_observation, ended)
        ):
            self.replay.add(**item)
        self.agent.environment_steps += 1
        self.episode_reward += reward
        if (
            len(self.replay) >= self.sac_config.batch_size
            and self.agent.environment_steps >= self.sac_config.warmup_steps
            and self.agent.environment_steps % max(1, int(self.sac_config.update_every)) == 0
        ):
            progress = min(1.0, self.agent.environment_steps / float(max(1, self.sac_config.per_beta_steps)))
            beta = self.sac_config.per_beta_start + progress * (1.0 - self.sac_config.per_beta_start)
            for _ in range(self.sac_config.updates_per_step):
                batch = self.replay.sample(self.sac_config.batch_size, beta)
                metrics = self.agent.update(
                    batch,
                    replay=self.replay,
                    collect_metrics=(self.agent.environment_steps % 1000 == 0),
                )
                if metrics:
                    self.last_metrics = metrics
        if self.checkpoint_every > 0 and self.agent.environment_steps % self.checkpoint_every == 0:
            self.save("step_{:09d}.pt".format(self.agent.environment_steps))
            self.save("latest.pt")
        response = {
            "ok": True,
            "environment_steps": self.agent.environment_steps,
            "update_steps": self.agent.update_steps,
            "episode": self.episode,
            "episode_reward": self.episode_reward,
            "replay": self.replay.storage_stats,
            "metrics": self.last_metrics,
            "elapsed_s": time.perf_counter() - self.started,
        }
        if ended:
            self.episode += 1
            self.observation = None
            self.action = None
            response["action"] = None
            response["episode_done"] = True
        else:
            self.observation = next_observation
            self.action = self._select_action(next_observation)
            response["action"] = self.action.tolist()
            response["episode_done"] = False
        return response

    def save(self, name="latest.pt"):
        path = self.output_dir / name
        self.agent.save(path)
        return str(path)

    def status(self):
        return {
            "ok": True,
            "environment_steps": self.agent.environment_steps,
            "update_steps": self.agent.update_steps,
            "episode": self.episode,
            "device": str(self.agent.device),
            "replay": self.replay.storage_stats,
            "waiting_for_reset": self.observation is None,
        }


def run_carla_remote_training(carla_env, connection, max_environment_steps: int):
    """Drive a CarlaStaticParkingEnv using a connected training worker."""

    completed = 0
    while completed < int(max_environment_steps):
        observation, reset_info = carla_env.reset()
        connection.send(
            {
                "cmd": "rl_ogm_train_reset",
                "raster": observation["raster"],
                "vector": observation["vector"],
                "envelope": observation["envelope"],
                "reset_info": reset_info,
            }
        )
        response = connection.recv()
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "training worker reset failed"))
        action = response["action"]
        while completed < int(max_environment_steps):
            next_observation, reward, terminated, truncated, info = carla_env.step(action)
            connection.send(
                {
                    "cmd": "rl_ogm_train_transition",
                    "raster": next_observation["raster"],
                    "vector": next_observation["vector"],
                    "envelope": next_observation["envelope"],
                    "reward": reward,
                    "terminated": terminated,
                    "truncated": truncated,
                    "info": info,
                }
            )
            response = connection.recv()
            if not response.get("ok"):
                raise RuntimeError(response.get("error", "training worker transition failed"))
            completed = int(response["environment_steps"])
            if terminated or truncated:
                break
            action = response["action"]
    return completed
