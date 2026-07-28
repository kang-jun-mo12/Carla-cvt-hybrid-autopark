#!/usr/bin/env python
"""Small dependency-light Soft Actor-Critic implementation for residual control."""

from __future__ import print_function

import copy
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


LOG_STD_MIN = -5.0
LOG_STD_MAX = 1.5


def _mlp(input_dim, hidden_dims, output_dim):
    layers = []
    previous = int(input_dim)
    for width in hidden_dims:
        layers.extend([nn.Linear(previous, int(width)), nn.ReLU()])
        previous = int(width)
    layers.append(nn.Linear(previous, int(output_dim)))
    return nn.Sequential(*layers)


class SquashedGaussianActor(nn.Module):
    def __init__(self, observation_dim, action_dim=2, hidden_dims=(256, 256)):
        super(SquashedGaussianActor, self).__init__()
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.trunk = _mlp(self.observation_dim, hidden_dims, hidden_dims[-1])
        self.mean = nn.Linear(hidden_dims[-1], self.action_dim)
        self.log_std = nn.Linear(hidden_dims[-1], self.action_dim)

    def distribution(self, observation):
        hidden = self.trunk(observation)
        mean = self.mean(hidden)
        log_std = torch.clamp(self.log_std(hidden), -5.0, 1.5)
        return mean, log_std

    def sample(self, observation):
        mean, log_std = self.distribution(observation)
        std = log_std.exp()
        noise = torch.randn_like(mean)
        pre_tanh = mean + noise * std
        action = torch.tanh(pre_tanh)
        log_prob = -0.5 * (
            noise.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi)
        )
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        log_prob -= torch.log(1.0 - action.pow(2) + 1e-6).sum(
            dim=-1, keepdim=True
        )
        return action, log_prob, torch.tanh(mean)

    def forward(self, observation):
        mean, _ = self.distribution(observation)
        return torch.tanh(mean)


class TwinQCritic(nn.Module):
    def __init__(self, observation_dim, action_dim=2, hidden_dims=(256, 256)):
        super(TwinQCritic, self).__init__()
        input_dim = int(observation_dim) + int(action_dim)
        self.q1 = _mlp(input_dim, hidden_dims, 1)
        self.q2 = _mlp(input_dim, hidden_dims, 1)

    def forward(self, observation, action):
        features = torch.cat((observation, action), dim=-1)
        return self.q1(features), self.q2(features)


class ReplayBuffer(object):
    def __init__(self, capacity, observation_dim, action_dim=2, seed=7):
        self.capacity = int(capacity)
        self.observations = np.zeros(
            (self.capacity, int(observation_dim)), dtype=np.float32
        )
        self.next_observations = np.zeros_like(self.observations)
        self.actions = np.zeros((self.capacity, int(action_dim)), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)
        self.position = 0
        self.size = 0
        self.random = np.random.RandomState(int(seed))

    def add(self, observation, action, reward, next_observation, done):
        index = self.position
        self.observations[index] = np.asarray(observation, dtype=np.float32)
        self.actions[index] = np.asarray(action, dtype=np.float32)
        self.rewards[index, 0] = float(reward)
        self.next_observations[index] = np.asarray(next_observation, dtype=np.float32)
        self.dones[index, 0] = float(bool(done))
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, batch_size, device):
        indices = self.random.randint(0, self.size, size=int(batch_size))
        return tuple(
            torch.as_tensor(array[indices], device=device)
            for array in (
                self.observations,
                self.actions,
                self.rewards,
                self.next_observations,
                self.dones,
            )
        )


class SACAgent(object):
    def __init__(
        self,
        observation_dim,
        action_dim=2,
        hidden_dims=(256, 256),
        learning_rate=3e-4,
        discount=0.99,
        target_tau=0.005,
        target_entropy=None,
        device="auto",
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(int(value) for value in hidden_dims)
        self.discount = float(discount)
        self.target_tau = float(target_tau)
        self.target_entropy = (
            -float(self.action_dim)
            if target_entropy is None
            else float(target_entropy)
        )
        self.actor = SquashedGaussianActor(
            self.observation_dim,
            self.action_dim,
            self.hidden_dims,
        ).to(self.device)
        self.critic = TwinQCritic(
            self.observation_dim,
            self.action_dim,
            self.hidden_dims,
        ).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        for parameter in self.target_critic.parameters():
            parameter.requires_grad_(False)
        self.log_alpha = torch.tensor(
            math.log(0.15),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=float(learning_rate)
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=float(learning_rate)
        )
        self.alpha_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=float(learning_rate)
        )
        self.updates = 0

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def act(self, observation, deterministic=False):
        observation = torch.as_tensor(
            np.asarray(observation, dtype=np.float32),
            device=self.device,
        ).reshape(1, -1)
        with torch.no_grad():
            if deterministic:
                action = self.actor(observation)
            else:
                action = self.actor.sample(observation)[0]
        return action.cpu().numpy()[0].astype(np.float32)

    def update(self, replay, batch_size=256):
        observation, action, reward, next_observation, done = replay.sample(
            batch_size, self.device
        )
        with torch.no_grad():
            next_action, next_log_prob, _ = self.actor.sample(next_observation)
            next_q1, next_q2 = self.target_critic(next_observation, next_action)
            next_value = torch.minimum(next_q1, next_q2) - self.alpha * next_log_prob
            target_q = reward + (1.0 - done) * self.discount * next_value

        q1, q2 = self.critic(observation, action)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        sampled_action, log_prob, _ = self.actor.sample(observation)
        sampled_q1, sampled_q2 = self.critic(observation, sampled_action)
        actor_loss = (self.alpha.detach() * log_prob - torch.minimum(sampled_q1, sampled_q2)).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss = -(
            self.log_alpha * (log_prob.detach() + self.target_entropy)
        ).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            for target, source in zip(
                self.target_critic.parameters(), self.critic.parameters()
            ):
                target.mul_(1.0 - self.target_tau).add_(
                    source, alpha=self.target_tau
                )
        self.updates += 1
        return {
            "critic_loss": float(critic_loss.detach().cpu()),
            "actor_loss": float(actor_loss.detach().cpu()),
            "alpha_loss": float(alpha_loss.detach().cpu()),
            "alpha": float(self.alpha.detach().cpu()),
        }

    def checkpoint_dict(self, metadata=None):
        return {
            "format": "dynamic_avoidance_sac_v1",
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "hidden_dims": self.hidden_dims,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "updates": int(self.updates),
            "metadata": dict(metadata or {}),
        }

    def save(self, path, metadata=None):
        directory = os.path.dirname(os.path.abspath(path))
        if directory and not os.path.isdir(directory):
            os.makedirs(directory)
        torch.save(self.checkpoint_dict(metadata), path)

    @classmethod
    def load(cls, path, device="auto", load_optimizers=False):
        map_location = (
            "cuda" if device == "auto" and torch.cuda.is_available() else
            "cpu" if device == "auto" else device
        )
        with open(path, "rb") as handle:
            checkpoint = torch.load(
                handle,
                map_location=map_location,
                weights_only=False,
            )
        agent = cls(
            checkpoint["observation_dim"],
            checkpoint.get("action_dim", 2),
            checkpoint.get("hidden_dims", (256, 256)),
            device=device,
        )
        agent.actor.load_state_dict(checkpoint["actor"])
        agent.critic.load_state_dict(checkpoint["critic"])
        agent.target_critic.load_state_dict(checkpoint["target_critic"])
        with torch.no_grad():
            agent.log_alpha.copy_(checkpoint["log_alpha"].to(agent.device))
        agent.updates = int(checkpoint.get("updates", 0))
        if load_optimizers:
            agent.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
            agent.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
            agent.alpha_optimizer.load_state_dict(checkpoint["alpha_optimizer"])
        return agent, checkpoint.get("metadata", {})

    def export_actor(self, path):
        directory = os.path.dirname(os.path.abspath(path))
        if directory and not os.path.isdir(directory):
            os.makedirs(directory)
        actor = copy.deepcopy(self.actor).to("cpu").eval()
        scripted = torch.jit.script(actor)
        scripted.save(path)


def seed_everything(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
