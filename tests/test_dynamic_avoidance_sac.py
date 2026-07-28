import os
import sys
import tempfile

import numpy as np
import torch


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from dynamic_avoidance_sac import ReplayBuffer, SACAgent  # noqa: E402
from dynamic_avoidance_training_env import DynamicParkingResidualEnv  # noqa: E402


def test_training_environment_matches_live_contract():
    env = DynamicParkingResidualEnv(seed=11, max_steps=20)
    observation = env.reset()
    assert observation.shape == (env.observation_dim,)
    next_observation, reward, done, info = env.step(env.expert_action())
    assert next_observation.shape == observation.shape
    assert np.isfinite(reward)
    assert isinstance(done, bool)
    assert "collision" in info


def test_training_environment_can_match_pedestrian_only_live_tracker():
    env = DynamicParkingResidualEnv(
        seed=19,
        max_steps=20,
        obstacle_classes=("pedestrian",),
    )
    for _ in range(20):
        env.reset()
        assert all(
            item["class_name"] == "pedestrian"
            for item in env._tracks()
        )


def test_sac_update_and_exported_actor():
    env = DynamicParkingResidualEnv(seed=13, max_steps=12)
    agent = SACAgent(env.observation_dim, env.action_dim, hidden_dims=(32, 32), device="cpu")
    replay = ReplayBuffer(128, env.observation_dim, env.action_dim)
    observation = env.reset()
    for _ in range(40):
        action = env.expert_action()
        next_observation, reward, done, _ = env.step(action)
        replay.add(observation, action, reward, next_observation, done)
        observation = env.reset() if done else next_observation
    metrics = agent.update(replay, batch_size=16)
    assert np.isfinite(metrics["critic_loss"])
    action = agent.act(observation, deterministic=True)
    assert action.shape == (2,)
    assert np.all(action >= -1.0) and np.all(action <= 1.0)

    with tempfile.TemporaryDirectory() as directory:
        actor_path = os.path.join(directory, "actor.ts")
        agent.export_actor(actor_path)
        actor = torch.jit.load(actor_path, map_location="cpu")
        output = actor(torch.as_tensor(observation).reshape(1, -1))
        assert tuple(output.shape) == (1, 2)
