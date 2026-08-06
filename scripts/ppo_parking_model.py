#!/usr/bin/env python3
"""Cross-attention policy components for constrained-parking PPO.

The paper publishes the feature topology (ego query, obstacle keys/values,
target feature concatenation) but not hidden widths.  The defaults below are
explicit reproduction choices and are serialized with every checkpoint.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except ImportError:  # Keep the CARLA Python 3.7 process import-safe.
    torch = None
    nn = None


def require_torch():
    if torch is None:
        raise ImportError(
            "ppo_parking_model requires PyTorch; use the Python 3.11 training "
            "environment or the future PPO planner sidecar"
        )


if nn is not None:

    class _MLP(nn.Module):
        def __init__(self, input_dim, hidden_dim, output_dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(int(input_dim), int(hidden_dim)),
                nn.ReLU(),
                nn.Linear(int(hidden_dim), int(output_dim)),
                nn.ReLU(),
            )

        def forward(self, value):
            return self.net(value)


    class PaperParkingFeatureExtractor(nn.Module):
        """Figure 3 cross-attention feature extractor."""

        def __init__(
            self,
            ego_dim=4,
            target_dim=4,
            obstacle_dim=2,
            hidden_dim=128,
            attention_dim=128,
            attention_heads=4,
            features_dim=256,
        ):
            super().__init__()
            self.features_dim = int(features_dim)
            self.ego_encoder = _MLP(ego_dim, hidden_dim, attention_dim)
            self.target_encoder = _MLP(target_dim, hidden_dim, attention_dim)
            self.obstacle_encoder = _MLP(obstacle_dim, hidden_dim, attention_dim)
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=int(attention_dim),
                num_heads=int(attention_heads),
                batch_first=True,
            )
            self.output = nn.Sequential(
                nn.Linear(2 * int(attention_dim), int(features_dim)),
                nn.ReLU(),
                nn.Linear(int(features_dim), int(features_dim)),
                nn.ReLU(),
            )

        def forward(self, observation):
            ego = observation["ego"].float()
            target = observation["target"].float()
            obstacles = observation["obstacles"].float()
            obstacle_mask = observation["obstacle_mask"].float() > 0.5
            if ego.ndim == 1:
                ego = ego.unsqueeze(0)
                target = target.unsqueeze(0)
                obstacles = obstacles.unsqueeze(0)
                obstacle_mask = obstacle_mask.unsqueeze(0)

            # MultiheadAttention cannot consume an all-masked row.  An empty
            # scene gets one zero-valued sentinel point, still distinguishable
            # through its zero mask in exported diagnostics.
            safe_mask = obstacle_mask.clone()
            empty = ~safe_mask.any(dim=1)
            if torch.any(empty):
                safe_mask[empty, 0] = True
                obstacles = obstacles.clone()
                obstacles[empty, 0, :] = 0.0

            query = self.ego_encoder(ego).unsqueeze(1)
            keys_values = self.obstacle_encoder(obstacles)
            attended, _weights = self.cross_attention(
                query,
                keys_values,
                keys_values,
                key_padding_mask=~safe_mask,
                need_weights=False,
            )
            target_feature = self.target_encoder(target)
            fused = torch.cat((attended.squeeze(1), target_feature), dim=-1)
            return self.output(fused)


    class PaperChunkActorCritic(nn.Module):
        """Standalone actor/critic used for smoke tests and export.

        Stable Baselines3 owns the actor and value heads during PPO training;
        this module mirrors the final tensor contract for TorchScript/ONNX and
        sidecar inference.
        """

        def __init__(self, chunk_length=4, action_count=8, **extractor_kwargs):
            super().__init__()
            self.chunk_length = int(chunk_length)
            self.action_count = int(action_count)
            self.extractor = PaperParkingFeatureExtractor(**extractor_kwargs)
            features_dim = int(self.extractor.features_dim)
            self.actor = nn.Linear(
                features_dim,
                self.chunk_length * self.action_count,
            )
            self.critic = nn.Linear(features_dim, 1)

        def forward(self, observation):
            features = self.extractor(observation)
            logits = self.actor(features).reshape(
                (-1, self.chunk_length, self.action_count)
            )
            value = self.critic(features)
            return logits, value


else:

    class PaperParkingFeatureExtractor(object):
        def __init__(self, *args, **kwargs):
            require_torch()


    class PaperChunkActorCritic(object):
        def __init__(self, *args, **kwargs):
            require_torch()


# Stable Baselines3 is optional until the dedicated PPO environment is
# installed.  Defining the adapter conditionally keeps compile/tests usable.
try:
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
except ImportError:
    BaseFeaturesExtractor = None


if BaseFeaturesExtractor is not None and nn is not None:

    class SB3PaperParkingFeatureExtractor(BaseFeaturesExtractor):
        def __init__(
            self,
            observation_space,
            features_dim=256,
            hidden_dim=128,
            attention_dim=128,
            attention_heads=4,
        ):
            super().__init__(observation_space, int(features_dim))
            self.paper_extractor = PaperParkingFeatureExtractor(
                hidden_dim=hidden_dim,
                attention_dim=attention_dim,
                attention_heads=attention_heads,
                features_dim=features_dim,
            )

        def forward(self, observations):
            return self.paper_extractor(observations)


else:

    class SB3PaperParkingFeatureExtractor(object):
        def __init__(self, *args, **kwargs):
            if BaseFeaturesExtractor is None:
                raise ImportError(
                    "SB3PaperParkingFeatureExtractor requires stable-baselines3"
                )
            require_torch()

