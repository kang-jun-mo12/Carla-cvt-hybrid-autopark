"""Five-token Transformer actor and fully independent twin critics."""

from __future__ import annotations

import math
from typing import Dict, Mapping, Tuple

import torch
from torch import nn
from torch.distributions import Normal

from .config import NetworkConfig


TensorDict = Mapping[str, torch.Tensor]


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
        nn.Linear(hidden_dim, output_dim), nn.LayerNorm(output_dim), nn.SiLU(),
    )


def _paper_mlp(input_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, output_dim), nn.Tanh(),
        nn.Linear(output_dim, output_dim),
    )


class _PaperConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(2),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.AvgPool2d(2),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.main(value) + self.shortcut(value)


class _PaperAttentionBlock(nn.Module):
    """The public HOPE attention block (8 heads x 32 dimensions)."""

    def __init__(self, dim: int = 128, heads: int = 8, head_dim: int = 32, mlp_dim: int = 128):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.norm_attention = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, inner * 3, bias=False)
        self.out = nn.Linear(inner, dim)
        self.norm_feedforward = nn.LayerNorm(dim)
        self.feedforward = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.Tanh(), nn.Linear(mlp_dim, dim)
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        normalized = self.norm_attention(value)
        batch, tokens, _ = normalized.shape
        qkv = self.qkv(normalized).reshape(
            batch, tokens, 3, self.heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        query, key, values = qkv.unbind(0)
        weights = torch.softmax(
            torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.head_dim),
            dim=-1,
        )
        attended = torch.matmul(weights, values).transpose(1, 2).reshape(
            batch, tokens, self.heads * self.head_dim
        )
        value = value + self.out(attended)
        return value + self.feedforward(self.norm_feedforward(value))


class BEVEncoder(nn.Module):
    def __init__(self, channels: int, token_dim: int, mode: str = "enhanced"):
        super().__init__()
        self.mode = mode
        if mode == "reference":
            self.features = nn.Sequential(
                _PaperConvBlock(channels, 4),
                _PaperConvBlock(4, 8),
            )
            self.projection = nn.Sequential(
                nn.Flatten(), nn.Linear(8 * 16 * 16, 256), nn.Tanh(),
                nn.Linear(256, token_dim),
            )
            self.pool = None
        else:
            self.features = nn.Sequential(
                nn.Conv2d(channels, 32, 5, stride=2, padding=2), nn.GroupNorm(4, 32), nn.SiLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
                nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
                nn.Conv2d(128, token_dim, 3, stride=2, padding=1), nn.GroupNorm(8, token_dim), nn.SiLU(),
            )
            self.projection = None
            self.pool = nn.AdaptiveAvgPool2d(1)

    def forward_features(self, value: torch.Tensor) -> torch.Tensor:
        return self.features(value.float().div(255.0))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(value)
        if self.projection is not None:
            return self.projection(features)
        assert self.pool is not None
        return self.pool(features).flatten(1)

    def freeze_all(self) -> None:
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def unfreeze_last_stage(self) -> None:
        self.freeze_all()
        if self.mode == "reference":
            for parameter in self.features[-1].parameters():
                parameter.requires_grad_(True)
            for parameter in self.projection.parameters():
                parameter.requires_grad_(True)
            return
        # Final Conv/GroupNorm stage only; earlier semantic edges stay stable.
        for module in self.features[9:12]:
            for parameter in module.parameters():
                parameter.requires_grad_(True)


class StateTokenizer(nn.Module):
    def __init__(self, config: NetworkConfig):
        super().__init__()
        dim = config.token_dim
        self.config = config
        self.bev = BEVEncoder(config.raster_channels, dim, config.mode)
        embed = _paper_mlp if config.mode == "reference" else lambda size, out: _mlp(size, out, out)
        self.lidar = embed(120, dim)
        self.target = embed(config.target_dim, dim)
        self.mask = embed(42, dim)
        self.vehicle = _mlp(config.vehicle_state_dim, dim, dim) if config.mode == "enhanced" else None
        count = config.state_token_count
        self.modality = nn.Parameter(torch.zeros(1, count, dim)) if config.use_modality_embedding else None
        if config.mode == "reference":
            self.transformer = nn.Sequential(*[
                _PaperAttentionBlock(dim, config.transformer_heads, 32, config.transformer_mlp_dim)
                for _ in range(config.transformer_layers)
            ])
        else:
            layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=config.transformer_heads,
                dim_feedforward=config.transformer_mlp_dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                layer, num_layers=config.transformer_layers, enable_nested_tensor=False
            )
        self.normalization = nn.LayerNorm(dim) if config.mode == "enhanced" else nn.Identity()

    def token_inputs(self, observation: TensorDict) -> torch.Tensor:
        tokens = [
            self.bev(observation["bev"]),
            self.lidar(observation["lidar"]),
            self.target(observation["target"]),
            self.mask(observation["action_mask"].flatten(1)),
        ]
        if self.vehicle is not None:
            tokens.append(self.vehicle(observation["vehicle_state"]))
        value = torch.stack(tokens, dim=1)
        return value if self.modality is None else value + self.modality

    def forward(self, observation: TensorDict) -> torch.Tensor:
        return self.normalization(self.transformer(self.token_inputs(observation)))


class SquashedGaussianActor(nn.Module):
    LOG_STD_MIN = -7.0
    LOG_STD_MAX = 1.5

    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.config = config
        self.encoder = StateTokenizer(config)
        flat_dim = config.state_token_count * config.token_dim
        if config.mode == "reference":
            self.head = nn.Sequential(
                nn.Linear(flat_dim, 128), nn.Tanh(), nn.Linear(128, 2), nn.Tanh(),
            )
            self.mean = nn.Identity()
            self.global_log_std = nn.Parameter(torch.zeros(1, 2))
            self.log_std = None
        else:
            self.head = nn.Sequential(
                nn.Linear(flat_dim, config.hidden_dim), nn.LayerNorm(config.hidden_dim), nn.SiLU(),
                nn.Linear(config.hidden_dim, config.hidden_dim), nn.SiLU(),
            )
            self.mean = nn.Linear(config.hidden_dim, 2)
            self.log_std = nn.Linear(config.hidden_dim, 2)
            self.global_log_std = None

    def distribution(self, observation: TensorDict) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.head(self.encoder(observation).flatten(1))
        mean = self.mean(hidden)
        if self.config.mode == "reference":
            assert self.global_log_std is not None
            log_std = self.global_log_std.expand_as(mean)
        else:
            assert self.log_std is not None
            log_std = self.log_std(hidden).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std

    def sample(
        self, observation: TensorDict, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.distribution(observation)
        distribution = Normal(mean, log_std.exp())
        latent = mean if deterministic else distribution.rsample()
        if self.config.mode == "reference":
            action = latent.clamp(-1.0, 1.0)
            return action, distribution.log_prob(action), mean
        action = torch.tanh(latent)
        # Keep each dimension separate so blocked speed entropy can be removed.
        log_probability_per_dim = distribution.log_prob(latent) - torch.log(
            1.0 - action.square() + 1.0e-6
        )
        return action, log_probability_per_dim, torch.tanh(mean)


class QNetwork(nn.Module):
    """One complete state/action Transformer and scalar Q head."""

    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.encoder = StateTokenizer(config)
        self.action_encoder = (
            _paper_mlp(2, config.token_dim)
            if config.mode == "reference"
            else _mlp(2, config.token_dim, config.token_dim)
        )
        token_count = config.state_token_count + 1
        if config.mode == "reference":
            self.action_transformer = nn.Sequential(
                _PaperAttentionBlock(
                    config.token_dim, config.transformer_heads, 32,
                    config.transformer_mlp_dim,
                )
            )
        else:
            layer = nn.TransformerEncoderLayer(
                d_model=config.token_dim,
                nhead=config.transformer_heads,
                dim_feedforward=config.transformer_mlp_dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.action_transformer = nn.TransformerEncoder(
                layer, num_layers=1, enable_nested_tensor=False
            )
        flat_dim = token_count * config.token_dim
        self.head = (
            nn.Sequential(nn.Linear(flat_dim, 128), nn.Tanh(), nn.Linear(128, 1))
            if config.mode == "reference"
            else nn.Sequential(
                nn.Linear(flat_dim, config.hidden_dim), nn.LayerNorm(config.hidden_dim), nn.SiLU(),
                nn.Linear(config.hidden_dim, config.hidden_dim), nn.SiLU(), nn.Linear(config.hidden_dim, 1),
            )
        )

    def forward(self, observation: TensorDict, executed_unit_action: torch.Tensor) -> torch.Tensor:
        state_tokens = (
            self.encoder.token_inputs(observation)
            if self.encoder.config.mode == "reference"
            else self.encoder(observation)
        )
        action_token = self.action_encoder(executed_unit_action).unsqueeze(1)
        features = self.action_transformer(torch.cat((state_tokens, action_token), dim=1)).flatten(1)
        return self.head(features)


class TwinQCritic(nn.Module):
    """Two fully independent encoders, action Transformers and Q heads."""

    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.config = config
        self.q1 = QNetwork(config)
        self.q2 = QNetwork(config)

    def forward(self, observation: TensorDict, executed_unit_action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.q1(observation, executed_unit_action), self.q2(observation, executed_unit_action)

    def minimum(self, observation: TensorDict, action: torch.Tensor) -> torch.Tensor:
        q1, q2 = self(observation, action)
        return torch.minimum(q1, q2)
