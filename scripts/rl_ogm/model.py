"""Spatial CNN-Transformer OGM encoder, SAC actor, and twin Q critics."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(channels: int) -> int:
    for value in (32, 16, 8, 4, 2):
        if channels % value == 0:
            return value
    return 1


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.skip = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.GroupNorm(_groups(out_channels), out_channels),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = F.silu(self.norm1(self.conv1(x)), inplace=True)
        x = self.norm2(self.conv2(x))
        return F.silu(x + residual, inplace=True)


def _sincos_2d_position(grid_size: int, dimension: int) -> torch.Tensor:
    """Fixed metric 2-D positional encoding for a square OGM token grid."""

    if dimension % 4 != 0:
        raise ValueError("transformer dimension must be divisible by four")
    axis_dim = dimension // 4
    frequency = torch.arange(axis_dim, dtype=torch.float32)
    frequency = 1.0 / (10000.0 ** (frequency / max(1, axis_dim - 1)))
    coordinates = torch.linspace(-1.0, 1.0, grid_size, dtype=torch.float32)
    rows, cols = torch.meshgrid(coordinates, coordinates, indexing="ij")
    x = cols.reshape(-1, 1) * frequency.reshape(1, -1)
    y = rows.reshape(-1, 1) * frequency.reshape(1, -1)
    return torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=1).unsqueeze(0)


class SpatialSelfAttention(nn.Module):
    """Multi-head attention backed by PyTorch fused SDPA/FlashAttention."""

    def __init__(self, dimension: int, heads: int, dropout: float):
        super().__init__()
        if dimension % heads != 0:
            raise ValueError("transformer dimension must be divisible by head count")
        self.heads = int(heads)
        self.head_dim = int(dimension // heads)
        self.qkv = nn.Linear(dimension, 3 * dimension, bias=True)
        self.projection = nn.Linear(dimension, dimension)
        self.dropout = float(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, count, dimension = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, count, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attended = attended.transpose(1, 2).reshape(batch, count, dimension)
        return self.projection(attended)


class TransformerBlock(nn.Module):
    """Pre-norm residual Transformer block with fused spatial attention."""

    def __init__(self, dimension: int, heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        hidden = int(round(float(dimension) * float(mlp_ratio)))
        self.norm1 = nn.LayerNorm(dimension)
        self.attention = SpatialSelfAttention(dimension, heads, dropout)
        self.norm2 = nn.LayerNorm(dimension)
        self.mlp = nn.Sequential(
            nn.Linear(dimension, hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(hidden, dimension),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens + self.dropout(self.attention(self.norm1(tokens)))
        return tokens + self.dropout(self.mlp(self.norm2(tokens)))


class PaperOGMTokenizer(nn.Module):
    """The public HOPE image branch: 64x64 input and two tiny CNN blocks."""

    def __init__(self, channels: int, token_dim: int, raster_size: int = 64):
        super().__init__()
        self.raster_size = int(raster_size)
        self.conv1 = nn.Conv2d(channels, 4, 3, padding=1)
        self.skip1 = nn.Conv2d(channels, 4, 1)
        self.conv2 = nn.Conv2d(4, 8, 3, padding=1)
        self.skip2 = nn.Conv2d(4, 8, 1)
        flattened = 8 * (self.raster_size // 4) * (self.raster_size // 4)
        self.projection = nn.Sequential(
            nn.Linear(flattened, 256),
            nn.Tanh(),
            nn.Linear(256, token_dim),
        )

    @staticmethod
    def _block(x: torch.Tensor, conv: nn.Module, skip: nn.Module) -> torch.Tensor:
        return F.max_pool2d(torch.tanh(conv(x)), 2) + F.avg_pool2d(skip(x), 2)

    def forward(self, raster: torch.Tensor) -> torch.Tensor:
        value = raster.float().div(255.0) if raster.dtype == torch.uint8 else raster.float()
        if value.shape[-2:] != (self.raster_size, self.raster_size):
            value = F.interpolate(
                value,
                size=(self.raster_size, self.raster_size),
                mode="nearest",
            )
        value = self._block(value, self.conv1, self.skip1)
        value = self._block(value, self.conv2, self.skip2)
        return self.projection(value.flatten(1)).unsqueeze(1)


class ObservationEncoder(nn.Module):
    """Fuse HOPE's OGM, obstacle, target/state and action-mask modalities."""

    def __init__(
        self,
        raster_channels: int,
        vector_dim: int,
        envelope_bins: int,
        latent_dim: int = 128,
        obstacle_dim: int = 120,
        network_raster_size: int = 64,
        transformer_dim: int = 128,
        transformer_layers: int = 1,
        transformer_heads: int = 8,
        transformer_mlp_ratio: float = 1.0,
        transformer_dropout: float = 0.0,
        transformer_token_grid: int = 1,
    ):
        super().__init__()
        self.token_dim = int(transformer_dim)
        if int(transformer_token_grid) != 1:
            raise ValueError("HOPE encoder uses exactly one OGM modality token")
        self.token_grid = 1
        self.obstacle_dim = int(obstacle_dim)
        self.raster = PaperOGMTokenizer(
            raster_channels,
            self.token_dim,
            int(network_raster_size),
        )
        self.state_token = nn.Sequential(
            nn.Linear(vector_dim, self.token_dim),
            nn.Tanh(),
            nn.Linear(self.token_dim, self.token_dim),
        )
        self.obstacle_token = nn.Sequential(
            nn.Linear(self.obstacle_dim, self.token_dim),
            nn.Tanh(),
            nn.Linear(self.token_dim, self.token_dim),
        )
        self.envelope_token = nn.Sequential(
            nn.Linear(2 * envelope_bins, self.token_dim),
            nn.Tanh(),
            nn.Linear(self.token_dim, self.token_dim),
        )
        self.view_embedding = nn.Parameter(torch.zeros(1, 4, self.token_dim))
        self.transformer = nn.ModuleList(
            [
                TransformerBlock(
                    self.token_dim,
                    int(transformer_heads),
                    float(transformer_mlp_ratio),
                    float(transformer_dropout),
                )
                for _ in range(int(transformer_layers))
            ]
        )
        self.final_norm = nn.LayerNorm(self.token_dim)
        self.fusion = nn.Sequential(
            nn.Linear(4 * self.token_dim, 128),
            nn.Tanh(),
            nn.Linear(128, latent_dim),
            nn.Tanh(),
        )
        nn.init.trunc_normal_(self.view_embedding, std=0.02)

    @property
    def spatial_token_count(self) -> int:
        return self.token_grid * self.token_grid

    def encode_raster(self, raster: torch.Tensor) -> torch.Tensor:
        """Return cacheable spatial tokens before state-conditioned attention."""

        return self.raster(raster)

    def forward_with_raster_feature(
        self,
        raster_feature: torch.Tensor,
        vector: torch.Tensor,
        envelope: torch.Tensor,
        obstacle_distance: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.conditioned_tokens(
            raster_feature,
            vector,
            envelope,
            obstacle_distance,
        )
        return self.pool_conditioned_tokens(tokens)

    def conditioned_tokens(
        self,
        raster_feature: torch.Tensor,
        vector: torch.Tensor,
        envelope: torch.Tensor,
        obstacle_distance: torch.Tensor,
    ) -> torch.Tensor:
        """Return the four fused modality tokens after one attention layer."""

        if raster_feature.ndim != 3 or raster_feature.shape[1:] != (
            self.spatial_token_count,
            self.token_dim,
        ):
            raise ValueError(
                "raster feature must be [B, {}, {}], got {}".format(
                    self.spatial_token_count,
                    self.token_dim,
                    tuple(raster_feature.shape),
                )
            )
        if obstacle_distance.ndim != 2 or obstacle_distance.shape[1] != self.obstacle_dim:
            raise ValueError(
                "obstacle_distance must be [B, {}], got {}".format(
                    self.obstacle_dim,
                    tuple(obstacle_distance.shape),
                )
            )
        state_token = self.state_token(vector.float()).unsqueeze(1)
        obstacle_token = self.obstacle_token(obstacle_distance.float()).unsqueeze(1)
        envelope_token = self.envelope_token(envelope.float().flatten(1)).unsqueeze(1)
        tokens = torch.cat(
            (obstacle_token, state_token, envelope_token, raster_feature),
            dim=1,
        )
        tokens = tokens + self.view_embedding.to(dtype=tokens.dtype)
        for block in self.transformer:
            tokens = block(tokens)
        return self.final_norm(tokens)

    def pool_conditioned_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool already-conditioned tokens into the downstream latent."""

        expected = (4, self.token_dim)
        if tokens.ndim != 3 or tokens.shape[1:] != expected:
            raise ValueError(
                "conditioned tokens must be [B, {}, {}], got {}".format(
                    expected[0], expected[1], tuple(tokens.shape)
                )
            )
        return self.fusion(tokens.flatten(1))

    def forward(self, observation: Dict[str, torch.Tensor]) -> torch.Tensor:
        spatial_tokens = self.encode_raster(observation["raster"])
        return self.forward_with_raster_feature(
            spatial_tokens,
            observation["vector"],
            observation["envelope"],
            observation["obstacle_distance"],
        )


class SquashedGaussianActor(nn.Module):
    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 1.5

    def __init__(
        self,
        raster_channels: int,
        vector_dim: int,
        envelope_bins: int,
        latent_dim: int = 512,
        **encoder_kwargs,
    ):
        super().__init__()
        self.encoder = ObservationEncoder(
            raster_channels, vector_dim, envelope_bins, latent_dim, **encoder_kwargs
        )
        self.trunk = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(inplace=True),
            nn.Linear(latent_dim, 256),
            nn.SiLU(inplace=True),
        )
        self.mean = nn.Linear(256, 2)
        self.log_std = nn.Linear(256, 2)
        self._reset_output()

    def _reset_output(self) -> None:
        nn.init.uniform_(self.mean.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.mean.bias)
        nn.init.uniform_(self.log_std.weight, -1e-3, 1e-3)
        nn.init.constant_(self.log_std.bias, -1.0)

    def distribution(self, observation: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(self.encoder(observation))
        return self._distribution_from_hidden(hidden)

    def distribution_from_raster_feature(
        self,
        raster_feature: torch.Tensor,
        vector: torch.Tensor,
        envelope: torch.Tensor,
        obstacle_distance: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder.forward_with_raster_feature(
            raster_feature,
            vector,
            envelope,
            obstacle_distance,
        )
        return self._distribution_from_hidden(self.trunk(encoded))

    def _distribution_from_hidden(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean(hidden)
        log_std = self.log_std(hidden).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std

    @staticmethod
    def sample_distribution(mean: torch.Tensor, log_std: torch.Tensor, deterministic: bool = False):
        std = log_std.exp()
        pre_tanh = mean if deterministic else mean + std * torch.randn_like(mean)
        action = torch.tanh(pre_tanh)
        if deterministic:
            log_probability = torch.zeros((len(action), 1), dtype=action.dtype, device=action.device)
        else:
            gaussian = -0.5 * (((pre_tanh - mean) / std).pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
            log_probability = gaussian.sum(dim=1, keepdim=True)
            log_probability -= torch.log(1.0 - action.pow(2) + 1e-6).sum(dim=1, keepdim=True)
        return action, log_probability, torch.tanh(mean)

    def sample(self, observation: Dict[str, torch.Tensor], deterministic: bool = False):
        mean, log_std = self.distribution(observation)
        return self.sample_distribution(mean, log_std, deterministic=deterministic)

    def forward(self, observation: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.sample(observation, deterministic=True)[0]


class TwinQCritic(nn.Module):
    def __init__(
        self,
        raster_channels: int,
        vector_dim: int,
        envelope_bins: int,
        latent_dim: int = 512,
        **encoder_kwargs,
    ):
        super().__init__()
        self.encoder = ObservationEncoder(
            raster_channels, vector_dim, envelope_bins, latent_dim, **encoder_kwargs
        )

        def head():
            return nn.Sequential(
                nn.Linear(latent_dim + 2, latent_dim),
                nn.LayerNorm(latent_dim),
                nn.SiLU(inplace=True),
                nn.Linear(latent_dim, 256),
                nn.SiLU(inplace=True),
                nn.Linear(256, 1),
            )

        self.q1 = head()
        self.q2 = head()

    def encode(self, observation: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encoder(observation)

    def q_from_encoded(self, encoded: torch.Tensor, action: torch.Tensor):
        value = torch.cat((encoded, action.float()), dim=1)
        return self.q1(value), self.q2(value)

    def forward(
        self,
        observation: Optional[Dict[str, torch.Tensor]],
        action: torch.Tensor,
        encoded: Optional[torch.Tensor] = None,
        return_encoded: bool = False,
    ):
        if encoded is None:
            if observation is None:
                raise ValueError("observation is required when encoded feature is omitted")
            encoded = self.encode(observation)
        q1, q2 = self.q_from_encoded(encoded, action)
        if return_encoded:
            return q1, q2, encoded
        return q1, q2


def random_shift(raster: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """DrQ-style translation augmentation without changing metric scale."""

    if pad <= 0:
        return raster
    batch, channels, height, width = raster.shape
    value = raster.float().div(255.0) if raster.dtype == torch.uint8 else raster.float()
    padded = F.pad(value, (pad, pad, pad, pad), mode="replicate")
    padded_size = height + 2 * pad
    eps = 1.0 / float(padded_size)
    base = torch.arange(height, device=raster.device, dtype=torch.float32)
    base = -1.0 + eps + 2.0 * base / float(padded_size)
    base_y, base_x = torch.meshgrid(base, base, indexing="ij")
    grid = torch.stack((base_x, base_y), dim=-1).unsqueeze(0).repeat(batch, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, (batch, 1, 1, 2), device=raster.device)
    shift = shift.float() * (2.0 / float(padded_size))
    grid = grid + shift
    return F.grid_sample(padded, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
