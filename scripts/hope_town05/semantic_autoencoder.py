"""Semantic BEV autoencoder used to initialize every policy/Q encoder."""

from __future__ import annotations

import torch
from torch import nn

from .models import BEVEncoder


SEMANTIC_CLASS_NAMES = (
    "background", "drivable", "obstacle", "goal", "ego", "history"
)


class SemanticBEVAutoencoder(nn.Module):
    def __init__(self, input_channels: int = 3, token_dim: int = 128, mode: str = "enhanced"):
        super().__init__()
        self.mode = mode
        self.encoder = BEVEncoder(input_channels, token_dim, mode)
        if mode == "reference":
            self.decoder = nn.Sequential(
                nn.Linear(token_dim, 8 * 16 * 16), nn.Tanh(),
                nn.Unflatten(1, (8, 16, 16)),
                nn.ConvTranspose2d(8, 16, 4, stride=2, padding=1), nn.Tanh(),
                nn.ConvTranspose2d(16, len(SEMANTIC_CLASS_NAMES), 4, stride=2, padding=1),
            )
        else:
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(token_dim, 128, 4, stride=2, padding=1),
                nn.GroupNorm(8, 128), nn.SiLU(),
                nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
                nn.GroupNorm(8, 64), nn.SiLU(),
                nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
                nn.GroupNorm(4, 32), nn.SiLU(),
                nn.ConvTranspose2d(32, len(SEMANTIC_CLASS_NAMES), 4, stride=2, padding=1),
            )

    def forward(self, bev_uint8: torch.Tensor) -> torch.Tensor:
        encoded = (
            self.encoder(bev_uint8)
            if self.mode == "reference"
            else self.encoder.forward_features(bev_uint8)
        )
        return self.decoder(encoded)
