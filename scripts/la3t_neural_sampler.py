#!/usr/bin/env python3
"""Neural sampling distribution used by the learned LA3T* preparation.

The network consumes the frozen epoch-34 eight-channel target BEV and predicts
a distribution over useful RRT* samples.  Collision checking and vehicle
kinematics remain the responsibility of the planner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


FORMAT = "la3t_neural_sampler_v1"
BEV_CHANNELS = 8
BEV_SIZE = 200
BEV_X_MIN = -10.0
BEV_X_MAX = 10.0
BEV_Y_MIN = -10.0
BEV_Y_MAX = 10.0
OUTPUT_SIZE = 50
YAW_BINS = 36
REAR_AXLE_X_M = -1.386417


def wrap_pi(value):
    return (np.asarray(value) + math.pi) % (2.0 * math.pi) - math.pi


def native_path(value: str) -> str:
    value = str(value)
    if value.startswith("/mnt/") and len(value) > 7:
        return value[5].upper() + ":/" + value[7:]
    return value


def unpack_epoch34_bev(packed: np.ndarray) -> np.ndarray:
    """Unpack ``[8, 200, 25]`` uint8 input into float32 ``[8,200,200]``."""
    packed = np.asarray(packed)
    if packed.shape != (BEV_CHANNELS, BEV_SIZE, BEV_SIZE // 8):
        raise ValueError("unexpected packed BEV shape {}".format(packed.shape))
    return np.unpackbits(
        packed,
        axis=-1,
        count=BEV_SIZE,
        bitorder="big",
    ).astype(np.float32, copy=False)


def trajectory_waypoints_in_current_ego(
    actor_xy: np.ndarray,
    actor_yaw_rad: np.ndarray,
    reverse: np.ndarray,
    current_index: int,
    waypoint_count: int = 32,
    max_path_length_m: float = 20.0,
    rear_axle_x_m: float = REAR_AXLE_X_M,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Resample the remaining rear-axle trajectory in the current actor frame.

    Returned waypoint columns are ``x, y, sin(yaw), cos(yaw), direction``.
    The current BEV is actor-centred, so the first rear-axle x is normally
    about -1.386 m rather than zero.
    """
    actor_xy = np.asarray(actor_xy, dtype=np.float64).reshape((-1, 2))
    yaw = np.asarray(actor_yaw_rad, dtype=np.float64).reshape((-1,))
    reverse = np.asarray(reverse, dtype=np.bool_).reshape((-1,))
    if not (len(actor_xy) == len(yaw) == len(reverse)):
        raise ValueError("trajectory arrays have different lengths")
    if not 0 <= int(current_index) < len(actor_xy):
        raise IndexError(current_index)
    waypoint_count = max(2, int(waypoint_count))

    rear_world = actor_xy + np.stack(
        [rear_axle_x_m * np.cos(yaw), rear_axle_x_m * np.sin(yaw)],
        axis=1,
    )
    segment = np.linalg.norm(np.diff(rear_world, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment)))
    start_distance = float(cumulative[int(current_index)])
    end_distance = min(
        float(cumulative[-1]),
        start_distance + max(0.1, float(max_path_length_m)),
    )
    remaining_length = max(0.0, end_distance - start_distance)
    query = np.linspace(start_distance, end_distance, waypoint_count)
    upper = np.searchsorted(cumulative, query, side="left")
    upper = np.clip(upper, int(current_index), len(actor_xy) - 1)
    lower = np.maximum(int(current_index), upper - 1)
    denom = cumulative[upper] - cumulative[lower]
    ratio = np.zeros_like(query)
    good = denom > 1e-8
    ratio[good] = (query[good] - cumulative[lower[good]]) / denom[good]
    world = rear_world[lower] + ratio[:, None] * (
        rear_world[upper] - rear_world[lower]
    )

    unwrapped = np.unwrap(yaw)
    sampled_yaw = unwrapped[lower] + ratio * (
        unwrapped[upper] - unwrapped[lower]
    )
    nearest = np.where(ratio < 0.5, lower, upper)
    direction = np.where(reverse[nearest], -1.0, 1.0)

    origin = actor_xy[int(current_index)]
    delta = world - origin[None, :]
    current_yaw = float(yaw[int(current_index)])
    c, s = math.cos(current_yaw), math.sin(current_yaw)
    ego_x = c * delta[:, 0] + s * delta[:, 1]
    ego_y = -s * delta[:, 0] + c * delta[:, 1]
    relative_yaw = wrap_pi(sampled_yaw - current_yaw)
    waypoints = np.stack(
        [
            ego_x,
            ego_y,
            np.sin(relative_yaw),
            np.cos(relative_yaw),
            direction,
        ],
        axis=1,
    ).astype(np.float32)
    valid = (
        (waypoints[:, 0] >= BEV_X_MIN)
        & (waypoints[:, 0] < BEV_X_MAX)
        & (waypoints[:, 1] >= BEV_Y_MIN)
        & (waypoints[:, 1] < BEV_Y_MAX)
    )
    return waypoints, valid.astype(np.uint8), remaining_length


def rasterize_waypoints(
    waypoints: np.ndarray,
    valid: np.ndarray,
    output_size: int = OUTPUT_SIZE,
    yaw_bins: int = YAW_BINS,
    sigma_cells: float = 0.85,
) -> Dict[str, np.ndarray]:
    """Create heatmap and conditional yaw/direction labels."""
    waypoints = np.asarray(waypoints, dtype=np.float32).reshape((-1, 5))
    valid = np.asarray(valid, dtype=np.bool_).reshape((-1,))
    size = int(output_size)
    heatmap = np.zeros((size, size), dtype=np.float32)
    class_mask = np.zeros((size, size), dtype=np.uint8)
    yaw_target = np.zeros((size, size), dtype=np.int64)
    direction_target = np.zeros((size, size), dtype=np.int64)
    resolution = (BEV_X_MAX - BEV_X_MIN) / float(size)
    radius = max(1, int(math.ceil(2.0 * float(sigma_cells))))

    for point, is_valid in zip(waypoints, valid):
        if not is_valid:
            continue
        row = int(math.floor((BEV_X_MAX - float(point[0])) / resolution))
        col = int(math.floor((float(point[1]) - BEV_Y_MIN) / resolution))
        if not (0 <= row < size and 0 <= col < size):
            continue
        relative_yaw = math.atan2(float(point[2]), float(point[3]))
        yaw_class = int(
            math.floor((relative_yaw + math.pi) / (2.0 * math.pi) * yaw_bins)
        ) % int(yaw_bins)
        class_mask[row, col] = 1
        yaw_target[row, col] = yaw_class
        direction_target[row, col] = 1 if float(point[4]) >= 0.0 else 0
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                rr, cc = row + dr, col + dc
                if 0 <= rr < size and 0 <= cc < size:
                    value = math.exp(
                        -0.5 * float(dr * dr + dc * dc)
                        / max(1e-6, float(sigma_cells) ** 2)
                    )
                    heatmap[rr, cc] = max(heatmap[rr, cc], value)
    return {
        "heatmap": heatmap,
        "class_mask": class_mask,
        "yaw_target": yaw_target,
        "direction_target": direction_target,
    }


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        groups = max(1, min(8, int(out_channels) // 4))
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, value):
        return self.net(value)


class LA3TNeuralSampler(nn.Module):
    """Small U-Net that predicts learned RRT* sample states at 0.4 m/cell."""
    def __init__(
        self,
        in_channels: int = BEV_CHANNELS,
        base_channels: int = 32,
        yaw_bins: int = YAW_BINS,
    ):
        super().__init__()
        base = int(base_channels)
        self.yaw_bins = int(yaw_bins)
        self.enc1 = ConvBlock(in_channels, base, stride=2)       # 200 -> 100
        self.enc2 = ConvBlock(base, base * 2, stride=2)          # 100 -> 50
        self.enc3 = ConvBlock(base * 2, base * 4, stride=2)      # 50 -> 25
        self.decoder = ConvBlock(base * 4 + base * 2, base * 2)
        self.path_head = nn.Conv2d(base * 2, 1, 1)
        self.yaw_head = nn.Conv2d(base * 2, self.yaw_bins, 1)
        self.direction_head = nn.Conv2d(base * 2, 2, 1)
        self.confidence_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base * 4, base * 2),
            nn.SiLU(inplace=True),
            nn.Linear(base * 2, 1),
        )

    def forward(self, bev):
        if bev.ndim != 4 or bev.shape[1] != BEV_CHANNELS:
            raise ValueError("expected [B,8,H,W] BEV, got {}".format(tuple(bev.shape)))
        enc1 = self.enc1(bev)
        enc2 = self.enc2(enc1)
        enc3 = self.enc3(enc2)
        up = F.interpolate(enc3, size=enc2.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.decoder(torch.cat([up, enc2], dim=1))
        return {
            "path_logits": self.path_head(decoded),
            "yaw_logits": self.yaw_head(decoded),
            "direction_logits": self.direction_head(decoded),
            "confidence_logit": self.confidence_head(enc3).squeeze(-1),
        }


@dataclass
class SamplerLossWeights:
    path_positive: float = 12.0
    dice: float = 1.0
    yaw: float = 0.30
    direction: float = 0.20
    confidence: float = 0.10


def sampler_loss(outputs, batch, weights: Optional[SamplerLossWeights] = None):
    weights = weights or SamplerLossWeights()
    target = batch["heatmap"].float().unsqueeze(1)
    logits = outputs["path_logits"]
    positive = torch.as_tensor(weights.path_positive, device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=positive)
    probability = torch.sigmoid(logits)
    intersection = (probability * target).sum(dim=(1, 2, 3))
    denominator = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice_per_sample = (2.0 * intersection + 1.0) / (denominator + 1.0)
    dice_loss = 1.0 - dice_per_sample.mean()

    mask = batch["class_mask"].bool()
    if bool(mask.any()):
        yaw_logits = outputs["yaw_logits"].permute(0, 2, 3, 1)[mask]
        direction_logits = outputs["direction_logits"].permute(0, 2, 3, 1)[mask]
        yaw_loss = F.cross_entropy(yaw_logits, batch["yaw_target"].long()[mask])
        direction_loss = F.cross_entropy(
            direction_logits,
            batch["direction_target"].long()[mask],
        )
        yaw_accuracy = (
            yaw_logits.argmax(dim=1) == batch["yaw_target"].long()[mask]
        ).float().mean()
        direction_accuracy = (
            direction_logits.argmax(dim=1)
            == batch["direction_target"].long()[mask]
        ).float().mean()
    else:
        yaw_loss = logits.sum() * 0.0
        direction_loss = logits.sum() * 0.0
        yaw_accuracy = logits.new_tensor(0.0)
        direction_accuracy = logits.new_tensor(0.0)

    confidence_target = dice_per_sample.detach().clamp(0.0, 1.0)
    confidence_loss = F.binary_cross_entropy_with_logits(
        outputs["confidence_logit"], confidence_target
    )
    total = (
        bce
        + float(weights.dice) * dice_loss
        + float(weights.yaw) * yaw_loss
        + float(weights.direction) * direction_loss
        + float(weights.confidence) * confidence_loss
    )
    metrics = {
        "loss": total.detach(),
        "path_bce": bce.detach(),
        "dice": dice_per_sample.mean().detach(),
        "yaw_accuracy": yaw_accuracy.detach(),
        "direction_accuracy": direction_accuracy.detach(),
        "confidence_mae": (
            torch.sigmoid(outputs["confidence_logit"]) - confidence_target
        ).abs().mean().detach(),
    }
    return total, metrics


def checkpoint_payload(model, config: dict, epoch: int, metrics: dict) -> dict:
    return {
        "format": FORMAT,
        "epoch": int(epoch),
        "config": dict(config),
        "metrics": dict(metrics),
        "model_state": model.state_dict(),
        "input_contract": {
            "bev_channels": BEV_CHANNELS,
            "bev_size": BEV_SIZE,
            "bev_range_m": [BEV_X_MIN, BEV_X_MAX, BEV_Y_MIN, BEV_Y_MAX],
            "output_size": OUTPUT_SIZE,
            "yaw_bins": YAW_BINS,
            "source": "frozen CVT epoch34 targetbev8 cache",
        },
    }
