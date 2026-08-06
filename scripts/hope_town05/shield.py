"""Differentiable Action-Mask shield plus exact post-validation."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from .config import SystemConfig
from .contracts import ActionCommand, KinematicState, ParkingScene, ShieldResult
from .dynamics import RateLimitedBicycle
from .geometry import PolygonCollisionWorld
from .vehicle import TeslaModel3Spec


def conservative_directional_limits(
    steering_unit: torch.Tensor,
    action_mask: torch.Tensor,
) -> torch.Tensor:
    """Take the lower adjacent [forward, reverse] certified capacities."""

    bins = action_mask.shape[-1]
    position = (steering_unit.clamp(-1.0, 1.0) + 1.0) * 0.5 * (bins - 1)
    lower = position.floor().long().clamp(0, bins - 1)
    upper = (lower + 1).clamp(0, bins - 1)
    low_value = torch.gather(action_mask, 2, lower[:, None, None].expand(-1, 2, 1)).squeeze(-1)
    high_value = torch.gather(action_mask, 2, upper[:, None, None].expand(-1, 2, 1)).squeeze(-1)
    # Conservative envelope: linear interpolation can exceed the lower of
    # two neighbouring certified capacities and increases validator overrides.
    return torch.minimum(low_value, high_value)


def differentiable_shield_units(
    raw_unit_action: torch.Tensor,
    action_mask: torch.Tensor,
    blocked_threshold_unit: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply directional speed capacities without breaking actor gradients."""

    if raw_unit_action.ndim != 2 or raw_unit_action.shape[1] != 2:
        raise ValueError("raw action must be [B,2]")
    if action_mask.ndim != 3 or action_mask.shape[1] != 2:
        raise ValueError("action mask must be [B,2,S]")
    steering = raw_unit_action[:, 0].clamp(-1.0, 1.0)
    requested_speed = raw_unit_action[:, 1].clamp(-1.0, 1.0)
    limits = conservative_directional_limits(steering, action_mask)
    forward = torch.relu(requested_speed) * limits[:, 0]
    reverse = torch.relu(-requested_speed) * limits[:, 1]
    safe_speed = forward - reverse
    selected_limit = torch.where(requested_speed >= 0.0, limits[:, 0], limits[:, 1])
    motion_available = selected_limit > float(blocked_threshold_unit)
    globally_blocked = action_mask.amax(dim=(1, 2)) <= float(blocked_threshold_unit)
    return torch.stack((steering, safe_speed), dim=1), motion_available, globally_blocked


class SafetyShield:
    def __init__(
        self,
        config: SystemConfig,
        vehicle: TeslaModel3Spec,
        dynamics: RateLimitedBicycle,
    ):
        self.config = config
        self.vehicle = vehicle
        self.dynamics = dynamics

    def _to_command(self, unit_action: np.ndarray) -> ActionCommand:
        steer = float(np.clip(unit_action[0], -1.0, 1.0)) * self.vehicle.max_steer_rad
        speed_unit = float(np.clip(unit_action[1], -1.0, 1.0))
        speed = speed_unit * (
            self.config.dynamics.forward_speed_mps
            if speed_unit >= 0.0 else self.config.dynamics.reverse_speed_mps
        )
        return ActionCommand(steer, speed, self.config.dynamics.decision_dt_s)

    def apply(
        self,
        raw_unit_action: np.ndarray,
        action_mask: np.ndarray,
        scene: ParkingScene,
        state: KinematicState,
        world: PolygonCollisionWorld | None = None,
    ) -> ShieldResult:
        raw = np.asarray(raw_unit_action, dtype=np.float32).reshape(2)
        mask = np.asarray(action_mask, dtype=np.float32).reshape(2, -1)
        threshold = self.config.shield.blocked_threshold_mps / max(
            self.config.dynamics.forward_speed_mps,
            self.config.dynamics.reverse_speed_mps,
        )
        with torch.no_grad():
            safe_tensor, available_tensor, blocked_tensor = differentiable_shield_units(
                torch.from_numpy(raw[None]), torch.from_numpy(mask[None]), threshold
            )
        safe_units = safe_tensor[0].cpu().numpy()
        differentiable_command = self._to_command(safe_units)
        world = world or PolygonCollisionWorld(
            scene, self.vehicle, self.config.shield.obstacle_margin_m
        )

        executed = differentiable_command
        rollout = self.dynamics.rollout(state, executed)
        collision = world.check_rollout(rollout)
        if not collision.valid and abs(executed.signed_target_speed_mps) > 0.0:
            sign = 1.0 if executed.signed_target_speed_mps >= 0.0 else -1.0
            low, high = 0.0, abs(executed.signed_target_speed_mps)
            best_rollout = self.dynamics.rollout(
                state, ActionCommand(executed.target_steering_rad, 0.0, executed.duration_s)
            )
            best_result = world.check_rollout(best_rollout)
            for _ in range(self.config.shield.speed_search_iterations):
                middle = 0.5 * (low + high)
                candidate = ActionCommand(executed.target_steering_rad, sign * middle, executed.duration_s)
                candidate_rollout = self.dynamics.rollout(state, candidate)
                candidate_result = world.check_rollout(candidate_rollout)
                if candidate_result.valid:
                    low = middle
                    best_rollout, best_result = candidate_rollout, candidate_result
                else:
                    high = middle
            executed = ActionCommand(executed.target_steering_rad, sign * low, executed.duration_s)
            rollout, collision = best_rollout, best_result

        executed_units = np.asarray(
            [
                executed.target_steering_rad / self.vehicle.max_steer_rad,
                executed.signed_target_speed_mps / (
                    self.config.dynamics.forward_speed_mps
                    if executed.signed_target_speed_mps >= 0.0 else self.config.dynamics.reverse_speed_mps
                ),
            ], dtype=np.float32,
        )
        intervention = float(np.linalg.norm(executed_units - raw) / np.sqrt(8.0))
        return ShieldResult(
            raw_unit_action=raw,
            differentiable_command=differentiable_command,
            executed_command=executed,
            rollout=rollout,
            shield_override=bool(np.linalg.norm(executed_units - raw) > 1.0e-5),
            motion_available_for_sample=bool(available_tensor.item()),
            globally_blocked=bool(blocked_tensor.item()),
            intervention_ratio=float(np.clip(intervention, 0.0, 1.0)),
            min_clearance_m=collision.min_clearance_m,
        )
