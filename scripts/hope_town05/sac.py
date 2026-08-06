"""Shield-aware SAC with twin targets and optional Q-filtered RS cloning."""

from __future__ import annotations

import copy
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Mapping, Tuple

import numpy as np
import torch
from torch import nn

from .config import SystemConfig
from .models import SquashedGaussianActor, TwinQCritic
from .replay import ReplayBatch, StratifiedPrioritizedReplay
from .shield import differentiable_shield_units


class ShieldedSAC:
    def __init__(
        self,
        config: SystemConfig,
        device: str | torch.device | None = None,
        bev_pretrained_checkpoint: str | Path | None = None,
    ):
        self.config = config
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.actor = SquashedGaussianActor(config.network).to(self.device)
        self.critic = TwinQCritic(config.network).to(self.device)
        self.bev_pretraining_active = False
        requested_bev_checkpoint = (
            str(bev_pretrained_checkpoint)
            if bev_pretrained_checkpoint
            else str(config.network.bev_pretrained_checkpoint).strip()
        )
        if requested_bev_checkpoint:
            self._load_pretrained_bev(requested_bev_checkpoint)
            self.bev_pretraining_active = True
        self.target_critic = copy.deepcopy(self.critic).to(self.device).eval()
        for parameter in self.target_critic.parameters():
            parameter.requires_grad_(False)
        optimizer_type = torch.optim.Adam if config.network.mode == "reference" else torch.optim.AdamW
        optimizer_kwargs = {} if config.network.mode == "reference" else {"weight_decay": 1.0e-5}
        self.actor_optimizer = optimizer_type(
            self.actor.parameters(), lr=config.sac.actor_lr, **optimizer_kwargs
        )
        self.critic_optimizer = optimizer_type(
            self.critic.parameters(), lr=config.sac.critic_lr, **optimizer_kwargs
        )
        self.log_alpha = nn.Parameter(
            torch.tensor(np.log(config.sac.initial_alpha), dtype=torch.float32, device=self.device)
        )
        self.alpha_optimizer = torch.optim.Adam((self.log_alpha,), lr=config.sac.alpha_lr)
        self.update_step = 0
        self._apply_bev_finetune_schedule()

    def _trainable_bev_encoders(self):
        return (
            self.actor.encoder.bev,
            self.critic.q1.encoder.bev,
            self.critic.q2.encoder.bev,
        )

    def _load_pretrained_bev(self, checkpoint: str | Path) -> None:
        payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        encoder_state = payload.get("encoder") if isinstance(payload, Mapping) else None
        if not isinstance(encoder_state, Mapping):
            raise ValueError("semantic pretraining checkpoint must contain an 'encoder' state_dict")
        for encoder in self._trainable_bev_encoders():
            encoder.load_state_dict(encoder_state, strict=True)

    def _apply_bev_finetune_schedule(self) -> None:
        if not self.bev_pretraining_active:
            return
        frozen = self.update_step < self.config.network.bev_freeze_updates
        for encoder in self._trainable_bev_encoders():
            if frozen:
                encoder.freeze_all()
            elif self.config.network.bev_unfreeze_last_stage:
                encoder.unfreeze_last_stage()
            else:
                for parameter in encoder.parameters():
                    parameter.requires_grad_(True)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def _autocast(self):
        if self.device.type != "cuda" or not self.config.sac.amp:
            return nullcontext()
        dtype = torch.bfloat16 if self.config.sac.amp_dtype == "bfloat16" else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)

    def _observation_tensors(self, value: Mapping[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        return {
            key: torch.as_tensor(array, device=self.device)
            for key, array in value.items()
        }

    def _reference_masked_action(
        self,
        batch: Mapping[str, torch.Tensor],
        deterministic: bool,
    ) -> torch.Tensor:
        """Original-HOPE-style masked choice over 21x2 action candidates."""

        mean, log_std = self.actor.distribution(batch)
        std = log_std.exp().clamp_min(1.0e-5)
        steering = torch.linspace(1.0, -1.0, 21, device=self.device)
        candidates = torch.cat((
            torch.stack((steering, torch.ones_like(steering)), dim=1),
            torch.stack((steering, -torch.ones_like(steering)), dim=1),
        ), dim=0)
        difference = (candidates.unsqueeze(0) - mean.unsqueeze(1)) / std.unsqueeze(1)
        score = -0.5 * difference.square().sum(dim=2) - log_std.sum(dim=1, keepdim=True)
        mask = batch["action_mask"].reshape(len(mean), -1).clamp_min(0.0)
        valid = mask > 0.0
        # HOPE multiplies the Gaussian candidate probability by the fractional
        # safe-step mask.  In log space this is additive and numerically stable.
        score = (score + torch.log(mask.clamp_min(1.0e-12))).masked_fill(
            ~valid, -torch.inf
        )
        completely_blocked = ~valid.any(dim=1)
        if deterministic:
            indices = score.argmax(dim=1)
        else:
            safe_score = torch.where(
                completely_blocked.unsqueeze(1), torch.zeros_like(score), score
            )
            indices = torch.distributions.Categorical(logits=safe_score).sample()
        action = candidates[indices]
        if completely_blocked.any():
            action = action.clone()
            action[completely_blocked, 0] = mean[completely_blocked, 0]
            action[completely_blocked, 1] = 0.0
        return action

    def act(self, observation: Mapping[str, np.ndarray], deterministic: bool = False) -> np.ndarray:
        batch = {key: torch.as_tensor(value[None], device=self.device) for key, value in observation.items()}
        self.actor.eval()
        with torch.inference_mode(), self._autocast():
            if self.config.network.mode == "reference":
                selected = self._reference_masked_action(batch, deterministic)
            else:
                action, _, mean = self.actor.sample(batch, deterministic=deterministic)
                selected = mean if deterministic else action
        self.actor.train()
        return selected[0].float().cpu().numpy()

    def act_batch(
        self,
        observations: list[Mapping[str, np.ndarray]],
        deterministic: bool = False,
    ) -> np.ndarray:
        if not observations:
            return np.empty((0, 2), dtype=np.float32)
        batch = {
            key: torch.as_tensor(
                np.stack([observation[key] for observation in observations]),
                device=self.device,
            )
            for key in observations[0]
        }
        self.actor.eval()
        with torch.inference_mode(), self._autocast():
            if self.config.network.mode == "reference":
                selected = self._reference_masked_action(batch, deterministic)
            else:
                action, _, mean = self.actor.sample(batch, deterministic=deterministic)
                selected = mean if deterministic else action
        self.actor.train()
        return selected.float().cpu().numpy()

    def _shield_policy(
        self,
        raw_action: torch.Tensor,
        log_probability_per_dim: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.config.network.mode == "reference":
            effective_log_probability = log_probability_per_dim.sum(dim=1, keepdim=True)
            target_entropy = torch.full_like(effective_log_probability, 2.0)
            globally_blocked = action_mask.amax(dim=(1, 2)) <= 0.0
            return raw_action.clamp(-1.0, 1.0), effective_log_probability, target_entropy, globally_blocked
        threshold = self.config.shield.blocked_threshold_mps / max(
            self.config.dynamics.forward_speed_mps,
            self.config.dynamics.reverse_speed_mps,
        )
        safe_action, available, globally_blocked = differentiable_shield_units(
            raw_action, action_mask, threshold
        )
        effective_log_probability = (
            log_probability_per_dim[:, :1]
            + log_probability_per_dim[:, 1:2] * available.float().unsqueeze(1)
        )
        target_entropy = torch.where(
            available.unsqueeze(1),
            torch.full_like(effective_log_probability, 2.0),
            torch.ones_like(effective_log_probability),
        )
        return safe_action, effective_log_probability, target_entropy, globally_blocked

    @staticmethod
    def _weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return (value * weight).sum() / weight.sum().clamp_min(1.0e-6)

    def update(self, replay: StratifiedPrioritizedReplay, beta: float) -> Dict[str, float]:
        self._apply_bev_finetune_schedule()
        batch: ReplayBatch = replay.sample(
            self.config.sac.batch_size, beta, self.config.sac.rs_batch_fraction
        )
        observation = self._observation_tensors(batch.observation)
        next_observation = self._observation_tensors(batch.next_observation)
        action = torch.as_tensor(batch.action, device=self.device)
        reward = torch.as_tensor(batch.reward, device=self.device)
        done = torch.as_tensor(batch.done, device=self.device)
        weights = torch.as_tensor(batch.weights, device=self.device)
        rs_source = torch.as_tensor(batch.rs_source, device=self.device)
        raw_action_valid = torch.as_tensor(batch.raw_action_valid, device=self.device)
        shield_override = torch.as_tensor(batch.shield_override, device=self.device)
        intervention_ratio = torch.as_tensor(batch.intervention_ratio, device=self.device)

        with torch.no_grad(), self._autocast():
            next_raw, next_log_probability_dim, _ = self.actor.sample(next_observation)
            next_action, next_log_probability, _, _ = self._shield_policy(
                next_raw, next_log_probability_dim, next_observation["action_mask"]
            )
            target_q = self.target_critic.minimum(next_observation, next_action)
            target = reward + self.config.sac.gamma * (1.0 - done) * (
                target_q - self.alpha.detach() * next_log_probability
            )

        with self._autocast():
            q1, q2 = self.critic(observation, action)
            td1, td2 = q1 - target, q2 - target
            critic_loss = self._weighted_mean(td1.square() + td2.square(), weights)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.sac.grad_clip)
        self.critic_optimizer.step()

        td_error = 0.5 * (td1.detach().abs() + td2.detach().abs())
        priority_multiplier = (
            1.0
            + 0.50 * batch.shield_override
            + 0.50 * batch.intervention_ratio
            + 0.25 * batch.globally_blocked
        )
        replay.update_priorities(
            batch.indices,
            td_error.float().cpu().numpy(),
            priority_multiplier,
        )

        # Target critics track every critic update. Actor policy delay must not
        # silently reduce the effective Polyak rate.
        with torch.no_grad():
            tau = self.config.sac.tau
            for target_parameter, parameter in zip(
                self.target_critic.parameters(), self.critic.parameters()
            ):
                target_parameter.lerp_(parameter, tau)

        actor_loss = torch.zeros((), device=self.device)
        alpha_loss = torch.zeros((), device=self.device)
        bc_loss = torch.zeros((), device=self.device)
        historical_intervention_loss = torch.zeros((), device=self.device)
        entropy = torch.zeros((), device=self.device)
        if self.update_step % self.config.sac.policy_delay == 0:
            for parameter in self.critic.parameters():
                parameter.requires_grad_(False)
            with self._autocast():
                raw, log_probability_dim, mean = self.actor.sample(observation)
                shielded, log_probability, target_entropy, _ = self._shield_policy(
                    raw, log_probability_dim, observation["action_mask"]
                )
                q_value = self.critic.minimum(observation, shielded)
                actor_loss = (self.alpha.detach() * log_probability - q_value).mean()
                intervention_gate = shield_override * raw_action_valid
                intervention_count = intervention_gate.sum().clamp_min(1.0)
                speed_excess = torch.relu(
                    shielded[:, 1:2].abs() - action[:, 1:2].abs()
                )
                historical_intervention_loss = (
                    speed_excess * intervention_ratio * intervention_gate
                ).sum() / intervention_count

                if self.config.sac.expert_bc_weight > 0.0:
                    mean_safe, _, _, _ = self._shield_policy(
                        mean,
                        torch.zeros_like(log_probability_dim),
                        observation["action_mask"],
                    )
                    with torch.no_grad():
                        q_rs = self.critic.minimum(observation, action)
                        q_actor_mean = self.critic.minimum(observation, mean_safe)
                        q_filter = (q_rs > q_actor_mean).float() * rs_source
                    expert_count = q_filter.sum().clamp_min(1.0)
                    bc_loss = (
                        (mean_safe - action).square().sum(dim=1, keepdim=True) * q_filter
                    ).sum() / expert_count
                total_actor_loss = (
                    actor_loss
                    + self.config.sac.historical_intervention_aux_weight
                    * historical_intervention_loss
                    + self.config.sac.expert_bc_weight * bc_loss
                )
            self.actor_optimizer.zero_grad(set_to_none=True)
            total_actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.sac.grad_clip)
            self.actor_optimizer.step()
            for parameter in self.critic.parameters():
                parameter.requires_grad_(True)

            # Positive target entropy (2 normally, 1 when sampled motion is blocked).
            alpha_loss = (
                self.log_alpha * (-log_probability.detach() - target_entropy.detach())
            ).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
            entropy = -log_probability.detach().mean()

        self.update_step += 1
        return {
            "critic_loss": float(critic_loss.detach().float().cpu()),
            "actor_loss": float(actor_loss.detach().float().cpu()),
            "bc_loss": float(bc_loss.detach().float().cpu()),
            "historical_intervention_loss": float(
                historical_intervention_loss.detach().float().cpu()
            ),
            "alpha_loss": float(alpha_loss.detach().float().cpu()),
            "alpha": float(self.alpha.detach().cpu()),
            "entropy": float(entropy.detach().float().cpu()),
            "q_mean": float((0.5 * (q1 + q2)).detach().mean().float().cpu()),
            "target_mean": float(target.detach().mean().float().cpu()),
            "td_abs": float(td_error.mean().float().cpu()),
        }

    def state_dict(self) -> Dict[str, object]:
        return {
            "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(), "update_step": self.update_step,
            "config": self.config.to_dict(),
            "bev_pretraining_active": self.bev_pretraining_active,
        }

    def load_state_dict(self, value: Mapping[str, object], load_optimizers: bool = True) -> None:
        self.actor.load_state_dict(value["actor"])  # type: ignore[arg-type]
        self.critic.load_state_dict(value["critic"])  # type: ignore[arg-type]
        self.target_critic.load_state_dict(value["target_critic"])  # type: ignore[arg-type]
        self.log_alpha.data.copy_(torch.as_tensor(value["log_alpha"], device=self.device))
        self.update_step = int(value.get("update_step", 0))
        self.bev_pretraining_active = bool(value.get("bev_pretraining_active", False))
        self._apply_bev_finetune_schedule()
        if load_optimizers:
            self.actor_optimizer.load_state_dict(value["actor_optimizer"])  # type: ignore[arg-type]
            self.critic_optimizer.load_state_dict(value["critic_optimizer"])  # type: ignore[arg-type]
            self.alpha_optimizer.load_state_dict(value["alpha_optimizer"])  # type: ignore[arg-type]

    def save(self, path: str | Path, extra: Mapping[str, object] | None = None) -> None:
        payload = self.state_dict()
        payload["extra"] = dict(extra or {})
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
