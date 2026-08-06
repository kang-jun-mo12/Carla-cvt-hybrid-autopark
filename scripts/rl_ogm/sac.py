"""Custom continuous SAC optimized for static high-resolution RL-OGM."""

from __future__ import annotations

import copy
import hashlib
import math
import os
import tempfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .config import SACConfig, ShieldConfig, config_dict
from .model import SquashedGaussianActor, TwinQCritic, random_shift


def _configure_cuda_compiler_runtime() -> None:
    """Keep Windows compiler caches writable and enable fast TF32 matmuls."""
    if os.name == "nt":
        cache_root = Path(
            os.environ.get(
                "RL_OGM_COMPILER_CACHE_DIR",
                str(Path(tempfile.gettempdir()) / "rl_ogm_compiler"),
            )
        )
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_root / "inductor"))
        os.environ.setdefault("TRITON_CACHE_DIR", str(cache_root / "triton"))
    torch.set_float32_matmul_precision("high")


def select_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _optimizer_groups(module, encoder, base_lr: float, encoder_lr_scale: float):
    encoder_parameters = list(encoder.parameters())
    encoder_ids = {id(parameter) for parameter in encoder_parameters}
    head_parameters = [
        parameter for parameter in module.parameters() if id(parameter) not in encoder_ids
    ]
    return [
        {"params": encoder_parameters, "lr": float(base_lr) * float(encoder_lr_scale)},
        {"params": head_parameters, "lr": float(base_lr)},
    ]


class SACAgent:
    def __init__(
        self,
        config: SACConfig = SACConfig(),
        shield: ShieldConfig = ShieldConfig(),
        device: str = "auto",
        pretrained_encoder_path: str = "",
    ):
        self.config = config
        if int(config.update_every) < 1 or int(config.updates_per_step) < 1:
            raise ValueError("update_every and updates_per_step must be positive")
        if int(config.policy_delay) < 1:
            raise ValueError("policy_delay must be positive")
        self.shield_config = shield
        self.device = select_device(device)
        if self.device.type == "cuda":
            _configure_cuda_compiler_runtime()
        bins = int(shield.steering_bins)
        encoder_kwargs = config.transformer_kwargs()
        self.actor = SquashedGaussianActor(
            config.raster_channels,
            config.vector_dim,
            bins,
            config.latent_dim,
            **encoder_kwargs,
        ).to(self.device)
        self.critic = TwinQCritic(
            config.raster_channels,
            config.vector_dim,
            bins,
            config.latent_dim,
            **encoder_kwargs,
        ).to(self.device)
        self.pretrained_encoder_path = ""
        self.pretrained_encoder_sha256 = ""
        if pretrained_encoder_path:
            self.load_pretrained_encoder(pretrained_encoder_path, update_target=False)
        self.target_critic = copy.deepcopy(self.critic).to(self.device).eval()
        for parameter in self.target_critic.parameters():
            parameter.requires_grad_(False)
        self.actor_optimizer = torch.optim.AdamW(
            _optimizer_groups(
                self.actor,
                self.actor.encoder,
                config.actor_lr,
                config.encoder_lr_scale,
            ),
            weight_decay=config.weight_decay,
        )
        self.critic_optimizer = torch.optim.AdamW(
            _optimizer_groups(
                self.critic,
                self.critic.encoder,
                config.critic_lr,
                config.encoder_lr_scale,
            ),
            weight_decay=config.weight_decay,
        )
        self.log_alpha = torch.tensor(
            math.log(0.10), dtype=torch.float32, device=self.device, requires_grad=True
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.alpha_lr)
        self.amp_enabled = bool(config.amp and self.device.type == "cuda")
        amp_dtype = str(config.amp_dtype).lower()
        if amp_dtype not in ("float16", "bfloat16"):
            raise ValueError("amp_dtype must be float16 or bfloat16")
        self.amp_dtype = torch.bfloat16 if amp_dtype == "bfloat16" else torch.float16
        self.grad_scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.amp_enabled and self.amp_dtype == torch.float16,
        )
        self.update_steps = 0
        self.bc_update_steps = 0
        self.environment_steps = 0
        self.compiled = False
        self.compile_error = ""
        triton_available = False
        if config.compile_model and self.device.type == "cuda" and hasattr(torch, "compile"):
            try:
                from torch.utils._triton import has_triton

                triton_available = bool(has_triton())
            except Exception:
                triton_available = False
        if config.compile_model and self.device.type == "cuda" and hasattr(torch, "compile") and triton_available:
            try:
                self.actor = torch.compile(self.actor, mode=config.compile_mode)
                self.critic = torch.compile(self.critic, mode=config.compile_mode)
                self.compiled = True
            except Exception as exc:
                self.compile_error = "{}: {}".format(type(exc).__name__, exc)
                self.compiled = False

    def load_pretrained_encoder(self, path, update_target: bool = True) -> dict:
        """Initialize independent Actor/Critic encoders from one OGM checkpoint."""

        path = Path(path).resolve()
        checkpoint = torch.load(str(path), map_location=self.device, weights_only=False)
        if checkpoint.get("format") != "rl-ogm-encoder-pretrain-v1":
            raise RuntimeError("unsupported RL-OGM encoder pretraining checkpoint")
        expected = {
            "raster_channels": int(self.config.raster_channels),
            "vector_dim": int(self.config.vector_dim),
            "obstacle_dim": int(self.config.obstacle_dim),
            "envelope_bins": int(self.shield_config.steering_bins),
            "latent_dim": int(self.config.latent_dim),
            "network_raster_size": int(self.config.network_raster_size),
            "transformer_dim": int(self.config.transformer_dim),
            "transformer_layers": int(self.config.transformer_layers),
            "transformer_heads": int(self.config.transformer_heads),
            "transformer_token_grid": int(self.config.transformer_token_grid),
        }
        actual = checkpoint.get("encoder_config") or {}
        mismatches = {
            key: (actual.get(key), value)
            for key, value in expected.items()
            if int(actual.get(key, -1)) != int(value)
        }
        if mismatches:
            raise RuntimeError("pretrained encoder architecture mismatch: {}".format(mismatches))
        state = checkpoint["encoder"]
        actor = self.actor._orig_mod if hasattr(self.actor, "_orig_mod") else self.actor
        critic = self.critic._orig_mod if hasattr(self.critic, "_orig_mod") else self.critic
        actor.encoder.load_state_dict(state, strict=True)
        critic.encoder.load_state_dict(state, strict=True)
        if update_target and hasattr(self, "target_critic"):
            self.target_critic.encoder.load_state_dict(state, strict=True)
        self.pretrained_encoder_path = str(path)
        self.pretrained_encoder_sha256 = _sha256_file(path)
        return checkpoint

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def _observation_tensors(self, observation, prefix: str = "") -> Dict[str, torch.Tensor]:
        def value(name, dtype=None):
            tensor = torch.as_tensor(observation[prefix + name], device=self.device)
            if dtype is not None:
                tensor = tensor.to(dtype)
            return tensor

        raster = value("raster")
        vector = value("vector", torch.float32)
        envelope = value("envelope", torch.float32)
        obstacle_distance = value("obstacle_distance", torch.float32)
        if raster.ndim == 3:
            raster = raster.unsqueeze(0)
            vector = vector.unsqueeze(0)
            envelope = envelope.unsqueeze(0)
            obstacle_distance = obstacle_distance.unsqueeze(0)
        return {
            "raster": raster,
            "vector": vector,
            "envelope": envelope,
            "obstacle_distance": obstacle_distance,
        }

    @torch.inference_mode()
    def act(self, observation, deterministic: bool = False) -> np.ndarray:
        self.actor.eval()
        tensors = self._observation_tensors(observation)
        action = self.actor.sample(tensors, deterministic=deterministic)[0]
        self.actor.train()
        if not torch.isfinite(action).all():
            raise FloatingPointError(
                "actor produced a non-finite action at environment step {} "
                "after {} optimizer updates".format(
                    self.environment_steps, self.update_steps
                )
            )
        return action[0].detach().cpu().numpy().astype(np.float32)

    def _soft_update(self) -> None:
        tau = float(self.config.tau)
        with torch.no_grad():
            for target, source in zip(self.target_critic.parameters(), self.critic.parameters()):
                target.mul_(1.0 - tau).add_(source, alpha=tau)

    def behavior_clone(self, expert_batch: dict) -> Dict[str, float]:
        """Supervise the Actor before SAC has a trustworthy Critic."""

        observation = self._observation_tensors(expert_batch)
        target_action = torch.as_tensor(
            expert_batch["action"],
            dtype=torch.float32,
            device=self.device,
        )
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        ):
            _sampled, _logp, policy_mean = self.actor.sample(
                observation,
                deterministic=True,
            )
            element_loss = F.smooth_l1_loss(
                policy_mean,
                target_action,
                reduction="none",
            )
            action_weights = torch.as_tensor(
                [1.0, float(self.config.expert_speed_loss_weight)],
                dtype=element_loss.dtype,
                device=self.device,
            )
            loss = (element_loss * action_weights).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite expert behavior-cloning loss")
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.grad_scaler.scale(loss).backward()
        self.grad_scaler.unscale_(self.actor_optimizer)
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.grad_clip)
        self.grad_scaler.step(self.actor_optimizer)
        self.grad_scaler.update()
        self.bc_update_steps += 1
        return {
            "expert_pretrain_loss": loss.detach().float().item(),
            "expert_pretrain_updates": int(self.bc_update_steps),
        }

    def update(
        self,
        batch: dict,
        replay=None,
        expert_batch: Optional[dict] = None,
        expert_bc_weight: float = 0.0,
        collect_metrics: bool = False,
    ) -> Dict[str, float]:
        observation = self._observation_tensors(batch)
        next_observation = self._observation_tensors(batch, prefix="next_")
        # Raster-only translation is disabled by default because the vector
        # goal and swept-action envelope would otherwise describe a different
        # geometry. It remains an explicit opt-in for controlled ablations.
        if self.config.drq_translation_augmentation:
            observation["raster"] = random_shift(observation["raster"], pad=3)
            next_observation["raster"] = random_shift(next_observation["raster"], pad=3)
        action = torch.as_tensor(batch["action"], dtype=torch.float32, device=self.device)
        reward = torch.as_tensor(batch["reward"], dtype=torch.float32, device=self.device)
        discount = torch.as_tensor(batch["discount"], dtype=torch.float32, device=self.device)
        weights = torch.as_tensor(batch["weights"], dtype=torch.float32, device=self.device)

        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        ):
            with torch.no_grad():
                next_action, next_log_probability, _ = self.actor.sample(next_observation)
                target_q1, target_q2 = self.target_critic(next_observation, next_action)
                target_value = torch.minimum(target_q1, target_q2) - self.alpha.detach() * next_log_probability
                target = reward + discount * target_value

            q1, q2, critic_feature = self.critic(
                observation, action, return_encoded=True
            )
            td1 = q1 - target
            td2 = q2 - target
            critic_loss = (weights * (td1.square() + td2.square())).mean()
        if not torch.isfinite(critic_loss):
            raise FloatingPointError(
                "non-finite critic loss at optimizer update {}".format(
                    self.update_steps
                )
            )
        self.critic_optimizer.zero_grad(set_to_none=True)
        self.grad_scaler.scale(critic_loss).backward()
        self.grad_scaler.unscale_(self.critic_optimizer)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.grad_clip)
        self.grad_scaler.step(self.critic_optimizer)

        actor_updated = self.update_steps % max(1, int(self.config.policy_delay)) == 0
        actor_loss = None
        alpha_loss = None
        bc_loss = None
        if actor_updated:
            for parameter in self.critic.parameters():
                parameter.requires_grad_(False)
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                policy_action, log_probability, _ = self.actor.sample(observation)
                # Reuse the current-state Critic feature from the TD update.
                # It is detached so actor gradients flow only through the Q
                # heads into policy_action, not back into the Critic encoder.
                actor_q1, actor_q2 = self.critic(
                    None,
                    policy_action,
                    encoded=critic_feature.detach(),
                )
                actor_loss = (
                    self.alpha.detach() * log_probability
                    - torch.minimum(actor_q1, actor_q2)
                ).mean()
                if expert_batch is not None and float(expert_bc_weight) > 0.0:
                    expert_observation = self._observation_tensors(expert_batch)
                    expert_action = torch.as_tensor(
                        expert_batch["action"],
                        dtype=torch.float32,
                        device=self.device,
                    )
                    _sampled, _logp, expert_policy_mean = self.actor.sample(
                        expert_observation,
                        deterministic=True,
                    )
                    element_loss = F.smooth_l1_loss(
                        expert_policy_mean,
                        expert_action,
                        reduction="none",
                    )
                    action_weights = torch.as_tensor(
                        [1.0, float(self.config.expert_speed_loss_weight)],
                        dtype=element_loss.dtype,
                        device=self.device,
                    )
                    bc_loss = (element_loss * action_weights).mean()
                    actor_loss = actor_loss + float(expert_bc_weight) * bc_loss
            if not torch.isfinite(actor_loss):
                raise FloatingPointError(
                    "non-finite actor loss at optimizer update {}".format(
                        self.update_steps
                    )
                )
            self.actor_optimizer.zero_grad(set_to_none=True)
            self.grad_scaler.scale(actor_loss).backward()
            self.grad_scaler.unscale_(self.actor_optimizer)
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.grad_clip)
            self.grad_scaler.step(self.actor_optimizer)
            for parameter in self.critic.parameters():
                parameter.requires_grad_(True)

            alpha_loss = -(
                self.log_alpha
                * (log_probability.detach().float() + self.config.target_entropy)
            ).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
        self.grad_scaler.update()

        self._soft_update()
        self.update_steps += 1
        priorities = 0.5 * (td1.detach().abs() + td2.detach().abs()) + 1e-4
        if replay is not None:
            replay.update_priorities(batch["indices"], priorities.squeeze(1).cpu().numpy())
        if not collect_metrics:
            return {}
        metrics = {
            "critic_loss": critic_loss.detach().float().item(),
            "alpha": self.alpha.detach().float().item(),
            "q_mean": torch.minimum(q1, q2).detach().mean().float().item(),
            "target_mean": target.detach().mean().float().item(),
            "td_abs_mean": priorities.detach().mean().float().item(),
            "actor_updated": bool(actor_updated),
        }
        if actor_loss is not None and alpha_loss is not None:
            metrics.update(
                {
                    "actor_loss": actor_loss.detach().float().item(),
                    "alpha_loss": alpha_loss.detach().float().item(),
                    "expert_bc_loss": (
                        bc_loss.detach().float().item()
                        if bc_loss is not None
                        else 0.0
                    ),
                    "expert_bc_weight": float(expert_bc_weight),
                }
            )
        return metrics

    def checkpoint(self) -> dict:
        actor = self.actor._orig_mod if hasattr(self.actor, "_orig_mod") else self.actor
        critic = self.critic._orig_mod if hasattr(self.critic, "_orig_mod") else self.critic
        return {
            "format": "rl-ogm-static-sac-v5-hope-lightweight-ogm-transformer",
            "config": config_dict(self.config),
            "shield_config": config_dict(self.shield_config),
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "grad_scaler": self.grad_scaler.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "environment_steps": int(self.environment_steps),
            "update_steps": int(self.update_steps),
            "bc_update_steps": int(self.bc_update_steps),
            "pretrained_encoder_path": self.pretrained_encoder_path,
            "pretrained_encoder_sha256": self.pretrained_encoder_sha256,
        }

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint(), str(path))

    def load(self, path, load_optimizers: bool = True) -> dict:
        checkpoint = torch.load(str(path), map_location=self.device, weights_only=False)
        if checkpoint.get("format") != "rl-ogm-static-sac-v5-hope-lightweight-ogm-transformer":
            raise RuntimeError(
                "checkpoint is not compatible with the HOPE-style lightweight RL-OGM model"
            )
        actor = self.actor._orig_mod if hasattr(self.actor, "_orig_mod") else self.actor
        critic = self.critic._orig_mod if hasattr(self.critic, "_orig_mod") else self.critic
        actor.load_state_dict(checkpoint["actor"], strict=True)
        critic.load_state_dict(checkpoint["critic"], strict=True)
        self.target_critic.load_state_dict(checkpoint.get("target_critic", checkpoint["critic"]), strict=True)
        if load_optimizers:
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
            self.alpha_optimizer.load_state_dict(checkpoint["alpha_optimizer"])
            if checkpoint.get("grad_scaler"):
                self.grad_scaler.load_state_dict(checkpoint["grad_scaler"])
        self.log_alpha.data.copy_(checkpoint["log_alpha"].to(self.device))
        self.environment_steps = int(checkpoint.get("environment_steps", 0))
        self.update_steps = int(checkpoint.get("update_steps", 0))
        self.bc_update_steps = int(checkpoint.get("bc_update_steps", 0))
        self.pretrained_encoder_path = str(checkpoint.get("pretrained_encoder_path", ""))
        self.pretrained_encoder_sha256 = str(checkpoint.get("pretrained_encoder_sha256", ""))
        return checkpoint

    def load_actor_initialization(self, path) -> dict:
        """Warm-start only the policy; critics, entropy and counters stay new."""

        checkpoint = torch.load(str(path), map_location=self.device, weights_only=False)
        if checkpoint.get("format") != "rl-ogm-static-sac-v5-hope-lightweight-ogm-transformer":
            raise RuntimeError(
                "actor initialization checkpoint is not a compatible RL-OGM model"
            )
        actor = self.actor._orig_mod if hasattr(self.actor, "_orig_mod") else self.actor
        actor.load_state_dict(checkpoint["actor"], strict=True)
        return checkpoint
