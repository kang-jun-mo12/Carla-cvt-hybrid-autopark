"""Python 3.11 inference-worker API for RL-OGM planning."""

from __future__ import annotations

import hashlib
import time
from dataclasses import fields, replace
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from hybrid_astar_8ch_bev import VehicleConfig

from .config import EnvConfig, SACConfig, ShieldConfig
from .contract import StaticOGM, StaticScenario
from .model import SquashedGaussianActor
from .planner import RLOGMPlanner


def _known_kwargs(cls, payload: Dict[str, object]) -> dict:
    names = {item.name for item in fields(cls)}
    return {key: value for key, value in dict(payload or {}).items() if key in names}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


class CachedInferencePolicy:
    def __init__(self, checkpoint_path, device: str = "auto"):
        self.path = Path(checkpoint_path)
        checkpoint = torch.load(str(self.path), map_location="cpu", weights_only=False)
        if checkpoint.get("format") != "rl-ogm-static-sac-v4-pretrained-single-ogm-transformer":
            raise RuntimeError("unsupported RL-OGM checkpoint format")
        self.sac_config = SACConfig(**_known_kwargs(SACConfig, checkpoint.get("config") or {}))
        self.shield_config = ShieldConfig(**_known_kwargs(ShieldConfig, checkpoint.get("shield_config") or {}))
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.actor = SquashedGaussianActor(
            self.sac_config.raster_channels,
            self.sac_config.vector_dim,
            self.shield_config.steering_bins,
            self.sac_config.latent_dim,
            **self.sac_config.transformer_kwargs(),
        )
        self.actor.load_state_dict(checkpoint["actor"], strict=True)
        self.actor.to(self.device).eval()
        self._raster_key = None
        self._raster_feature = None
        self.checkpoint_sha256 = _sha256_file(self.path)
        self.environment_steps = int(checkpoint.get("environment_steps", 0))
        self.update_steps = int(checkpoint.get("update_steps", 0))
        self.pretrained_encoder_sha256 = str(
            checkpoint.get("pretrained_encoder_sha256", "")
        )

    @torch.inference_mode()
    def act(self, observation, deterministic: bool = True):
        raster = np.ascontiguousarray(observation["raster"], dtype=np.uint8)
        key = hashlib.blake2b(raster.tobytes(), digest_size=16).digest()
        if key != self._raster_key:
            tensor = torch.from_numpy(raster).unsqueeze(0).to(self.device, non_blocking=True)
            self._raster_feature = self.actor.encoder.encode_raster(tensor)
            self._raster_key = key
        vector = torch.as_tensor(observation["vector"], device=self.device).float().unsqueeze(0)
        envelope = torch.as_tensor(observation["envelope"], device=self.device).float().unsqueeze(0)
        mean, log_std = self.actor.distribution_from_raster_feature(
            self._raster_feature, vector, envelope
        )
        action = self.actor.sample_distribution(mean, log_std, deterministic=deterministic)[0]
        return action[0].cpu().numpy().astype(np.float32)

    def status(self) -> dict:
        return {
            "checkpoint": str(self.path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "device": str(self.device),
            "environment_steps": self.environment_steps,
            "update_steps": self.update_steps,
            "raster_channels": self.sac_config.raster_channels,
            "steering_bins": self.shield_config.steering_bins,
            "raster_feature_cache": True,
            "pretrained_encoder_sha256": self.pretrained_encoder_sha256,
            "encoder_architecture": self.sac_config.encoder_architecture,
            "transformer_token_grid": self.sac_config.transformer_token_grid,
            "transformer_layers": self.sac_config.transformer_layers,
            "transformer_heads": self.sac_config.transformer_heads,
        }


class RLOGMWorkerAPI:
    def __init__(self, checkpoint_path, device: str = "auto", stochastic_candidates: int = 0):
        self.policy = CachedInferencePolicy(checkpoint_path, device=device)
        self.stochastic_candidates = int(stochastic_candidates)
        self.env_config = EnvConfig(shield=self.policy.shield_config)

    @staticmethod
    def _ogm(message) -> StaticOGM:
        if message.get("ogm_raster") is not None:
            safety = message.get("safety_occupancy")
            return StaticOGM(
                np.asarray(message["ogm_raster"], dtype=np.uint8),
                safety_mask=None if safety is None else np.asarray(safety, dtype=np.uint8),
            )
        return StaticOGM.from_layers(
            np.asarray(message["physical_occupancy"], dtype=np.uint8),
            safety_occupancy=(
                None
                if message.get("safety_occupancy") is None
                else np.asarray(message["safety_occupancy"], dtype=np.uint8)
            ),
            observed_space=(
                None
                if message.get("observed_space") is None
                else np.asarray(message["observed_space"], dtype=np.uint8)
            ),
        )

    def plan(self, message) -> dict:
        started = time.perf_counter()
        vehicle_payload = _known_kwargs(VehicleConfig, message.get("vehicle_config") or {})
        vehicle = VehicleConfig(**vehicle_payload)
        scenario = StaticScenario(
            scenario_id=str(message.get("scenario_id", "live")),
            ogm=self._ogm(message),
            start_rear_pose=tuple(map(float, message["start_rear_pose"][:3])),
            goal_rear_pose=tuple(map(float, message["goal_rear_pose"][:3])),
            goal_polygon=tuple(
                (float(point[0]), float(point[1]))
                for point in (message.get("goal_polygon") or ())
            ),
            start_steer_rad=float(message.get("start_steer_rad", 0.0)),
        )
        planner = RLOGMPlanner(self.policy, vehicle=vehicle, config=self.env_config)
        candidates = int(message.get("stochastic_candidates", self.stochastic_candidates))
        result = planner.plan(scenario, stochastic_candidates=candidates)
        return {
            "ok": True,
            "success": bool(result.success),
            "message": result.message,
            "states": result.states.astype(np.float64).tolist(),
            "metadata": result.metadata,
            "worker_latency_ms": 1000.0 * (time.perf_counter() - started),
            "checkpoint_sha256": self.policy.checkpoint_sha256,
        }

    def status(self) -> dict:
        output = {"ok": True, "available": True}
        output.update(self.policy.status())
        return output
