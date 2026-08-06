"""Planning-aware pretraining for the paper-style single-channel OGM encoder."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EnvConfig, SACConfig, ShieldConfig
from .env import StaticParkingEnv
from .model import ObservationEncoder
from .procedural import CURRICULUM, ProceduralParkingSampler


DATASET_FORMAT = "rl-ogm-planning-pretrain-dataset-v1"
CHECKPOINT_FORMAT = "rl-ogm-encoder-pretrain-v1"


def encoder_config(config: SACConfig, shield: ShieldConfig) -> Dict[str, object]:
    return {
        "raster_channels": int(config.raster_channels),
        "vector_dim": int(config.vector_dim),
        "obstacle_dim": int(config.obstacle_dim),
        "envelope_bins": int(shield.steering_bins),
        "latent_dim": int(config.latent_dim),
        "network_raster_size": int(config.network_raster_size),
        "transformer_dim": int(config.transformer_dim),
        "transformer_layers": int(config.transformer_layers),
        "transformer_heads": int(config.transformer_heads),
        "transformer_mlp_ratio": float(config.transformer_mlp_ratio),
        "transformer_dropout": float(config.transformer_dropout),
        "transformer_token_grid": int(config.transformer_token_grid),
    }


def _adaptive_mean(array: np.ndarray, output_size: int) -> np.ndarray:
    """Exact area means for a non-divisible square output grid."""

    value = np.asarray(array, dtype=np.float32)
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError("adaptive pooling expects a square 2-D array")
    size = int(value.shape[0])
    edges = np.rint(np.linspace(0, size, int(output_size) + 1)).astype(np.int64)
    integral = np.pad(value.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    lo = edges[:-1]
    hi = edges[1:]
    sums = (
        integral[hi[:, None], hi[None, :]]
        - integral[lo[:, None], hi[None, :]]
        - integral[hi[:, None], lo[None, :]]
        + integral[lo[:, None], lo[None, :]]
    )
    area = (hi - lo)[:, None] * (hi - lo)[None, :]
    return sums / np.maximum(area, 1)


def _physical_clearance(physical: np.ndarray, resolution: float) -> np.ndarray:
    try:
        import cv2

        free = np.asarray(~np.asarray(physical, dtype=bool), dtype=np.uint8)
        return (
            cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            .astype(np.float32)
            * float(resolution)
        )
    except Exception:
        from .collision import fast_distance_transform

        return fast_distance_transform(physical, resolution)


def _path_length(states: np.ndarray) -> float:
    rows = np.asarray(states, dtype=np.float64)
    if len(rows) < 2:
        return 0.0
    return float(np.hypot(np.diff(rows[:, 0]), np.diff(rows[:, 1])).sum())


def _valid_shard(path: Path, expected_count: int) -> bool:
    try:
        with np.load(str(path), allow_pickle=False) as payload:
            return (
                payload["rasters"].shape == (int(expected_count), 1, 200, 200)
                and payload["vectors"].shape == (int(expected_count), 16)
                and payload["obstacle_distances"].shape == (int(expected_count), 120)
                and payload["occupancy_tokens"].shape[0] == int(expected_count)
            )
    except Exception:
        return False


def _generate_shard(task: dict) -> dict:
    output = Path(task["output"])
    count = int(task["count"])
    if output.exists() and _valid_shard(output, count):
        return {"file": output.name, "count": count, "skipped": True}

    seed = int(task["seed"])
    rng = np.random.default_rng(seed + 177)
    no_auto_connector = EnvConfig(connector_min_decisions=10 ** 9)
    sampler = ProceduralParkingSampler(
        seed=seed,
        parking_map_path=task.get("parking_map_path") or None,
        env_config=no_auto_connector,
    )
    env = StaticParkingEnv(config=no_auto_connector)
    token_grid = int(task["token_grid"])
    token_count = token_grid * token_grid

    rasters = np.empty((count, 1, 200, 200), dtype=np.uint8)
    vectors = np.empty((count, 16), dtype=np.float32)
    envelopes = np.empty((count, 2, no_auto_connector.shield.steering_bins), dtype=np.float16)
    obstacle_distances = np.empty(
        (count, no_auto_connector.shield.obstacle_ray_bins), dtype=np.float16
    )
    occupancy_tokens = np.empty((count, token_count), dtype=np.uint8)
    clearance_tokens = np.empty((count, token_count), dtype=np.uint8)
    connector_success = np.empty((count,), dtype=np.uint8)
    connector_cost = np.zeros((count,), dtype=np.float16)
    connector_action = np.zeros((count, 2), dtype=np.float16)
    stages = np.empty((count,), dtype=np.uint8)

    direct_count = 0
    for index in range(count):
        # Uniform difficulty prevents the representation from collapsing onto
        # easy near-goal geometry before SAC curriculum learning begins.
        stage = int(rng.integers(0, len(CURRICULUM)))
        scenario = sampler.sample(stage)
        observation, _ = env.reset(scenario)
        connector = env.try_connector(commit=False)
        physical = scenario.ogm.physical
        clearance = _physical_clearance(physical, scenario.ogm.grid.resolution)

        rasters[index] = observation["raster"]
        vectors[index] = observation["vector"]
        envelopes[index] = observation["envelope"].astype(np.float16)
        obstacle_distances[index] = observation["obstacle_distance"].astype(np.float16)
        occupancy_tokens[index] = np.rint(
            255.0 * _adaptive_mean(physical, token_grid)
        ).clip(0, 255).astype(np.uint8).reshape(-1)
        clearance_tokens[index] = np.rint(
            255.0
            * np.clip(
                _adaptive_mean(clearance, token_grid)
                / float(scenario.ogm.grid.clearance_clip_m),
                0.0,
                1.0,
            )
        ).astype(np.uint8).reshape(-1)
        connector_success[index] = np.uint8(connector.success)
        stages[index] = np.uint8(stage)
        if connector.success:
            direct_count += 1
            connector_cost[index] = np.float16(
                np.clip(_path_length(connector.states) / 20.0, 0.0, 1.0)
            )
            if len(connector.states) >= 2:
                connector_action[index, 0] = np.float16(
                    np.clip(
                        float(connector.states[1, 4]) / max(1e-6, env.vehicle.max_steer),
                        -1.0,
                        1.0,
                    )
                )
                connector_action[index, 1] = np.float16(
                    1.0 if float(connector.states[1, 3]) >= 0.0 else -1.0
                )

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(output),
        rasters=rasters,
        vectors=vectors,
        envelopes=envelopes,
        obstacle_distances=obstacle_distances,
        occupancy_tokens=occupancy_tokens,
        clearance_tokens=clearance_tokens,
        connector_success=connector_success,
        connector_cost=connector_cost,
        connector_action=connector_action,
        stages=stages,
    )
    return {
        "file": output.name,
        "count": count,
        "direct_connector_count": int(direct_count),
        "skipped": False,
    }


def prepare_dataset(
    output_dir,
    scenes: int,
    shard_size: int,
    workers: int,
    seed: int,
    parking_map_path: str = "",
    token_grid: int = 1,
) -> Path:
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    scenes = max(1, int(scenes))
    shard_size = max(1, int(shard_size))
    shard_count = int(math.ceil(scenes / float(shard_size)))
    tasks = []
    offset = 0
    for shard_index in range(shard_count):
        count = min(shard_size, scenes - offset)
        tasks.append(
            {
                "output": str(output / "shard_{:05d}.npz".format(shard_index)),
                "count": count,
                "seed": int(seed) + 104729 * shard_index,
                "parking_map_path": parking_map_path,
                "token_grid": int(token_grid),
            }
        )
        offset += count

    started = time.perf_counter()
    results = []
    if int(workers) <= 1:
        for task in tasks:
            result = _generate_shard(task)
            results.append(result)
            print(json.dumps({"type": "dataset_shard", **result}), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as executor:
            futures = {executor.submit(_generate_shard, task): task for task in tasks}
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(json.dumps({"type": "dataset_shard", **result}), flush=True)

    results.sort(key=lambda item: item["file"])
    manifest = {
        "format": DATASET_FORMAT,
        "scenes": int(sum(item["count"] for item in results)),
        "seed": int(seed),
        "token_grid": int(token_grid),
        "parking_map_path": str(parking_map_path or "auto"),
        "elapsed_s": time.perf_counter() - started,
        "shards": results,
    }
    manifest_path = output / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps({"type": "dataset_complete", **manifest}), flush=True)
    return manifest_path


class PlanningAwarePretrainer(nn.Module):
    """Denoise geometry and predict RS reachability with the deployment encoder."""

    def __init__(self, config: SACConfig, shield: ShieldConfig):
        super().__init__()
        kwargs = config.transformer_kwargs()
        self.encoder = ObservationEncoder(
            config.raster_channels,
            config.vector_dim,
            shield.steering_bins,
            config.latent_dim,
            **kwargs,
        )
        token_dim = int(config.transformer_dim)
        latent_dim = int(config.latent_dim)
        self.occupancy_head = nn.Linear(token_dim, 1)
        self.clearance_head = nn.Linear(token_dim, 1)
        self.connector_head = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.SiLU(inplace=True), nn.Linear(256, 1)
        )
        self.cost_head = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.SiLU(inplace=True), nn.Linear(256, 1)
        )
        self.action_head = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.SiLU(inplace=True), nn.Linear(256, 2), nn.Tanh()
        )

    def forward(
        self,
        raster,
        vector,
        envelope,
        obstacle_distance,
        mask_ratio: float = 0.55,
    ):
        batch, _channels, height, width = raster.shape
        grid = int(self.encoder.token_grid)
        token_mask = torch.rand((batch, 1, grid, grid), device=raster.device) < float(mask_ratio)
        pixel_mask = F.interpolate(
            token_mask.float(), size=(height, width), mode="nearest"
        ).bool()
        corrupted = raster.clone()
        corrupted = torch.where(
            pixel_mask,
            torch.full_like(corrupted, 127),
            corrupted,
        )
        # Small binary corruption makes the tokenizer robust to LiDAR speckle
        # without breaking the vector/raster geometry as translation would.
        speckle = (torch.rand((batch, 1, height, width), device=raster.device) < 0.002) & (~pixel_mask)
        flipped = torch.where(corrupted >= 200, torch.zeros_like(corrupted), torch.full_like(corrupted, 255))
        corrupted = torch.where(speckle, flipped, corrupted)

        raster_feature = self.encoder.encode_raster(corrupted)
        tokens = self.encoder.conditioned_tokens(
            raster_feature,
            vector,
            envelope,
            obstacle_distance,
        )
        latent = self.encoder.pool_conditioned_tokens(tokens)
        spatial = tokens[:, 3:4]
        return {
            "occupancy_logits": self.occupancy_head(spatial).squeeze(-1),
            "clearance": torch.sigmoid(self.clearance_head(spatial).squeeze(-1)),
            "connector_logits": self.connector_head(latent).squeeze(-1),
            "cost": torch.sigmoid(self.cost_head(latent).squeeze(-1)),
            "action": self.action_head(latent),
            "token_mask": token_mask.flatten(1).float(),
        }


def _batch_loss(model: PlanningAwarePretrainer, batch: dict, mask_ratio: float):
    output = model(
        batch["raster"],
        batch["vector"],
        batch["envelope"],
        batch["obstacle_distance"],
        mask_ratio=mask_ratio,
    )
    occupancy = batch["occupancy_tokens"]
    clearance = batch["clearance_tokens"]
    token_weight = 0.15 + 0.85 * output["token_mask"]
    occupancy_weight = token_weight * (1.0 + 3.0 * occupancy)
    occupancy_raw = F.binary_cross_entropy_with_logits(
        output["occupancy_logits"], occupancy, reduction="none"
    )
    occupancy_loss = (occupancy_raw * occupancy_weight).sum() / occupancy_weight.sum().clamp_min(1.0)
    clearance_raw = F.smooth_l1_loss(output["clearance"], clearance, reduction="none")
    clearance_loss = (clearance_raw * token_weight).sum() / token_weight.sum().clamp_min(1.0)
    connector_loss = F.binary_cross_entropy_with_logits(
        output["connector_logits"], batch["connector_success"]
    )
    positive = batch["connector_success"] > 0.5
    if positive.any():
        cost_loss = F.smooth_l1_loss(output["cost"][positive], batch["connector_cost"][positive])
        action_loss = F.smooth_l1_loss(output["action"][positive], batch["connector_action"][positive])
    else:
        cost_loss = output["cost"].sum() * 0.0
        action_loss = output["action"].sum() * 0.0
    total = (
        occupancy_loss
        + 0.75 * clearance_loss
        + 0.75 * connector_loss
        + 0.25 * cost_loss
        + 0.25 * action_loss
    )
    prediction = output["connector_logits"] >= 0.0
    target = positive
    return total, {
        "loss": total.detach(),
        "occupancy_loss": occupancy_loss.detach(),
        "clearance_loss": clearance_loss.detach(),
        "connector_loss": connector_loss.detach(),
        "cost_loss": cost_loss.detach(),
        "action_loss": action_loss.detach(),
        "connector_correct": (prediction == target).float().sum().detach(),
        "connector_count": torch.tensor(float(len(target)), device=total.device),
        "occupancy_abs": (torch.sigmoid(output["occupancy_logits"]) - occupancy).abs().mean().detach(),
        "clearance_abs": (output["clearance"] - clearance).abs().mean().detach(),
    }


def _tensor_batch(payload, indices: np.ndarray, device: torch.device) -> dict:
    return {
        "raster": torch.as_tensor(payload["rasters"][indices], device=device),
        "vector": torch.as_tensor(payload["vectors"][indices], device=device).float(),
        "envelope": torch.as_tensor(payload["envelopes"][indices], device=device).float(),
        "obstacle_distance": torch.as_tensor(
            payload["obstacle_distances"][indices], device=device
        ).float(),
        "occupancy_tokens": torch.as_tensor(
            payload["occupancy_tokens"][indices], device=device
        ).float().div(255.0),
        "clearance_tokens": torch.as_tensor(
            payload["clearance_tokens"][indices], device=device
        ).float().div(255.0),
        "connector_success": torch.as_tensor(
            payload["connector_success"][indices], device=device
        ).float(),
        "connector_cost": torch.as_tensor(
            payload["connector_cost"][indices], device=device
        ).float(),
        "connector_action": torch.as_tensor(
            payload["connector_action"][indices], device=device
        ).float(),
    }


def _epoch(
    model,
    shard_paths: Sequence[Path],
    batch_size: int,
    device: torch.device,
    mask_ratio: float,
    optimizer=None,
    scheduler=None,
    amp_dtype=torch.bfloat16,
    seed: int = 0,
) -> dict:
    training = optimizer is not None
    model.train(training)
    rng = np.random.default_rng(int(seed))
    paths = list(shard_paths)
    if training:
        rng.shuffle(paths)
    totals: Dict[str, float] = {}
    batches = 0
    for path in paths:
        with np.load(str(path), allow_pickle=False) as payload:
            count = int(payload["rasters"].shape[0])
            indices = np.arange(count)
            if training:
                rng.shuffle(indices)
            for offset in range(0, count, int(batch_size)):
                selected = indices[offset : offset + int(batch_size)]
                batch = _tensor_batch(payload, selected, device)
                context = torch.enable_grad() if training else torch.inference_mode()
                with context:
                    with torch.autocast(
                        device_type=device.type,
                        dtype=amp_dtype,
                        enabled=device.type == "cuda",
                    ):
                        loss, metrics = _batch_loss(model, batch, mask_ratio)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                        optimizer.step()
                        if scheduler is not None:
                            scheduler.step()
                for key, value in metrics.items():
                    totals[key] = totals.get(key, 0.0) + float(value.float().item())
                batches += 1
    divisor = max(1, batches)
    result = {
        key: value / divisor
        for key, value in totals.items()
        if key not in ("connector_correct", "connector_count")
    }
    result["connector_accuracy"] = totals.get("connector_correct", 0.0) / max(
        1.0, totals.get("connector_count", 0.0)
    )
    result["batches"] = int(batches)
    return result


def _cpu_state_dict(module: nn.Module) -> dict:
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}


def _manifest_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_encoder(
    manifest_path,
    output_dir,
    epochs: int = 30,
    batch_size: int = 128,
    learning_rate: float = 3.0e-4,
    weight_decay: float = 0.05,
    mask_ratio: float = 0.55,
    device: str = "auto",
    seed: int = 42,
) -> Path:
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != DATASET_FORMAT:
        raise RuntimeError("unsupported RL-OGM pretraining dataset")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if device == "auto":
        target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_device = torch.device(device)
    torch.set_float32_matmul_precision("high")

    config = SACConfig(compile_model=False)
    shield = ShieldConfig()
    model = PlanningAwarePretrainer(config, shield).to(target_device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    shard_paths = [manifest_path.parent / item["file"] for item in manifest["shards"]]
    if len(shard_paths) == 1:
        training_paths = shard_paths
        validation_paths = shard_paths
    else:
        validation_paths = shard_paths[::10]
        validation_set = set(validation_paths)
        training_paths = [path for path in shard_paths if path not in validation_set]
    train_samples = sum(
        int(item["count"])
        for item in manifest["shards"]
        if (manifest_path.parent / item["file"]) in set(training_paths)
    )
    updates_per_epoch = max(1, int(math.ceil(train_samples / float(batch_size))))
    total_updates = max(1, int(epochs) * updates_per_epoch)
    warmup_updates = max(1, min(500, total_updates // 10))

    def schedule(step):
        if step < warmup_updates:
            return max(1e-3, float(step + 1) / float(warmup_updates))
        progress = (step - warmup_updates) / float(max(1, total_updates - warmup_updates))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    metrics_path = output / "pretrain.jsonl"
    best_loss = float("inf")
    best_path = output / "best.pt"
    started = time.perf_counter()
    amp_dtype = torch.bfloat16
    for epoch_index in range(1, int(epochs) + 1):
        train_metrics = _epoch(
            model,
            training_paths,
            batch_size,
            target_device,
            mask_ratio,
            optimizer=optimizer,
            scheduler=scheduler,
            amp_dtype=amp_dtype,
            seed=int(seed) + epoch_index,
        )
        validation_metrics = _epoch(
            model,
            validation_paths,
            batch_size,
            target_device,
            mask_ratio,
            optimizer=None,
            amp_dtype=amp_dtype,
            seed=100000 + int(seed),
        )
        record = {
            "type": "pretrain_epoch",
            "epoch": epoch_index,
            "epochs": int(epochs),
            "train": train_metrics,
            "validation": validation_metrics,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "elapsed_s": time.perf_counter() - started,
        }
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        print(json.dumps(record), flush=True)
        checkpoint = {
            "format": CHECKPOINT_FORMAT,
            "encoder_config": encoder_config(config, shield),
            "encoder": _cpu_state_dict(model.encoder),
            "pretraining_heads": {
                key: _cpu_state_dict(getattr(model, key))
                for key in (
                    "occupancy_head",
                    "clearance_head",
                    "connector_head",
                    "cost_head",
                    "action_head",
                )
            },
            "epoch": epoch_index,
            "validation": validation_metrics,
            "dataset_manifest": str(manifest_path),
            "dataset_manifest_sha256": _manifest_hash(manifest_path),
        }
        latest_path = output / "latest.pt"
        temporary = output / "latest.pt.tmp"
        torch.save(checkpoint, str(temporary))
        os.replace(str(temporary), str(latest_path))
        if float(validation_metrics["loss"]) < best_loss:
            best_loss = float(validation_metrics["loss"])
            temporary_best = output / "best.pt.tmp"
            torch.save(checkpoint, str(temporary_best))
            os.replace(str(temporary_best), str(best_path))
    print(
        json.dumps(
            {
                "type": "pretrain_complete",
                "best_checkpoint": str(best_path),
                "best_validation_loss": best_loss,
                "elapsed_s": time.perf_counter() - started,
            }
        ),
        flush=True,
    )
    return best_path
