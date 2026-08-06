#!/usr/bin/env python3
"""Measure RL-OGM SAC update throughput for one batch size."""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np
import torch

from rl_ogm.config import SACConfig, ShieldConfig
from rl_ogm.sac import SACAgent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, choices=(128, 256), required=True)
    parser.add_argument("--warmup-updates", type=int, default=2)
    parser.add_argument("--measure-updates", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    return parser.parse_args()


def synthetic_batch(batch_size: int, steering_bins: int, raster_channels: int = 1):
    rng = np.random.default_rng(20260730 + int(batch_size))
    shape = (batch_size, int(raster_channels), 200, 200)
    return {
        "indices": np.arange(batch_size, dtype=np.int64),
        "weights": np.ones((batch_size, 1), dtype=np.float32),
        "raster": rng.integers(0, 2, size=shape, dtype=np.uint8) * 255,
        "vector": rng.normal(size=(batch_size, 16)).astype(np.float32),
        "envelope": rng.random((batch_size, 2, steering_bins), dtype=np.float32),
        "action": rng.uniform(-1.0, 1.0, size=(batch_size, 2)).astype(np.float32),
        "reward": rng.normal(size=(batch_size, 1)).astype(np.float32),
        "discount": np.full((batch_size, 1), 0.99 ** 3, dtype=np.float32),
        "done": np.zeros((batch_size, 1), dtype=np.float32),
        "next_raster": rng.integers(0, 2, size=shape, dtype=np.uint8) * 255,
        "next_vector": rng.normal(size=(batch_size, 16)).astype(np.float32),
        "next_envelope": rng.random(
            (batch_size, 2, steering_bins), dtype=np.float32
        ),
    }


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    args = parse_args()
    shield = ShieldConfig()
    config = SACConfig(
        batch_size=args.batch_size,
        update_every=2,
        updates_per_step=1,
        policy_delay=2,
        drq_translation_augmentation=False,
        compile_model=not args.no_compile,
    )
    agent = SACAgent(config, shield, device=args.device)
    batch = synthetic_batch(
        args.batch_size, shield.steering_bins, raster_channels=config.raster_channels
    )
    for _ in range(max(0, int(args.warmup_updates))):
        agent.update(batch, replay=None, collect_metrics=False)
    synchronize(agent.device)
    if agent.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(agent.device)
    durations = []
    for _ in range(max(1, int(args.measure_updates))):
        started = time.perf_counter()
        agent.update(batch, replay=None, collect_metrics=False)
        synchronize(agent.device)
        durations.append(time.perf_counter() - started)
    peak_memory = (
        torch.cuda.max_memory_allocated(agent.device) / (1024.0 ** 2)
        if agent.device.type == "cuda"
        else float("nan")
    )
    mean_seconds = statistics.mean(durations)
    result = {
        "batch_size": int(args.batch_size),
        "compiled": bool(agent.compiled),
        "compile_error": agent.compile_error,
        "amp_dtype": config.amp_dtype,
        "policy_delay": config.policy_delay,
        "mean_update_s": mean_seconds,
        "median_update_s": statistics.median(durations),
        "updates_per_s": 1.0 / mean_seconds,
        "batch_samples_per_s": args.batch_size / mean_seconds,
        "peak_allocated_mib": peak_memory,
        "durations_s": durations,
    }
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
