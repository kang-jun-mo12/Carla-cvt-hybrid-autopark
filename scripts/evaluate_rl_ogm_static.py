#!/usr/bin/env python3
"""Deterministic held-out procedural evaluation for an RL-OGM checkpoint."""

import argparse
import json
from dataclasses import fields, replace

import torch

from rl_ogm.config import EnvConfig, SACConfig, ShieldConfig
from rl_ogm.procedural import CURRICULUM, ProceduralParkingSampler
from rl_ogm.sac import SACAgent
from rl_ogm.training import evaluate_agent


def known_kwargs(cls, payload):
    names = {item.name for item in fields(cls)}
    return {key: value for key, value in dict(payload or {}).items() if key in names}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--episodes-per-stage", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument("--parking-map", default="")
    parser.add_argument("--output", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sac = SACConfig(**known_kwargs(SACConfig, raw.get("config") or {}))
    sac = replace(sac, compile_model=False)
    shield = ShieldConfig(**known_kwargs(ShieldConfig, raw.get("shield_config") or {}))
    env_config = EnvConfig(shield=shield)
    agent = SACAgent(sac, shield, device=args.device)
    agent.load(args.checkpoint, load_optimizers=False)
    results = []
    for index, stage in enumerate(CURRICULUM):
        sampler = ProceduralParkingSampler(
            seed=args.seed + 10007 * index,
            parking_map_path=args.parking_map or None,
            env_config=env_config,
        )
        metrics = evaluate_agent(
            agent,
            sampler,
            index,
            args.episodes_per_stage,
            env_config,
        )
        metrics.update({"stage": index, "stage_name": stage.name})
        results.append(metrics)
    payload = {
        "checkpoint": args.checkpoint,
        "environment_steps": int(raw.get("environment_steps", 0)),
        "episodes_per_stage": args.episodes_per_stage,
        "seed": args.seed,
        "full_map_gt": {
            "path": sampler.map.source_path,
            "sha256": sampler.map.source_sha256,
            "slot_count": len(sampler.map.slots),
        },
        "results": results,
        "macro_success_rate": sum(item["success_rate"] for item in results) / len(results),
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
