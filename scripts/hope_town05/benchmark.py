"""Paired HOPE vs tuned Hybrid A* evaluation on held-out HOPE scenes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from .config import SystemConfig
from .dynamics import RateLimitedBicycle
from .environment import HOPEParkingEnv
from .hybrid_baseline import TunedHybridAStarBaseline
from .planner import HOPEPolicyPlanner
from .sac import ShieldedSAC
from .scenario import HOPEScenarioGenerator
from .vehicle import TeslaModel3Spec


def evaluate(checkpoint: str, episodes_per_family: int, device: str) -> Dict[str, object]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    mode = str(((payload.get("config") or {}).get("network") or {}).get("mode", "enhanced"))
    config = SystemConfig.reference() if mode == "reference" else SystemConfig()
    vehicle = TeslaModel3Spec()
    generator = HOPEScenarioGenerator(
        config, vehicle, seed=20260801, split="validation"
    )
    environment = HOPEParkingEnv(generator, config, vehicle)
    agent = ShieldedSAC(config, device)
    agent.load_state_dict(payload, load_optimizers=False)
    hope = HOPEPolicyPlanner(agent, environment, config)
    hybrid = TunedHybridAStarBaseline(config, vehicle)
    records: List[Dict[str, object]] = []
    for family in config.scenario.families:
        for episode in range(int(episodes_per_family)):
            scene = generator.generate(family)
            hope_result = hope.plan(scene)
            hybrid_result = hybrid.plan(scene)
            hope_states = np.asarray(hope_result.states)
            hope_length = float(np.linalg.norm(np.diff(hope_states[:, 1:3], axis=0), axis=1).sum()) if len(hope_states) > 1 else 0.0
            records.append({
                "family": family, "episode": episode, "scenario_id": scene.scenario_id,
                "hope_success": hope_result.success,
                "hope_elapsed_s": float(hope_result.metadata.get("elapsed_s", 0.0)),
                "hope_path_length_m": hope_length,
                "hybrid_success": hybrid_result["success"],
                "hybrid_elapsed_s": hybrid_result["elapsed_s"],
                "hybrid_path_length_m": hybrid_result["path_length_m"],
                "hybrid_expansions": hybrid_result["expansions"],
            })
    summary = {}
    for planner in ("hope", "hybrid"):
        success = np.asarray([bool(row[planner + "_success"]) for row in records])
        elapsed = np.asarray([float(row[planner + "_elapsed_s"]) for row in records])
        lengths = np.asarray([float(row[planner + "_path_length_m"]) for row in records])
        summary[planner] = {
            "success_rate": float(success.mean()) if len(success) else 0.0,
            "mean_elapsed_s": float(elapsed.mean()) if len(elapsed) else 0.0,
            "mean_success_path_length_m": float(lengths[success].mean()) if success.any() else None,
        }
    return {"summary": summary, "records": records}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes-per-family", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="logs/hope_procedural_carla_benchmark.json")
    args = parser.parse_args()
    report = evaluate(args.checkpoint, args.episodes_per_family, args.device)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
