"""A/B benchmark the released HOPE renderer and the ego-local fast path."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HOPE_SRC = PROJECT_ROOT / "third_party" / "HOPE" / "src"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--comparison-frames", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20260801)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "hope_fast_renderer_benchmark",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def color_iou(lhs: np.ndarray, rhs: np.ndarray, color: tuple[int, int, int]) -> float:
    lhs_mask = np.all(lhs == np.asarray(color, dtype=np.uint8), axis=-1)
    rhs_mask = np.all(rhs == np.asarray(color, dtype=np.uint8), axis=-1)
    union = np.logical_or(lhs_mask, rhs_mask).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(lhs_mask, rhs_mask).sum() / union)


def compare_renderers(args: argparse.Namespace, modules: dict) -> dict:
    CarParking = modules["CarParking"]
    Status = modules["Status"]
    colors = modules["colors"]
    valid_steer = modules["VALID_STEER"]
    valid_speed = modules["VALID_SPEED"]

    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed + 1)
    env = CarParking(
        render_mode="rgb_array",
        fps=0,
        verbose=False,
        fast_ego_render=False,
    )
    families = ("Normal", "Complex", "Extrem")
    frame_metrics = []
    worst = None
    episode = 0
    env.reset(level=families[episode % len(families)])

    for frame_id in range(args.comparison_frames):
        env._render(env.screen)  # pylint: disable=protected-access
        legacy_raw = env._get_img_observation(env.screen)  # pylint: disable=protected-access
        fast_raw = env._get_img_observation_fast()  # pylint: disable=protected-access
        legacy = env._process_img_observation(legacy_raw)  # pylint: disable=protected-access
        fast = env._process_img_observation(fast_raw)  # pylint: disable=protected-access

        foreground_legacy = np.any(legacy_raw != 255, axis=-1)
        foreground_fast = np.any(fast_raw != 255, axis=-1)
        union = np.logical_or(foreground_legacy, foreground_fast).sum()
        foreground_iou = 1.0 if union == 0 else float(
            np.logical_and(foreground_legacy, foreground_fast).sum() / union
        )
        mae = float(np.mean(np.abs(legacy.astype(np.float32) - fast.astype(np.float32))))
        metrics = {
            "mae_0_to_1": mae,
            "raw_exact_fraction": float(np.mean(legacy_raw == fast_raw)),
            "foreground_iou": foreground_iou,
            "obstacle_iou": color_iou(legacy_raw, fast_raw, colors["obstacle"]),
            "destination_iou": color_iou(legacy_raw, fast_raw, colors["destination"]),
        }
        frame_metrics.append(metrics)
        if worst is None or mae > worst[0]:
            worst = (mae, frame_id, legacy_raw.copy(), fast_raw.copy())

        action = np.asarray(
            [
                rng.uniform(valid_steer[0], valid_steer[1]),
                rng.uniform(valid_speed[0], valid_speed[1]),
            ],
            dtype=np.float32,
        )
        _, _, status, _ = env.step(action)
        if status != Status.CONTINUE:
            episode += 1
            env.reset(level=families[episode % len(families)])

    env.close()
    args.output.mkdir(parents=True, exist_ok=True)
    assert worst is not None
    _, worst_frame, legacy_worst, fast_worst = worst
    difference = np.abs(
        legacy_worst.astype(np.int16) - fast_worst.astype(np.int16)
    ).astype(np.uint8)
    cv2.imwrite(str(args.output / "worst_legacy.png"), cv2.cvtColor(legacy_worst, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(args.output / "worst_fast.png"), cv2.cvtColor(fast_worst, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(args.output / "worst_difference.png"), cv2.cvtColor(difference, cv2.COLOR_RGB2BGR))

    return {
        "frames": len(frame_metrics),
        "worst_frame": worst_frame,
        "mean_mae_0_to_1": float(np.mean([m["mae_0_to_1"] for m in frame_metrics])),
        "p95_mae_0_to_1": float(np.percentile([m["mae_0_to_1"] for m in frame_metrics], 95)),
        "mean_raw_exact_fraction": float(np.mean([m["raw_exact_fraction"] for m in frame_metrics])),
        "mean_foreground_iou": float(np.mean([m["foreground_iou"] for m in frame_metrics])),
        "minimum_foreground_iou": float(np.min([m["foreground_iou"] for m in frame_metrics])),
        "mean_obstacle_iou": float(np.mean([m["obstacle_iou"] for m in frame_metrics])),
        "mean_destination_iou": float(np.mean([m["destination_iou"] for m in frame_metrics])),
    }


def benchmark_environment(
    args: argparse.Namespace,
    modules: dict,
    name: str,
    fast_render: bool,
    render_mode: str,
    fps: int,
    fast_kinematics: bool = False,
) -> dict:
    CarParking = modules["CarParking"]
    Status = modules["Status"]
    valid_steer = modules["VALID_STEER"]
    valid_speed = modules["VALID_SPEED"]

    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed + 2)
    actions = np.stack(
        (
            rng.uniform(valid_steer[0], valid_steer[1], size=args.steps),
            rng.uniform(valid_speed[0], valid_speed[1], size=args.steps),
        ),
        axis=1,
    ).astype(np.float32)
    env = CarParking(
        render_mode=render_mode,
        fps=fps,
        verbose=False,
        fast_ego_render=fast_render,
        fast_kinematics=fast_kinematics,
    )
    families = ("Normal", "Complex", "Extrem")
    episode = 0
    status_counts: Counter[str] = Counter()
    env.reset(level=families[0])
    started = time.perf_counter()
    for action in actions:
        _, _, status, _ = env.step(action)
        if status != Status.CONTINUE:
            status_counts[status.name] += 1
            episode += 1
            env.reset(level=families[episode % len(families)])
    elapsed = time.perf_counter() - started
    env.close()
    return {
        "name": name,
        "steps": args.steps,
        "seconds": elapsed,
        "steps_per_second": args.steps / elapsed,
        "episodes_completed": episode,
        "terminal_statuses": dict(status_counts),
    }


def main() -> None:
    args = parse_args()
    if args.steps < 50 or args.comparison_frames < 20:
        raise ValueError("benchmark size is too small")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("HOPE_VEHICLE_PROFILE", "tesla_model3")
    sys.path.insert(0, str(HOPE_SRC))

    from configs import (  # pylint: disable=import-error,import-outside-toplevel
        DEST_COLOR,
        OBSTACLE_COLOR,
        VALID_SPEED,
        VALID_STEER,
    )
    from env.car_parking_base import (  # pylint: disable=import-error,import-outside-toplevel
        CarParking,
    )
    from env.vehicle import Status  # pylint: disable=import-error,import-outside-toplevel

    modules = {
        "CarParking": CarParking,
        "Status": Status,
        "VALID_STEER": VALID_STEER,
        "VALID_SPEED": VALID_SPEED,
        "colors": {
            "obstacle": tuple(OBSTACLE_COLOR[:3]),
            "destination": tuple(DEST_COLOR[:3]),
        },
    }
    comparison = compare_renderers(args, modules)
    modes = [
        benchmark_environment(args, modules, "legacy_fps100", False, "human", 100),
        benchmark_environment(args, modules, "legacy_headless", False, "rgb_array", 0),
        benchmark_environment(args, modules, "fast_ego_headless", True, "rgb_array", 0),
        benchmark_environment(
            args, modules, "fast_ego_kinematics_headless", True, "rgb_array", 0, True
        ),
    ]
    baseline = modes[0]["steps_per_second"]
    for mode in modes:
        mode["speedup_vs_legacy_fps100"] = mode["steps_per_second"] / baseline

    result = {
        "vehicle_profile": os.environ["HOPE_VEHICLE_PROFILE"],
        "comparison": comparison,
        "performance": modes,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    output_json = args.output / "benchmark.json"
    output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print("SAVED {}".format(output_json), flush=True)


if __name__ == "__main__":
    main()
