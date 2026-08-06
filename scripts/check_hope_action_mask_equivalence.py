"""Check the allocation-free action-mask path against the released formula."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HOPE_SRC = PROJECT_ROOT / "third_party" / "HOPE" / "src"
os.environ.setdefault("HOPE_VEHICLE_PROFILE", "tesla_model3")
sys.path.insert(0, str(HOPE_SRC))

from model.action_mask import ActionMask  # pylint: disable=wrong-import-position


def released_get_steps(mask: ActionMask, raw_lidar_obs: np.ndarray) -> np.ndarray:
    lidar_obs = np.clip(raw_lidar_obs, 0, 10) + mask.vehicle_lidar_base
    dist_obs = mask._linear_interpolate(  # pylint: disable=protected-access
        lidar_obs.reshape(-1), mask.up_sample_rate
    ).reshape(-1, 1, 1)
    step_save = np.zeros_like(mask.dist_star)
    step_save[mask.dist_star <= dist_obs] = 1
    step_save[mask.dist_star > dist_obs] = 0
    max_step = np.argmin(step_save, axis=-1)
    max_step[np.sum(step_save, axis=-1) == mask.n_iter] = mask.n_iter
    step_len = np.min(max_step, axis=0)
    step_len = mask.post_process(step_len)
    if np.sum(step_len) == 0:
        return np.clip(step_len, 0.01, 1)
    return step_len


def main() -> None:
    mask = ActionMask()
    rng = np.random.default_rng(7)
    samples = rng.uniform(0, 10, (500, 120))
    for index, lidar in enumerate(samples):
        expected = released_get_steps(mask, lidar)
        actual = mask.get_steps(lidar)
        if not np.array_equal(expected, actual):
            raise AssertionError(
                "action-mask mismatch at sample {}: max error {}".format(
                    index, np.max(np.abs(expected - actual))
                )
            )
    started = time.perf_counter()
    for lidar in samples:
        released_get_steps(mask, lidar)
    released_seconds = time.perf_counter() - started
    started = time.perf_counter()
    for lidar in samples:
        mask.get_steps(lidar)
    optimized_seconds = time.perf_counter() - started
    print("action-mask equivalence: 500/500 exact", flush=True)
    print(
        "action-mask speed: released {:.1f}/s | optimized {:.1f}/s | {:.2f}x".format(
            len(samples) / released_seconds,
            len(samples) / optimized_seconds,
            released_seconds / optimized_seconds,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
