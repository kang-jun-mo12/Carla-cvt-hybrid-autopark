"""Check and benchmark HOPE ReplayMemory's vectorized gather path."""

from __future__ import annotations

import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HOPE_SRC = PROJECT_ROOT / "third_party" / "HOPE" / "src"
sys.path.insert(0, str(HOPE_SRC))

from model.replay_memory import ReplayMemory  # pylint: disable=wrong-import-position
from model.state_norm import StateNorm  # pylint: disable=wrong-import-position


def check_shallow_state_copy() -> None:
    shapes = {
        "img": (3, 8, 8),
        "lidar": (4,),
        "target": (5,),
        "action_mask": (6,),
    }
    reference = StateNorm(shapes)
    optimized = StateNorm(shapes)
    rng = np.random.default_rng(11)
    for _ in range(200):
        observation = {
            "img": rng.random(shapes["img"], dtype=np.float32),
            "lidar": rng.random(shapes["lidar"], dtype=np.float32),
            "target": rng.random(shapes["target"], dtype=np.float32),
            "action_mask": rng.random(shapes["action_mask"], dtype=np.float32),
        }
        next_observation = {key: value + 0.01 for key, value in observation.items()}
        expected_obs = deepcopy(observation)
        expected_next = deepcopy(next_observation)
        actual_obs = dict(observation)
        actual_next = dict(next_observation)
        expected_obs = reference.state_norm(expected_obs)
        expected_next = reference.state_norm(expected_next, update=True)
        actual_obs = optimized.state_norm(actual_obs)
        actual_next = optimized.state_norm(actual_next, update=True)
        for key in shapes:
            if not np.array_equal(expected_obs[key], actual_obs[key]):
                raise AssertionError("shallow obs differs: {}".format(key))
            if not np.array_equal(expected_next[key], actual_next[key]):
                raise AssertionError("shallow next_obs differs: {}".format(key))
    print("shallow StateNorm copy: 200/200 exact")


def released_get_items(memory: ReplayMemory, indices: np.ndarray) -> dict:
    batches = {item: [] for item in memory.items}
    batches["next_state"] = []
    for index in indices:
        for item in memory.items:
            batches[item].append(memory.memory[item][index])
        if index == len(memory) - 1 or memory.memory["done"][index]:
            batches["next_state"].append(None)
        else:
            batches["next_state"].append(memory.memory["state"][index + 1])
    for item in list(batches):
        if batches[item] and isinstance(batches[item][0], np.ndarray):
            batches[item] = np.array(batches[item])
    return batches


def main() -> None:
    check_shallow_state_copy()
    size = 10_240
    batch_size = 8_192
    replay = ReplayMemory(size, ["log_prob", "next_obs"])
    for index in range(size):
        state = {
            "img": np.full((3, 8, 8), index % 255, dtype=np.uint8),
            "lidar": np.full(4, index, dtype=np.float32),
        }
        next_obs = {
            "img": np.full((3, 8, 8), (index + 1) % 255, dtype=np.uint8),
            "lidar": np.full(4, index + 1, dtype=np.float32),
        }
        action = [float(index % 7), float(index % 5)] if index % 2 else np.asarray(
            [index % 7, index % 5], dtype=np.float32
        )
        replay.push((state, action, float(index), index % 97 == 0, np.zeros(2), next_obs))

    rng = np.random.default_rng(42)
    indices = rng.integers(0, size, size=batch_size)
    expected = released_get_items(replay, indices)
    actual = replay.get_items(indices)
    for item in replay.items:
        if item in ("state", "next_obs"):
            for lhs, rhs in zip(expected[item], actual[item]):
                for key in lhs:
                    if not np.array_equal(lhs[key], rhs[key]):
                        raise AssertionError("{}:{} differs".format(item, key))
        elif not np.array_equal(np.asarray(expected[item]), np.asarray(actual[item])):
            raise AssertionError("{} differs".format(item))

    repeats = 5
    started = time.perf_counter()
    for _ in range(repeats):
        released_get_items(replay, indices)
    released_seconds = time.perf_counter() - started
    started = time.perf_counter()
    for _ in range(repeats):
        replay.get_items(indices)
    optimized_seconds = time.perf_counter() - started
    print("replay sampled values: exact")
    print(
        "replay gather: released {:.1f}/s | optimized {:.1f}/s | {:.2f}x".format(
            repeats / released_seconds,
            repeats / optimized_seconds,
            released_seconds / optimized_seconds,
        )
    )


if __name__ == "__main__":
    main()
