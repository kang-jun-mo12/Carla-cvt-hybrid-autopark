"""Validate and time HOPE's closed-form equivalent kinematic update."""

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

from configs import (  # pylint: disable=wrong-import-position
    NUM_STEP,
    STEP_LENGTH,
    VALID_SPEED,
    VALID_STEER,
    WHEEL_BASE,
)
from env.vehicle import KSModel, State  # pylint: disable=wrong-import-position


def make_model(fast: bool) -> KSModel:
    return KSModel(
        WHEEL_BASE,
        STEP_LENGTH,
        NUM_STEP,
        VALID_SPEED,
        VALID_STEER,
        fast_kinematics=fast,
    )


def state_error(lhs: State, rhs: State) -> np.ndarray:
    return np.abs(
        np.asarray(
            [
                lhs.loc.x - rhs.loc.x,
                lhs.loc.y - rhs.loc.y,
                lhs.heading - rhs.heading,
                lhs.speed - rhs.speed,
                lhs.steering - rhs.steering,
            ]
        )
    )


def main() -> None:
    released = make_model(False)
    optimized = make_model(True)
    rng = np.random.default_rng(42)
    cases = []
    maximum_error = np.zeros(5)
    for _ in range(2_000):
        state = State(
            [
                rng.uniform(-20, 20),
                rng.uniform(-20, 20),
                rng.uniform(-np.pi, np.pi),
                rng.uniform(*VALID_SPEED),
                rng.uniform(*VALID_STEER),
            ]
        )
        action = np.asarray(
            [rng.uniform(*VALID_STEER), rng.uniform(*VALID_SPEED)], dtype=np.float64
        )
        cases.append((state, action))
        expected = released.step(state, action, step_time=1)
        actual = optimized.step(state, action, step_time=1)
        maximum_error = np.maximum(maximum_error, state_error(expected, actual))
    if np.max(maximum_error) > 2.0e-12:
        raise AssertionError("single-step error too large: {}".format(maximum_error))

    released_state = State([1.0, -2.0, 0.3, 0.0, 0.0])
    optimized_state = State([1.0, -2.0, 0.3, 0.0, 0.0])
    rollout_maximum_error = np.zeros(5)
    rollout_actions = rng.uniform(
        [VALID_STEER[0], VALID_SPEED[0]],
        [VALID_STEER[1], VALID_SPEED[1]],
        size=(10_000, 2),
    )
    for action in rollout_actions:
        released_state = released.step(released_state, action, step_time=1)
        optimized_state = optimized.step(optimized_state, action, step_time=1)
        rollout_maximum_error = np.maximum(
            rollout_maximum_error, state_error(released_state, optimized_state)
        )
    if np.max(rollout_maximum_error) > 2.0e-9:
        raise AssertionError(
            "long-rollout error too large: {}".format(rollout_maximum_error)
        )

    repeats = 20
    started = time.perf_counter()
    for _ in range(repeats):
        for state, action in cases:
            released.step(state, action, step_time=1)
    released_seconds = time.perf_counter() - started
    started = time.perf_counter()
    for _ in range(repeats):
        for state, action in cases:
            optimized.step(state, action, step_time=1)
    optimized_seconds = time.perf_counter() - started

    print("single-step max error [x,y,yaw,speed,steer]: {}".format(maximum_error))
    print("10k rollout max error: {}".format(rollout_maximum_error))
    print(
        "kinematics speed: released {:.0f}/s | optimized {:.0f}/s | {:.2f}x".format(
            repeats * len(cases) / released_seconds,
            repeats * len(cases) / optimized_seconds,
            released_seconds / optimized_seconds,
        )
    )


if __name__ == "__main__":
    main()
