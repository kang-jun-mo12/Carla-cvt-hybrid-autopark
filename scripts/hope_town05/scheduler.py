"""HOPE family scheduler with uniform warmup and failure-weighted sampling."""

from __future__ import annotations

from collections import deque
from typing import Mapping, Sequence

import numpy as np


class VulnerabilityFamilyScheduler:
    """Schedule the three procedural difficulty groups with resumable state."""

    def __init__(
        self,
        families: Sequence[str],
        uniform_probability: float = 0.50,
        seed: int = 42,
    ) -> None:
        self.families = tuple(map(str, families))
        if not self.families:
            raise ValueError("at least one family is required")
        if not 0.0 <= float(uniform_probability) <= 1.0:
            raise ValueError("uniform_probability must be in [0,1]")
        self.uniform_probability = float(uniform_probability)
        self.rng = np.random.default_rng(int(seed))
        self.history_horizon = 200
        self.success_horizon = 250
        self.family_history: deque[str] = deque(maxlen=self.history_horizon)
        self.success_history = {
            family: deque(maxlen=self.success_horizon) for family in self.families
        }
        self.target_success = {
            family: (0.90 if family == "procedural_extreme" else 0.95)
            for family in self.families
        }

    def _balanced_family(self) -> str:
        counts = np.asarray(
            [sum(item == family for item in self.family_history) for family in self.families],
            dtype=np.int64,
        )
        least_used = np.flatnonzero(counts == counts.min())
        return self.families[int(self.rng.choice(least_used))]

    def _failure_weighted_family(self) -> str:
        weights = []
        for family in self.families:
            history = self.success_history[family]
            success_rate = float(np.mean(history)) if history else 0.0
            weights.append(max(0.01, self.target_success[family] - success_rate))
        probabilities = np.asarray(weights, dtype=np.float64)
        probabilities /= probabilities.sum()
        return str(self.rng.choice(self.families, p=probabilities))

    def sample_family(self) -> str:
        if (
            len(self.family_history) < self.history_horizon
            or self.rng.random() < self.uniform_probability
        ):
            selected = self._balanced_family()
        else:
            selected = self._failure_weighted_family()
        self.family_history.append(selected)
        return selected

    def record_episode(self, family: str, success: bool) -> None:
        family = str(family)
        if family not in self.success_history:
            raise ValueError("unknown scheduler family: {}".format(family))
        self.success_history[family].append(1.0 if success else 0.0)

    def state_dict(self) -> dict:
        return {
            "families": self.families,
            "uniform_probability": self.uniform_probability,
            "history_horizon": self.history_horizon,
            "success_horizon": self.success_horizon,
            "family_history": tuple(self.family_history),
            "success_history": {
                family: tuple(values) for family, values in self.success_history.items()
            },
            "target_success": dict(self.target_success),
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if tuple(state["families"]) != self.families:  # type: ignore[arg-type]
            raise ValueError("scheduler families disagree with the checkpoint")
        self.family_history.clear()
        self.family_history.extend(map(str, state.get("family_history", ())))
        values_by_family = dict(state.get("success_history", {}))
        for family in self.families:
            self.success_history[family].clear()
            self.success_history[family].extend(
                map(float, values_by_family.get(family, ()))
            )
        if "target_success" in state:
            restored = dict(state["target_success"])
            self.target_success = {
                family: float(restored[family]) for family in self.families
            }
        self.rng.bit_generator.state = dict(state["rng_state"])
