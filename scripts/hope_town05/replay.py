"""Family/source-stratified prioritized replay with compressed semantic BEVs."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .config import HOPE_SCENARIO_FAMILIES
from .contracts import PolicyObservation


FAMILIES = HOPE_SCENARIO_FAMILIES
SOURCES = ("rl", "rs")


@dataclass(frozen=True)
class PackedObservation:
    bev: bytes
    lidar: np.ndarray
    target: np.ndarray
    action_mask: np.ndarray
    vehicle_state: np.ndarray

    @classmethod
    def from_observation(cls, value: PolicyObservation) -> "PackedObservation":
        return cls(
            bev=zlib.compress(value.bev.tobytes(), level=1),
            lidar=value.lidar.astype(np.float16),
            target=value.target.astype(np.float16),
            action_mask=value.action_mask.astype(np.float16),
            vehicle_state=value.vehicle_state.astype(np.float16),
        )

    def unpack(self) -> Dict[str, np.ndarray]:
        bev = np.frombuffer(zlib.decompress(self.bev), dtype=np.uint8).reshape(3, 64, 64)
        return {
            "bev": bev.copy(),
            "lidar": self.lidar.astype(np.float32),
            "target": self.target.astype(np.float32),
            "action_mask": self.action_mask.astype(np.float32),
            "vehicle_state": self.vehicle_state.astype(np.float32),
        }


@dataclass(frozen=True)
class Transition:
    observation: PackedObservation
    raw_action_unit: np.ndarray
    raw_action_valid: bool
    commanded_unit_action: np.ndarray
    reward: float
    next_observation: PackedObservation
    done: bool
    family: str
    source: str
    stage: str
    shield_override: bool
    motion_available_for_sample: bool
    globally_blocked: bool
    intervention_ratio: float


@dataclass(frozen=True)
class ReplayBatch:
    observation: Mapping[str, np.ndarray]
    action: np.ndarray
    reward: np.ndarray
    next_observation: Mapping[str, np.ndarray]
    done: np.ndarray
    weights: np.ndarray
    indices: np.ndarray
    rs_source: np.ndarray
    raw_action: np.ndarray
    raw_action_valid: np.ndarray
    shield_override: np.ndarray
    motion_available_for_sample: np.ndarray
    globally_blocked: np.ndarray
    intervention_ratio: np.ndarray
    stages: Tuple[str, ...]


class StratifiedPrioritizedReplay:
    def __init__(
        self,
        capacity: int,
        alpha: float = 0.5,
        priority_cap: float = 25.0,
        seed: int = 42,
        stratified: bool = True,
    ):
        self.capacity = int(capacity)
        self.alpha = float(alpha)
        self.priority_cap = float(priority_cap)
        self.rng = np.random.default_rng(seed)
        self.stratified = bool(stratified)
        self.storage: List[Transition | None] = [None] * self.capacity
        self.priorities = np.zeros(self.capacity, dtype=np.float32)
        self.buckets: Dict[Tuple[str, str], set] = {
            (family, source): set() for family in FAMILIES for source in SOURCES
        }
        self.position = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        observation: PolicyObservation,
        raw_action_unit: np.ndarray,
        raw_action_valid: bool,
        commanded_unit_action: np.ndarray,
        reward: float,
        next_observation: PolicyObservation,
        done: bool,
        family: str,
        source: str,
        stage: str,
        shield_override: bool,
        motion_available_for_sample: bool,
        globally_blocked: bool,
        intervention_ratio: float,
    ) -> None:
        if family not in FAMILIES or source not in SOURCES:
            raise ValueError("invalid replay family/source: {}/{}".format(family, source))
        old = self.storage[self.position]
        if old is not None:
            self.buckets[(old.family, old.source)].discard(self.position)
        transition = Transition(
            PackedObservation.from_observation(observation),
            np.asarray(raw_action_unit, dtype=np.float32).reshape(2),
            bool(raw_action_valid),
            np.asarray(commanded_unit_action, dtype=np.float32).reshape(2),
            float(reward), PackedObservation.from_observation(next_observation),
            bool(done), family, source, str(stage), bool(shield_override),
            bool(motion_available_for_sample), bool(globally_blocked),
            float(intervention_ratio),
        )
        self.storage[self.position] = transition
        self.buckets[(family, source)].add(self.position)
        current_max = float(self.priorities[: self.size].max()) if self.size else 1.0
        self.priorities[self.position] = max(1.0, current_max)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def _draw(
        self,
        candidates: Sequence[int],
        count: int,
        beta: float,
        selection_fraction: float,
    ) -> Tuple[List[int], List[float]]:
        if count <= 0 or not candidates:
            return [], []
        candidates = np.asarray(list(candidates), dtype=np.int64)
        priority = np.maximum(self.priorities[candidates], 1.0e-6) ** self.alpha
        probability = priority / priority.sum()
        chosen_at = self.rng.choice(len(candidates), size=count, replace=len(candidates) < count, p=probability)
        chosen = candidates[chosen_at]
        # P(i) includes both the explicit stratum quota and within-stratum PER.
        # Using the global replay population makes weights comparable across
        # differently sized family/source buckets.
        draw_probability = max(1.0e-12, float(selection_fraction)) * probability[chosen_at]
        weight = (max(1, self.size) * draw_probability) ** (-float(beta))
        return chosen.tolist(), weight.tolist()

    def sample(self, batch_size: int, beta: float, rs_fraction: float = 0.30) -> ReplayBatch:
        if self.size < batch_size:
            raise ValueError("not enough transitions")
        if not 0.0 <= float(rs_fraction) <= 1.0:
            raise ValueError("rs_fraction must be in [0,1]")
        indices: List[int] = []
        weights: List[float] = []
        if self.stratified:
            base, remainder = divmod(batch_size, len(FAMILIES))
            family_counts = np.asarray([
                base + (1 if family_index < remainder else 0)
                for family_index in range(len(FAMILIES))
            ], dtype=np.int64)
            ideal_rs = family_counts.astype(np.float64) * float(rs_fraction)
            rs_counts = np.floor(ideal_rs).astype(np.int64)
            remaining_rs = int(round(batch_size * float(rs_fraction))) - int(rs_counts.sum())
            fractional_order = np.argsort(-(ideal_rs - rs_counts), kind="stable")
            for family_index in fractional_order[:remaining_rs]:
                rs_counts[family_index] += 1
            for family_index, family in enumerate(FAMILIES):
                family_count = int(family_counts[family_index])
                rs_count = int(rs_counts[family_index])
                rl_count = family_count - rs_count
                for source, count in (("rl", rl_count), ("rs", rs_count)):
                    picked, importance = self._draw(
                        self.buckets[(family, source)], count, beta,
                        count / float(batch_size),
                    )
                    indices.extend(picked)
                    weights.extend(importance)
        else:
            available = [index for index in range(self.size) if self.storage[index] is not None]
            indices, weights = self._draw(available, batch_size, beta, 1.0)
        missing = batch_size - len(indices)
        if missing:
            available = [index for index in range(self.size) if self.storage[index] is not None]
            picked, importance = self._draw(
                available, missing, beta, missing / float(batch_size)
            )
            indices.extend(picked)
            weights.extend(importance)
        permutation = self.rng.permutation(len(indices))
        indices_array = np.asarray(indices, dtype=np.int64)[permutation]
        weight_array = np.asarray(weights, dtype=np.float32)[permutation]
        weight_array /= max(1.0e-6, float(weight_array.max()))
        transitions = [self.storage[index] for index in indices_array]
        assert all(item is not None for item in transitions)

        observations = [item.observation.unpack() for item in transitions]  # type: ignore[union-attr]
        next_observations = [item.next_observation.unpack() for item in transitions]  # type: ignore[union-attr]
        def stack(values: List[Mapping[str, np.ndarray]]) -> Dict[str, np.ndarray]:
            return {key: np.stack([item[key] for item in values]) for key in values[0]}
        return ReplayBatch(
            observation=stack(observations),
            action=np.stack([item.commanded_unit_action for item in transitions]),  # type: ignore[union-attr]
            reward=np.asarray([item.reward for item in transitions], dtype=np.float32)[:, None],  # type: ignore[union-attr]
            next_observation=stack(next_observations),
            done=np.asarray([item.done for item in transitions], dtype=np.float32)[:, None],  # type: ignore[union-attr]
            weights=weight_array[:, None],
            indices=indices_array,
            rs_source=np.asarray(
                [1.0 if item.source == "rs" else 0.0 for item in transitions],  # type: ignore[union-attr]
                dtype=np.float32,
            )[:, None],
            raw_action=np.stack([item.raw_action_unit for item in transitions]),  # type: ignore[union-attr]
            raw_action_valid=np.asarray([item.raw_action_valid for item in transitions], dtype=np.float32)[:, None],  # type: ignore[union-attr]
            shield_override=np.asarray([item.shield_override for item in transitions], dtype=np.float32)[:, None],  # type: ignore[union-attr]
            motion_available_for_sample=np.asarray([item.motion_available_for_sample for item in transitions], dtype=np.float32)[:, None],  # type: ignore[union-attr]
            globally_blocked=np.asarray([item.globally_blocked for item in transitions], dtype=np.float32)[:, None],  # type: ignore[union-attr]
            intervention_ratio=np.asarray([item.intervention_ratio for item in transitions], dtype=np.float32)[:, None],  # type: ignore[union-attr]
            stages=tuple(item.stage for item in transitions),  # type: ignore[union-attr]
        )

    def update_priorities(
        self,
        indices: np.ndarray,
        td_errors: np.ndarray,
        priority_multiplier: np.ndarray | None = None,
    ) -> None:
        values = np.abs(np.asarray(td_errors).reshape(-1)) + 1.0e-4
        if priority_multiplier is not None:
            values *= np.asarray(priority_multiplier).reshape(-1)
        values = np.clip(values, 1.0e-4, self.priority_cap)
        self.priorities[np.asarray(indices, dtype=np.int64)] = values.astype(np.float32)
