"""Prioritized replay with content-addressed high-resolution raster storage."""

from __future__ import annotations

import collections
import hashlib
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Optional

import numpy as np


class SumTree:
    def __init__(self, capacity: int):
        size = 1
        while size < int(capacity):
            size *= 2
        self.capacity = int(capacity)
        self.size = size
        self.tree = np.zeros(2 * size, dtype=np.float64)

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def update(self, indices: np.ndarray, values: np.ndarray) -> None:
        indices = np.asarray(indices, dtype=np.int64).reshape((-1,)) + self.size
        values = np.asarray(values, dtype=np.float64).reshape((-1,))
        self.tree[indices] = values
        parents = np.unique(indices // 2)
        while len(parents) and parents[0] >= 1:
            self.tree[parents] = self.tree[2 * parents] + self.tree[2 * parents + 1]
            if parents[0] == 1:
                break
            parents = np.unique(parents // 2)

    def sample(self, masses: np.ndarray) -> np.ndarray:
        masses = np.asarray(masses, dtype=np.float64).reshape((-1,))
        indices = np.ones(len(masses), dtype=np.int64)
        remaining = np.clip(masses, 0.0, max(0.0, self.total - 1e-12))
        while indices[0] < self.size:
            left = 2 * indices
            left_value = self.tree[left]
            choose_right = remaining >= left_value
            remaining = np.where(choose_right, remaining - left_value, remaining)
            indices = left + choose_right.astype(np.int64)
        return indices - self.size


class RasterStore:
    def __init__(self):
        self._next_id = 0
        self._key_to_id: Dict[bytes, int] = {}
        self._rasters: Dict[int, np.ndarray] = {}
        self._refs: Dict[int, int] = {}

    @staticmethod
    def _key(raster: np.ndarray) -> bytes:
        value = np.ascontiguousarray(raster, dtype=np.uint8)
        return hashlib.blake2b(value.tobytes(), digest_size=16).digest()

    def acquire(self, raster: np.ndarray) -> int:
        value = np.ascontiguousarray(raster, dtype=np.uint8)
        key = self._key(value)
        raster_id = self._key_to_id.get(key)
        if raster_id is not None and np.array_equal(self._rasters[raster_id], value):
            self._refs[raster_id] += 1
            return raster_id
        raster_id = self._next_id
        self._next_id += 1
        self._key_to_id[key] = raster_id
        self._rasters[raster_id] = value.copy()
        self._refs[raster_id] = 1
        return raster_id

    def release(self, raster_id: int) -> None:
        raster_id = int(raster_id)
        if raster_id < 0 or raster_id not in self._refs:
            return
        self._refs[raster_id] -= 1
        if self._refs[raster_id] > 0:
            return
        raster = self._rasters.pop(raster_id)
        self._refs.pop(raster_id)
        key = self._key(raster)
        if self._key_to_id.get(key) == raster_id:
            self._key_to_id.pop(key, None)

    def batch(self, ids: np.ndarray) -> np.ndarray:
        return np.stack([self._rasters[int(index)] for index in ids], axis=0)

    @property
    def bytes(self) -> int:
        return int(sum(value.nbytes for value in self._rasters.values()))

    def __len__(self) -> int:
        return len(self._rasters)


class PrioritizedReplay:
    def __init__(
        self,
        capacity: int,
        vector_dim: int,
        envelope_shape,
        obstacle_dim: int = 120,
        alpha: float = 0.60,
        seed: int = 42,
    ):
        self.capacity = int(capacity)
        self.alpha = float(alpha)
        self.rng = np.random.default_rng(int(seed))
        self.rasters = RasterStore()
        self.raster_id = np.full(self.capacity, -1, dtype=np.int64)
        self.next_raster_id = np.full(self.capacity, -1, dtype=np.int64)
        self.vector = np.zeros((self.capacity, int(vector_dim)), dtype=np.float32)
        self.next_vector = np.zeros_like(self.vector)
        self.obstacle_distance = np.zeros(
            (self.capacity, int(obstacle_dim)), dtype=np.float16
        )
        self.next_obstacle_distance = np.zeros_like(self.obstacle_distance)
        self.envelope = np.zeros((self.capacity,) + tuple(envelope_shape), dtype=np.float16)
        self.next_envelope = np.zeros_like(self.envelope)
        self.action = np.zeros((self.capacity, 2), dtype=np.float32)
        self.reward = np.zeros((self.capacity, 1), dtype=np.float32)
        self.discount = np.zeros((self.capacity, 1), dtype=np.float32)
        self.done = np.zeros((self.capacity, 1), dtype=np.float32)
        self.tree = SumTree(self.capacity)
        self.max_priority = 1.0
        self.position = 0
        self.count = 0

    def __len__(self) -> int:
        return self.count

    def add(self, observation, action, reward, next_observation, done, discount) -> None:
        index = self.position
        if self.count == self.capacity:
            self.rasters.release(self.raster_id[index])
            self.rasters.release(self.next_raster_id[index])
        self.raster_id[index] = self.rasters.acquire(observation["raster"])
        self.next_raster_id[index] = self.rasters.acquire(next_observation["raster"])
        self.vector[index] = observation["vector"]
        self.next_vector[index] = next_observation["vector"]
        self.obstacle_distance[index] = observation["obstacle_distance"]
        self.next_obstacle_distance[index] = next_observation["obstacle_distance"]
        self.envelope[index] = observation["envelope"]
        self.next_envelope[index] = next_observation["envelope"]
        self.action[index] = np.asarray(action, dtype=np.float32)
        self.reward[index, 0] = float(reward)
        self.discount[index, 0] = float(discount)
        self.done[index, 0] = float(done)
        self.tree.update(np.asarray([index]), np.asarray([self.max_priority ** self.alpha]))
        self.position = (self.position + 1) % self.capacity
        self.count = min(self.capacity, self.count + 1)

    def sample(self, batch_size: int, beta: float):
        if self.count < int(batch_size) or self.tree.total <= 0.0:
            raise RuntimeError("not enough replay samples")
        segment = self.tree.total / float(batch_size)
        masses = (np.arange(batch_size, dtype=np.float64) + self.rng.random(batch_size)) * segment
        indices = self.tree.sample(masses)
        priorities = self.tree.tree[indices + self.tree.size]
        probabilities = priorities / max(self.tree.total, 1e-12)
        weights = np.power(self.count * np.maximum(probabilities, 1e-12), -float(beta))
        weights /= max(float(weights.max(initial=1.0)), 1e-12)
        return {
            "indices": indices,
            "weights": weights.astype(np.float32)[:, None],
            "raster": self.rasters.batch(self.raster_id[indices]),
            "vector": self.vector[indices],
            "obstacle_distance": self.obstacle_distance[indices].astype(np.float32),
            "envelope": self.envelope[indices].astype(np.float32),
            "action": self.action[indices],
            "reward": self.reward[indices],
            "discount": self.discount[indices],
            "done": self.done[indices],
            "next_raster": self.rasters.batch(self.next_raster_id[indices]),
            "next_vector": self.next_vector[indices],
            "next_obstacle_distance": self.next_obstacle_distance[indices].astype(np.float32),
            "next_envelope": self.next_envelope[indices].astype(np.float32),
        }

    def update_priorities(self, indices, priorities) -> None:
        value = np.maximum(np.asarray(priorities, dtype=np.float64).reshape((-1,)), 1e-5)
        self.max_priority = max(self.max_priority, float(value.max(initial=1.0)))
        self.tree.update(np.asarray(indices, dtype=np.int64), np.power(value, self.alpha))

    @property
    def storage_stats(self):
        transition_bytes = sum(
            item.nbytes
            for item in (
                self.raster_id,
                self.next_raster_id,
                self.vector,
                self.next_vector,
                self.obstacle_distance,
                self.next_obstacle_distance,
                self.envelope,
                self.next_envelope,
                self.action,
                self.reward,
                self.discount,
                self.done,
            )
        )
        return {
            "transitions": int(self.count),
            "unique_rasters": len(self.rasters),
            "raster_bytes": self.rasters.bytes,
            "allocated_transition_bytes": int(transition_bytes),
        }


class ExpertReplay:
    """Compact supervised replay for certified route actions.

    Only current observations and expert actions are stored.  The SAC critic
    remains entirely off-policy and learns from real environment transitions;
    demonstrations regularize the actor toward feasible multi-cusp decisions.
    """

    def __init__(
        self,
        capacity: int,
        vector_dim: int,
        envelope_shape,
        obstacle_dim: int = 120,
        seed: int = 42,
    ):
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(int(seed))
        self.rasters = RasterStore()
        self.raster_id = np.full(self.capacity, -1, dtype=np.int64)
        self.vector = np.zeros((self.capacity, int(vector_dim)), dtype=np.float32)
        self.obstacle_distance = np.zeros(
            (self.capacity, int(obstacle_dim)), dtype=np.float16
        )
        self.envelope = np.zeros(
            (self.capacity,) + tuple(envelope_shape), dtype=np.float16
        )
        self.action = np.zeros((self.capacity, 2), dtype=np.float32)
        self.position = 0
        self.count = 0

    def __len__(self) -> int:
        return self.count

    def add(self, observation, action) -> None:
        index = self.position
        if self.count == self.capacity:
            self.rasters.release(self.raster_id[index])
        self.raster_id[index] = self.rasters.acquire(observation["raster"])
        self.vector[index] = observation["vector"]
        self.obstacle_distance[index] = observation["obstacle_distance"]
        self.envelope[index] = observation["envelope"]
        self.action[index] = np.asarray(action, dtype=np.float32)
        self.position = (self.position + 1) % self.capacity
        self.count = min(self.capacity, self.count + 1)

    def sample(self, batch_size: int) -> dict:
        if self.count < int(batch_size):
            raise RuntimeError("not enough expert samples")
        indices = self.rng.integers(0, self.count, size=int(batch_size))
        return {
            "raster": self.rasters.batch(self.raster_id[indices]),
            "vector": self.vector[indices],
            "obstacle_distance": self.obstacle_distance[indices].astype(np.float32),
            "envelope": self.envelope[indices].astype(np.float32),
            "action": self.action[indices],
        }

    @property
    def storage_stats(self) -> dict:
        transition_bytes = sum(
            item.nbytes
            for item in (
                self.raster_id,
                self.vector,
                self.obstacle_distance,
                self.envelope,
                self.action,
            )
        )
        return {
            "transitions": int(self.count),
            "unique_rasters": len(self.rasters),
            "raster_bytes": self.rasters.bytes,
            "allocated_transition_bytes": int(transition_bytes),
        }


@dataclass
class RawTransition:
    observation: dict
    action: np.ndarray
    reward: float
    next_observation: dict
    done: bool


class NStepAccumulator:
    def __init__(self, n_step: int, gamma: float):
        self.n_step = max(1, int(n_step))
        self.gamma = float(gamma)
        self.queue: Deque[RawTransition] = collections.deque()

    def append(self, transition: RawTransition) -> List[dict]:
        self.queue.append(transition)
        output = []
        if len(self.queue) >= self.n_step:
            output.append(self._pop_one())
        if transition.done:
            while self.queue:
                output.append(self._pop_one())
        return output

    def _pop_one(self) -> dict:
        total = 0.0
        discount = 1.0
        terminal = False
        next_observation = self.queue[0].next_observation
        for item in list(self.queue)[: self.n_step]:
            total += discount * float(item.reward)
            next_observation = item.next_observation
            terminal = bool(item.done)
            discount *= self.gamma
            if terminal:
                break
        first = self.queue.popleft()
        return {
            "observation": first.observation,
            "action": first.action,
            "reward": total,
            "next_observation": next_observation,
            "done": terminal,
            "discount": 0.0 if terminal else discount,
        }

    def clear(self) -> None:
        self.queue.clear()
