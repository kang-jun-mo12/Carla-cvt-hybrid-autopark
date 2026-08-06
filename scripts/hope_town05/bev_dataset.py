"""Procedural-only HOPE semantic-BEV dataset for encoder pretraining."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import SystemConfig
from .geometry import LocalSensorRenderer
from .scenario import HOPEScenarioGenerator
from .vehicle import TeslaModel3Spec


SEMANTIC_RGB_TO_CLASS = {
    (0, 0, 0): 0,
    (255, 255, 255): 1,
    (105, 105, 105): 2,
    (0, 210, 70): 3,
    (255, 210, 0): 4,
    (30, 110, 255): 5,
}


def semantic_labels_from_bev(bev: np.ndarray) -> np.ndarray:
    value = np.asarray(bev, dtype=np.uint8)
    if value.shape != (3, 64, 64):
        raise ValueError("semantic BEV must be uint8 [3,64,64]")
    rgb = value.transpose(1, 2, 0)
    labels = np.zeros((64, 64), dtype=np.int64)
    for color, class_index in SEMANTIC_RGB_TO_CLASS.items():
        labels[np.all(rgb == np.asarray(color, dtype=np.uint8), axis=2)] = class_index
    return labels


class HOPESemanticBEVDataset(Dataset):
    """Deterministically regenerate a family-balanced HOPE scene per index."""

    def __init__(
        self,
        config: SystemConfig,
        vehicle: TeslaModel3Spec,
        sample_count: int,
        seed: int,
        split: str = "train",
        cache_samples: bool = True,
    ) -> None:
        self.config = config
        self.vehicle = vehicle
        self.sample_count = int(sample_count)
        self.seed = int(seed)
        self.split = str(split)
        if self.split not in ("train", "validation"):
            raise ValueError("semantic dataset split must be train or validation")
        self.renderer = LocalSensorRenderer(config.grid)
        self.cache_samples = bool(cache_samples)
        self._bev_cache = (
            np.empty((self.sample_count, 3, 64, 64), dtype=np.uint8)
            if self.cache_samples else None
        )
        self._label_cache = (
            np.empty((self.sample_count, 64, 64), dtype=np.uint8)
            if self.cache_samples else None
        )
        self._cached = (
            np.zeros(self.sample_count, dtype=np.bool_)
            if self.cache_samples else None
        )
        if self.sample_count < 1:
            raise ValueError("sample_count must be positive")

    def __len__(self) -> int:
        return self.sample_count

    def __getitem__(self, index: int):
        if self._cached is not None and self._cached[index]:
            assert self._bev_cache is not None and self._label_cache is not None
            return (
                torch.from_numpy(self._bev_cache[index]),
                torch.from_numpy(self._label_cache[index]),
            )
        item_seed = self.seed + 1_000_003 * int(index)
        generator = HOPEScenarioGenerator(
            self.config, self.vehicle, seed=item_seed, split=self.split
        )
        family = self.config.scenario.families[
            int(index) % len(self.config.scenario.families)
        ]
        scene = generator.generate_semantic_scene(family)
        state = scene.start
        # Pretraining still needs the history semantic class, but it must not
        # reintroduce a solved parking route. Draw a short ego-relative trace
        # behind the sampled start pose solely as an image augmentation.
        rng = np.random.default_rng(item_seed + 17)
        curvature = float(rng.uniform(-0.08, 0.08))
        history = []
        for distance in np.linspace(3.0, 0.0, 9):
            yaw = state.yaw - curvature * distance
            history.append((
                state.x - distance * np.cos(yaw),
                state.y - distance * np.sin(yaw),
            ))
        bev = self.renderer.semantic_bev(scene, state, history)
        labels = semantic_labels_from_bev(bev)
        if self._cached is not None:
            assert self._bev_cache is not None and self._label_cache is not None
            self._bev_cache[index] = bev
            self._label_cache[index] = labels.astype(np.uint8)
            self._cached[index] = True
            return (
                torch.from_numpy(self._bev_cache[index]),
                torch.from_numpy(self._label_cache[index]),
            )
        return torch.from_numpy(bev.copy()), torch.from_numpy(labels)
