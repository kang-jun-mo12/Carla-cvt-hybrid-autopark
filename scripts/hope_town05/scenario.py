"""Procedural-only HOPE scenarios using CARLA vehicle geometry."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .config import HOPE_SCENARIO_FAMILIES, SystemConfig
from .contracts import ParkingScene
from .procedural import HOPEProceduralScenarioGenerator
from .vehicle import TeslaModel3Spec


class HOPEScenarioGenerator:
    """Sample HOPE Normal, Complex and Extreme procedural scenarios.

    Normal and Complex choose vertical/parallel parking with equal probability;
    Extreme is parallel-only. ``split`` selects an independent deterministic RNG
    stream but never loads a finite dataset, DLP bank, Town05 map or route.
    """

    def __init__(
        self,
        config: SystemConfig,
        vehicle: TeslaModel3Spec,
        seed: int = 42,
        split: str = "train",
        bank_path: Optional[str] = None,
    ) -> None:
        if bank_path is not None:
            raise ValueError("procedural-only generator does not accept a scenario bank")
        if tuple(config.scenario.families) != HOPE_SCENARIO_FAMILIES:
            raise ValueError("generator requires the procedural HOPE family set")
        split = str(split).lower()
        if split not in ("train", "validation", "all"):
            raise ValueError("HOPE split must be train, validation or all")
        self.config = config
        self.vehicle = vehicle
        self.split = split
        self.rng = np.random.default_rng(int(seed))
        self.procedural = HOPEProceduralScenarioGenerator(
            config, vehicle, seed=int(seed), split=split, rng=self.rng
        )

    def generate_semantic_scene(self, family: Optional[str] = None) -> ParkingScene:
        return self.generate(family, semantic_only=True)

    def generate(
        self,
        family: Optional[str] = None,
        semantic_only: bool = False,
        parking_type: Optional[str] = None,
    ) -> ParkingScene:
        selected = (
            str(self.rng.choice(self.config.scenario.families))
            if family is None else str(family)
        )
        if selected not in self.config.scenario.families:
            raise ValueError("unknown procedural HOPE family: {}".format(selected))
        scene = self.procedural.generate(
            selected, semantic_only=semantic_only, parking_type=parking_type
        )
        metadata = dict(scene.metadata or {})
        metadata["dataset_split"] = self.split
        metadata["sampling_case_count"] = "unbounded_procedural"
        return ParkingScene(
            scenario_id=scene.scenario_id,
            family=scene.family,
            start=scene.start,
            goal_rear_pose=scene.goal_rear_pose,
            slot_polygon=scene.slot_polygon,
            goal_vehicle_box=scene.goal_vehicle_box,
            obstacle_polygons=scene.obstacle_polygons,
            drivable_polygon=scene.drivable_polygon,
            metadata=metadata,
        )

