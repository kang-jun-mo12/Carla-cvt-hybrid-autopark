"""HOPE paper-style procedural parking scenes adapted to CARLA geometry.

This is a clean port of the scenario distribution in the public HOPE
``parking_map_normal.py``.  It preserves the four training groups used by the
paper (Normal, Complex, Extreme and DLP), the 50/50 bay/parallel choice inside
Normal and Complex, the parallel-only Extreme group, randomized parked cars
or polygonal boundaries, clutter, and Gaussian start headings.  It deliberately
does not run a route solver during reset.
"""

from __future__ import annotations

import math
import uuid
from typing import Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import Polygon

from .config import SystemConfig
from .contracts import KinematicState, ParkingScene, wrap_pi
from .geometry import (
    PolygonCollisionWorld,
    transform_points,
    vehicle_polygon,
    world_to_local,
)
from .vehicle import TeslaModel3Spec


PROCEDURAL_NORMAL = "procedural_normal"
PROCEDURAL_COMPLEX = "procedural_complex"
PROCEDURAL_EXTREME = "procedural_extreme"
PROCEDURAL_FAMILIES = (
    PROCEDURAL_NORMAL,
    PROCEDURAL_COMPLEX,
    PROCEDURAL_EXTREME,
)

FAMILY_DIFFICULTY = {
    PROCEDURAL_NORMAL: "Normal",
    PROCEDURAL_COMPLEX: "Complex",
    PROCEDURAL_EXTREME: "Extreme",
}


def _rectangle(
    center: Sequence[float], length: float, width: float, yaw: float
) -> Tuple[Tuple[float, float], ...]:
    local = np.asarray((
        (0.5 * length, 0.5 * width),
        (0.5 * length, -0.5 * width),
        (-0.5 * length, -0.5 * width),
        (-0.5 * length, 0.5 * width),
    ), dtype=np.float64)
    return tuple(map(tuple, transform_points(local, (center[0], center[1], yaw))))


def _rear_pose(
    center: Sequence[float], yaw: float, vehicle: TeslaModel3Spec
) -> Tuple[float, float, float]:
    return (
        float(center[0]) - vehicle.rear_axle_to_center_m * math.cos(yaw),
        float(center[1]) - vehicle.rear_axle_to_center_m * math.sin(yaw),
        wrap_pi(yaw),
    )


def _flip_about_center(
    pose: Sequence[float], vehicle: TeslaModel3Spec
) -> Tuple[float, float, float]:
    x, y, yaw = map(float, pose[:3])
    shift = 2.0 * vehicle.rear_axle_to_center_m
    return (
        x + shift * math.cos(yaw),
        y + shift * math.sin(yaw),
        wrap_pi(yaw + math.pi),
    )


class HOPEProceduralScenarioGenerator:
    """Generate the five procedural scenario categories reported by HOPE."""

    slot_length_m = 5.0
    slot_width_m = 2.55
    critical_obstacle_probability = 0.50
    noncritical_vehicle_probability = 0.70
    minimum_clearance_m = 0.10
    cvt_visibility_margin_m = 0.50

    def __init__(
        self,
        config: SystemConfig,
        vehicle: TeslaModel3Spec,
        seed: int = 42,
        split: str = "train",
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        split = str(split).lower()
        if split not in ("train", "validation", "all"):
            raise ValueError("procedural split must be train, validation or all")
        self.config = config
        self.vehicle = vehicle
        self.split = split
        self.rng = rng if rng is not None else np.random.default_rng(int(seed))

    def _gaussian(
        self, mean: float, standard_deviation: float, low: float, high: float
    ) -> float:
        return float(np.clip(self.rng.normal(mean, standard_deviation), low, high))

    def _parking_space_range(self, difficulty: str, parking_type: str) -> Tuple[float, float]:
        length, width = self.vehicle.length_m, self.vehicle.width_m
        if parking_type == "parallel":
            values = {
                "Normal": (1.25 * length, 1.25 * length + 0.50),
                "Complex": (length + 0.90, 1.25 * length),
                "Extreme": (length + 0.60, length + 0.90),
            }
        else:
            values = {
                "Normal": (width + 0.85, width + 1.20),
                "Complex": (width + 0.40, width + 0.85),
            }
        return values[difficulty]

    @staticmethod
    def _wall_distance(difficulty: str, parking_type: str) -> float:
        if parking_type == "parallel":
            return {"Normal": 4.5, "Complex": 4.0, "Extreme": 3.5}[difficulty]
        return {"Normal": 7.0, "Complex": 6.0}[difficulty]

    @staticmethod
    def _clutter_count(difficulty: str) -> int:
        return {"Normal": 3, "Complex": 5, "Extreme": 8}[difficulty]

    def _critical_clearances(self, free_space: float, occupied_size: float) -> Tuple[float, float]:
        total = free_space - occupied_size
        minimum = self.minimum_clearance_m + 0.015
        if total <= 2.0 * minimum:
            raise ValueError("parking-space range is incompatible with collision margin")
        left = float(self.rng.uniform(minimum, total - minimum))
        return left, total - left

    def _parked_vehicle(
        self, center: Sequence[float], yaw: float
    ) -> Tuple[Tuple[float, float], ...]:
        return _rectangle(center, self.vehicle.length_m, self.vehicle.width_m, yaw)

    def _irregular_side_boundary(
        self,
        parking_type: str,
        side: int,
        inner_clearance: float,
    ) -> Tuple[Tuple[float, float], ...]:
        """Create the large randomized boundary polygons used by public HOPE."""

        length, width = self.vehicle.length_m, self.vehicle.width_m
        if parking_type == "vertical":
            inner = side * (0.5 * width + inner_clearance)
            outer = side * 15.0
            low = -0.55 * length + float(self.rng.uniform(-0.25, 0.10))
            high = 0.55 * length + float(self.rng.uniform(-0.10, 0.25))
            points = ((low, inner), (high, inner + side * float(self.rng.uniform(0.0, 0.18))),
                      (high, outer), (low, outer))
        else:
            inner = side * (0.5 * length + inner_clearance)
            outer = side * 18.0
            low = -0.60 * width + float(self.rng.uniform(-0.15, 0.05))
            high = 0.60 * width + float(self.rng.uniform(-0.05, 0.15))
            points = ((inner, low), (inner + side * float(self.rng.uniform(0.0, 0.18)), high),
                      (outer, high), (outer, low))
        return tuple((float(x), float(y)) for x, y in points)

    def _critical_obstacles(
        self,
        parking_type: str,
        free_space: float,
    ) -> Tuple[list, list]:
        occupied = self.vehicle.width_m if parking_type == "vertical" else self.vehicle.length_m
        negative_clearance, positive_clearance = self._critical_clearances(free_space, occupied)
        obstacles, kinds = [], []
        for side, clearance in ((-1, negative_clearance), (1, positive_clearance)):
            if self.rng.random() < self.critical_obstacle_probability:
                obstacle = self._irregular_side_boundary(parking_type, side, clearance)
                kind = "irregular_boundary"
            else:
                yaw_noise = self._gaussian(0.0, math.pi / 36.0, -math.pi / 12.0, math.pi / 12.0)
                if parking_type == "vertical":
                    center = (
                        float(self.rng.normal(0.0, 0.06)),
                        side * (0.5 * self.vehicle.width_m + clearance + 0.5 * self.vehicle.width_m),
                    )
                    yaw = yaw_noise
                else:
                    center = (
                        side * (0.5 * self.vehicle.length_m + clearance + 0.5 * self.vehicle.length_m),
                        float(self.rng.normal(0.0, 0.06)),
                    )
                    yaw = yaw_noise
                obstacle = self._parked_vehicle(center, yaw)
                kind = "parked_vehicle"
            obstacles.append(obstacle)
            kinds.append(kind)

            # HOPE adds up to three non-critical neighboring parked vehicles.
            if kind == "parked_vehicle":
                count = 3 if parking_type == "vertical" else 2
                center_array = np.mean(np.asarray(obstacle, dtype=np.float64), axis=0)
                for neighbor_index in range(count):
                    if self.rng.random() > self.noncritical_vehicle_probability:
                        continue
                    step = neighbor_index + 1
                    if parking_type == "vertical":
                        neighbor_center = (
                            center_array[0] + float(self.rng.normal(0.0, 0.08)),
                            center_array[1] + side * step * (self.vehicle.width_m + 0.25),
                        )
                    else:
                        neighbor_center = (
                            center_array[0] + side * step * (self.vehicle.length_m + 0.25),
                            center_array[1] + float(self.rng.normal(0.0, 0.08)),
                        )
                    neighbor_yaw = self._gaussian(
                        0.0, math.pi / 36.0, -math.pi / 12.0, math.pi / 12.0
                    )
                    obstacles.append(self._parked_vehicle(neighbor_center, neighbor_yaw))
                    kinds.append("parked_vehicle")
        return obstacles, kinds

    def _curb(self, parking_type: str) -> Tuple[Tuple[float, float], ...]:
        if parking_type == "vertical":
            back = -0.5 * self.vehicle.length_m - 0.12
            return ((back - 1.0, -15.0), (back, -15.0),
                    (back, 15.0), (back - 1.0, 15.0))
        back = -0.5 * self.vehicle.width_m - 0.12
        return ((-18.0, back - 1.0), (18.0, back - 1.0), (18.0, back), (-18.0, back))

    def _clutter(
        self,
        parking_type: str,
        difficulty: str,
        obstacles: list,
    ) -> Tuple[list, list]:
        count = self._clutter_count(difficulty)
        wall_distance = self._wall_distance(difficulty, parking_type)
        goal_box = Polygon(_rectangle((0.0, 0.0), self.vehicle.length_m,
                                      self.vehicle.width_m, 0.0))
        occupied = [Polygon(item) for item in obstacles]
        if self.rng.random() < 0.20:
            if parking_type == "vertical":
                front = 0.5 * self.vehicle.length_m + wall_distance + 6.0
                wall = ((-15.0, front), (15.0, front), (15.0, front + 0.12), (-15.0, front + 0.12))
            else:
                front = 0.5 * self.vehicle.width_m + wall_distance + 6.0
                wall = ((-18.0, front), (18.0, front), (18.0, front + 0.12), (-18.0, front + 0.12))
            return [wall], ["far_wall"]

        generated, kinds = [], []
        for _ in range(count * 8):
            if len(generated) >= count:
                break
            if parking_type == "vertical":
                center = (
                    float(self.rng.uniform(0.5 * self.vehicle.length_m + wall_distance + 1.0,
                                           0.5 * self.vehicle.length_m + wall_distance + 6.0)),
                    float(self.rng.uniform(-12.5, 12.5)),
                )
            else:
                center = (
                    float(self.rng.uniform(-15.0, 15.0)),
                    float(self.rng.uniform(0.5 * self.vehicle.width_m + wall_distance + 1.0,
                                           0.5 * self.vehicle.width_m + wall_distance + 6.0)),
                )
            yaw = float(self.rng.uniform(-math.pi, math.pi))
            raw = np.asarray(self._parked_vehicle(center, yaw), dtype=np.float64)
            raw += self.rng.uniform(-0.20, 0.20, raw.shape)
            candidate = Polygon(raw).buffer(0)
            if not candidate.is_valid or candidate.area < 0.5 * self.vehicle.length_m * self.vehicle.width_m:
                continue
            protected = candidate.buffer(self.config.shield.obstacle_margin_m)
            if protected.intersects(goal_box) or any(protected.intersects(item) for item in occupied):
                continue
            polygon = tuple(map(tuple, np.asarray(candidate.exterior.coords[:-1], dtype=np.float64)))
            generated.append(polygon)
            kinds.append("irregular_obstacle")
            occupied.append(candidate)
        return generated, kinds

    def _sample_start(
        self,
        parking_type: str,
        difficulty: str,
        obstacles: Sequence[Sequence[Sequence[float]]],
        goal_box: Polygon,
    ) -> Optional[Tuple[float, float, float]]:
        obstacle_shapes = [Polygon(item).buffer(self.config.shield.obstacle_margin_m)
                           for item in obstacles]
        wall_distance = self._wall_distance(difficulty, parking_type)
        for _ in range(300):
            if parking_type == "vertical":
                center = (
                    float(self.rng.uniform(0.5 * self.vehicle.length_m + 1.0,
                                           0.5 * self.vehicle.length_m + wall_distance - 0.5)),
                    float(self.rng.uniform(-7.5, 7.5)),
                )
                road_yaw = -math.pi / 2.0
            else:
                center = (
                    float(self.rng.uniform(-9.0, 9.0)),
                    float(self.rng.uniform(0.5 * self.vehicle.width_m + 1.0,
                                           0.5 * self.vehicle.width_m + wall_distance - 0.5)),
                )
                road_yaw = 0.0
            yaw = road_yaw + self._gaussian(0.0, math.pi / 6.0, -math.pi / 2.0, math.pi / 2.0)
            if self.rng.random() < 0.5:
                yaw += math.pi
            pose = _rear_pose(center, yaw, self.vehicle)
            footprint = vehicle_polygon(self.vehicle, pose)
            if footprint.intersects(goal_box):
                continue
            if any(shape.intersects(footprint) for shape in obstacle_shapes):
                continue
            return pose
        return None

    def _target_fully_visible(
        self,
        slot: Sequence[Sequence[float]],
        start_pose: Sequence[float],
    ) -> bool:
        """Require the complete slot inside the live CVT's ego-centric crop."""

        half_extent = 0.5 * self.config.grid.extent_m
        usable = half_extent - self.cvt_visibility_margin_m
        local = world_to_local(slot, start_pose)
        return bool(np.all(np.abs(local[:, 0]) <= usable) and
                    np.all(np.abs(local[:, 1]) <= usable))

    def generate(
        self,
        family: str,
        semantic_only: bool = False,
        parking_type: Optional[str] = None,
    ) -> ParkingScene:
        family = str(family)
        if family not in PROCEDURAL_FAMILIES:
            raise ValueError("unknown HOPE procedural family: {}".format(family))
        difficulty = FAMILY_DIFFICULTY[family]
        if parking_type is None:
            parking_type = "parallel" if difficulty == "Extreme" else str(
                self.rng.choice(("vertical", "parallel"))
            )
        parking_type = str(parking_type).lower()
        if parking_type not in ("vertical", "parallel"):
            raise ValueError("parking_type must be vertical or parallel")
        if difficulty == "Extreme" and parking_type != "parallel":
            raise ValueError("HOPE defines Extreme only for parallel parking")

        for attempt in range(1, self.config.scenario.max_generation_attempts + 1):
            low, high = self._parking_space_range(difficulty, parking_type)
            free_space = float(self.rng.uniform(low, high))
            obstacles, kinds = self._critical_obstacles(parking_type, free_space)
            obstacles.insert(0, self._curb(parking_type))
            kinds.insert(0, "curb_wall")
            clutter, clutter_kinds = self._clutter(parking_type, difficulty, obstacles)
            obstacles.extend(clutter)
            kinds.extend(clutter_kinds)

            local_goal_pose = _rear_pose((0.0, 0.0), 0.0, self.vehicle)
            local_goal_box = vehicle_polygon(self.vehicle, local_goal_pose)
            local_start_pose = self._sample_start(
                parking_type, difficulty, obstacles, local_goal_box
            )
            if local_start_pose is None:
                continue
            nominal_yaw = math.pi / 2.0 if parking_type == "vertical" else 0.0
            scene_yaw = nominal_yaw + self._gaussian(
                0.0, math.pi / 36.0, -math.pi / 12.0, math.pi / 12.0
            )
            cosine, sine = math.cos(scene_yaw), math.sin(scene_yaw)

            def rotate_pose(pose):
                return (
                    cosine * pose[0] - sine * pose[1],
                    sine * pose[0] + cosine * pose[1],
                    wrap_pi(pose[2] + scene_yaw),
                )

            obstacles = [
                tuple(map(tuple, transform_points(item, (0.0, 0.0, scene_yaw))))
                for item in obstacles
            ]
            start_pose = rotate_pose(local_start_pose)
            goal_pose = rotate_pose(local_goal_pose)
            # Public HOPE flips the parallel target so the final heading agrees
            # with the sampled start direction while preserving the footprint.
            target_flipped = False
            if parking_type == "parallel" and math.cos(start_pose[2]) < 0.0:
                goal_pose = _flip_about_center(goal_pose, self.vehicle)
                target_flipped = True

            slot = _rectangle(
                (0.0, 0.0), self.slot_length_m, self.slot_width_m, scene_yaw
            )
            if not self._target_fully_visible(slot, start_pose):
                continue
            goal_box_tuple = tuple(map(tuple, np.asarray(
                vehicle_polygon(self.vehicle, goal_pose).exterior.coords[:-1]
            )))
            all_points = [np.asarray(slot), np.asarray(goal_box_tuple),
                          np.asarray([[start_pose[0], start_pose[1]]])]
            all_points.extend(np.asarray(item) for item in obstacles)
            stacked = np.concatenate(all_points, axis=0)
            margin = 10.0
            xmin, ymin = np.floor(stacked.min(axis=0) - margin)
            xmax, ymax = np.ceil(stacked.max(axis=0) + margin)
            drivable = ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax))
            scene = ParkingScene(
                scenario_id="hope-procedural-{}-{}".format(
                    family, uuid.uuid4().hex[:10]
                ),
                family=family,
                start=KinematicState(*start_pose),
                goal_rear_pose=goal_pose,
                slot_polygon=slot,
                goal_vehicle_box=goal_box_tuple,
                obstacle_polygons=tuple(obstacles),
                drivable_polygon=drivable,
                metadata={
                    "slot_id": "{}_{}_target".format(family, parking_type),
                    "row": family,
                    "source": "hope_tactics2d_procedural_carla_adapted",
                    "generation_mode": "paper_procedural_geometry_no_path_precheck",
                    "route_precomputed": False,
                    "route_certification": "none",
                    "generation_attempt": attempt,
                    "dataset_split": self.split,
                    "parking_type": parking_type,
                    "difficulty": difficulty,
                    "parking_space_m": free_space,
                    "parking_space_range_m": (low, high),
                    "approach_clearance_m": self._wall_distance(difficulty, parking_type),
                    "requested_clutter_count": self._clutter_count(difficulty),
                    "obstacle_kinds": tuple(kinds),
                    "parked_vehicle_count": sum(item == "parked_vehicle" for item in kinds),
                    "irregular_obstacle_count": sum("irregular" in item for item in kinds),
                    "semantic_pretraining": bool(semantic_only),
                    "target_orientation_flipped": target_flipped,
                    "slot_length_m": self.slot_length_m,
                    "slot_width_m": self.slot_width_m,
                    "target_slot_fully_visible_at_reset": True,
                    "cvt_crop_extent_m": self.config.grid.extent_m,
                    "cvt_visibility_margin_m": self.cvt_visibility_margin_m,
                    "ego_blueprint": self.vehicle.blueprint,
                    "ego_length_m": self.vehicle.length_m,
                    "ego_width_m": self.vehicle.width_m,
                    "ego_wheelbase_m": self.vehicle.wheelbase_m,
                    "paper_heading_distribution": "N(0,pi/6), clipped +/-pi/2, optional pi flip",
                    "goal_heading_distribution": "nominal + N(0,pi/36), clipped +/-pi/12",
                },
            )
            world = PolygonCollisionWorld(
                scene, self.vehicle, self.config.shield.obstacle_margin_m
            )
            if world.check_pose(scene.start.pose).valid and world.check_pose(
                scene.goal_rear_pose
            ).valid:
                return scene
        raise RuntimeError(
            "failed to generate valid {} {} scene after {} attempts".format(
                difficulty, parking_type, self.config.scenario.max_generation_attempts
            )
        )
