"""Fast full-map Town05 parking curriculum for static RL-OGM training."""

from __future__ import annotations

import math
import heapq
import time
from dataclasses import dataclass, replace
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from hybrid_astar_8ch_bev import (
    HybridAStarPlanner,
    PlannerConfig,
    VehicleConfig,
    rectangle_polygon,
    wrap_pi,
)

from .collision import FastCollisionChecker
from .config import EnvConfig, GridConfig
from .contract import StaticOGM, StaticScenario
from .global_map import FullParkingMapGT, ParkingSlotGT, load_full_parking_map
from .kinematics import KinematicState, integrate_action
from .rs_connector import ReedsSheppGoalConnector, evaluate_terminal_docks


# Exact CARLA 0.9.15 bounding boxes queried from the same six blueprints used
# by parking_data_collector.py. Values are actor-local metres.
@dataclass(frozen=True)
class ParkedVehicleSpec:
    blueprint: str
    length_m: float
    width_m: float
    bbox_center_x_m: float = 0.0
    bbox_center_y_m: float = 0.0


PARKED_VEHICLE_SPECS = (
    ParkedVehicleSpec("vehicle.audi.tt", 4.1812100410, 1.9941171408, -0.0003710923, 0.0000010311),
    ParkedVehicleSpec("vehicle.citroen.c3", 3.9876849651, 1.8508483171, 0.0000016972, 0.0023681684),
    ParkedVehicleSpec("vehicle.mini.cooper_s", 3.8058001995, 1.9702756405, -0.0000001662, -0.0000598142),
    ParkedVehicleSpec("vehicle.nissan.micra", 3.6333758831, 1.8451137543, 0.0000026933, 0.0009692344),
    ParkedVehicleSpec("vehicle.toyota.prius", 4.5135226250, 2.0068144798, 0.0019880121, -0.0003836359),
    ParkedVehicleSpec("vehicle.tesla.model3", 4.7917795181, 2.1634500027, 0.0292194150, 0.0000045085),
)

# Exact CVT data-collection distribution.
PARKED_LONGITUDINAL_JITTER_M = 0.18
PARKED_LATERAL_JITTER_M = 0.12
PARKED_YAW_JITTER_RAD = math.radians(4.0)
PARKED_REVERSE_PROBABILITY = 0.50
PEDESTRIAN_RADIUS_M = math.sqrt(0.32 / math.pi)
PEDESTRIAN_VERTICES = 32
PEDESTRIAN_MIN_RANGE_M = 2.0
PEDESTRIAN_MAX_RANGE_M = 9.0
PEDESTRIAN_VEHICLE_CLEARANCE_M = 0.55
PEDESTRIAN_EGO_CLEARANCE_M = 1.25
PEDESTRIAN_PAIR_CLEARANCE_M = 0.75


def _transform_point(point, origin, yaw):
    dx = float(point[0]) - float(origin[0])
    dy = float(point[1]) - float(origin[1])
    c = math.cos(yaw)
    s = math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


def _transform_pose(pose, origin, yaw):
    x, y = _transform_point(pose[:2], origin, yaw)
    return x, y, wrap_pi(float(pose[2]) - yaw)


def _polygon_mask(polygons: Iterable[Sequence[Sequence[float]]], grid: GridConfig) -> np.ndarray:
    image = Image.new("L", (grid.width, grid.height), 0)
    draw = ImageDraw.Draw(image)
    for polygon in polygons:
        pixels = []
        for x, y in polygon:
            col = (float(y) - grid.y_min) / (grid.y_max - grid.y_min) * grid.width
            row = (grid.x_max - float(x)) / (grid.x_max - grid.x_min) * grid.height
            pixels.append((int(round(col)), int(round(row))))
        if len(pixels) >= 3:
            draw.polygon(pixels, fill=1)
    return np.asarray(image, dtype=np.uint8).copy()


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    source = np.asarray(mask > 0, dtype=bool)
    output = source.copy()
    h, w = source.shape
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr * dr + dc * dc > radius * radius:
                continue
            src_r0 = max(0, -dr)
            src_r1 = min(h, h - dr)
            src_c0 = max(0, -dc)
            src_c1 = min(w, w - dc)
            output[src_r0 + dr : src_r1 + dr, src_c0 + dc : src_c1 + dc] |= source[
                src_r0:src_r1, src_c0:src_c1
            ]
    return output.astype(np.uint8)


def _circle_polygon(center, radius: float, vertices: int = PEDESTRIAN_VERTICES):
    return tuple(
        (
            float(center[0]) + radius * math.cos(2.0 * math.pi * i / vertices),
            float(center[1]) + radius * math.sin(2.0 * math.pi * i / vertices),
        )
        for i in range(vertices)
    )


def _point_in_polygon(point, polygon) -> bool:
    x, y = map(float, point[:2])
    inside = False
    for i, current in enumerate(polygon):
        previous = polygon[i - 1]
        x1, y1 = map(float, previous[:2])
        x2, y2 = map(float, current[:2])
        if (y1 > y) != (y2 > y):
            crossing = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < crossing:
                inside = not inside
    return inside


def _orientation(a, b, c):
    return (float(b[0]) - float(a[0])) * (float(c[1]) - float(a[1])) - (
        float(b[1]) - float(a[1])
    ) * (float(c[0]) - float(a[0]))


def _segments_intersect(a, b, c, d) -> bool:
    o1 = _orientation(a, b, c)
    o2 = _orientation(a, b, d)
    o3 = _orientation(c, d, a)
    o4 = _orientation(c, d, b)
    if o1 * o2 < 0.0 and o3 * o4 < 0.0:
        return True
    eps = 1e-10

    def on_segment(p, q, r):
        return (
            min(float(p[0]), float(r[0])) - eps <= float(q[0]) <= max(float(p[0]), float(r[0])) + eps
            and min(float(p[1]), float(r[1])) - eps <= float(q[1]) <= max(float(p[1]), float(r[1])) + eps
        )

    return (
        (abs(o1) <= eps and on_segment(a, c, b))
        or (abs(o2) <= eps and on_segment(a, d, b))
        or (abs(o3) <= eps and on_segment(c, a, d))
        or (abs(o4) <= eps and on_segment(c, b, d))
    )


def _point_segment_distance(point, a, b) -> float:
    p = np.asarray(point[:2], dtype=np.float64)
    p0 = np.asarray(a[:2], dtype=np.float64)
    p1 = np.asarray(b[:2], dtype=np.float64)
    delta = p1 - p0
    denom = float(np.dot(delta, delta))
    if denom <= 1e-15:
        return float(np.linalg.norm(p - p0))
    t = float(np.clip(np.dot(p - p0, delta) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (p0 + t * delta)))


def _polygon_distance(first, second) -> float:
    if any(_point_in_polygon(point, second) for point in first) or any(
        _point_in_polygon(point, first) for point in second
    ):
        return 0.0
    best = float("inf")
    for i, a in enumerate(first):
        b = first[(i + 1) % len(first)]
        for j, c in enumerate(second):
            d = second[(j + 1) % len(second)]
            if _segments_intersect(a, b, c, d):
                return 0.0
            best = min(
                best,
                _point_segment_distance(a, c, d),
                _point_segment_distance(b, c, d),
                _point_segment_distance(c, a, b),
                _point_segment_distance(d, a, b),
            )
    return float(best)


def _polygon_inside(inner, outer) -> bool:
    return all(_point_in_polygon(point, outer) for point in inner)


def _polygons_overlap(first, second) -> bool:
    """Fast separating-axis overlap test for convex footprint polygons."""

    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    for polygon in (a, b):
        edges = np.roll(polygon, -1, axis=0) - polygon
        for edge in edges:
            axis = np.asarray([-edge[1], edge[0]], dtype=np.float64)
            if float(np.dot(axis, axis)) <= 1e-15:
                continue
            pa = a @ axis
            pb = b @ axis
            if float(pa.max()) < float(pb.min()) or float(pb.max()) < float(pa.min()):
                return False
    return True


def _circle_polygon_clearance(center, radius: float, polygon) -> float:
    if _point_in_polygon(center, polygon):
        return -float(radius)
    distance = min(
        _point_segment_distance(center, polygon[index - 1], polygon[index])
        for index in range(len(polygon))
    )
    return float(distance - radius)


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    turn_angle_deg: float
    lateral_offset_m: float
    outward_min_m: float
    outward_max_m: float
    parked_min_fraction: float
    parked_max_fraction: float
    pedestrian_max_count: int
    safety_dilation_cells: int
    pedestrian_route_block_probability: float
    paper_difficulty: str
    parallel_probability: float
    perpendicular_omnidirectional_probability: float
    parallel_omnidirectional_probability: float
    parallel_side_aligned_probability: float


# Difficulty changes only the sampling distribution. The map, stall geometry,
# vehicle dimensions, pedestrian footprint, and OGM contract never change.
CURRICULUM = (
    # Geometry is learned before pedestrian avoidance. The final stage restores
    # the full hard distribution; these stages change order, not the objective.
    CurriculumStage(
        "geometry_bootstrap_no_ped",
        12.0, 0.35, 5.1, 6.1, 0.25, 0.35, 0, 1, 0.00,
        "Normal", 0.00, 0.00, 0.00, 0.00,
    ),
    CurriculumStage(
        "perpendicular_core_no_ped",
        40.0, 1.00, 5.3, 7.0, 0.25, 0.45, 0, 2, 0.00,
        "Normal", 0.00, 0.15, 0.00, 0.00,
    ),
    CurriculumStage(
        "perpendicular_omni_no_ped",
        90.0, 2.20, 5.5, 8.0, 0.30, 0.55, 0, 2, 0.00,
        "Normal", 0.00, 0.50, 0.00, 0.00,
    ),
    CurriculumStage(
        "parallel_normal_no_ped",
        90.0, 2.20, 5.5, 8.0, 0.30, 0.55, 0, 2, 0.00,
        "Normal", 0.50, 0.35, 0.00, 0.15,
    ),
    CurriculumStage(
        "mixed_static_pedestrians",
        135.0, 3.00, 5.5, 8.7, 0.40, 0.65, 2, 2, 0.00,
        "Complex", 2.0 / 7.0, 0.45, 0.20, 0.15,
    ),
    CurriculumStage(
        "mixed_pedestrian_detours",
        180.0, 4.00, 5.5, 9.0, 0.45, 0.70, 4, 3, 0.35,
        "Complex", 2.0 / 7.0, 0.45, 0.35, 0.15,
    ),
    CurriculumStage(
        "full_extreme",
        180.0, 4.00, 5.5, 9.0, 0.50, 0.70, 6, 3, 0.75,
        "Extreme", 2.0 / 7.0, 0.45, 0.45, 0.15,
    ),
)


class FullMapParkingSampler:
    """Sample every episode from the real 60-slot Town05 CVT GT map."""

    def __init__(
        self,
        vehicle: Optional[VehicleConfig] = None,
        grid: GridConfig = GridConfig(),
        env_config: EnvConfig = EnvConfig(),
        seed: int = 42,
        parking_map_path: Optional[str] = None,
        route_oracle_max_time_s: float = 1.0,
    ):
        self.vehicle = vehicle or VehicleConfig()
        self.grid = grid
        self.env_config = env_config
        self.route_oracle_max_time_s = max(0.10, float(route_oracle_max_time_s))
        self.rng = np.random.default_rng(int(seed))
        self.counter = 0
        self.map: FullParkingMapGT = load_full_parking_map(parking_map_path)

    @staticmethod
    def _parallel_gap_range(vehicle_length: float, difficulty: str) -> Tuple[float, float]:
        """HOPE Table-I thresholds and official generator ranges."""

        length = float(vehicle_length)
        normal_min = max(length + 1.0, 1.25 * length)
        complex_min = max(length + 0.9, 1.20 * length)
        extreme_min = max(length + 0.6, 1.10 * length)
        if difficulty == "Normal":
            return normal_min, normal_min + 0.5
        if difficulty == "Complex":
            return complex_min, normal_min
        if difficulty == "Extreme":
            return extreme_min, complex_min
        raise ValueError("unknown paper difficulty: {}".format(difficulty))

    @staticmethod
    def _paper_drive_space(difficulty: str) -> float:
        return {"Normal": 4.5, "Complex": 4.0, "Extreme": 3.5}[difficulty]

    def _parallel_operational_gap_range(self, difficulty: str) -> Tuple[float, float]:
        """Paper clearance plus the deployment collision envelope.

        HOPE defines difficulty from the physical vehicle length.  Our exact
        deployment checker additionally expands the ego by its configured
        safety margin and half an OGM-cell diagonal.  Add that envelope at
        both ends so an "Extreme" sample preserves HOPE's physical slack
        instead of silently becoming raster-impossible.
        """

        paper_min, paper_max = self._parallel_gap_range(
            self.vehicle.length,
            difficulty,
        )
        end_envelope = (
            float(self.vehicle.safety_margin)
            + math.sqrt(2.0)
            * 0.5
            * float(self.grid.resolution)
            * max(0.0, float(self.vehicle.raster_cell_margin_scale))
        )
        return paper_min + 2.0 * end_envelope, paper_max + 2.0 * end_envelope

    def _parallel_target(self, stage: CurriculumStage) -> ParkingSlotGT:
        """Anchor a paper-style parallel bay to a real Town05 lot boundary."""

        lot = np.asarray(self.map.lot_polygon_world, dtype=np.float64)
        centroid = lot.mean(axis=0)
        # East and west boundaries are long enough for a target gap plus the
        # two mandatory parked vehicles while leaving room at both ends.
        boundary_name, edge_start, edge_end = (
            ("east", 1, 2) if self.rng.random() < 0.5 else ("west", 3, 0)
        )
        first = lot[edge_start]
        last = lot[edge_end]
        edge = last - first
        edge_length = float(np.linalg.norm(edge))
        tangent = edge / max(1e-9, edge_length)
        fraction = float(self.rng.uniform(0.36, 0.64))
        anchor = first + fraction * edge
        inward = centroid - anchor
        inward /= max(1e-9, float(np.linalg.norm(inward)))
        # Keep the marked 2.55 m bay and the exact ego footprint clear of the
        # rasterized lot boundary, including the 0.1 m safety dilation and the
        # half-cell diagonal used by the deployment collision checker.
        gap_center = anchor + inward * (0.5 * 2.55 + 0.45)
        if self.rng.random() < 0.5:
            tangent = -tangent
        yaw = math.atan2(float(tangent[1]), float(tangent[0]))
        gap_min, gap_max = self._parallel_operational_gap_range(
            stage.paper_difficulty
        )
        if stage.paper_difficulty == "Extreme":
            # The lower part of HOPE's nominal Extreme range becomes
            # infeasible for our wider Tesla once the deployment safety
            # envelope is applied.  Sample the certified top 35% directly
            # instead of spending seconds repeatedly rejecting it.
            fraction = float(self.rng.uniform(0.65, 1.0))
            gap_length = gap_min + fraction * (gap_max - gap_min)
        else:
            gap_length = float(self.rng.uniform(gap_min, gap_max))
        slot_width = 2.55
        # Match HOPE's randomized front/rear clearance split, but retain the
        # deployment raster's half-cell uncertainty at both bumpers.  This is
        # a physical feasibility bound, not a planner-success filter.
        extra_length = max(0.0, gap_length - float(self.vehicle.length))
        minimum_end_clearance = (
            float(self.vehicle.safety_margin)
            + math.sqrt(2.0) * 0.5 * float(self.grid.resolution)
            + 0.08
        )
        split_limit = max(0.0, 0.5 * extra_length - minimum_end_clearance)
        split_offset = float(self.rng.uniform(-split_limit, split_limit))
        center = gap_center + split_offset * tangent
        polygon = tuple(
            tuple(map(float, point))
            for point in rectangle_polygon(gap_center, yaw, gap_length, slot_width)
        )
        return ParkingSlotGT(
            slot_id="parallel_{}_{}".format(
                boundary_name,
                stage.paper_difficulty.lower(),
            ),
            row="town05_boundary_{}".format(boundary_name),
            center=(float(center[0]), float(center[1])),
            yaw_rad=float(yaw),
            length_m=gap_length,
            width_m=slot_width,
            polygon_world=polygon,
        )

    def _parallel_parked_layout(
        self,
        target: ParkingSlotGT,
        stage: CurriculumStage,
    ):
        """Place the two defining cars first, then Town05 GT parked traffic."""

        sampled_polygons, sampled_metadata, _ = self._parked_layout(target, stage)
        heading = np.asarray(
            [math.cos(target.yaw_rad), math.sin(target.yaw_rad)],
            dtype=np.float64,
        )
        lot_centroid = np.asarray(self.map.lot_polygon_world, dtype=np.float64).mean(axis=0)
        left_normal = np.asarray([-heading[1], heading[0]], dtype=np.float64)
        inward = left_normal
        if float(np.dot(inward, lot_centroid - np.asarray(target.center))) < 0.0:
            inward = -inward

        gap_center = np.asarray(target.polygon_world, dtype=np.float64).mean(axis=0)
        protected_center = gap_center + 2.6 * inward
        protected_corridor = tuple(
            rectangle_polygon(
                protected_center,
                target.yaw_rad,
                19.0,
                7.2,
            )
        )
        filtered_polygons = []
        filtered_metadata = []
        for polygon, item in zip(sampled_polygons, sampled_metadata):
            if _polygons_overlap(polygon, target.polygon_world):
                continue
            if _polygons_overlap(polygon, protected_corridor):
                continue
            filtered_polygons.append(polygon)
            filtered_metadata.append(item)

        mandatory_polygons = []
        mandatory_metadata = []
        for role, sign in (("gap_front", 1.0), ("gap_back", -1.0)):
            spec = PARKED_VEHICLE_SPECS[
                int(self.rng.integers(0, len(PARKED_VEHICLE_SPECS)))
            ]
            distance = 0.5 * float(target.length_m) + 0.5 * float(spec.length_m)
            center = gap_center + sign * distance * heading
            polygon = tuple(
                rectangle_polygon(
                    center,
                    target.yaw_rad,
                    spec.length_m,
                    spec.width_m,
                )
            )
            if not _polygon_inside(polygon, self.map.lot_polygon_world):
                return None
            mandatory_polygons.append(polygon)
            mandatory_metadata.append(
                {
                    "slot_id": "parallel_{}".format(role),
                    "placement_role": role,
                    "blueprint": spec.blueprint,
                    "x": float(center[0]),
                    "y": float(center[1]),
                    "yaw_deg": math.degrees(target.yaw_rad),
                    "length_m": spec.length_m,
                    "width_m": spec.width_m,
                }
            )

        polygons = mandatory_polygons + filtered_polygons
        metadata = mandatory_metadata + filtered_metadata
        fraction = float(len(filtered_polygons)) / float(max(1, len(self.map.slots)))
        return polygons, metadata, fraction

    def _parallel_start_pose(
        self,
        target: ParkingSlotGT,
        stage: CurriculumStage,
        parked_polygons,
    ):
        """Use the official HOPE start distribution in the Town05 frame."""

        heading = np.asarray(
            [math.cos(target.yaw_rad), math.sin(target.yaw_rad)],
            dtype=np.float64,
        )
        lot_centroid = np.asarray(self.map.lot_polygon_world, dtype=np.float64).mean(axis=0)
        inward = np.asarray([-heading[1], heading[0]], dtype=np.float64)
        if float(np.dot(inward, lot_centroid - np.asarray(target.center))) < 0.0:
            inward = -inward
        drive_space = self._paper_drive_space(stage.paper_difficulty)
        for _ in range(320):
            # A parallel-parking manoeuvre is staged ahead of the gap in the
            # selected road direction.  The target road direction itself is
            # randomized, so both physical approach directions remain present.
            longitudinal = float(self.rng.uniform(0.75, 7.5))
            lateral = float(self.rng.uniform(3.12, max(3.13, drive_space - 0.12)))
            center = (
                np.asarray(target.center, dtype=np.float64)
                + longitudinal * heading
                + lateral * inward
            )
            yaw_error = float(
                np.clip(
                    self.rng.normal(0.0, math.pi / 6.0),
                    -math.pi / 2.0,
                    math.pi / 2.0,
                )
            )
            # The official generator flips the destination orientation when
            # the sampled start faces the opposite road direction.  Choosing
            # the target road direction above and sampling the same relative
            # Gaussian is the equivalent center-pose formulation here.
            yaw = wrap_pi(target.yaw_rad + yaw_error)
            rear = self.vehicle.center_to_rear(float(center[0]), float(center[1]), yaw)
            polygon = tuple(
                self.vehicle.corners_from_rear(
                    *rear,
                    margin=self.vehicle.safety_margin,
                )
            )
            if not _polygon_inside(polygon, self.map.lot_polygon_world):
                continue
            if any(_polygons_overlap(polygon, obstacle) for obstacle in parked_polygons):
                continue
            goal_distance = math.hypot(
                float(center[0]) - float(target.center[0]),
                float(center[1]) - float(target.center[1]),
            )
            if goal_distance > 9.0:
                continue
            return tuple(map(float, rear)), tuple(map(float, center)), float(yaw), polygon
        return None

    def _omnidirectional_start_target(
        self,
        target: ParkingSlotGT,
        obstacle_polygons,
        stage_id: int,
        forced_position_sector: Optional[int] = None,
        forced_yaw_sector: Optional[int] = None,
    ):
        """Choose a collision-free nearby pose across position and yaw sectors.

        Position bearing and vehicle yaw are stratified independently into 12
        sectors.  The constructive search still has to reach the sampled pose;
        this method only defines the desired start distribution.
        """

        heading = np.asarray(
            [math.cos(target.yaw_rad), math.sin(target.yaw_rad)],
            dtype=np.float64,
        )
        left_normal = np.asarray([-heading[1], heading[0]], dtype=np.float64)
        obstacle_arrays = tuple(
            np.asarray(polygon, dtype=np.float64) for polygon in obstacle_polygons
        )
        distance_bands = (
            ((3.20, 4.40),)
            if int(stage_id) <= 1
            else (
                ((3.20, 4.40), (4.40, 5.80))
                if int(stage_id) == 2
                else ((3.20, 4.40), (4.40, 5.80), (5.80, 7.20))
            )
        )
        constructive_margin = (
            float(self.vehicle.safety_margin)
            + math.sqrt(2.0)
            * 0.5
            * float(self.grid.resolution)
            * max(0.0, float(self.vehicle.raster_cell_margin_scale))
            + float(CURRICULUM[int(stage_id)].safety_dilation_cells)
            * float(self.grid.resolution)
        )
        for _ in range(320):
            position_sector = (
                int(self.rng.integers(0, 12))
                if forced_position_sector is None
                else int(forced_position_sector) % 12
            )
            yaw_sector = (
                int(self.rng.integers(0, 12))
                if forced_yaw_sector is None
                else int(forced_yaw_sector) % 12
            )
            distance_band = int(self.rng.integers(0, len(distance_bands)))
            bearing = wrap_pi(
                -math.pi
                + (position_sector + float(self.rng.uniform(0.12, 0.88)))
                * (2.0 * math.pi / 12.0)
            )
            yaw_relative = wrap_pi(
                -math.pi
                + (yaw_sector + float(self.rng.uniform(0.12, 0.88)))
                * (2.0 * math.pi / 12.0)
            )
            low, high = distance_bands[distance_band]
            distance = float(self.rng.uniform(low, high))
            longitudinal = distance * math.cos(bearing)
            lateral = distance * math.sin(bearing)
            center = (
                np.asarray(target.center, dtype=np.float64)
                + longitudinal * heading
                + lateral * left_normal
            )
            yaw = wrap_pi(target.yaw_rad + yaw_relative)
            rear = self.vehicle.center_to_rear(float(center[0]), float(center[1]), yaw)
            polygon = tuple(
                self.vehicle.corners_from_rear(
                    *rear,
                    margin=constructive_margin,
                )
            )
            if not _polygon_inside(polygon, self.map.lot_polygon_world):
                continue
            if any(
                _polygons_overlap(polygon, obstacle)
                for obstacle in obstacle_arrays
            ):
                continue
            return {
                "relative_pose": (
                    float(longitudinal),
                    float(lateral),
                    float(yaw_relative),
                ),
                "center_world": (float(center[0]), float(center[1])),
                "yaw_world": float(yaw),
                "position_sector": position_sector,
                "yaw_sector": yaw_sector,
                "distance_band": ("near", "medium", "far")[distance_band],
                "distance_m": float(distance),
                "bearing_deg": math.degrees(bearing),
                "relative_yaw_deg": math.degrees(yaw_relative),
            }
        return None

    def _parallel_constructive_start(
        self,
        target: ParkingSlotGT,
        stage: CurriculumStage,
        obstacle_polygons,
        max_time_s: float = 2.5,
        start_topology: str = "parallel_ahead",
        desired_start_relative: Optional[Tuple[float, float, float]] = None,
    ):
        """Search outward to a requested hard start topology, then reverse it.

        Searching from the exact parked pose makes path existence
        constructive.  The goal region is a broad, paper-compatible start
        distribution rather than one randomly selected exact pose, which is
        substantially cheaper than certifying arbitrary starts in an extreme
        parallel gap.
        """

        if start_topology not in (
            "parallel_ahead",
            "parallel_side_aligned",
            "perpendicular_cross_aisle",
            "omnidirectional_nearby",
        ):
            raise ValueError("unknown constructive start topology: {}".format(start_topology))
        if start_topology == "omnidirectional_nearby" and desired_start_relative is None:
            raise ValueError("omnidirectional_nearby requires desired_start_relative")

        goal_rear = self.vehicle.center_to_rear(
            target.center[0],
            target.center[1],
            target.yaw_rad,
        )
        heading = np.asarray(
            [math.cos(target.yaw_rad), math.sin(target.yaw_rad)],
            dtype=np.float64,
        )
        left_normal = np.asarray([-heading[1], heading[0]], dtype=np.float64)
        lot_centroid = np.asarray(self.map.lot_polygon_world, dtype=np.float64).mean(axis=0)
        inward = left_normal
        if start_topology == "perpendicular_cross_aisle":
            if self.rng.random() < 0.5:
                inward = -inward
        elif start_topology == "omnidirectional_nearby":
            inward = left_normal
        elif float(np.dot(inward, lot_centroid - np.asarray(target.center))) < 0.0:
            inward = -inward
        desired_cross_yaw = (
            math.pi / 2.0
            if float(np.dot(inward, left_normal)) > 0.0
            else -math.pi / 2.0
        )
        steer_out = self.vehicle.max_steer * (
            1.0 if float(np.dot(inward, left_normal)) > 0.0 else -1.0
        )
        target_steers = (
            steer_out,
            0.55 * steer_out,
            0.0,
            -0.55 * steer_out,
            -steer_out,
        )
        obstacle_arrays = tuple(
            np.asarray(polygon, dtype=np.float64) for polygon in obstacle_polygons
        )
        obstacle_min = np.asarray(
            [polygon.min(axis=0) for polygon in obstacle_arrays],
            dtype=np.float64,
        ) if obstacle_arrays else np.empty((0, 2), dtype=np.float64)
        obstacle_max = np.asarray(
            [polygon.max(axis=0) for polygon in obstacle_arrays],
            dtype=np.float64,
        ) if obstacle_arrays else np.empty((0, 2), dtype=np.float64)
        constructive_margin = (
            float(self.vehicle.safety_margin)
            + math.sqrt(2.0)
            * 0.5
            * float(self.grid.resolution)
            * max(0.0, float(self.vehicle.raster_cell_margin_scale))
            + float(stage.safety_dilation_cells) * float(self.grid.resolution)
        )

        def pose_valid(pose) -> bool:
            polygon = np.asarray(
                self.vehicle.corners_from_rear(
                    float(pose[0]),
                    float(pose[1]),
                    float(pose[2]),
                    margin=constructive_margin,
                ),
                dtype=np.float64,
            )
            if not _polygon_inside(polygon, self.map.lot_polygon_world):
                return False
            if not obstacle_arrays:
                return True
            lower = polygon.min(axis=0)
            upper = polygon.max(axis=0)
            possible = np.flatnonzero(
                np.all(obstacle_max >= lower[None, :], axis=1)
                & np.all(obstacle_min <= upper[None, :], axis=1)
            )
            return not any(
                _polygons_overlap(polygon, obstacle_arrays[index])
                for index in possible
            )

        if not pose_valid(goal_rear):
            return None
        micro_shield = replace(
            self.env_config.shield,
            decision_dt_s=0.10,
            forward_speed_mps=1.0,
            reverse_speed_mps=1.0,
        )
        initial = KinematicState(*map(float, goal_rear), steer=0.0, direction=1)
        nodes = [(initial, None, np.asarray([[*initial.pose, 1.0, 0.0]], dtype=np.float64), 0.0)]
        queue = [(0.0, 0, 0)]
        best_cost = {}
        counter = 0
        started = time.perf_counter()
        max_expansions = (
            28000
            if start_topology == "parallel_ahead"
            else (60000 if start_topology == "omnidirectional_nearby" else 48000)
        )
        expansions = 0
        maximum_lateral_reached = 0.0

        def state_key(state):
            center = self.vehicle.rear_to_center(state.x, state.y, state.yaw)
            delta = np.asarray(center[:2]) - np.asarray(target.center)
            longitudinal = float(np.dot(delta, heading))
            lateral = float(np.dot(delta, inward))
            yaw_error = wrap_pi(state.yaw - target.yaw_rad)
            return (
                int(round(longitudinal / 0.12)),
                int(round(lateral / 0.10)),
                int(round(yaw_error / math.radians(3.0))),
                int(round(state.steer / max(1e-9, self.vehicle.max_steer) * 4.0)),
                int(state.direction),
            )

        def goal_reached(longitudinal, lateral, yaw_relative) -> bool:
            distance = math.hypot(longitudinal, lateral)
            if start_topology == "parallel_ahead":
                return (
                    lateral >= 3.12
                    and 0.65 <= longitudinal <= 7.7
                    and abs(yaw_relative) <= math.radians(38.0)
                    and distance <= 9.0
                )
            if start_topology == "parallel_side_aligned":
                return (
                    3.05 <= lateral <= 4.80
                    and abs(longitudinal) <= 1.00
                    and abs(yaw_relative) <= math.radians(20.0)
                    and distance <= 5.20
                )
            if start_topology == "omnidirectional_nearby":
                desired_longitudinal, desired_lateral, desired_yaw = (
                    desired_start_relative
                )
                return (
                    math.hypot(
                        longitudinal - desired_longitudinal,
                        lateral - desired_lateral,
                    )
                    <= 0.75
                    and abs(wrap_pi(yaw_relative - desired_yaw))
                    <= math.radians(20.0)
                    and 2.75 <= distance <= 9.40
                )
            return (
                4.80 <= longitudinal <= 8.20
                and 2.00 <= lateral <= 4.80
                and abs(wrap_pi(yaw_relative - desired_cross_yaw))
                <= math.radians(22.0)
                and distance <= 9.20
            )

        def search_priority(cost, longitudinal, lateral, yaw_relative) -> float:
            if start_topology == "parallel_ahead":
                return (
                    float(cost)
                    - 2.4 * float(lateral)
                    + 0.10 * abs(float(longitudinal) - 3.5)
                    + 0.25 * abs(float(yaw_relative))
                )
            if start_topology == "parallel_side_aligned":
                lateral_progress = min(3.40, max(0.0, float(lateral)))
                return (
                    float(cost)
                    - 2.25 * lateral_progress
                    + 0.35 * abs(float(longitudinal))
                    + 0.12 * abs(float(lateral) - 3.40)
                    + 0.55 * abs(float(yaw_relative))
                )
            if start_topology == "omnidirectional_nearby":
                desired_longitudinal, desired_lateral, desired_yaw = (
                    desired_start_relative
                )
                position_error = math.hypot(
                    float(longitudinal) - desired_longitudinal,
                    float(lateral) - desired_lateral,
                )
                yaw_target_error = abs(
                    wrap_pi(float(yaw_relative) - desired_yaw)
                )
                return (
                    float(cost)
                    + 1.05 * position_error
                    + 0.85 * yaw_target_error
                )
            longitudinal_progress = min(6.20, max(0.0, float(longitudinal)))
            lateral_progress = min(3.20, max(0.0, float(lateral)))
            return (
                float(cost)
                - 1.20 * longitudinal_progress
                - 1.05 * lateral_progress
                + 0.18 * abs(float(longitudinal) - 6.20)
                + 0.22 * abs(float(lateral) - 3.20)
                + 0.70 * abs(wrap_pi(float(yaw_relative) - desired_cross_yaw))
            )

        best_cost[state_key(initial)] = 0.0
        solution_index = None
        while queue and expansions < max_expansions:
            if time.perf_counter() - started > float(max_time_s):
                break
            _priority, _order, node_index = heapq.heappop(queue)
            state, _parent, _segment, cost = nodes[node_index]
            center = self.vehicle.rear_to_center(state.x, state.y, state.yaw)
            delta = np.asarray(center[:2]) - np.asarray(target.center)
            longitudinal = float(np.dot(delta, heading))
            lateral = float(np.dot(delta, inward))
            maximum_lateral_reached = max(maximum_lateral_reached, lateral)
            yaw_relative = wrap_pi(state.yaw - target.yaw_rad)
            yaw_error = abs(yaw_relative)
            if goal_reached(longitudinal, lateral, yaw_relative):
                solution_index = node_index
                break
            expansions += 1
            # CARLA's low-speed Ackermann controller can turn the front wheels
            # while the vehicle is stopped.  These zero-distance steering
            # states are essential in a gap with only a few decimetres of
            # longitudinal clearance.
            for target_steer in target_steers:
                if abs(float(target_steer) - float(state.steer)) < 1e-5:
                    continue
                steered_state = KinematicState(
                    state.x,
                    state.y,
                    state.yaw,
                    float(target_steer),
                    state.direction,
                )
                steered_cost = float(cost + 0.04)
                key = state_key(steered_state)
                if steered_cost >= best_cost.get(key, float("inf")) - 1e-9:
                    continue
                best_cost[key] = steered_cost
                steer_segment = np.asarray(
                    [[
                        steered_state.x,
                        steered_state.y,
                        steered_state.yaw,
                        float(steered_state.direction),
                        steered_state.steer,
                    ]],
                    dtype=np.float64,
                )
                nodes.append((steered_state, node_index, steer_segment, steered_cost))
                child_index = len(nodes) - 1
                counter += 1
                heapq.heappush(
                    queue,
                    (
                        search_priority(
                            steered_cost,
                            longitudinal,
                            lateral,
                            yaw_relative,
                        ),
                        counter,
                        child_index,
                    ),
                )
            for direction in (1, -1):
                speed = 1.0 if direction > 0 else -1.0
                for target_steer in target_steers:
                    next_state, segment = integrate_action(
                        state,
                        target_steer,
                        speed,
                        self.vehicle,
                        micro_shield,
                    )
                    if not all(pose_valid(pose) for pose in segment[1:, :3]):
                        continue
                    next_center = self.vehicle.rear_to_center(
                        next_state.x,
                        next_state.y,
                        next_state.yaw,
                    )
                    next_delta = np.asarray(next_center[:2]) - np.asarray(target.center)
                    next_longitudinal = float(np.dot(next_delta, heading))
                    next_lateral = float(np.dot(next_delta, inward))
                    if start_topology == "omnidirectional_nearby":
                        lateral_min, lateral_max = -9.2, 9.2
                    else:
                        lateral_min = -0.50
                        lateral_max = 5.2 if start_topology == "parallel_ahead" else 6.2
                    if next_lateral < lateral_min or next_lateral > lateral_max:
                        continue
                    if abs(next_longitudinal) > 9.2:
                        continue
                    gear_cost = 0.35 if int(direction) != int(state.direction) else 0.0
                    steer_cost = 0.03 * abs(float(target_steer)) / max(
                        1e-9,
                        self.vehicle.max_steer,
                    )
                    next_cost = float(cost + 0.10 + gear_cost + steer_cost)
                    key = state_key(next_state)
                    if next_cost >= best_cost.get(key, float("inf")) - 1e-9:
                        continue
                    best_cost[key] = next_cost
                    nodes.append((next_state, node_index, segment, next_cost))
                    child_index = len(nodes) - 1
                    child_yaw_relative = wrap_pi(
                        next_state.yaw - target.yaw_rad
                    )
                    priority = search_priority(
                        next_cost,
                        next_longitudinal,
                        next_lateral,
                        child_yaw_relative,
                    )
                    counter += 1
                    heapq.heappush(queue, (priority, counter, child_index))

        if solution_index is None:
            self._parallel_search_stats = {
                "expansions": int(expansions),
                "nodes": int(len(nodes)),
                "queued": int(len(queue)),
                "maximum_lateral_m": float(maximum_lateral_reached),
                "elapsed_s": float(time.perf_counter() - started),
                "start_topology": start_topology,
            }
            return None
        segments = []
        cursor = solution_index
        while cursor is not None:
            _state, parent, segment, _cost = nodes[cursor]
            segments.append(segment)
            cursor = parent
        segments.reverse()
        rows = [segments[0][0].tolist()]
        for segment in segments[1:]:
            rows.extend(segment[1:].tolist())
        witness = np.asarray(rows, dtype=np.float64)
        final = nodes[solution_index][0]
        final_center = self.vehicle.rear_to_center(final.x, final.y, final.yaw)
        final_polygon = tuple(
            self.vehicle.corners_from_rear(
                final.x,
                final.y,
                final.yaw,
                margin=constructive_margin,
            )
        )
        self._parallel_search_stats = {
            "expansions": int(expansions),
            "nodes": int(len(nodes)),
            "queued": int(len(queue)),
            "maximum_lateral_m": float(maximum_lateral_reached),
            "elapsed_s": float(time.perf_counter() - started),
            "start_topology": start_topology,
        }
        return (
            tuple(map(float, final.pose)),
            tuple(map(float, final_center)),
            float(final.yaw),
            final_polygon,
            witness,
        )

    def _parallel_local_scene(
        self,
        target: ParkingSlotGT,
        stage: CurriculumStage,
        start,
        parked_world,
        pedestrians_world,
    ):
        start_rear_world, start_center_world, start_yaw_world, _ = start[:4]
        origin = start_center_world
        start_rear = _transform_pose(start_rear_world, origin, start_yaw_world)
        goal_rear_world = self.vehicle.center_to_rear(
            target.center[0],
            target.center[1],
            target.yaw_rad,
        )
        goal_rear = _transform_pose(goal_rear_world, origin, start_yaw_world)
        slot_polygon = tuple(
            _transform_point(point, origin, start_yaw_world)
            for point in target.polygon_world
        )
        parked = [
            tuple(_transform_point(point, origin, start_yaw_world) for point in polygon)
            for polygon in parked_world
        ]
        pedestrians = [
            tuple(_transform_point(point, origin, start_yaw_world) for point in polygon)
            for polygon in pedestrians_world
        ]
        lot_polygon = tuple(
            _transform_point(point, origin, start_yaw_world)
            for point in self.map.lot_polygon_world
        )
        vehicle_mask = _polygon_mask(parked, self.grid)
        pedestrian_mask = _polygon_mask(pedestrians, self.grid)
        inside_lot = _polygon_mask([lot_polygon], self.grid)
        outside_lot = np.asarray(inside_lot == 0, dtype=np.uint8)
        physical = np.maximum(np.maximum(vehicle_mask, pedestrian_mask), outside_lot)
        safety = _dilate(physical, stage.safety_dilation_cells)
        ogm = StaticOGM.from_layers(
            physical,
            safety_occupancy=safety,
            observed_space=np.ones_like(physical),
            grid=self.grid,
        )
        checker = FastCollisionChecker(ogm.hard_safety, self.vehicle)
        return {
            "origin": origin,
            "start_yaw_world": start_yaw_world,
            "start_rear": start_rear,
            "goal_rear": goal_rear,
            "goal_rear_world": goal_rear_world,
            "slot_polygon": slot_polygon,
            "ogm": ogm,
            "checker": checker,
            "vehicle_mask": vehicle_mask,
            "outside_lot": outside_lot,
        }

    def _parallel_route(self, scene):
        config = PlannerConfig(
            max_time_s=max(1.5, float(self.route_oracle_max_time_s)),
            max_expansions=60000,
            xy_resolution=0.25,
            yaw_resolution_deg=6.0,
            primitive_length=0.55,
            terminal_dock_enabled=False,
            analytic_distance=4.5,
            relaxed_analytic_distance=7.0,
            analytic_interval=8,
            analytic_min_expansions=12,
            analytic_refine_expansions=0,
            relaxed_refine_expansions=1,
        )
        result = HybridAStarPlanner(
            self.vehicle,
            config,
            scene["ogm"].hard_safety,
        ).plan(scene["start_rear"], scene["goal_rear"], start_direction=1)
        return result

    @staticmethod
    def _route_local_to_world(route_states, origin, start_yaw_world):
        c = math.cos(float(start_yaw_world))
        s = math.sin(float(start_yaw_world))
        rows = []
        for row in np.asarray(route_states, dtype=np.float64):
            rows.append(
                [
                    float(origin[0]) + c * float(row[0]) - s * float(row[1]),
                    float(origin[1]) + s * float(row[0]) + c * float(row[1]),
                    wrap_pi(float(row[2]) + float(start_yaw_world)),
                    float(row[3]),
                    float(row[4]),
                ]
            )
        return np.asarray(rows, dtype=np.float64)

    def _parked_layout(self, target: ParkingSlotGT, stage: CurriculumStage):
        available = [slot for slot in self.map.slots if slot.slot_id != target.slot_id]
        fraction = float(self.rng.uniform(stage.parked_min_fraction, stage.parked_max_fraction))
        count = int(np.clip(round(fraction * len(self.map.slots)), 1, len(available)))
        chosen = self.rng.choice(len(available), size=count, replace=False)
        polygons = []
        metadata = []
        for slot_index in chosen:
            slot = available[int(slot_index)]
            spec = PARKED_VEHICLE_SPECS[int(self.rng.integers(0, len(PARKED_VEHICLE_SPECS)))]
            longitudinal = float(self.rng.uniform(-PARKED_LONGITUDINAL_JITTER_M, PARKED_LONGITUDINAL_JITTER_M))
            lateral = float(self.rng.uniform(-PARKED_LATERAL_JITTER_M, PARKED_LATERAL_JITTER_M))
            c = math.cos(slot.yaw_rad)
            s = math.sin(slot.yaw_rad)
            actor_x = slot.center[0] + c * longitudinal - s * lateral
            actor_y = slot.center[1] + s * longitudinal + c * lateral
            yaw = wrap_pi(
                slot.yaw_rad
                + (math.pi if self.rng.random() < PARKED_REVERSE_PROBABILITY else 0.0)
                + float(self.rng.uniform(-PARKED_YAW_JITTER_RAD, PARKED_YAW_JITTER_RAD))
            )
            bbox_x = actor_x + math.cos(yaw) * spec.bbox_center_x_m - math.sin(yaw) * spec.bbox_center_y_m
            bbox_y = actor_y + math.sin(yaw) * spec.bbox_center_x_m + math.cos(yaw) * spec.bbox_center_y_m
            polygon = tuple(rectangle_polygon((bbox_x, bbox_y), yaw, spec.length_m, spec.width_m))
            polygons.append(polygon)
            metadata.append(
                {
                    "slot_id": slot.slot_id,
                    "blueprint": spec.blueprint,
                    "x": actor_x,
                    "y": actor_y,
                    "yaw_deg": math.degrees(yaw),
                    "length_m": spec.length_m,
                    "width_m": spec.width_m,
                }
            )
        return polygons, metadata, fraction

    def _start_pose(self, target: ParkingSlotGT, stage: CurriculumStage, parked_polygons):
        lot = self.map.lot_polygon_world
        heading = np.asarray([math.cos(target.yaw_rad), math.sin(target.yaw_rad)], dtype=np.float64)
        normal = np.asarray([-heading[1], heading[0]], dtype=np.float64)
        for _ in range(160):
            outward = float(self.rng.uniform(stage.outward_min_m, stage.outward_max_m))
            lateral = float(self.rng.uniform(-stage.lateral_offset_m, stage.lateral_offset_m))
            center = np.asarray(target.center) + outward * heading + lateral * normal
            yaw = wrap_pi(
                target.yaw_rad
                + math.radians(float(self.rng.uniform(-stage.turn_angle_deg, stage.turn_angle_deg)))
            )
            rear = self.vehicle.center_to_rear(float(center[0]), float(center[1]), yaw)
            polygon = tuple(self.vehicle.corners_from_rear(*rear, margin=self.vehicle.safety_margin))
            if not _polygon_inside(polygon, lot):
                continue
            if any(_polygons_overlap(polygon, obstacle) for obstacle in parked_polygons):
                continue
            return tuple(map(float, rear)), tuple(map(float, center)), float(yaw), polygon
        return None

    def _constructive_start(
        self,
        target: ParkingSlotGT,
        stage: CurriculumStage,
        obstacle_polygons,
    ):
        """Roll out from the goal through all pre-placed static obstacles."""

        goal_rear = self.vehicle.center_to_rear(
            target.center[0], target.center[1], target.yaw_rad
        )
        motion_per_decision = (
            float(self.env_config.shield.forward_speed_mps)
            * float(self.env_config.shield.decision_dt_s)
        )
        obstacle_arrays = tuple(
            np.asarray(polygon, dtype=np.float64) for polygon in obstacle_polygons
        )
        if obstacle_arrays:
            obstacle_min = np.asarray(
                [polygon.min(axis=0) for polygon in obstacle_arrays],
                dtype=np.float64,
            )
            obstacle_max = np.asarray(
                [polygon.max(axis=0) for polygon in obstacle_arrays],
                dtype=np.float64,
            )
        else:
            obstacle_min = np.empty((0, 2), dtype=np.float64)
            obstacle_max = np.empty((0, 2), dtype=np.float64)

        def pose_valid(pose) -> bool:
            polygon = np.asarray(
                self.vehicle.corners_from_rear(
                    float(pose[0]),
                    float(pose[1]),
                    float(pose[2]),
                    margin=self.vehicle.safety_margin,
                ),
                dtype=np.float64,
            )
            if not _polygon_inside(polygon, self.map.lot_polygon_world):
                return False
            if not obstacle_arrays:
                return True
            lower = polygon.min(axis=0)
            upper = polygon.max(axis=0)
            possible = np.flatnonzero(
                np.all(obstacle_max >= lower[None, :], axis=1)
                & np.all(obstacle_min <= upper[None, :], axis=1)
            )
            return not any(
                _polygons_overlap(polygon, obstacle_arrays[index])
                for index in possible
            )

        best = None
        for rollout_attempt in range(32):
            desired_length = float(
                self.rng.uniform(stage.outward_min_m, stage.outward_max_m)
            )
            decisions = max(2, int(math.ceil(desired_length / motion_per_decision)))
            straight_exit = min(decisions - 1, 2)
            maximum_turn = math.radians(float(stage.turn_angle_deg))
            turn_magnitude = float(
                self.rng.uniform(0.15, 0.85) * maximum_turn
                if maximum_turn > 1e-6
                else 0.0
            )
            turn_sign = -1.0 if self.rng.random() < 0.5 else 1.0
            curved_length = max(
                motion_per_decision,
                (decisions - straight_exit) * motion_per_decision,
            )
            primary_steer = math.atan2(
                turn_sign * turn_magnitude * self.vehicle.wheel_base,
                curved_length,
            )
            primary_steer = float(
                np.clip(primary_steer, -0.92 * self.vehicle.max_steer, 0.92 * self.vehicle.max_steer)
            )
            use_s_curve = (
                rollout_attempt % 3 == 2
                and stage.turn_angle_deg >= 40.0
                and decisions - straight_exit >= 4
            )
            state = KinematicState(*map(float, goal_rear), steer=0.0, direction=1)
            rows = [[state.x, state.y, state.yaw, 1.0, state.steer]]
            valid = pose_valid(state.pose)
            for decision in range(decisions):
                if decision < straight_exit:
                    target_steer = 0.0
                else:
                    curve_progress = (decision - straight_exit) / float(
                        max(1, decisions - straight_exit - 1)
                    )
                    if use_s_curve and curve_progress > 0.62:
                        target_steer = -0.55 * primary_steer
                    else:
                        target_steer = primary_steer
                next_state, segment = integrate_action(
                    state,
                    target_steer,
                    self.env_config.shield.forward_speed_mps,
                    self.vehicle,
                    self.env_config.shield,
                )
                if not all(pose_valid(pose) for pose in segment[1:, :3]):
                    valid = False
                    break
                rows.extend(segment[1:].tolist())
                state = next_state
            if not valid:
                continue
            center = self.vehicle.rear_to_center(state.x, state.y, state.yaw)
            outward = math.hypot(
                float(center[0]) - float(target.center[0]),
                float(center[1]) - float(target.center[1]),
            )
            yaw_change = abs(wrap_pi(state.yaw - target.yaw_rad))
            if not (
                stage.outward_min_m - 0.35
                <= outward
                <= stage.outward_max_m + 0.35
            ):
                continue
            if yaw_change > maximum_turn + math.radians(3.0):
                continue
            start_polygon = tuple(
                self.vehicle.corners_from_rear(
                    state.x,
                    state.y,
                    state.yaw,
                    margin=self.vehicle.safety_margin,
                )
            )
            score = outward + 0.5 * yaw_change + (0.25 if use_s_curve else 0.0)
            candidate = (
                tuple(map(float, state.pose)),
                tuple(map(float, center)),
                float(state.yaw),
                start_polygon,
                np.asarray(rows, dtype=np.float64),
                score,
            )
            if best is None or score > best[-1]:
                best = candidate
            if best is not None:
                break
        return None if best is None else best[:-1]

    def _omnidirectional_constructive_start(
        self,
        target: ParkingSlotGT,
        stage: CurriculumStage,
        obstacle_polygons,
        desired_start,
        base_start=None,
    ):
        """Extend a guaranteed aisle exit toward an arbitrary nearby pose.

        A small receding-horizon search evaluates every forward/reverse and
        steering action with exact collision checks.  Unlike a direct RS
        connector, it can retain a multi-cusp obstacle homotopy and therefore
        does not make Hybrid A* success a generation prerequisite.
        """

        obstacle_arrays = tuple(
            np.asarray(polygon, dtype=np.float64) for polygon in obstacle_polygons
        )
        constructive_margin = (
            float(self.vehicle.safety_margin)
            + math.sqrt(2.0)
            * 0.5
            * float(self.grid.resolution)
            * max(0.0, float(self.vehicle.raster_cell_margin_scale))
            + float(stage.safety_dilation_cells) * float(self.grid.resolution)
        )

        def pose_valid(pose) -> bool:
            polygon = tuple(
                self.vehicle.corners_from_rear(
                    float(pose[0]),
                    float(pose[1]),
                    float(pose[2]),
                    margin=constructive_margin,
                )
            )
            if not _polygon_inside(polygon, self.map.lot_polygon_world):
                return False
            return not any(
                _polygons_overlap(polygon, obstacle)
                for obstacle in obstacle_arrays
            )

        base = base_start
        if base is not None:
            witness = np.asarray(base[-1], dtype=np.float64)
            if not all(pose_valid(row[:3]) for row in witness):
                base = None
        if base is None:
            for _ in range(12):
                candidate = self._constructive_start(target, stage, obstacle_polygons)
                if candidate is None:
                    continue
                witness = np.asarray(candidate[-1], dtype=np.float64)
                if all(pose_valid(row[:3]) for row in witness):
                    base = candidate
                    break
        if base is None:
            return None

        desired_center = np.asarray(desired_start["center_world"], dtype=np.float64)
        desired_yaw = float(desired_start["yaw_world"])
        target_center = np.asarray(target.center, dtype=np.float64)
        micro_shield = replace(
            self.env_config.shield,
            decision_dt_s=0.25,
            forward_speed_mps=1.0,
            reverse_speed_mps=1.0,
        )
        steer_values = np.asarray(
            (-1.0, -0.65, -0.30, 0.0, 0.30, 0.65, 1.0),
            dtype=np.float64,
        ) * float(self.vehicle.max_steer)
        base_rows = np.asarray(base[-1], dtype=np.float64)
        base_state = KinematicState(
            float(base_rows[-1, 0]),
            float(base_rows[-1, 1]),
            float(base_rows[-1, 2]),
            float(base_rows[-1, 4]),
            int(base_rows[-1, 3]),
        )
        started = time.perf_counter()
        evaluated_actions = 0
        best_error = float("inf")
        best_candidate = None
        max_restarts = 8
        max_local_steps = 60
        for restart in range(max_restarts):
            state = base_state
            rows = base_rows.tolist()
            previous_score = float("inf")
            for step in range(max_local_steps):
                center = np.asarray(
                    self.vehicle.rear_to_center(state.x, state.y, state.yaw)[:2],
                    dtype=np.float64,
                )
                position_error = float(np.linalg.norm(center - desired_center))
                yaw_error = abs(wrap_pi(state.yaw - desired_yaw))
                combined_error = position_error + 1.2 * yaw_error
                radius_from_goal = float(np.linalg.norm(center - target_center))
                if (
                    step >= 4
                    and 2.75 <= radius_from_goal <= 7.40
                    and combined_error < best_error
                ):
                    best_error = combined_error
                    best_candidate = (
                        state,
                        np.asarray(rows, dtype=np.float64),
                        tuple(
                            self.vehicle.corners_from_rear(
                                state.x,
                                state.y,
                                state.yaw,
                                margin=constructive_margin,
                            )
                        ),
                        restart,
                        step,
                    )
                if position_error <= 0.90 and yaw_error <= math.radians(22.0):
                    final_polygon = tuple(
                        self.vehicle.corners_from_rear(
                            state.x,
                            state.y,
                            state.yaw,
                            margin=constructive_margin,
                        )
                    )
                    self._omnidirectional_search_stats = {
                        "elapsed_s": float(time.perf_counter() - started),
                        "restart": int(restart),
                        "steps": int(step),
                        "evaluated_actions": int(evaluated_actions),
                        "best_error": float(best_error),
                    }
                    return (
                        tuple(map(float, state.pose)),
                        tuple(map(float, self.vehicle.rear_to_center(*state.pose))),
                        float(state.yaw),
                        final_polygon,
                        np.asarray(rows, dtype=np.float64),
                    )

                candidates = []
                for direction in (1, -1):
                    speed = 1.0 if direction > 0 else -1.0
                    for target_steer in steer_values:
                        next_state, segment = integrate_action(
                            state,
                            float(target_steer),
                            speed,
                            self.vehicle,
                            micro_shield,
                        )
                        evaluated_actions += 1
                        if not all(pose_valid(pose) for pose in segment[1:, :3]):
                            continue
                        next_center = np.asarray(
                            self.vehicle.rear_to_center(
                                next_state.x,
                                next_state.y,
                                next_state.yaw,
                            )[:2],
                            dtype=np.float64,
                        )
                        radius = float(np.linalg.norm(next_center - target_center))
                        if radius < 2.20 or radius > 8.20:
                            continue
                        next_position_error = float(
                            np.linalg.norm(next_center - desired_center)
                        )
                        next_yaw_error = abs(wrap_pi(next_state.yaw - desired_yaw))
                        gear_penalty = 0.65 if direction != state.direction else 0.0
                        steer_penalty = 0.025 * abs(
                            float(target_steer) - float(state.steer)
                        ) / max(1e-9, float(self.vehicle.max_steer))
                        loop_penalty = 0.03 * max(0, step - 36)
                        score = (
                            next_position_error
                            + 1.25 * next_yaw_error
                            + gear_penalty
                            + steer_penalty
                            + loop_penalty
                            + float(self.rng.uniform(0.0, 0.16 + 0.02 * restart))
                        )
                        candidates.append((score, next_state, segment))
                if not candidates:
                    break
                candidates.sort(key=lambda item: item[0])
                # Restarts intentionally choose among several near-best local
                # actions so the controller can escape a one-step dead end.
                choice_width = min(len(candidates), 1 + restart // 2)
                choice = int(self.rng.integers(0, choice_width))
                score, next_state, segment = candidates[choice]
                if score > previous_score + 3.0 and step > 18:
                    break
                rows.extend(segment[1:].tolist())
                state = next_state
                previous_score = float(score)

        self._omnidirectional_search_stats = {
            "elapsed_s": float(time.perf_counter() - started),
            "restart": int(max_restarts),
            "steps": int(max_local_steps),
            "evaluated_actions": int(evaluated_actions),
            "best_error": float(best_error),
            "exact_sector_target": False,
        }
        if best_candidate is None:
            return None
        state, rows, final_polygon, restart, step = best_candidate
        self._omnidirectional_search_stats.update(
            {
                "restart": int(restart),
                "steps": int(step),
            }
        )
        return (
            tuple(map(float, state.pose)),
            tuple(map(float, self.vehicle.rear_to_center(*state.pose))),
            float(state.yaw),
            final_polygon,
            rows,
        )

    def _pedestrians(
        self,
        target,
        parked_polygons,
        max_count,
        stage,
        nominal_outward_witness=None,
        force_route_blocker: bool = False,
    ):
        """Place pedestrians before the constructive outward rollout."""

        if int(max_count) <= 0:
            return [], [], 0, False

        goal_rear = self.vehicle.center_to_rear(
            target.center[0], target.center[1], target.yaw_rad
        )
        goal_ego_polygon = tuple(
            self.vehicle.corners_from_rear(
                *goal_rear,
                margin=self.vehicle.safety_margin,
            )
        )
        requested = int(self.rng.integers(1, max(2, int(max_count) + 1)))
        accepted = []
        metadata = []

        def valid_placement(center, polygon) -> bool:
            if not _polygon_inside(polygon, self.map.lot_polygon_world):
                return False
            if (
                _circle_polygon_clearance(
                    center,
                    PEDESTRIAN_RADIUS_M,
                    goal_ego_polygon,
                )
                < PEDESTRIAN_EGO_CLEARANCE_M
            ):
                return False
            if (
                _circle_polygon_clearance(
                    center,
                    PEDESTRIAN_RADIUS_M,
                    target.polygon_world,
                )
                < PEDESTRIAN_VEHICLE_CLEARANCE_M
            ):
                return False
            if any(
                _circle_polygon_clearance(
                    center,
                    PEDESTRIAN_RADIUS_M,
                    obstacle,
                )
                < PEDESTRIAN_VEHICLE_CLEARANCE_M
                for obstacle in parked_polygons
            ):
                return False
            return not any(
                math.hypot(center[0] - previous[0], center[1] - previous[1])
                - 2.0 * PEDESTRIAN_RADIUS_M
                < PEDESTRIAN_PAIR_CLEARANCE_M
                for previous, _polygon in accepted
            )

        route_blocker_placed = False
        if force_route_blocker and nominal_outward_witness is not None:
            witness = np.asarray(nominal_outward_witness, dtype=np.float64)
            low = max(1, int(round(0.32 * (len(witness) - 1))))
            high = max(low + 1, int(round(0.78 * (len(witness) - 1))))
            for _ in range(160):
                index = int(self.rng.integers(low, high + 1))
                row = witness[index]
                vehicle_center = self.vehicle.rear_to_center(
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                )
                side = -1.0 if self.rng.random() < 0.5 else 1.0
                designed_overlap = float(self.rng.uniform(0.10, 0.24))
                inflated_radius = (
                    PEDESTRIAN_RADIUS_M
                    + float(stage.safety_dilation_cells) * float(self.grid.resolution)
                )
                lateral_offset = (
                    0.5 * float(self.vehicle.width)
                    + float(self.vehicle.safety_margin)
                    + inflated_radius
                    - designed_overlap
                )
                normal = np.asarray(
                    [-math.sin(float(row[2])), math.cos(float(row[2]))],
                    dtype=np.float64,
                )
                center = (
                    float(vehicle_center[0] + side * lateral_offset * normal[0]),
                    float(vehicle_center[1] + side * lateral_offset * normal[1]),
                )
                polygon = _circle_polygon(center, PEDESTRIAN_RADIUS_M)
                if not valid_placement(center, polygon):
                    continue
                accepted.append((center, polygon))
                metadata.append(
                    {
                        "x": float(center[0]),
                        "y": float(center[1]),
                        "radius_m": PEDESTRIAN_RADIUS_M,
                        "stationary": True,
                        "placement_mode": "nominal_route_edge_blocker",
                        "nominal_route_index": int(index),
                        "designed_inflated_overlap_m": designed_overlap,
                    }
                )
                route_blocker_placed = True
                break

        remaining = max(0, requested - len(accepted))
        for _index in range(remaining):
            placement = None
            for _ in range(100):
                radius = float(self.rng.uniform(PEDESTRIAN_MIN_RANGE_M, PEDESTRIAN_MAX_RANGE_M))
                angle = float(self.rng.uniform(-math.pi, math.pi))
                center = (
                    float(target.center[0]) + radius * math.cos(angle),
                    float(target.center[1]) + radius * math.sin(angle),
                )
                polygon = _circle_polygon(center, PEDESTRIAN_RADIUS_M)
                if not valid_placement(center, polygon):
                    continue
                placement = (center, polygon)
                break
            if placement is not None:
                center, polygon = placement
                accepted.append((center, polygon))
                metadata.append(
                    {
                        "x": float(center[0]),
                        "y": float(center[1]),
                        "radius_m": PEDESTRIAN_RADIUS_M,
                        "stationary": True,
                        "placement_mode": "random_static",
                    }
                )
        return (
            [polygon for _center, polygon in accepted],
            metadata,
            requested,
            route_blocker_placed,
        )

    def _sample_parallel(
        self,
        stage_id: int,
        stage: CurriculumStage,
        direct_connector_required: Optional[bool],
        start_pose_mode: Optional[str] = None,
        start_position_sector: Optional[int] = None,
        start_yaw_sector: Optional[int] = None,
    ) -> StaticScenario:
        """Generate and certify a HOPE-style parallel scenario on Town05."""

        if start_pose_mode not in (
            None,
            "standard",
            "parallel_side_aligned",
            "omnidirectional",
        ):
            raise ValueError("unsupported parallel start_pose_mode")
        if start_pose_mode is None and (
            start_position_sector is not None or start_yaw_sector is not None
        ):
            start_pose_mode = "omnidirectional"
        if start_pose_mode is None:
            selector = float(self.rng.random())
            if direct_connector_required is True:
                start_pose_mode = "standard"
            elif selector < float(stage.parallel_omnidirectional_probability):
                start_pose_mode = "omnidirectional"
            elif selector < float(
                stage.parallel_omnidirectional_probability
                + stage.parallel_side_aligned_probability
            ):
                start_pose_mode = "parallel_side_aligned"
            else:
                start_pose_mode = "standard"

        # HOPE's extreme gap leaves only 0.6 m beyond the vehicle length.  The
        # general curriculum's three-cell obstacle dilation would consume that
        # physically valid space twice (front and rear).  Parallel cases keep
        # the real 0.1 m vehicle margin and one raster cell of OGM uncertainty.
        scene_stage = replace(
            stage,
            safety_dilation_cells=(
                0
                if stage.paper_difficulty == "Extreme"
                else min(1, int(stage.safety_dilation_cells))
            ),
        )
        # The perpendicular family already supplies certified pedestrian
        # route-blocker detours.  Parallel scenes focus on the orthogonal hard
        # tail: tight front/rear clearance and multi-switch manoeuvres, with
        # random pedestrians fixed before constructive search.  Combining both
        # adversaries in the narrowest aisle made scenario generation itself
        # the training bottleneck without adding a distinct benchmark class.
        parallel_block_probability = 0.0
        route_blocker_required = bool(
            direct_connector_required is not True
            and self.rng.random() < parallel_block_probability
        )
        max_attempts = 320 if direct_connector_required is not None else 160
        route_gate_rejections = 0
        direct_requirement_rejections = 0
        pedestrian_detour_rejections = 0
        for _attempt in range(max_attempts):
            target = self._parallel_target(stage)
            parked_layout = self._parallel_parked_layout(target, stage)
            if parked_layout is None:
                continue
            parked_world, parked_meta, occupancy_fraction = parked_layout

            # In the normal path, all static obstacles are fixed before the
            # outward search.  Therefore the reversed witness proves that the
            # sampled start can reach the exact parked pose without relying on
            # Hybrid A*.  A deliberately route-blocking pedestrian is the one
            # exception: it is placed on a counterfactual no-pedestrian route,
            # after which an alternate route must be certified.
            if route_blocker_required:
                pedestrians_world = []
                pedestrian_meta = []
                requested_pedestrians = 0
                route_blocker_placed = False
                constructive_obstacles = parked_world
            else:
                parallel_pedestrian_limit = min(
                    int(stage.pedestrian_max_count),
                    2 if stage.paper_difficulty == "Extreme" else 3,
                )
                (
                    pedestrians_world,
                    pedestrian_meta,
                    requested_pedestrians,
                    route_blocker_placed,
                ) = self._pedestrians(
                    target,
                    parked_world,
                    parallel_pedestrian_limit,
                    scene_stage,
                )
                constructive_obstacles = [*parked_world, *pedestrians_world]
            desired_start = None
            if start_pose_mode == "omnidirectional":
                desired_start = self._omnidirectional_start_target(
                    target,
                    constructive_obstacles,
                    stage_id,
                    forced_position_sector=start_position_sector,
                    forced_yaw_sector=start_yaw_sector,
                )
                if desired_start is None:
                    continue
                base_start = self._parallel_constructive_start(
                    target,
                    scene_stage,
                    constructive_obstacles,
                    max_time_s=(
                        4.5 if stage.paper_difficulty == "Extreme" else 3.0
                    ),
                    start_topology="parallel_ahead",
                )
                if base_start is None:
                    continue
                start = self._omnidirectional_constructive_start(
                    target,
                    scene_stage,
                    constructive_obstacles,
                    desired_start,
                    base_start=base_start,
                )
            elif start_pose_mode == "parallel_side_aligned":
                target_heading = np.asarray(
                    [math.cos(target.yaw_rad), math.sin(target.yaw_rad)],
                    dtype=np.float64,
                )
                target_left = np.asarray(
                    [-target_heading[1], target_heading[0]],
                    dtype=np.float64,
                )
                lot_centroid = np.asarray(
                    self.map.lot_polygon_world,
                    dtype=np.float64,
                ).mean(axis=0)
                side_sector = (
                    9
                    if float(
                        np.dot(
                            target_left,
                            lot_centroid - np.asarray(target.center),
                        )
                    )
                    >= 0.0
                    else 3
                )
                desired_start = self._omnidirectional_start_target(
                    target,
                    constructive_obstacles,
                    stage_id,
                    forced_position_sector=side_sector,
                    forced_yaw_sector=6,
                )
                if desired_start is None:
                    continue
                base_start = self._parallel_constructive_start(
                    target,
                    scene_stage,
                    constructive_obstacles,
                    max_time_s=(
                        4.5 if stage.paper_difficulty == "Extreme" else 3.0
                    ),
                    start_topology="parallel_ahead",
                )
                if base_start is None:
                    continue
                start = self._omnidirectional_constructive_start(
                    target,
                    scene_stage,
                    constructive_obstacles,
                    desired_start,
                    base_start=base_start,
                )
            else:
                constructive_topology = "parallel_ahead"
                constructive_time_s = (
                    4.0 if stage.paper_difficulty == "Extreme" else 2.5
                )
                start = self._parallel_constructive_start(
                    target,
                    scene_stage,
                    constructive_obstacles,
                    max_time_s=constructive_time_s,
                    start_topology=constructive_topology,
                )
            if start is None:
                continue
            counterfactual_outward_world = np.asarray(start[-1], dtype=np.float64)
            if route_blocker_required:
                (
                    pedestrians_world,
                    pedestrian_meta,
                    requested_pedestrians,
                    route_blocker_placed,
                ) = self._pedestrians(
                    target,
                    parked_world,
                    min(int(stage.pedestrian_max_count), 3),
                    scene_stage,
                    nominal_outward_witness=counterfactual_outward_world,
                    force_route_blocker=True,
                )
                if not route_blocker_placed:
                    pedestrian_detour_rejections += 1
                    continue

                # Re-run the constructive search with the blocker already in
                # the world.  This accepts a difficult detour even when tuned
                # Hybrid A* cannot find it; only exact kinematic/collision
                # feasibility is used as the generation gate.
                alternate_start = self._parallel_constructive_start(
                    target,
                    scene_stage,
                    [*parked_world, *pedestrians_world],
                    max_time_s=3.5,
                )
                if alternate_start is None:
                    pedestrian_detour_rejections += 1
                    continue
                start = alternate_start

            nominal_scene = self._parallel_local_scene(
                target,
                scene_stage,
                start,
                parked_world,
                [],
            )

            scene = self._parallel_local_scene(
                target,
                scene_stage,
                start,
                parked_world,
                pedestrians_world,
            )
            start_ok, _ = nominal_scene["checker"].pose_ok(nominal_scene["start_rear"])
            goal_ok, _ = nominal_scene["checker"].pose_ok(nominal_scene["goal_rear"])
            if not start_ok or not goal_ok:
                continue
            start_ok, start_clearance = scene["checker"].pose_ok(scene["start_rear"])
            goal_ok, goal_clearance = scene["checker"].pose_ok(scene["goal_rear"])
            if not start_ok or not goal_ok:
                continue

            outward_witness_world = np.asarray(start[-1], dtype=np.float64)
            outward_witness_local = np.asarray(
                [
                    [
                        *_transform_pose(
                            row[:3],
                            scene["origin"],
                            scene["start_yaw_world"],
                        ),
                        float(row[3]),
                        float(row[4]),
                    ]
                    for row in outward_witness_world
                ],
                dtype=np.float64,
            )
            nominal_route_states = outward_witness_local[::-1].copy()
            nominal_route_states[:, 3] *= -1.0
            witness_still_clear, _ = scene["checker"].check_poses(
                nominal_route_states[:, 0],
                nominal_route_states[:, 1],
                nominal_route_states[:, 2],
            )
            counterfactual_outward_local = np.asarray(
                [
                    [
                        *_transform_pose(
                            row[:3],
                            scene["origin"],
                            scene["start_yaw_world"],
                        ),
                        float(row[3]),
                        float(row[4]),
                    ]
                    for row in counterfactual_outward_world
                ],
                dtype=np.float64,
            )
            counterfactual_route_states = counterfactual_outward_local[::-1].copy()
            counterfactual_route_states[:, 3] *= -1.0
            counterfactual_still_clear, _ = scene["checker"].check_poses(
                counterfactual_route_states[:, 0],
                counterfactual_route_states[:, 1],
                counterfactual_route_states[:, 2],
            )
            if route_blocker_required and counterfactual_still_clear:
                pedestrian_detour_rejections += 1
                continue
            final_route = None
            if route_blocker_required:
                route_states = nominal_route_states
                known_route_expansions = int(
                    getattr(self, "_parallel_search_stats", {}).get("expansions", 0)
                )
            else:
                if not witness_still_clear:
                    route_gate_rejections += 1
                    continue
                route_states = nominal_route_states
                known_route_expansions = int(
                    getattr(self, "_parallel_search_stats", {}).get("expansions", 0)
                )
            runtime_clear, runtime_clearance = scene["checker"].check_poses(
                route_states[:, 0],
                route_states[:, 1],
                route_states[:, 2],
            )
            if not runtime_clear:
                route_gate_rejections += 1
                continue

            direct = ReedsSheppGoalConnector(
                self.vehicle,
                scene["checker"],
                self.env_config,
            ).connect(scene["start_rear"], scene["goal_rear"])
            direct_available = bool(direct.success)
            if route_blocker_required and direct_available:
                pedestrian_detour_rejections += 1
                continue
            if direct_connector_required is not None and direct_available != bool(
                direct_connector_required
            ):
                direct_requirement_rejections += 1
                continue

            no_pedestrian_connector = ReedsSheppGoalConnector(
                self.vehicle,
                nominal_scene["checker"],
                self.env_config,
            ).connect(nominal_scene["start_rear"], nominal_scene["goal_rear"])
            route_length = float(
                np.hypot(
                    np.diff(route_states[:, 0]),
                    np.diff(route_states[:, 1]),
                ).sum()
            )
            route_switches = int(
                np.count_nonzero(route_states[1:, 3] != route_states[:-1, 3])
            )
            start_rear_world, start_center_world, start_yaw_world, _, _ = start
            yaw_change_deg = abs(
                math.degrees(wrap_pi(float(start_yaw_world) - float(target.yaw_rad)))
            )
            target_heading = np.asarray(
                [math.cos(target.yaw_rad), math.sin(target.yaw_rad)],
                dtype=np.float64,
            )
            target_left = np.asarray(
                [-target_heading[1], target_heading[0]],
                dtype=np.float64,
            )
            start_delta = np.asarray(start_center_world[:2]) - np.asarray(target.center)
            actual_longitudinal = float(np.dot(start_delta, target_heading))
            actual_lateral = float(np.dot(start_delta, target_left))
            actual_bearing = wrap_pi(
                math.atan2(actual_lateral, actual_longitudinal)
            )
            actual_relative_yaw = wrap_pi(start_yaw_world - target.yaw_rad)
            actual_position_sector = int(
                math.floor((actual_bearing + math.pi) / (2.0 * math.pi / 12.0))
            ) % 12
            actual_yaw_sector = int(
                math.floor((actual_relative_yaw + math.pi) / (2.0 * math.pi / 12.0))
            ) % 12
            paper_gap_min, paper_gap_max = self._parallel_gap_range(
                self.vehicle.length,
                stage.paper_difficulty,
            )
            operational_gap_min, operational_gap_max = (
                self._parallel_operational_gap_range(stage.paper_difficulty)
            )
            self.counter += 1
            metadata = {
                "curriculum_stage": stage_id,
                "curriculum_name": stage.name,
                "source": "cvt_full_map_gt_plus_paper_parallel",
                "carla_map": self.map.carla_map,
                "gt_map_path": self.map.source_path,
                "gt_map_sha256": self.map.source_sha256,
                "gt_slot_count": len(self.map.slots),
                "parking_type": "parallel",
                "scenario_family": "parallel_{}".format(start_pose_mode),
                "start_pose_distribution": "12x12_position_bearing_and_yaw" if start_pose_mode == "omnidirectional" else start_pose_mode,
                "start_position_sector": actual_position_sector,
                "start_yaw_sector": actual_yaw_sector,
                "start_distance_m": float(math.hypot(actual_longitudinal, actual_lateral)),
                "start_bearing_deg": math.degrees(actual_bearing),
                "start_relative_yaw_deg": math.degrees(actual_relative_yaw),
                "requested_start_pose": desired_start,
                "paper_difficulty": stage.paper_difficulty,
                "paper_scenario_ratio": {"parallel": 20, "perpendicular": 50},
                "paper_gap_formula": {
                    "Normal": "max(L+1.0,1.25L)",
                    "Complex": "max(L+0.9,1.20L)",
                    "Extreme": "max(L+0.6,1.10L)",
                }[stage.paper_difficulty],
                "paper_physical_gap_range_m": [
                    float(paper_gap_min),
                    float(paper_gap_max),
                ],
                "operational_gap_range_m": [
                    float(operational_gap_min),
                    float(operational_gap_max),
                ],
                "deployment_gap_envelope_added_m": float(
                    operational_gap_min - paper_gap_min
                ),
                "paper_equivalent_physical_gap_m": float(
                    target.length_m - (operational_gap_min - paper_gap_min)
                ),
                "paper_drive_space_m": self._paper_drive_space(stage.paper_difficulty),
                "parallel_safety_dilation_cells": int(scene_stage.safety_dilation_cells),
                "target_slot_id": target.slot_id,
                "target_row": target.row,
                "target_world_pose": [
                    target.center[0],
                    target.center[1],
                    math.degrees(target.yaw_rad),
                ],
                "target_polygon_world": [list(point) for point in target.polygon_world],
                "ego_start_world_pose": [
                    start_center_world[0],
                    start_center_world[1],
                    math.degrees(start_yaw_world),
                ],
                "slot_length_m": target.length_m,
                "slot_width_m": target.width_m,
                "parked_fraction": occupancy_fraction,
                "parked_vehicle_count": len(parked_world),
                "parked_vehicles": parked_meta,
                "pedestrian_count": len(pedestrians_world),
                "pedestrian_requested": requested_pedestrians,
                "pedestrians": pedestrian_meta,
                "pedestrian_radius_m": PEDESTRIAN_RADIUS_M,
                "pedestrian_route_blocker_required": route_blocker_required,
                "pedestrian_route_blocker_placed": route_blocker_placed,
                "pedestrian_detour_rejections": int(pedestrian_detour_rejections),
                "pedestrian_induced_detour_certified": bool(
                    route_blocker_required and not counterfactual_still_clear
                ),
                "counterfactual_without_pedestrians_rs_success": bool(
                    no_pedestrian_connector.success
                ),
                "counterfactual_without_pedestrians_rs_states_local": (
                    no_pedestrian_connector.states.astype(np.float32).tolist()
                    if no_pedestrian_connector.success
                    else []
                ),
                "counterfactual_without_pedestrians_constructive_success": True,
                "counterfactual_without_pedestrians_constructive_states_local": (
                    counterfactual_route_states.astype(np.float32).tolist()
                ),
                "hybrid_astar_generation_gate": False,
                "actual_start_goal_yaw_change_deg": float(yaw_change_deg),
                "minimum_detour_yaw_deg": 0.0,
                "start_clearance_m": float(start_clearance),
                "goal_clearance_m": float(goal_clearance),
                "terminal_dock_feasible": True,
                "terminal_dock_contract": "paper_parallel_constructive_exact_goal_v1",
                "terminal_gate_rejections": 0,
                "feasible_terminal_docks": [],
                "best_terminal_dock_clearance_m": float(goal_clearance),
                "known_route_seeded": True,
                "known_route_certified": True,
                "known_route_contract": "exact_kinematic_start_to_goal_v1",
                "known_route_kind": (
                    "paper_parallel_pedestrian_detour_constructive_v1"
                    if route_blocker_required
                    else "paper_parallel_reverse_constructive_witness_v1"
                ),
                "known_route_length_m": route_length,
                "known_route_gear_switches": route_switches,
                "known_route_min_clearance_m": float(runtime_clearance),
                "known_route_states_local": route_states.astype(np.float32).tolist(),
                "known_route_expansions": known_route_expansions,
                "initial_direct_connector": direct_available,
                "route_gate_rejections": int(route_gate_rejections),
                "direct_requirement_rejections": int(direct_requirement_rejections),
                "static_obstacle_order": (
                    "parallel_boundary_vehicles_then_pedestrians_then_outward_search"
                    if not route_blocker_required
                    else "parallel_boundary_vehicles_then_counterfactual_route_then_blocker_then_alternate_certification"
                ),
                "witness_obstacle_contract": (
                    "all_static_obstacles_present_during_constructive_search"
                    if not route_blocker_required
                    else "counterfactual_blocked_then_alternate_route_collision_certified"
                ),
            }
            return StaticScenario(
                scenario_id="town05-paper-parallel-{}-{:08d}".format(
                    stage.paper_difficulty.lower(),
                    self.counter,
                ),
                ogm=scene["ogm"],
                start_rear_pose=tuple(map(float, scene["start_rear"])),
                goal_rear_pose=tuple(map(float, scene["goal_rear"])),
                goal_polygon=scene["slot_polygon"],
                start_steer_rad=float(route_states[0, 4]),
                metadata=metadata,
            )
        raise RuntimeError(
            "failed to sample a route-certified paper parallel Town05 scenario "
            "after {} attempts (difficulty={}, direct_connector_required={!r})".format(
                max_attempts,
                stage.paper_difficulty,
                direct_connector_required,
            )
        )

    def sample(
        self,
        stage_index: int,
        ensure_route: bool = False,
        direct_connector_required: Optional[bool] = None,
        parking_type: Optional[str] = None,
        start_pose_mode: Optional[str] = None,
        start_position_sector: Optional[int] = None,
        start_yaw_sector: Optional[int] = None,
    ) -> StaticScenario:
        stage_id = max(0, min(len(CURRICULUM) - 1, int(stage_index)))
        stage = CURRICULUM[stage_id]
        route_certification_requested = bool(
            ensure_route or direct_connector_required is not None
        )
        if parking_type is not None and parking_type not in ("parallel", "perpendicular"):
            raise ValueError("parking_type must be 'parallel' or 'perpendicular'")
        if start_pose_mode not in (
            None,
            "standard",
            "parallel_side_aligned",
            "cross_aisle",
            "omnidirectional",
        ):
            raise ValueError("unsupported start_pose_mode")
        for sector_name, sector_value in (
            ("start_position_sector", start_position_sector),
            ("start_yaw_sector", start_yaw_sector),
        ):
            if sector_value is not None and not 0 <= int(sector_value) < 12:
                raise ValueError("{} must be in [0, 11]".format(sector_name))
        if (
            (start_position_sector is not None or start_yaw_sector is not None)
            and start_pose_mode not in (None, "omnidirectional")
        ):
            raise ValueError("forced sectors require omnidirectional start mode")
        use_parallel = (
            parking_type == "parallel"
            or (
                parking_type is None
                and route_certification_requested
                and direct_connector_required is not True
                and self.rng.random() < float(stage.parallel_probability)
            )
        )
        if use_parallel:
            return self._sample_parallel(
                stage_id,
                stage,
                direct_connector_required,
                start_pose_mode=start_pose_mode,
                start_position_sector=start_position_sector,
                start_yaw_sector=start_yaw_sector,
            )
        terminal_gate_rejections = 0
        route_gate_rejections = 0
        direct_requirement_rejections = 0
        pedestrian_detour_rejections = 0
        ensure_route = bool(ensure_route or direct_connector_required is not None)
        if start_pose_mode is None and (
            start_position_sector is not None or start_yaw_sector is not None
        ):
            selected_start_pose_mode = "omnidirectional"
        elif start_pose_mode is None:
            selector = float(self.rng.random())
            if (
                not route_certification_requested
                or direct_connector_required is True
                or stage_id == 0
            ):
                selected_start_pose_mode = "standard"
            elif selector < float(
                stage.perpendicular_omnidirectional_probability
            ):
                selected_start_pose_mode = "omnidirectional"
            else:
                selected_start_pose_mode = "standard"
        else:
            selected_start_pose_mode = start_pose_mode
        if selected_start_pose_mode == "parallel_side_aligned":
            selected_start_pose_mode = "omnidirectional"
        route_blocker_required = bool(
            selected_start_pose_mode == "standard"
            and direct_connector_required is not True
            and self.rng.random() < float(stage.pedestrian_route_block_probability)
        )
        # A non-direct but fully route-certified Stage-1 scene is deliberately
        # rare: most sparse scenes admit an immediate RS suffix. Do not let an
        # unlucky finite draw terminate a multi-day run. Unconstrained callers
        # retain the low-latency limit, while type-conditioned training gets a
        # practically exhaustive deterministic retry budget.
        max_attempts = (
            96
            if selected_start_pose_mode != "standard"
            else (
                1024
                if direct_connector_required is not None or route_blocker_required
                else 120
            )
        )
        for _attempt in range(max_attempts):
            target = self.map.slots[int(self.rng.integers(0, len(self.map.slots)))]
            parked_world, parked_meta, occupancy_fraction = self._parked_layout(target, stage)
            nominal_start = (
                self._constructive_start(target, stage, parked_world)
                if route_blocker_required
                else None
            )
            if route_blocker_required and nominal_start is None:
                pedestrian_detour_rejections += 1
                continue
            nominal_outward_witness_world = (
                None if nominal_start is None else nominal_start[-1]
            )
            (
                pedestrians_world,
                pedestrian_meta,
                requested_pedestrians,
                route_blocker_placed,
            ) = self._pedestrians(
                target,
                parked_world,
                stage.pedestrian_max_count,
                stage,
                nominal_outward_witness=nominal_outward_witness_world,
                force_route_blocker=route_blocker_required,
            )
            if route_blocker_required and not route_blocker_placed:
                pedestrian_detour_rejections += 1
                continue
            static_obstacles_world = [*parked_world, *pedestrians_world]
            desired_start = None
            if selected_start_pose_mode == "omnidirectional":
                desired_start = self._omnidirectional_start_target(
                    target,
                    static_obstacles_world,
                    stage_id,
                    forced_position_sector=start_position_sector,
                    forced_yaw_sector=start_yaw_sector,
                )
                if desired_start is None:
                    continue
                start = self._omnidirectional_constructive_start(
                    target,
                    stage,
                    static_obstacles_world,
                    desired_start,
                )
            elif selected_start_pose_mode == "cross_aisle":
                start = self._parallel_constructive_start(
                    target,
                    stage,
                    static_obstacles_world,
                    max_time_s=5.0,
                    start_topology="perpendicular_cross_aisle",
                )
            else:
                start = self._constructive_start(
                    target,
                    stage,
                    static_obstacles_world,
                )
            if start is None:
                continue
            (
                start_rear_world,
                start_center_world,
                start_yaw_world,
                ego_polygon_world,
                outward_witness_world,
            ) = start
            yaw_change_deg = abs(
                math.degrees(wrap_pi(float(start_yaw_world) - float(target.yaw_rad)))
            )
            minimum_detour_yaw_deg = 0.0
            if route_blocker_required:
                minimum_detour_yaw_deg = 70.0 if stage_id >= 4 else (50.0 if stage_id >= 3 else 0.0)
                if yaw_change_deg < minimum_detour_yaw_deg:
                    pedestrian_detour_rejections += 1
                    continue
            goal_rear_world = self.vehicle.center_to_rear(
                target.center[0], target.center[1], target.yaw_rad
            )
            origin = start_center_world
            goal_rear = _transform_pose(goal_rear_world, origin, start_yaw_world)
            start_rear = _transform_pose(start_rear_world, origin, start_yaw_world)
            outward_witness = np.asarray(
                [
                    [
                        *_transform_pose(row[:3], origin, start_yaw_world),
                        float(row[3]),
                        float(row[4]),
                    ]
                    for row in outward_witness_world
                ],
                dtype=np.float64,
            )
            route_states = outward_witness[::-1].copy()
            route_states[:, 3] *= -1.0
            slot_polygon = tuple(
                _transform_point(point, origin, start_yaw_world)
                for point in target.polygon_world
            )
            parked = [
                tuple(_transform_point(point, origin, start_yaw_world) for point in polygon)
                for polygon in parked_world
            ]
            pedestrians = [
                tuple(_transform_point(point, origin, start_yaw_world) for point in polygon)
                for polygon in pedestrians_world
            ]
            lot_polygon = tuple(
                _transform_point(point, origin, start_yaw_world)
                for point in self.map.lot_polygon_world
            )
            vehicle_mask = _polygon_mask(parked, self.grid)
            pedestrian_mask = _polygon_mask(pedestrians, self.grid)
            inside_lot = _polygon_mask([lot_polygon], self.grid)
            outside_lot = np.asarray(inside_lot == 0, dtype=np.uint8)
            structure_mask = np.maximum(outside_lot, pedestrian_mask)
            physical = np.maximum(vehicle_mask, structure_mask)
            safety = _dilate(physical, stage.safety_dilation_cells)
            ogm = StaticOGM.from_layers(
                physical,
                safety_occupancy=safety,
                observed_space=np.ones_like(physical),
                grid=self.grid,
            )
            checker = FastCollisionChecker(ogm.hard_safety, self.vehicle)
            counterfactual_connector = None
            if route_blocker_required:
                no_pedestrian_physical = np.maximum(vehicle_mask, outside_lot)
                no_pedestrian_safety = _dilate(
                    no_pedestrian_physical,
                    stage.safety_dilation_cells,
                )
                no_pedestrian_checker = FastCollisionChecker(
                    no_pedestrian_safety,
                    self.vehicle,
                )
                counterfactual_connector = ReedsSheppGoalConnector(
                    self.vehicle,
                    no_pedestrian_checker,
                    self.env_config,
                ).connect(start_rear, goal_rear)
                if not counterfactual_connector.success:
                    pedestrian_detour_rejections += 1
                    continue
            start_ok, start_clearance = checker.pose_ok(start_rear)
            goal_ok, goal_clearance = checker.pose_ok(goal_rear)
            if not start_ok or not goal_ok:
                continue
            terminal_docks = evaluate_terminal_docks(
                checker,
                goal_rear,
                self.env_config,
            )
            feasible_terminal_docks = tuple(
                item for item in terminal_docks if item.success
            )
            if not feasible_terminal_docks:
                terminal_gate_rejections += 1
                continue
            target_heading = np.asarray(
                [math.cos(target.yaw_rad), math.sin(target.yaw_rad)],
                dtype=np.float64,
            )
            target_left = np.asarray(
                [-target_heading[1], target_heading[0]],
                dtype=np.float64,
            )
            start_delta = np.asarray(start_center_world[:2]) - np.asarray(target.center)
            actual_longitudinal = float(np.dot(start_delta, target_heading))
            actual_lateral = float(np.dot(start_delta, target_left))
            actual_bearing = wrap_pi(
                math.atan2(actual_lateral, actual_longitudinal)
            )
            actual_relative_yaw = wrap_pi(start_yaw_world - target.yaw_rad)
            actual_position_sector = int(
                math.floor((actual_bearing + math.pi) / (2.0 * math.pi / 12.0))
            ) % 12
            actual_yaw_sector = int(
                math.floor((actual_relative_yaw + math.pi) / (2.0 * math.pi / 12.0))
            ) % 12
            self.counter += 1
            metadata = {
                "curriculum_stage": stage_id,
                "curriculum_name": stage.name,
                "source": "cvt_full_map_gt",
                "carla_map": self.map.carla_map,
                "gt_map_path": self.map.source_path,
                "gt_map_sha256": self.map.source_sha256,
                "gt_slot_count": len(self.map.slots),
                "parking_type": "perpendicular",
                "scenario_family": "perpendicular_{}".format(
                    selected_start_pose_mode
                ),
                "start_pose_distribution": "12x12_position_bearing_and_yaw" if selected_start_pose_mode == "omnidirectional" else selected_start_pose_mode,
                "start_position_sector": actual_position_sector,
                "start_yaw_sector": actual_yaw_sector,
                "start_distance_m": float(
                    math.hypot(actual_longitudinal, actual_lateral)
                ),
                "start_bearing_deg": math.degrees(actual_bearing),
                "start_relative_yaw_deg": math.degrees(actual_relative_yaw),
                "requested_start_pose": desired_start,
                "hybrid_astar_generation_gate": False,
                "paper_difficulty": stage.paper_difficulty,
                "paper_scenario_ratio": {"parallel": 20, "perpendicular": 50},
                "target_slot_id": target.slot_id,
                "target_row": target.row,
                "target_world_pose": [target.center[0], target.center[1], math.degrees(target.yaw_rad)],
                "target_polygon_world": [list(point) for point in target.polygon_world],
                "ego_start_world_pose": [start_center_world[0], start_center_world[1], math.degrees(start_yaw_world)],
                "slot_length_m": target.length_m,
                "slot_width_m": target.width_m,
                "parked_fraction": occupancy_fraction,
                "parked_vehicle_count": len(parked_world),
                "parked_vehicles": parked_meta,
                "pedestrian_count": len(pedestrians_world),
                "pedestrian_requested": requested_pedestrians,
                "pedestrians": pedestrian_meta,
                "pedestrian_radius_m": PEDESTRIAN_RADIUS_M,
                "pedestrian_route_blocker_required": route_blocker_required,
                "pedestrian_route_blocker_placed": route_blocker_placed,
                "pedestrian_detour_rejections": int(pedestrian_detour_rejections),
                "counterfactual_without_pedestrians_rs_success": bool(
                    counterfactual_connector is not None
                    and counterfactual_connector.success
                ),
                "minimum_detour_yaw_deg": float(minimum_detour_yaw_deg),
                "actual_start_goal_yaw_change_deg": float(yaw_change_deg),
                "start_clearance_m": float(start_clearance),
                "goal_clearance_m": float(goal_clearance),
                "terminal_dock_feasible": True,
                "terminal_dock_contract": "exact_hard_safety_straight_reverse_v1",
                "terminal_gate_rejections": int(terminal_gate_rejections),
                "feasible_terminal_docks": [
                    {
                        "distance_m": float(item.distance_m),
                        "min_clearance_m": float(item.min_clearance_m),
                    }
                    for item in feasible_terminal_docks
                ],
                "best_terminal_dock_clearance_m": float(
                    max(item.min_clearance_m for item in feasible_terminal_docks)
                ),
                "known_route_seeded": True,
                "known_route_certified": True,
                "static_obstacle_order": "vehicles_and_pedestrians_before_outward_rollout",
                "witness_obstacle_contract": "all_static_obstacles_present_during_generation",
            }
            scenario = StaticScenario(
                scenario_id="town05-{}-{}-{:08d}".format(stage.name, target.slot_id, self.counter),
                ogm=ogm,
                start_rear_pose=tuple(map(float, start_rear)),
                goal_rear_pose=tuple(map(float, goal_rear)),
                goal_polygon=slot_polygon,
                start_steer_rad=float(route_states[0, 4]),
                metadata=metadata,
            )
            direct_available = None
            direct = None
            if direct_connector_required is not None or route_blocker_required:
                direct = ReedsSheppGoalConnector(
                    self.vehicle,
                    checker,
                    self.env_config,
                ).connect(start_rear, goal_rear)
                direct_available = bool(direct.success)
                if route_blocker_required and direct_available:
                    pedestrian_detour_rejections += 1
                    continue
            if direct_connector_required is not None:
                if direct_available != bool(direct_connector_required):
                    direct_requirement_rejections += 1
                    continue

            runtime_clear, runtime_clearance = checker.check_poses(
                route_states[:, 0],
                route_states[:, 1],
                route_states[:, 2],
            )
            if not runtime_clear:
                route_gate_rejections += 1
                continue
            route_length = float(
                np.hypot(
                    np.diff(route_states[:, 0]),
                    np.diff(route_states[:, 1]),
                ).sum()
            )
            route_switches = int(
                np.count_nonzero(route_states[1:, 3] != route_states[:-1, 3])
            )
            metadata.update(
                {
                    "initial_direct_connector": direct_available,
                    "known_route_certified": True,
                    "known_route_contract": "exact_kinematic_start_to_terminal_dock_v1",
                    "known_route_kind": (
                        "constructive_pedestrian_induced_detour_v3"
                        if route_blocker_required
                        else (
                            "constructive_omnidirectional_nearby_v1"
                            if selected_start_pose_mode == "omnidirectional"
                            else (
                                "constructive_cross_aisle_multipoint_v1"
                                if selected_start_pose_mode == "cross_aisle"
                                else "constructive_reverse_rollout_all_obstacles_v2"
                            )
                        )
                    ),
                    "known_route_length_m": route_length,
                    "known_route_gear_switches": route_switches,
                    "known_route_min_clearance_m": float(runtime_clearance),
                    "known_route_states_local": route_states.astype(
                        np.float32
                    ).tolist(),
                    "counterfactual_without_pedestrians_rs_states_local": (
                        counterfactual_connector.states.astype(np.float32).tolist()
                        if counterfactual_connector is not None
                        and counterfactual_connector.success
                        else []
                    ),
                    "pedestrian_induced_detour_certified": bool(
                        route_blocker_required
                        and counterfactual_connector is not None
                        and counterfactual_connector.success
                        and not direct_available
                    ),
                    "known_route_expansions": 0,
                    "route_gate_rejections": int(route_gate_rejections),
                    "direct_requirement_rejections": int(
                        direct_requirement_rejections
                    ),
                }
            )
            return scenario
        raise RuntimeError(
            "failed to sample a route-certified Town05 GT scenario after "
            "{} attempts (direct_connector_required={!r})".format(
                max_attempts,
                direct_connector_required,
            )
        )


# Backward-compatible import used by the existing trainer and deployment tests.
ProceduralParkingSampler = FullMapParkingSampler
