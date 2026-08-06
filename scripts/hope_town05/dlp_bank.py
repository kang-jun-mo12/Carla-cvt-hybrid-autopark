"""Adapt the public HOPE DLP layout bank to the live CARLA geometry contract."""

from __future__ import annotations

import math
import pickle
import uuid
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from .config import SystemConfig
from .contracts import KinematicState, ParkingScene, wrap_pi
from .geometry import PolygonCollisionWorld, transform_points, vehicle_polygon
from .vehicle import TeslaModel3Spec


REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_DLP_BANK = REPOSITORY / "third_party" / "HOPE" / "data" / "dlp.data"
HOPE_EGO_LENGTH_M = 4.69
HOPE_EGO_WIDTH_M = 1.94
HOPE_REAR_AXLE_TO_CENTER_M = 0.5 * HOPE_EGO_LENGTH_M - 0.93


@lru_cache(maxsize=2)
def _load_bank(path: str) -> tuple:
    """Load the trusted, vendored HOPE pickle once per worker process."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError("HOPE DLP scenario bank is missing: {}".format(source))
    with source.open("rb") as stream, warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Unpickling a shapely <2\.0 geometry object.*",
            category=UserWarning,
        )
        payload = pickle.load(stream)
    if not isinstance(payload, (tuple, list)) or not payload:
        raise ValueError("HOPE DLP scenario bank is empty or malformed")
    return tuple(payload)


def _rectangle(
    center: Sequence[float], length: float, width: float, yaw: float
) -> Tuple[Tuple[float, float], ...]:
    local = np.asarray(
        (
            (0.5 * length, 0.5 * width),
            (0.5 * length, -0.5 * width),
            (-0.5 * length, -0.5 * width),
            (-0.5 * length, 0.5 * width),
        ),
        dtype=np.float64,
    )
    return tuple(map(tuple, transform_points(local, (center[0], center[1], yaw))))


def _flip_about_vehicle_center(
    pose: Sequence[float], rear_axle_to_center_m: float
) -> Tuple[float, float, float]:
    """Reverse heading while preserving the physical vehicle footprint."""

    x, y, yaw = map(float, pose[:3])
    shift = 2.0 * float(rear_axle_to_center_m)
    return (
        x + shift * math.cos(yaw),
        y + shift * math.sin(yaw),
        wrap_pi(yaw + math.pi),
    )


def _vehicle_center(pose: Sequence[float], rear_axle_to_center_m: float) -> np.ndarray:
    x, y, yaw = map(float, pose[:3])
    return np.asarray(
        (
            x + rear_axle_to_center_m * math.cos(yaw),
            y + rear_axle_to_center_m * math.sin(yaw),
        ),
        dtype=np.float64,
    )


def _ring_center_yaw_bounds(ring) -> Optional[Tuple[np.ndarray, float, Tuple[float, ...]]]:
    """Recover only placement from a DLP vehicle ring, never its old dimensions."""

    points = np.asarray(ring.coords, dtype=np.float64)
    if len(points) >= 2 and np.allclose(points[0], points[-1]):
        points = points[:-1]
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4:
        return None
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    longest = int(np.argmax(lengths))
    if not np.isfinite(points).all() or float(lengths[longest]) < 0.25:
        return None
    edge = edges[longest]
    yaw = math.atan2(float(edge[1]), float(edge[0]))
    center = np.mean(points, axis=0)
    return center, yaw, (
        float(points[:, 0].min()), float(points[:, 1].min()),
        float(points[:, 0].max()), float(points[:, 1].max()),
    )


class CarlaAdaptedDLPScenarioBank:
    """Sample HOPE DLP layouts using current CARLA slot and vehicle geometry.

    The bank contributes only relative placement, obstacle centers/headings and
    start/goal poses. It contributes no action, reward, route or feasibility
    certificate. Every surrounding vehicle is rebuilt as the configured CARLA
    vehicle footprint and every target slot is rebuilt as 5.0 x 2.55 metres.
    """

    family = "dlp_bank"
    slot_length_m = 5.0
    slot_width_m = 2.55
    local_half_extent_m = 20.0

    def __init__(
        self,
        config: SystemConfig,
        vehicle: TeslaModel3Spec,
        seed: int = 42,
        bank_path: Optional[str] = None,
        rng: Optional[np.random.Generator] = None,
        case_ids: Optional[Sequence[int]] = None,
    ) -> None:
        self.config = config
        self.vehicle = vehicle
        self.rng = rng if rng is not None else np.random.default_rng(int(seed))
        self.bank_path = Path(bank_path).resolve() if bank_path else DEFAULT_DLP_BANK.resolve()
        self.cases = _load_bank(str(self.bank_path))
        selected = tuple(range(len(self.cases))) if case_ids is None else tuple(
            int(case_id) for case_id in case_ids
        )
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("DLP case_ids must be a non-empty unique sequence")
        if min(selected) < 0 or max(selected) >= len(self.cases):
            raise ValueError("DLP case_ids contain an out-of-range case")
        self.case_ids = selected
        margin = 2.0 * self.config.shield.obstacle_margin_m
        self.longitudinal_scale = (
            self.vehicle.length_m + margin
        ) / HOPE_EGO_LENGTH_M
        self.lateral_scale = (
            self.vehicle.width_m + margin
        ) / HOPE_EGO_WIDTH_M

    @property
    def case_count(self) -> int:
        return len(self.cases)

    def _adapt_obstacles(
        self,
        rings,
        bounds: Tuple[float, float, float, float],
        raw_goal_center: np.ndarray,
        goal_yaw: float,
    ) -> Tuple[Tuple[Tuple[Tuple[float, float], ...], ...], int, int]:
        xmin, ymin, xmax, ymax = bounds
        polygons = []
        retained = 0
        degenerate = 0
        for ring in rings:
            placement = _ring_center_yaw_bounds(ring)
            if placement is None:
                degenerate += 1
                continue
            center, yaw, _ = placement
            center, yaw = self._scale_placement(
                center, yaw, raw_goal_center, goal_yaw
            )
            half_extent = 0.5 * math.hypot(
                self.vehicle.length_m, self.vehicle.width_m
            )
            if (
                center[0] + half_extent <= xmin
                or center[0] - half_extent >= xmax
                or center[1] + half_extent <= ymin
                or center[1] - half_extent >= ymax
            ):
                continue
            retained += 1
            polygons.append(_rectangle(
                center, self.vehicle.length_m, self.vehicle.width_m, yaw
            ))
        return tuple(polygons), retained, degenerate

    def _scale_placement(
        self,
        center: Sequence[float],
        yaw: float,
        raw_goal_center: np.ndarray,
        goal_yaw: float,
    ) -> Tuple[np.ndarray, float]:
        """Scale a DLP placement in the goal-aligned frame.

        The public bank was built for a 4.69 x 1.94 m ego. Scaling relative
        offsets by the CARLA footprint plus its configured obstacle margin
        before replacing boxes preserves dimensionless clearances for the
        wider Model 3 instead of invalidating tight cases.
        """

        cosine, sine = math.cos(goal_yaw), math.sin(goal_yaw)
        delta = np.asarray(center, dtype=np.float64) - raw_goal_center
        longitudinal = cosine * delta[0] + sine * delta[1]
        lateral = -sine * delta[0] + cosine * delta[1]
        longitudinal *= self.longitudinal_scale
        lateral *= self.lateral_scale
        transformed_center = raw_goal_center + np.asarray((
            cosine * longitudinal - sine * lateral,
            sine * longitudinal + cosine * lateral,
        ))

        relative_yaw = float(yaw) - goal_yaw
        heading_longitudinal = self.longitudinal_scale * math.cos(relative_yaw)
        heading_lateral = self.lateral_scale * math.sin(relative_yaw)
        transformed_yaw = wrap_pi(
            goal_yaw + math.atan2(heading_lateral, heading_longitudinal)
        )
        return transformed_center, transformed_yaw

    def generate(self, semantic_only: bool = False) -> ParkingScene:
        for attempt in range(1, self.config.scenario.max_generation_attempts + 1):
            case_id = int(self.rng.choice(self.case_ids))
            starts, raw_goal, rings = self.cases[case_id][:3]
            candidates = starts if isinstance(starts, list) else (starts,)
            start_id = int(self.rng.integers(0, len(candidates)))
            raw_start = tuple(map(float, candidates[start_id][:3]))
            raw_goal_pose = tuple(map(float, raw_goal[:3]))
            raw_goal_center = _vehicle_center(
                raw_goal_pose, HOPE_REAR_AXLE_TO_CENTER_M
            )
            raw_start_center = _vehicle_center(
                raw_start, HOPE_REAR_AXLE_TO_CENTER_M
            )
            start_center, start_yaw = self._scale_placement(
                raw_start_center, raw_start[2], raw_goal_center, raw_goal_pose[2]
            )
            start_pose = (
                float(start_center[0])
                - self.vehicle.rear_axle_to_center_m * math.cos(start_yaw)
                + float(self.rng.normal(0.0, 0.05)),
                float(start_center[1])
                - self.vehicle.rear_axle_to_center_m * math.sin(start_yaw)
                + float(self.rng.normal(0.0, 0.05)),
                wrap_pi(start_yaw + float(self.rng.normal(0.0, 0.02))),
            )
            goal_pose = (
                float(raw_goal_center[0])
                - self.vehicle.rear_axle_to_center_m * math.cos(raw_goal_pose[2]),
                float(raw_goal_center[1])
                - self.vehicle.rear_axle_to_center_m * math.sin(raw_goal_pose[2]),
                wrap_pi(raw_goal_pose[2]),
            )
            start_flipped = bool(self.rng.random() > 0.5)
            goal_flipped = bool(self.rng.random() > 0.5)
            if start_flipped:
                start_pose = _flip_about_vehicle_center(
                    start_pose, self.vehicle.rear_axle_to_center_m
                )
            if goal_flipped:
                goal_pose = _flip_about_vehicle_center(
                    goal_pose, self.vehicle.rear_axle_to_center_m
                )

            xmin = math.floor(min(start_pose[0], goal_pose[0]) - self.local_half_extent_m)
            xmax = math.ceil(max(start_pose[0], goal_pose[0]) + self.local_half_extent_m)
            ymin = math.floor(min(start_pose[1], goal_pose[1]) - self.local_half_extent_m)
            ymax = math.ceil(max(start_pose[1], goal_pose[1]) + self.local_half_extent_m)
            drivable = (
                (float(xmin), float(ymin)), (float(xmax), float(ymin)),
                (float(xmax), float(ymax)), (float(xmin), float(ymax)),
            )
            obstacles, retained, degenerate = self._adapt_obstacles(
                rings, (xmin, ymin, xmax, ymax), raw_goal_center, raw_goal_pose[2]
            )
            center = _vehicle_center(goal_pose, self.vehicle.rear_axle_to_center_m)
            slot = _rectangle(
                center, self.slot_length_m, self.slot_width_m, goal_pose[2]
            )
            goal_box = tuple(map(tuple, np.asarray(
                vehicle_polygon(self.vehicle, goal_pose).exterior.coords[:-1]
            )))
            scene = ParkingScene(
                scenario_id="dlp-carla-{}-{}".format(case_id, uuid.uuid4().hex[:10]),
                family=self.family,
                start=KinematicState(*start_pose),
                goal_rear_pose=goal_pose,
                slot_polygon=slot,
                goal_vehicle_box=goal_box,
                obstacle_polygons=obstacles,
                drivable_polygon=drivable,
                metadata={
                    "slot_id": "dlp_case_{:03d}_target".format(case_id),
                    "row": "dlp_bank",
                    "source": "hope_dlp_carla_adapted",
                    "generation_mode": "bank_layout_carla_geometry_no_path_precheck",
                    "route_precomputed": False,
                    "route_certification": "none",
                    "generation_attempt": attempt,
                    "parking_type": "dlp",
                    "difficulty": "public_bank",
                    "dlp_case_id": case_id,
                    "dlp_start_candidate_id": start_id,
                    "dlp_case_count": len(self.cases),
                    "dlp_sampling_case_count": len(self.case_ids),
                    "dlp_start_candidate_count": len(candidates),
                    "dlp_original_obstacle_count": len(rings),
                    "dlp_retained_obstacle_count": retained,
                    "dlp_degenerate_obstacle_count": degenerate,
                    "obstacle_kinds": tuple("parked_vehicle" for _ in obstacles),
                    "semantic_pretraining": bool(semantic_only),
                    "start_orientation_flipped": start_flipped,
                    "goal_orientation_flipped": goal_flipped,
                    "slot_length_m": self.slot_length_m,
                    "slot_width_m": self.slot_width_m,
                    "ego_blueprint": self.vehicle.blueprint,
                    "ego_length_m": self.vehicle.length_m,
                    "ego_width_m": self.vehicle.width_m,
                    "ego_wheelbase_m": self.vehicle.wheelbase_m,
                    "ego_rear_axle_to_center_m": self.vehicle.rear_axle_to_center_m,
                    "obstacle_vehicle_blueprint": self.vehicle.blueprint,
                    "obstacle_vehicle_length_m": self.vehicle.length_m,
                    "obstacle_vehicle_width_m": self.vehicle.width_m,
                    "upstream_hope_ego_length_m": HOPE_EGO_LENGTH_M,
                    "upstream_hope_ego_width_m": HOPE_EGO_WIDTH_M,
                    "layout_longitudinal_scale": self.longitudinal_scale,
                    "layout_lateral_scale": self.lateral_scale,
                    "layout_scale_obstacle_margin_m": self.config.shield.obstacle_margin_m,
                },
            )
            world = PolygonCollisionWorld(
                scene, self.vehicle, self.config.shield.obstacle_margin_m
            )
            # Geometry-only reset, matching HOPE. No route solver is called.
            if world.check_pose(scene.start.pose).valid and world.check_pose(goal_pose).valid:
                return scene
        raise RuntimeError(
            "failed to adapt a collision-free DLP layout after {} attempts".format(
                self.config.scenario.max_generation_attempts
            )
        )
