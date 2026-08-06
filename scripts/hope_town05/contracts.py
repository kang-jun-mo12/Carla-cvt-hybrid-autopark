"""Validated data contracts shared by training, planning and CARLA inference."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np


def wrap_pi(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _polygon(value: Sequence[Sequence[float]], name: str) -> Tuple[Tuple[float, float], ...]:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2 or len(array) < 3:
        raise ValueError("{} must contain at least three [x,y] vertices".format(name))
    if not np.isfinite(array).all():
        raise ValueError("{} contains non-finite vertices".format(name))
    return tuple((float(point[0]), float(point[1])) for point in array)


@dataclass(frozen=True)
class KinematicState:
    x: float
    y: float
    yaw: float
    speed_mps: float = 0.0
    steering_rad: float = 0.0
    acceleration_mps2: float = 0.0
    steering_rate_rad_s: float = 0.0
    direction: int = 0
    gear_dwell_remaining_s: float = 0.0

    def __post_init__(self) -> None:
        values = np.asarray(
            (
                self.x,
                self.y,
                self.yaw,
                self.speed_mps,
                self.steering_rad,
                self.acceleration_mps2,
                self.steering_rate_rad_s,
                self.gear_dwell_remaining_s,
            ),
            dtype=np.float64,
        )
        if not np.isfinite(values).all():
            raise ValueError("kinematic state must be finite")
        if int(self.direction) not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0 or +1")
        object.__setattr__(self, "yaw", wrap_pi(self.yaw))
        object.__setattr__(self, "direction", int(self.direction))
        object.__setattr__(
            self,
            "gear_dwell_remaining_s",
            max(0.0, float(self.gear_dwell_remaining_s)),
        )

    @property
    def pose(self) -> Tuple[float, float, float]:
        return float(self.x), float(self.y), float(self.yaw)


@dataclass(frozen=True)
class ActionCommand:
    target_steering_rad: float
    signed_target_speed_mps: float
    duration_s: float = 0.50

    def as_array(self) -> np.ndarray:
        return np.asarray(
            [self.target_steering_rad, self.signed_target_speed_mps],
            dtype=np.float32,
        )


@dataclass
class EpisodeMemory:
    decision: int
    max_decisions: int
    best_goal_coverage: float
    initial_goal_distance_m: float
    history_world: list = field(default_factory=list)

    @property
    def decision_fraction(self) -> float:
        return float(np.clip(self.decision / float(max(1, self.max_decisions)), 0.0, 1.0))

    def copy(self) -> "EpisodeMemory":
        return EpisodeMemory(
            decision=int(self.decision),
            max_decisions=int(self.max_decisions),
            best_goal_coverage=float(self.best_goal_coverage),
            initial_goal_distance_m=float(self.initial_goal_distance_m),
            history_world=list(self.history_world),
        )


@dataclass(frozen=True)
class ParkingScene:
    scenario_id: str
    family: str
    start: KinematicState
    goal_rear_pose: Tuple[float, float, float]
    slot_polygon: Tuple[Tuple[float, float], ...]
    goal_vehicle_box: Tuple[Tuple[float, float], ...]
    obstacle_polygons: Tuple[Tuple[Tuple[float, float], ...], ...]
    drivable_polygon: Tuple[Tuple[float, float], ...]
    metadata: Optional[Mapping[str, object]] = None

    def __post_init__(self) -> None:
        if self.family == "":
            raise ValueError("scene family must be non-empty")
        goal = np.asarray(self.goal_rear_pose, dtype=np.float64)
        if goal.shape != (3,) or not np.isfinite(goal).all():
            raise ValueError("goal_rear_pose must be finite [x,y,yaw]")
        object.__setattr__(self, "goal_rear_pose", tuple(map(float, goal)))
        object.__setattr__(self, "slot_polygon", _polygon(self.slot_polygon, "slot_polygon"))
        object.__setattr__(
            self,
            "goal_vehicle_box",
            _polygon(self.goal_vehicle_box, "goal_vehicle_box"),
        )
        object.__setattr__(
            self,
            "drivable_polygon",
            _polygon(self.drivable_polygon, "drivable_polygon"),
        )
        obstacles = tuple(
            _polygon(item, "obstacle_polygon") for item in self.obstacle_polygons
        )
        object.__setattr__(self, "obstacle_polygons", obstacles)


@dataclass(frozen=True)
class PolicyObservation:
    bev: np.ndarray
    lidar: np.ndarray
    target: np.ndarray
    action_mask: np.ndarray
    vehicle_state: np.ndarray

    def __post_init__(self) -> None:
        bev = np.asarray(self.bev)
        lidar = np.asarray(self.lidar, dtype=np.float32)
        target = np.asarray(self.target, dtype=np.float32)
        mask = np.asarray(self.action_mask, dtype=np.float32)
        vehicle = np.asarray(self.vehicle_state, dtype=np.float32)
        if bev.shape != (3, 64, 64) or bev.dtype != np.uint8:
            raise ValueError("BEV must be uint8 [3,64,64]")
        if lidar.shape != (120,) or target.shape != (5,):
            raise ValueError("LiDAR or target contract is invalid")
        if mask.shape != (2, 21) or vehicle.shape != (9,):
            raise ValueError("Action Mask or Vehicle State contract is invalid")
        for name, value in (
            ("lidar", lidar),
            ("target", target),
            ("action_mask", mask),
            ("vehicle_state", vehicle),
        ):
            if not np.isfinite(value).all():
                raise ValueError("{} contains non-finite values".format(name))
        object.__setattr__(self, "bev", np.ascontiguousarray(bev))
        object.__setattr__(self, "lidar", np.ascontiguousarray(lidar))
        object.__setattr__(self, "target", np.ascontiguousarray(target))
        object.__setattr__(self, "action_mask", np.ascontiguousarray(mask))
        object.__setattr__(self, "vehicle_state", np.ascontiguousarray(vehicle))

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {
            "bev": self.bev,
            "lidar": self.lidar,
            "target": self.target,
            "action_mask": self.action_mask,
            "vehicle_state": self.vehicle_state,
        }


@dataclass(frozen=True)
class DynamicsRollout:
    final_state: KinematicState
    samples: np.ndarray
    command: ActionCommand

    def __post_init__(self) -> None:
        samples = np.asarray(self.samples, dtype=np.float64)
        if samples.ndim != 2 or samples.shape[1] != 10 or len(samples) < 2:
            raise ValueError("rollout samples must be [N,10]")
        object.__setattr__(self, "samples", np.ascontiguousarray(samples))


@dataclass(frozen=True)
class GoalMetrics:
    goal_coverage: float
    goal_iou: float
    slot_inside_ratio: float
    position_error_m: float
    yaw_error_rad: float


@dataclass(frozen=True)
class ShieldResult:
    raw_unit_action: np.ndarray
    differentiable_command: ActionCommand
    executed_command: ActionCommand
    rollout: DynamicsRollout
    shield_override: bool
    motion_available_for_sample: bool
    globally_blocked: bool
    intervention_ratio: float
    min_clearance_m: float


@dataclass(frozen=True)
class TimedControlSequence:
    commands: Tuple[ActionCommand, ...]
    states: np.ndarray
    score: float
    min_clearance_m: float
    metadata: Mapping[str, object]


@dataclass(frozen=True)
class PlanResult:
    success: bool
    controls: Tuple[ActionCommand, ...]
    states: np.ndarray
    message: str
    metadata: Mapping[str, object]
