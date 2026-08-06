"""State-conditioned dynamic Action Mask for the next 0.5-second command."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .config import SystemConfig
from .contracts import ActionCommand, KinematicState, ParkingScene
from .dynamics import RateLimitedBicycle
from .geometry import LocalSensorRenderer, PolygonCollisionWorld, RasterBroadPhase, goal_metrics
from .vehicle import TeslaModel3Spec


@dataclass(frozen=True)
class ActionMaskResult:
    safe_speed_fraction: np.ndarray
    steering_units: np.ndarray
    globally_blocked: bool
    exact_rollouts: int
    broad_phase_rollouts: int


class PrecomputedLidarActionMask:
    """HOPE's precomputed 42-action LiDAR mask, scaled to the Tesla box."""

    def __init__(
        self,
        config: SystemConfig,
        vehicle: TeslaModel3Spec,
        dynamics: RateLimitedBicycle,
    ):
        self.config = config
        self.vehicle = vehicle
        self.dynamics = dynamics
        self.renderer = LocalSensorRenderer(config.grid)
        # Public HOPE flattens forward then reverse, each from maximum left
        # steering to maximum right steering.
        self.steering_units = np.linspace(
            1.0, -1.0, config.shield.steering_bins, dtype=np.float32
        )
        self.last_lidar: np.ndarray | None = None
        self._distance_thresholds = self._precompute_distance_thresholds()

    @staticmethod
    def _cross(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]

    def _ray_exit_distances(self, corners: np.ndarray) -> np.ndarray:
        """Farthest intersection of every ego-origin ray with one car box."""

        ray_count = self.config.grid.lidar_rays
        angles = 2.0 * math.pi * np.arange(ray_count, dtype=np.float64) / ray_count
        directions = np.stack((np.cos(angles), np.sin(angles)), axis=1)
        starts = corners
        ends = np.roll(corners, -1, axis=0)
        edges = ends - starts
        ray = directions[:, None, :]
        segment = edges[None, :, :]
        origin_to_segment = starts[None, :, :]
        denominator = self._cross(ray, segment)
        nonparallel = np.abs(denominator) > 1.0e-10
        safe_denominator = np.where(nonparallel, denominator, 1.0)
        distance = self._cross(origin_to_segment, segment) / safe_denominator
        along_segment = self._cross(origin_to_segment, ray) / safe_denominator
        valid = (
            nonparallel
            & (distance >= 0.0)
            & (along_segment >= -1.0e-9)
            & (along_segment <= 1.0 + 1.0e-9)
        )
        return np.max(np.where(valid, distance, 0.0), axis=1)

    def _circular_upsample(self, value: np.ndarray) -> np.ndarray:
        rate = self.config.shield.paper_lidar_upsample
        if rate == 1:
            return value
        count = value.shape[0]
        position = np.arange(count * rate, dtype=np.float64) / float(rate)
        lower = np.floor(position).astype(np.int64) % count
        upper = (lower + 1) % count
        weight_shape = (len(position),) + (1,) * (value.ndim - 1)
        weight = (position - np.floor(position)).reshape(weight_shape)
        return value[lower] * (1.0 - weight) + value[upper] * weight

    def _precompute_distance_thresholds(self) -> np.ndarray:
        substeps = self.config.shield.paper_mask_substeps
        thresholds = np.zeros(
            (
                self.config.grid.lidar_rays,
                2,
                len(self.steering_units),
                substeps,
            ),
            dtype=np.float32,
        )
        local_corners = np.asarray(
            self.vehicle.local_corners_from_rear_axle, dtype=np.float64
        )
        origin = KinematicState(0.0, 0.0, 0.0)
        for direction_index, direction in enumerate((1.0, -1.0)):
            speed = direction * (
                self.config.dynamics.forward_speed_mps
                if direction > 0.0 else self.config.dynamics.reverse_speed_mps
            )
            for steering_index, steering_unit in enumerate(self.steering_units):
                steering = float(steering_unit) * self.vehicle.max_steer_rad
                command = ActionCommand(
                    steering,
                    speed,
                    self.config.dynamics.decision_dt_s,
                )
                rollout = self.dynamics.rollout(origin, command)
                sample_indices = np.linspace(
                    1, len(rollout.samples) - 1, substeps, dtype=np.int64
                )
                for step_index, sample_index in enumerate(sample_indices):
                    x, y, yaw = rollout.samples[sample_index, 1:4]
                    cosine, sine = math.cos(yaw), math.sin(yaw)
                    rotation = np.asarray(
                        ((cosine, sine), (-sine, cosine)), dtype=np.float64
                    )
                    corners = local_corners @ rotation + np.asarray((x, y))
                    thresholds[:, direction_index, steering_index, step_index] = (
                        self._ray_exit_distances(corners)
                    )
        return np.ascontiguousarray(self._circular_upsample(thresholds))

    @staticmethod
    def _minimum_filter_steering(mask: np.ndarray, width: int = 5) -> np.ndarray:
        radius = width // 2
        padded = np.pad(mask, ((0, 0), (radius, radius)), mode="edge")
        windows = [padded[:, index:index + mask.shape[1]] for index in range(width)]
        return np.minimum.reduce(windows)

    def compute(
        self,
        scene: ParkingScene,
        state: KinematicState,
        world: PolygonCollisionWorld | None = None,
    ) -> ActionMaskResult:
        world = world or PolygonCollisionWorld(
            scene, self.vehicle, self.config.shield.obstacle_margin_m
        )
        lidar = self.renderer.lidar(world, state)
        self.last_lidar = np.ascontiguousarray(lidar)
        lidar_metres = self._circular_upsample(lidar) * self.config.grid.lidar_range_m
        clear = (
            (self._distance_thresholds <= lidar_metres[:, None, None, None] + 1.0e-6)
            | (self._distance_thresholds <= 0.0)
        )
        pose_valid = np.all(clear, axis=0)
        safe_prefix = np.cumprod(pose_valid.astype(np.int8), axis=-1)
        mask = safe_prefix.sum(axis=-1).astype(np.float32)
        mask /= float(self.config.shield.paper_mask_substeps)
        decrement = 1.0 / float(self.config.shield.paper_mask_substeps)
        mask[:, 0] = np.maximum(0.0, mask[:, 0] - decrement)
        mask[:, -1] = np.maximum(0.0, mask[:, -1] - decrement)
        mask = self._minimum_filter_steering(mask)
        globally_blocked = bool(np.max(mask) <= 0.0)
        if globally_blocked:
            # Matches the public code's nonzero fallback and avoids a NaN
            # categorical distribution when the vehicle is boxed in.
            mask.fill(0.01)
        return ActionMaskResult(
            safe_speed_fraction=np.ascontiguousarray(mask),
            steering_units=self.steering_units.copy(),
            globally_blocked=globally_blocked,
            exact_rollouts=0,
            broad_phase_rollouts=0,
        )


class DynamicActionMask:
    """Find maximum safe forward/reverse speed for every steering bin."""

    def __init__(
        self,
        config: SystemConfig,
        vehicle: TeslaModel3Spec,
        dynamics: RateLimitedBicycle,
    ):
        self.config = config
        self.vehicle = vehicle
        self.dynamics = dynamics
        self.steering_units = np.linspace(
            -1.0, 1.0, config.shield.steering_bins, dtype=np.float32
        )

    def _context_speed_cap(self, scene: ParkingScene, state: KinematicState, direction: int) -> float:
        maximum = (
            self.config.dynamics.forward_speed_mps
            if direction > 0 else self.config.dynamics.reverse_speed_mps
        )
        metrics = goal_metrics(scene, state, self.vehicle)
        if metrics.position_error_m <= 1.0:
            maximum = min(maximum, self.config.shield.near_goal_1m_speed_mps)
        elif metrics.position_error_m <= 3.0:
            maximum = min(maximum, self.config.shield.near_goal_3m_speed_mps)
        if metrics.goal_coverage >= self.config.shield.coverage_alignment_threshold:
            maximum = min(maximum, self.config.shield.aligning_speed_mps)
        return maximum

    def _valid(
        self,
        world: PolygonCollisionWorld,
        state: KinematicState,
        steering_rad: float,
        signed_speed_mps: float,
        broad_phase: RasterBroadPhase,
    ) -> Tuple[bool, float, bool]:
        rollout = self.dynamics.rollout(
            state,
            ActionCommand(
                target_steering_rad=steering_rad,
                signed_target_speed_mps=signed_speed_mps,
                duration_s=self.config.dynamics.decision_dt_s,
            ),
        )
        # The mask is a fast proposal envelope, like HOPE's LiDAR-derived
        # action mask. The single action selected from this raster envelope is
        # checked by SafetyShield with exact swept polygons before it can
        # change the environment state, so execution safety is unchanged.
        raster_collision = broad_phase.possibly_colliding(rollout)
        return not raster_collision, float("inf"), False

    def compute(
        self,
        scene: ParkingScene,
        state: KinematicState,
        world: PolygonCollisionWorld | None = None,
    ) -> ActionMaskResult:
        world = world or PolygonCollisionWorld(
            scene, self.vehicle, self.config.shield.obstacle_margin_m
        )
        mask = np.zeros((2, len(self.steering_units)), dtype=np.float32)
        exact_rollouts = 0
        broad_rollouts = 0
        broad_phase = RasterBroadPhase(LocalSensorRenderer(self.config.grid), world, state)
        for direction_index, direction in enumerate((1, -1)):
            physical_limit = (
                self.config.dynamics.forward_speed_mps
                if direction > 0 else self.config.dynamics.reverse_speed_mps
            )
            context_limit = self._context_speed_cap(scene, state, direction)
            for steer_index, steer_unit in enumerate(self.steering_units):
                steering = float(steer_unit) * self.vehicle.max_steer_rad
                valid, _, used_exact = self._valid(
                    world, state, steering, direction * context_limit, broad_phase
                )
                exact_rollouts += int(used_exact)
                broad_rollouts += 1
                if valid:
                    mask[direction_index, steer_index] = context_limit / physical_limit
                    continue
                low, high = 0.0, context_limit
                for _ in range(self.config.shield.speed_search_iterations):
                    middle = 0.5 * (low + high)
                    valid, _, used_exact = self._valid(
                        world, state, steering, direction * middle, broad_phase
                    )
                    exact_rollouts += int(used_exact)
                    broad_rollouts += 1
                    if valid:
                        low = middle
                    else:
                        high = middle
                if low >= self.config.shield.blocked_threshold_mps:
                    mask[direction_index, steer_index] = low / physical_limit
        blocked_fraction = self.config.shield.blocked_threshold_mps / max(
            self.config.dynamics.forward_speed_mps,
            self.config.dynamics.reverse_speed_mps,
        )
        if self.config.network.mode == "reference":
            mask = (mask > blocked_fraction).astype(np.float32)
        return ActionMaskResult(
            safe_speed_fraction=np.ascontiguousarray(mask),
            steering_units=self.steering_units.copy(),
            globally_blocked=bool(np.max(mask) <= blocked_fraction),
            exact_rollouts=exact_rollouts,
            broad_phase_rollouts=broad_rollouts,
        )
