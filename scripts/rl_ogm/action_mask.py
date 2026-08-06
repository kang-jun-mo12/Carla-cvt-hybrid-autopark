"""Vectorized swept-volume safety envelope for continuous SAC actions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from hybrid_astar_8ch_bev import (
    BEV_RESOLUTION,
    BEV_X_MAX,
    BEV_Y_MIN,
    CollisionChecker,
    VehicleConfig,
)

from .config import ShieldConfig
from .kinematics import KinematicState, constant_curvature_pose


@dataclass(frozen=True)
class ActionEnvelope:
    steer_normalized: np.ndarray
    safe_speed_mps: np.ndarray  # [2, bins], row 0 forward, row 1 reverse
    minimum_clearance_m: np.ndarray
    forward_limit_mps: float
    reverse_limit_mps: float
    obstacle_distance_m: np.ndarray
    obstacle_range_m: float

    def __post_init__(self) -> None:
        bins = np.asarray(self.steer_normalized, dtype=np.float32)
        speed = np.asarray(self.safe_speed_mps, dtype=np.float32)
        clearance = np.asarray(self.minimum_clearance_m, dtype=np.float32)
        obstacle = np.asarray(self.obstacle_distance_m, dtype=np.float32).reshape((-1,))
        if speed.shape != (2, len(bins)) or clearance.shape != speed.shape:
            raise ValueError("envelope arrays have inconsistent shapes")
        if np.any(speed < -1e-8):
            raise ValueError("safe speeds must be non-negative magnitudes")
        object.__setattr__(self, "steer_normalized", bins)
        object.__setattr__(self, "safe_speed_mps", speed)
        object.__setattr__(self, "minimum_clearance_m", clearance)
        object.__setattr__(self, "obstacle_distance_m", obstacle)

    @property
    def model_input(self) -> np.ndarray:
        limits = np.asarray([[self.forward_limit_mps], [self.reverse_limit_mps]], dtype=np.float32)
        return np.clip(self.safe_speed_mps / np.maximum(limits, 1e-6), 0.0, 1.0)

    @property
    def obstacle_model_input(self) -> np.ndarray:
        scale = max(float(self.obstacle_range_m), 1e-6)
        return np.clip(self.obstacle_distance_m / scale, 0.0, 1.0).astype(np.float32)

    def interpolate_speed(self, steer_normalized: float, direction: int) -> float:
        row = 0 if int(direction) >= 0 else 1
        return float(
            np.interp(
                float(np.clip(steer_normalized, -1.0, 1.0)),
                self.steer_normalized,
                self.safe_speed_mps[row],
            )
        )


@dataclass(frozen=True)
class ShieldedAction:
    steer_normalized: float
    speed_fraction: float
    steer_rad: float
    speed_mps: float
    safe_speed_mps: float
    stopped_by_shield: bool


class SweptActionShield:
    """HOPE-style ray/anchor mask; final selected motion is checked exactly."""

    def __init__(self, vehicle: VehicleConfig, config: ShieldConfig = ShieldConfig()):
        config.validate()
        self.vehicle = vehicle
        self.config = config
        self.steers_normalized = np.linspace(-1.0, 1.0, config.steering_bins, dtype=np.float32)
        self.steers = self.steers_normalized.astype(np.float64) * float(vehicle.max_steer)
        self.ray_angles = np.linspace(
            -math.pi,
            math.pi,
            int(config.obstacle_ray_bins),
            endpoint=False,
            dtype=np.float64,
        )
        self._anchor, self._base_anchor = self._build_anchor_matrix()

    def _ray_polygon_extent(self, corners: np.ndarray) -> np.ndarray:
        """Return the far intersection of each ego-centred ray and an OBB."""

        polygon = np.asarray(corners, dtype=np.float64).reshape((-1, 2))
        rays = np.stack((np.cos(self.ray_angles), np.sin(self.ray_angles)), axis=1)
        output = np.zeros(len(rays), dtype=np.float64)
        for index in range(len(polygon)):
            start = polygon[index]
            edge = polygon[(index + 1) % len(polygon)] - start
            denominator = rays[:, 0] * edge[1] - rays[:, 1] * edge[0]
            valid_denominator = np.abs(denominator) > 1e-10
            safe_denominator = np.where(valid_denominator, denominator, 1.0)
            cross_start_edge = start[0] * edge[1] - start[1] * edge[0]
            distance = cross_start_edge / safe_denominator
            segment_fraction = (
                start[0] * rays[:, 1] - start[1] * rays[:, 0]
            ) / safe_denominator
            valid = (
                valid_denominator
                & (distance >= 0.0)
                & (segment_fraction >= -1e-8)
                & (segment_fraction <= 1.0 + 1e-8)
            )
            output = np.maximum(output, np.where(valid, distance, 0.0))
        return output

    def _build_anchor_matrix(self) -> Tuple[np.ndarray, np.ndarray]:
        """Precompute swept vehicle radial envelopes for all 42 primitives."""

        steps = int(self.config.action_mask_substeps)
        rays = len(self.ray_angles)
        anchor = np.zeros((2, len(self.steers), steps, rays), dtype=np.float32)
        base = self._ray_polygon_extent(
            np.asarray(self.vehicle.corners_from_rear(0.0, 0.0, 0.0), dtype=np.float64)
        )
        direction_limits = (
            float(self.config.forward_speed_mps),
            float(self.config.reverse_speed_mps),
        )
        for row, direction in enumerate((1.0, -1.0)):
            max_distance = direction_limits[row] * float(self.config.decision_dt_s)
            distances = direction * np.linspace(
                max_distance / float(steps),
                max_distance,
                steps,
                dtype=np.float64,
            )
            for steer_index, steer in enumerate(self.steers):
                x, y, yaw = constant_curvature_pose(
                    np.zeros(steps, dtype=np.float64),
                    np.zeros(steps, dtype=np.float64),
                    np.zeros(steps, dtype=np.float64),
                    np.full(steps, float(steer), dtype=np.float64),
                    distances,
                    self.vehicle.wheel_base,
                )
                swept = base.copy()
                for step in range(steps):
                    corners = np.asarray(
                        self.vehicle.corners_from_rear(
                            float(x[step]),
                            float(y[step]),
                            float(yaw[step]),
                        ),
                        dtype=np.float64,
                    )
                    swept = np.maximum(swept, self._ray_polygon_extent(corners))
                    anchor[row, steer_index, step] = swept
        return anchor, base.astype(np.float32)

    def obstacle_distances(
        self,
        checker: CollisionChecker,
        state: KinematicState,
    ) -> np.ndarray:
        """Vectorized 120-ray obstacle representation used by mask and network."""

        sample_step = min(0.5 * float(BEV_RESOLUTION), 0.05)
        distances = np.arange(
            sample_step,
            float(self.config.obstacle_range_m) + 0.5 * sample_step,
            sample_step,
            dtype=np.float64,
        )
        angles = self.ray_angles + float(state.yaw)
        x = float(state.x) + np.cos(angles)[:, None] * distances[None, :]
        y = float(state.y) + np.sin(angles)[:, None] * distances[None, :]
        rows = np.floor((float(BEV_X_MAX) - x) / float(BEV_RESOLUTION)).astype(np.int64)
        cols = np.floor((y - float(BEV_Y_MIN)) / float(BEV_RESOLUTION)).astype(np.int64)
        in_bounds = (
            (rows >= 0)
            & (rows < checker.obstacle.shape[0])
            & (cols >= 0)
            & (cols < checker.obstacle.shape[1])
        )
        clipped_rows = np.clip(rows, 0, checker.obstacle.shape[0] - 1)
        clipped_cols = np.clip(cols, 0, checker.obstacle.shape[1] - 1)
        occupied = np.logical_or(
            ~in_bounds,
            checker.obstacle[clipped_rows, clipped_cols],
        )
        has_hit = occupied.any(axis=1)
        first = occupied.argmax(axis=1)
        result = np.where(
            has_hit,
            distances[first],
            float(self.config.obstacle_range_m),
        )
        # Cover the angular gap between adjacent rays conservatively.
        result = np.minimum.reduce(
            (np.roll(result, -1), result, np.roll(result, 1))
        )
        return result.astype(np.float32)

    def _validity_and_clearance(
        self,
        checker: CollisionChecker,
        x: np.ndarray,
        y: np.ndarray,
        yaw: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Conservative circle-distance check for arrays [2,S,N]."""

        c = np.cos(yaw)
        s = np.sin(yaw)
        clearance = np.full(x.shape, np.inf, dtype=np.float64)
        in_bounds = np.ones(x.shape, dtype=bool)
        half_l = 0.5 * self.vehicle.length + self.vehicle.safety_margin
        half_w = 0.5 * self.vehicle.width + self.vehicle.safety_margin
        center_x = x + self.vehicle.rear_axle_to_center * c - self.vehicle.rear_axle_lateral_offset * s
        center_y = y + self.vehicle.rear_axle_to_center * s + self.vehicle.rear_axle_lateral_offset * c
        for lx, ly in ((half_l, half_w), (half_l, -half_w), (-half_l, half_w), (-half_l, -half_w)):
            corner_x = center_x + lx * c - ly * s
            corner_y = center_y + lx * s + ly * c
            in_bounds &= (
                (corner_x >= -10.0)
                & (corner_x <= 10.0)
                & (corner_y >= -10.0)
                & (corner_y <= 10.0)
            )
        for local_x, local_y in checker.circle_offsets:
            circle_x = x + float(local_x) * c - float(local_y) * s
            circle_y = y + float(local_x) * s + float(local_y) * c
            rows, cols, sample_offset = checker._nearest_cells(circle_x, circle_y)
            lower = checker.distance[rows, cols].astype(np.float64) - sample_offset - checker.cell_half_diagonal
            clearance = np.minimum(clearance, lower - checker.circle_radius)
        valid = np.logical_and(in_bounds, clearance > 0.0)
        # Covering circles deliberately over-approximate the rectangle and can
        # otherwise forbid reversing away from a nearby wall. Resolve only the
        # ambiguous broad-phase poses with the project's exact OBB-vs-cell
        # checker. This preserves vectorized speed in open space and matches
        # final validation in tight parking geometry.
        ambiguous = np.argwhere(np.logical_and(in_bounds, clearance <= 0.0))
        for index in ambiguous:
            key = tuple(int(value) for value in index)
            exact_ok, exact_clearance = checker.pose_ok(
                (float(x[key]), float(y[key]), float(yaw[key]))
            )
            if exact_ok:
                valid[key] = True
                clearance[key] = float(exact_clearance)
        return valid, clearance

    def compute(self, checker: CollisionChecker, state: KinematicState) -> ActionEnvelope:
        obstacle_distance = self.obstacle_distances(checker, state)
        current_clearance = np.maximum(
            obstacle_distance - self._base_anchor,
            0.0,
        )
        radial_expansion = np.maximum(
            self._anchor - self._base_anchor[None, None, None, :],
            0.0,
        )
        safe = np.all(
            radial_expansion + float(self.config.response_buffer_m)
            <= current_clearance[None, None, None, :],
            axis=3,
        )
        prefix_valid = np.logical_and.accumulate(safe, axis=2)
        safe_steps = prefix_valid.sum(axis=2).astype(np.float64)
        direction_limits = np.asarray(
            [self.config.forward_speed_mps, self.config.reverse_speed_mps], dtype=np.float64
        )[:, None]
        speed = direction_limits * safe_steps / float(self.config.action_mask_substeps)
        for index, steer_value in enumerate(self.steers):
            for row, direction in enumerate((1, -1)):
                physical = self.vehicle.max_speed_for_bicycle_steer_kmh(float(steer_value), direction) / 3.6
                speed[row, index] = min(speed[row, index], physical)
        final_index = np.maximum(safe_steps.astype(np.int64) - 1, 0)
        min_clearance = np.empty((2, len(self.steers)), dtype=np.float32)
        for row in range(2):
            for steer_index in range(len(self.steers)):
                expansion = radial_expansion[
                    row,
                    steer_index,
                    final_index[row, steer_index],
                ]
                min_clearance[row, steer_index] = float(
                    np.min(current_clearance - expansion)
                )
        min_clearance[safe_steps <= 0] = -1.0
        return ActionEnvelope(
            steer_normalized=self.steers_normalized.copy(),
            safe_speed_mps=speed.astype(np.float32),
            minimum_clearance_m=min_clearance.astype(np.float32),
            forward_limit_mps=self.config.forward_speed_mps,
            reverse_limit_mps=self.config.reverse_speed_mps,
            obstacle_distance_m=obstacle_distance,
            obstacle_range_m=self.config.obstacle_range_m,
        )

    def apply(
        self,
        action: np.ndarray,
        envelope: ActionEnvelope,
    ) -> ShieldedAction:
        value = np.asarray(action, dtype=np.float64).reshape((-1,))
        if len(value) != 2 or not np.isfinite(value).all():
            raise ValueError("action must be finite [steer_normalized, signed_speed_fraction]")
        steer_norm = float(np.clip(value[0], -1.0, 1.0))
        speed_fraction = float(np.clip(value[1], -1.0, 1.0))
        direction = 1 if speed_fraction >= 0.0 else -1
        safe_speed = envelope.interpolate_speed(steer_norm, direction)
        speed = math.copysign(abs(speed_fraction) * safe_speed, speed_fraction)
        stopped = abs(speed) < self.config.minimum_motion_mps
        if stopped:
            speed = 0.0
        return ShieldedAction(
            steer_normalized=steer_norm,
            speed_fraction=speed_fraction,
            steer_rad=steer_norm * float(self.vehicle.max_steer),
            speed_mps=float(speed),
            safe_speed_mps=float(safe_speed),
            stopped_by_shield=bool(stopped and abs(speed_fraction) >= 0.05),
        )
