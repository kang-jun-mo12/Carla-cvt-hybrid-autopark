"""Policy observation construction from a validated scene and vehicle state."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .config import SystemConfig
from .contracts import EpisodeMemory, KinematicState, ParkingScene, PolicyObservation, wrap_pi
from .geometry import LocalSensorRenderer, PolygonCollisionWorld
from .vehicle import TeslaModel3Spec


class ObservationBuilder:
    def __init__(self, config: SystemConfig, vehicle: TeslaModel3Spec):
        self.config = config
        self.vehicle = vehicle
        self.renderer = LocalSensorRenderer(config.grid)

    def target_vector(self, scene: ParkingScene, state: KinematicState) -> np.ndarray:
        gx, gy, gyaw = scene.goal_rear_pose
        dx, dy = gx - state.x, gy - state.y
        cosine, sine = math.cos(state.yaw), math.sin(state.yaw)
        local_x = cosine * dx + sine * dy
        local_y = -sine * dx + cosine * dy
        yaw_error = wrap_pi(gyaw - state.yaw)
        distance = math.hypot(local_x, local_y)
        bearing = math.atan2(local_y, local_x)
        normalizer = self.config.goal.max_distance_normalizer_m
        return np.asarray(
            [
                np.clip(distance / normalizer, 0.0, 1.0),
                math.cos(bearing), math.sin(bearing),
                math.cos(yaw_error), math.sin(yaw_error),
            ], dtype=np.float32,
        )

    def vehicle_vector(self, state: KinematicState, memory: EpisodeMemory) -> np.ndarray:
        dynamics = self.config.dynamics
        speed_scale = dynamics.forward_speed_mps if state.speed_mps >= 0.0 else dynamics.reverse_speed_mps
        max_steer_rate = math.radians(dynamics.max_steering_rate_deg_s)
        accel_scale = dynamics.max_acceleration_mps2 if state.acceleration_mps2 >= 0.0 else dynamics.max_deceleration_mps2
        return np.asarray(
            [
                np.clip(state.speed_mps / speed_scale, -1.0, 1.0),
                np.clip(state.steering_rad / self.vehicle.max_steer_rad, -1.0, 1.0),
                np.clip(state.acceleration_mps2 / accel_scale, -1.0, 1.0),
                np.clip(state.steering_rate_rad_s / max_steer_rate, -1.0, 1.0),
                float(state.direction),
                np.clip(state.gear_dwell_remaining_s / max(1.0e-6, dynamics.gear_dwell_s), 0.0, 1.0),
                memory.decision_fraction,
                np.clip(memory.best_goal_coverage, 0.0, 1.0),
                np.clip(memory.initial_goal_distance_m / self.config.goal.max_distance_normalizer_m, 0.0, 1.0),
            ], dtype=np.float32,
        )

    def build(
        self,
        scene: ParkingScene,
        state: KinematicState,
        memory: EpisodeMemory,
        action_mask: np.ndarray,
        world: Optional[PolygonCollisionWorld] = None,
        precomputed_lidar: Optional[np.ndarray] = None,
    ) -> PolicyObservation:
        world = world or PolygonCollisionWorld(scene, self.vehicle, self.config.shield.obstacle_margin_m)
        return PolicyObservation(
            bev=self.renderer.semantic_bev(scene, state, memory.history_world),
            lidar=(
                self.renderer.lidar(world, state)
                if precomputed_lidar is None
                else np.asarray(precomputed_lidar, dtype=np.float32)
            ),
            target=self.target_vector(scene, state),
            action_mask=np.asarray(action_mask, dtype=np.float32),
            vehicle_state=self.vehicle_vector(state, memory),
        )
