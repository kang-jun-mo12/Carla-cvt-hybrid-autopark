"""Direct low-speed CARLA closed-loop adapter for RL-OGM fine tuning.

The perception provider is intentionally injected: the live process can use
the current CVT+semantic-LiDAR fusion without importing PyTorch into Python
3.7, while the policy remains in the Python 3.11 worker.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from hybrid_astar_8ch_bev import VehicleConfig

from .action_mask import SweptActionShield
from .config import EnvConfig
from .env import StaticParkingEnv


class CarlaCollisionLatch:
    def __init__(self, world, vehicle):
        blueprint = world.get_blueprint_library().find("sensor.other.collision")
        self.sensor = world.spawn_actor(blueprint, __import__("carla").Transform(), attach_to=vehicle)
        self.events = []
        self.sensor.listen(self.events.append)

    @property
    def collided(self) -> bool:
        return bool(self.events)

    def clear(self) -> None:
        self.events[:] = []

    def destroy(self) -> None:
        if self.sensor is not None:
            self.sensor.stop()
            self.sensor.destroy()
            self.sensor = None


class CarlaStaticParkingEnv:
    """Apply learned actions to CARLA physics and observe a fresh OGM each step.

    ``observation_provider`` must return a StaticScenario in the current ego
    frame. ``reset_callback`` randomizes/teleports the world and returns after
    sensors have synchronized.
    """

    def __init__(
        self,
        world,
        vehicle_actor,
        observation_provider: Callable[[], object],
        reset_callback: Callable[[], None],
        vehicle: Optional[VehicleConfig] = None,
        config: EnvConfig = EnvConfig(),
    ):
        self.world = world
        self.actor = vehicle_actor
        self.observation_provider = observation_provider
        self.reset_callback = reset_callback
        self.vehicle = vehicle or VehicleConfig()
        self.config = config
        self.collision_latch = CarlaCollisionLatch(world, vehicle_actor)
        self.local_env = None
        self.observation = None
        self.steps = 0
        self.previous_potential = 0.0

    def _refresh(self):
        scenario = self.observation_provider()
        env = StaticParkingEnv(self.vehicle, self.config)
        observation, info = env.reset(scenario)
        self.local_env = env
        self.observation = observation
        return observation, info

    def reset(self):
        self.actor.apply_control(__import__("carla").VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
        self.reset_callback()
        self.collision_latch.clear()
        self.steps = 0
        observation, info = self._refresh()
        self.previous_potential = self.local_env._potential(self.local_env.state)
        return observation, info

    def _speed_mps(self) -> float:
        velocity = self.actor.get_velocity()
        return math.sqrt(float(velocity.x) ** 2 + float(velocity.y) ** 2 + float(velocity.z) ** 2)

    def _apply_for_decision(self, steer_rad: float, target_speed_mps: float) -> None:
        carla = __import__("carla")
        ticks = max(1, int(round(self.config.shield.decision_dt_s / self.vehicle.fixed_delta_seconds)))
        reverse = target_speed_mps < 0.0
        for _ in range(ticks):
            measured = self._speed_mps()
            target = abs(float(target_speed_mps))
            error = target - measured
            throttle = float(np.clip(0.22 + 0.55 * error, 0.0, 0.55)) if target > 0.02 else 0.0
            brake = float(np.clip(-0.8 * error, 0.0, 1.0)) if measured > target + 0.05 else 0.0
            if target <= 0.02:
                brake = 1.0
            steer = self.vehicle.carla_steer_command(steer_rad, 3.6 * measured)
            self.actor.apply_control(
                carla.VehicleControl(
                    throttle=throttle,
                    steer=float(np.clip(steer, -1.0, 1.0)),
                    brake=brake,
                    reverse=bool(reverse),
                    hand_brake=False,
                    manual_gear_shift=False,
                )
            )
            self.world.tick()

    def step(self, action):
        if self.local_env is None:
            raise RuntimeError("reset() must be called first")
        envelope = self.local_env.envelope
        shielded = self.local_env.shield.apply(action, envelope)
        self._apply_for_decision(shielded.steer_rad, shielded.speed_mps)
        self.steps += 1
        next_observation, refresh_info = self._refresh()
        next_potential = self.local_env._potential(self.local_env.state)
        reward = self.config.reward.step + self.config.reward.potential_scale * (next_potential - self.previous_potential)
        self.previous_potential = next_potential
        connector = self.local_env.try_connector(commit=False)
        success = bool(connector.success)
        collision = self.collision_latch.collided
        terminated = bool(success or collision)
        truncated = bool(self.steps >= self.config.max_decisions and not terminated)
        if success:
            reward += self.config.reward.success
        if collision:
            reward += self.config.reward.collision
        if truncated:
            reward += self.config.reward.timeout
        return next_observation, float(reward), terminated, truncated, {
            "success": success,
            "collision": collision,
            "connector": connector.metadata if success else None,
            "shielded_action": shielded.__dict__,
            "refresh": refresh_info,
        }

    def close(self) -> None:
        self.collision_latch.destroy()
