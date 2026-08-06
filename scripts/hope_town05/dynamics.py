"""Rate-limited kinematic bicycle dynamics used by training and validation."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import List

import numpy as np

from .config import DynamicsConfig
from .contracts import ActionCommand, DynamicsRollout, KinematicState, wrap_pi
from .vehicle import TeslaModel3Spec


def _move_toward(value: float, target: float, positive_rate: float, negative_rate: float, dt: float) -> float:
    delta = float(target) - float(value)
    limit = (positive_rate if delta >= 0.0 else negative_rate) * dt
    return float(value + np.clip(delta, -abs(limit), abs(limit)))


class RateLimitedBicycle:
    """Deterministic actuator model with explicit gear-change dwell state."""

    def __init__(self, vehicle: TeslaModel3Spec, config: DynamicsConfig):
        self.vehicle = vehicle
        self.config = config

    def clamp_command(self, command: ActionCommand) -> ActionCommand:
        steer = float(np.clip(command.target_steering_rad, -self.vehicle.max_steer_rad, self.vehicle.max_steer_rad))
        speed = float(np.clip(command.signed_target_speed_mps, -self.config.reverse_speed_mps, self.config.forward_speed_mps))
        duration = max(self.config.integration_dt_s, float(command.duration_s))
        return ActionCommand(steer, speed, duration)

    @staticmethod
    def _row(t: float, state: KinematicState) -> List[float]:
        return [
            float(t), state.x, state.y, state.yaw, state.speed_mps,
            state.steering_rad, state.acceleration_mps2,
            state.steering_rate_rad_s, float(state.direction),
            state.gear_dwell_remaining_s,
        ]

    def rollout(self, initial: KinematicState, command: ActionCommand) -> DynamicsRollout:
        command = self.clamp_command(command)
        dt = self.config.integration_dt_s
        steps = max(1, int(round(command.duration_s / dt)))
        state = initial
        samples = [self._row(0.0, state)]
        requested_direction = 0
        if command.signed_target_speed_mps > self.config.stopped_speed_mps:
            requested_direction = 1
        elif command.signed_target_speed_mps < -self.config.stopped_speed_mps:
            requested_direction = -1

        for index in range(steps):
            dwell = max(0.0, state.gear_dwell_remaining_s - dt)
            direction = state.direction
            speed = state.speed_mps
            effective_target = command.signed_target_speed_mps

            if requested_direction == 0:
                effective_target = 0.0
            elif direction == 0:
                direction = requested_direction
            elif requested_direction != direction:
                effective_target = 0.0
                if abs(speed) <= self.config.stopped_speed_mps:
                    speed = 0.0
                    if state.gear_dwell_remaining_s <= 0.0:
                        dwell = self.config.gear_dwell_s
                    elif dwell <= 1.0e-9:
                        direction = requested_direction
                        effective_target = command.signed_target_speed_mps

            accelerating = abs(effective_target) > abs(speed) and speed * effective_target >= 0.0
            rate = self.config.max_acceleration_mps2 if accelerating else self.config.max_deceleration_mps2
            next_speed = _move_toward(speed, effective_target, rate, rate, dt)
            if abs(next_speed) < self.config.stopped_speed_mps and abs(effective_target) < self.config.stopped_speed_mps:
                next_speed = 0.0

            max_steer_rate = math.radians(self.config.max_steering_rate_deg_s)
            next_steer = _move_toward(
                state.steering_rad, command.target_steering_rad,
                max_steer_rate, max_steer_rate, dt,
            )
            accel = (next_speed - state.speed_mps) / dt
            steer_rate = (next_steer - state.steering_rad) / dt
            mean_speed = 0.5 * (state.speed_mps + next_speed)
            mean_steer = 0.5 * (state.steering_rad + next_steer)
            yaw_rate = mean_speed * math.tan(mean_steer) / self.vehicle.wheelbase_m
            yaw_mid = state.yaw + 0.5 * yaw_rate * dt
            next_state = KinematicState(
                x=state.x + mean_speed * math.cos(yaw_mid) * dt,
                y=state.y + mean_speed * math.sin(yaw_mid) * dt,
                yaw=wrap_pi(state.yaw + yaw_rate * dt),
                speed_mps=next_speed,
                steering_rad=next_steer,
                acceleration_mps2=accel,
                steering_rate_rad_s=steer_rate,
                direction=direction,
                gear_dwell_remaining_s=dwell,
            )
            state = next_state
            samples.append(self._row((index + 1) * dt, state))

        return DynamicsRollout(state, np.asarray(samples, dtype=np.float64), command)


class InstantBicycle(RateLimitedBicycle):
    """Public-HOPE instantaneous kinematic single-track transition."""

    def rollout(self, initial: KinematicState, command: ActionCommand) -> DynamicsRollout:
        command = self.clamp_command(command)
        steps = max(1, int(round(command.duration_s / self.config.integration_dt_s)))
        dt = command.duration_s / float(steps)
        speed = command.signed_target_speed_mps
        steering = command.target_steering_rad
        direction = int(np.sign(speed))
        state = replace(
            initial,
            speed_mps=speed,
            steering_rad=steering,
            acceleration_mps2=0.0,
            steering_rate_rad_s=0.0,
            direction=direction,
            gear_dwell_remaining_s=0.0,
        )
        samples = [self._row(0.0, state)]
        for index in range(steps):
            yaw_rate = speed * math.tan(steering) / self.vehicle.wheelbase_m
            yaw_mid = state.yaw + 0.5 * yaw_rate * dt
            state = KinematicState(
                x=state.x + speed * math.cos(yaw_mid) * dt,
                y=state.y + speed * math.sin(yaw_mid) * dt,
                yaw=wrap_pi(state.yaw + yaw_rate * dt),
                speed_mps=speed,
                steering_rad=steering,
                acceleration_mps2=0.0,
                steering_rate_rad_s=0.0,
                direction=direction,
                gear_dwell_remaining_s=0.0,
            )
            samples.append(self._row((index + 1) * dt, state))
        return DynamicsRollout(state, np.asarray(samples, dtype=np.float64), command)
