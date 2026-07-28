#!/usr/bin/env python
"""Fast residual-parking curriculum with the live controller observation contract.

This environment pre-trains the SAC residual actor without requiring a second
CARLA server.  CARLA fine-tuning can then reuse the exact observation/action
vectors recorded by the live inference client.
"""

from __future__ import print_function

import math

import numpy as np

from dynamic_obstacle_avoidance import (
    OBSERVATION_SIZE,
    analyze_dynamic_risk,
    build_policy_observation,
)


class DynamicParkingResidualEnv(object):
    observation_dim = OBSERVATION_SIZE
    action_dim = 2

    def __init__(
        self,
        seed=7,
        dt=0.10,
        max_steps=300,
        obstacle_classes=None,
    ):
        self.random = np.random.RandomState(int(seed))
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.obstacle_classes = (
            None
            if obstacle_classes is None
            else tuple(str(value) for value in obstacle_classes)
        )
        if self.obstacle_classes is not None and not self.obstacle_classes:
            raise ValueError("obstacle_classes must not be empty")
        self.previous_action = np.zeros(2, dtype=np.float32)
        self.reset()

    def _spawn_obstacles(self):
        obstacle_count = int(self.random.choice([0, 1, 1, 1, 2, 2, 3]))
        obstacles = []
        for object_id in range(obstacle_count):
            if self.obstacle_classes is None:
                class_name = str(
                    self.random.choice(
                        ["pedestrian", "vehicle", "dynamic"],
                        p=[0.48, 0.42, 0.10],
                    )
                )
            else:
                class_name = str(
                    self.random.choice(self.obstacle_classes)
                )
            if class_name == "vehicle":
                length, width = 4.2, 1.9
            elif class_name == "pedestrian":
                length, width = 0.8, 0.7
            else:
                length, width = 1.2, 0.9
            travel_x = float(self.random.uniform(6.5, min(16.0, self.remaining + 4.0)))
            y = float(self.random.uniform(-3.6, 3.6))
            scenario = int(self.random.randint(0, 4))
            if scenario == 0:  # stopped obstacle on/near the path
                y = float(self.random.uniform(-1.0, 1.0))
                vx, vy = 0.0, 0.0
            elif scenario == 1:  # crossing pedestrian/vehicle
                y = float(self.random.choice([-1.0, 1.0]) * self.random.uniform(2.0, 4.0))
                vx = float(self.random.uniform(-0.3, 0.5))
                vy = float(-math.copysign(self.random.uniform(0.7, 1.8), y))
            elif scenario == 2:  # same direction traffic
                y = float(self.random.uniform(-0.8, 0.8))
                vx = float(self.random.uniform(0.2, 1.8))
                vy = 0.0
            else:  # passes beside the planned route
                y = float(self.random.choice([-1.0, 1.0]) * self.random.uniform(1.7, 3.2))
                vx = float(self.random.uniform(-0.5, 1.0))
                vy = float(self.random.uniform(-0.25, 0.25))
            obstacles.append(
                {
                    "object_id": object_id + 1,
                    "class_name": class_name,
                    "class_id": {"pedestrian": 0, "vehicle": 1, "dynamic": 2}[class_name],
                    "travel_x": travel_x,
                    "y": y,
                    "vx": vx,
                    "vy": vy,
                    "length": length,
                    "width": width,
                }
            )
        return obstacles

    def reset(self):
        self.direction = -1.0 if self.random.rand() < 0.48 else 1.0
        self.remaining = float(self.random.uniform(9.0, 20.0))
        self.speed_mps = float(self.random.uniform(0.0, 0.8))
        self.path_error = float(self.random.uniform(-0.12, 0.12))
        self.heading_error = float(self.random.uniform(-4.0, 4.0))
        self.step_count = 0
        self.collision = False
        self.success = False
        self.obstacles = self._spawn_obstacles()
        self.previous_action[:] = 0.0
        return self._observation()

    def _tracks(self):
        tracks = []
        for item in self.obstacles:
            tracks.append(
                {
                    "object_id": int(item["object_id"]),
                    "class_name": item["class_name"],
                    "class_id": int(item["class_id"]),
                    "x": self.direction * float(item["travel_x"]),
                    "y": float(item["y"]),
                    "vx": self.direction * float(item["vx"]),
                    "vy": float(item["vy"]),
                    "speed_mps": math.hypot(float(item["vx"]), float(item["vy"])),
                    "length": float(item["length"]),
                    "width": float(item["width"]),
                    "yaw": 0.0,
                }
            )
        return tracks

    def _command(self):
        return {
            "reverse": bool(self.direction < 0.0),
            "path_error_m": float(abs(self.path_error)),
            "heading_error_deg": float(self.heading_error),
            "planned_speed_kmh": 7.0 if self.remaining > 3.0 else 3.0,
            "steer": float(np.clip(-0.50 * self.path_error - 0.012 * self.heading_error, -1.0, 1.0)),
        }

    def _observation(self):
        observation, _ = build_policy_observation(
            {"tracks": self._tracks()},
            self._command(),
            self.speed_mps * 3.6,
        )
        return observation

    def expert_action(self):
        risk = analyze_dynamic_risk(
            self._tracks(),
            self.speed_mps,
            reverse=self.direction < 0.0,
        )
        ttc = float(risk["min_ttc_s"])
        if not math.isfinite(ttc) or ttc >= 3.6:
            speed_raw = 1.0
        elif ttc <= 1.15:
            speed_raw = -1.0
        else:
            speed_scale = (ttc - 1.15) / (3.6 - 1.15)
            speed_raw = 2.0 * speed_scale - 1.0
        steer = 0.0
        if risk["risky_tracks"] and math.isfinite(ttc) and ttc < 3.6:
            y = float(risk["risky_tracks"][0]["y"])
            if abs(y) <= 0.10:
                y = -1.0 if int(risk["risky_tracks"][0]["object_id"]) % 2 else 1.0
            steer = -math.copysign(0.92, y)
            if self.direction < 0.0:
                steer *= -1.0
        return np.asarray([speed_raw, steer], dtype=np.float32)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        speed_scale = 0.5 * (float(action[0]) + 1.0)
        steer_residual = float(action[1])
        target_speed = (1.95 if self.remaining > 3.0 else 0.85) * speed_scale
        acceleration = np.clip(2.2 * (target_speed - self.speed_mps), -4.0, 2.2)
        self.speed_mps = max(0.0, self.speed_mps + float(acceleration) * self.dt)
        progress = min(self.remaining, self.speed_mps * self.dt)
        self.remaining -= progress

        lateral_delta = 0.50 * steer_residual * self.speed_mps * self.dt
        path_restore = -0.55 * self.path_error * self.dt
        self.path_error += lateral_delta + path_restore
        self.heading_error += (
            17.0 * steer_residual - 1.8 * self.heading_error
        ) * self.dt
        ego_lateral_delta = lateral_delta
        for obstacle in self.obstacles:
            obstacle["travel_x"] += (float(obstacle["vx"]) - self.speed_mps) * self.dt
            obstacle["y"] += float(obstacle["vy"]) * self.dt - ego_lateral_delta

        tracks = self._tracks()
        risk = analyze_dynamic_risk(
            tracks,
            self.speed_mps,
            reverse=self.direction < 0.0,
            clearance_m=0.0,
            horizon_s=0.0,
        )
        self.collision = bool(
            any(
                -1.0 <= float(item["travel_x"]) <= 4.25
                and abs(float(item["y"])) <= 1.0 + 0.5 * float(item["width"])
                for item in self.obstacles
            )
        )
        self.success = bool(self.remaining <= 0.05 and not self.collision)
        self.step_count += 1
        timed_out = self.step_count >= self.max_steps
        done = bool(self.collision or self.success or timed_out)

        future_risk = analyze_dynamic_risk(
            tracks,
            self.speed_mps,
            reverse=self.direction < 0.0,
        )
        ttc = float(future_risk["min_ttc_s"])
        danger_penalty = 0.0
        if math.isfinite(ttc):
            danger_penalty = max(0.0, 3.0 - ttc) * 0.22
        reward = (
            2.8 * progress
            - 0.10 * abs(self.path_error)
            - 0.018 * abs(self.heading_error)
            - 0.025 * float(np.square(action - self.previous_action).sum())
            - danger_penalty
        )
        if speed_scale < 0.12 and not math.isfinite(ttc):
            reward -= 0.06
        if self.collision:
            reward -= 45.0
        elif self.success:
            reward += 30.0
        elif timed_out:
            reward -= 8.0
        self.previous_action = action.copy()
        info = {
            "collision": self.collision,
            "success": self.success,
            "timed_out": timed_out,
            "remaining_m": float(self.remaining),
            "min_ttc_s": ttc,
            "progress_m": float(progress),
            "current_overlap_count": int(risk["risk_count"]),
        }
        return self._observation(), float(reward), done, info
