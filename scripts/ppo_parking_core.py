#!/usr/bin/env python3
"""Paper-grounded constrained-parking RL environment primitives.

This module implements the parts of Tao et al. (arXiv:2601.22545) that are
specified in the paper and keeps them independent of Gymnasium, Stable
Baselines3, PyTorch and CARLA.  The dependency-free core can therefore be
unit-tested in the CARLA Python 3.7 environment and wrapped by the Python 3.11
training process later.

The paper does not publish its training implementation or every network and
curriculum detail.  Reproduction choices are named explicitly in dataclasses
instead of being hidden in the environment.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def wrap_pi(value):
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


def angle_error(a, b):
    return wrap_pi(float(a) - float(b))


@dataclass(frozen=True)
class PrimitiveAction:
    index: int
    steering_delta_deg: float
    speed_mps: float
    label: str

    @property
    def direction(self):
        if self.speed_mps > 0.0:
            return 1
        if self.speed_mps < 0.0:
            return -1
        return 0


# Appendix D, Table 4.  (0, 0) is intentionally absent.
PAPER_ACTIONS = (
    PrimitiveAction(0, -8.0, +0.8, "right_forward"),
    PrimitiveAction(1, 0.0, +0.8, "straight_forward"),
    PrimitiveAction(2, +8.0, +0.8, "left_forward"),
    PrimitiveAction(3, -8.0, -0.8, "right_reverse"),
    PrimitiveAction(4, 0.0, -0.8, "straight_reverse"),
    PrimitiveAction(5, +8.0, -0.8, "left_reverse"),
    PrimitiveAction(6, -8.0, 0.0, "presteer_right"),
    PrimitiveAction(7, +8.0, 0.0, "presteer_left"),
)


@dataclass(frozen=True)
class CurriculumStage:
    index: int
    rollout_distance_m: Optional[float]
    heading_range_deg: Optional[float]
    max_episode_steps: int
    inherit_rollout_heading: bool = False
    use_logged_start: bool = False


# Figure 5 supplies the distance and heading ranges.  The caption says stages
# 1 and 2 inherit the rollout heading; stages 3-7 resample a collision-free
# heading inside the shown range.  Stage 8 uses the logged start pose.
PAPER_CURRICULUM_STAGES = (
    CurriculumStage(1, 1.6, 18.0, 100, inherit_rollout_heading=True),
    CurriculumStage(2, 4.8, 52.0, 200, inherit_rollout_heading=True),
    CurriculumStage(3, 6.4, 57.0, 400),
    CurriculumStage(4, 8.0, 90.0, 400),
    CurriculumStage(5, 8.0, 120.0, 800),
    CurriculumStage(6, 9.6, 120.0, 800),
    CurriculumStage(7, 12.8, 180.0, 800),
    CurriculumStage(8, None, None, 1000, use_logged_start=True),
)


def curriculum_stage(index):
    index = int(index)
    for stage in PAPER_CURRICULUM_STAGES:
        if stage.index == index:
            return stage
    raise ValueError("curriculum stage must be in [1, 8], got {}".format(index))


@dataclass(frozen=True)
class VehicleGeometry:
    wheel_base_m: float = 3.0
    length_m: float = 4.95
    width_m: float = 2.0
    rear_overhang_m: float = 1.025
    max_steer_deg: float = 32.0
    corner_crop_longitudinal_m: float = 0.30
    corner_crop_lateral_m: float = 0.20
    collision_margin_m: float = 0.0

    @property
    def rear_axle_to_center_m(self):
        return 0.5 * float(self.length_m) - float(self.rear_overhang_m)

    @classmethod
    def paper(cls):
        """Appendix B vehicle geometry."""
        return cls()

    @classmethod
    def carla_tesla_model3(cls, collision_margin_m=0.10):
        """Geometry used by this repository's tuned Hybrid A* planner."""
        length = 4.7917795
        rear_axle_to_center = 1.41563697
        rear_overhang = 0.5 * length - rear_axle_to_center
        return cls(
            wheel_base_m=3.004647,
            length_m=length,
            width_m=2.16345,
            rear_overhang_m=rear_overhang,
            max_steer_deg=56.206763,
            corner_crop_longitudinal_m=0.0,
            corner_crop_lateral_m=0.0,
            collision_margin_m=float(collision_margin_m),
        )


@dataclass(frozen=True)
class RewardConfig:
    goal: float = 3.0
    collision: float = -3.0
    out_of_bounds: float = -3.0
    direction_change: float = -0.01
    idle: float = -0.20
    time: float = -0.01


@dataclass(frozen=True)
class ObservationConfig:
    horizon_m: float = 25.0
    max_obstacle_points: int = 1024


@dataclass(frozen=True)
class EnvironmentConfig:
    time_step_s: float = 0.10
    goal_position_tolerance_m: float = 0.20
    goal_heading_tolerance_deg: float = 3.0
    action_chunk_length: int = 4
    out_of_bounds_margin_m: float = 5.0


@dataclass
class ParkingScenario:
    scenario_id: str
    start_rear_pose: Tuple[float, float, float]
    goal_center_pose: Tuple[float, float, float]
    obstacle_points: np.ndarray
    obstacle_polylines: List[List[List[float]]]
    bounds_xy: Tuple[float, float, float, float]
    source_path: Optional[str] = None

    def __post_init__(self):
        points = np.asarray(self.obstacle_points, dtype=np.float32).reshape((-1, 2))
        self.obstacle_points = points


def center_pose_from_rear(state, vehicle):
    x, y, yaw = float(state[0]), float(state[1]), float(state[2])
    offset = float(vehicle.rear_axle_to_center_m)
    return (
        x + offset * math.cos(yaw),
        y + offset * math.sin(yaw),
        wrap_pi(yaw),
    )


def rear_pose_from_center(pose, vehicle):
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    offset = float(vehicle.rear_axle_to_center_m)
    return (
        x - offset * math.cos(yaw),
        y - offset * math.sin(yaw),
        wrap_pi(yaw),
    )


def vehicle_polygon_from_rear(state, vehicle, margin_m=None):
    """Return the paper's cropped eight-vertex footprint in world axes."""
    x, y, yaw = float(state[0]), float(state[1]), float(state[2])
    margin = float(vehicle.collision_margin_m if margin_m is None else margin_m)
    rear = float(vehicle.rear_overhang_m) + margin
    front = float(vehicle.length_m) - float(vehicle.rear_overhang_m) + margin
    half_width = 0.5 * float(vehicle.width_m) + margin
    crop_l = max(0.0, min(float(vehicle.corner_crop_longitudinal_m), rear, front))
    crop_w = max(0.0, min(float(vehicle.corner_crop_lateral_m), half_width))
    local = np.asarray(
        [
            [-rear + crop_l, -half_width],
            [front - crop_l, -half_width],
            [front, -half_width + crop_w],
            [front, half_width - crop_w],
            [front - crop_l, half_width],
            [-rear + crop_l, half_width],
            [-rear, half_width - crop_w],
            [-rear, -half_width + crop_w],
        ],
        dtype=np.float64,
    )
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray([[c, -s], [s, c]], dtype=np.float64)
    return np.matmul(local, rotation.T) + np.asarray([x, y], dtype=np.float64)


def points_in_convex_polygon(points, polygon, tolerance=1e-9):
    points = np.asarray(points, dtype=np.float64).reshape((-1, 2))
    polygon = np.asarray(polygon, dtype=np.float64).reshape((-1, 2))
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    edges = np.roll(polygon, -1, axis=0) - polygon
    rel = points[:, None, :] - polygon[None, :, :]
    cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
    return np.logical_or(
        np.all(cross >= -float(tolerance), axis=1),
        np.all(cross <= float(tolerance), axis=1),
    )


def collision_with_points(state, obstacle_points, vehicle):
    points = np.asarray(obstacle_points, dtype=np.float64).reshape((-1, 2))
    if len(points) == 0:
        return False
    polygon = vehicle_polygon_from_rear(state, vehicle)
    pmin = polygon.min(axis=0)
    pmax = polygon.max(axis=0)
    candidate = points[
        (points[:, 0] >= pmin[0])
        & (points[:, 0] <= pmax[0])
        & (points[:, 1] >= pmin[1])
        & (points[:, 1] <= pmax[1])
    ]
    return bool(np.any(points_in_convex_polygon(candidate, polygon)))


def bicycle_step(state, action_index, vehicle, time_step_s=0.10):
    """Apply one paper primitive using the rear-axle kinematic state."""
    action = PAPER_ACTIONS[int(action_index)]
    x, y, yaw, steering = [float(value) for value in state]
    steering = np.clip(
        steering + math.radians(float(action.steering_delta_deg)),
        -math.radians(float(vehicle.max_steer_deg)),
        math.radians(float(vehicle.max_steer_deg)),
    )
    displacement = float(action.speed_mps) * float(time_step_s)
    next_x = x + displacement * math.cos(yaw)
    next_y = y + displacement * math.sin(yaw)
    next_yaw = wrap_pi(
        yaw
        + displacement
        / max(1e-9, float(vehicle.wheel_base_m))
        * math.tan(float(steering))
    )
    return np.asarray([next_x, next_y, next_yaw, steering], dtype=np.float64)


def ego_centric_xy(points, ego_state):
    points = np.asarray(points, dtype=np.float64).reshape((-1, 2))
    dx = points[:, 0] - float(ego_state[0])
    dy = points[:, 1] - float(ego_state[1])
    c, s = math.cos(float(ego_state[2])), math.sin(float(ego_state[2]))
    return np.column_stack((c * dx + s * dy, -s * dx + c * dy))


def build_observation(state, goal_center_pose, obstacle_points, vehicle, config=None):
    """Build the fixed-shape vector observation used by the attention model.

    The paper publishes the feature topology but not exact tensor dimensions.
    This reproduction uses the normalized kinematic state, a relative target
    feature and a masked fixed-size obstacle-point tensor.
    """
    config = config or ObservationConfig()
    state = np.asarray(state, dtype=np.float64)
    horizon = max(1e-6, float(config.horizon_m))
    relative_obstacles = ego_centric_xy(obstacle_points, state)
    distances = np.hypot(relative_obstacles[:, 0], relative_obstacles[:, 1])
    valid = np.nonzero(distances <= horizon)[0]
    if len(valid):
        valid = valid[np.argsort(distances[valid], kind="stable")]
    valid = valid[: int(config.max_obstacle_points)]
    chosen = relative_obstacles[valid]
    obstacle_tensor = np.zeros((int(config.max_obstacle_points), 2), dtype=np.float32)
    obstacle_mask = np.zeros(int(config.max_obstacle_points), dtype=np.float32)
    if len(chosen):
        obstacle_tensor[: len(chosen)] = (chosen / horizon).astype(np.float32)
        obstacle_mask[: len(chosen)] = 1.0

    goal = np.asarray(goal_center_pose, dtype=np.float64)
    relative_goal_xy = ego_centric_xy(goal[:2].reshape((1, 2)), state)[0]
    relative_goal_yaw = angle_error(float(goal[2]), float(state[2]))
    max_steer = max(1e-9, math.radians(float(vehicle.max_steer_deg)))
    return {
        "ego": np.asarray(
            [0.0, 0.0, 0.0, float(state[3]) / max_steer],
            dtype=np.float32,
        ),
        "target": np.asarray(
            [
                relative_goal_xy[0] / horizon,
                relative_goal_xy[1] / horizon,
                math.sin(relative_goal_yaw),
                math.cos(relative_goal_yaw),
            ],
            dtype=np.float32,
        ),
        "obstacles": obstacle_tensor,
        "obstacle_mask": obstacle_mask,
    }


class ConstrainedParkingCoreEnv(object):
    """Dependency-free closed-loop bicycle environment."""

    def __init__(
        self,
        vehicle=None,
        reward=None,
        observation=None,
        config=None,
    ):
        self.vehicle = vehicle or VehicleGeometry.paper()
        self.reward_config = reward or RewardConfig()
        self.observation_config = observation or ObservationConfig()
        self.config = config or EnvironmentConfig()
        self.scenario = None
        self.state = None
        self.step_count = 0
        self.max_episode_steps = curriculum_stage(8).max_episode_steps
        self.last_motion_direction = 0
        self.done = False
        self.history = []
        self.last_info = {}

    def reset(self, scenario, start_rear_pose=None, max_episode_steps=None):
        self.scenario = scenario
        start = scenario.start_rear_pose if start_rear_pose is None else start_rear_pose
        self.state = np.asarray(
            [float(start[0]), float(start[1]), wrap_pi(start[2]), 0.0],
            dtype=np.float64,
        )
        self.step_count = 0
        self.max_episode_steps = int(
            curriculum_stage(8).max_episode_steps
            if max_episode_steps is None
            else max_episode_steps
        )
        self.last_motion_direction = 0
        self.done = False
        self.history = [(self.state.copy(), 0)]
        self.last_info = {"reset_collision": self.in_collision(self.state)}
        return self.observation(), dict(self.last_info)

    def observation(self):
        if self.scenario is None or self.state is None:
            raise RuntimeError("environment must be reset before observation")
        return build_observation(
            self.state,
            self.scenario.goal_center_pose,
            self.scenario.obstacle_points,
            self.vehicle,
            self.observation_config,
        )

    def in_collision(self, state):
        return collision_with_points(state, self.scenario.obstacle_points, self.vehicle)

    def out_of_bounds(self, state):
        xmin, xmax, ymin, ymax = self.scenario.bounds_xy
        margin = float(self.config.out_of_bounds_margin_m)
        x, y = float(state[0]), float(state[1])
        return bool(
            x < xmin - margin
            or x > xmax + margin
            or y < ymin - margin
            or y > ymax + margin
        )

    def goal_errors(self, state=None):
        state = self.state if state is None else state
        center = center_pose_from_rear(state, self.vehicle)
        goal = self.scenario.goal_center_pose
        return {
            "position_m": float(math.hypot(center[0] - goal[0], center[1] - goal[1])),
            "heading_deg": float(abs(math.degrees(angle_error(center[2], goal[2])))),
        }

    def goal_reached(self, state=None):
        errors = self.goal_errors(state)
        return bool(
            errors["position_m"] <= float(self.config.goal_position_tolerance_m)
            and errors["heading_deg"] <= float(self.config.goal_heading_tolerance_deg)
        )

    def step(self, action_index):
        if self.done:
            raise RuntimeError("cannot step a terminated environment")
        action = PAPER_ACTIONS[int(action_index)]
        previous_direction = int(self.last_motion_direction)
        next_state = bicycle_step(
            self.state,
            action.index,
            self.vehicle,
            self.config.time_step_s,
        )
        self.step_count += 1
        collision = self.in_collision(next_state)
        out_of_bounds = self.out_of_bounds(next_state)
        goal = self.goal_reached(next_state)
        idle = action.direction == 0
        direction_change = bool(
            action.direction != 0
            and previous_direction != 0
            and action.direction != previous_direction
        )
        if action.direction != 0:
            self.last_motion_direction = int(action.direction)

        value = float(self.reward_config.time)
        if goal:
            value += float(self.reward_config.goal)
        if collision:
            value += float(self.reward_config.collision)
        if out_of_bounds:
            value += float(self.reward_config.out_of_bounds)
        if direction_change:
            value += float(self.reward_config.direction_change)
        if idle:
            value += float(self.reward_config.idle)

        truncated = self.step_count >= int(self.max_episode_steps)
        self.done = bool(goal or collision or out_of_bounds or truncated)
        self.state = next_state
        self.history.append((self.state.copy(), int(action.direction)))
        errors = self.goal_errors(next_state)
        self.last_info = {
            "action_index": int(action.index),
            "action_label": action.label,
            "direction": int(action.direction),
            "goal_reached": bool(goal),
            "collision": bool(collision),
            "out_of_bounds": bool(out_of_bounds),
            "direction_change": bool(direction_change),
            "idle": bool(idle),
            "truncated": bool(truncated),
            "step_count": int(self.step_count),
            "goal_position_error_m": errors["position_m"],
            "goal_heading_error_deg": errors["heading_deg"],
        }
        return self.observation(), float(value), bool(self.done), dict(self.last_info)

    def reference_states(self):
        """Return this repository's [rear_x,y,yaw,direction,steer] contract."""
        if not self.history:
            return np.empty((0, 5), dtype=np.float64)
        rows = []
        for state, direction in self.history:
            rows.append(
                [
                    float(state[0]),
                    float(state[1]),
                    float(state[2]),
                    int(direction),
                    float(state[3]),
                ]
            )
        if len(rows) > 1 and rows[0][3] == 0:
            first_motion = next((row[3] for row in rows[1:] if row[3] != 0), 1)
            rows[0][3] = int(first_motion)
        return np.asarray(rows, dtype=np.float64)


class ActionChunkingWrapper(object):
    """Execute a sequence of primitive actions as one PPO macro-action."""

    def __init__(self, env, chunk_length=4):
        self.env = env
        self.chunk_length = int(chunk_length)
        if self.chunk_length <= 0:
            raise ValueError("chunk_length must be positive")

    def step(self, action_chunk):
        actions = np.asarray(action_chunk, dtype=np.int64).reshape((-1,))
        if len(actions) != self.chunk_length:
            raise ValueError(
                "expected {} primitive actions, got {}".format(
                    self.chunk_length,
                    len(actions),
                )
            )
        total_reward = 0.0
        info = {"primitive_steps": []}
        observation = None
        done = False
        for action_index in actions:
            observation, reward, done, primitive_info = self.env.step(int(action_index))
            total_reward += float(reward)
            info["primitive_steps"].append(primitive_info)
            if done:
                break
        info.update(self.env.last_info)
        info["chunk_length_requested"] = int(self.chunk_length)
        info["chunk_length_executed"] = len(info["primitive_steps"])
        return observation, float(total_reward), bool(done), info


def _interpolate_polyline(nodes, spacing_m):
    spacing_m = max(1e-4, float(spacing_m))
    output = []
    for index, node in enumerate(nodes):
        current = np.asarray(node, dtype=np.float64)
        if index == 0:
            output.append(current.tolist())
            continue
        previous = np.asarray(nodes[index - 1], dtype=np.float64)
        distance = float(np.linalg.norm(current - previous))
        count = max(0, int(math.floor(distance / spacing_m)) - 1)
        for ratio in np.linspace(0.0, 1.0, count + 2, dtype=np.float64)[1:]:
            point = previous + ratio * (current - previous)
            if not output or np.linalg.norm(point - np.asarray(output[-1])) > 1e-8:
                output.append(point.tolist())
    return output


def _pose_with_origins(pose, path_origin, nfm_origin):
    return (
        float(pose[0]) + float(path_origin[0]) - float(nfm_origin[0]),
        float(pose[1]) + float(path_origin[1]) - float(nfm_origin[1]),
        wrap_pi(float(pose[2])),
    )


def load_parkbench_scenario(path, vehicle=None, interpolation_m=0.10):
    """Load one official ParkBench JSON without the public utils.py globals.

    The official utility references undefined ``vehicle_x_min``/etc. globals.
    This loader uses the selected vehicle footprint directly when removing
    obstacle points from the target footprint.
    """
    vehicle = vehicle or VehicleGeometry.paper()
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    frame = data["Frames"]["0"]
    request = frame["PlanningRequest"]
    nfm_origin = frame.get("m_nfmOrigin", [0.0, 0.0])
    path_origin = request.get("m_origin", [0.0, 0.0])
    start_raw = request["m_startPosture"]["m_pose"]
    target_area = request.get("m_targetArea") or request.get("m_targetAreas")
    target_posture = target_area["m_targetPosture"]
    target_raw = target_posture.get("m_pose")
    if isinstance(target_raw, list) and target_raw and isinstance(target_raw[0], list):
        target_raw = target_raw[0]
    start = _pose_with_origins(start_raw, path_origin, nfm_origin)
    target_center = _pose_with_origins(target_raw, path_origin, nfm_origin)

    polylines = []
    flat = []
    for obstacle in frame.get("NfmAggregatedPolygonObjects", []):
        nodes = [
            [float(node["m_x"]), float(node["m_y"])]
            for node in obstacle.get("nfmPolygonObjectNodes", [])
        ]
        if len(nodes) < 2:
            continue
        interpolated = _interpolate_polyline(nodes, interpolation_m)
        polylines.append(interpolated)
        flat.extend(interpolated)
    points = np.asarray(flat, dtype=np.float64).reshape((-1, 2))
    goal_rear = rear_pose_from_center(target_center, vehicle)
    goal_polygon = vehicle_polygon_from_rear(goal_rear, vehicle, margin_m=0.0)
    if len(points):
        points = points[~points_in_convex_polygon(points, goal_polygon)]

    bounds_values = [start[:2], target_center[:2]]
    if len(points):
        bounds_values.extend(points.tolist())
    bounds_array = np.asarray(bounds_values, dtype=np.float64)
    bounds = (
        float(bounds_array[:, 0].min()),
        float(bounds_array[:, 0].max()),
        float(bounds_array[:, 1].min()),
        float(bounds_array[:, 1].max()),
    )
    return ParkingScenario(
        scenario_id=os.path.splitext(os.path.basename(path))[0],
        start_rear_pose=start,
        goal_center_pose=target_center,
        obstacle_points=points.astype(np.float32),
        obstacle_polylines=polylines,
        bounds_xy=bounds,
        source_path=os.path.abspath(path),
    )


def load_parkbench_directory(path, vehicle=None, interpolation_m=0.10):
    files = [
        os.path.join(path, name)
        for name in sorted(os.listdir(path))
        if name.lower().endswith(".json")
    ]
    if not files:
        raise ValueError("no ParkBench JSON files found in {}".format(path))
    return [
        load_parkbench_scenario(item, vehicle=vehicle, interpolation_m=interpolation_m)
        for item in files
    ]


class ReverseCurriculumSampler(object):
    """Obstacle-aware reproduction of the paper's target-outward curriculum.

    Exact rollout code and stage timing were not released.  This implementation
    drives forward from the rear-in goal with paper primitives, which guarantees
    that every accepted sampled pose has a known kinematically feasible reverse
    route back to the goal.  Stages 3-7 then apply the paper's collision-free
    heading resampling while preserving the rollout position.
    """

    def __init__(self, vehicle=None, seed=42):
        self.vehicle = vehicle or VehicleGeometry.paper()
        self.rng = np.random.RandomState(int(seed))

    def _rollout_pose(self, scenario, distance_m):
        goal_rear = rear_pose_from_center(scenario.goal_center_pose, self.vehicle)
        state = np.asarray([goal_rear[0], goal_rear[1], goal_rear[2], 0.0], dtype=np.float64)
        target_center = np.asarray(scenario.goal_center_pose[:2], dtype=np.float64)
        best = state.copy()
        max_steps = max(80, int(math.ceil(float(distance_m) / 0.08)) * 8)
        for _ in range(max_steps):
            # Prefer straight motion but periodically build curvature.  Every
            # accepted pose remains collision-free and belongs to one rollout.
            actions = [1, 1, 1, int(self.rng.choice([0, 2]))]
            self.rng.shuffle(actions)
            accepted = None
            for action_index in actions:
                candidate = bicycle_step(state, action_index, self.vehicle, 0.10)
                if not collision_with_points(candidate, scenario.obstacle_points, self.vehicle):
                    accepted = candidate
                    break
            if accepted is None:
                # Pre-steer can escape a locally blocked straight primitive.
                for action_index in (6, 7):
                    candidate = bicycle_step(state, action_index, self.vehicle, 0.10)
                    if not collision_with_points(candidate, scenario.obstacle_points, self.vehicle):
                        accepted = candidate
                        break
            if accepted is None:
                break
            state = accepted
            if np.linalg.norm(np.asarray(center_pose_from_rear(state, self.vehicle)[:2]) - target_center) > np.linalg.norm(
                np.asarray(center_pose_from_rear(best, self.vehicle)[:2]) - target_center
            ):
                best = state.copy()
            if np.linalg.norm(np.asarray(center_pose_from_rear(state, self.vehicle)[:2]) - target_center) >= float(distance_m):
                return state, True
        return best, False

    def sample(self, scenario, stage_index):
        stage = curriculum_stage(stage_index)
        if stage.use_logged_start:
            return tuple(scenario.start_rear_pose), {
                "stage": int(stage.index),
                "source": "logged_start",
                "rollout_reached_distance": True,
            }
        state, reached = self._rollout_pose(scenario, stage.rollout_distance_m)
        if not stage.inherit_rollout_heading:
            goal_yaw = float(scenario.goal_center_pose[2])
            accepted_yaw = None
            for _ in range(128):
                yaw = wrap_pi(
                    goal_yaw
                    + math.radians(
                        self.rng.uniform(
                            -float(stage.heading_range_deg),
                            float(stage.heading_range_deg),
                        )
                    )
                )
                candidate = state.copy()
                candidate[2] = yaw
                candidate[3] = 0.0
                if not collision_with_points(candidate, scenario.obstacle_points, self.vehicle):
                    accepted_yaw = yaw
                    state = candidate
                    break
            if accepted_yaw is None:
                reached = False
        return (float(state[0]), float(state[1]), float(state[2])), {
            "stage": int(stage.index),
            "source": "target_outward_rollout",
            "rollout_distance_m": float(stage.rollout_distance_m),
            "heading_range_deg": float(stage.heading_range_deg),
            "inherit_rollout_heading": bool(stage.inherit_rollout_heading),
            "rollout_reached_distance": bool(reached),
        }


def mask_boundary_points(
    obstacle_mask,
    x_min=-10.0,
    x_max=10.0,
    y_min=-10.0,
    y_max=10.0,
    max_points=4096,
):
    """Convert the live 200x200 CVT/LiDAR mask to contour-like points."""
    mask = np.asarray(obstacle_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("obstacle_mask must be 2-D")
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    interior = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    rows, cols = np.nonzero(mask & ~interior)
    if len(rows) == 0:
        return np.empty((0, 2), dtype=np.float32)
    if len(rows) > int(max_points):
        selected = np.linspace(0, len(rows) - 1, int(max_points)).astype(np.int64)
        rows, cols = rows[selected], cols[selected]
    height, width = mask.shape
    x_resolution = (float(x_max) - float(x_min)) / float(height)
    y_resolution = (float(y_max) - float(y_min)) / float(width)
    x = float(x_max) - (rows.astype(np.float64) + 0.5) * x_resolution
    y = float(y_min) + (cols.astype(np.float64) + 0.5) * y_resolution
    return np.column_stack((x, y)).astype(np.float32)

