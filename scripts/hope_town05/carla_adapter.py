"""CARLA/CVT contracts; this module never emits ``carla.VehicleControl``."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import Polygon

from .config import SystemConfig
from .contracts import EpisodeMemory, KinematicState, ParkingScene, PolicyObservation
from .geometry import PolygonCollisionWorld, goal_metrics, vehicle_polygon
from .observation import ObservationBuilder
from .planner import HOPEPolicyPlanner
from .vehicle import TeslaModel3Spec


def semantic_lidar_120(
    points_ego_xyz: np.ndarray,
    ray_count: int = 120,
    range_m: float = 10.0,
) -> np.ndarray:
    """Bin an already obstacle-filtered ego-frame cloud into normalized rays."""

    points = np.asarray(points_ego_xyz, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError("semantic LiDAR points must be [N,>=2] in ego coordinates")
    result = np.ones(int(ray_count), dtype=np.float32)
    if len(points) == 0:
        return result
    distance = np.linalg.norm(points[:, :2], axis=1)
    valid = np.isfinite(distance) & (distance > 0.02) & (distance <= float(range_m))
    points, distance = points[valid], distance[valid]
    angle = np.mod(np.arctan2(points[:, 1], points[:, 0]), 2.0 * math.pi)
    bins = np.floor(angle / (2.0 * math.pi) * ray_count).astype(np.int64) % ray_count
    np.minimum.at(result, bins, np.clip(distance / float(range_m), 0.0, 1.0))
    return result


STATIC_OBSTACLE_SEMANTIC_TAGS = frozenset(
    (1, 2, 3, 4, 5, 9, 10, 11, 12, 15, 16, 17, 18, 19)
)


def semantic_lidar_obstacles_120(
    points_ego_xyz: np.ndarray,
    semantic_tags: np.ndarray,
    object_ids: Optional[np.ndarray] = None,
    ego_object_id: Optional[int] = None,
    ray_count: int = 120,
    range_m: float = 10.0,
    z_min_m: float = -2.2,
    z_max_m: float = 2.5,
    dynamic_object_ids: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Filter CARLA Semantic LiDAR to the static-obstacle policy contract.

    Road, road-line, sidewalk, ground and terrain tags are excluded.  Dynamic
    actors remain the responsibility of ``DynamicEmergencyValidator``.
    """

    points = np.asarray(points_ego_xyz, dtype=np.float32)
    tags = np.asarray(semantic_tags).reshape(-1)
    if points.ndim != 2 or points.shape[1] < 3 or len(points) != len(tags):
        raise ValueError("semantic points [N,>=3] and tags [N] must align")
    valid = np.isfinite(points[:, :3]).all(axis=1)
    valid &= (points[:, 2] >= float(z_min_m)) & (points[:, 2] <= float(z_max_m))
    valid &= np.isin(tags.astype(np.int64), tuple(STATIC_OBSTACLE_SEMANTIC_TAGS))
    if object_ids is not None:
        ids = np.asarray(object_ids).reshape(-1)
        if len(ids) != len(points):
            raise ValueError("semantic object_ids [N] must align with points")
        if ego_object_id is not None:
            valid &= ids.astype(np.int64) != int(ego_object_id)
        if dynamic_object_ids:
            valid &= ~np.isin(ids.astype(np.int64), tuple(map(int, dynamic_object_ids)))
    return semantic_lidar_120(points[valid], ray_count=ray_count, range_m=range_m)


def optimize_goal_rear_pose(
    slot_polygon_world: Sequence[Sequence[float]],
    goal_yaw_rad: float,
    obstacle_polygons_world: Iterable[Sequence[Sequence[float]]],
    vehicle: TeslaModel3Spec,
    obstacle_margin_m: float = 0.10,
) -> Tuple[float, float, float]:
    """Choose the safest fully-contained goal box, not blindly the centroid."""

    slot = Polygon(slot_polygon_world).buffer(0)
    if slot.is_empty or not slot.is_valid:
        raise ValueError("CVT selected slot polygon is invalid")
    obstacles = tuple(
        Polygon(polygon).buffer(float(obstacle_margin_m))
        for polygon in obstacle_polygons_world
        if len(polygon) >= 3
    )
    yaw = float(goal_yaw_rad)
    axis = np.asarray((math.cos(yaw), math.sin(yaw)), dtype=np.float64)
    center = np.asarray((slot.centroid.x, slot.centroid.y), dtype=np.float64)
    projections = np.asarray(slot.exterior.coords[:-1], dtype=np.float64) @ axis
    slot_min, slot_max = float(projections.min()), float(projections.max())
    available_half = 0.5 * (slot_max - slot_min)
    maximum_shift = max(0.0, available_half - 0.5 * vehicle.length_m)
    offsets = np.linspace(-maximum_shift, maximum_shift, 81) if maximum_shift else np.asarray([0.0])
    best = None
    best_score = -float("inf")
    for offset in offsets:
        candidate_center = center + float(offset) * axis
        rear = (
            float(candidate_center[0] - vehicle.rear_axle_to_center_m * axis[0]),
            float(candidate_center[1] - vehicle.rear_axle_to_center_m * axis[1]),
            yaw,
        )
        footprint = vehicle_polygon(vehicle, rear)
        if not slot.covers(footprint):
            continue
        if any(footprint.intersects(obstacle) for obstacle in obstacles):
            continue
        footprint_projection = np.asarray(
            footprint.exterior.coords[:-1], dtype=np.float64
        ) @ axis
        front_clearance = slot_max - float(footprint_projection.max())
        rear_clearance = float(footprint_projection.min()) - slot_min
        obstacle_clearance = min(
            (footprint.distance(obstacle) for obstacle in obstacles), default=10.0
        )
        score = min(front_clearance, rear_clearance, float(obstacle_clearance))
        score -= 1.0e-4 * abs(float(offset))
        if score > best_score:
            best, best_score = rear, score
    if best is None:
        raise ValueError("selected slot contains no collision-free Tesla goal pose")
    return best


def scene_from_cvt_world(
    scenario_id: str,
    family: str,
    current_rear_state: KinematicState,
    selected_slot_polygon_world: Sequence[Sequence[float]],
    selected_goal_yaw_rad: float,
    static_obstacle_polygons_world: Iterable[Sequence[Sequence[float]]],
    drivable_polygon_world: Sequence[Sequence[float]],
    vehicle: TeslaModel3Spec,
) -> ParkingScene:
    """Translate exact CVT polygons without adding synthetic perception noise."""

    obstacles = tuple(
        tuple(tuple(map(float, point[:2])) for point in polygon)
        for polygon in static_obstacle_polygons_world
    )
    goal_rear = optimize_goal_rear_pose(
        selected_slot_polygon_world,
        selected_goal_yaw_rad,
        obstacles,
        vehicle,
    )
    goal_box = tuple(map(tuple, np.asarray(vehicle_polygon(vehicle, goal_rear).exterior.coords[:-1])))
    return ParkingScene(
        scenario_id=str(scenario_id), family=str(family), start=current_rear_state,
        goal_rear_pose=goal_rear,
        slot_polygon=tuple(tuple(map(float, point[:2])) for point in selected_slot_polygon_world),
        goal_vehicle_box=goal_box,
        obstacle_polygons=obstacles,
        drivable_polygon=tuple(tuple(map(float, point[:2])) for point in drivable_polygon_world),
        metadata={"source": "carla_cvt_semantic_lidar", "noise_injection": False},
    )


class CarlaObservationAdapter:
    def __init__(self, config: SystemConfig, vehicle: TeslaModel3Spec):
        self.config = config
        self.vehicle = vehicle
        self.builder = ObservationBuilder(config, vehicle)

    def build(
        self,
        scene: ParkingScene,
        state: KinematicState,
        memory: EpisodeMemory,
        action_mask: np.ndarray,
        semantic_lidar_points_ego: np.ndarray,
        semantic_tags: Optional[np.ndarray] = None,
        semantic_object_ids: Optional[np.ndarray] = None,
        ego_object_id: Optional[int] = None,
        dynamic_object_ids: Optional[Sequence[int]] = None,
        points_are_prefiltered_obstacles: bool = False,
    ) -> PolicyObservation:
        observation = self.builder.build(scene, state, memory, action_mask)
        if points_are_prefiltered_obstacles:
            lidar = semantic_lidar_120(
                semantic_lidar_points_ego,
                self.config.grid.lidar_rays,
                self.config.grid.lidar_range_m,
            )
        else:
            if semantic_tags is None:
                raise ValueError("raw Semantic LiDAR requires per-point semantic_tags")
            lidar = semantic_lidar_obstacles_120(
                semantic_lidar_points_ego,
                semantic_tags,
                semantic_object_ids,
                ego_object_id,
                self.config.grid.lidar_rays,
                self.config.grid.lidar_range_m,
                dynamic_object_ids=dynamic_object_ids,
            )
        return PolicyObservation(
            bev=observation.bev,
            lidar=lidar,
            target=observation.target,
            action_mask=observation.action_mask,
            vehicle_state=observation.vehicle_state,
        )


class DynamicEmergencyValidator:
    """Dynamic actors stay outside the policy state but veto unsafe execution."""

    def __init__(self, config: SystemConfig, vehicle: TeslaModel3Spec):
        self.config = config
        self.vehicle = vehicle

    def validate_next_chunk(
        self,
        scene: ParkingScene,
        current: KinematicState,
        command,
        dynamics,
        dynamic_actor_polygons_world: Iterable[Sequence[Sequence[float]]],
    ) -> bool:
        augmented = replace(
            scene,
            obstacle_polygons=scene.obstacle_polygons + tuple(
                tuple(tuple(map(float, point[:2])) for point in polygon)
                for polygon in dynamic_actor_polygons_world
            ),
        )
        world = PolygonCollisionWorld(
            augmented, self.vehicle, self.config.shield.obstacle_margin_m
        )
        return world.check_rollout(dynamics.rollout(current, command)).valid


class RecedingHorizonCarlaSession:
    """Maintain actual history separately from each disposable virtual plan."""

    def __init__(self, planner: HOPEPolicyPlanner, config: SystemConfig):
        self.planner = planner
        self.config = config
        self.actual_history_world = []
        self.actual_episode_memory: Optional[EpisodeMemory] = None
        self.actual_scenario_id: Optional[str] = None
        self.last_sensor_frame: Optional[int] = None
        self.deployment_hold_count = 0

    def synchronized_replan(
        self,
        sensor_frame: int,
        scene: ParkingScene,
        synchronized_rear_state: KinematicState,
        semantic_lidar_points_ego: np.ndarray,
        synchronized_actor_pose: Tuple[float, float, float],
        semantic_tags: Optional[np.ndarray] = None,
        semantic_object_ids: Optional[np.ndarray] = None,
        ego_object_id: Optional[int] = None,
        dynamic_object_ids: Optional[Sequence[int]] = None,
        points_are_prefiltered_obstacles: bool = False,
    ) -> Dict[str, object]:
        if self.last_sensor_frame is not None and int(sensor_frame) <= self.last_sensor_frame:
            raise ValueError("CARLA inference requires a newer synchronized sensor frame")
        self.last_sensor_frame = int(sensor_frame)
        self.actual_history_world.append((synchronized_rear_state.x, synchronized_rear_state.y))
        current_scene = replace(scene, start=synchronized_rear_state)
        metrics = goal_metrics(current_scene, synchronized_rear_state, self.planner.environment.vehicle)
        if self.actual_episode_memory is None or self.actual_scenario_id != scene.scenario_id:
            self.actual_scenario_id = scene.scenario_id
            self.actual_episode_memory = EpisodeMemory(
                decision=0,
                max_decisions=self.config.scenario.max_decisions,
                best_goal_coverage=metrics.goal_coverage,
                initial_goal_distance_m=metrics.position_error_m,
                history_world=[(synchronized_rear_state.x, synchronized_rear_state.y)],
            )
        else:
            self.actual_episode_memory.decision += 1
            self.actual_episode_memory.best_goal_coverage = max(
                self.actual_episode_memory.best_goal_coverage,
                metrics.goal_coverage,
            )
            self.actual_episode_memory.history_world.append(
                (synchronized_rear_state.x, synchronized_rear_state.y)
            )
        if points_are_prefiltered_obstacles:
            lidar = semantic_lidar_120(
                semantic_lidar_points_ego,
                self.config.grid.lidar_rays,
                self.config.grid.lidar_range_m,
            )
        else:
            if semantic_tags is None:
                raise ValueError("raw Semantic LiDAR requires per-point semantic_tags")
            lidar = semantic_lidar_obstacles_120(
                semantic_lidar_points_ego,
                semantic_tags,
                semantic_object_ids,
                ego_object_id,
                self.config.grid.lidar_rays,
                self.config.grid.lidar_range_m,
                dynamic_object_ids=dynamic_object_ids,
            )
        result = self.planner.plan(
            current_scene,
            initial_lidar=lidar,
            actual_episode_memory=self.actual_episode_memory.copy(),
        )
        payload = self.planner.follower_payload(
            current_scene,
            result,
            path_origin_pose=synchronized_actor_pose,
        )
        payload["sensor_frame"] = int(sensor_frame)
        payload["execution_contract"] = (
            "send full proven path to HybridPathFollower; execute only 0.5 s; "
            "stop/resynchronize CVT+LiDAR+pose; call synchronized_replan again"
        )
        return payload

    def update_deployment_hold(
        self,
        deployment_conditions_met: bool,
        collision_free: bool,
    ) -> bool:
        if bool(deployment_conditions_met) and bool(collision_free):
            self.deployment_hold_count += 1
        else:
            self.deployment_hold_count = 0
        return self.deployment_hold_count >= self.config.goal.carla_hold_frames
