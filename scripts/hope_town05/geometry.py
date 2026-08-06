"""Exact polygon geometry, local semantic BEV and idealized 2-D LiDAR."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

from .config import GridConfig, GoalConfig
from .contracts import DynamicsRollout, GoalMetrics, KinematicState, ParkingScene, wrap_pi
from .vehicle import TeslaModel3Spec


def transform_points(points: Sequence[Sequence[float]], pose: Sequence[float]) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    x, y, yaw = map(float, pose)
    cosine, sine = math.cos(yaw), math.sin(yaw)
    result = np.empty_like(points)
    result[:, 0] = x + cosine * points[:, 0] - sine * points[:, 1]
    result[:, 1] = y + sine * points[:, 0] + cosine * points[:, 1]
    return result


def world_to_local(points: Sequence[Sequence[float]], ego_pose: Sequence[float]) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    x, y, yaw = map(float, ego_pose)
    dx, dy = points[:, 0] - x, points[:, 1] - y
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return np.stack((cosine * dx + sine * dy, -sine * dx + cosine * dy), axis=1)


def vehicle_polygon(vehicle: TeslaModel3Spec, pose: Sequence[float]) -> Polygon:
    return Polygon(transform_points(vehicle.local_corners_from_rear_axle, pose))


def goal_metrics(scene: ParkingScene, state: KinematicState, vehicle: TeslaModel3Spec) -> GoalMetrics:
    current = vehicle_polygon(vehicle, state.pose)
    goal = Polygon(scene.goal_vehicle_box)
    slot = Polygon(scene.slot_polygon)
    intersection_goal = current.intersection(goal).area
    union_goal = current.union(goal).area
    goal_coverage = intersection_goal / max(1.0e-9, goal.area)
    iou = intersection_goal / max(1.0e-9, union_goal)
    inside = current.intersection(slot).area / max(1.0e-9, current.area)
    gx, gy, gyaw = scene.goal_rear_pose
    return GoalMetrics(
        goal_coverage=float(np.clip(goal_coverage, 0.0, 1.0)),
        goal_iou=float(np.clip(iou, 0.0, 1.0)),
        slot_inside_ratio=float(np.clip(inside, 0.0, 1.0)),
        position_error_m=math.hypot(state.x - gx, state.y - gy),
        yaw_error_rad=abs(wrap_pi(state.yaw - gyaw)),
    )


def hope_success(metrics: GoalMetrics, speed_mps: float, config: GoalConfig) -> bool:
    return metrics.goal_coverage >= config.hope_coverage_threshold


def deployment_success(metrics: GoalMetrics, speed_mps: float, config: GoalConfig) -> bool:
    return (
        metrics.goal_coverage >= config.hope_coverage_threshold
        and metrics.slot_inside_ratio >= config.slot_inside_threshold
        and abs(speed_mps) <= config.stopped_speed_mps
    )


def strict_success(metrics: GoalMetrics, speed_mps: float, config: GoalConfig) -> bool:
    return (
        metrics.goal_iou >= config.strict_iou_threshold
        and metrics.slot_inside_ratio >= config.slot_inside_threshold
        and abs(speed_mps) <= config.stopped_speed_mps
    )


@dataclass(frozen=True)
class CollisionResult:
    valid: bool
    min_clearance_m: float
    reason: str = ""


class PolygonCollisionWorld:
    """Raster-independent exact validator with buffered obstacle clearance."""

    def __init__(self, scene: ParkingScene, vehicle: TeslaModel3Spec, margin_m: float = 0.10):
        self.scene = scene
        self.vehicle = vehicle
        self.drivable = Polygon(scene.drivable_polygon).buffer(0)
        raw = [Polygon(points).buffer(0) for points in scene.obstacle_polygons]
        self.raw_obstacles = unary_union(raw) if raw else Polygon()
        self.blocked = self.raw_obstacles.buffer(max(0.0, margin_m), join_style=2)
        self._prepared_blocked = prep(self.blocked)
        self._prepared_drivable = prep(self.drivable)

    def check_polygon(self, footprint: Polygon) -> CollisionResult:
        if not self._prepared_drivable.covers(footprint):
            return CollisionResult(False, 0.0, "outbound")
        if not self.blocked.is_empty and self._prepared_blocked.intersects(footprint):
            return CollisionResult(False, 0.0, "collision")
        clearance = footprint.distance(self.raw_obstacles) if not self.raw_obstacles.is_empty else float("inf")
        return CollisionResult(True, float(clearance), "")

    def check_pose(self, pose: Sequence[float]) -> CollisionResult:
        return self.check_polygon(vehicle_polygon(self.vehicle, pose))

    def check_rollout(self, rollout: DynamicsRollout) -> CollisionResult:
        minimum = float("inf")
        previous: Optional[Polygon] = None
        for row in rollout.samples:
            footprint = vehicle_polygon(self.vehicle, row[1:4])
            swept = footprint if previous is None else unary_union((previous, footprint)).convex_hull
            result = self.check_polygon(swept)
            if not result.valid:
                return result
            minimum = min(minimum, result.min_clearance_m)
            previous = footprint
        return CollisionResult(True, float(minimum), "")


class LocalSensorRenderer:
    """Generate the same semantic inputs in procedural training and CARLA."""

    def __init__(self, grid: GridConfig):
        self.grid = grid

    def _pixels(self, points: Sequence[Sequence[float]], ego: Sequence[float], size: int) -> List[Tuple[float, float]]:
        local = world_to_local(points, ego)
        scale = size / self.grid.extent_m
        half = 0.5 * size
        # Image top is vehicle-forward; image right is vehicle-left.
        return [(half + y * scale, half - x * scale) for x, y in local]

    def semantic_bev(
        self,
        scene: ParkingScene,
        state: KinematicState,
        history_world: Iterable[Sequence[float]] = (),
    ) -> np.ndarray:
        size = self.grid.network_size
        image = Image.new("RGB", (size, size), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.polygon(self._pixels(scene.drivable_polygon, state.pose, size), fill=(255, 255, 255))
        for obstacle in scene.obstacle_polygons:
            draw.polygon(self._pixels(obstacle, state.pose, size), fill=(105, 105, 105))
        draw.polygon(self._pixels(scene.slot_polygon, state.pose, size), fill=(0, 210, 70))
        history = list(history_world)
        if len(history) >= 2:
            draw.line(self._pixels(history, state.pose, size), fill=(30, 110, 255), width=2)
        ego_box = vehicle_polygon(TeslaModel3Spec(), state.pose)
        draw.polygon(self._pixels(list(ego_box.exterior.coords)[:-1], state.pose, size), outline=(255, 210, 0))
        value = np.asarray(image, dtype=np.uint8)
        return np.ascontiguousarray(value.transpose(2, 0, 1))

    def occupancy_grid(self, world: PolygonCollisionWorld, state: KinematicState) -> np.ndarray:
        size = self.grid.safety_size
        image = Image.new("L", (size, size), 255)
        draw = ImageDraw.Draw(image)
        draw.polygon(self._pixels(world.scene.drivable_polygon, state.pose, size), fill=0)
        blocked_parts = [world.blocked] if world.blocked.geom_type == "Polygon" else list(world.blocked.geoms)
        for obstacle in blocked_parts:
            if obstacle.is_empty:
                continue
            draw.polygon(
                self._pixels(list(obstacle.exterior.coords)[:-1], state.pose, size),
                fill=255,
            )
        return np.asarray(image, dtype=np.uint8)

    def lidar(self, world: PolygonCollisionWorld, state: KinematicState) -> np.ndarray:
        count, maximum = self.grid.lidar_rays, self.grid.lidar_range_m
        origin = Point(state.x, state.y)
        boundary = world.drivable.boundary
        values = np.ones(count, dtype=np.float32)
        for index in range(count):
            angle = state.yaw + 2.0 * math.pi * index / count
            end = (state.x + maximum * math.cos(angle), state.y + maximum * math.sin(angle))
            ray = LineString(((state.x, state.y), end))
            hits = []
            if not world.raw_obstacles.is_empty:
                obstacle_hit = ray.intersection(world.raw_obstacles.boundary)
                if not obstacle_hit.is_empty:
                    hits.append(origin.distance(obstacle_hit))
            boundary_hit = ray.intersection(boundary)
            if not boundary_hit.is_empty:
                hits.append(origin.distance(boundary_hit))
            if hits:
                values[index] = float(np.clip(min(hits) / maximum, 0.0, 1.0))
        return values


class RasterBroadPhase:
    """200x200 occupancy precheck; exact polygons remain authoritative."""

    def __init__(
        self,
        renderer: LocalSensorRenderer,
        world: PolygonCollisionWorld,
        origin: KinematicState,
    ):
        self.renderer = renderer
        self.origin = origin
        self.occupancy = renderer.occupancy_grid(world, origin) > 0
        vehicle = world.vehicle
        xs = np.arange(
            -vehicle.rear_overhang_m,
            vehicle.front_from_rear_axle_m + renderer.grid.resolution_m,
            renderer.grid.resolution_m,
        )
        ys = np.arange(
            -0.5 * vehicle.width_m,
            0.5 * vehicle.width_m + renderer.grid.resolution_m,
            renderer.grid.resolution_m,
        )
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        self.vehicle_samples = np.column_stack((xx.ravel(), yy.ravel()))

    def possibly_colliding(self, rollout: DynamicsRollout) -> bool:
        size = self.renderer.grid.safety_size
        scale = size / self.renderer.grid.extent_m
        half = 0.5 * size
        samples = np.asarray(rollout.samples[:, 1:4], dtype=np.float64)
        origin_x, origin_y, origin_yaw = self.origin.pose
        dx, dy = samples[:, 0] - origin_x, samples[:, 1] - origin_y
        origin_cosine, origin_sine = math.cos(origin_yaw), math.sin(origin_yaw)
        center_x = origin_cosine * dx + origin_sine * dy
        center_y = -origin_sine * dx + origin_cosine * dy
        relative_yaw = samples[:, 2] - origin_yaw
        cosine, sine = np.cos(relative_yaw)[:, None], np.sin(relative_yaw)[:, None]
        vehicle_x = self.vehicle_samples[:, 0][None, :]
        vehicle_y = self.vehicle_samples[:, 1][None, :]
        local_x = center_x[:, None] + cosine * vehicle_x - sine * vehicle_y
        local_y = center_y[:, None] + sine * vehicle_x + cosine * vehicle_y
        columns = np.rint(half + local_y * scale).astype(np.int32)
        rows = np.rint(half - local_x * scale).astype(np.int32)
        inside = (rows >= 0) & (rows < size) & (columns >= 0) & (columns < size)
        if not inside.all():
            return True
        return bool(self.occupancy[rows, columns].any())
