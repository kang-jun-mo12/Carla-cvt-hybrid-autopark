#!/usr/bin/env python3
"""Paper-faithful Hamilton-Jacobi based bidirectional A* (HJBA*).

This module implements the two layers described in Chi et al., "Fast Path
Planning for Autonomous Vehicle Parking with Safety-Guarantee using
Hamilton-Jacobi Reachability":

* an offline, goal-relative Hamilton-Jacobi level-set solve for the Dubins
  car backward reachable tube (BRT);
* a convex rectangular vehicle/obstacle signed-distance safe-set test;
* uniform connected-state sampling from the safe reachable set ``G ∩ C``;
* parallel bidirectional A* branches that both search toward each connected
  state and use collision-free Reeds-Shepp analytic expansions.

The HJI solve is dependency-free NumPy so it can run in CARLA's Python 3.7
control environment.  The signed distance between the rectangular vehicle
and each occupied raster cell is the exact solution of the corresponding
two-polytope minimum-distance QP, evaluated with a rectangle-specific closed
form instead of a generic QP package.

CARLA perception is not a fixed parking map, so only the dynamics-dependent
BRT is cached offline.  The obstacle-dependent safe-set intersection is
recomputed from the current BEV before each online search.
"""

from __future__ import annotations

import concurrent.futures
import heapq
import math
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import reeds_shepp_path as rs
from hybrid_astar_8ch_bev import (
    BEV_RESOLUTION,
    BEV_SIZE,
    BEV_X_MAX,
    BEV_X_MIN,
    BEV_Y_MAX,
    BEV_Y_MIN,
    CollisionChecker,
    HybridAStarPlanner,
    PlanResult,
    PlannerConfig,
    VehicleConfig,
    wrap_pi,
)


PLANNER_HJBA_STAR = "hjba_star"


def _empty_states():
    return np.empty((0, 5), dtype=np.float64)


def _angle_array(values):
    values = np.asarray(values, dtype=np.float64)
    return (values + math.pi) % (2.0 * math.pi) - math.pi


def _path_length(states):
    states = np.asarray(states, dtype=np.float64)
    if len(states) < 2:
        return 0.0
    return float(np.hypot(np.diff(states[:, 0]), np.diff(states[:, 1])).sum())


def _diagonal_distance(x0, y0, x1, y1):
    """Consistent 8-neighbour diagonal distance used by the paper."""
    dx = abs(float(x0) - float(x1))
    dy = abs(float(y0) - float(y1))
    low = min(dx, dy)
    high = max(dx, dy)
    return high + (math.sqrt(2.0) - 1.0) * low


@dataclass(frozen=True)
class HJReachabilityConfig:
    xy_min: float = -10.0
    xy_max: float = 10.0
    xy_resolution: float = 0.50
    yaw_resolution_deg: float = 5.0
    horizon_s: float = 8.0
    speed_mps: float = -1.0
    goal_xy_half_width_m: float = 0.30
    goal_yaw_half_width_deg: float = 5.0
    cfl_number: float = 0.72


class HamiltonJacobiReachability:
    """3-D Dubins-car BRT from a first-order HJI level-set solve.

    The terminal value is a signed implicit target set around the canonical
    goal ``(0, 0, 0)``.  We integrate the HJI variational inequality backward
    with a monotone semi-Lagrangian numerical Hamiltonian.  The returned
    tube is goal-relative and can therefore be reused for every parking spot.
    """

    def __init__(self, vehicle: VehicleConfig, config: Optional[HJReachabilityConfig] = None):
        self.vehicle = vehicle
        self.config = config or HJReachabilityConfig()
        cfg = self.config
        self.xs = np.arange(
            float(cfg.xy_min),
            float(cfg.xy_max) + 0.5 * float(cfg.xy_resolution),
            float(cfg.xy_resolution),
            dtype=np.float64,
        )
        self.ys = self.xs.copy()
        yaw_resolution = math.radians(float(cfg.yaw_resolution_deg))
        yaw_count = max(4, int(round(2.0 * math.pi / yaw_resolution)))
        self.yaw_resolution = 2.0 * math.pi / float(yaw_count)
        self.yaws = -math.pi + np.arange(yaw_count, dtype=np.float64) * self.yaw_resolution
        self.value = None
        self.dt = 0.0
        self.steps = 0
        self.elapsed_s = 0.0

    @staticmethod
    def _minus_plus(value, axis, spacing, periodic=False):
        if periodic:
            minus = (value - np.roll(value, 1, axis=axis)) / float(spacing)
            plus = (np.roll(value, -1, axis=axis) - value) / float(spacing)
            return minus, plus
        before = np.concatenate(
            (np.take(value, [0], axis=axis), np.take(value, range(value.shape[axis] - 1), axis=axis)),
            axis=axis,
        )
        after = np.concatenate(
            (np.take(value, range(1, value.shape[axis]), axis=axis), np.take(value, [-1], axis=axis)),
            axis=axis,
        )
        return (value - before) / float(spacing), (after - value) / float(spacing)

    def solve(self):
        if self.value is not None:
            return self
        started = time.perf_counter()
        cfg = self.config
        x = self.xs[:, None, None]
        y = self.ys[None, :, None]
        yaw = self.yaws[None, None, :]
        turning_radius = max(1e-6, float(self.vehicle.min_turning_radius))
        target = np.maximum.reduce(
            [
                np.broadcast_to(
                    np.abs(x) - float(cfg.goal_xy_half_width_m),
                    (len(self.xs), len(self.ys), len(self.yaws)),
                ),
                np.broadcast_to(
                    np.abs(y) - float(cfg.goal_xy_half_width_m),
                    (len(self.xs), len(self.ys), len(self.yaws)),
                ),
                np.broadcast_to(
                    turning_radius
                    * (
                        np.abs(_angle_array(yaw))
                        - math.radians(float(cfg.goal_yaw_half_width_deg))
                    ),
                    (len(self.xs), len(self.ys), len(self.yaws)),
                ),
            ]
        ).astype(np.float32)
        value = target.copy()

        speed = float(cfg.speed_mps)
        omega_max = abs(speed) * float(self.vehicle.max_curvature)
        dx = float(cfg.xy_resolution)
        dy = float(cfg.xy_resolution)
        dtheta = float(self.yaw_resolution)
        spectral_bound = (
            abs(speed) / dx
            + abs(speed) / dy
            + omega_max / dtheta
        )
        stable_dt = float(cfg.cfl_number) / max(1e-9, spectral_bound)
        self.steps = max(1, int(math.ceil(float(cfg.horizon_s) / stable_dt)))
        self.dt = float(cfg.horizon_s) / float(self.steps)

        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        next_x = x + self.dt * speed * cos_yaw
        next_y = y + self.dt * speed * sin_yaw

        def transition(omega):
            x_index = (next_x - float(cfg.xy_min)) / dx
            y_index = (next_y - float(cfg.xy_min)) / dy
            theta_next = (yaw + self.dt * float(omega) + math.pi) % (2.0 * math.pi)
            theta_index = theta_next / dtheta

            ix0_raw = np.floor(x_index).astype(np.int32)
            iy0_raw = np.floor(y_index).astype(np.int32)
            it0 = np.floor(theta_index).astype(np.int32) % len(self.yaws)
            fx = (x_index - ix0_raw).astype(np.float32)
            fy = (y_index - iy0_raw).astype(np.float32)
            ft = (theta_index - np.floor(theta_index)).astype(np.float32)
            valid_x = (ix0_raw >= 0) & (ix0_raw < len(self.xs) - 1)
            valid_y = (iy0_raw >= 0) & (iy0_raw < len(self.ys) - 1)
            ix0 = np.clip(ix0_raw, 0, len(self.xs) - 2)
            iy0 = np.clip(iy0_raw, 0, len(self.ys) - 2)
            return (
                ix0,
                ix0 + 1,
                iy0,
                iy0 + 1,
                it0,
                (it0 + 1) % len(self.yaws),
                fx,
                fy,
                ft,
                valid_x & valid_y,
            )

        controls = [transition(-omega_max), transition(0.0), transition(omega_max)]

        def interpolate(source, data):
            ix0, ix1, iy0, iy1, it0, it1, fx, fy, ft, valid = data
            wx0 = np.float32(1.0) - fx
            wy0 = np.float32(1.0) - fy
            wt0 = np.float32(1.0) - ft
            low_theta = (
                source[ix0, iy0, it0] * wx0 * wy0
                + source[ix1, iy0, it0] * fx * wy0
                + source[ix0, iy1, it0] * wx0 * fy
                + source[ix1, iy1, it0] * fx * fy
            )
            high_theta = (
                source[ix0, iy0, it1] * wx0 * wy0
                + source[ix1, iy0, it1] * fx * wy0
                + source[ix0, iy1, it1] * wx0 * fy
                + source[ix1, iy1, it1] * fx * fy
            )
            sampled = low_theta * wt0 + high_theta * ft
            return np.where(valid, sampled, np.float32(1e3)).astype(np.float32)

        for _ in range(self.steps):
            controlled = [interpolate(value, data) for data in controls]
            # Dynamic-programming form of the HJI variational inequality:
            # min over admissible angular-rate controls and over arrival time.
            value = np.minimum.reduce([value] + controlled).astype(np.float32, copy=False)

        self.value = value
        self.elapsed_s = time.perf_counter() - started
        return self

    @property
    def reachable_mask(self):
        if self.value is None:
            self.solve()
        return np.asarray(self.value <= 0.0, dtype=bool)

    def nearest_index(self, x, y, yaw):
        ix = int(round((float(x) - float(self.config.xy_min)) / float(self.config.xy_resolution)))
        iy = int(round((float(y) - float(self.config.xy_min)) / float(self.config.xy_resolution)))
        itheta = int(round((wrap_pi(float(yaw)) + math.pi) / self.yaw_resolution)) % len(self.yaws)
        ix = max(0, min(len(self.xs) - 1, ix))
        iy = max(0, min(len(self.ys) - 1, iy))
        return ix, iy, itheta

    def contains(self, x, y, yaw):
        index = self.nearest_index(x, y, yaw)
        return bool(self.reachable_mask[index])


def rectangle_raster_signed_distance_qp(collision: CollisionChecker, pose: Sequence[float]) -> float:
    """Exact rectangular-polytope distance against occupied raster cells.

    For disjoint convex rectangles the minimum of vertex-to-opposite-polytope
    distances equals the optimum of ``min ||p-q||`` subject to each point's
    half-space constraints.  For overlap, the separating-axis penetration is
    returned with a non-positive sign.  The raster obstacle is a union of its
    0.1 m convex cell polytopes, so the global result is the minimum over cells.
    """
    x, y, yaw = float(pose[0]), float(pose[1]), wrap_pi(float(pose[2]))
    vehicle = collision.vehicle
    c = math.cos(yaw)
    s = math.sin(yaw)
    center_x, center_y, _ = vehicle.rear_to_center(x, y, yaw)
    half_l = 0.5 * float(vehicle.length) + float(vehicle.safety_margin)
    half_w = 0.5 * float(vehicle.width) + float(vehicle.safety_margin)
    cell_half = 0.5 * float(BEV_RESOLUTION)

    obstacle_x = np.asarray(collision.obstacle_x, dtype=np.float64)
    obstacle_y = np.asarray(collision.obstacle_y, dtype=np.float64)
    if len(obstacle_x) == 0:
        return 1e3
    radius = math.hypot(half_l, half_w) + math.sqrt(2.0) * cell_half + 2.0
    dx_all = obstacle_x - center_x
    dy_all = obstacle_y - center_y
    near = dx_all * dx_all + dy_all * dy_all <= radius * radius
    if not np.any(near):
        nearest = float(np.hypot(dx_all, dy_all).min(initial=1e3))
        return nearest - math.hypot(half_l, half_w) - math.sqrt(2.0) * cell_half

    ox = obstacle_x[near]
    oy = obstacle_y[near]
    dx = ox - center_x
    dy = oy - center_y
    local_x = c * dx + s * dy
    local_y = -s * dx + c * dy

    cell_projection_u = cell_half * (abs(c) + abs(s))
    cell_projection_v = cell_half * (abs(s) + abs(c))
    gaps = np.stack(
        (
            np.abs(local_x) - half_l - cell_projection_u,
            np.abs(local_y) - half_w - cell_projection_v,
            np.abs(dx) - (half_l * abs(c) + half_w * abs(s)) - cell_half,
            np.abs(dy) - (half_l * abs(s) + half_w * abs(c)) - cell_half,
        ),
        axis=1,
    )
    overlap = np.all(gaps <= 0.0, axis=1)
    if np.any(overlap):
        # Largest separating-axis gap is the signed distance to contact.
        return float(np.max(gaps[overlap], axis=1).max(initial=-1e3))

    # Vehicle vertices to each axis-aligned obstacle cell.
    local_vertices = np.asarray(
        [
            [half_l, half_w],
            [half_l, -half_w],
            [-half_l, half_w],
            [-half_l, -half_w],
        ],
        dtype=np.float64,
    )
    vx = center_x + c * local_vertices[:, 0] - s * local_vertices[:, 1]
    vy = center_y + s * local_vertices[:, 0] + c * local_vertices[:, 1]
    best = float("inf")
    for vertex_x, vertex_y in zip(vx, vy):
        ddx = np.maximum(np.abs(float(vertex_x) - ox) - cell_half, 0.0)
        ddy = np.maximum(np.abs(float(vertex_y) - oy) - cell_half, 0.0)
        best = min(best, float(np.hypot(ddx, ddy).min(initial=float("inf"))))

    # Obstacle-cell vertices to the oriented vehicle rectangle.
    for sx in (-cell_half, cell_half):
        for sy in (-cell_half, cell_half):
            qx = ox + sx - center_x
            qy = oy + sy - center_y
            q_local_x = c * qx + s * qy
            q_local_y = -s * qx + c * qy
            ddx = np.maximum(np.abs(q_local_x) - half_l, 0.0)
            ddy = np.maximum(np.abs(q_local_y) - half_w, 0.0)
            best = min(best, float(np.hypot(ddx, ddy).min(initial=float("inf"))))
    return float(best)


@dataclass
class _BANode:
    x: float
    y: float
    yaw: float
    direction: int
    steer: float
    cost: float
    parent: Optional[int]
    segment: np.ndarray


class _BAFrontier:
    """One side of Algorithm 1's search toward a connected state."""

    def __init__(
        self,
        planner,
        root,
        target,
        search_kind,
        root_direction,
        deadline,
        max_expansions,
    ):
        self.planner = planner
        self.root = tuple(map(float, root[:3]))
        self.target = tuple(map(float, target[:3]))
        self.search_kind = str(search_kind)
        self.deadline = float(deadline)
        self.max_expansions = max(1, int(max_expansions))
        self.xy_resolution = 0.50 if self.search_kind == "forward" else 0.30
        self.yaw_resolution = math.radians(5.0)
        self.yaw_bins = int(round(2.0 * math.pi / self.yaw_resolution))
        root_state = np.asarray(
            [[self.root[0], self.root[1], self.root[2], int(root_direction), 0.0]],
            dtype=np.float64,
        )
        self.nodes = [
            _BANode(
                self.root[0],
                self.root[1],
                wrap_pi(self.root[2]),
                1 if int(root_direction) >= 0 else -1,
                0.0,
                0.0,
                None,
                root_state,
            )
        ]
        self.best_cost = {self._key(self.nodes[0]): 0.0}
        self.heap = [(self._heuristic(self.nodes[0]), 0, 0)]
        self.counter = 0
        self.expansions = 0
        self.analytic_expansions = 0
        self.solved = None

    def _key(self, node):
        return (
            int(round((float(node.x) - BEV_X_MIN) / self.xy_resolution)),
            int(round((float(node.y) - BEV_Y_MIN) / self.xy_resolution)),
            int(round((wrap_pi(float(node.yaw)) + math.pi) / self.yaw_resolution))
            % self.yaw_bins,
        )

    def _heuristic(self, node):
        return _diagonal_distance(node.x, node.y, self.target[0], self.target[1])

    def _simulate(self, node, direction, steer):
        primitive_length = self.xy_resolution
        integration_step = min(0.10, float(self.planner.config.integration_step))
        steps = max(1, int(math.ceil(primitive_length / integration_step)))
        ds = primitive_length / float(steps)
        x, y, yaw = float(node.x), float(node.y), float(node.yaw)
        rows = []
        curvature = math.tan(float(steer)) / float(self.planner.vehicle.wheel_base)
        for _ in range(steps):
            signed = float(direction) * ds
            if abs(curvature) < 1e-10:
                x += signed * math.cos(yaw)
                y += signed * math.sin(yaw)
            else:
                next_yaw = wrap_pi(yaw + signed * curvature)
                x += (math.sin(next_yaw) - math.sin(yaw)) / curvature
                y += (math.cos(yaw) - math.cos(next_yaw)) / curvature
                yaw = next_yaw
            rows.append((x, y, yaw, int(direction), float(steer)))
        segment = np.asarray(rows, dtype=np.float64)
        clear, _ = self.planner.collision.check_poses(
            segment[:, 0], segment[:, 1], segment[:, 2]
        )
        if not clear:
            return None
        return _BANode(
            float(segment[-1, 0]),
            float(segment[-1, 1]),
            float(segment[-1, 2]),
            int(direction),
            float(steer),
            float(node.cost + primitive_length),
            None,
            segment,
        )

    def _reconstruct(self, node_id, analytic):
        chunks = []
        current = int(node_id)
        while current is not None:
            node = self.nodes[current]
            chunks.append(np.asarray(node.segment, dtype=np.float64))
            current = node.parent
        chunks.reverse()
        path = np.concatenate(chunks, axis=0)
        if analytic is not None and len(analytic):
            path = np.concatenate((path, np.asarray(analytic, dtype=np.float64)[1:]), axis=0)
        if len(path) <= 1:
            return path
        keep = np.ones(len(path), dtype=bool)
        delta = np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))
        keep[1:] = (delta > 1e-7) | (np.abs(np.diff(path[:, 2])) > 1e-8)
        return path[keep]

    def _controls(self, node):
        maximum = float(self.planner.vehicle.max_steer)
        steering = np.linspace(-maximum, maximum, 7, dtype=np.float64)
        if self.search_kind == "backward":
            return [(direction, float(steer)) for direction in (1, -1) for steer in steering]
        forward = [(1, float(steer)) for steer in steering]
        valid_forward = []
        for direction, steer in forward:
            child = self._simulate(node, direction, steer)
            if child is not None:
                valid_forward.append(child)
        if valid_forward:
            return valid_forward
        # Algorithm 2: backward maximum-turning primitives are considered
        # only when every forward primitive is blocked.
        fallback = []
        for steer in (-maximum, maximum):
            child = self._simulate(node, -1, steer)
            if child is not None:
                fallback.append(child)
        return fallback

    def step(self):
        if self.solved is not None or not self.heap:
            return self.solved
        if time.perf_counter() >= self.deadline or self.expansions >= self.max_expansions:
            return None
        while self.heap:
            _, _, node_id = heapq.heappop(self.heap)
            node = self.nodes[node_id]
            if node.cost <= self.best_cost.get(self._key(node), float("inf")) + 1e-8:
                break
        else:
            return None
        self.expansions += 1
        self.analytic_expansions += 1
        analytic, _ = self.planner._paper_rs_connection(
            (node.x, node.y, node.yaw), self.target
        )
        if analytic is not None:
            self.solved = self._reconstruct(node_id, analytic)
            return self.solved

        controls = self._controls(node)
        if self.search_kind == "backward":
            children = []
            for direction, steer in controls:
                child = self._simulate(node, direction, steer)
                if child is not None:
                    children.append(child)
        else:
            children = controls
        for child in children:
            key = self._key(child)
            if child.cost + 1e-8 >= self.best_cost.get(key, float("inf")):
                continue
            child.parent = int(node_id)
            self.best_cost[key] = float(child.cost)
            self.nodes.append(child)
            child_id = len(self.nodes) - 1
            self.counter += 1
            priority = float(child.cost + self._heuristic(child))
            heapq.heappush(self.heap, (priority, self.counter, child_id))
        return None


class HJBAStarPlanner(HybridAStarPlanner):
    """Original-structure HJBA* adapted only at the CARLA I/O boundary."""

    _tube_cache = {}
    _tube_lock = threading.Lock()

    def __init__(
        self,
        vehicle: VehicleConfig,
        config: PlannerConfig,
        obstacle_mask: np.ndarray,
        guide_states=None,
        guide_weight=0.0,
        guide_free_radius_m=0.75,
        terminal_obstacle_mask=None,
    ):
        super().__init__(
            vehicle,
            config,
            obstacle_mask,
            guide_states=guide_states,
            guide_weight=guide_weight,
            guide_free_radius_m=guide_free_radius_m,
            terminal_obstacle_mask=terminal_obstacle_mask,
        )
        key = (
            round(float(vehicle.wheel_base), 5),
            round(float(vehicle.max_curvature), 5),
            round(float(vehicle.length), 4),
            round(float(vehicle.width), 4),
        )
        with self._tube_lock:
            tube = self._tube_cache.get(key)
            if tube is None:
                tube = HamiltonJacobiReachability(vehicle).solve()
                self._tube_cache[key] = tube
        self.hj_tube = tube

    @staticmethod
    def _world_to_goal_local(pose, goal):
        dx = float(pose[0]) - float(goal[0])
        dy = float(pose[1]) - float(goal[1])
        c = math.cos(float(goal[2]))
        s = math.sin(float(goal[2]))
        return (
            c * dx + s * dy,
            -s * dx + c * dy,
            wrap_pi(float(pose[2]) - float(goal[2])),
        )

    @staticmethod
    def _goal_local_to_world(local, goal):
        c = math.cos(float(goal[2]))
        s = math.sin(float(goal[2]))
        return (
            float(goal[0]) + c * float(local[0]) - s * float(local[1]),
            float(goal[1]) + s * float(local[0]) + c * float(local[1]),
            wrap_pi(float(goal[2]) + float(local[2])),
        )

    def _paper_rs_connection(self, start, goal):
        paths = rs.calc_paths(
            tuple(map(float, start[:3])),
            tuple(map(float, goal[:3])),
            float(self.vehicle.max_curvature),
            step_size=min(0.10, float(self.config.integration_step)),
            max_length_m=50.0,
            max_steer=float(self.vehicle.max_steer),
        )
        paths.sort(key=lambda item: float(item.total_length))
        for path in paths:
            if len(path.x) < 2:
                continue
            clear, clearance = self.collision.check_poses(path.x, path.y, path.yaw)
            if not clear:
                continue
            states = np.column_stack(
                (
                    np.asarray(path.x, dtype=np.float64),
                    np.asarray(path.y, dtype=np.float64),
                    np.asarray(path.yaw, dtype=np.float64),
                    np.asarray(path.directions, dtype=np.float64),
                    np.asarray(path.steers, dtype=np.float64),
                )
            )
            return states, float(clearance)
        return None, -float("inf")

    def _sample_connected_states(self, start, goal, count=20):
        tube = self.hj_tube
        reachable_indices = np.argwhere(tube.reachable_mask)
        if len(reachable_indices) == 0:
            return [], {
                "safe_pool_tested": 0,
                "safe_pool_accepted": 0,
                "qp_checks": 0,
            }

        local_start = self._world_to_goal_local(start, goal)
        side = 1.0 if float(local_start[1]) >= 0.0 else -1.0
        local_x = tube.xs[reachable_indices[:, 0]]
        local_y = tube.ys[reachable_indices[:, 1]]
        distance = np.hypot(local_x, local_y)
        min_distance = max(1.25, 0.30 * float(self.vehicle.length))
        max_distance = min(
            math.hypot(BEV_X_MAX - BEV_X_MIN, BEV_Y_MAX - BEV_Y_MIN),
            abs(float(tube.config.speed_mps)) * float(tube.config.horizon_s) + 0.75,
        )
        base = (distance >= min_distance) & (distance <= max_distance)
        # Eq. (7)'s x>=xg,y>=yg quadrant is applied in the goal frame; the
        # lateral axis is reflected toward the actual request side so the same
        # canonical offline tube supports left and right parking stalls.
        strict = base & (local_x >= 0.0) & (side * local_y >= 0.0)
        eligible = reachable_indices[strict]
        quadrant_fallback = False
        if len(eligible) < int(count):
            eligible = reachable_indices[base & (local_x >= 0.0)]
            quadrant_fallback = True
        if len(eligible) < int(count):
            eligible = reachable_indices[base]
            quadrant_fallback = True

        obstacle_signature = int(np.count_nonzero(self.collision.obstacle))
        seed = (
            int(round((float(start[0]) + 10.0) * 100.0)) * 73856093
            ^ int(round((float(start[1]) + 10.0) * 100.0)) * 19349663
            ^ int(round((float(goal[0]) + 10.0) * 100.0)) * 83492791
            ^ int(round((wrap_pi(float(goal[2])) + math.pi) * 1000.0))
            ^ obstacle_signature
        ) & 0xFFFFFFFF
        rng = np.random.RandomState(seed)
        order = rng.permutation(len(eligible))
        connected = []
        tested = 0
        qp_checks = 0
        qp_min_distance = float("inf")
        max_tested = min(len(order), max(2000, int(count) * 300))
        for order_index in order[:max_tested]:
            index = eligible[int(order_index)]
            local = (
                float(tube.xs[int(index[0])]),
                float(tube.ys[int(index[1])]),
                float(tube.yaws[int(index[2])]),
            )
            world = self._goal_local_to_world(local, goal)
            tested += 1
            broad_ok, _ = self.collision.pose_ok(world)
            if not broad_ok:
                continue
            signed_distance = rectangle_raster_signed_distance_qp(self.collision, world)
            qp_checks += 1
            if signed_distance <= 0.0:
                continue
            qp_min_distance = min(qp_min_distance, float(signed_distance))
            if any(
                math.hypot(world[0] - old[0], world[1] - old[1]) < 0.35
                and abs(wrap_pi(world[2] - old[2])) < math.radians(5.0)
                for old in connected
            ):
                continue
            connected.append(world)
            if len(connected) >= int(count):
                break
        return connected, {
            "safe_pool_tested": int(tested),
            "safe_pool_accepted": int(len(connected)),
            "qp_checks": int(qp_checks),
            "qp_min_signed_distance_m": (
                None if not math.isfinite(qp_min_distance) else float(qp_min_distance)
            ),
            "quadrant_fallback": bool(quadrant_fallback),
            "sampling_seed": int(seed),
        }

    @staticmethod
    def _reverse_dynamic_path(goal_to_connected):
        states = np.asarray(goal_to_connected, dtype=np.float64)[::-1].copy()
        states[:, 3] *= -1.0
        return states

    def _solve_connected_state(self, start, goal, connected, start_direction, deadline, branch_limit):
        forward = _BAFrontier(
            self,
            start,
            connected,
            "forward",
            start_direction,
            deadline,
            branch_limit,
        )
        backward = _BAFrontier(
            self,
            goal,
            connected,
            "backward",
            -1,
            deadline,
            branch_limit,
        )
        while time.perf_counter() < deadline:
            if forward.solved is None:
                forward.step()
            if backward.solved is None:
                backward.step()
            if forward.solved is not None and backward.solved is not None:
                break
            if (
                (forward.solved is None and not forward.heap)
                or (backward.solved is None and not backward.heap)
                or forward.expansions >= forward.max_expansions
                or backward.expansions >= backward.max_expansions
            ):
                break
        if forward.solved is None or backward.solved is None:
            return None, {
                "forward_expansions": int(forward.expansions),
                "backward_expansions": int(backward.expansions),
                "analytic_expansions": int(
                    forward.analytic_expansions + backward.analytic_expansions
                ),
            }
        tail = self._reverse_dynamic_path(backward.solved)
        combined = np.concatenate((forward.solved, tail[1:]), axis=0)
        clear, clearance = self.collision.check_poses(
            combined[:, 0], combined[:, 1], combined[:, 2]
        )
        if not clear:
            return None, {
                "forward_expansions": int(forward.expansions),
                "backward_expansions": int(backward.expansions),
                "analytic_expansions": int(
                    forward.analytic_expansions + backward.analytic_expansions
                ),
                "combine_collision": True,
            }
        return combined, {
            "forward_expansions": int(forward.expansions),
            "backward_expansions": int(backward.expansions),
            "analytic_expansions": int(
                forward.analytic_expansions + backward.analytic_expansions
            ),
            "min_clearance_m": float(clearance),
            "path_length_m": float(_path_length(combined)),
        }

    def _base_diagnostics(self):
        tube = self.hj_tube
        return {
            "planner_algorithm": PLANNER_HJBA_STAR,
            "hjba_implementation": "paper_hji_qp_parallel_ba_star",
            "hj_system_model": "Dubins xdot=v*cos(theta), ydot=v*sin(theta), thetadot=omega",
            "hj_numerical_scheme": "monotone semi-Lagrangian HJI variational inequality",
            "hj_grid_shape": [len(tube.xs), len(tube.ys), len(tube.yaws)],
            "hj_xy_resolution_m": float(tube.config.xy_resolution),
            "hj_yaw_resolution_deg": float(math.degrees(tube.yaw_resolution)),
            "hj_horizon_s": float(tube.config.horizon_s),
            "hj_constant_speed_mps": float(tube.config.speed_mps),
            "hj_time_step_s": float(tube.dt),
            "hj_time_steps": int(tube.steps),
            "hj_offline_solve_elapsed_s": float(tube.elapsed_s),
            "hj_brt_cell_count": int(np.count_nonzero(tube.reachable_mask)),
            "safe_set_method": "exact rectangle-cell convex distance QP closed form",
            "connected_state_target_count": 20,
            "forward_grid_resolution_m": 0.50,
            "backward_grid_resolution_m": 0.30,
            "search_yaw_resolution_deg": 5.0,
            "search_cost": "primitive path length only",
            "search_heuristic": "consistent diagonal distance",
        }

    def plan(self, start, goal, start_direction=1):
        started = time.perf_counter()
        deadline = started + max(0.10, float(self.config.max_time_s))
        start = (float(start[0]), float(start[1]), wrap_pi(float(start[2])))
        goal = (float(goal[0]), float(goal[1]), wrap_pi(float(goal[2])))
        diagnostics = self._base_diagnostics()
        start_ok, _ = self.collision.pose_ok(start)
        goal_ok, _ = self.collision.pose_ok(goal)
        if not start_ok or not goal_ok:
            return PlanResult(
                False,
                "HJBA* {} pose is in collision".format("start" if not start_ok else "goal"),
                _empty_states(),
                0,
                time.perf_counter() - started,
                0,
                validation=diagnostics,
            )

        # Equation (8): when an RS curve is collision-free, |A| is zero.
        direct, direct_clearance = self._paper_rs_connection(start, goal)
        if direct is not None:
            diagnostics.update(
                {
                    "direct_reeds_shepp": True,
                    "connected_states_sampled": 0,
                    "parallel_branches_completed": 0,
                }
            )
            return PlanResult(
                True,
                "HJBA* direct Reeds-Shepp (|A|=0)",
                direct,
                0,
                time.perf_counter() - started,
                1,
                min_clearance_m=float(direct_clearance),
                validation=diagnostics,
            )

        connected_states, safe_stats = self._sample_connected_states(start, goal, count=20)
        diagnostics.update(safe_stats)
        diagnostics["direct_reeds_shepp"] = False
        diagnostics["connected_states_sampled"] = int(len(connected_states))
        if not connected_states:
            return PlanResult(
                False,
                "HJBA* safe reachable set has no connected state",
                _empty_states(),
                0,
                time.perf_counter() - started,
                1,
                validation=diagnostics,
            )

        remaining = deadline - time.perf_counter()
        if remaining <= 0.02:
            return PlanResult(
                False,
                "HJBA* time limit before parallel BA*",
                _empty_states(),
                0,
                time.perf_counter() - started,
                1,
                validation=diagnostics,
            )
        workers = min(12, len(connected_states))
        diagnostics["parallel_threads"] = int(workers)
        branch_limit = max(
            250,
            min(5000, int(self.config.max_expansions) // max(1, len(connected_states))),
        )
        candidates = []
        branch_stats = []
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
        futures = {
            executor.submit(
                self._solve_connected_state,
                start,
                goal,
                connected,
                start_direction,
                deadline,
                branch_limit,
            ): index
            for index, connected in enumerate(connected_states)
        }
        try:
            timeout = max(0.01, deadline - time.perf_counter())
            for future in concurrent.futures.as_completed(futures, timeout=timeout):
                index = futures[future]
                try:
                    states, stats = future.result()
                except Exception as exc:
                    branch_stats.append({"index": int(index), "error": str(exc)})
                    continue
                stats = dict(stats)
                stats["index"] = int(index)
                branch_stats.append(stats)
                if states is not None and len(states):
                    candidates.append(
                        (
                            float(_path_length(states)),
                            np.asarray(states, dtype=np.float64),
                            float(stats.get("min_clearance_m", float("nan"))),
                            int(index),
                        )
                    )
        except concurrent.futures.TimeoutError:
            pass
        finally:
            executor.shutdown(wait=True)

        expansions = int(
            sum(
                int(item.get("forward_expansions", 0))
                + int(item.get("backward_expansions", 0))
                for item in branch_stats
            )
        )
        analytic_expansions = 1 + int(
            sum(int(item.get("analytic_expansions", 0)) for item in branch_stats)
        )
        diagnostics["parallel_branches_completed"] = int(len(branch_stats))
        diagnostics["parallel_branches_successful"] = int(len(candidates))
        diagnostics["branch_expansions"] = int(expansions)
        diagnostics["branch_analytic_expansions"] = int(analytic_expansions)
        diagnostics["branch_summaries"] = branch_stats
        if not candidates:
            return PlanResult(
                False,
                "HJBA* parallel connected-state BA* exhausted",
                _empty_states(),
                expansions,
                time.perf_counter() - started,
                analytic_expansions,
                validation=diagnostics,
            )

        # The paper allows user preference; shortest path is the default
        # criterion in its quantitative comparison.
        candidates.sort(key=lambda item: item[0])
        length, states, clearance, index = candidates[0]
        diagnostics["selected_connected_state_index"] = int(index)
        diagnostics["selected_path_length_m"] = float(length)
        return PlanResult(
            True,
            "HJBA* HJI-BRT + QP-safe connected state + parallel BA*",
            states,
            expansions,
            time.perf_counter() - started,
            analytic_expansions,
            min_clearance_m=float(clearance),
            validation=diagnostics,
        )
