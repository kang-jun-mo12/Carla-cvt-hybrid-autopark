#!/usr/bin/env python3
"""Li et al. lightweight iterative autonomous-parking planner.

This module implements Algorithm 1--3 from:

  B. Li et al., "Optimization-Based Trajectory Planning for Autonomous
  Parking With Irregularly Placed Obstacles: A Lightweight Iterative
  Framework," IEEE T-ITS, 23(8), 2022.

The implementation deliberately uses the project's measured CARLA vehicle
geometry and 20 m x 20 m CVT/LiDAR obstacle raster.  Its four paper-defining
stages are kept explicit:

* fault-tolerant Hybrid A* (FTHA) guiding-route generation;
* two-disc vehicle covering and obstacle dilation;
* axis-aligned local-box corridor generation for both disc centres; and
* warm-started iterative box-constrained OCPs solved by CasADi/IPOPT.

The OCP uses first-order explicit Runge--Kutta (forward Euler), as in the
paper.  Nonlinear bicycle/geometry equalities and the periodic terminal yaw
condition are external penalties, leaving only variable box constraints in
each intermediate NLP.  A dense exact rectangle-vs-raster validation remains
the final deployment gate.
"""

from __future__ import annotations

import ctypes
import heapq
import math
import os
import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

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
    angle_error,
    wrap_pi,
)


PLANNER_ALGORITHM = "li_iterative_ocp"


@dataclass
class LiIterativeConfig:
    # Keep a fixed finite-element grid.  Algorithm 2/3 defines one front and
    # rear corridor box for every collocation element; adapting the count to
    # route length leaves long, curved detours under-discretized and can let
    # the continuous footprint cut a corner between otherwise-safe nodes.
    nfe: int = 60
    corridor_step_m: float = 0.10
    corridor_limit_m: float = 2.00
    max_iterations: int = 5
    infeasibility_tolerance: float = 2.0e-3
    penalty_weight: float = 2.0e4
    comfort_weight: float = 0.50
    max_speed_mps: float = 2.50
    max_accel_mps2: float = 2.00
    max_steer_rate_radps: float = 0.60
    dense_step_m: float = 0.05
    # Li et al. add an explicit disc-radius buffer for closed-loop tracking.
    # CARLA uses a slightly larger value than their small indoor robot because
    # the footprint is full-size and the CVT/LiDAR raster is 0.1 m/cell.
    collision_buffer_m: float = 0.05
    ftha_budget_fraction: float = 0.35
    minimum_nlp_time_s: float = 0.35


def _load_casadi_ipopt():
    """Import CasADi and make its bundled IPOPT DLLs visible on Windows."""

    import casadi as ca

    if os.name == "nt":
        package_dir = os.path.dirname(os.path.abspath(ca.__file__))
        os.environ["PATH"] = package_dir + os.pathsep + os.environ.get("PATH", "")
        # Python 3.8+ and the CasADi plugin loader use different DLL search
        # paths.  Preloading both libraries makes the bundled IPOPT plugin
        # reliable even when the repository path contains Korean characters.
        for name in ("libipopt-3.dll", "libcasadi_nlpsol_ipopt.dll"):
            path = os.path.join(package_dir, name)
            if os.path.isfile(path):
                ctypes.WinDLL(path)
    return ca


def li_iterative_status() -> dict:
    try:
        ca = _load_casadi_ipopt()
        available = bool(ca.has_nlpsol("ipopt"))
        return {
            "ok": available,
            "available": available,
            "solver": "CasADi/IPOPT" if available else "",
            "paper_method": "FTHA + two-disc corridors + iterative box OCP",
            "error": "" if available else "CasADi IPOPT plugin is unavailable",
        }
    except Exception as exc:
        return {
            "ok": False,
            "available": False,
            "solver": "",
            "paper_method": "FTHA + two-disc corridors + iterative box OCP",
            "error": str(exc),
        }


def _unwrap_to(reference: float, value: float) -> float:
    return float(reference) + wrap_pi(float(value) - float(reference))


def _resample_states(states: np.ndarray, count: int) -> np.ndarray:
    states = np.asarray(states, dtype=np.float64)
    if len(states) < 2:
        return states.copy()
    distance = np.hypot(np.diff(states[:, 0]), np.diff(states[:, 1]))
    arc = np.concatenate(([0.0], np.cumsum(distance)))
    if float(arc[-1]) <= 1.0e-9:
        return np.repeat(states[:1], max(2, int(count)), axis=0)
    keep = np.concatenate(([True], np.diff(arc) > 1.0e-8))
    states = states[keep]
    arc = arc[keep]
    sample = np.linspace(0.0, float(arc[-1]), max(2, int(count)))
    yaw = np.unwrap(states[:, 2])
    output = np.empty((len(sample), 5), dtype=np.float64)
    for column, values in (
        (0, states[:, 0]),
        (1, states[:, 1]),
        (2, yaw),
        (4, states[:, 4]),
    ):
        output[:, column] = np.interp(sample, arc, values)
    nearest = np.searchsorted(arc, sample, side="left")
    nearest = np.clip(nearest, 0, len(states) - 1)
    output[:, 3] = np.where(states[nearest, 3] >= 0.0, 1.0, -1.0)
    return output


def _dense_states(states: np.ndarray, step_m: float) -> np.ndarray:
    states = np.asarray(states, dtype=np.float64)
    if len(states) < 2:
        return states.copy()
    rows = [states[0].copy()]
    for first, second in zip(states[:-1], states[1:]):
        distance = math.hypot(float(second[0] - first[0]), float(second[1] - first[1]))
        yaw_delta = wrap_pi(float(second[2] - first[2]))
        steps = max(1, int(math.ceil(distance / max(1.0e-3, float(step_m)))))
        for index in range(1, steps + 1):
            ratio = float(index) / float(steps)
            row = (1.0 - ratio) * first + ratio * second
            row[2] = float(first[2]) + ratio * yaw_delta
            heading = row[2]
            dx = float(second[0] - first[0])
            dy = float(second[1] - first[1])
            longitudinal = dx * math.cos(heading) + dy * math.sin(heading)
            row[3] = 1.0 if longitudinal >= 0.0 else -1.0
            rows.append(row)
    output = np.asarray(rows, dtype=np.float64)
    output[:, 2] = np.vectorize(wrap_pi)(output[:, 2])
    return output


class LightweightIterativeParkingPlanner:
    """Paper-faithful FTHA/corridor/iterative-OCP parking planner."""

    def __init__(
        self,
        vehicle: VehicleConfig,
        config: PlannerConfig,
        obstacle_mask: np.ndarray,
        guide_states: Optional[np.ndarray] = None,
        guide_weight: float = 0.0,
        guide_free_radius_m: float = 0.75,
        terminal_obstacle_mask: Optional[np.ndarray] = None,
        iterative_config: Optional[LiIterativeConfig] = None,
    ):
        self.vehicle = vehicle
        self.config = config
        self.iterative = iterative_config or LiIterativeConfig()
        self.obstacle_mask = np.asarray(obstacle_mask, dtype=bool)
        self.terminal_obstacle_mask = (
            self.obstacle_mask
            if terminal_obstacle_mask is None
            else np.asarray(terminal_obstacle_mask, dtype=bool)
        )
        self.collision = CollisionChecker(self.obstacle_mask, vehicle)
        self.guide_states = guide_states
        self.guide_weight = float(guide_weight)
        self.guide_free_radius_m = float(guide_free_radius_m)

        length = float(vehicle.length)
        rear_overhang = max(0.0, 0.5 * length - float(vehicle.rear_axle_to_center))
        front_overhang = max(
            0.0,
            length - float(vehicle.wheel_base) - rear_overhang,
        )
        self.front_disc_offset = 0.25 * (
            3.0 * float(vehicle.wheel_base) + 3.0 * front_overhang - rear_overhang
        )
        self.rear_disc_offset = 0.25 * (
            float(vehicle.wheel_base) + front_overhang - 3.0 * rear_overhang
        )
        self.disc_radius = 0.5 * math.sqrt(
            (0.5 * length) ** 2 + float(vehicle.width) ** 2
        ) + float(vehicle.safety_margin) + float(self.iterative.collision_buffer_m)
        self.dilated_mask = np.asarray(
            self.collision.distance <= self.disc_radius,
            dtype=bool,
        )
        self.integral = self.dilated_mask.astype(np.int32).cumsum(0).cumsum(1)
        free_rows, free_cols = np.nonzero(~self.dilated_mask)
        self.free_seed_x = BEV_X_MAX - (free_rows.astype(np.float64) + 0.5) * BEV_RESOLUTION
        self.free_seed_y = BEV_Y_MIN + (free_cols.astype(np.float64) + 0.5) * BEV_RESOLUTION
        self._corridor_projection_count = 0
        projection_limit = int(math.ceil((2.0 * self.disc_radius) / BEV_RESOLUTION))
        self._joint_projection_offsets = sorted(
            (
                (ix * ix + iy * iy, ix, iy)
                for ix in range(-projection_limit, projection_limit + 1)
                for iy in range(-projection_limit, projection_limit + 1)
                if ix != 0 or iy != 0
            ),
            key=lambda item: (item[0], item[1], item[2]),
        )

    def _point_is_free(self, x: float, y: float) -> bool:
        return self._box_is_free((float(x), float(x), float(y), float(y)))

    def _project_disc_pair(self, fx: float, fy: float, rx: float, ry: float):
        """Translate a front/rear reference pair to the nearest joint free seed.

        Applying two unrelated nearest-point projections can create corridor
        centres that no rigid vehicle can satisfy.  A shared translation keeps
        the FTHA reference geometry intact while repairing only the raster-cell
        corner case introduced by the kinematically-infeasible 2-D suffix.
        """

        if self._point_is_free(fx, fy) and self._point_is_free(rx, ry):
            return fx, fy, rx, ry, False
        step = BEV_RESOLUTION
        for _distance2, ix, iy in self._joint_projection_offsets:
            dx, dy = ix * step, iy * step
            if self._point_is_free(fx + dx, fy + dy) and self._point_is_free(rx + dx, ry + dy):
                self._corridor_projection_count += 1
                return fx + dx, fy + dy, rx + dx, ry + dy, True
        return fx, fy, rx, ry, False

    @staticmethod
    def _cell(x: float, y: float) -> Tuple[int, int]:
        row = int(math.floor((BEV_X_MAX - float(x)) / BEV_RESOLUTION))
        col = int(math.floor((float(y) - BEV_Y_MIN) / BEV_RESOLUTION))
        return (
            max(0, min(BEV_SIZE - 1, row)),
            max(0, min(BEV_SIZE - 1, col)),
        )

    def _box_is_free(self, box: Sequence[float]) -> bool:
        xmin, xmax, ymin, ymax = map(float, box)
        if xmin < BEV_X_MIN or xmax > BEV_X_MAX or ymin < BEV_Y_MIN or ymax > BEV_Y_MAX:
            return False
        r0, c0 = self._cell(xmax, ymin)
        r1, c1 = self._cell(xmin, ymax)
        r0, r1 = min(r0, r1), max(r0, r1)
        c0, c1 = min(c0, c1), max(c0, c1)
        total = int(self.integral[r1, c1])
        if r0 > 0:
            total -= int(self.integral[r0 - 1, c1])
        if c0 > 0:
            total -= int(self.integral[r1, c0 - 1])
        if r0 > 0 and c0 > 0:
            total += int(self.integral[r0 - 1, c0 - 1])
        return total == 0

    def _local_box(self, x: float, y: float) -> Tuple[float, float, float, float]:
        # FTHA's 2-D completion is intentionally allowed to be kinematically
        # infeasible.  At a sharp raster turn that can place a derived disc
        # centre just inside the dilated mask even though the guiding point is
        # free.  A box rooted there would itself be invalid and permanently
        # trap the next OCP.  Project only that seed to the nearest free cell;
        # the external geometry penalty then moves the vehicle state toward
        # the valid disc corridor during the normal Algorithm-3 iterations.
        if not self._box_is_free((x, x, y, y)):
            if len(self.free_seed_x) == 0:
                return (x, x, y, y)
            nearest = int(
                np.argmin((self.free_seed_x - x) ** 2 + (self.free_seed_y - y) ** 2)
            )
            x = float(self.free_seed_x[nearest])
            y = float(self.free_seed_y[nearest])
            self._corridor_projection_count += 1
        # Algorithm 1 expansion order: +y, -x, -y, +x.
        lengths = [0.0, 0.0, 0.0, 0.0]
        active = [True, True, True, True]
        step = float(self.iterative.corridor_step_m)
        limit = float(self.iterative.corridor_limit_m)
        while any(active):
            for direction in range(4):
                if not active[direction]:
                    continue
                trial = list(lengths)
                trial[direction] = min(limit, trial[direction] + step)
                box = (
                    x - trial[1],
                    x + trial[3],
                    y - trial[2],
                    y + trial[0],
                )
                if self._box_is_free(box):
                    lengths = trial
                    if lengths[direction] >= limit - 1.0e-9:
                        active[direction] = False
                else:
                    active[direction] = False
        # Avoid numerically fixed corridor variables when the point lies next
        # to a raster boundary; the initial centre itself is still retained.
        eps = 1.0e-4
        return (
            x - max(eps, lengths[1]),
            x + max(eps, lengths[3]),
            y - max(eps, lengths[2]),
            y + max(eps, lengths[0]),
        )

    def _disc_centres(self, x, y, yaw, offset: float):
        return x + offset * np.cos(yaw), y + offset * np.sin(yaw)

    def _corridors(self, trajectory: np.ndarray):
        self._corridor_projection_count = 0
        x, y, yaw = trajectory[:, 0], trajectory[:, 1], trajectory[:, 2]
        fx, fy = self._disc_centres(x, y, yaw, self.front_disc_offset)
        rx, ry = self._disc_centres(x, y, yaw, self.rear_disc_offset)
        projected = [
            self._project_disc_pair(a, b, c, d)
            for a, b, c, d in zip(fx, fy, rx, ry)
        ]
        front = [self._local_box(values[0], values[1]) for values in projected]
        rear = [self._local_box(values[2], values[3]) for values in projected]
        return np.asarray(front, dtype=np.float64), np.asarray(rear, dtype=np.float64)

    def _project_reference_trajectory(self, trajectory: np.ndarray):
        """Repair raster-invalid FTHA disc pairs with rigid translations."""

        adjusted = np.asarray(trajectory, dtype=np.float64).copy()
        projected_count = 0
        for index in range(1, len(adjusted) - 1):
            x, y, yaw = adjusted[index, :3]
            fx, fy = self._disc_centres(x, y, yaw, self.front_disc_offset)
            rx, ry = self._disc_centres(x, y, yaw, self.rear_disc_offset)
            pfx, pfy, _prx, _pry, changed = self._project_disc_pair(fx, fy, rx, ry)
            if changed:
                adjusted[index, 0] += float(pfx - fx)
                adjusted[index, 1] += float(pfy - fy)
                projected_count += 1
        return adjusted, projected_count

    def _astar_2d(self, begin: Sequence[float], goal: Sequence[float]) -> np.ndarray:
        downsample = 2
        size = BEV_SIZE // downsample
        mask = self.dilated_mask[: size * downsample, : size * downsample]
        blocked = mask.reshape(size, downsample, size, downsample).any(axis=(1, 3))

        def coarse_cell(pose):
            row, col = self._cell(float(pose[0]), float(pose[1]))
            return min(size - 1, row // downsample), min(size - 1, col // downsample)

        start_cell = coarse_cell(begin)
        goal_cell = coarse_cell(goal)
        blocked[start_cell] = False
        blocked[goal_cell] = False
        queue = [(0.0, 0, start_cell)]
        parents = {start_cell: None}
        costs = {start_cell: 0.0}
        counter = 0
        motions = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
        )
        while queue:
            _priority, _order, cell = heapq.heappop(queue)
            if cell == goal_cell:
                break
            base = costs[cell]
            for dr, dc, scale in motions:
                nxt = (cell[0] + dr, cell[1] + dc)
                if not (0 <= nxt[0] < size and 0 <= nxt[1] < size) or blocked[nxt]:
                    continue
                value = base + scale
                if value + 1.0e-9 >= costs.get(nxt, float("inf")):
                    continue
                costs[nxt] = value
                parents[nxt] = cell
                counter += 1
                heuristic = math.hypot(nxt[0] - goal_cell[0], nxt[1] - goal_cell[1])
                heapq.heappush(queue, (value + heuristic, counter, nxt))
        if goal_cell not in parents:
            return np.empty((0, 2), dtype=np.float64)
        cells = []
        cell = goal_cell
        while cell is not None:
            cells.append(cell)
            cell = parents[cell]
        cells.reverse()
        resolution = BEV_RESOLUTION * downsample
        points = np.asarray(
            [
                [
                    BEV_X_MAX - (row + 0.5) * resolution,
                    BEV_Y_MIN + (col + 0.5) * resolution,
                ]
                for row, col in cells
            ],
            dtype=np.float64,
        )
        points[0] = np.asarray(begin[:2], dtype=np.float64)
        points[-1] = np.asarray(goal[:2], dtype=np.float64)
        return points

    def _ftha_coarse_route(self, start, goal, start_direction, deadline):
        total_budget = max(0.10, float(self.config.max_time_s))
        budget = min(
            max(0.12, total_budget * float(self.iterative.ftha_budget_fraction)),
            max(0.12, deadline - time.perf_counter()),
        )
        base_config = replace(
            self.config,
            max_time_s=budget,
            terminal_dock_enabled=False,
            analytic_refine_expansions=min(80, int(self.config.analytic_refine_expansions)),
        )
        base = HybridAStarPlanner(
            self.vehicle,
            base_config,
            self.obstacle_mask,
            guide_states=self.guide_states,
            guide_weight=self.guide_weight,
            guide_free_radius_m=self.guide_free_radius_m,
            terminal_obstacle_mask=self.terminal_obstacle_mask,
        )
        result = base.plan(start, goal, start_direction=start_direction)
        if result.success:
            return np.asarray(result.states, dtype=np.float64), result, False, False

        # FTHA: the failed Hybrid A* result contains its best-so-far route.
        partial = np.asarray(result.states, dtype=np.float64)
        if len(partial) == 0:
            partial = np.asarray([[start[0], start[1], start[2], start_direction, 0.0]])
        suffix_xy = self._astar_2d(partial[-1], goal)
        if len(suffix_xy) < 2:
            return partial, result, True, False
        suffix = []
        for index, point in enumerate(suffix_xy[1:], start=1):
            previous = suffix_xy[index - 1]
            yaw = math.atan2(float(point[1] - previous[1]), float(point[0] - previous[0]))
            if index == len(suffix_xy) - 1:
                yaw = _unwrap_to(yaw, float(goal[2]))
            suffix.append([float(point[0]), float(point[1]), yaw, 1.0, 0.0])
        route = np.concatenate((partial, np.asarray(suffix, dtype=np.float64)), axis=0)
        return route, result, True, True

    def _initial_guess(self, coarse: np.ndarray, start, goal):
        length = float(np.hypot(np.diff(coarse[:, 0]), np.diff(coarse[:, 1])).sum())
        count = max(16, int(self.iterative.nfe) + 1)
        trajectory = _resample_states(coarse, count)
        trajectory[0, :3] = start[:3]
        trajectory[-1, :3] = goal[:3]
        trajectory[:, 2] = np.unwrap(trajectory[:, 2])
        trajectory[-1, 2] = _unwrap_to(trajectory[-2, 2], float(goal[2]))
        direction = np.where(trajectory[:, 3] >= 0.0, 1.0, -1.0)
        speed = direction * min(1.0, float(self.iterative.max_speed_mps))
        speed[0] = 0.0
        speed[-1] = 0.0
        switches = int(np.count_nonzero(direction[1:] != direction[:-1]))
        duration = max(2.0, length / 1.0 + 0.8 * switches)
        dt = duration / float(len(trajectory) - 1)
        steer = np.clip(trajectory[:, 4], -self.vehicle.max_steer, self.vehicle.max_steer)
        steer[0] = 0.0
        steer[-1] = 0.0
        accel = np.gradient(speed, dt)
        steer_rate = np.gradient(steer, dt)
        accel[[0, -1]] = 0.0
        steer_rate[[0, -1]] = 0.0
        fx, fy = self._disc_centres(
            trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], self.front_disc_offset
        )
        rx, ry = self._disc_centres(
            trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], self.rear_disc_offset
        )
        arrays = (
            trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], speed, steer,
            accel, steer_rate, fx, fy, rx, ry,
        )
        return trajectory, np.concatenate([np.asarray(a) for a in arrays] + [[duration]])

    @staticmethod
    def _slices(count: int) -> Dict[str, slice]:
        names = ("x", "y", "yaw", "v", "delta", "a", "omega", "fx", "fy", "rx", "ry")
        return {name: slice(index * count, (index + 1) * count) for index, name in enumerate(names)}

    def _bounds(self, guess, front_boxes, rear_boxes, start, goal):
        count = len(front_boxes)
        slices = self._slices(count)
        lower = np.full_like(guess, -np.inf, dtype=np.float64)
        upper = np.full_like(guess, np.inf, dtype=np.float64)
        lower[slices["x"]], upper[slices["x"]] = BEV_X_MIN, BEV_X_MAX
        lower[slices["y"]], upper[slices["y"]] = BEV_Y_MIN, BEV_Y_MAX
        yaw_guess = guess[slices["yaw"]]
        lower[slices["yaw"]] = yaw_guess - math.pi
        upper[slices["yaw"]] = yaw_guess + math.pi
        lower[slices["v"]], upper[slices["v"]] = -self.iterative.max_speed_mps, self.iterative.max_speed_mps
        lower[slices["delta"]], upper[slices["delta"]] = -self.vehicle.max_steer, self.vehicle.max_steer
        lower[slices["a"]], upper[slices["a"]] = -self.iterative.max_accel_mps2, self.iterative.max_accel_mps2
        lower[slices["omega"]], upper[slices["omega"]] = -self.iterative.max_steer_rate_radps, self.iterative.max_steer_rate_radps
        for key, column in (("fx", 0), ("fy", 2)):
            lower[slices[key]] = front_boxes[:, column]
            upper[slices[key]] = front_boxes[:, column + 1]
        for key, column in (("rx", 0), ("ry", 2)):
            lower[slices[key]] = rear_boxes[:, column]
            upper[slices[key]] = rear_boxes[:, column + 1]
        minimum_time = max(1.0, 0.40 * float(guess[-1]))
        maximum_time = max(minimum_time + 0.5, 2.5 * float(guess[-1]))
        lower[-1], upper[-1] = minimum_time, maximum_time

        def fix(name, index, value):
            location = slices[name].start + (index % count)
            lower[location] = upper[location] = float(value)

        for name, value in (("x", start[0]), ("y", start[1]), ("yaw", start[2])):
            fix(name, 0, value)
        for name, value in (("x", goal[0]), ("y", goal[1])):
            fix(name, -1, value)
        for name in ("v", "delta", "a", "omega"):
            fix(name, 0, 0.0)
            fix(name, -1, 0.0)
        return lower, upper

    def _build_solver(self, count: int, max_cpu_time: float):
        ca = _load_casadi_ipopt()
        slices = self._slices(count)
        z = ca.MX.sym("z", 11 * count + 1)
        values = {name: z[index] for name, index in slices.items()}
        x, y, yaw = values["x"], values["y"], values["yaw"]
        v, delta = values["v"], values["delta"]
        accel, omega = values["a"], values["omega"]
        fx, fy, rx, ry = values["fx"], values["fy"], values["rx"], values["ry"]
        duration = z[-1]
        dt = duration / float(count - 1)
        residuals = []
        for index in range(count - 1):
            residuals.extend(
                (
                    (x[index + 1] - x[index]) / dt - v[index] * ca.cos(yaw[index]),
                    (y[index + 1] - y[index]) / dt - v[index] * ca.sin(yaw[index]),
                    (v[index + 1] - v[index]) / dt - accel[index],
                    (delta[index + 1] - delta[index]) / dt - omega[index],
                    (yaw[index + 1] - yaw[index]) / dt
                    - v[index] * ca.tan(delta[index]) / float(self.vehicle.wheel_base),
                )
            )
        for index in range(count):
            c, s = ca.cos(yaw[index]), ca.sin(yaw[index])
            residuals.extend(
                (
                    fx[index] - x[index] - self.front_disc_offset * c,
                    fy[index] - y[index] - self.front_disc_offset * s,
                    rx[index] - x[index] - self.rear_disc_offset * c,
                    ry[index] - y[index] - self.rear_disc_offset * s,
                )
            )
        goal_yaw = ca.MX.sym("goal_yaw")
        residuals.extend(
            (
                ca.sin(yaw[-1]) - ca.sin(goal_yaw),
                ca.cos(yaw[-1]) - ca.cos(goal_yaw),
            )
        )
        residual = ca.vertcat(*residuals)
        infeasibility = dt * ca.dot(residual, residual)
        comfort = dt * ca.sumsqr(accel) + dt * ca.dot(v * omega, v * omega)
        objective = (
            duration
            + float(self.iterative.comfort_weight) * comfort
            + float(self.iterative.penalty_weight) * infeasibility
        )
        problem = {"x": z, "p": goal_yaw, "f": objective}
        options = {
            "print_time": False,
            "ipopt.print_level": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": 120,
            "ipopt.tol": 1.0e-6,
            "ipopt.acceptable_tol": 2.0e-4,
            "ipopt.acceptable_iter": 4,
            "ipopt.max_cpu_time": max(0.10, float(max_cpu_time)),
            "ipopt.hessian_approximation": "limited-memory",
            "ipopt.fixed_variable_treatment": "make_parameter",
            "ipopt.warm_start_init_point": "yes",
        }
        solver = ca.nlpsol("li_parking_ocp", "ipopt", problem, options)
        metrics = ca.Function("li_ocp_metrics", [z, goal_yaw], [objective, infeasibility])
        return solver, metrics

    def _optimize(self, coarse, start, goal, deadline):
        trajectory, solution = self._initial_guess(coarse, start, goal)
        count = len(trajectory)
        solver_time = max(
            float(self.iterative.minimum_nlp_time_s),
            deadline - time.perf_counter() - 0.05,
        )
        solver, metrics = self._build_solver(count, solver_time)
        iterations = []
        lam_x = None
        front_boxes = rear_boxes = None
        for iteration in range(int(self.iterative.max_iterations)):
            if time.perf_counter() >= deadline - 0.03:
                break
            current = np.column_stack(
                (
                    solution[self._slices(count)["x"]],
                    solution[self._slices(count)["y"]],
                    solution[self._slices(count)["yaw"]],
                    np.ones(count),
                    solution[self._slices(count)["delta"]],
                )
            )
            current, reference_projection_count = self._project_reference_trajectory(current)
            if reference_projection_count:
                slices = self._slices(count)
                solution[slices["x"]] = current[:, 0]
                solution[slices["y"]] = current[:, 1]
                fx, fy = self._disc_centres(
                    current[:, 0], current[:, 1], current[:, 2], self.front_disc_offset
                )
                rx, ry = self._disc_centres(
                    current[:, 0], current[:, 1], current[:, 2], self.rear_disc_offset
                )
                solution[slices["fx"]], solution[slices["fy"]] = fx, fy
                solution[slices["rx"]], solution[slices["ry"]] = rx, ry
            front_boxes, rear_boxes = self._corridors(current)
            lower, upper = self._bounds(solution, front_boxes, rear_boxes, start, goal)
            clipped = np.minimum(np.maximum(solution, lower), upper)
            kwargs = {
                "x0": clipped,
                "lbx": lower,
                "ubx": upper,
                "p": float(goal[2]),
            }
            if lam_x is not None and len(lam_x) == len(solution):
                kwargs["lam_x0"] = lam_x
            result = solver(**kwargs)
            solution = np.asarray(result["x"], dtype=np.float64).reshape((-1,))
            lam_x = np.asarray(result["lam_x"], dtype=np.float64).reshape((-1,))
            objective, infeasibility = metrics(solution, float(goal[2]))
            stats = solver.stats()
            slices = self._slices(count)
            candidate = np.column_stack(
                (
                    solution[slices["x"]],
                    solution[slices["y"]],
                    solution[slices["yaw"]],
                    np.where(solution[slices["v"]] >= 0.0, 1.0, -1.0),
                    solution[slices["delta"]],
                )
            )
            candidate_dense = _dense_states(candidate, self.iterative.dense_step_m)
            exact_clear, _ = self.collision.check_poses(
                candidate_dense[:, 0], candidate_dense[:, 1], candidate_dense[:, 2]
            )
            iterations.append(
                {
                    "iteration": iteration + 1,
                    "objective": float(objective),
                    "infeasibility": float(infeasibility),
                    "dense_exact_collision_free": bool(exact_clear),
                    "projected_corridor_seeds": int(
                        reference_projection_count + self._corridor_projection_count
                    ),
                    "solver_iterations": int(stats.get("iter_count", 0)),
                    "return_status": str(stats.get("return_status", "")),
                }
            )
            # The paper's limit argument assumes epsilon tends to zero.  With
            # a finite deployment tolerance, also require the continuous
            # CARLA footprint to pass the dense exact validator; otherwise a
            # small disc-geometry residual could stop the loop one iteration
            # too early at an obstacle boundary.
            if (
                float(infeasibility) < float(self.iterative.infeasibility_tolerance)
                and exact_clear
            ):
                break
        slices = self._slices(count)
        optimized = np.column_stack(
            (
                solution[slices["x"]],
                solution[slices["y"]],
                solution[slices["yaw"]],
                np.ones(count),
                solution[slices["delta"]],
            )
        )
        speed = solution[slices["v"]]
        optimized[:, 3] = np.where(speed >= 0.0, 1.0, -1.0)
        optimized[0, :3] = start[:3]
        optimized[-1, 0:2] = goal[:2]
        dense = _dense_states(optimized, self.iterative.dense_step_m)
        final_metrics = iterations[-1] if iterations else {
            "objective": float("inf"),
            "infeasibility": float("inf"),
        }
        expected_fx, expected_fy = self._disc_centres(
            solution[slices["x"]],
            solution[slices["y"]],
            solution[slices["yaw"]],
            self.front_disc_offset,
        )
        expected_rx, expected_ry = self._disc_centres(
            solution[slices["x"]],
            solution[slices["y"]],
            solution[slices["yaw"]],
            self.rear_disc_offset,
        )
        geometry_error = np.maximum(
            np.hypot(solution[slices["fx"]] - expected_fx, solution[slices["fy"]] - expected_fy),
            np.hypot(solution[slices["rx"]] - expected_rx, solution[slices["ry"]] - expected_ry),
        )
        final_metrics["max_disc_geometry_error_m"] = float(np.max(geometry_error))
        return dense, iterations, front_boxes, rear_boxes, float(solution[-1]), final_metrics

    def _fallback_result(self, coarse_result, started, reason, diagnostics):
        states = np.asarray(coarse_result.states, dtype=np.float64)
        if coarse_result.success and len(states) >= 2:
            clear, clearance = self.collision.check_poses(states[:, 0], states[:, 1], states[:, 2])
            if clear:
                validation = dict(diagnostics)
                validation.update(
                    {
                        "planner_algorithm": PLANNER_ALGORITHM,
                        "optimization_fallback": True,
                        "optimization_failure": str(reason),
                    }
                )
                return PlanResult(
                    True,
                    "paper OCP fallback to collision-free FTHA route: {}".format(reason),
                    states,
                    int(coarse_result.expansions),
                    time.perf_counter() - started,
                    int(coarse_result.analytic_expansions),
                    min_clearance_m=float(clearance),
                    validation=validation,
                )
        return PlanResult(
            False,
            "FTHA/iterative corridor OCP failed: {}".format(reason),
            states,
            int(coarse_result.expansions),
            time.perf_counter() - started,
            int(coarse_result.analytic_expansions),
            validation=dict(diagnostics, planner_algorithm=PLANNER_ALGORITHM),
        )

    def plan(self, start: Sequence[float], goal: Sequence[float], start_direction: int = 1) -> PlanResult:
        started = time.perf_counter()
        deadline = started + max(0.20, float(self.config.max_time_s))
        start = (float(start[0]), float(start[1]), wrap_pi(float(start[2])))
        goal = (float(goal[0]), float(goal[1]), wrap_pi(float(goal[2])))
        start_ok, _ = self.collision.pose_ok(start)
        goal_ok, _ = self.collision.pose_ok(goal)
        if not start_ok or not goal_ok:
            return PlanResult(
                False,
                "start pose is in collision" if not start_ok else "goal pose is in collision",
                np.empty((0, 5), dtype=np.float64),
                0,
                time.perf_counter() - started,
                0,
                validation={"planner_algorithm": PLANNER_ALGORITHM},
            )

        coarse, coarse_result, ftha_used, completed_2d = self._ftha_coarse_route(
            start, goal, 1 if int(start_direction) >= 0 else -1, deadline
        )
        diagnostics = {
            "planner_algorithm": PLANNER_ALGORITHM,
            "paper_method": "Algorithm 3: FTHA + two-disc corridors + iterative box OCP",
            "ftha_used": bool(ftha_used),
            "ftha_hybrid_astar_success": bool(coarse_result.success),
            "ftha_2d_astar_completion": bool(completed_2d),
            "ftha_message": str(coarse_result.message),
            "two_disc_radius_m": float(self.disc_radius),
            "front_disc_offset_m": float(self.front_disc_offset),
            "rear_disc_offset_m": float(self.rear_disc_offset),
            "tracking_collision_buffer_m": float(self.iterative.collision_buffer_m),
            "corridor_expansion_step_m": float(self.iterative.corridor_step_m),
            "corridor_expansion_limit_m": float(self.iterative.corridor_limit_m),
            "ocp_discretization": "first_order_explicit_Runge_Kutta",
            "ocp_solver": "CasADi/IPOPT limited-memory",
            "ocp_constraints": "box_only; nonlinear equalities externally penalized",
        }
        if len(coarse) < 2:
            return self._fallback_result(coarse_result, started, "no FTHA guiding route", diagnostics)
        try:
            states, iterations, front, rear, duration, final_metrics = self._optimize(
                coarse, start, goal, deadline
            )
        except Exception as exc:
            return self._fallback_result(coarse_result, started, str(exc), diagnostics)

        clear, min_clearance = self.collision.check_poses(
            states[:, 0], states[:, 1], states[:, 2]
        )
        position_error = math.hypot(float(states[-1, 0] - goal[0]), float(states[-1, 1] - goal[1]))
        yaw_error = math.degrees(angle_error(float(states[-1, 2]), float(goal[2])))
        infeasibility = float(final_metrics.get("infeasibility", float("inf")))
        diagnostics.update(
            {
                "corridor_iterations": iterations,
                "corridor_iteration_count": len(iterations),
                "nfe": int((len(front) - 1) if front is not None else 0),
                "front_corridor_boxes": [] if front is None else front.tolist(),
                "rear_corridor_boxes": [] if rear is None else rear.tolist(),
                "optimized_duration_s": float(duration),
                "final_objective": float(final_metrics.get("objective", float("inf"))),
                "final_infeasibility": infeasibility,
                "max_disc_geometry_error_m": float(
                    final_metrics.get("max_disc_geometry_error_m", float("inf"))
                ),
                "position_error_m": position_error,
                "yaw_error_deg": yaw_error,
                "dense_exact_collision_free": bool(clear),
                "dense_exact_min_clearance_m": float(min_clearance),
                "optimized_max_abs_lateral_m": float(np.max(np.abs(states[:, 1]))),
                "optimization_fallback": False,
            }
        )
        converged = bool(
            clear
            and position_error <= max(0.05, float(self.config.goal_xy_tolerance))
            and yaw_error <= max(3.0, float(self.config.goal_yaw_tolerance_deg))
            and infeasibility <= max(0.05, 25.0 * float(self.iterative.infeasibility_tolerance))
        )
        if not converged:
            reason = "collision" if not clear else "OCP infeasibility {:.3g}, yaw {:.2f}deg".format(infeasibility, yaw_error)
            return self._fallback_result(coarse_result, started, reason, diagnostics)
        return PlanResult(
            True,
            "Li et al. FTHA corridor OCP converged in {} iteration(s)".format(len(iterations)),
            states,
            int(coarse_result.expansions),
            time.perf_counter() - started,
            int(coarse_result.analytic_expansions),
            min_clearance_m=float(min_clearance),
            validation=diagnostics,
            terminal_dock={
                "enabled": True,
                "mode": "paper_ocp_endpoint",
                "direction": int(states[-1, 3]),
                "distance_m": 0.0,
                "terminal_start_index": max(0, len(states) - 2),
            },
        )

    def plan_with_terminal_dock(self, start, goal, start_direction=1) -> PlanResult:
        # Algorithm 3 optimizes the exact endpoint directly; adding this
        # project's separate straight-reverse staging mode would change the
        # paper formulation and homotopy.
        return self.plan(start, goal, start_direction=start_direction)
