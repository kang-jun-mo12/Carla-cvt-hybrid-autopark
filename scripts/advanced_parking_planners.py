#!/usr/bin/env python3
"""Selectable published and learning-based parking planners.

The implementations preserve the defining mechanisms of the published
algorithms while sharing this project's exact vehicle model, collision
checker, terminal reverse dock and closed-loop trajectory interface.

HJBA* is imported from :mod:`hjba_paper_planner` and follows the paper's
HJI-BRT, signed-distance safe set, connected-state sampling and parallel
bidirectional A* structure.  The earlier discrete-tree approximation remains
private in this file only so LA3T* can reuse its target-tree utility.

LA3T*:
  * constructs a collision-checked target tree rooted at the goal;
  * mixes a map-conditioned corridor proposal with uniform/informed samples;
  * adapts the proposal ratio online from Beta confidence;
  * uses kinodynamic RRT* choose-parent/leaf-rewire steps and keeps improving
    the incumbent until its anytime budget expires.

These are deliberately dependency-free (NumPy only) so they run in CARLA's
Python 3.7 control process.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from hybrid_astar_8ch_bev import (
    BEV_X_MAX,
    BEV_X_MIN,
    BEV_Y_MAX,
    BEV_Y_MIN,
    CollisionChecker,
    HolonomicHeuristic,
    HybridAStarPlanner,
    PlanResult,
    PlannerConfig,
    SearchNode,
    VehicleConfig,
    angle_error,
    path_quality_metrics,
    wrap_pi,
)
from hjba_paper_planner import HJBAStarPlanner


PLANNER_HYBRID_ASTAR = "hybrid_astar"
PLANNER_HJBA_STAR = "hjba_star"
PLANNER_LA3T_STAR = "la3t_star"
PLANNER_LI_ITERATIVE_OCP = "li_iterative_ocp"
PLANNER_RL_OGM = "rl_ogm"
PLANNER_HOPE_SAC = "hope_sac"

PLANNER_KEY_BINDINGS = {
    1: PLANNER_HYBRID_ASTAR,
    2: PLANNER_HJBA_STAR,
    3: PLANNER_LI_ITERATIVE_OCP,
    4: PLANNER_RL_OGM,
    5: PLANNER_HOPE_SAC,
}

PLANNER_DISPLAY_NAMES = {
    PLANNER_HYBRID_ASTAR: "Hybrid A*",
    PLANNER_HJBA_STAR: "HJBA*",
    PLANNER_LA3T_STAR: "LA3T*",
    PLANNER_LI_ITERATIVE_OCP: "Li-FTHA Iterative OCP",
    PLANNER_RL_OGM: "RL-OGM (SAC+RS)",
    PLANNER_HOPE_SAC: "HOPE Original (SAC+RS)",
}


def normalize_planner_algorithm(value):
    key = str(value or PLANNER_HYBRID_ASTAR).strip().lower().replace("-", "_")
    aliases = {
        "1": PLANNER_HYBRID_ASTAR,
        "hybrid": PLANNER_HYBRID_ASTAR,
        "hybrid_a*": PLANNER_HYBRID_ASTAR,
        "hybrid_astar": PLANNER_HYBRID_ASTAR,
        "2": PLANNER_HJBA_STAR,
        "hjba": PLANNER_HJBA_STAR,
        "hjba*": PLANNER_HJBA_STAR,
        "hjba_star": PLANNER_HJBA_STAR,
        "3": PLANNER_LI_ITERATIVE_OCP,
        "li": PLANNER_LI_ITERATIVE_OCP,
        "li_ftha": PLANNER_LI_ITERATIVE_OCP,
        "li_iterative": PLANNER_LI_ITERATIVE_OCP,
        "li_iterative_ocp": PLANNER_LI_ITERATIVE_OCP,
        "ftha": PLANNER_LI_ITERATIVE_OCP,
        "ftha_ocp": PLANNER_LI_ITERATIVE_OCP,
        "la3t": PLANNER_LA3T_STAR,
        "la3t*": PLANNER_LA3T_STAR,
        "la3t_star": PLANNER_LA3T_STAR,
        "4": PLANNER_RL_OGM,
        "rl": PLANNER_RL_OGM,
        "rl_ogm": PLANNER_RL_OGM,
        "rl-ogm": PLANNER_RL_OGM,
        "5": PLANNER_HOPE_SAC,
        "hope": PLANNER_HOPE_SAC,
        "hope_sac": PLANNER_HOPE_SAC,
        "hope-sac": PLANNER_HOPE_SAC,
        "hope_original": PLANNER_HOPE_SAC,
    }
    if key not in aliases:
        raise ValueError(
            "unknown parking planner {!r}; choose hybrid_astar, hjba_star, li_iterative_ocp, la3t_star, rl_ogm, or hope_sac".format(
                value
            )
        )
    return aliases[key]


def planner_display_name(value):
    return PLANNER_DISPLAY_NAMES[normalize_planner_algorithm(value)]


def create_parking_planner(
    algorithm,
    vehicle,
    config,
    obstacle_mask,
    guide_states=None,
    guide_weight=0.0,
    guide_free_radius_m=0.75,
    terminal_obstacle_mask=None,
):
    algorithm = normalize_planner_algorithm(algorithm)
    if algorithm in (PLANNER_RL_OGM, PLANNER_HOPE_SAC):
        raise ValueError(
            "{} is executed by the Python 3.11 policy worker, not the local search factory".format(
                planner_display_name(algorithm)
            )
        )
    if algorithm == PLANNER_LI_ITERATIVE_OCP:
        # CasADi/IPOPT is intentionally imported only inside the Python 3.11
        # planner worker.  CARLA's Python 3.7 control process only needs the
        # mode constant and live adapter.
        from li_iterative_planner import LightweightIterativeParkingPlanner

        planner_cls = LightweightIterativeParkingPlanner
    else:
        planner_cls = {
            PLANNER_HYBRID_ASTAR: HybridAStarPlanner,
            PLANNER_HJBA_STAR: HJBAStarPlanner,
            PLANNER_LA3T_STAR: LA3TStarPlanner,
        }[algorithm]
    return planner_cls(
        vehicle,
        config,
        obstacle_mask,
        guide_states=guide_states,
        guide_weight=guide_weight,
        guide_free_radius_m=guide_free_radius_m,
        terminal_obstacle_mask=terminal_obstacle_mask,
    )


def _empty_states():
    return np.empty((0, 5), dtype=np.float64)


def _path_score(states, vehicle):
    states = np.asarray(states, dtype=np.float64)
    if len(states) < 2:
        return float("inf")
    metrics = path_quality_metrics(states, vehicle)
    return (
        float(metrics["path_length_m"])
        + 6.0 * float(metrics["gear_switches"])
        + 0.012 * float(metrics["steering_total_variation_deg"])
        + 0.10 * float(metrics["steering_effort_m"])
    )


def _candidate_rank(candidate, vehicle):
    """Execution-first ordering shared by the anytime candidate sets."""
    metrics = path_quality_metrics(candidate[1], vehicle)
    return (
        int(metrics["gear_switches"]),
        float(candidate[0]),
        float(metrics["steering_total_variation_deg"]),
        float(metrics["path_length_m"]),
    )


def _segment_cost(segment, initial_direction, reverse_multiplier=1.2, gear_switch_cost=3.5):
    segment = np.asarray(segment, dtype=np.float64)
    if len(segment) < 2:
        return 0.0
    distance = np.hypot(np.diff(segment[:, 0]), np.diff(segment[:, 1]))
    directions = np.asarray(segment[1:, 3], dtype=np.int8)
    cost = float(
        np.sum(distance * np.where(directions >= 0, 1.0, float(reverse_multiplier)))
    )
    prior = int(initial_direction)
    for direction in directions:
        direction = 1 if int(direction) >= 0 else -1
        if direction != prior:
            cost += float(gear_switch_cost)
        prior = direction
    return cost


def _trackable_junction(left_state, right_state, steer_step, max_jump_bins=2.5):
    """Allow a large steering reset only at a full-stop gear cusp."""
    if int(left_state[3]) != int(right_state[3]):
        return True
    allowed = max(1e-6, float(max_jump_bins) * float(steer_step))
    return abs(float(left_state[4]) - float(right_state[4])) <= allowed


@dataclass
class _BackwardNode:
    x: float
    y: float
    yaw: float
    direction: int
    steer: float
    steer_index: int
    cost: float
    parent: Optional[int]
    segment_to_parent: np.ndarray
    min_clearance_m: float


class _BackwardReachabilityTree:
    """Discrete safe BRT/target tree using inverse bicycle primitives."""

    def __init__(self, planner, start, goal, deadline, max_nodes, coarse=False):
        self.planner = planner
        self.vehicle = planner.vehicle
        self.config = planner.config
        self.collision = planner.collision
        self.start = tuple(map(float, start[:3]))
        self.goal = tuple(map(float, goal[:3]))
        self.deadline = float(deadline)
        self.max_nodes = max(1, int(max_nodes))
        self.xy_resolution = max(
            0.32 if not coarse else 0.42,
            float(self.config.xy_resolution) * (1.5 if not coarse else 2.0),
        )
        self.yaw_resolution = max(
            math.radians(8.0 if not coarse else 12.0),
            float(self.config.yaw_resolution) * (1.8 if not coarse else 2.5),
        )
        self.yaw_bins = max(1, int(round(2.0 * math.pi / self.yaw_resolution)))
        self.primitive_length = min(
            0.75,
            max(0.45, float(self.config.primitive_length) * (1.20 if not coarse else 1.45)),
        )
        self.integration_step = min(0.08, max(0.04, float(self.config.integration_step)))
        self.nodes = []

    def _key(self, x, y, yaw, direction, steer_index):
        return (
            int(round((float(x) - BEV_X_MIN) / self.xy_resolution)),
            int(round((float(y) - BEV_Y_MIN) / self.xy_resolution)),
            int(round((wrap_pi(float(yaw)) + math.pi) / self.yaw_resolution)) % self.yaw_bins,
            1 if int(direction) >= 0 else -1,
            int(steer_index),
        )

    def _inverse_segment(self, parent, direction, steer, steer_index):
        steps = max(1, int(math.ceil(self.primitive_length / self.integration_step)))
        ds = self.primitive_length / float(steps)
        x, y, yaw = float(parent.x), float(parent.y), float(parent.yaw)
        backwards = [(x, y, yaw, int(direction), float(steer))]
        curvature = math.tan(float(steer)) / float(self.vehicle.wheel_base)
        for _ in range(steps):
            signed = -float(direction) * ds
            if abs(curvature) < 1e-10:
                x += signed * math.cos(yaw)
                y += signed * math.sin(yaw)
            else:
                next_yaw = wrap_pi(yaw + signed * curvature)
                x += (math.sin(next_yaw) - math.sin(yaw)) / curvature
                y += (math.cos(yaw) - math.cos(next_yaw)) / curvature
                yaw = next_yaw
            backwards.append((x, y, yaw, int(direction), float(steer)))
        forward = np.asarray(list(reversed(backwards)), dtype=np.float64)
        forward[-1, :3] = (parent.x, parent.y, parent.yaw)
        clear, clearance = self.collision.check_poses(
            forward[:, 0], forward[:, 1], forward[:, 2]
        )
        if not clear:
            return None, float(clearance)
        return forward, float(clearance)

    def build(self):
        root_ok, root_clearance = self.collision.pose_ok(self.goal)
        if not root_ok:
            return self
        center = len(self.planner.steers) // 2
        root = _BackwardNode(
            self.goal[0],
            self.goal[1],
            wrap_pi(self.goal[2]),
            -1,
            0.0,
            center,
            0.0,
            None,
            np.asarray([[self.goal[0], self.goal[1], self.goal[2], -1, 0.0]], dtype=np.float64),
            float(root_clearance),
        )
        self.nodes = [root]
        best = {self._key(root.x, root.y, root.yaw, root.direction, root.steer_index): 0.0}
        heap = [(0.0, 0, 0)]
        counter = 0
        steer_count = len(self.planner.steers)
        root_indices = sorted(
            set(
                [
                    0,
                    max(0, center // 2),
                    center,
                    min(steer_count - 1, center + center // 2),
                    steer_count - 1,
                ]
            )
        )
        while heap and len(self.nodes) < self.max_nodes and time.perf_counter() < self.deadline:
            _, _, node_id = heapq.heappop(heap)
            parent = self.nodes[node_id]
            if parent.parent is None:
                controls = [(d, index) for d in (1, -1) for index in root_indices]
            else:
                controls = []
                same_delta = 2 if self.xy_resolution >= 0.40 else 1
                for index in range(
                    max(0, parent.steer_index - same_delta),
                    min(steer_count - 1, parent.steer_index + same_delta) + 1,
                ):
                    controls.append((parent.direction, index))
                for index in range(max(0, center - 1), min(steer_count - 1, center + 1) + 1):
                    controls.append((-parent.direction, index))
            for direction, steer_index in controls:
                if len(self.nodes) >= self.max_nodes or time.perf_counter() >= self.deadline:
                    break
                steer = float(self.planner.steers[int(steer_index)])
                segment, clearance = self._inverse_segment(
                    parent, int(direction), steer, int(steer_index)
                )
                if segment is None:
                    continue
                x, y, yaw = map(float, segment[0, :3])
                key = self._key(x, y, yaw, direction, steer_index)
                transition = self.primitive_length * (
                    1.0 if int(direction) > 0 else float(self.config.reverse_multiplier)
                )
                if int(direction) != int(parent.direction):
                    transition += float(self.config.gear_switch_cost) * float(
                        getattr(
                            self.planner,
                            "backward_gear_switch_multiplier",
                            1.0,
                        )
                    )
                transition += 0.25 * abs(steer) / max(1e-9, self.vehicle.max_steer)
                cost = float(parent.cost + transition)
                if cost + 1e-8 >= best.get(key, float("inf")):
                    continue
                best[key] = cost
                node = _BackwardNode(
                    x,
                    y,
                    yaw,
                    int(direction),
                    steer,
                    int(steer_index),
                    cost,
                    int(node_id),
                    segment,
                    min(float(clearance), float(parent.min_clearance_m)),
                )
                self.nodes.append(node)
                child_id = len(self.nodes) - 1
                counter += 1
                start_distance = math.hypot(x - self.start[0], y - self.start[1])
                start_heading = self.vehicle.min_turning_radius * angle_error(yaw, self.start[2])
                safety_bonus = min(1.0, max(0.0, float(clearance)))
                priority = cost + 0.85 * start_distance + 0.25 * start_heading - 0.20 * safety_bonus
                heapq.heappush(heap, (priority, counter, child_id))
        return self

    def path_from(self, node_id):
        node_id = int(node_id)
        if not 0 <= node_id < len(self.nodes):
            return _empty_states()
        chunks = []
        current = node_id
        first = True
        while current is not None:
            node = self.nodes[current]
            if node.parent is None:
                if first:
                    chunks.append(node.segment_to_parent)
                break
            segment = np.asarray(node.segment_to_parent, dtype=np.float64)
            chunks.append(segment if first else segment[1:])
            first = False
            current = node.parent
        if not chunks:
            return _empty_states()
        return np.concatenate(chunks, axis=0)

    def ranked_bridge_ids(self, limit=8):
        if len(self.nodes) <= 1:
            return [0] if self.nodes else []
        ranked = []
        for node_id, node in enumerate(self.nodes):
            distance = math.hypot(node.x - self.start[0], node.y - self.start[1])
            heading = self.vehicle.min_turning_radius * angle_error(node.yaw, self.start[2])
            safety = min(1.5, max(-0.5, float(node.min_clearance_m)))
            junction_steer = abs(float(node.steer)) / max(
                1e-9, float(self.vehicle.max_steer)
            )
            ranked.append(
                (
                    distance
                    + 0.35 * heading
                    + 0.05 * node.cost
                    - 0.30 * safety
                    + 0.30 * junction_steer,
                    node_id,
                )
            )
        ranked.sort()
        selected = []
        for _, node_id in ranked:
            node = self.nodes[node_id]
            if any(
                math.hypot(node.x - self.nodes[old].x, node.y - self.nodes[old].y) < 0.75
                and angle_error(node.yaw, self.nodes[old].yaw) < math.radians(15.0)
                for old in selected
            ):
                continue
            selected.append(int(node_id))
            if len(selected) >= int(limit):
                break
        if 0 not in selected:
            selected.append(0)
        return selected


class _LegacyDiscreteHJBAStarPlanner(HybridAStarPlanner):
    """Discrete-HJ reachable tube plus safe bridge A* for tight parking."""

    def _base_planner(self, budget_s, guide_states=None, guide_weight=0.0):
        config = replace(
            self.config,
            max_time_s=max(0.05, float(budget_s)),
            terminal_dock_enabled=False,
            terminal_candidate_total_time_multiplier=1.0,
        )
        return HybridAStarPlanner(
            self.vehicle,
            config,
            self.collision.obstacle,
            guide_states=guide_states,
            guide_weight=float(guide_weight),
            guide_free_radius_m=0.70,
            terminal_obstacle_mask=self.terminal_collision.obstacle,
        )

    def plan(self, start, goal, start_direction=1):
        started = time.perf_counter()
        budget = max(0.10, float(self.config.max_time_s))
        deadline = started + budget
        start = (float(start[0]), float(start[1]), wrap_pi(float(start[2])))
        goal = (float(goal[0]), float(goal[1]), wrap_pi(float(goal[2])))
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
                validation={"planner_algorithm": PLANNER_HJBA_STAR},
            )

        # Reserve a large deterministic refinement tier.  A BRT is valuable
        # only when it accelerates the executable solution; it must never
        # consume the whole live latency budget in a cluttered aisle.
        brt_deadline = min(deadline - 0.12, started + max(0.05, 0.12 * budget))
        bridge_deadline = min(deadline - 0.08, started + max(0.09, 0.20 * budget))
        brt = _BackwardReachabilityTree(
            self,
            start,
            goal,
            brt_deadline,
            max_nodes=min(1500, max(100, int(350.0 * budget))),
            coarse=budget < 1.0,
        ).build()
        brt_elapsed_s = time.perf_counter() - started
        bridge_ids = brt.ranked_bridge_ids(limit=6)
        candidates = []
        total_expansions = len(brt.nodes)
        analytic_expansions = 0
        attempted = 0
        bridge_connector_failures = 0
        bridge_trackability_failures = 0
        bridge_collision_failures = 0
        bridge_forward_failures = 0
        relaxed_root_connectors = 0
        bridge_search_ids = (
            bridge_ids if bool(np.any(self.collision.obstacle)) else []
        )
        for order, bridge_id in enumerate(bridge_search_ids):
            remaining = bridge_deadline - time.perf_counter()
            if remaining <= 0.08:
                break
            bridge = brt.nodes[bridge_id]
            tail = brt.path_from(bridge_id)
            if len(tail) == 0:
                continue
            attempts_left = max(1, min(3, len(bridge_search_ids) - order))
            bridge_budget = max(0.06, min(remaining, remaining / float(attempts_left)))
            forward_planner = self._base_planner(bridge_budget)
            attempted += 1
            center = len(forward_planner.steers) // 2
            root_direction = 1 if int(start_direction) >= 0 else -1
            root_state = np.asarray(
                [[start[0], start[1], start[2], root_direction, 0.0]],
                dtype=np.float64,
            )
            root_node = SearchNode(
                start[0],
                start[1],
                start[2],
                root_direction,
                0.0,
                center,
                0.0,
                None,
                root_state,
            )
            connector, _ = forward_planner._try_analytic(
                root_node,
                (bridge.x, bridge.y, bridge.yaw),
                enforce_steering_continuity=True,
            )
            analytic_expansions += 1
            if connector is None:
                # At the beginning of a parking manoeuvre the vehicle is
                # stationary, so it may pre-steer before applying throttle.
                # Accept the same ranked relaxed RS connector that the mature
                # Hybrid A* uses as its feasibility fallback; all poses remain
                # exact-dynamics and collision checked, and path scoring still
                # penalizes its steering transitions.
                connector, _ = forward_planner._try_analytic(
                    root_node,
                    (bridge.x, bridge.y, bridge.yaw),
                    enforce_steering_continuity=False,
                )
                analytic_expansions += 1
                if connector is not None:
                    relaxed_root_connectors += 1
            if connector is not None:
                prefix = np.concatenate((root_state, connector), axis=0)
            else:
                forward = forward_planner.plan(
                    start,
                    (bridge.x, bridge.y, bridge.yaw),
                    start_direction=start_direction,
                )
                total_expansions += int(forward.expansions)
                analytic_expansions += int(forward.analytic_expansions)
                if not forward.success or len(forward.states) == 0:
                    bridge_forward_failures += 1
                    continue
                # Hybrid A* legitimately stops inside its lattice goal
                # tolerance. Close the final centimetre-scale gap with an
                # exact connector instead of snapping two poses together.
                last = np.asarray(forward.states[-1], dtype=np.float64)
                last_node = SearchNode(
                    float(last[0]),
                    float(last[1]),
                    float(last[2]),
                    1 if int(last[3]) >= 0 else -1,
                    float(last[4]),
                    int(np.argmin(np.abs(forward_planner.steers - float(last[4])))),
                    0.0,
                    None,
                    last.reshape((1, 5)),
                )
                connector, _ = forward_planner._try_analytic(
                    last_node,
                    (bridge.x, bridge.y, bridge.yaw),
                    enforce_steering_continuity=True,
                )
                analytic_expansions += 1
                if connector is None:
                    bridge_connector_failures += 1
                    continue
                prefix = np.concatenate(
                    (np.asarray(forward.states, dtype=np.float64), connector),
                    axis=0,
                )
            steer_step = (
                abs(float(self.steers[1] - self.steers[0]))
                if len(self.steers) > 1
                else float(self.vehicle.max_steer)
            )
            if len(tail) > 1 and not _trackable_junction(
                prefix[-1],
                tail[1],
                steer_step,
                # The bridge is an explicit high-/low-level hand-off where
                # the live controller is already allowed to slow to crawl.
                # Keep rejecting a full left-to-right lock reversal, while
                # permitting the max-to-straight transition also used by the
                # mature planner's relaxed Reeds-Shepp fallback.
                max_jump_bins=4.5,
            ):
                bridge_trackability_failures += 1
                continue
            combined = np.concatenate((prefix, tail[1:]), axis=0)
            clear, clearance = self.collision.check_poses(
                combined[:, 0], combined[:, 1], combined[:, 2]
            )
            if not clear:
                bridge_collision_failures += 1
                continue
            candidates.append((_path_score(combined, self.vehicle), combined, float(clearance), bridge_id))
            bridge_quality = path_quality_metrics(combined, self.vehicle)
            if int(bridge_quality["gear_switches"]) <= 1 or len(candidates) >= 2:
                break

        best_brt_path = brt.path_from(bridge_ids[0]) if bridge_ids else _empty_states()
        bridge_elapsed_s = time.perf_counter() - started
        remaining = deadline - time.perf_counter()
        refinement = None
        if remaining > 0.08:
            guide = (
                best_brt_path
                if len(best_brt_path) and bool(np.any(self.collision.obstacle))
                else None
            )
            nearest_bridge_distance = (
                math.hypot(
                    float(brt.nodes[bridge_ids[0]].x) - start[0],
                    float(brt.nodes[bridge_ids[0]].y) - start[1],
                )
                if bridge_ids
                else float("inf")
            )
            refine_planner = self._base_planner(
                remaining,
                guide_states=guide,
                guide_weight=(
                    2.25
                    if guide is not None and nearest_bridge_distance <= 4.5
                    else 0.0
                ),
            )
            refinement = refine_planner.plan(start, goal, start_direction=start_direction)
            total_expansions += int(refinement.expansions)
            analytic_expansions += int(refinement.analytic_expansions)
            if refinement.success:
                states = np.asarray(refinement.states, dtype=np.float64)
                clear, clearance = self.collision.check_poses(states[:, 0], states[:, 1], states[:, 2])
                if clear:
                    candidates.append((_path_score(states, self.vehicle), states, float(clearance), -1))

        diagnostics = {
            "planner_algorithm": PLANNER_HJBA_STAR,
            "hj_reachability_nodes": int(len(brt.nodes)),
            "hj_bridge_attempts": int(attempted),
            "hj_successful_bridges": int(sum(1 for item in candidates if item[3] >= 0)),
            "hj_bridge_connector_failures": int(bridge_connector_failures),
            "hj_bridge_forward_failures": int(bridge_forward_failures),
            "hj_relaxed_root_connectors": int(relaxed_root_connectors),
            "hj_bridge_trackability_failures": int(bridge_trackability_failures),
            "hj_bridge_collision_failures": int(bridge_collision_failures),
            "hj_nearest_bridge_distance_m": (
                None
                if not bridge_ids
                else float(
                    math.hypot(
                        brt.nodes[bridge_ids[0]].x - start[0],
                        brt.nodes[bridge_ids[0]].y - start[1],
                    )
                )
            ),
            "hj_discretization_xy_m": float(brt.xy_resolution),
            "hj_discretization_yaw_deg": math.degrees(float(brt.yaw_resolution)),
            "hj_brt_elapsed_s": float(brt_elapsed_s),
            "hj_bridge_phase_elapsed_s": float(max(0.0, bridge_elapsed_s - brt_elapsed_s)),
            "hj_refinement_elapsed_s": float(
                0.0 if refinement is None else refinement.elapsed_s
            ),
            "parking_development": "safe BRT + bridge search + steering-continuous refinement",
        }
        if not candidates:
            partial = (
                np.asarray(refinement.states, dtype=np.float64)
                if refinement is not None and len(refinement.states)
                else best_brt_path
            )
            return PlanResult(
                False,
                "HJBA* exhausted safe BRT bridges",
                partial,
                total_expansions,
                time.perf_counter() - started,
                analytic_expansions,
                validation=diagnostics,
            )
        candidates.sort(key=lambda item: _candidate_rank(item, self.vehicle))
        score, states, clearance, bridge_id = candidates[0]
        diagnostics["selected_bridge_id"] = int(bridge_id)
        diagnostics["candidate_count"] = int(len(candidates))
        diagnostics["anytime_path_score"] = float(score)
        return PlanResult(
            True,
            "HJBA* discrete-HJ safe bridge{}".format(
                " + guided refinement" if bridge_id < 0 else ""
            ),
            states,
            total_expansions,
            time.perf_counter() - started,
            analytic_expansions,
            min_clearance_m=float(clearance),
            validation=diagnostics,
        )


class LA3TStarPlanner(HybridAStarPlanner):
    """Confidence-adaptive anytime TargetTree-RRT* for car-like parking."""

    # A parking controller pays much more for an extra D/R cusp than a pure
    # geometric RRT* cost suggests.  Bias both the target tree and forward
    # tree toward one-cusp solutions before comparing their metric length.
    backward_gear_switch_multiplier = 2.0
    rrt_gear_switch_multiplier = 2.0

    def _base_planner(self, budget_s, guide_states=None, guide_weight=0.0):
        config = replace(
            self.config,
            max_time_s=max(0.05, float(budget_s)),
            terminal_dock_enabled=False,
            terminal_candidate_total_time_multiplier=1.0,
        )
        return HybridAStarPlanner(
            self.vehicle,
            config,
            self.collision.obstacle,
            guide_states=guide_states,
            guide_weight=float(guide_weight),
            guide_free_radius_m=0.85,
            terminal_obstacle_mask=self.terminal_collision.obstacle,
        )

    def _holonomic_corridor(self, start, goal):
        heuristic = HolonomicHeuristic(
            self.collision.distance,
            goal,
            downsample=max(1, int(self.config.heuristic_downsample)),
            inflation=max(0.05, float(self.config.heuristic_inflation)),
        )
        row, col = heuristic._cell(start[0], start[1])
        goal_row, goal_col = heuristic._cell(goal[0], goal[1])
        cells = [(row, col)]
        seen = {(row, col)}
        motions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        for _ in range(4 * max(heuristic.cost.shape)):
            if (row, col) == (goal_row, goal_col):
                break
            choices = []
            for dr, dc in motions:
                nr, nc = row + dr, col + dc
                if nr < 0 or nr >= heuristic.cost.shape[0] or nc < 0 or nc >= heuristic.cost.shape[1]:
                    continue
                value = float(heuristic.cost[nr, nc])
                if math.isfinite(value):
                    choices.append((value, nr, nc))
            if not choices:
                break
            _, nr, nc = min(choices)
            if (nr, nc) in seen:
                break
            row, col = nr, nc
            seen.add((row, col))
            cells.append((row, col))
        points = [[float(start[0]), float(start[1]), float(start[2])]]
        for index, (row, col) in enumerate(cells[1:], 1):
            x = BEV_X_MAX - (float(row) + 0.5) * heuristic.resolution
            y = BEV_Y_MIN + (float(col) + 0.5) * heuristic.resolution
            previous = points[-1]
            yaw = math.atan2(y - previous[1], x - previous[0])
            points.append([x, y, yaw])
        points.append([float(goal[0]), float(goal[1]), float(goal[2])])
        return np.asarray(points, dtype=np.float64)

    @staticmethod
    def _rrt_reconstruct(nodes, node_id):
        return HybridAStarPlanner._reconstruct(nodes, int(node_id))

    def _sample(self, rng, corridor, target_tree, learned_ratio, incumbent, start, goal):
        draw = float(rng.uniform())
        if draw < learned_ratio and len(corridor):
            index = int(rng.randint(0, len(corridor)))
            base = corridor[index]
            confidence = max(0.0, min(1.0, (learned_ratio - 0.10) / 0.80))
            sigma = 0.25 + 0.75 * (1.0 - confidence)
            sampled_yaw = float(
                base[2]
                + (math.pi if float(rng.uniform()) < 0.50 else 0.0)
                + rng.normal(0.0, math.radians(12.0 + 28.0 * (1.0 - confidence)))
            )
            return (
                float(base[0] + rng.normal(0.0, sigma)),
                float(base[1] + rng.normal(0.0, sigma)),
                wrap_pi(sampled_yaw),
                "learned",
            )
        if draw < learned_ratio + 0.20 and target_tree.nodes:
            node = target_tree.nodes[int(rng.randint(0, len(target_tree.nodes)))]
            return (float(node.x), float(node.y), float(node.yaw), "target")
        if incumbent is not None:
            c_best = max(
                math.hypot(goal[0] - start[0], goal[1] - start[1]) + 1e-3,
                float(incumbent[0]),
            )
            c_min = math.hypot(goal[0] - start[0], goal[1] - start[1])
            a = 0.5 * c_best
            b = 0.5 * math.sqrt(max(0.05, c_best * c_best - c_min * c_min))
            radius = math.sqrt(float(rng.uniform()))
            theta = float(rng.uniform(-math.pi, math.pi))
            local_x, local_y = a * radius * math.cos(theta), b * radius * math.sin(theta)
            axis = math.atan2(goal[1] - start[1], goal[0] - start[0])
            c, s = math.cos(axis), math.sin(axis)
            mid_x, mid_y = 0.5 * (start[0] + goal[0]), 0.5 * (start[1] + goal[1])
            return (
                float(mid_x + c * local_x - s * local_y),
                float(mid_y + s * local_x + c * local_y),
                wrap_pi(axis + float(rng.normal(0.0, math.radians(30.0)))),
                "informed",
            )
        margin = 0.5 * max(float(self.vehicle.length), float(self.vehicle.width))
        return (
            float(rng.uniform(BEV_X_MIN + margin, BEV_X_MAX - margin)),
            float(rng.uniform(BEV_Y_MIN + margin, BEV_Y_MAX - margin)),
            float(rng.uniform(-math.pi, math.pi)),
            "uniform",
        )

    def _try_target_connection(self, nodes, node_id, target_tree, shortlist=4):
        node = nodes[int(node_id)]
        ranked = []
        for target_id, target in enumerate(target_tree.nodes):
            distance = math.hypot(node.x - target.x, node.y - target.y)
            heading = self.vehicle.min_turning_radius * angle_error(node.yaw, target.yaw)
            ranked.append((distance + 0.35 * heading, distance, target_id))
        ranked.sort()
        analytic_count = 0
        candidates = []
        for _, distance, target_id in ranked[: max(1, int(shortlist))]:
            if distance > max(5.5, float(self.config.relaxed_analytic_distance)):
                continue
            target = target_tree.nodes[target_id]
            connector, _ = self._try_analytic(node, (target.x, target.y, target.yaw), enforce_steering_continuity=False)
            analytic_count += 1
            if connector is None:
                continue
            prefix = self._rrt_reconstruct(nodes, node_id)
            suffix = target_tree.path_from(target_id)
            steer_step = (
                abs(float(self.steers[1] - self.steers[0]))
                if len(self.steers) > 1
                else float(self.vehicle.max_steer)
            )
            if len(suffix) > 1 and not _trackable_junction(
                connector[-1],
                suffix[1],
                steer_step,
            ):
                continue
            combined = np.concatenate((prefix, connector, suffix[1:]), axis=0)
            clear, clearance = self.collision.check_poses(
                combined[:, 0], combined[:, 1], combined[:, 2]
            )
            if clear:
                candidates.append((_path_score(combined, self.vehicle), combined, float(clearance), target_id))
        return candidates, analytic_count

    def plan(self, start, goal, start_direction=1):
        started = time.perf_counter()
        budget = max(0.10, float(self.config.max_time_s))
        deadline = started + budget
        start = (float(start[0]), float(start[1]), wrap_pi(float(start[2])))
        goal = (float(goal[0]), float(goal[1]), wrap_pi(float(goal[2])))
        start_ok, _ = self.collision.pose_ok(start)
        goal_ok, _ = self.collision.pose_ok(goal)
        if not start_ok or not goal_ok:
            return PlanResult(
                False,
                "LA3T* {} pose is in collision".format("start" if not start_ok else "goal"),
                _empty_states(),
                0,
                time.perf_counter() - started,
                0,
                validation={"planner_algorithm": PLANNER_LA3T_STAR},
            )

        target_deadline = min(deadline - 0.12, started + max(0.06, 0.12 * budget))
        target_tree = _BackwardReachabilityTree(
            self,
            start,
            goal,
            target_deadline,
            max_nodes=min(1000, max(90, int(260.0 * budget))),
            coarse=True,
        ).build()
        target_tree_elapsed_s = time.perf_counter() - started
        corridor = self._holonomic_corridor(start, goal)
        corridor_clearance = []
        for point in corridor:
            ok, clearance = self.collision.pose_ok(point)
            corridor_clearance.append(float(clearance) if ok else -1.0)
        prior_confidence = float(
            np.mean(np.asarray(corridor_clearance, dtype=np.float64) > 0.05)
        ) if len(corridor_clearance) else 0.0
        alpha = 1.0 + 6.0 * prior_confidence
        beta = 1.0 + 6.0 * (1.0 - prior_confidence)

        seed = int(
            abs(
                round(1000.0 * start[0]) * 73856093
                ^ round(1000.0 * start[1]) * 19349663
                ^ round(1000.0 * goal[0]) * 83492791
                ^ round(1000.0 * goal[1]) * 2654435761
            )
        ) % (2 ** 32 - 1)
        rng = np.random.RandomState(seed)
        center = len(self.steers) // 2
        root = SearchNode(
            start[0],
            start[1],
            start[2],
            1 if int(start_direction) >= 0 else -1,
            0.0,
            center,
            0.0,
            None,
            np.asarray([[start[0], start[1], start[2], 1 if int(start_direction) >= 0 else -1, 0.0]], dtype=np.float64),
        )
        nodes = [root]
        children = [set()]
        best_keys = {self._state_key(root): 0.0}
        incumbent = None
        analytic_expansions = 0
        improvements = 0
        first_solution_s = None
        sample_counts = {"learned": 0, "target": 0, "informed": 0, "uniform": 0}

        direct, count = self._try_target_connection(nodes, 0, target_tree, shortlist=5)
        analytic_expansions += count
        if direct:
            direct.sort(key=lambda item: _candidate_rank(item, self.vehicle))
            incumbent = direct[0]
            improvements = 1
            first_solution_s = time.perf_counter() - started

        # Reserve roughly half of the wall-clock budget for the same precise,
        # steering-continuous local solver used by the mature Hybrid A*.  The
        # target tree and adaptive sampler choose a topology; they must not
        # starve the executable-path refinement on long Town05 detours.
        sampling_fraction = 0.50 if prior_confidence < 0.65 else 0.30
        sampling_deadline = started + sampling_fraction * budget
        iteration = 0
        max_iterations = min(5000, max(160, int(1500.0 * budget)))
        while time.perf_counter() < sampling_deadline and iteration < max_iterations:
            iteration += 1
            confidence = alpha / max(1e-9, alpha + beta)
            learned_ratio = min(0.70, max(0.18, 0.18 + 0.52 * confidence))
            sx, sy, syaw, source = self._sample(
                rng, corridor, target_tree, learned_ratio, incumbent, start, goal
            )
            sample_counts[source] += 1
            if not (BEV_X_MIN <= sx <= BEV_X_MAX and BEV_Y_MIN <= sy <= BEV_Y_MAX):
                if source == "learned":
                    beta += 1.0
                continue
            nearest_ids = sorted(
                range(len(nodes)),
                key=lambda index: (
                    math.hypot(nodes[index].x - sx, nodes[index].y - sy)
                    + 0.30 * self.vehicle.min_turning_radius * angle_error(nodes[index].yaw, syaw)
                ),
            )[: min(5, len(nodes))]
            best_child = None
            best_parent = None
            best_metric = float("inf")
            for parent_id in nearest_ids:
                parent = nodes[parent_id]
                directions = (parent.direction, -parent.direction)
                for direction in directions:
                    indices = self._successor_steer_indices(parent, int(direction))
                    if iteration % 11 == 0:
                        indices = sorted(set(indices + [0, center, len(self.steers) - 1]))
                    for steer_index in indices:
                        child = self._simulate(
                            parent,
                            int(direction),
                            float(self.steers[int(steer_index)]),
                            int(steer_index),
                        )
                        if child is None:
                            continue
                        metric = (
                            math.hypot(child.x - sx, child.y - sy)
                            + 0.45 * self.vehicle.min_turning_radius * angle_error(child.yaw, syaw)
                            + 0.02 * child.cost
                        )
                        if metric < best_metric:
                            best_metric = metric
                            best_child = child
                            best_parent = parent_id
            if best_child is None:
                if source == "learned":
                    beta += 1.0
                continue
            parent_before_rewire = nodes[int(best_parent)]
            if int(best_child.direction) != int(parent_before_rewire.direction):
                best_child.cost += float(self.config.gear_switch_cost) * (
                    float(self.rrt_gear_switch_multiplier) - 1.0
                )
            best_child.parent = int(best_parent)

            # RRT* choose-parent: test a few nearby nodes with exact
            # Reeds-Shepp local connections before inserting the sample.
            if iteration % 3 == 0:
                nearby = sorted(
                    range(len(nodes)),
                    key=lambda index: math.hypot(nodes[index].x - best_child.x, nodes[index].y - best_child.y),
                )[:4]
                for parent_id in nearby:
                    parent = nodes[parent_id]
                    if math.hypot(parent.x - best_child.x, parent.y - best_child.y) > 1.8:
                        continue
                    connector, _ = self._try_analytic(
                        parent,
                        (best_child.x, best_child.y, best_child.yaw),
                        enforce_steering_continuity=True,
                    )
                    analytic_expansions += 1
                    if connector is None:
                        continue
                    cost = parent.cost + _segment_cost(
                        np.vstack((parent.segment[-1:], connector)),
                        parent.direction,
                        self.config.reverse_multiplier,
                        self.config.gear_switch_cost
                        * self.rrt_gear_switch_multiplier,
                    )
                    if cost + 1e-6 < best_child.cost:
                        best_child = SearchNode(
                            float(connector[-1, 0]),
                            float(connector[-1, 1]),
                            float(connector[-1, 2]),
                            int(connector[-1, 3]),
                            float(connector[-1, 4]),
                            int(np.argmin(np.abs(self.steers - float(connector[-1, 4])))),
                            float(cost),
                            int(parent_id),
                            np.asarray(connector, dtype=np.float64),
                        )
                        best_parent = parent_id
            key = self._state_key(best_child)
            if best_child.cost + 1e-8 >= best_keys.get(key, float("inf")):
                if source == "learned":
                    beta += 0.25
                continue
            best_keys[key] = float(best_child.cost)
            nodes.append(best_child)
            children.append(set())
            new_id = len(nodes) - 1
            children[int(best_child.parent)].add(new_id)
            progress = math.hypot(best_child.x - goal[0], best_child.y - goal[1]) < math.hypot(nodes[int(best_child.parent)].x - goal[0], nodes[int(best_child.parent)].y - goal[1])
            if source == "learned":
                if progress:
                    alpha += 1.0
                else:
                    beta += 1.0

            # Limited leaf rewiring preserves exact descendant trajectories
            # while still providing the RRT* cost-improvement operation.
            if iteration % 5 == 0:
                leaf_ids = sorted(
                    [idx for idx in range(1, len(nodes) - 1) if not children[idx]],
                    key=lambda index: math.hypot(nodes[index].x - best_child.x, nodes[index].y - best_child.y),
                )[:3]
                for leaf_id in leaf_ids:
                    leaf = nodes[leaf_id]
                    if math.hypot(leaf.x - best_child.x, leaf.y - best_child.y) > 1.6:
                        continue
                    connector, _ = self._try_analytic(
                        best_child,
                        (leaf.x, leaf.y, leaf.yaw),
                        enforce_steering_continuity=True,
                    )
                    analytic_expansions += 1
                    if connector is None:
                        continue
                    cost = best_child.cost + _segment_cost(
                        np.vstack((best_child.segment[-1:], connector)),
                        best_child.direction,
                        self.config.reverse_multiplier,
                        self.config.gear_switch_cost
                        * self.rrt_gear_switch_multiplier,
                    )
                    if cost + 1e-6 < leaf.cost:
                        old_parent = leaf.parent
                        if old_parent is not None:
                            children[int(old_parent)].discard(leaf_id)
                        children[new_id].add(leaf_id)
                        leaf.parent = new_id
                        leaf.segment = np.asarray(connector, dtype=np.float64)
                        leaf.cost = float(cost)
                        leaf.direction = int(connector[-1, 3])
                        leaf.steer = float(connector[-1, 4])
                        leaf.steer_index = int(np.argmin(np.abs(self.steers - leaf.steer)))

            if iteration % 3 == 0 or progress:
                connections, count = self._try_target_connection(
                    nodes, new_id, target_tree, shortlist=4
                )
                analytic_expansions += count
                for candidate in connections:
                    if incumbent is None or _candidate_rank(
                        candidate, self.vehicle
                    ) < _candidate_rank(incumbent, self.vehicle):
                        incumbent = candidate
                        improvements += 1
                        if first_solution_s is None:
                            first_solution_s = time.perf_counter() - started

        remaining = deadline - time.perf_counter()
        sampling_elapsed_s = max(
            0.0, time.perf_counter() - started - target_tree_elapsed_s
        )
        refined = None
        guide = incumbent[1] if incumbent is not None else corridor
        if remaining > 0.08:
            incumbent_gears = None
            if incumbent is not None:
                incumbent_gears = int(
                    path_quality_metrics(incumbent[1], self.vehicle)["gear_switches"]
                )
            refine_planner = self._base_planner(
                remaining,
                guide_states=guide,
                guide_weight=(
                    3.75
                    if incumbent is not None and incumbent_gears <= 1
                    else 1.00 if incumbent is not None else 1.25
                ),
            )
            refined = refine_planner.plan(start, goal, start_direction=start_direction)
            analytic_expansions += int(refined.analytic_expansions)
            if refined.success:
                states = np.asarray(refined.states, dtype=np.float64)
                clear, clearance = self.collision.check_poses(states[:, 0], states[:, 1], states[:, 2])
                candidate = (_path_score(states, self.vehicle), states, float(clearance), -1)
                if clear and (
                    incumbent is None
                    or _candidate_rank(candidate, self.vehicle)
                    < _candidate_rank(incumbent, self.vehicle)
                ):
                    incumbent = candidate
                    improvements += 1

        final_confidence = alpha / max(1e-9, alpha + beta)
        diagnostics = {
            "planner_algorithm": PLANNER_LA3T_STAR,
            "target_tree_nodes": int(len(target_tree.nodes)),
            "rrt_nodes": int(len(nodes)),
            "rrt_iterations": int(iteration),
            "adaptive_sampling_confidence": float(final_confidence),
            "adaptive_learned_ratio": float(min(0.70, max(0.18, 0.18 + 0.52 * final_confidence))),
            "sample_counts": dict(sample_counts),
            "anytime_improvements": int(improvements),
            "first_solution_s": None if first_solution_s is None else float(first_solution_s),
            "sampling_budget_fraction": float(sampling_fraction),
            "prior_corridor_confidence": float(prior_confidence),
            "target_tree_elapsed_s": float(target_tree_elapsed_s),
            "sampling_elapsed_s": float(sampling_elapsed_s),
            "refinement_elapsed_s": float(
                0.0 if refined is None else refined.elapsed_s
            ),
            "parking_development": "target tree + adaptive corridor sampler + RRT* + guided refinement",
        }
        total_expansions = int(len(target_tree.nodes) + iteration + (0 if refined is None else refined.expansions))
        if incumbent is None:
            partial = (
                np.asarray(refined.states, dtype=np.float64)
                if refined is not None and len(refined.states)
                else self._rrt_reconstruct(nodes, len(nodes) - 1)
            )
            return PlanResult(
                False,
                "LA3T* target-tree search exhausted",
                partial,
                total_expansions,
                time.perf_counter() - started,
                analytic_expansions,
                validation=diagnostics,
            )
        score, states, clearance, source_id = incumbent
        diagnostics["anytime_path_score"] = float(score)
        diagnostics["selected_gear_switches"] = int(
            path_quality_metrics(states, self.vehicle)["gear_switches"]
        )
        diagnostics["selected_refinement"] = bool(source_id < 0)
        return PlanResult(
            True,
            "LA3T* adaptive anytime target-tree{}".format(
                " + guided refinement" if source_id < 0 else ""
            ),
            np.asarray(states, dtype=np.float64),
            total_expansions,
            time.perf_counter() - started,
            analytic_expansions,
            min_clearance_m=float(clearance),
            validation=diagnostics,
        )
