"""Adapter for the repository's tuned Hybrid A* on identical local OGM scenes."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

from .config import SystemConfig
from .contracts import ParkingScene, wrap_pi
from .geometry import LocalSensorRenderer, PolygonCollisionWorld
from .vehicle import TeslaModel3Spec


def _ensure_legacy_script_path() -> None:
    scripts = str(Path(__file__).resolve().parents[1])
    if scripts not in sys.path:
        sys.path.insert(0, scripts)


class TunedHybridAStarBaseline:
    def __init__(
        self,
        config: SystemConfig,
        vehicle: TeslaModel3Spec,
        time_budget_s: float = 12.0,
    ):
        _ensure_legacy_script_path()
        from hybrid_astar_8ch_bev import PlannerConfig, VehicleConfig

        self.config = config
        self.vehicle = vehicle
        self.legacy_vehicle = VehicleConfig(
            length=vehicle.length_m,
            width=vehicle.width_m,
            wheel_base=vehicle.wheelbase_m,
            rear_axle_to_center=vehicle.rear_axle_to_center_m,
            safety_margin=config.shield.obstacle_margin_m,
        )
        budget = max(0.10, float(time_budget_s))
        # Exact copy of live_cvt_hybrid_astar._guided_quality_planner_config;
        # kept here so the torch training environment does not need OpenCV.
        self.planner_config = PlannerConfig(
            xy_resolution=0.20, yaw_resolution_deg=4.0,
            primitive_length=0.45, integration_step=0.05,
            steering_samples=13, max_steer_index_delta=1,
            gear_switch_steer_bins=1, reverse_multiplier=1.30,
            gear_switch_cost=5.50, steer_cost=0.28,
            steer_change_cost=1.70, proximity_distance=1.15,
            proximity_cost=1.20, heuristic_weight=1.10,
            heuristic_downsample=2, heuristic_inflation=0.30,
            nonholonomic_heuristic_radius_m=4.5,
            analytic_distance=4.5, relaxed_analytic_distance=6.5,
            analytic_interval=5, analytic_min_expansions=24,
            analytic_refine_expansions=max(1200, min(3600, int(round(300.0 * budget)))),
            analytic_steer_transition_cost=5.0,
            analytic_short_segment_m=0.85,
            analytic_short_segment_cost=3.0,
            analytic_max_steer_jump_bins=2.0,
            max_time_s=budget, max_expansions=260000,
            terminal_dock_enabled=True,
            terminal_dock_distances_m=(2.40, 1.20),
            terminal_dock_min_length_m=1.15,
            terminal_first_candidate_fraction=0.85,
            terminal_candidate_min_time_s=0.45,
        )
        self.renderer = LocalSensorRenderer(config.grid)

    def plan(self, scene: ParkingScene) -> Dict[str, object]:
        _ensure_legacy_script_path()
        from hybrid_astar_8ch_bev import HybridAStarPlanner

        world = PolygonCollisionWorld(
            scene, self.vehicle, self.config.shield.obstacle_margin_m
        )
        obstacle_mask = self.renderer.occupancy_grid(world, scene.start) > 0
        sx, sy, syaw = scene.start.pose
        gx, gy, gyaw = scene.goal_rear_pose
        dx, dy = gx - sx, gy - sy
        cosine, sine = math.cos(syaw), math.sin(syaw)
        goal_local = (
            cosine * dx + sine * dy,
            -sine * dx + cosine * dy,
            wrap_pi(gyaw - syaw),
        )
        started = time.perf_counter()
        planner = HybridAStarPlanner(
            self.legacy_vehicle, self.planner_config, obstacle_mask
        )
        result = planner.plan_with_terminal_dock(
            (0.0, 0.0, 0.0), goal_local,
            start_direction=scene.start.direction or 1,
        )
        states = np.asarray(result.states, dtype=np.float64)
        length = float(np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum()) if len(states) > 1 else 0.0
        moving = states[:, 3].astype(np.int8) if len(states) else np.empty(0, dtype=np.int8)
        switches = int(np.count_nonzero(moving[1:] != moving[:-1])) if len(moving) > 1 else 0
        return {
            "success": bool(result.success),
            "message": result.message,
            "elapsed_s": time.perf_counter() - started,
            "states": states,
            "path_length_m": length,
            "gear_switches": switches,
            "expansions": int(result.expansions),
            "analytic_expansions": int(result.analytic_expansions),
            "min_clearance_m": float(result.min_clearance_m),
        }
