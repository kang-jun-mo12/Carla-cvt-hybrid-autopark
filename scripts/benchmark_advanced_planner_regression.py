#!/usr/bin/env python3
"""Deterministic geometry regression for the selectable parking planners.

This is intentionally independent of CARLA rendering and CVT latency.  It
uses the production Tesla footprint, collision checker and terminal dock so
planner tuning can be repeated quickly before the closed-loop CARLA run.
"""

from __future__ import print_function

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from advanced_parking_planners import (
    PLANNER_HJBA_STAR,
    PLANNER_HYBRID_ASTAR,
    PLANNER_LA3T_STAR,
    PLANNER_LI_ITERATIVE_OCP,
    create_parking_planner,
    normalize_planner_algorithm,
)
from hybrid_astar_8ch_bev import (
    BEV_RESOLUTION,
    BEV_SIZE,
    BEV_X_MAX,
    BEV_Y_MIN,
    PlannerConfig,
    VehicleConfig,
    path_quality_metrics,
)


def _rectangle_mask(center, yaw, length, width):
    rows = np.arange(BEV_SIZE, dtype=np.float64)
    cols = np.arange(BEV_SIZE, dtype=np.float64)
    xs = BEV_X_MAX - (rows[:, None] + 0.5) * BEV_RESOLUTION
    ys = BEV_Y_MIN + (cols[None, :] + 0.5) * BEV_RESOLUTION
    dx = xs - float(center[0])
    dy = ys - float(center[1])
    c = math.cos(float(yaw))
    s = math.sin(float(yaw))
    local_x = c * dx + s * dy
    local_y = -s * dx + c * dy
    return (np.abs(local_x) <= 0.5 * float(length)) & (
        np.abs(local_y) <= 0.5 * float(width)
    )


def _production_config(budget_s):
    return PlannerConfig(
        max_time_s=float(budget_s),
        max_expansions=300000,
        analytic_refine_expansions=max(
            300, min(3600, int(round(450.0 * float(budget_s))))
        ),
        terminal_candidate_total_time_multiplier=1.0,
        terminal_dock_distances_m=(2.40, 1.20),
        terminal_dock_min_length_m=1.15,
        terminal_first_candidate_fraction=0.85,
        terminal_candidate_min_time_s=0.35,
    )


def _scenarios(vehicle, budget_scale):
    empty = np.zeros((BEV_SIZE, BEV_SIZE), dtype=bool)
    start = vehicle.center_to_rear(0.0, 0.0, 0.0)
    scenarios = [
        {
            "name": "open_perpendicular",
            "start": start,
            "goal": vehicle.center_to_rear(-4.0, -4.0, math.pi / 2.0),
            "obstacle": empty,
            "budget_s": 1.25 * budget_scale,
        },
        {
            "name": "open_parallel_offset",
            "start": start,
            "goal": vehicle.center_to_rear(-4.2, -4.0, 0.0),
            "obstacle": empty,
            "budget_s": 1.25 * budget_scale,
        },
    ]

    parked_pair = _rectangle_mask((-1.25, -4.0), math.pi / 2.0, 4.8, 2.05)
    parked_pair |= _rectangle_mask((-6.75, -4.0), math.pi / 2.0, 4.8, 2.05)
    scenarios.append(
        {
            "name": "bounded_perpendicular_slot",
            "start": start,
            "goal": vehicle.center_to_rear(-4.0, -4.0, math.pi / 2.0),
            "obstacle": parked_pair,
            "budget_s": 2.50 * budget_scale,
        }
    )

    aisle = parked_pair.copy()
    aisle |= _rectangle_mask((0.0, -0.4), math.radians(8.0), 4.2, 1.85)
    scenarios.append(
        {
            "name": "aisle_blocker_detour",
            "start": vehicle.center_to_rear(4.5, 3.0, math.radians(-8.0)),
            "goal": vehicle.center_to_rear(-4.0, -4.0, math.pi / 2.0),
            "obstacle": aisle,
            "budget_s": 4.00 * budget_scale,
        }
    )

    wall = _rectangle_mask((-3.0, 0.0), 0.0, 0.60, 8.0)
    scenarios.append(
        {
            "name": "long_wall_detour",
            "start": start,
            "goal": vehicle.center_to_rear(-4.6, -4.0, math.pi / 2.0),
            "obstacle": wall,
            "budget_s": 5.00 * budget_scale,
        }
    )
    return scenarios


def run(algorithms, repeats=1, budget_scale=1.0, scenario_names=None):
    vehicle = VehicleConfig(safety_margin=0.05)
    rows = []
    selected_scenarios = _scenarios(vehicle, float(budget_scale))
    if scenario_names:
        requested = set(map(str, scenario_names))
        available = {scenario["name"] for scenario in selected_scenarios}
        unknown = sorted(requested - available)
        if unknown:
            raise ValueError(
                "unknown scenario(s): {}; choose from {}".format(
                    ", ".join(unknown), ", ".join(sorted(available))
                )
            )
        selected_scenarios = [
            scenario
            for scenario in selected_scenarios
            if scenario["name"] in requested
        ]
    for scenario in selected_scenarios:
        for algorithm in algorithms:
            for repeat_index in range(int(repeats)):
                config = _production_config(scenario["budget_s"])
                total_started = time.perf_counter()
                planner = create_parking_planner(
                    algorithm,
                    vehicle,
                    replace(config),
                    scenario["obstacle"],
                )
                setup_s = time.perf_counter() - total_started
                started = time.perf_counter()
                result = planner.plan_with_terminal_dock(
                    scenario["start"],
                    scenario["goal"],
                    start_direction=1,
                )
                wall_s = time.perf_counter() - started
                total_s = time.perf_counter() - total_started
                metrics = (
                    path_quality_metrics(result.states, vehicle)
                    if result.success
                    else {}
                )
                validation = dict(result.validation or {})
                row = {
                    "scenario": scenario["name"],
                    "algorithm": algorithm,
                    "repeat": repeat_index,
                    "success": bool(result.success),
                    "elapsed_s": round(float(wall_s), 6),
                    "setup_s": round(float(setup_s), 6),
                    "planner_search_s": round(float(wall_s), 6),
                    "total_planner_stage_s": round(float(total_s), 6),
                    "path_length_m": round(float(metrics.get("path_length_m", 0.0)), 5),
                    "gear_switches": int(metrics.get("gear_switches", 0)),
                    "steering_variation_deg": round(
                        float(metrics.get("steering_total_variation_deg", 0.0)), 4
                    ),
                    "min_clearance_m": (
                        None
                        if not math.isfinite(float(result.min_clearance_m))
                        else round(float(result.min_clearance_m), 5)
                    ),
                    "message": str(result.message),
                    "diagnostics": validation,
                }
                rows.append(row)
                print(
                    "{:<28} {:<13} success={} setup={:5.3f}s search={:5.2f}s total={:5.2f}s length={:5.2f} gears={}".format(
                        scenario["name"],
                        algorithm,
                        int(result.success),
                        setup_s,
                        wall_s,
                        total_s,
                        row["path_length_m"],
                        row["gear_switches"],
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=[
            PLANNER_HYBRID_ASTAR,
            PLANNER_HJBA_STAR,
            PLANNER_LI_ITERATIVE_OCP,
        ],
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--budget-scale", type=float, default=1.0)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        help="Optional deterministic scenario names to benchmark.",
    )
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    algorithms = [normalize_planner_algorithm(item) for item in args.algorithms]
    rows = run(
        algorithms,
        repeats=max(1, args.repeats),
        budget_scale=args.budget_scale,
        scenario_names=args.scenarios,
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    failures = [row for row in rows if not row["success"]]
    print("summary: {}/{} successful".format(len(rows) - len(failures), len(rows)))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
