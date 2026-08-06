"""CARLA Python 3.7 to Python 3.11 adapter for the Li iterative OCP mode."""

from __future__ import annotations

import time


def plan_live_li_iterative(
    connection,
    prediction,
    target_slot,
    vehicle_specs,
    bev_cfg,
    **kwargs
):
    started = time.perf_counter()
    message = {
        "cmd": "li_iterative_plan",
        "prediction": prediction,
        "target_slot": target_slot,
        "vehicle_specs": dict(vehicle_specs or {}),
        "bev_cfg": dict(bev_cfg or {}),
        "max_time_s": float(kwargs.get("max_time_s", 4.0)),
        "start_direction": int(kwargs.get("start_direction", 1)),
        "forward_speed_kmh": float(kwargs.get("forward_speed_kmh", 7.5)),
        "reverse_speed_kmh": float(kwargs.get("reverse_speed_kmh", 7.5)),
        "terminal_speed_kmh": float(kwargs.get("terminal_speed_kmh", 2.8)),
        "terminal_alignment_speed_kmh": float(
            kwargs.get("terminal_alignment_speed_kmh", 2.2)
        ),
        "initial_speed_kmh": float(kwargs.get("initial_speed_kmh", 0.0)),
        "parking_boundary_polygon_xy": kwargs.get(
            "parking_boundary_polygon_xy"
        ),
        "start_pose": kwargs.get("start_pose"),
        "goal_yaw_override_deg": kwargs.get("goal_yaw_override_deg"),
        "compare_opposite_start": bool(
            kwargs.get("compare_opposite_start", True)
        ),
    }
    connection.send(message)
    result = connection.recv()
    if not isinstance(result, dict):
        return {
            "ok": False,
            "trackable": False,
            "planner_algorithm": "li_iterative_ocp",
            "planner_display_name": "Li-FTHA Iterative OCP",
            "message": "invalid Li iterative worker response",
            "path_xy": [],
        }
    result.setdefault("worker_round_trip_ms", 1000.0 * (time.perf_counter() - started))
    return result

