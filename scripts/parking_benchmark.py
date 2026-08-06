#!/usr/bin/env python3
"""CARLA parking episode metrics compatible with the E2E Parking benchmark.

The module intentionally has no CARLA dependency so its coordinate conversion,
classification, CSV logging, and aggregation can be unit-tested separately.
"""

from __future__ import print_function

import csv
import json
import math
import os


PROTOCOL_NAME = "E2E-Parking-v2-compatible"
DEFAULT_LATERAL_TOLERANCE_M = 0.6
DEFAULT_LONGITUDINAL_TOLERANCE_M = 1.0
DEFAULT_YAW_TOLERANCE_DEG = 10.0
DEFAULT_TIMEOUT_S = 40.0

EPISODE_FIELDS = [
    "episode_id",
    "evaluation_mode",
    "protocol",
    "start_wall_time",
    "end_wall_time",
    "start_sim_time",
    "end_sim_time",
    "start_frame",
    "end_frame",
    "model",
    "checkpoint_epoch",
    "planner_algorithm",
    "planner_kind",
    "weather",
    "target_slot_id",
    "target_source",
    "target_world_x",
    "target_world_y",
    "target_world_yaw_deg",
    "final_world_x",
    "final_world_y",
    "final_world_yaw_deg",
    "lateral_error_m",
    "longitudinal_error_m",
    "position_error_m",
    "orientation_error_deg",
    "duration_s",
    "inference_time_s",
    "planner_time_s",
    "planning_budget_s",
    "planner_expansions",
    "analytic_expansions",
    "path_length_m",
    "min_clearance_m",
    "gear_switches",
    "steering_total_variation_deg",
    "planner_diagnostics_json",
    "collision_count",
    "max_collision_impulse",
    "completed",
    "timed_out",
    "success",
    "outcome",
    "termination_reason",
    "lateral_tolerance_m",
    "longitudinal_tolerance_m",
    "yaw_tolerance_deg",
    "timeout_limit_s",
]


def wrap_degrees(value):
    return (float(value) + 180.0) % 360.0 - 180.0


def pose_from_transform(transform):
    return {
        "x": float(transform.location.x),
        "y": float(transform.location.y),
        "yaw_deg": float(transform.rotation.yaw),
    }


def local_pose_to_world(origin_pose, local_x, local_y, local_yaw_deg):
    yaw = math.radians(float(origin_pose["yaw_deg"]))
    c, s = math.cos(yaw), math.sin(yaw)
    return {
        "x": float(origin_pose["x"]) + c * float(local_x) - s * float(local_y),
        "y": float(origin_pose["y"]) + s * float(local_x) + c * float(local_y),
        "yaw_deg": wrap_degrees(float(origin_pose["yaw_deg"]) + float(local_yaw_deg)),
    }


def _mean_polygon_center(slot):
    polygon = (slot or {}).get("polygon_xy") or []
    if not polygon:
        return None
    return [
        sum(float(point[0]) for point in polygon) / float(len(polygon)),
        sum(float(point[1]) for point in polygon) / float(len(polygon)),
    ]


def target_from_slot(slot, origin_pose):
    slot = dict(slot or {})
    center = slot.get("center_xy") or _mean_polygon_center(slot)
    if center is None or len(center) < 2:
        raise ValueError("target slot has no center")
    local_yaw = float(
        slot.get(
            "yaw_ego_deg",
            slot.get("yaw_deg", 0.0),
        )
    )
    target = local_pose_to_world(
        origin_pose,
        float(center[0]),
        float(center[1]),
        local_yaw,
    )
    target["slot_id"] = str(
        slot.get(
            "id",
            slot.get("slot_id", slot.get("source", "")),
        )
    )
    target["source"] = "selected_slot"
    return target


def target_from_plan(plan, origin_pose):
    plan = dict(plan or {})
    target_slot = dict(plan.get("target_slot") or {})
    center = (
        plan.get("selected_slot_center_xy")
        or target_slot.get("center_xy")
        or _mean_polygon_center(target_slot)
    )
    if center is None or len(center) < 2:
        raise ValueError("parking plan has no selected slot center")
    local_yaw = float(
        plan.get(
            "goal_yaw_deg",
            target_slot.get(
                "yaw_ego_deg",
                target_slot.get("yaw_deg", 0.0),
            ),
        )
    )
    target = local_pose_to_world(
        origin_pose,
        float(center[0]),
        float(center[1]),
        local_yaw,
    )
    target["slot_id"] = str(
        target_slot.get(
            "id",
            target_slot.get("slot_id", target_slot.get("source", "")),
        )
    )
    target["source"] = "selected_slot+planned_yaw"
    return target


def parking_pose_errors(target_pose, final_pose):
    dx = float(final_pose["x"]) - float(target_pose["x"])
    dy = float(final_pose["y"]) - float(target_pose["y"])
    target_yaw = math.radians(float(target_pose["yaw_deg"]))
    forward_x, forward_y = math.cos(target_yaw), math.sin(target_yaw)
    lateral_x, lateral_y = -forward_y, forward_x
    return {
        "lateral_error_m": abs(dx * lateral_x + dy * lateral_y),
        "longitudinal_error_m": abs(dx * forward_x + dy * forward_y),
        "position_error_m": math.hypot(dx, dy),
        "orientation_error_deg": abs(
            wrap_degrees(float(final_pose["yaw_deg"]) - float(target_pose["yaw_deg"]))
        ),
    }


def meets_success_threshold(
    errors,
    lateral_tolerance_m=DEFAULT_LATERAL_TOLERANCE_M,
    longitudinal_tolerance_m=DEFAULT_LONGITUDINAL_TOLERANCE_M,
    yaw_tolerance_deg=DEFAULT_YAW_TOLERANCE_DEG,
):
    return bool(
        float(errors["lateral_error_m"]) <= float(lateral_tolerance_m)
        and float(errors["longitudinal_error_m"]) <= float(longitudinal_tolerance_m)
        and float(errors["orientation_error_deg"]) <= float(yaw_tolerance_deg)
    )


def classify_outcome(
    errors,
    completed,
    timed_out,
    collision_count,
    termination_reason="",
    lateral_tolerance_m=DEFAULT_LATERAL_TOLERANCE_M,
    longitudinal_tolerance_m=DEFAULT_LONGITUDINAL_TOLERANCE_M,
    yaw_tolerance_deg=DEFAULT_YAW_TOLERANCE_DEG,
):
    reason = str(termination_reason or "").lower()
    if int(collision_count) > 0:
        return False, "collision"
    if bool(timed_out):
        return False, "timeout"
    if bool(completed):
        success = meets_success_threshold(
            errors,
            lateral_tolerance_m=lateral_tolerance_m,
            longitudinal_tolerance_m=longitudinal_tolerance_m,
            yaw_tolerance_deg=yaw_tolerance_deg,
        )
        return success, "target_success" if success else "target_failure"
    if "planner" in reason:
        return False, "planner_abort"
    if "path" in reason or "deviation" in reason or "abort" in reason:
        return False, "path_abort"
    return False, "cancelled"


def _number(value, digits=6):
    if value is None or value == "":
        return ""
    return round(float(value), int(digits))


class ParkingEpisodeRecorder(object):
    """Write one row per selected-slot parking attempt."""

    def __init__(
        self,
        csv_path,
        evaluation_mode="interactive",
        lateral_tolerance_m=DEFAULT_LATERAL_TOLERANCE_M,
        longitudinal_tolerance_m=DEFAULT_LONGITUDINAL_TOLERANCE_M,
        yaw_tolerance_deg=DEFAULT_YAW_TOLERANCE_DEG,
        timeout_s=DEFAULT_TIMEOUT_S,
    ):
        self.csv_path = os.path.abspath(csv_path)
        self.evaluation_mode = str(evaluation_mode)
        self.lateral_tolerance_m = float(lateral_tolerance_m)
        self.longitudinal_tolerance_m = float(longitudinal_tolerance_m)
        self.yaw_tolerance_deg = float(yaw_tolerance_deg)
        self.timeout_s = float(timeout_s)
        self._file = open(self.csv_path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=EPISODE_FIELDS)
        self._writer.writeheader()
        self._file.flush()
        self._next_episode_id = 1
        self.active = None

    def close(self):
        if not self._file.closed:
            self._file.flush()
            self._file.close()

    def start(
        self,
        target_slot,
        origin_transform,
        start_wall_time,
        start_sim_time,
        start_frame,
        model,
        weather,
        inference_time_s=None,
        checkpoint_epoch=None,
        collision_event_index=0,
    ):
        if self.active is not None:
            raise RuntimeError("a parking benchmark episode is already active")
        origin_pose = pose_from_transform(origin_transform)
        target = target_from_slot(target_slot, origin_pose)
        self.active = {
            "episode_id": int(self._next_episode_id),
            "origin_pose": origin_pose,
            "target": target,
            "start_wall_time": float(start_wall_time),
            "start_sim_time": float(start_sim_time),
            "start_frame": int(start_frame),
            "model": str(model),
            "weather": str(weather),
            "inference_time_s": (
                None if inference_time_s is None else float(inference_time_s)
            ),
            "checkpoint_epoch": (
                "" if checkpoint_epoch is None else int(checkpoint_epoch)
            ),
            "planner_time_s": None,
            "planner_algorithm": "",
            "planner_kind": "",
            "planning_budget_s": None,
            "planner_expansions": None,
            "analytic_expansions": None,
            "path_length_m": None,
            "min_clearance_m": None,
            "gear_switches": None,
            "steering_total_variation_deg": None,
            "planner_diagnostics_json": "{}",
            "collision_event_index": int(collision_event_index),
        }
        self._next_episode_id += 1
        return int(self.active["episode_id"])

    def update_from_plan(self, plan, plan_origin_transform=None):
        if self.active is None:
            raise RuntimeError("no active parking benchmark episode")
        # A closed-loop plan is expressed in the fresh current-ego BEV.  The
        # original episode pose is correct only for the first plan; reusing it
        # makes an otherwise fixed world target drift in the audit CSV.
        plan_origin_pose = (
            self.active["origin_pose"]
            if plan_origin_transform is None
            else pose_from_transform(plan_origin_transform)
        )
        self.active["target"] = target_from_plan(
            plan,
            plan_origin_pose,
        )
        planner_time = (plan or {}).get("elapsed_s")
        self.active["planner_time_s"] = (
            None if planner_time is None else float(planner_time)
        )
        plan = dict(plan or {})
        quality = dict(plan.get("path_quality") or {})
        self.active["planner_algorithm"] = str(
            plan.get("planner_algorithm", "")
        )
        self.active["planner_kind"] = str(
            plan.get("planner_kind", "")
        )
        for key in (
            "planning_budget_s",
            "planner_expansions",
            "analytic_expansions",
            "path_length_m",
            "min_clearance_m",
        ):
            value = plan.get(key)
            self.active[key] = (
                None if value is None else float(value)
            )
        self.active["gear_switches"] = (
            None
            if quality.get("gear_switches") is None
            else int(quality["gear_switches"])
        )
        self.active["steering_total_variation_deg"] = (
            None
            if quality.get("steering_total_variation_deg") is None
            else float(quality["steering_total_variation_deg"])
        )
        self.active["planner_diagnostics_json"] = json.dumps(
            plan.get("planner_diagnostics") or {},
            sort_keys=True,
            separators=(",", ":"),
        )

    def elapsed(self, sim_time):
        if self.active is None:
            return 0.0
        return max(0.0, float(sim_time) - float(self.active["start_sim_time"]))

    def finish(
        self,
        final_transform,
        end_wall_time,
        end_sim_time,
        end_frame,
        collision_events=None,
        completed=False,
        timed_out=False,
        termination_reason="",
    ):
        if self.active is None:
            return None
        episode = self.active
        final_pose = pose_from_transform(final_transform)
        errors = parking_pose_errors(episode["target"], final_pose)
        all_events = list(collision_events or [])
        episode_events = all_events[int(episode["collision_event_index"]):]
        collision_count = len(episode_events)
        max_impulse = max(
            (float(event.get("impulse_norm", 0.0)) for event in episode_events),
            default=0.0,
        )
        success, outcome = classify_outcome(
            errors,
            completed=bool(completed),
            timed_out=bool(timed_out),
            collision_count=collision_count,
            termination_reason=termination_reason,
            lateral_tolerance_m=self.lateral_tolerance_m,
            longitudinal_tolerance_m=self.longitudinal_tolerance_m,
            yaw_tolerance_deg=self.yaw_tolerance_deg,
        )
        target = episode["target"]
        row = {
            "episode_id": int(episode["episode_id"]),
            "evaluation_mode": self.evaluation_mode,
            "protocol": PROTOCOL_NAME,
            "start_wall_time": _number(episode["start_wall_time"]),
            "end_wall_time": _number(end_wall_time),
            "start_sim_time": _number(episode["start_sim_time"]),
            "end_sim_time": _number(end_sim_time),
            "start_frame": int(episode["start_frame"]),
            "end_frame": int(end_frame),
            "model": episode["model"],
            "checkpoint_epoch": episode["checkpoint_epoch"],
            "planner_algorithm": episode["planner_algorithm"],
            "planner_kind": episode["planner_kind"],
            "weather": episode["weather"],
            "target_slot_id": target.get("slot_id", ""),
            "target_source": target.get("source", ""),
            "target_world_x": _number(target["x"]),
            "target_world_y": _number(target["y"]),
            "target_world_yaw_deg": _number(target["yaw_deg"]),
            "final_world_x": _number(final_pose["x"]),
            "final_world_y": _number(final_pose["y"]),
            "final_world_yaw_deg": _number(final_pose["yaw_deg"]),
            "lateral_error_m": _number(errors["lateral_error_m"]),
            "longitudinal_error_m": _number(errors["longitudinal_error_m"]),
            "position_error_m": _number(errors["position_error_m"]),
            "orientation_error_deg": _number(errors["orientation_error_deg"]),
            "duration_s": _number(
                max(0.0, float(end_sim_time) - float(episode["start_sim_time"]))
            ),
            "inference_time_s": _number(episode["inference_time_s"]),
            "planner_time_s": _number(episode["planner_time_s"]),
            "planning_budget_s": _number(episode["planning_budget_s"]),
            "planner_expansions": _number(
                episode["planner_expansions"], digits=0
            ),
            "analytic_expansions": _number(
                episode["analytic_expansions"], digits=0
            ),
            "path_length_m": _number(episode["path_length_m"]),
            "min_clearance_m": _number(episode["min_clearance_m"]),
            "gear_switches": _number(
                episode["gear_switches"], digits=0
            ),
            "steering_total_variation_deg": _number(
                episode["steering_total_variation_deg"]
            ),
            "planner_diagnostics_json": episode[
                "planner_diagnostics_json"
            ],
            "collision_count": int(collision_count),
            "max_collision_impulse": _number(max_impulse),
            "completed": int(bool(completed)),
            "timed_out": int(bool(timed_out)),
            "success": int(bool(success)),
            "outcome": outcome,
            "termination_reason": str(termination_reason),
            "lateral_tolerance_m": self.lateral_tolerance_m,
            "longitudinal_tolerance_m": self.longitudinal_tolerance_m,
            "yaw_tolerance_deg": self.yaw_tolerance_deg,
            "timeout_limit_s": self.timeout_s,
        }
        self._writer.writerow(row)
        self._file.flush()
        self.active = None
        return row


def _mean(rows, key, outcomes=None):
    values = []
    allowed = None if outcomes is None else set(outcomes)
    for row in rows:
        if allowed is not None and str(row.get("outcome", "")) not in allowed:
            continue
        value = row.get(key)
        if value in (None, ""):
            continue
        values.append(float(value))
    return None if not values else sum(values) / float(len(values))


def summarize_rows(rows):
    rows = list(rows)
    eligible = [
        row for row in rows
        if str(row.get("outcome", "")) != "cancelled"
    ]
    count = float(len(eligible))

    def rate(outcome):
        if count <= 0.0:
            return None
        return sum(
            1 for row in eligible
            if str(row.get("outcome", "")) == str(outcome)
        ) / count

    modes = sorted(
        set(str(row.get("evaluation_mode", "")) for row in rows)
    )
    return {
        "episodes_total": len(rows),
        "episodes_eligible": len(eligible),
        "cancelled": len(rows) - len(eligible),
        "evaluation_modes": modes,
        "tsr": rate("target_success"),
        "tfr": rate("target_failure"),
        "cr": rate("collision"),
        "tr": rate("timeout"),
        "planner_abort_rate": rate("planner_abort"),
        "path_abort_rate": rate("path_abort"),
        "ape_m": _mean(
            eligible,
            "position_error_m",
            outcomes=("target_success",),
        ),
        "aoe_deg": _mean(
            eligible,
            "orientation_error_deg",
            outcomes=("target_success",),
        ),
        "apt_s": _mean(
            eligible,
            "duration_s",
            outcomes=("target_success",),
        ),
        "ait_s": _mean(eligible, "inference_time_s"),
    }
