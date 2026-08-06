#!/usr/bin/env python3
"""Paper-compatible closed-loop parking metrics and CSV aggregation.

The metric definitions follow the E2E Parking Dataset v2 benchmark:

* target success: lateral error <= 0.6 m, longitudinal error <= 1.0 m,
  and orientation error <= 10 degrees;
* collision and timeout are episode-level outcomes;
* APE/AOE/APT are averaged over target-success episodes;
* AIT is the mean neural-network inference time per request.

This module deliberately has no CARLA dependency so that metric calculations
and result aggregation can be unit-tested in a regular Python environment.
"""

from __future__ import print_function

import csv
import json
import math
import os
from collections import Counter, defaultdict


PROTOCOL_NAME = "e2e-parking-v2-compatible"
DEFAULT_LATERAL_TOLERANCE_M = 0.6
DEFAULT_LONGITUDINAL_TOLERANCE_M = 1.0
DEFAULT_ORIENTATION_TOLERANCE_DEG = 10.0
DEFAULT_TIMEOUT_S = 40.0

STANDARD_OUTCOMES = (
    "target_success",
    "target_failure",
    "non_target_success",
    "non_target_failure",
    "collision",
    "outbound",
    "timeout",
)

EPISODE_FIELDS = (
    "protocol",
    "evaluation_mode",
    "episode_id",
    "repeat_index",
    "weather",
    "target_slot_id",
    "initial_pose_name",
    "scene_seed",
    "start_frame",
    "end_frame",
    "start_sim_time_s",
    "end_sim_time_s",
    "duration_s",
    "target_x",
    "target_y",
    "target_yaw_deg",
    "final_x",
    "final_y",
    "final_yaw_deg",
    "nearest_slot_id",
    "nearest_slot_position_error_m",
    "lateral_error_m",
    "longitudinal_error_m",
    "position_error_m",
    "orientation_error_deg",
    "inference_time_s",
    "planner_time_s",
    "planner_algorithm",
    "planner_kind",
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
    "outcome",
    "success",
    "termination_reason",
    "model_label",
    "checkpoint",
    "checkpoint_epoch",
    "checkpoint_val_loss",
    "carla_version",
    "map_name",
)


def wrap_degrees(value):
    """Wrap an angle to [-180, 180)."""
    return (float(value) + 180.0) % 360.0 - 180.0


def orientation_error_deg(actual_yaw_deg, target_yaw_deg):
    return abs(wrap_degrees(float(actual_yaw_deg) - float(target_yaw_deg)))


def pose_errors(final_x, final_y, final_yaw_deg, target_x, target_y, target_yaw_deg):
    """Return lateral, longitudinal, Euclidean and orientation target errors."""
    dx = float(final_x) - float(target_x)
    dy = float(final_y) - float(target_y)
    yaw = math.radians(float(target_yaw_deg))
    forward_x = math.cos(yaw)
    forward_y = math.sin(yaw)
    right_x = -forward_y
    right_y = forward_x
    longitudinal = abs(dx * forward_x + dy * forward_y)
    lateral = abs(dx * right_x + dy * right_y)
    return {
        "lateral_error_m": float(lateral),
        "longitudinal_error_m": float(longitudinal),
        "position_error_m": float(math.hypot(dx, dy)),
        "orientation_error_deg": float(
            orientation_error_deg(final_yaw_deg, target_yaw_deg)
        ),
    }


def within_success_tolerance(
    errors,
    lateral_tolerance_m=DEFAULT_LATERAL_TOLERANCE_M,
    longitudinal_tolerance_m=DEFAULT_LONGITUDINAL_TOLERANCE_M,
    orientation_tolerance_deg=DEFAULT_ORIENTATION_TOLERANCE_DEG,
):
    return bool(
        float(errors["lateral_error_m"]) <= float(lateral_tolerance_m)
        and float(errors["longitudinal_error_m"]) <= float(longitudinal_tolerance_m)
        and float(errors["orientation_error_deg"]) <= float(orientation_tolerance_deg)
    )


def classify_outcome(
    target_errors,
    nearest_slot_is_target=True,
    nearest_slot_errors=None,
    collision_count=0,
    outbound=False,
    timed_out=False,
    lateral_tolerance_m=DEFAULT_LATERAL_TOLERANCE_M,
    longitudinal_tolerance_m=DEFAULT_LONGITUDINAL_TOLERANCE_M,
    orientation_tolerance_deg=DEFAULT_ORIENTATION_TOLERANCE_DEG,
):
    """Classify one episode into the mutually exclusive benchmark outcomes."""
    if int(collision_count) > 0:
        return "collision"
    if bool(outbound):
        return "outbound"
    if bool(timed_out):
        return "timeout"
    if bool(nearest_slot_is_target):
        return (
            "target_success"
            if within_success_tolerance(
                target_errors,
                lateral_tolerance_m,
                longitudinal_tolerance_m,
                orientation_tolerance_deg,
            )
            else "target_failure"
        )
    if nearest_slot_errors is None:
        return "timeout"
    return (
        "non_target_success"
        if within_success_tolerance(
            nearest_slot_errors,
            lateral_tolerance_m,
            longitudinal_tolerance_m,
            orientation_tolerance_deg,
        )
        else "non_target_failure"
    )


def _as_float(value, default=None):
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _mean(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return None
    return float(sum(values) / float(len(values)))


def _rate(count, total):
    if total <= 0:
        return None
    return 100.0 * float(count) / float(total)


def write_episode_csv(path, rows):
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in EPISODE_FIELDS})


def append_episode_csv(path, row):
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    needs_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=EPISODE_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in EPISODE_FIELDS})


def read_episode_csv(path):
    with open(path, "r", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize_rows(rows):
    """Aggregate standard metrics globally and by weather."""
    rows = list(rows)
    outcomes = Counter(str(row.get("outcome", "")) for row in rows)
    target_successes = [
        row for row in rows if str(row.get("outcome", "")) == "target_success"
    ]
    inference_values = [
        _as_float(row.get("inference_time_s"))
        for row in rows
        if _as_float(row.get("inference_time_s")) is not None
    ]
    total = len(rows)
    summary = {
        "protocol": (
            str(rows[0].get("protocol", PROTOCOL_NAME))
            if rows
            else PROTOCOL_NAME
        ),
        "episodes": total,
        "counts": {name: int(outcomes.get(name, 0)) for name in STANDARD_OUTCOMES},
        "TSR_percent": _rate(outcomes.get("target_success", 0), total),
        "TFR_percent": _rate(outcomes.get("target_failure", 0), total),
        "NTSR_percent": _rate(outcomes.get("non_target_success", 0), total),
        "NTFR_percent": _rate(outcomes.get("non_target_failure", 0), total),
        "CR_percent": _rate(outcomes.get("collision", 0), total),
        "OR_percent": _rate(outcomes.get("outbound", 0), total),
        "TR_percent": _rate(outcomes.get("timeout", 0), total),
        "APE_m": _mean(
            [_as_float(row.get("position_error_m")) for row in target_successes]
        ),
        "AOE_deg": _mean(
            [_as_float(row.get("orientation_error_deg")) for row in target_successes]
        ),
        "APT_s": _mean(
            [_as_float(row.get("duration_s")) for row in target_successes]
        ),
        "AIT_s": _mean(inference_values),
    }
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row.get("weather", "unknown"))].append(row)
    summary["by_weather"] = {
        name: {
            key: value
            for key, value in summarize_rows(group_rows).items()
            if key != "by_weather"
        }
        for name, group_rows in sorted(grouped.items())
        if len(grouped) > 1
    }
    return summary


def format_markdown_summary(summary):
    def value(name, digits=3, suffix=""):
        raw = summary.get(name)
        if raw is None:
            return "N/A"
        return ("{0:." + str(int(digits)) + "f}" + suffix).format(float(raw))

    lines = [
        "| Episodes | TSR | TFR | NTSR | NTFR | CR | OR | TR | APE | AOE | APT | AIT |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| {episodes} | {tsr} | {tfr} | {ntsr} | {ntfr} | {cr} | {orate} | {tr} | {ape} | {aoe} | {apt} | {ait} |".format(
            episodes=int(summary.get("episodes", 0)),
            tsr=value("TSR_percent", 2, "%"),
            tfr=value("TFR_percent", 2, "%"),
            ntsr=value("NTSR_percent", 2, "%"),
            ntfr=value("NTFR_percent", 2, "%"),
            cr=value("CR_percent", 2, "%"),
            orate=value("OR_percent", 2, "%"),
            tr=value("TR_percent", 2, "%"),
            ape=value("APE_m", 3, " m"),
            aoe=value("AOE_deg", 3, "°"),
            apt=value("APT_s", 3, " s"),
            ait=value("AIT_s", 3, " s"),
        ),
    ]
    return "\n".join(lines)


def write_summary_json(path, summary):
    with open(path, "w") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
