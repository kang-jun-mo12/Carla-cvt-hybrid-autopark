#!/usr/bin/env python3
"""Compare selectable CARLA parking-planner benchmark CSV files."""

from __future__ import print_function

import argparse
import csv
import json
import math
import os
from collections import defaultdict


DISPLAY = {
    "hybrid_astar": "Hybrid A*",
    "hjba_star": "HJBA*",
    "la3t_star": "LA3T*",
    "li_iterative_ocp": "Li-FTHA Iterative OCP",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="+", help="One or more parking benchmark CSV files")
    parser.add_argument("--json-out", default="")
    return parser.parse_args()


def _number(row, key):
    value = row.get(key)
    if value in (None, ""):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _mean(values):
    values = [float(value) for value in values if value is not None]
    return None if not values else sum(values) / float(len(values))


def _percentile(values, percentile):
    values = sorted(float(value) for value in values if value is not None)
    if not values:
        return None
    position = (len(values) - 1) * float(percentile) / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return values[lower]
    ratio = position - lower
    return values[lower] * (1.0 - ratio) + values[upper] * ratio


def _rate(rows, predicate):
    return None if not rows else sum(1 for row in rows if predicate(row)) / float(len(rows))


def summarize(groups):
    result = {}
    for algorithm, rows in sorted(groups.items()):
        eligible = [row for row in rows if str(row.get("outcome", "")) != "cancelled"]
        success = [row for row in eligible if str(row.get("outcome", "")) == "target_success" or str(row.get("success", "0")) in ("1", "True", "true")]
        planning = [_number(row, "planner_time_s") for row in eligible]
        result[algorithm] = {
            "display_name": DISPLAY.get(algorithm, algorithm),
            "episodes": len(eligible),
            "target_success_rate": _rate(
                eligible,
                lambda row: row in success,
            ),
            "collision_rate": _rate(
                eligible,
                lambda row: str(row.get("outcome", "")) == "collision" or int(float(row.get("collision_count", 0) or 0)) > 0,
            ),
            "planner_abort_rate": _rate(
                eligible,
                lambda row: "planner" in str(row.get("termination_reason", "")).lower() and row not in success,
            ),
            "planning_time_mean_s": _mean(planning),
            "planning_time_p95_s": _percentile(planning, 95.0),
            "execution_time_mean_s": _mean(_number(row, "duration_s") for row in success),
            "path_length_mean_m": _mean(_number(row, "path_length_m") for row in success),
            "min_clearance_mean_m": _mean(_number(row, "min_clearance_m") for row in success),
            "gear_switches_mean": _mean(_number(row, "gear_switches") for row in success),
            "steering_variation_mean_deg": _mean(_number(row, "steering_total_variation_deg") for row in success),
            "position_error_mean_m": _mean(_number(row, "position_error_m") for row in success),
            "orientation_error_mean_deg": _mean(_number(row, "orientation_error_deg") for row in success),
        }
    return result


def _fmt(value, digits=3, percent=False):
    if value is None:
        return "-"
    if percent:
        return "{:.1f}%".format(100.0 * float(value))
    return ("{:0." + str(int(digits)) + "f}").format(float(value))


def markdown(summary):
    lines = [
        "| Planner | Episodes | TSR | Collision | Planner abort | Plan mean / p95 (s) | Path (m) | Clearance (m) | Gear changes | APE / AOE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for algorithm in (
        "hybrid_astar",
        "hjba_star",
        "li_iterative_ocp",
        "la3t_star",
    ):
        if algorithm not in summary:
            continue
        row = summary[algorithm]
        lines.append(
            "| {} | {} | {} | {} | {} | {} / {} | {} | {} | {} | {}m / {}deg |".format(
                row["display_name"],
                row["episodes"],
                _fmt(row["target_success_rate"], percent=True),
                _fmt(row["collision_rate"], percent=True),
                _fmt(row["planner_abort_rate"], percent=True),
                _fmt(row["planning_time_mean_s"]),
                _fmt(row["planning_time_p95_s"]),
                _fmt(row["path_length_mean_m"]),
                _fmt(row["min_clearance_mean_m"]),
                _fmt(row["gear_switches_mean"], digits=2),
                _fmt(row["position_error_mean_m"]),
                _fmt(row["orientation_error_mean_deg"]),
            )
        )
    return "\n".join(lines)


def main():
    args = parse_args()
    groups = defaultdict(list)
    for path in args.csv:
        with open(path, "r", newline="") as stream:
            for row in csv.DictReader(stream):
                algorithm = str(row.get("planner_algorithm", "") or "hybrid_astar")
                groups[algorithm].append(row)
    summary = summarize(groups)
    print(markdown(summary))
    if args.json_out:
        output = os.path.abspath(args.json_out)
        with open(output, "w") as stream:
            json.dump(summary, stream, indent=2, sort_keys=True)
        print("\nJSON: {}".format(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
