#!/usr/bin/env python3
"""Summarize CARLA parking benchmark episode CSV files."""

from __future__ import print_function

import argparse
import csv
import json
import os
from collections import defaultdict

from parking_benchmark import summarize_rows


DEFAULT_FILENAME = "parking_benchmark_episodes.csv"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="+",
        help="Episode CSV file or a directory containing episode CSV files.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "markdown", "json"),
        default="text",
    )
    parser.add_argument(
        "--by",
        choices=("none", "weather", "model"),
        default="none",
        help="Also show per-weather or per-model summaries.",
    )
    return parser.parse_args()


def discover_csv_files(paths):
    found = []
    for value in paths:
        path = os.path.abspath(value)
        if os.path.isfile(path):
            found.append(path)
            continue
        if not os.path.isdir(path):
            raise FileNotFoundError(path)
        direct = os.path.join(path, DEFAULT_FILENAME)
        if os.path.isfile(direct):
            found.append(direct)
        for root, _, names in os.walk(path):
            if DEFAULT_FILENAME in names:
                candidate = os.path.join(root, DEFAULT_FILENAME)
                if candidate not in found:
                    found.append(candidate)
    return sorted(found)


def read_rows(paths):
    rows = []
    for path in paths:
        with open(path, "r", newline="") as handle:
            for row in csv.DictReader(handle):
                item = dict(row)
                item["_source_csv"] = path
                rows.append(item)
    return rows


def percent(value):
    return "N/A" if value is None else "{:.2f}%".format(100.0 * float(value))


def number(value, suffix=""):
    return "N/A" if value is None else "{:.3f}{}".format(float(value), suffix)


def summary_values(summary):
    return [
        str(summary["episodes_eligible"]),
        percent(summary["tsr"]),
        percent(summary["tfr"]),
        percent(summary["cr"]),
        percent(summary["tr"]),
        number(summary["ape_m"], " m"),
        number(summary["aoe_deg"], " deg"),
        number(summary["apt_s"], " s"),
        number(summary["ait_s"], " s"),
    ]


def markdown_table(groups):
    headings = [
        "Group",
        "N",
        "TSR",
        "TFR",
        "CR",
        "TR",
        "APE",
        "AOE",
        "APT",
        "AIT",
    ]
    lines = [
        "| " + " | ".join(headings) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headings) - 1)) + "|",
    ]
    for name, summary in groups:
        lines.append(
            "| {} | {} |".format(
                name,
                " | ".join(summary_values(summary)),
            )
        )
    return "\n".join(lines)


def text_table(groups):
    lines = []
    for name, summary in groups:
        values = summary_values(summary)
        lines.append(
            (
                "{}: N={} TSR={} TFR={} CR={} TR={} "
                "APE={} AOE={} APT={} AIT={}"
            ).format(name, *values)
        )
    return "\n".join(lines)


def main():
    args = parse_args()
    files = discover_csv_files(args.paths)
    if not files:
        raise SystemExit("no {} files found".format(DEFAULT_FILENAME))
    rows = read_rows(files)
    groups = [("all", summarize_rows(rows))]
    if args.by != "none":
        grouped = defaultdict(list)
        for row in rows:
            grouped[str(row.get(args.by, ""))].append(row)
        groups.extend(
            (name or "(empty)", summarize_rows(items))
            for name, items in sorted(grouped.items())
        )

    if args.format == "json":
        print(
            json.dumps(
                {
                    "source_files": files,
                    "groups": {
                        name: summary
                        for name, summary in groups
                    },
                },
                indent=2,
                sort_keys=True,
            )
        )
    elif args.format == "markdown":
        print(markdown_table(groups))
    else:
        print(text_table(groups))

    modes = groups[0][1].get("evaluation_modes") or []
    if any(mode != "fixed_protocol" for mode in modes):
        print(
            "\nWARNING: evaluation_mode={} includes interactive or non-fixed "
            "episodes; do not present this summary as a formal leaderboard result.".format(
                ",".join(modes)
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
