#!/usr/bin/env python3
"""Summarize paper-protocol CARLA parking episode CSV files."""

from __future__ import print_function

import argparse
import json
import os
import sys

from parking_benchmark_metrics import (
    format_markdown_summary,
    read_episode_csv,
    summarize_rows,
)

CSV_FILENAMES = (
    "parking_benchmark_episodes.csv",
    "benchmark_episodes.csv",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="+",
        help="Episode CSV files or run directories containing benchmark CSV files.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "markdown", "json"),
        default="text",
    )
    return parser.parse_args()


def resolve_csv_paths(values):
    output = []
    for value in values:
        path = os.path.abspath(value)
        if os.path.isdir(path):
            for root, _, names in os.walk(path):
                for filename in CSV_FILENAMES:
                    if filename in names:
                        candidate = os.path.join(root, filename)
                        if candidate not in output:
                            output.append(candidate)
            continue
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        if path not in output:
            output.append(path)
    if not output:
        raise FileNotFoundError(
            "no {} found".format(" or ".join(CSV_FILENAMES))
        )
    return output


def main():
    args = parse_args()
    rows = []
    paths = resolve_csv_paths(args.paths)
    for path in paths:
        rows.extend(read_episode_csv(path))
    summary = summarize_rows(rows)
    if args.format == "json":
        print(json.dumps(summary, indent=2, sort_keys=True))
    elif args.format == "markdown":
        print(format_markdown_summary(summary))
    else:
        print("files={}".format(len(paths)))
        print("episodes={}".format(summary["episodes"]))
        for name in (
            "TSR_percent",
            "TFR_percent",
            "NTSR_percent",
            "NTFR_percent",
            "CR_percent",
            "OR_percent",
            "TR_percent",
            "APE_m",
            "AOE_deg",
            "APT_s",
            "AIT_s",
        ):
            print("{}={}".format(name, summary.get(name)))
    modes = sorted(
        set(str(row.get("evaluation_mode", "")) for row in rows)
    )
    if any(mode != "fixed_protocol" for mode in modes):
        print(
            (
                "\nWARNING: evaluation_mode={} includes interactive or "
                "non-fixed episodes; do not present it as a formal "
                "leaderboard result."
            ).format(",".join(modes))
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("[benchmark-summary-error] {}".format(exc), file=sys.stderr)
        raise
