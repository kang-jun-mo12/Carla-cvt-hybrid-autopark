#!/usr/bin/env python3
"""Build future-path labels aligned to the frozen epoch-34 target BEV cache."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np

from la3t_neural_sampler import (
    BEV_CHANNELS,
    BEV_SIZE,
    REAR_AXLE_X_M,
    native_path,
    trajectory_waypoints_in_current_ego,
)


DEFAULT_ROOT = Path(r"C:\CARLA_DATA_CVT_RECORDINGS_20260705_124057")
DEFAULT_BASE = DEFAULT_ROOT / "policy_cache" / "cvt_feature_widebev_act_cvae_v2"
DEFAULT_BEV = DEFAULT_ROOT / "policy_cache" / "targetbev8_image20_widebev_act_deterministic_v3"
DEFAULT_OUTPUT = DEFAULT_ROOT / "policy_cache" / "la3t_neural_sampler_epoch34_v1"
FORMAT = "la3t_sampler_trajectory_cache_v1"


def read_json(path: Path):
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-cache-dir", default=str(DEFAULT_BASE))
    parser.add_argument("--bev-cache-dir", default=str(DEFAULT_BEV))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--waypoint-count", type=int, default=32)
    parser.add_argument("--max-path-length-m", type=float, default=20.0)
    parser.add_argument("--rear-axle-x-m", type=float, default=REAR_AXLE_X_M)
    parser.add_argument("--max-sessions", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args()


def load_session_trajectory(session):
    session_dir = Path(native_path(session["path"]))
    state_dir = session_dir / "state"
    files = sorted(state_dir.glob("*.json"))
    expected = int(session["count"])
    if len(files) != expected:
        raise RuntimeError(
            "{} state files in {}, expected {}".format(len(files), state_dir, expected)
        )
    xy = np.empty((expected, 2), dtype=np.float64)
    yaw = np.empty(expected, dtype=np.float64)
    reverse = np.empty(expected, dtype=np.bool_)
    frames = np.empty(expected, dtype=np.int32)
    for index, path in enumerate(files):
        state = read_json(path)
        pose = state["ego_pose_world"]
        xy[index, 0] = float(pose["location"]["x"])
        xy[index, 1] = float(pose["location"]["y"])
        yaw[index] = math.radians(float(pose["rotation"]["yaw"]))
        reverse[index] = bool(state.get("control", {}).get("reverse", False))
        frames[index] = int(state["frame"])
    return xy, yaw, reverse, frames


def build_sample_indices(sessions, history_size, chunk_size):
    result = {"train": [], "val": []}
    for session in sessions:
        offset = int(session["offset"])
        count = int(session["count"])
        first = offset + int(history_size) - 1
        last = offset + count - int(chunk_size)
        if last >= first:
            result[str(session["split"])].extend(range(first, last + 1))
    return {
        key: np.asarray(value, dtype=np.int32)
        for key, value in result.items()
    }


def verify(output_dir: Path, base_dir: Path, bev_dir: Path):
    metadata = read_json(output_dir / "metadata.json")
    if metadata.get("format") != FORMAT or not metadata.get("complete"):
        raise RuntimeError("incomplete LA3T label cache")
    total = int(metadata["total_frames"])
    k = int(metadata["waypoint_count"])
    waypoint = np.load(str(output_dir / "waypoints.npy"), mmap_mode="r")
    valid = np.load(str(output_dir / "waypoint_valid.npy"), mmap_mode="r")
    length = np.load(str(output_dir / "remaining_path_length_m.npy"), mmap_mode="r")
    train = np.load(str(output_dir / "train_indices.npy"), mmap_mode="r")
    val = np.load(str(output_dir / "val_indices.npy"), mmap_mode="r")
    packed = np.load(str(bev_dir / "target_bev_packed.npy"), mmap_mode="r")
    if waypoint.shape != (total, k, 5) or waypoint.dtype != np.float16:
        raise RuntimeError("bad waypoint array {} {}".format(waypoint.shape, waypoint.dtype))
    if valid.shape != (total, k) or valid.dtype != np.uint8:
        raise RuntimeError("bad valid array {} {}".format(valid.shape, valid.dtype))
    if length.shape != (total,) or length.dtype != np.float32:
        raise RuntimeError("bad length array")
    if packed.shape != (total, BEV_CHANNELS, BEV_SIZE, BEV_SIZE // 8):
        raise RuntimeError("epoch34 BEV cache does not align with labels")
    if len(np.intersect1d(np.asarray(train), np.asarray(val))):
        raise RuntimeError("train/validation frame leakage")
    selected = np.concatenate((np.asarray(train), np.asarray(val)))
    if len(selected) == 0 or not np.all(np.asarray(valid[selected]).sum(axis=1) > 0):
        raise RuntimeError("empty trajectory labels")
    sessions = read_json(base_dir / "sessions.json")
    train_session = {int(item["session_index"]) for item in sessions if item["split"] == "train"}
    val_session = {int(item["session_index"]) for item in sessions if item["split"] == "val"}
    if train_session & val_session:
        raise RuntimeError("session-level train/validation leakage")
    print(
        "verified LA3T labels frames={} train={} val={} waypoints={} source_epoch={}".format(
            total,
            len(train),
            len(val),
            k,
            metadata["source_cvt_epoch"],
        ),
        flush=True,
    )
    return metadata


def main():
    args = parse_args()
    base_dir = Path(args.base_cache_dir)
    bev_dir = Path(args.bev_cache_dir)
    output_dir = Path(args.output_dir)
    if args.verify_only:
        verify(output_dir, base_dir, bev_dir)
        return 0
    base_metadata = read_json(base_dir / "metadata.json")
    bev_metadata = read_json(bev_dir / "metadata.json")
    sessions = read_json(base_dir / "sessions.json")
    total = int(base_metadata["total_frames"])
    source_epoch = int(bev_metadata.get("image_checkpoint_epoch", -1))
    if source_epoch != 34:
        raise RuntimeError("expected frozen epoch34 cache, got epoch {}".format(source_epoch))
    packed = np.load(str(bev_dir / "target_bev_packed.npy"), mmap_mode="r")
    if packed.shape != (total, BEV_CHANNELS, BEV_SIZE, BEV_SIZE // 8):
        raise RuntimeError("bad epoch34 packed BEV shape {}".format(packed.shape))
    if args.max_sessions > 0:
        sessions = sessions[: int(args.max_sessions)]
    if output_dir.exists() and args.overwrite:
        shutil.rmtree(str(output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.json"
    if metadata_path.exists() and read_json(metadata_path).get("complete"):
        verify(output_dir, base_dir, bev_dir)
        return 0

    waypoint_count = max(2, int(args.waypoint_count))
    waypoints = np.lib.format.open_memmap(
        str(output_dir / "waypoints.npy"),
        mode="w+",
        dtype=np.float16,
        shape=(total, waypoint_count, 5),
    )
    valid = np.lib.format.open_memmap(
        str(output_dir / "waypoint_valid.npy"),
        mode="w+",
        dtype=np.uint8,
        shape=(total, waypoint_count),
    )
    remaining = np.lib.format.open_memmap(
        str(output_dir / "remaining_path_length_m.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(total,),
    )
    waypoints[:] = 0
    valid[:] = 0
    remaining[:] = 0
    started = time.time()
    processed_frames = 0
    for number, session in enumerate(sessions, 1):
        xy, yaw, reverse, frames = load_session_trajectory(session)
        offset = int(session["offset"])
        first_frame = int(session["first_frame"])
        for local_index, frame in enumerate(frames):
            global_index = offset + int(frame) - first_frame
            points, point_valid, length = trajectory_waypoints_in_current_ego(
                xy,
                yaw,
                reverse,
                local_index,
                waypoint_count=waypoint_count,
                max_path_length_m=float(args.max_path_length_m),
                rear_axle_x_m=float(args.rear_axle_x_m),
            )
            waypoints[global_index] = points.astype(np.float16)
            valid[global_index] = point_valid
            remaining[global_index] = float(length)
        processed_frames += len(frames)
        if number % 25 == 0 or number == len(sessions):
            elapsed = max(1e-6, time.time() - started)
            print(
                "trajectory labels {}/{} sessions, {} frames ({:.1f} frames/s)".format(
                    number,
                    len(sessions),
                    processed_frames,
                    processed_frames / elapsed,
                ),
                flush=True,
            )
    waypoints.flush()
    valid.flush()
    remaining.flush()

    history_size = int(base_metadata.get("history_size", 5))
    chunk_size = int(base_metadata.get("chunk_size", 10))
    indices = build_sample_indices(sessions, history_size, chunk_size)
    np.save(str(output_dir / "train_indices.npy"), indices["train"])
    np.save(str(output_dir / "val_indices.npy"), indices["val"])
    metadata = {
        "format": FORMAT,
        "complete": True,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_cache_dir": str(base_dir.resolve()),
        "bev_cache_dir": str(bev_dir.resolve()),
        "source_cvt_epoch": source_epoch,
        "source_cvt_checkpoint": bev_metadata.get("image_checkpoint", ""),
        "total_frames": total,
        "processed_frames": processed_frames,
        "processed_sessions": len(sessions),
        "total_sessions_in_source": int(base_metadata["total_sessions"]),
        "train_samples": int(len(indices["train"])),
        "val_samples": int(len(indices["val"])),
        "history_size": history_size,
        "future_margin_frames": chunk_size,
        "waypoint_count": waypoint_count,
        "waypoint_fields": ["rear_x_m", "rear_y_m", "yaw_sin", "yaw_cos", "direction"],
        "max_path_length_m": float(args.max_path_length_m),
        "rear_axle_x_m": float(args.rear_axle_x_m),
        "coordinate_frame": "current CARLA actor frame; x forward, y right",
        "split_policy": "existing epoch34 session-level train/validation split",
    }
    write_json(metadata_path, metadata)
    verify(output_dir, base_dir, bev_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
