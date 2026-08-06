#!/usr/bin/env python3
"""Render epoch-34 BEV frames with the aligned future trajectory labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from la3t_neural_sampler import BEV_SIZE, unpack_epoch34_bev


DATA_ROOT = Path(r"C:\CARLA_DATA_CVT_RECORDINGS_20260705_124057")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bev-cache-dir",
        default=str(DATA_ROOT / "policy_cache" / "targetbev8_image20_widebev_act_deterministic_v3"),
    )
    parser.add_argument(
        "--label-cache-dir",
        default=str(DATA_ROOT / "policy_cache" / "la3t_neural_sampler_epoch34_v1"),
    )
    parser.add_argument("--output-dir", default="run-logs/la3t_sampler_dataset_preview")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def color_bev(bev):
    image = np.zeros((BEV_SIZE, BEV_SIZE, 3), dtype=np.uint8)
    image[:] = (18, 20, 24)
    parking = np.maximum(bev[4], bev[5]).astype(bool)
    obstacle = np.maximum(bev[2], bev[3]).astype(bool)
    target = np.maximum(bev[6], bev[7]).astype(bool)
    ego = np.maximum(bev[0], bev[1]).astype(bool)
    image[parking] = (44, 70, 50)
    image[obstacle] = (190, 54, 45)
    image[target] = (45, 190, 225)
    image[ego] = (245, 245, 245)
    return image


def pixel(point):
    x, y = float(point[0]), float(point[1])
    return (
        int(round((y + 10.0) / 20.0 * (BEV_SIZE - 1))),
        int(round((10.0 - x) / 20.0 * (BEV_SIZE - 1))),
    )


def main():
    args = parse_args()
    bev_dir = Path(args.bev_cache_dir)
    label_dir = Path(args.label_cache_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    packed = np.load(str(bev_dir / "target_bev_packed.npy"), mmap_mode="r")
    waypoints = np.load(str(label_dir / "waypoints.npy"), mmap_mode="r")
    valid = np.load(str(label_dir / "waypoint_valid.npy"), mmap_mode="r")
    indices = np.load(str(label_dir / (args.split + "_indices.npy")))
    rng = np.random.RandomState(int(args.seed))
    count = min(max(1, int(args.count)), len(indices))
    chosen = np.sort(rng.choice(indices, size=count, replace=False))
    for index in chosen:
        index = int(index)
        bev = unpack_epoch34_bev(packed[index])
        image = Image.fromarray(color_bev(bev), mode="RGB")
        draw = ImageDraw.Draw(image)
        points = [
            pixel(point)
            for point, keep in zip(waypoints[index], valid[index])
            if bool(keep)
        ]
        if len(points) > 1:
            draw.line(points, fill=(255, 220, 45), width=2)
        for order, (point, keep) in enumerate(zip(waypoints[index], valid[index])):
            if not bool(keep):
                continue
            x, y = pixel(point)
            color = (255, 135, 30) if float(point[4]) < 0.0 else (120, 255, 80)
            radius = 2 if order in (0, len(points) - 1) else 1
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        image = image.resize((600, 600), resample=Image.Resampling.NEAREST)
        image.save(output_dir / ("{}_{:06d}.png".format(args.split, index)))
    print("rendered {} samples to {}".format(count, output_dir), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
