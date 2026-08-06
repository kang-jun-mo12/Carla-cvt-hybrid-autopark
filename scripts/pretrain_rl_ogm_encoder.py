#!/usr/bin/env python3
"""Prepare Town05 OGM geometry data and pretrain the deployment encoder."""

from __future__ import annotations

import argparse
import json
import os

from rl_ogm.pretraining import prepare_dataset, train_encoder


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default="data/rl_ogm_pretrain_town05")
    parser.add_argument("--output-dir", default="checkpoints/rl_ogm_encoder_pretrain")
    parser.add_argument("--parking-map", default="")
    parser.add_argument("--scenes", type=int, default=20000)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--mask-ratio", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.generate_only and args.train_only:
        raise ValueError("--generate-only and --train-only are mutually exclusive")
    scenes = 16 if args.smoke else int(args.scenes)
    epochs = 1 if args.smoke else int(args.epochs)
    batch_size = 4 if args.smoke else int(args.batch_size)
    workers = 1 if args.smoke else int(args.workers)
    manifest = os.path.join(args.dataset_dir, "manifest.json")
    if not args.train_only:
        manifest = str(
            prepare_dataset(
                args.dataset_dir,
                scenes=scenes,
                shard_size=min(int(args.shard_size), scenes),
                workers=workers,
                seed=args.seed,
                parking_map_path=args.parking_map,
            )
        )
    if args.generate_only:
        return 0
    best = train_encoder(
        manifest,
        args.output_dir,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=args.learning_rate,
        mask_ratio=args.mask_ratio,
        device=args.device,
        seed=args.seed,
    )
    print(json.dumps({"type": "ready_for_sac", "encoder": str(best)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
