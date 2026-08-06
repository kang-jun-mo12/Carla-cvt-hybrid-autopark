#!/usr/bin/env python3
"""Train a learned LA3T* sampling prior from the frozen epoch-34 BEV cache."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from la3t_neural_sampler import (
    FORMAT,
    LA3TNeuralSampler,
    SamplerLossWeights,
    checkpoint_payload,
    rasterize_waypoints,
    sampler_loss,
    unpack_epoch34_bev,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(r"C:\CARLA_DATA_CVT_RECORDINGS_20260705_124057")
DEFAULT_BEV_CACHE = DATA_ROOT / "policy_cache" / "targetbev8_image20_widebev_act_deterministic_v3"
DEFAULT_LABEL_CACHE = DATA_ROOT / "policy_cache" / "la3t_neural_sampler_epoch34_v1"
DEFAULT_OUTPUT = ROOT / "checkpoints" / "la3t_neural_sampler_epoch34"


def read_json(path):
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bev-cache-dir", default=str(DEFAULT_BEV_CACHE))
    parser.add_argument("--label-cache-dir", default=str(DEFAULT_LABEL_CACHE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-horizontal-flip", action="store_true")
    parser.add_argument("--resume", default="")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


class Epoch34LA3TDataset(Dataset):
    def __init__(self, bev_cache_dir, label_cache_dir, indices, augment=False, seed=42):
        self.bev_cache_dir = str(Path(bev_cache_dir))
        self.label_cache_dir = str(Path(label_cache_dir))
        self.indices = np.asarray(indices, dtype=np.int64)
        self.augment = bool(augment)
        self.seed = int(seed)
        self._packed = None
        self._waypoints = None
        self._valid = None

    def __len__(self):
        return len(self.indices)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_packed"] = None
        state["_waypoints"] = None
        state["_valid"] = None
        return state

    def _open(self):
        if self._packed is None:
            self._packed = np.load(
                str(Path(self.bev_cache_dir) / "target_bev_packed.npy"),
                mmap_mode="r",
            )
            self._waypoints = np.load(
                str(Path(self.label_cache_dir) / "waypoints.npy"),
                mmap_mode="r",
            )
            self._valid = np.load(
                str(Path(self.label_cache_dir) / "waypoint_valid.npy"),
                mmap_mode="r",
            )

    def __getitem__(self, item):
        self._open()
        index = int(self.indices[int(item)])
        bev = unpack_epoch34_bev(self._packed[index])
        waypoints = np.asarray(self._waypoints[index], dtype=np.float32).copy()
        valid = np.asarray(self._valid[index], dtype=np.uint8).copy()
        if self.augment:
            rng = np.random.RandomState(self.seed ^ index)
            if float(rng.uniform()) < 0.5:
                bev = np.ascontiguousarray(bev[:, :, ::-1])
                waypoints[:, 1] *= -1.0
                waypoints[:, 2] *= -1.0
        labels = rasterize_waypoints(waypoints, valid)
        return {
            "bev": torch.from_numpy(np.ascontiguousarray(bev)),
            "heatmap": torch.from_numpy(labels["heatmap"]),
            "class_mask": torch.from_numpy(labels["class_mask"]),
            "yaw_target": torch.from_numpy(labels["yaw_target"]),
            "direction_target": torch.from_numpy(labels["direction_target"]),
            "sample_index": torch.as_tensor(index, dtype=torch.int64),
        }


def limited_indices(indices, maximum, seed):
    indices = np.asarray(indices, dtype=np.int64)
    maximum = int(maximum)
    if maximum <= 0 or len(indices) <= maximum:
        return indices
    rng = np.random.RandomState(int(seed))
    selected = rng.choice(len(indices), size=maximum, replace=False)
    return indices[np.sort(selected)]


def build_loaders(args):
    bev_metadata = read_json(Path(args.bev_cache_dir) / "metadata.json")
    label_metadata = read_json(Path(args.label_cache_dir) / "metadata.json")
    if int(bev_metadata.get("image_checkpoint_epoch", -1)) != 34:
        raise RuntimeError("training requires the frozen epoch34 BEV cache")
    if int(label_metadata.get("source_cvt_epoch", -1)) != 34:
        raise RuntimeError("label cache was not aligned to epoch34")
    train_indices = np.load(str(Path(args.label_cache_dir) / "train_indices.npy"))
    val_indices = np.load(str(Path(args.label_cache_dir) / "val_indices.npy"))
    train_indices = limited_indices(train_indices, args.max_train_samples, args.seed)
    val_indices = limited_indices(val_indices, args.max_val_samples, args.seed + 1)
    train = Epoch34LA3TDataset(
        args.bev_cache_dir,
        args.label_cache_dir,
        train_indices,
        augment=not args.no_horizontal_flip,
        seed=args.seed,
    )
    val = Epoch34LA3TDataset(
        args.bev_cache_dir,
        args.label_cache_dir,
        val_indices,
        augment=False,
        seed=args.seed,
    )
    common = {
        "batch_size": int(args.batch_size),
        "num_workers": int(args.workers),
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": bool(int(args.workers) > 0),
    }
    generator = torch.Generator().manual_seed(int(args.seed))
    train_loader = DataLoader(train, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val, shuffle=False, **common)
    return train_loader, val_loader, label_metadata


def accumulator():
    return {
        "loss": 0.0,
        "path_bce": 0.0,
        "dice": 0.0,
        "yaw_accuracy": 0.0,
        "direction_accuracy": 0.0,
        "confidence_mae": 0.0,
        "samples": 0,
    }


def add_metrics(total, metrics, batch_size):
    batch_size = int(batch_size)
    for key in total:
        if key != "samples":
            total[key] += float(metrics[key].item()) * batch_size
    total["samples"] += batch_size


def finish_metrics(total):
    samples = max(1, int(total["samples"]))
    return {key: value / samples for key, value in total.items() if key != "samples"}


def run_epoch(model, loader, device, optimizer=None, scaler=None, amp=True):
    training = optimizer is not None
    model.train(training)
    totals = accumulator()
    for batch in loader:
        batch = {
            key: value.to(device, non_blocking=True)
            if torch.is_tensor(value)
            else value
            for key, value in batch.items()
        }
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=bool(amp and device.type == "cuda"),
            ):
                outputs = model(batch["bev"].float())
                loss, metrics = sampler_loss(outputs, batch, SamplerLossWeights())
            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
        add_metrics(totals, metrics, int(batch["bev"].shape[0]))
    return finish_metrics(totals)


def append_metrics(path, epoch, train, val, elapsed_s):
    path = Path(path)
    fields = ["epoch", "elapsed_s"] + [
        "train_" + key for key in train
    ] + ["val_" + key for key in val]
    row = {"epoch": int(epoch), "elapsed_s": float(elapsed_s)}
    row.update({"train_" + key: float(value) for key, value in train.items()})
    row.update({"val_" + key: float(value) for key, value in val.items()})
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    if args.smoke_test:
        args.epochs = 1
        args.batch_size = min(int(args.batch_size), 4)
        args.workers = 0
        args.max_train_samples = 16
        args.max_val_samples = 8
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, label_metadata = build_loaders(args)
    if len(train_loader.dataset) == 0 or len(val_loader.dataset) == 0:
        raise RuntimeError("empty train or validation split")
    model = LA3TNeuralSampler(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(args.epochs)),
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=bool(device.type == "cuda" and not args.no_amp),
    )
    first_epoch = 1
    best_dice = -1.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("format") != FORMAT:
            raise RuntimeError("not an LA3T sampler checkpoint")
        model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        first_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_dice = float(checkpoint.get("metrics", {}).get("dice", -1.0))

    config = vars(args).copy()
    config.update(
        train_samples=len(train_loader.dataset),
        val_samples=len(val_loader.dataset),
        source_cvt_epoch=int(label_metadata["source_cvt_epoch"]),
        source_bev_cache=str(Path(args.bev_cache_dir).resolve()),
        label_cache=str(Path(args.label_cache_dir).resolve()),
    )
    write_json(output_dir / "config.json", config)
    print(
        "LA3T sampler device={} train={} val={} epoch34_bev={}".format(
            device,
            len(train_loader.dataset),
            len(val_loader.dataset),
            args.bev_cache_dir,
        ),
        flush=True,
    )
    for epoch in range(first_epoch, int(args.epochs) + 1):
        started = time.time()
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            scaler=scaler,
            amp=not args.no_amp,
        )
        with torch.inference_mode():
            val_metrics = run_epoch(
                model,
                val_loader,
                device,
                optimizer=None,
                scaler=None,
                amp=not args.no_amp,
            )
        scheduler.step()
        elapsed = time.time() - started
        payload = checkpoint_payload(model, config, epoch, val_metrics)
        payload["optimizer_state"] = optimizer.state_dict()
        payload["scheduler_state"] = scheduler.state_dict()
        torch.save(payload, output_dir / "last.pt")
        if float(val_metrics["dice"]) > best_dice:
            best_dice = float(val_metrics["dice"])
            torch.save(payload, output_dir / "best.pt")
        append_metrics(output_dir / "metrics.csv", epoch, train_metrics, val_metrics, elapsed)
        print(
            "epoch={}/{} train_loss={:.4f} val_loss={:.4f} val_dice={:.4f} "
            "yaw_acc={:.3f} dir_acc={:.3f} conf_mae={:.3f} elapsed={:.1f}s".format(
                epoch,
                args.epochs,
                train_metrics["loss"],
                val_metrics["loss"],
                val_metrics["dice"],
                val_metrics["yaw_accuracy"],
                val_metrics["direction_accuracy"],
                val_metrics["confidence_mae"],
                elapsed,
            ),
            flush=True,
        )
    print("training complete best_dice={:.4f} out={}".format(best_dice, output_dir), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
