"""Pretrain the semantic BEV encoder before SAC optimization."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .bev_dataset import HOPESemanticBEVDataset
from .config import SystemConfig
from .semantic_autoencoder import SEMANTIC_CLASS_NAMES, SemanticBEVAutoencoder
from .vehicle import TeslaModel3Spec


def evaluate(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    loss_sum, correct, pixels = 0.0, 0, 0
    with torch.inference_mode():
        for bev, labels in loader:
            bev = bev.to(device)
            labels = labels.to(device, dtype=torch.long)
            logits = model(bev)
            loss_sum += float(criterion(logits, labels)) * len(bev)
            prediction = logits.argmax(dim=1)
            correct += int((prediction == labels).sum())
            pixels += labels.numel()
    return loss_sum / max(1, len(loader.dataset)), correct / float(max(1, pixels))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="checkpoints/hope_procedural_carla_bev_pretrain")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-samples", type=int, default=20_000)
    parser.add_argument("--validation-samples", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("enhanced", "reference"), default="enhanced")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    config = SystemConfig.reference() if args.mode == "reference" else SystemConfig()
    vehicle = TeslaModel3Spec()
    train_data = HOPESemanticBEVDataset(
        config, vehicle, args.train_samples, args.seed, split="train",
        cache_samples=args.workers == 0,
    )
    validation_data = HOPESemanticBEVDataset(
        config, vehicle, args.validation_samples, args.seed + 900_001,
        split="validation", cache_samples=args.workers == 0,
    )
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_data, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )
    model = SemanticBEVAutoencoder(
        config.network.raster_channels, config.network.token_dim, config.network.mode
    ).to(device)
    class_weights = torch.tensor((0.20, 1.0, 3.0, 2.0, 4.0, 3.0), device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1.0e-5)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    print(
        "semantic pretraining | train {:,} | validation {:,} | epochs {} | cache {}".format(
            len(train_data), len(validation_data), args.epochs,
            "enabled" if args.workers == 0 else "disabled",
        ), flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        report_interval = max(1, len(train_loader) // 10)
        for batch_index, (bev, labels) in enumerate(train_loader, start=1):
            bev = bev.to(device)
            labels = labels.to(device, dtype=torch.long)
            context = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if device.type == "cuda" else nullcontext()
            )
            with context:
                loss = criterion(model(bev), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            running += float(loss.detach()) * len(bev)
            if batch_index % report_interval == 0 or batch_index == len(train_loader):
                print(
                    "epoch {:02d}/{:02d} | batch {:>4}/{:<4} | train {:.5f}".format(
                        epoch, args.epochs, batch_index, len(train_loader),
                        running / min(len(train_data), batch_index * args.batch_size),
                    ), flush=True,
                )
        validation_loss, pixel_accuracy = evaluate(
            model, validation_loader, criterion, device
        )
        payload = {
            "encoder": model.encoder.state_dict(),
            "autoencoder": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "validation_loss": validation_loss,
            "pixel_accuracy": pixel_accuracy,
            "class_names": SEMANTIC_CLASS_NAMES,
            "mode": config.network.mode,
            "config": config.to_dict(),
        }
        torch.save(payload, output / "latest.pt")
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(payload, output / "best.pt")
        print(
            "epoch {:02d} | train {:.5f} | validation {:.5f} | pixel {:.2f}%".format(
                epoch, running / len(train_data), validation_loss,
                100.0 * pixel_accuracy,
            ), flush=True,
        )
        (output / "metrics.json").write_text(json.dumps({
            "epoch": epoch, "train_loss": running / len(train_data),
            "validation_loss": validation_loss,
            "pixel_accuracy": pixel_accuracy,
        }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
