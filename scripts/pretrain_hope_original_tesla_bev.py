"""Adapt HOPE's released Pygame auto-encoder to CARLA Tesla geometry.

The simulator, renderer, observation processor and network are imported from
the vendored HOPE source.  Only the vehicle constants are selected through the
``HOPE_VEHICLE_PROFILE=tesla_model3`` environment profile.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HOPE_SRC = PROJECT_ROOT / "third_party" / "HOPE" / "src"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=12_000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--initial-checkpoint",
        type=Path,
        default=HOPE_SRC / "model" / "ckpt" / "autoencoder.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "checkpoints"
        / "hope_original_tesla_20m_fast"
        / "autoencoder.pt",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples < 100:
        raise ValueError("--samples must be at least 100")
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("HOPE_VEHICLE_PROFILE", "tesla_model3")
    if os.environ["HOPE_VEHICLE_PROFILE"].strip().lower() != "tesla_model3":
        raise RuntimeError("this entry point requires HOPE_VEHICLE_PROFILE=tesla_model3")

    sys.path.insert(0, str(HOPE_SRC))
    original_cwd = Path.cwd()
    os.chdir(HOPE_SRC)
    try:
        from configs import (  # pylint: disable=import-error,import-outside-toplevel
            C_CONV,
            BEV_SIZE_METERS,
            FAST_KINEMATICS,
            LENGTH,
            OBS_H,
            OBS_W,
            SIZE_FC,
            VALID_SPEED,
            VALID_STEER,
            VEHICLE_PROFILE,
            WIDTH,
            WHEEL_BASE,
        )
        from env.car_parking_base import (  # pylint: disable=import-error,import-outside-toplevel
            CarParking,
        )
        from env.vehicle import Status  # pylint: disable=import-error,import-outside-toplevel
        from model.network import AE_Conv  # pylint: disable=import-error,import-outside-toplevel

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        environment = CarParking(render_mode="rgb_array", fps=0, verbose=False)
        rng = np.random.default_rng(args.seed)
        families = ("Normal", "Complex", "Extrem")
        images: list[np.ndarray] = []
        episode = 0
        while len(images) < args.samples:
            family = families[episode % len(families)]
            environment.set_level(family)
            observation = environment.reset()
            images.append(np.rint(observation["img"] * 255.0).astype(np.uint8))

            rollout_steps = int(rng.integers(4, 25))
            for _ in range(rollout_steps):
                action = np.asarray(
                    [
                        rng.uniform(VALID_STEER[0], VALID_STEER[1]),
                        rng.uniform(VALID_SPEED[0], VALID_SPEED[1]),
                    ],
                    dtype=np.float32,
                )
                observation, _, status, _ = environment.step(action)
                images.append(np.rint(observation["img"] * 255.0).astype(np.uint8))
                if len(images) >= args.samples or status != Status.CONTINUE:
                    break
            episode += 1
            if len(images) % 1000 < rollout_steps + 1:
                print(
                    "COLLECT {}/{} images | scenes {}".format(
                        len(images), args.samples, episode
                    ),
                    flush=True,
                )
        environment.close()

        data = np.stack(images[: args.samples], axis=0)
        order = rng.permutation(len(data))
        validation_count = min(
            len(data) - 1,
            max(100, int(round(0.10 * len(data)))),
        )
        validation_indices = order[:validation_count]
        training_indices = order[validation_count:]

        def make_loader(indices: np.ndarray, shuffle: bool) -> DataLoader:
            tensor = torch.from_numpy(data[indices]).permute(0, 3, 1, 2).float().div_(255.0)
            return DataLoader(
                TensorDataset(tensor),
                batch_size=args.batch_size,
                shuffle=shuffle,
                pin_memory=torch.cuda.is_available(),
                num_workers=0,
            )

        training_loader = make_loader(training_indices, True)
        validation_loader = make_loader(validation_indices, False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if args.initial_checkpoint and args.initial_checkpoint.exists():
            model = torch.load(
                args.initial_checkpoint.resolve(),
                map_location=device,
                weights_only=False,
            )
            print("INIT released HOPE auto-encoder: {}".format(args.initial_checkpoint))
        else:
            model = AE_Conv(
                (3, 64, 64), 3, 128, C_CONV, SIZE_FC, use_tanh=True
            ).to(device)
            print("INIT new HOPE auto-encoder")
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

        args.output = args.output.resolve()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        best_loss = float("inf")
        for epoch in range(1, args.epochs + 1):
            model.train()
            training_loss = 0.0
            training_items = 0
            for (batch,) in training_loader:
                batch = batch.to(device, non_blocking=True)
                reconstructed = model(batch)
                loss = F.mse_loss(reconstructed, batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                training_loss += float(loss.detach()) * len(batch)
                training_items += len(batch)

            model.eval()
            validation_loss = 0.0
            validation_items = 0
            with torch.no_grad():
                for (batch,) in validation_loader:
                    batch = batch.to(device, non_blocking=True)
                    loss = F.mse_loss(model(batch), batch)
                    validation_loss += float(loss) * len(batch)
                    validation_items += len(batch)
            training_loss /= max(1, training_items)
            validation_loss /= max(1, validation_items)
            if validation_loss < best_loss:
                best_loss = validation_loss
                torch.save(model, args.output)
            print(
                "AE epoch {:02d}/{:02d} | train {:.7f} | validation {:.7f} | best {:.7f}".format(
                    epoch,
                    args.epochs,
                    training_loss,
                    validation_loss,
                    best_loss,
                ),
                flush=True,
            )

        manifest = {
            "source": "HOPE original Tactics2D/Pygame renderer",
            "vehicle_profile": VEHICLE_PROFILE,
            "length_m": LENGTH,
            "width_m": WIDTH,
            "wheelbase_m": WHEEL_BASE,
            "maximum_steering_rad": VALID_STEER[-1],
            "bev_width_m": BEV_SIZE_METERS,
            "bev_height_m": BEV_SIZE_METERS,
            "bev_raw_shape": [OBS_W, OBS_H, 3],
            "bev_policy_shape": [64, 64, 3],
            "bev_policy_resolution_m_per_cell": BEV_SIZE_METERS / 64.0,
            "fast_ego_render": environment.fast_ego_render,
            "fast_kinematics": FAST_KINEMATICS,
            "samples": args.samples,
            "epochs": args.epochs,
            "best_validation_mse": best_loss,
            "initial_checkpoint": str(args.initial_checkpoint.resolve()),
            "output": str(args.output),
        }
        args.output.with_suffix(".json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        print("SAVED {}".format(args.output), flush=True)
    finally:
        os.chdir(original_cwd)


if __name__ == "__main__":
    main()
