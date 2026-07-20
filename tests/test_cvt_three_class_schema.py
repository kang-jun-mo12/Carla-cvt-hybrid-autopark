#!/usr/bin/env python3
"""CPU smoke tests for legacy and pedestrian CAA-grid CVT schemas."""

import os
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from scripts.train_caa_grid_cvt_parking import (
    CAMERAS,
    CAAGridCVTParkingModel,
    ManualCVTParkingDataset,
    TrainConfig,
    compute_loss,
    load_init_checkpoint,
    normalize_target_arrays,
    train_config_from_checkpoint,
)
from scripts.infer_caa_grid_cvt_parking import decode_predictions


def synthetic_calibration(cfg):
    transforms = {
        "front": {
            "x": 2.3,
            "y": 0.0,
            "z": 0.8,
            "pitch": -20.0,
            "yaw": 0.0,
            "roll": 0.0,
        },
        "rear": {
            "x": -2.3,
            "y": 0.0,
            "z": 0.8,
            "pitch": -20.0,
            "yaw": 180.0,
            "roll": 0.0,
        },
        "left": {
            "x": 0.0,
            "y": -1.0,
            "z": 0.8,
            "pitch": -20.0,
            "yaw": -90.0,
            "roll": 0.0,
        },
        "right": {
            "x": 0.0,
            "y": 1.0,
            "z": 0.8,
            "pitch": -20.0,
            "yaw": 90.0,
            "roll": 0.0,
        },
    }
    intrinsics = {
        name: {
            "width": cfg.image_width,
            "height": cfg.image_height,
            "fov_deg": 100.0,
            "fx": 32.0,
            "fy": 32.0,
            "cx": cfg.image_width / 2.0,
            "cy": cfg.image_height / 2.0,
        }
        for name in CAMERAS
    }
    return {
        "source": "synthetic",
        "camera": {
            "width": cfg.image_width,
            "height": cfg.image_height,
            "fov": 100.0,
            "names": list(CAMERAS),
        },
        "intrinsics": intrinsics,
        "transforms": transforms,
    }


def small_config(class_names, num_classes, num_anchors, activation):
    return TrainConfig(
        image_width=64,
        image_height=48,
        output_height=32,
        output_width=32,
        query_h=4,
        query_w=4,
        d_model=24,
        heads=6,
        ffn_dim=48,
        backbone="small",
        pretrained=False,
        poly_resnet_decoder=False,
        class_names=class_names,
        num_classes=num_classes,
        num_anchors=num_anchors,
        class_activation=activation,
        amp=False,
    )


def test_legacy_promotion(cfg):
    legacy = {
        "seg_maps": np.zeros((2, 32, 32), np.uint8),
        "center_maps": np.zeros((2, 32, 32), np.float32),
        "objectness": np.zeros((1, 1, 4, 4), np.float32),
        "class_targets": np.zeros((1, 2, 4, 4), np.float32),
        "corner_targets": np.zeros((1, 8, 4, 4), np.float32),
        "visibility": np.zeros((1, 4, 4, 4), np.float32),
        "valid_mask": np.zeros((1, 1, 4, 4), np.float32),
    }
    promoted = normalize_target_arrays(legacy, cfg, "legacy_synthetic")
    assert promoted["seg_maps"].shape == (3, 32, 32)
    assert promoted["objectness"].shape == (2, 1, 4, 4)
    assert promoted["class_targets"].shape == (2, 3, 4, 4)
    assert promoted["seg_maps"][2].sum() == 0
    assert promoted["objectness"][1].sum() == 0


def test_forward_backward(cfg):
    model = CAAGridCVTParkingModel(cfg, synthetic_calibration(cfg))
    batch = {
        "images": torch.randn(1, 4, 3, 48, 64),
        "seg_maps": torch.zeros(1, 3, 32, 32),
        "center_maps": torch.zeros(1, 3, 32, 32),
        "objectness": torch.zeros(1, 2, 1, 4, 4),
        "class_targets": torch.zeros(1, 2, 3, 4, 4),
        "corner_targets": torch.zeros(1, 2, 8, 4, 4),
        "visibility": torch.zeros(1, 2, 4, 4, 4),
        "valid_mask": torch.zeros(1, 2, 1, 4, 4),
    }
    batch["seg_maps"][0, 2, 10:13, 10:13] = 1
    batch["center_maps"][0, 2, 11, 11] = 1
    batch["objectness"][0, 0, 0, 1, 1] = 1
    batch["class_targets"][0, 0, 2, 1, 1] = 1
    batch["valid_mask"][0, 0, 0, 1, 1] = 1
    batch["visibility"][0, 0, :, 1, 1] = 1
    batch["objectness"][0, 1, 0, 1, 1] = 1
    batch["class_targets"][0, 1, 1, 1, 1] = 1
    batch["valid_mask"][0, 1, 0, 1, 1] = 1
    batch["visibility"][0, 1, :, 1, 1] = 1

    outputs = model(batch)
    assert outputs["seg_logits"].shape == (1, 3, 32, 32)
    assert outputs["center_logits"].shape == (1, 3, 32, 32)
    assert outputs["poly_raw"].shape == (1, 2, 16, 4, 4)
    losses = compute_loss(outputs, batch, cfg)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert any(param.grad is not None for param in model.parameters())
    detections = decode_predictions(
        outputs["poly_raw"][0],
        cfg,
        score_threshold=0.0,
        top_k=8,
        nms_iou=0.2,
    )
    assert all(
        item["class"] in ("parking", "vehicle", "pedestrian")
        for item in detections
    )
    return outputs, losses


def test_legacy_checkpoint_transfer(cfg):
    legacy_cfg = small_config(
        "parking,vehicle",
        2,
        1,
        "sigmoid",
    )
    legacy_model = CAAGridCVTParkingModel(
        legacy_cfg,
        synthetic_calibration(legacy_cfg),
    )
    legacy_config = asdict(legacy_cfg)
    for key in ("class_names", "num_classes", "class_activation"):
        legacy_config.pop(key, None)
    checkpoint = {
        "model_state": legacy_model.state_dict(),
        "config": legacy_config,
        "calibration": synthetic_calibration(legacy_cfg),
        "epoch": 1,
    }
    detected = train_config_from_checkpoint(checkpoint)
    assert detected.num_classes == 2
    assert detected.num_anchors == 1
    assert detected.class_activation == "sigmoid"
    legacy_output = legacy_model(
        {"images": torch.randn(1, 4, 3, 48, 64)}
    )
    legacy_detections = decode_predictions(
        legacy_output["poly_raw"][0],
        detected,
        score_threshold=0.0,
        top_k=8,
        nms_iou=0.2,
    )
    assert all(
        item["class"] in ("parking", "vehicle")
        for item in legacy_detections
    )

    path = os.path.join(
        tempfile.gettempdir(),
        "cvt_legacy_to_pedestrian3_test.pt",
    )
    torch.save(checkpoint, path)
    try:
        model = CAAGridCVTParkingModel(cfg, synthetic_calibration(cfg))
        report = load_init_checkpoint(path, model, cfg)
    finally:
        if os.path.exists(path):
            os.remove(path)

    assert report["source_schema"]["num_classes"] == 2
    assert report["target_schema"]["num_classes"] == 3
    assert model.seg_head.out.weight.shape[0] == 3
    assert model.poly_head.net[2].weight.shape[0] == 32
    return report


def maybe_test_real_legacy_sample():
    manifest_path = os.environ.get("CVT_TEST_MANIFEST", "").strip()
    if not manifest_path:
        return None
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    root = Path(manifest["sessions_root"])
    names = list((manifest.get("splits") or {}).get("train") or [])
    if not names:
        raise RuntimeError("real-loader test manifest has no train samples")
    cfg = TrainConfig(
        class_names="parking,vehicle,pedestrian",
        num_classes=3,
        num_anchors=2,
        class_activation="softmax",
        pretrained=False,
    )
    item = ManualCVTParkingDataset([root / names[0]], cfg)[0]
    assert tuple(item["seg_maps"].shape) == (3, 200, 200)
    assert tuple(item["objectness"].shape) == (2, 1, 16, 16)
    assert tuple(item["class_targets"].shape) == (2, 3, 16, 16)
    assert float(item["seg_maps"][2].sum()) == 0.0
    print("REAL_LEGACY_SAMPLE_PROMOTION_OK", names[0])
    return names[0]


def main():
    torch.manual_seed(7)
    cfg = small_config(
        "parking,vehicle,pedestrian",
        3,
        2,
        "softmax",
    )
    test_legacy_promotion(cfg)
    outputs, losses = test_forward_backward(cfg)
    report = test_legacy_checkpoint_transfer(cfg)
    maybe_test_real_legacy_sample()
    print(
        "CVT_3CLASS_FORWARD_BACKWARD_OK",
        tuple(outputs["seg_logits"].shape),
        tuple(outputs["poly_raw"].shape),
        float(losses["total"].detach()),
    )
    print("LEGACY_PROMOTION_AND_TRANSFER_OK", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
