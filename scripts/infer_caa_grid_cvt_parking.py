#!/usr/bin/env python3
"""Run inference/visual QA for the CAA-grid CVT parking model."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from train_caa_grid_cvt_parking import (
    CAMERAS,
    CAAGridCVTParkingModel,
    ManualCVTParkingDataset,
    autocast_context,
    batch_to_device,
    compute_loss,
    effective_loss_weights,
    make_bev_xy,
    parse_class_names,
    read_manifest,
    select_device,
    train_config_from_checkpoint,
)


CLASS_NAMES = ("parking", "vehicle", "pedestrian")
CLASS_COLORS = {
    "parking": (40, 180, 90),
    "vehicle": (220, 70, 55),
    "pedestrian": (205, 55, 210),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/caa_grid_cvt_parking_v2l_resnet_decoder_ubuntu/best.pt",
    )
    parser.add_argument("--manifest", default="")
    parser.add_argument("--out-dir", default="reports/caa_grid_cvt_inference_best")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--sample-indices", default="")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--score-threshold", type=float, default=0.20)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--nms-iou", type=float, default=0.20)
    parser.add_argument("--seg-threshold", type=float, default=0.50)
    parser.add_argument("--match-iou", type=float, default=0.25)
    return parser.parse_args()


def load_checkpoint(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return torch.load(str(path), map_location="cpu", weights_only=False)


def make_cfg(checkpoint, args):
    overrides = {}
    if args.manifest:
        overrides["manifest"] = args.manifest
    cfg = train_config_from_checkpoint(checkpoint, overrides=overrides)
    cfg.batch_size = 1
    cfg.num_workers = 0
    cfg.pretrained = False
    if args.device == "cpu":
        cfg.amp = False
    return cfg


def sample_dirs_from_manifest(cfg, split, checkpoint):
    manifest_path = Path(cfg.manifest)
    if not manifest_path.exists():
        manifest_path = Path(checkpoint.get("config", {}).get("manifest", ""))
    if not manifest_path.exists():
        raise FileNotFoundError("manifest not found: {}".format(cfg.manifest))
    manifest = read_manifest(manifest_path)
    root = Path(manifest.get("sessions_root") or cfg.sessions_root)
    names = list(manifest.get("splits", {}).get(split, []))
    return [root / name for name in names]


def choose_indices(total, args):
    if args.sample_indices.strip():
        return [int(item.strip()) for item in args.sample_indices.split(",") if item.strip()]
    rng = random.Random(args.seed)
    indices = list(range(total))
    rng.shuffle(indices)
    return sorted(indices[: max(1, min(args.num_samples, total))])


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-x))


def bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = max(1e-6, area_a + area_b - inter)
    return inter / union


def corners_to_bbox(corners):
    xs = [float(p[0]) for p in corners]
    ys = [float(p[1]) for p in corners]
    return (min(xs), min(ys), max(xs), max(ys))


def nms_detections(detections, iou_threshold):
    kept = []
    by_class = {}
    for det in detections:
        by_class.setdefault(det["class"], []).append(det)
    for _, items in by_class.items():
        items = sorted(items, key=lambda item: item["score"], reverse=True)
        while items:
            best = items.pop(0)
            kept.append(best)
            items = [
                item
                for item in items
                if bbox_iou(best["bbox"], item["bbox"]) < float(iou_threshold)
            ]
    return sorted(kept, key=lambda item: item["score"], reverse=True)


def decode_predictions(poly_raw, cfg, score_threshold, top_k, nms_iou):
    class_names = parse_class_names(cfg.class_names)
    num_classes = len(class_names)
    class_end = 1 + num_classes
    corner_end = class_end + 8
    # poly_raw: [A, 1+C+8+4, H, W]
    raw = poly_raw.detach().float().cpu().numpy()
    anchors, _, h, w = raw.shape
    bev_xy = make_bev_xy(cfg).view(cfg.query_h, cfg.query_w, 2).cpu().numpy()
    detections = []
    for anchor in range(anchors):
        object_prob = sigmoid_np(raw[anchor, 0])
        class_logits = raw[anchor, 1:class_end]
        if str(cfg.class_activation).lower() == "sigmoid":
            class_prob = sigmoid_np(class_logits)
        else:
            class_prob = np.exp(
                class_logits - np.max(class_logits, axis=0, keepdims=True)
            )
            class_prob /= np.maximum(
                np.sum(class_prob, axis=0, keepdims=True),
                1e-8,
            )
        offsets = raw[anchor, class_end:corner_end]
        for row in range(h):
            for col in range(w):
                class_id = int(np.argmax(class_prob[:, row, col]))
                cls_score = float(class_prob[class_id, row, col])
                obj_score = float(object_prob[row, col])
                score = obj_score * cls_score
                if score < score_threshold:
                    continue
                center = bev_xy[row, col]
                corners = []
                flat = offsets[:, row, col]
                for idx in range(4):
                    dx = float(flat[idx * 2 + 0]) * float(cfg.offset_scale)
                    dy = float(flat[idx * 2 + 1]) * float(cfg.offset_scale)
                    corners.append([float(center[0] + dx), float(center[1] + dy)])
                class_name = class_names[class_id]
                detections.append(
                    {
                        "class": class_name,
                        "class_id": class_id,
                        "score": score,
                        "objectness": obj_score,
                        "class_prob": cls_score,
                        "cell": [int(row), int(col)],
                        "center_xy": [float(center[0]), float(center[1])],
                        "polygon_xy": corners,
                        "bbox": corners_to_bbox(corners),
                    }
                )
    detections = sorted(detections, key=lambda item: item["score"], reverse=True)
    detections = detections[: max(1, int(top_k) * 3)]
    detections = nms_detections(detections, nms_iou)
    return detections[: max(1, int(top_k))]


def decode_targets(item, cfg):
    class_names = parse_class_names(cfg.class_names)
    objectness = item["objectness"].numpy()
    class_targets = item["class_targets"].numpy()
    corner_targets = item["corner_targets"].numpy()
    valid_mask = item["valid_mask"].numpy()
    anchors, _, h, w = objectness.shape
    bev_xy = make_bev_xy(cfg).view(cfg.query_h, cfg.query_w, 2).cpu().numpy()
    detections = []
    for anchor in range(anchors):
        for row in range(h):
            for col in range(w):
                if valid_mask[anchor, 0, row, col] < 0.5:
                    continue
                class_id = int(np.argmax(class_targets[anchor, :, row, col]))
                center = bev_xy[row, col]
                flat = corner_targets[anchor, :, row, col]
                corners = []
                for idx in range(4):
                    corners.append(
                        [
                            float(center[0] + flat[idx * 2 + 0] * float(cfg.offset_scale)),
                            float(center[1] + flat[idx * 2 + 1] * float(cfg.offset_scale)),
                        ]
                    )
                class_name = class_names[class_id]
                detections.append(
                    {
                        "class": class_name,
                        "class_id": class_id,
                        "score": 1.0,
                        "cell": [int(row), int(col)],
                        "center_xy": [float(center[0]), float(center[1])],
                        "polygon_xy": corners,
                        "bbox": corners_to_bbox(corners),
                    }
                )
    return detections


def segmentation_metrics(seg_logits, seg_targets, threshold, class_names=None):
    class_names = tuple(class_names or CLASS_NAMES)
    probs = torch.sigmoid(seg_logits.detach().float().cpu())
    targets = seg_targets.detach().float().cpu()
    pred = probs > float(threshold)
    target = targets > 0.5
    metrics = {}
    for idx, name in enumerate(class_names):
        inter = torch.logical_and(pred[idx], target[idx]).sum().item()
        union = torch.logical_or(pred[idx], target[idx]).sum().item()
        metrics["{}_iou".format(name)] = float(inter / union) if union else 1.0
        metrics["{}_pred_pixels".format(name)] = int(pred[idx].sum().item())
        metrics["{}_gt_pixels".format(name)] = int(target[idx].sum().item())
    return metrics


def match_metrics(predictions, targets, iou_threshold, class_names=None):
    class_names = tuple(class_names or CLASS_NAMES)
    result = {}
    for class_name in class_names:
        preds = [item for item in predictions if item["class"] == class_name]
        gts = [item for item in targets if item["class"] == class_name]
        used = set()
        matches = 0
        ious = []
        for pred in sorted(preds, key=lambda item: item["score"], reverse=True):
            best_idx = -1
            best_iou = 0.0
            for idx, gt in enumerate(gts):
                if idx in used:
                    continue
                iou = bbox_iou(pred["bbox"], gt["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0 and best_iou >= float(iou_threshold):
                used.add(best_idx)
                matches += 1
                ious.append(best_iou)
        result[class_name] = {
            "pred": len(preds),
            "gt": len(gts),
            "matched": matches,
            "precision": float(matches / len(preds)) if preds else 0.0,
            "recall": float(matches / len(gts)) if gts else 1.0,
            "mean_iou": float(sum(ious) / len(ious)) if ious else 0.0,
        }
    return result


def blend_masks(base, masks, colors, alpha=0.34):
    arr = np.asarray(base).astype(np.float32)
    for mask, color in zip(masks, colors):
        mask = mask.astype(bool)
        col = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
        arr[mask] = arr[mask] * (1.0 - alpha) + col * alpha
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def bev_point(xy, cfg, scale):
    x, y = float(xy[0]), float(xy[1])
    px = (y - float(cfg.bev_y_min)) / (float(cfg.bev_y_max) - float(cfg.bev_y_min))
    py = (float(cfg.bev_x_max) - x) / (float(cfg.bev_x_max) - float(cfg.bev_x_min))
    return (int(round(px * cfg.output_width * scale)), int(round(py * cfg.output_height * scale)))


def draw_bev_panel(
    title,
    seg_masks,
    detections,
    cfg,
    is_prediction=False,
    scale=3,
    lidar_static_mask=None,
    lidar_object_category_labels=None,
):
    class_names = parse_class_names(cfg.class_names)
    width = int(cfg.output_width * scale)
    height = int(cfg.output_height * scale)
    base = Image.new("RGB", (cfg.output_width, cfg.output_height), (245, 246, 248))
    if seg_masks is not None:
        masks = [
            seg_masks[index] > 0.5
            for index in range(min(len(class_names), len(seg_masks)))
        ]
        colors = [
            CLASS_COLORS.get(name, (80, 100, 220))
            for name in class_names[:len(masks)]
        ]
        base = blend_masks(base, masks, colors)
    if lidar_object_category_labels is not None:
        lidar_labels = np.asarray(
            lidar_object_category_labels,
            dtype=np.uint8,
        )
        if lidar_labels.ndim == 3:
            lidar_labels = lidar_labels[0]
        if lidar_labels.shape != (
            cfg.output_height,
            cfg.output_width,
        ):
            lidar_labels = np.asarray(
                Image.fromarray(lidar_labels, mode="L").resize(
                    (cfg.output_width, cfg.output_height),
                    Image.NEAREST,
                ),
                dtype=np.uint8,
            )
        base = blend_masks(
            base,
            [lidar_labels > 0],
            [(255, 165, 40)],
            alpha=0.70,
        )
    elif lidar_static_mask is not None:
        lidar_mask = np.asarray(lidar_static_mask, dtype=np.uint8)
        if lidar_mask.ndim == 3:
            lidar_mask = lidar_mask[0]
        if lidar_mask.shape != (cfg.output_height, cfg.output_width):
            lidar_mask = np.asarray(
                Image.fromarray(lidar_mask, mode="L").resize(
                    (cfg.output_width, cfg.output_height),
                    Image.NEAREST,
                ),
                dtype=np.uint8,
            )
        base = blend_masks(
            base,
            [lidar_mask > 0],
            [(255, 165, 40)],
            alpha=0.62,
        )
    image = base.resize((width, height), Image.NEAREST)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, width - 1, height - 1], outline=(90, 90, 90), width=2)
    for i in range(17):
        x = int(round(width * i / 16.0))
        y = int(round(height * i / 16.0))
        draw.line([(x, 0), (x, height)], fill=(220, 220, 220), width=1)
        draw.line([(0, y), (width, y)], fill=(220, 220, 220), width=1)
    draw.text((8, 8), title, fill=(20, 20, 20))
    for det in detections:
        color = CLASS_COLORS.get(det["class"], (80, 100, 220))
        points = [bev_point(pt, cfg, scale) for pt in det["polygon_xy"]]
        points_closed = points + [points[0]]
        draw.line(points_closed, fill=color, width=4 if is_prediction else 3)
        cx, cy = bev_point(det["center_xy"], cfg, scale)
        draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=color)
        label = det["class"][0].upper()
        if is_prediction:
            label += " {:.2f}".format(det.get("score", 0.0))
        draw.text((cx + 5, cy - 8), label, fill=color)
    return image


def make_camera_panel(sample_dir, cfg):
    cam_w, cam_h = 240, 180
    panel = Image.new("RGB", (cam_w * 2, cam_h * 2 + 24), (22, 24, 28))
    draw = ImageDraw.Draw(panel)
    for idx, cam in enumerate(CAMERAS):
        path = Path(sample_dir) / "images" / cam / "000000.png"
        with Image.open(str(path)) as image:
            image = image.convert("RGB").resize((cam_w, cam_h), Image.BILINEAR)
        x = (idx % 2) * cam_w
        y = (idx // 2) * cam_h + 24
        panel.paste(image, (x, y))
        draw.text((x + 6, y + 6), cam, fill=(255, 255, 255))
    draw.text((8, 4), "4 camera input", fill=(255, 255, 255))
    return panel


def save_visualization(path, sample_dir, cfg, gt_seg, pred_seg, gt_det, pred_det, metrics):
    cam_panel = make_camera_panel(sample_dir, cfg)
    gt_panel = draw_bev_panel("GT BEV", gt_seg, gt_det, cfg, is_prediction=False)
    pred_panel = draw_bev_panel("Prediction BEV", pred_seg, pred_det, cfg, is_prediction=True)
    gap = 12
    width = max(cam_panel.width, gt_panel.width + pred_panel.width + gap)
    height = cam_panel.height + gap + gt_panel.height + 76
    canvas = Image.new("RGB", (width, height), (250, 250, 250))
    canvas.paste(cam_panel, ((width - cam_panel.width) // 2, 0))
    y = cam_panel.height + gap
    canvas.paste(gt_panel, ((width - gt_panel.width - pred_panel.width - gap) // 2, y))
    canvas.paste(pred_panel, ((width - gt_panel.width - pred_panel.width - gap) // 2 + gt_panel.width + gap, y))
    draw = ImageDraw.Draw(canvas)
    text_y = y + gt_panel.height + 8
    class_names = parse_class_names(cfg.class_names)
    summary = " | ".join(
        "{} IoU={:.3f} P/R={:.2f}/{:.2f}".format(
            name,
            metrics["seg"]["{}_iou".format(name)],
            metrics["poly"][name]["precision"],
            metrics["poly"][name]["recall"],
        )
        for name in class_names
    )
    draw.text((12, text_y), summary, fill=(10, 10, 10))
    draw.text(
        (12, text_y + 24),
        "green=parking, red=vehicle, magenta=pedestrian",
        fill=(70, 70, 70),
    )
    canvas.save(str(path))


def aggregate_metrics(items, class_names):
    result = {"samples": len(items)}
    for key in ("{}_iou".format(name) for name in class_names):
        vals = [item["seg"][key] for item in items]
        result[key] = float(sum(vals) / max(1, len(vals)))
    for cls in class_names:
        for key in ("precision", "recall", "mean_iou"):
            vals = [item["poly"][cls][key] for item in items]
            result["{}_{}".format(cls, key)] = float(sum(vals) / max(1, len(vals)))
    return result


def main():
    args = parse_args()
    checkpoint = load_checkpoint(args.checkpoint)
    cfg = make_cfg(checkpoint, args)
    class_names = parse_class_names(cfg.class_names)
    device = select_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    calibration = checkpoint.get("calibration")
    if calibration is None:
        raise RuntimeError("checkpoint does not contain calibration")
    model = CAAGridCVTParkingModel(cfg, calibration).to(device)
    missing, unexpected = model.load_state_dict(checkpoint["model_state"], strict=False)
    if missing or unexpected:
        raise RuntimeError("state mismatch missing={} unexpected={}".format(missing, unexpected))
    model.eval()

    samples = sample_dirs_from_manifest(cfg, args.split, checkpoint)
    indices = choose_indices(len(samples), args)
    selected = [samples[index] for index in indices]
    dataset = ManualCVTParkingDataset(selected, cfg)

    print("checkpoint={}".format(args.checkpoint), flush=True)
    print("checkpoint_epoch={} val_loss={}".format(checkpoint.get("epoch"), checkpoint.get("val_loss")), flush=True)
    print("device={} samples={} indices={}".format(device, len(selected), indices), flush=True)
    print("loss_weights={}".format(effective_loss_weights(cfg)), flush=True)

    reports = []
    with torch.no_grad():
        for idx, sample_dir in enumerate(selected):
            item = dataset[idx]
            batch = {
                key: value.unsqueeze(0) if torch.is_tensor(value) else [value]
                for key, value in item.items()
            }
            batch = batch_to_device(batch, device)
            with autocast_context(device, cfg):
                outputs = model(batch)
                losses = compute_loss(outputs, batch, cfg)
            pred_det = decode_predictions(
                outputs["poly_raw"][0],
                cfg,
                args.score_threshold,
                args.top_k,
                args.nms_iou,
            )
            gt_det = decode_targets(item, cfg)
            pred_seg = (torch.sigmoid(outputs["seg_logits"][0]).detach().float().cpu().numpy() > args.seg_threshold)
            gt_seg = item["seg_maps"].detach().float().cpu().numpy() > 0.5
            seg = segmentation_metrics(
                outputs["seg_logits"][0],
                item["seg_maps"],
                args.seg_threshold,
                class_names,
            )
            poly = match_metrics(
                pred_det,
                gt_det,
                args.match_iou,
                class_names,
            )
            loss_values = {key: float(value.detach().cpu()) for key, value in losses.items()}
            metrics = {"seg": seg, "poly": poly, "loss": loss_values}
            stem = "{:02d}_{}".format(idx, Path(sample_dir).name)
            image_path = out_dir / (stem + ".png")
            save_visualization(image_path, sample_dir, cfg, gt_seg, pred_seg, gt_det, pred_det, metrics)
            report = {
                "sample": Path(sample_dir).name,
                "index": int(indices[idx]),
                "image": str(image_path),
                "loss": loss_values,
                "seg": seg,
                "poly": poly,
                "gt_counts": {name: sum(1 for det in gt_det if det["class"] == name) for name in class_names},
                "pred_counts": {name: sum(1 for det in pred_det if det["class"] == name) for name in class_names},
                "pred_top": pred_det[:10],
            }
            reports.append(report)
            print(
                "{} loss={:.5f} seg_iou={} pred={} gt={} image={}".format(
                    Path(sample_dir).name,
                    loss_values["total"],
                    {
                        name: round(seg["{}_iou".format(name)], 3)
                        for name in class_names
                    },
                    report["pred_counts"],
                    report["gt_counts"],
                    image_path,
                ),
                flush=True,
            )

    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_val_loss": checkpoint.get("val_loss"),
        "args": vars(args),
        "class_names": list(class_names),
        "aggregate": aggregate_metrics(reports, class_names),
        "samples": reports,
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("summary={}".format(out_dir / "summary.json"), flush=True)
    print("aggregate={}".format(summary["aggregate"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
