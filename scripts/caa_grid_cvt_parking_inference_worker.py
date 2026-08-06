#!/usr/bin/env python3
"""PyTorch worker for live CAA-grid CVT parking perception inference.

The CARLA/Pygame process sends four BGR camera frames. This worker runs in the
training environment, loads the CVT checkpoint, and sends back BEV segmentation
and decoded parking/vehicle polygons.
"""

import argparse
import io
import json
import math
import sys
import time
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch
from camera_color_display import legacy_camera_frame_to_display_rgb
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from infer_caa_grid_cvt_parking import decode_predictions, draw_bev_panel  # noqa: E402
from train_caa_grid_cvt_parking import (  # noqa: E402
    CAMERAS,
    CAAGridCVTParkingModel,
    autocast_context,
    select_device,
    train_config_from_checkpoint,
)


DEFAULT_CHECKPOINT = (
    ROOT
    / "checkpoints"
    / "caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719"
    / "best.pt"
)
DEFAULT_AUTHKEY = b"caa-grid-cvt"
CAMERA_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
CAMERA_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument(
        "--checkpoint-model4",
        default="",
        help="optional CVT Model 4 checkpoint available for runtime switching",
    )
    parser.add_argument(
        "--checkpoint-model5",
        default="",
        help="optional CVT Model 5 checkpoint available for runtime switching",
    )
    parser.add_argument(
        "--initial-model-id",
        choices=("4", "5"),
        default="5",
        help="model id represented by --checkpoint at worker startup",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=47673)
    parser.add_argument("--authkey", default=DEFAULT_AUTHKEY.decode("ascii"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-threshold", type=float, default=0.18)
    parser.add_argument("--parking-threshold", type=float, default=0.22)
    parser.add_argument("--vehicle-threshold", type=float, default=0.18)
    parser.add_argument("--pedestrian-threshold", type=float, default=0.18)
    parser.add_argument("--top-k", type=int, default=48)
    parser.add_argument("--nms-iou", type=float, default=0.18)
    parser.add_argument("--seg-threshold", type=float, default=0.50)
    parser.add_argument("--min-parking-support", type=float, default=0.0)
    parser.add_argument("--min-vehicle-support", type=float, default=0.0)
    parser.add_argument("--min-pedestrian-support", type=float, default=0.0)
    parser.add_argument("--occupancy-overlap", type=float, default=0.06)
    parser.add_argument("--no-seg-fallback", action="store_true")
    parser.add_argument("--seg-fallback-threshold", type=float, default=0.60)
    parser.add_argument("--seg-fallback-min-mean", type=float, default=0.62)
    parser.add_argument("--seg-fallback-min-area", type=float, default=3.0)
    parser.add_argument("--seg-fallback-max-area", type=float, default=34.0)
    parser.add_argument("--seg-fallback-max-candidates", type=int, default=8)
    parser.add_argument("--seg-fallback-merge-overlap", type=float, default=0.18)
    parser.add_argument("--seg-fallback-vehicle-overlap", type=float, default=0.10)
    parser.add_argument("--no-seg-refine", action="store_true")
    parser.add_argument("--seg-refine-threshold", type=float, default=0.50)
    parser.add_argument("--seg-refine-grow-ratio", type=float, default=1.35)
    parser.add_argument("--seg-refine-min-support", type=float, default=0.45)
    parser.add_argument("--seg-refine-max-area", type=float, default=34.0)
    parser.add_argument("--no-shape-filter", action="store_true")
    parser.add_argument(
        "--rl-ogm-checkpoint",
        default="",
        help="optional static RL-OGM SAC checkpoint loaded beside the CVT model",
    )
    parser.add_argument("--rl-ogm-stochastic-candidates", type=int, default=0)
    parser.add_argument(
        "--hope-checkpoint",
        default="",
        help="optional original-HOPE Tesla SAC checkpoint loaded beside the CVT model",
    )
    parser.add_argument("--hope-stochastic-candidates", type=int, default=3)
    parser.add_argument("--load-only", action="store_true")
    return parser.parse_args()


def load_checkpoint(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return torch.load(str(path), map_location="cpu", weights_only=False)


def cfg_from_checkpoint(checkpoint, device):
    cfg = train_config_from_checkpoint(checkpoint)
    cfg.batch_size = 1
    cfg.num_workers = 0
    cfg.pretrained = False
    if device.type != "cuda":
        cfg.amp = False
    return cfg


def load_model_from_path(checkpoint_path, device):
    checkpoint = load_checkpoint(checkpoint_path)
    cfg = cfg_from_checkpoint(checkpoint, device)
    calibration = checkpoint.get("calibration")
    if calibration is None:
        raise RuntimeError("checkpoint has no saved calibration")
    model = CAAGridCVTParkingModel(cfg, calibration)
    state = checkpoint.get("model_state") or checkpoint.get("state_dict")
    if state is None:
        raise RuntimeError("checkpoint has no model_state")
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    print(
        "[worker] loaded checkpoint={} epoch={} val_loss={} device={} backbone={} camera={} fov={}".format(
            checkpoint_path,
            checkpoint.get("epoch"),
            checkpoint.get("val_loss"),
            next(model.parameters()).device,
            cfg.backbone,
            (cfg.image_width, cfg.image_height),
            cfg.fov,
        ),
        flush=True,
    )
    return model, cfg, calibration, checkpoint, device


def load_model(args):
    device = select_device(args.device)
    return load_model_from_path(args.checkpoint, device)


def model_status(
    model,
    cfg,
    calibration,
    checkpoint,
    checkpoint_path=None,
    model_id=None,
    model_registry=None,
):
    return {
        "ok": True,
        "model_id": str(model_id or ""),
        "epoch": checkpoint.get("epoch"),
        "val_loss": checkpoint.get("val_loss"),
        "device": str(next(model.parameters()).device),
        "backbone": cfg.backbone,
        "camera": calibration.get("camera", {}),
        "checkpoint": str(checkpoint_path or ""),
        "available_model_ids": sorted(
            str(key) for key in (model_registry or {}).keys()
        ),
        "target_schema": {
            "class_names": [
                item.strip()
                for item in str(cfg.class_names).split(",")
                if item.strip()
            ],
            "num_classes": int(cfg.num_classes),
            "num_anchors": int(cfg.num_anchors),
        },
    }


def preprocess_images_bgr(images_bgr, cfg):
    arr = np.asarray(images_bgr)
    if arr.ndim != 4 or arr.shape[0] != len(CAMERAS) or arr.shape[-1] != 3:
        raise ValueError("images_bgr must be [4,H,W,3], got {}".format(arr.shape))
    frames = []
    target_size = (int(cfg.image_width), int(cfg.image_height))
    for index in range(len(CAMERAS)):
        bgr = arr[index]
        rgb = bgr[:, :, ::-1]
        if rgb.shape[1] != target_size[0] or rgb.shape[0] != target_size[1]:
            rgb = np.asarray(Image.fromarray(rgb).resize(target_size, Image.BILINEAR), dtype=np.uint8)
        rgb = rgb.astype(np.float32) / 255.0
        chw = rgb.transpose(2, 0, 1)
        frames.append((chw - CAMERA_MEAN) / CAMERA_STD)
    batch = np.stack(frames, axis=0)[None, ...]
    return torch.from_numpy(batch.copy()).float()


def signed_polygon_area(points):
    pts = np.asarray(points, dtype=np.float32).reshape((-1, 2))
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def polygon_area(points):
    return abs(signed_polygon_area(points))


def ordered_polygon(points):
    pts = np.asarray(points, dtype=np.float32).reshape((-1, 2))
    if len(pts) < 3:
        return pts
    center = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))
    out = pts[order]
    if signed_polygon_area(out) < 0.0:
        out = out[::-1]
    return out


def line_intersection(s, e, a, b):
    s = np.asarray(s, dtype=np.float32)
    e = np.asarray(e, dtype=np.float32)
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    r = e - s
    q = b - a
    denom = r[0] * q[1] - r[1] * q[0]
    if abs(float(denom)) < 1e-6:
        return e
    t = ((a[0] - s[0]) * q[1] - (a[1] - s[1]) * q[0]) / denom
    return s + t * r


def convex_clip(subject, clipper):
    output = [np.asarray(p, dtype=np.float32) for p in ordered_polygon(subject)]
    clip = ordered_polygon(clipper)
    if len(output) < 3 or len(clip) < 3:
        return []
    for i in range(len(clip)):
        a = clip[i]
        b = clip[(i + 1) % len(clip)]
        input_list = output
        output = []
        if not input_list:
            break

        def inside(p):
            return float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) >= -1e-5

        s = input_list[-1]
        for e in input_list:
            if inside(e):
                if not inside(s):
                    output.append(line_intersection(s, e, a, b))
                output.append(e)
            elif inside(s):
                output.append(line_intersection(s, e, a, b))
            s = e
    return output


def convex_overlap_area(a, b):
    inter = convex_clip(a, b)
    if len(inter) < 3:
        return 0.0
    return polygon_area(inter)


def point_in_polygon(point, polygon):
    x, y = float(point[0]), float(point[1])
    pts = np.asarray(polygon, dtype=np.float32).reshape((-1, 2))
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        xi, yi = float(pts[i, 0]), float(pts[i, 1])
        xj, yj = float(pts[j, 0]), float(pts[j, 1])
        crosses = (yi > y) != (yj > y)
        if crosses:
            denom = yj - yi
            if abs(denom) < 1e-9:
                denom = 1e-9
            x_at_y = (xj - xi) * (y - yi) / denom + xi
            if x < x_at_y:
                inside = not inside
        j = i
    return inside


def polygon_dims(points):
    pts = ordered_polygon(points)
    if len(pts) < 4:
        return 0.0, 0.0
    edges = []
    for i in range(len(pts)):
        d = pts[(i + 1) % len(pts)] - pts[i]
        edges.append(float(np.linalg.norm(d)))
    if len(edges) < 4:
        return max(edges), min(edges)
    a = 0.5 * (edges[0] + edges[2])
    b = 0.5 * (edges[1] + edges[3])
    return max(a, b), min(a, b)


def polygon_yaw_deg(points):
    pts = ordered_polygon(points)
    if len(pts) < 2:
        return 0.0
    best = None
    for i in range(len(pts)):
        d = pts[(i + 1) % len(pts)] - pts[i]
        length = float(np.linalg.norm(d))
        if best is None or length > best[0]:
            best = (length, d)
    if best is None:
        return 0.0
    d = best[1]
    return float(math.degrees(math.atan2(float(d[1]), float(d[0]))))


def polygon_to_mask(points, cfg):
    pts = np.asarray(points, dtype=np.float32).reshape((-1, 2))
    if len(pts) < 3:
        return np.zeros((int(cfg.output_height), int(cfg.output_width)), dtype=np.uint8)
    pixels = []
    for x, y in pts:
        col = (float(y) - float(cfg.bev_y_min)) / (float(cfg.bev_y_max) - float(cfg.bev_y_min))
        row = (float(cfg.bev_x_max) - float(x)) / (float(cfg.bev_x_max) - float(cfg.bev_x_min))
        px = int(round(col * (int(cfg.output_width) - 1)))
        py = int(round(row * (int(cfg.output_height) - 1)))
        pixels.append((px, py))
    image = Image.new("L", (int(cfg.output_width), int(cfg.output_height)), 0)
    ImageDraw.Draw(image).polygon(pixels, fill=1)
    return np.asarray(image, dtype=np.uint8)


def segmentation_support(points, seg_probs, class_id, cfg):
    mask = polygon_to_mask(points, cfg).astype(bool)
    if not np.any(mask):
        return 0.0
    return float(seg_probs[int(class_id)][mask].mean())


def shape_ok(class_name, area, length, width, disabled):
    if disabled:
        return True
    if class_name == "parking":
        return bool(4.0 <= area <= 28.0 and 2.4 <= length <= 7.2 and 0.9 <= width <= 4.2)
    if class_name == "pedestrian":
        return bool(
            0.02 <= area <= 2.5
            and 0.10 <= length <= 2.2
            and 0.10 <= width <= 1.5
        )
    return bool(2.0 <= area <= 22.0 and 2.0 <= length <= 7.0 and 0.8 <= width <= 4.0)


def normalize_detection(det, seg_probs, cfg, args):
    class_name = str(det["class"])
    class_id = int(det["class_id"])
    score = float(det["score"])
    if class_name == "parking" and score < float(args.parking_threshold):
        return None
    if class_name == "vehicle" and score < float(args.vehicle_threshold):
        return None
    if class_name == "pedestrian" and score < float(args.pedestrian_threshold):
        return None
    polygon = ordered_polygon(det["polygon_xy"])
    area = polygon_area(polygon)
    length, width = polygon_dims(polygon)
    if not shape_ok(class_name, area, length, width, args.no_shape_filter):
        return None
    support = segmentation_support(polygon, seg_probs, class_id, cfg)
    if class_name == "parking" and support < float(args.min_parking_support):
        return None
    if class_name == "vehicle" and support < float(args.min_vehicle_support):
        return None
    if class_name == "pedestrian" and support < float(args.min_pedestrian_support):
        return None
    center = polygon.mean(axis=0)
    bbox = [
        float(np.min(polygon[:, 0])),
        float(np.min(polygon[:, 1])),
        float(np.max(polygon[:, 0])),
        float(np.max(polygon[:, 1])),
    ]
    return {
        "class": class_name,
        "class_id": class_id,
        "score": score,
        "objectness": float(det.get("objectness", 0.0)),
        "class_prob": float(det.get("class_prob", 0.0)),
        "cell": [int(det["cell"][0]), int(det["cell"][1])],
        "cell_center_xy": [float(det["center_xy"][0]), float(det["center_xy"][1])],
        "center_xy": [float(center[0]), float(center[1])],
        "polygon_xy": [[float(x), float(y)] for x, y in polygon.tolist()],
        "bbox": bbox,
        "area": float(area),
        "length": float(length),
        "width": float(width),
        "yaw_deg": polygon_yaw_deg(polygon),
        "seg_support": support,
        "source": str(det.get("source", "polygon")),
    }


def mask_components(mask):
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    components = []
    for row in range(h):
        for col in range(w):
            if not mask[row, col] or visited[row, col]:
                continue
            stack = [(row, col)]
            visited[row, col] = True
            rows = []
            cols = []
            while stack:
                r, c = stack.pop()
                rows.append(r)
                cols.append(c)
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if nr < 0 or nr >= h or nc < 0 or nc >= w:
                        continue
                    if visited[nr, nc] or not mask[nr, nc]:
                        continue
                    visited[nr, nc] = True
                    stack.append((nr, nc))
            components.append((np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)))
    return components


def pixel_centers_to_xy(rows, cols, cfg):
    rows = np.asarray(rows, dtype=np.float32)
    cols = np.asarray(cols, dtype=np.float32)
    cell_x = (float(cfg.bev_x_max) - float(cfg.bev_x_min)) / float(cfg.output_height)
    cell_y = (float(cfg.bev_y_max) - float(cfg.bev_y_min)) / float(cfg.output_width)
    x = float(cfg.bev_x_max) - (rows + 0.5) * cell_x
    y = float(cfg.bev_y_min) + (cols + 0.5) * cell_y
    return np.stack([x, y], axis=1)


def pca_rectangles(points_xy, target_length=5.0):
    pts = np.asarray(points_xy, dtype=np.float32).reshape((-1, 2))
    if pts.shape[0] < 8:
        return []
    center = pts.mean(axis=0)
    centered = pts - center
    cov = np.cov(centered.T)
    if not np.all(np.isfinite(cov)):
        return []
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    axes = vecs[:, order].astype(np.float32)
    if np.linalg.det(axes) < 0:
        axes[:, 1] *= -1.0
    local = centered.dot(axes)
    mins = local.min(axis=0)
    maxs = local.max(axis=0)
    dims = maxs - mins
    if dims[0] <= 1e-4 or dims[1] <= 1e-4:
        return []
    split_count = 1
    if dims[0] > 7.5 and dims[1] <= 4.5:
        split_count = int(max(1, min(6, round(float(dims[0]) / float(target_length)))))
    rects = []
    for idx in range(split_count):
        lo = float(mins[0] + dims[0] * idx / split_count)
        hi = float(mins[0] + dims[0] * (idx + 1) / split_count)
        local_corners = np.asarray(
            [
                [lo, mins[1]],
                [hi, mins[1]],
                [hi, maxs[1]],
                [lo, maxs[1]],
            ],
            dtype=np.float32,
        )
        corners = center + local_corners.dot(axes.T)
        rects.append(ordered_polygon(corners))
    return rects


def make_segmentation_fallback_detection(poly, score, mean_prob):
    poly = ordered_polygon(poly)
    area = polygon_area(poly)
    length, width = polygon_dims(poly)
    center = poly.mean(axis=0)
    bbox = [
        float(np.min(poly[:, 0])),
        float(np.min(poly[:, 1])),
        float(np.max(poly[:, 0])),
        float(np.max(poly[:, 1])),
    ]
    return {
        "class": "parking",
        "class_id": 0,
        "score": float(score),
        "objectness": float(score),
        "class_prob": float(mean_prob),
        "cell": [-1, -1],
        "cell_center_xy": [float(center[0]), float(center[1])],
        "center_xy": [float(center[0]), float(center[1])],
        "polygon_xy": [[float(x), float(y)] for x, y in poly.tolist()],
        "bbox": bbox,
        "area": float(area),
        "length": float(length),
        "width": float(width),
        "yaw_deg": polygon_yaw_deg(poly),
        "seg_support": float(mean_prob),
        "source": "segmentation_fallback",
    }


def polygon_overlap_ratio(candidate, other):
    candidate_area = max(polygon_area(candidate), 1e-6)
    return float(convex_overlap_area(candidate, other) / candidate_area)


def segmentation_fallback_parking(seg_probs, existing_detections, cfg, args):
    if bool(args.no_seg_fallback):
        return []
    parking_prob = np.asarray(seg_probs[0], dtype=np.float32)
    vehicle_prob = np.asarray(seg_probs[1], dtype=np.float32)
    mask = parking_prob >= float(args.seg_fallback_threshold)
    components = mask_components(mask)
    existing_parking = [
        np.asarray(det["polygon_xy"], dtype=np.float32)
        for det in existing_detections
        if det.get("class") == "parking"
    ]
    existing_vehicle = [
        np.asarray(det["polygon_xy"], dtype=np.float32)
        for det in existing_detections
        if det.get("class") == "vehicle"
    ]
    candidates = []
    for rows, cols in components:
        if len(rows) < 8:
            continue
        mean_prob = float(parking_prob[rows, cols].mean())
        if mean_prob < float(args.seg_fallback_min_mean):
            continue
        points_xy = pixel_centers_to_xy(rows, cols, cfg)
        for poly in pca_rectangles(points_xy):
            poly_area = polygon_area(poly)
            if poly_area < float(args.seg_fallback_min_area):
                continue
            if poly_area > float(args.seg_fallback_max_area):
                continue
            length, width = polygon_dims(poly)
            if length < 1.6 or width < 0.7:
                continue
            if any(
                polygon_overlap_ratio(poly, other) >= float(args.seg_fallback_merge_overlap)
                for other in existing_parking
            ):
                continue
            if any(
                polygon_overlap_ratio(poly, other) >= float(args.seg_fallback_vehicle_overlap)
                for other in existing_vehicle
            ):
                continue
            candidate_mask = polygon_to_mask(poly, cfg).astype(bool)
            if np.any(candidate_mask):
                vehicle_overlap = float((vehicle_prob[candidate_mask] >= 0.5).mean())
                if vehicle_overlap >= float(args.seg_fallback_vehicle_overlap):
                    continue
            score = max(mean_prob, float(parking_prob[candidate_mask].mean()) if np.any(candidate_mask) else mean_prob)
            candidates.append(make_segmentation_fallback_detection(poly, score, mean_prob))
    candidates = sorted(candidates, key=lambda item: item["score"], reverse=True)
    kept = []
    for cand in candidates:
        poly = np.asarray(cand["polygon_xy"], dtype=np.float32)
        if any(
            polygon_overlap_ratio(poly, np.asarray(item["polygon_xy"], dtype=np.float32))
            >= float(args.seg_fallback_merge_overlap)
            for item in kept
        ):
            continue
        kept.append(cand)
        if len(kept) >= int(args.seg_fallback_max_candidates):
            break
    return kept


def refine_parking_polygons_with_segmentation(detections, seg_probs, cfg, args):
    if bool(args.no_seg_refine):
        return detections
    parking_prob = np.asarray(seg_probs[0], dtype=np.float32)
    vehicle_prob = np.asarray(seg_probs[1], dtype=np.float32)
    components = mask_components(parking_prob >= float(args.seg_refine_threshold))
    component_rects = []
    for rows, cols in components:
        if len(rows) < 8:
            continue
        mean_prob = float(parking_prob[rows, cols].mean())
        if mean_prob < float(args.seg_refine_min_support):
            continue
        points_xy = pixel_centers_to_xy(rows, cols, cfg)
        for rect in pca_rectangles(points_xy):
            area = polygon_area(rect)
            if area < 1.0 or area > float(args.seg_refine_max_area):
                continue
            component_rects.append((rect, mean_prob))

    refined = []
    for det in detections:
        if det.get("class") != "parking":
            refined.append(det)
            continue
        poly = np.asarray(det["polygon_xy"], dtype=np.float32)
        poly_area = max(polygon_area(poly), 1e-6)
        best_rect = None
        best_score = 0.0
        best_mean = 0.0
        center = det.get("center_xy", np.asarray(poly).mean(axis=0).tolist())
        for rect, mean_prob in component_rects:
            overlap = polygon_overlap_ratio(poly, rect)
            contains_center = point_in_polygon(center, rect)
            if overlap <= 0.05 and not contains_center:
                continue
            rect_area = polygon_area(rect)
            if rect_area <= poly_area * float(args.seg_refine_grow_ratio):
                continue
            candidate_mask = polygon_to_mask(rect, cfg).astype(bool)
            if np.any(candidate_mask):
                vehicle_overlap = float((vehicle_prob[candidate_mask] >= 0.5).mean())
                if vehicle_overlap >= float(args.seg_fallback_vehicle_overlap):
                    continue
                support = float(parking_prob[candidate_mask].mean())
            else:
                support = mean_prob
            score = overlap + support
            if score > best_score:
                best_score = score
                best_rect = rect
                best_mean = support
        if best_rect is None:
            refined.append(det)
            continue
        new_det = dict(det)
        center_xy = best_rect.mean(axis=0)
        length, width = polygon_dims(best_rect)
        new_det.update(
            {
                "polygon_xy": [[float(x), float(y)] for x, y in best_rect.tolist()],
                "center_xy": [float(center_xy[0]), float(center_xy[1])],
                "bbox": [
                    float(np.min(best_rect[:, 0])),
                    float(np.min(best_rect[:, 1])),
                    float(np.max(best_rect[:, 0])),
                    float(np.max(best_rect[:, 1])),
                ],
                "area": float(polygon_area(best_rect)),
                "length": float(length),
                "width": float(width),
                "yaw_deg": polygon_yaw_deg(best_rect),
                "seg_support": float(best_mean),
                "source": str(det.get("source", "polygon")) + "+seg_refined",
                "score": max(float(det.get("score", 0.0)), float(best_mean)),
            }
        )
        refined.append(new_det)
    return refined


def assign_occupancy(slots, vehicles, overlap_threshold):
    for slot in slots:
        slot_poly = np.asarray(slot["polygon_xy"], dtype=np.float32)
        slot_area = max(polygon_area(slot_poly), 1e-6)
        best_ratio = 0.0
        best_vehicle = None
        occupied = False
        for vehicle in vehicles:
            veh_poly = np.asarray(vehicle["polygon_xy"], dtype=np.float32)
            overlap = convex_overlap_area(slot_poly, veh_poly)
            ratio = float(overlap / slot_area)
            if ratio > best_ratio:
                best_ratio = ratio
                best_vehicle = vehicle
            if ratio >= float(overlap_threshold) or point_in_polygon(vehicle["center_xy"], slot_poly):
                occupied = True
        slot["occupied"] = bool(occupied)
        slot["occupancy_overlap"] = float(best_ratio)
        slot["occupying_vehicle_score"] = float(best_vehicle["score"]) if best_vehicle else 0.0
    free_slots = [slot for slot in slots if not slot.get("occupied")]
    free_slots = sorted(
        free_slots,
        key=lambda item: (
            float(item["center_xy"][0]) ** 2 + float(item["center_xy"][1]) ** 2,
            -float(item["score"]),
        ),
    )
    return slots, free_slots


def postprocess_outputs(outputs, cfg, args):
    seg_logits = outputs["seg_logits"][0].detach().float().cpu()
    seg_probs = torch.sigmoid(seg_logits).numpy()
    seg_mask = (seg_probs >= float(args.seg_threshold)).astype(np.uint8)
    raw_detections = decode_predictions(
        outputs["poly_raw"][0],
        cfg,
        score_threshold=float(args.score_threshold),
        top_k=int(args.top_k),
        nms_iou=float(args.nms_iou),
    )
    detections = []
    for det in raw_detections:
        item = normalize_detection(det, seg_probs, cfg, args)
        if item is not None:
            detections.append(item)
    detections = refine_parking_polygons_with_segmentation(detections, seg_probs, cfg, args)
    seg_fallbacks = segmentation_fallback_parking(seg_probs, detections, cfg, args)
    detections.extend(seg_fallbacks)
    display_detections = list(detections)
    slots = [item for item in detections if item["class"] == "parking"]
    vehicles = [item for item in detections if item["class"] == "vehicle"]
    pedestrians = [
        item for item in detections if item["class"] == "pedestrian"
    ]
    slots, free_slots = assign_occupancy(slots, vehicles, args.occupancy_overlap)
    return {
        "raw_detections": display_detections,
        "seg_fallback_count": int(len(seg_fallbacks)),
        "detections": detections,
        "slots": sorted(slots, key=lambda item: item["score"], reverse=True),
        "vehicles": sorted(vehicles, key=lambda item: item["score"], reverse=True),
        "pedestrians": sorted(
            pedestrians,
            key=lambda item: item["score"],
            reverse=True,
        ),
        "free_slots": free_slots,
        "seg_mask": seg_mask,
        "seg_positive_pixels": [
            int(seg_mask[index].sum())
            for index in range(seg_mask.shape[0])
        ],
    }


def make_camera_panel_from_bgr(images_bgr):
    cam_w, cam_h = 240, 180
    panel = Image.new("RGB", (cam_w * 2, cam_h * 2 + 24), (22, 24, 28))
    draw = ImageDraw.Draw(panel)
    draw.text((8, 4), "4 camera input", fill=(255, 255, 255))
    names = list(CAMERAS)
    for idx, name in enumerate(names):
        # Display-only correction.  preprocess_images_bgr() intentionally
        # retains the legacy training/inference channel convention.
        rgb = legacy_camera_frame_to_display_rgb(images_bgr[idx])
        image = Image.fromarray(rgb).resize((cam_w, cam_h), Image.BILINEAR)
        x = (idx % 2) * cam_w
        y = (idx // 2) * cam_h + 24
        panel.paste(image, (x, y))
        draw.text((x + 6, y + 6), name, fill=(255, 255, 255))
    return panel


def make_snapshot_png(
    images_bgr,
    cfg,
    seg_mask,
    detections,
    lidar_static_mask=None,
    lidar_object_category_labels=None,
):
    cam_panel = make_camera_panel_from_bgr(images_bgr)
    pred_panel = draw_bev_panel(
        "Prediction BEV",
        seg_mask,
        detections,
        cfg,
        is_prediction=True,
        scale=3,
        lidar_static_mask=lidar_static_mask,
        lidar_object_category_labels=lidar_object_category_labels,
    )
    gap = 12
    footer_h = 44
    width = max(cam_panel.width, pred_panel.width)
    height = cam_panel.height + gap + pred_panel.height + footer_h
    canvas = Image.new("RGB", (width, height), (250, 250, 250))
    canvas.paste(cam_panel, ((width - cam_panel.width) // 2, 0))
    canvas.paste(pred_panel, ((width - pred_panel.width) // 2, cam_panel.height + gap))
    draw = ImageDraw.Draw(canvas)
    y = cam_panel.height + gap + pred_panel.height + 8
    parking_count = sum(1 for item in detections if item["class"] == "parking")
    vehicle_count = sum(1 for item in detections if item["class"] == "vehicle")
    pedestrian_count = sum(
        1 for item in detections if item["class"] == "pedestrian"
    )
    draw.text(
        (12, y),
        "live snapshot | parking={} vehicle={} pedestrian={}".format(
            parking_count,
            vehicle_count,
            pedestrian_count,
        ),
        fill=(10, 10, 10),
    )
    draw.text(
        (12, y + 20),
        "LiDAR: cyan=static, orange=vehicle, magenta=pedestrian, violet=dynamic",
        fill=(70, 70, 70),
    )
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()


def predict_message(model, cfg, device, msg, args):
    t0 = time.perf_counter()
    images_bgr = np.asarray(msg["images_bgr"], dtype=np.uint8)
    images = preprocess_images_bgr(images_bgr, cfg).to(device, non_blocking=True)
    with torch.inference_mode():
        with autocast_context(device, cfg):
            outputs = model({"images": images})
    result = postprocess_outputs(outputs, cfg, args)
    if bool(msg.get("make_visualization", False)):
        result["snapshot_png"] = make_snapshot_png(
            images_bgr,
            cfg,
            result["seg_mask"],
            result["raw_detections"],
            lidar_static_mask=msg.get("lidar_static_mask"),
            lidar_object_category_labels=msg.get(
                "lidar_object_category_labels"
            ),
        )
    result["seg_mask"] = result["seg_mask"].astype(np.uint8).tolist()
    result.update(
        {
            "ok": True,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "frame": msg.get("frame"),
        }
    )
    return result


def serve(args):
    model, cfg, calibration, checkpoint, device = load_model(args)
    checkpoint_path = str(args.checkpoint)
    current_model_id = str(args.initial_model_id)
    model_registry = {}
    for model_id, path in (
        ("4", args.checkpoint_model4),
        ("5", args.checkpoint_model5),
    ):
        if str(path or "").strip():
            resolved = Path(path).resolve()
            if not resolved.is_file():
                raise FileNotFoundError(
                    "CVT Model {} checkpoint not found: {}".format(
                        model_id, resolved
                    )
                )
            model_registry[model_id] = str(resolved)
    model_registry.setdefault(
        current_model_id,
        str(Path(checkpoint_path).resolve()),
    )
    rl_ogm = None
    rl_ogm_error = ""
    if str(args.rl_ogm_checkpoint).strip():
        try:
            from rl_ogm.worker_api import RLOGMWorkerAPI

            rl_ogm = RLOGMWorkerAPI(
                args.rl_ogm_checkpoint,
                device=str(device),
                stochastic_candidates=args.rl_ogm_stochastic_candidates,
            )
            print(
                "[worker] loaded RL-OGM checkpoint={} sha256={}".format(
                    args.rl_ogm_checkpoint,
                    rl_ogm.policy.checkpoint_sha256,
                ),
                flush=True,
            )
        except Exception as exc:
            rl_ogm_error = "{}\n{}".format(exc, traceback.format_exc())
            raise RuntimeError("failed to load RL-OGM checkpoint: {}".format(exc))
    hope_original = None
    hope_original_error = ""
    if str(args.hope_checkpoint).strip():
        try:
            from hope_original.worker_api import OriginalHopeWorkerAPI

            hope_original = OriginalHopeWorkerAPI(
                args.hope_checkpoint,
                device=str(device),
                stochastic_candidates=args.hope_stochastic_candidates,
            )
            print(
                "[worker] loaded original HOPE checkpoint={} sha256={}".format(
                    args.hope_checkpoint,
                    hope_original.policy.checkpoint_sha256,
                ),
                flush=True,
            )
        except Exception as exc:
            hope_original_error = "{}\n{}".format(exc, traceback.format_exc())
            raise RuntimeError("failed to load original HOPE checkpoint: {}".format(exc))
    try:
        from li_iterative_planner import li_iterative_status

        li_status = li_iterative_status()
    except Exception as exc:
        li_status = {
            "ok": False,
            "available": False,
            "error": "{}\n{}".format(exc, traceback.format_exc()),
        }
    print(
        "[worker] Li iterative OCP available={} solver={} error={}".format(
            bool(li_status.get("available", False)),
            li_status.get("solver", ""),
            li_status.get("error", ""),
        ),
        flush=True,
    )
    if args.load_only:
        return 0
    listener = Listener((args.host, args.port), authkey=args.authkey.encode("utf-8"))
    print("[worker] listening on {}:{}".format(args.host, args.port), flush=True)
    try:
        running = True
        while running:
            conn = listener.accept()
            print("[worker] client connected", flush=True)
            try:
                while True:
                    try:
                        msg = conn.recv()
                    except EOFError:
                        break
                    cmd = msg.get("cmd")
                    if cmd == "ping":
                        status = model_status(
                            model,
                            cfg,
                            calibration,
                            checkpoint,
                            checkpoint_path,
                            model_id=current_model_id,
                            model_registry=model_registry,
                        )
                        status["rl_ogm"] = (
                            rl_ogm.status()
                            if rl_ogm is not None
                            else {"ok": not bool(rl_ogm_error), "available": False, "error": rl_ogm_error}
                        )
                        status["hope_original"] = (
                            hope_original.status()
                            if hope_original is not None
                            else {
                                "ok": not bool(hope_original_error),
                                "available": False,
                                "error": hope_original_error,
                            }
                        )
                        status["li_iterative_ocp"] = dict(li_status)
                        conn.send(status)
                    elif cmd == "switch_cvt_model":
                        target_model_id = str(msg.get("model_id", "")).strip()
                        target_checkpoint = model_registry.get(target_model_id)
                        if target_checkpoint is None:
                            conn.send(
                                {
                                    "ok": False,
                                    "error": "CVT Model {} is not configured".format(
                                        target_model_id
                                    ),
                                    "available_model_ids": sorted(
                                        model_registry.keys()
                                    ),
                                }
                            )
                            continue
                        switch_started = time.perf_counter()
                        if target_model_id != current_model_id:
                            try:
                                (
                                    next_model,
                                    next_cfg,
                                    next_calibration,
                                    next_checkpoint,
                                    _next_device,
                                ) = load_model_from_path(
                                    target_checkpoint,
                                    device,
                                )
                                previous_model = model
                                model = next_model
                                cfg = next_cfg
                                calibration = next_calibration
                                checkpoint = next_checkpoint
                                checkpoint_path = str(target_checkpoint)
                                current_model_id = target_model_id
                                del previous_model
                                if device.type == "cuda":
                                    torch.cuda.empty_cache()
                            except Exception as exc:
                                conn.send(
                                    {
                                        "ok": False,
                                        "error": str(exc),
                                        "traceback": traceback.format_exc(),
                                        "model_id": current_model_id,
                                    }
                                )
                                continue
                        status = model_status(
                            model,
                            cfg,
                            calibration,
                            checkpoint,
                            checkpoint_path,
                            model_id=current_model_id,
                            model_registry=model_registry,
                        )
                        status["switch_latency_ms"] = 1000.0 * (
                            time.perf_counter() - switch_started
                        )
                        conn.send(status)
                    elif cmd == "predict":
                        try:
                            result = predict_message(
                                model, cfg, device, msg, args
                            )
                            result["model_id"] = current_model_id
                            result["model_epoch"] = checkpoint.get("epoch")
                            conn.send(result)
                        except Exception as exc:
                            conn.send({"ok": False, "error": str(exc), "traceback": traceback.format_exc()})
                    elif cmd == "rl_ogm_status":
                        if rl_ogm is None:
                            conn.send({"ok": False, "available": False, "error": rl_ogm_error or "RL-OGM checkpoint was not configured"})
                        else:
                            conn.send(rl_ogm.status())
                    elif cmd == "rl_ogm_plan":
                        if rl_ogm is None:
                            conn.send({"ok": False, "error": "RL-OGM checkpoint was not configured"})
                        else:
                            try:
                                conn.send(rl_ogm.plan(msg))
                            except Exception as exc:
                                conn.send({"ok": False, "error": str(exc), "traceback": traceback.format_exc()})
                    elif cmd == "li_iterative_status":
                        conn.send(dict(li_status))
                    elif cmd == "li_iterative_plan":
                        if not bool(li_status.get("available", False)):
                            conn.send(
                                {
                                    "ok": False,
                                    "trackable": False,
                                    "planner_algorithm": "li_iterative_ocp",
                                    "message": li_status.get(
                                        "error",
                                        "Li iterative OCP solver is unavailable",
                                    ),
                                    "path_xy": [],
                                }
                            )
                        else:
                            try:
                                from live_cvt_hybrid_astar import plan_live_cvt_prediction

                                conn.send(
                                    plan_live_cvt_prediction(
                                        msg.get("prediction"),
                                        vehicle_specs=msg.get("vehicle_specs"),
                                        bev_cfg=msg.get("bev_cfg"),
                                        max_time_s=float(msg.get("max_time_s", 4.0)),
                                        start_direction=int(msg.get("start_direction", 1)),
                                        target_slot=msg.get("target_slot"),
                                        forward_speed_kmh=float(msg.get("forward_speed_kmh", 7.5)),
                                        reverse_speed_kmh=float(msg.get("reverse_speed_kmh", 7.5)),
                                        terminal_speed_kmh=float(msg.get("terminal_speed_kmh", 2.8)),
                                        terminal_alignment_speed_kmh=float(
                                            msg.get("terminal_alignment_speed_kmh", 2.2)
                                        ),
                                        initial_speed_kmh=float(msg.get("initial_speed_kmh", 0.0)),
                                        parking_boundary_polygon_xy=msg.get(
                                            "parking_boundary_polygon_xy"
                                        ),
                                        start_pose=msg.get("start_pose"),
                                        compare_opposite_start=bool(
                                            msg.get("compare_opposite_start", True)
                                        ),
                                        goal_yaw_override_deg=msg.get(
                                            "goal_yaw_override_deg"
                                        ),
                                        planner_algorithm="li_iterative_ocp",
                                    )
                                )
                            except Exception as exc:
                                conn.send(
                                    {
                                        "ok": False,
                                        "trackable": False,
                                        "planner_algorithm": "li_iterative_ocp",
                                        "message": str(exc),
                                        "path_xy": [],
                                        "traceback": traceback.format_exc(),
                                    }
                                )
                    elif cmd == "hope_original_status":
                        if hope_original is None:
                            conn.send(
                                {
                                    "ok": False,
                                    "available": False,
                                    "error": hope_original_error
                                    or "original HOPE checkpoint was not configured",
                                }
                            )
                        else:
                            conn.send(hope_original.status())
                    elif cmd == "hope_original_plan":
                        if hope_original is None:
                            conn.send(
                                {
                                    "ok": False,
                                    "error": "original HOPE checkpoint was not configured",
                                }
                            )
                        else:
                            try:
                                conn.send(hope_original.plan(msg))
                            except Exception as exc:
                                conn.send(
                                    {
                                        "ok": False,
                                        "error": str(exc),
                                        "traceback": traceback.format_exc(),
                                    }
                                )
                    elif cmd == "hope_original_decide":
                        if hope_original is None:
                            conn.send(
                                {
                                    "ok": False,
                                    "error": "original HOPE checkpoint was not configured",
                                }
                            )
                        else:
                            try:
                                conn.send(hope_original.decide(msg))
                            except Exception as exc:
                                conn.send(
                                    {
                                        "ok": False,
                                        "error": str(exc),
                                        "traceback": traceback.format_exc(),
                                    }
                                )
                    elif cmd == "close":
                        conn.send({"ok": True})
                        break
                    elif cmd == "shutdown":
                        conn.send({"ok": True})
                        running = False
                        break
                    else:
                        conn.send({"ok": False, "error": "unknown cmd {}".format(cmd)})
            finally:
                conn.close()
                print("[worker] client disconnected", flush=True)
    finally:
        listener.close()
    return 0


def main():
    return serve(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
