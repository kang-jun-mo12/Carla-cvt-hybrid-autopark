#!/usr/bin/env python3
"""Train a CAA-compatible cross-view transformer parking perception model.

Data source:
  C:\\CARLA_DATA\\manual_cvt_samples\\sessions\\manual_*

Expected sample layout:
  images/{front,rear,left,right}/000000.png
  targets/000000.npz
  labels/000000.json
  calib/sensor_config.json

The model follows the project spec:
  4 x 400x300 FOV100 RGB -> image backbone -> pinhole-ray geometry embedding
  -> 16x16 BEV queries -> cross-view attention -> [B,256,264] BEV tokens
  -> segmentation, center heatmap, and polygon-yolo heads.
"""

import argparse
import datetime as _dt
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler


ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ("front", "rear", "left", "right")
LEGACY_CLASS_NAMES = ("parking", "vehicle")
DEFAULT_CLASS_NAMES = ("parking", "vehicle", "pedestrian")
CAMERA_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
CAMERA_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def default_sessions_root():
    if os.name == "nt":
        return r"C:\CARLA_DATA\manual_cvt_samples\sessions"
    for candidate in (
        "/mnt/c/CARLA_DATA/manual_cvt_samples/sessions",
        "/root/CARLA_DATA/manual_cvt_samples/sessions",
    ):
        if Path(candidate).exists():
            return candidate
    return str(Path.home() / "CARLA_DATA" / "manual_cvt_samples" / "sessions")


@dataclass
class TrainConfig:
    sessions_root: str = default_sessions_root()
    manifest: str = ""
    cache_dir: str = ""
    out_dir: str = str(ROOT / "checkpoints" / "caa_grid_cvt_parking")
    image_width: int = 400
    image_height: int = 300
    fov: float = 100.0
    bev_x_min: float = -10.0
    bev_x_max: float = 10.0
    bev_y_min: float = -10.0
    bev_y_max: float = 10.0
    bev_resolution: float = 0.1
    output_height: int = 200
    output_width: int = 200
    query_h: int = 16
    query_w: int = 16
    d_model: int = 264
    heads: int = 6
    ffn_dim: int = 1056
    dropout: float = 0.05
    backbone: str = "efficientnet_v2_l"
    backbone_endpoints: str = "3,5"
    pretrained: bool = True
    class_names: str = "parking,vehicle,pedestrian"
    num_classes: int = 3
    num_anchors: int = 2
    class_activation: str = "softmax"
    offset_scale: float = 5.0
    poly_resnet_decoder: bool = False
    poly_decoder_blocks: int = 3
    poly_decoder_channels: int = 264
    batch_size: int = 8
    epochs: int = 40
    patience: int = 10
    num_workers: int = 2
    lr_start: float = 0.00015
    lr_max: float = 0.0003
    weight_decay: float = 0.0001
    val_ratio: float = 0.2
    seed: int = 42
    amp: bool = True
    amp_dtype: str = "bf16"
    grad_clip: float = 1.0
    max_train_samples: int = 0
    max_val_samples: int = 0
    log_every: int = 25
    check_calibration: bool = True
    calib_tolerance: float = 1e-4
    loss_stage: int = 2
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    loss_seg_dice: float = 1.0
    loss_seg: float = 1.0
    loss_center: float = 0.1
    loss_objectness: float = 0.75
    loss_class: float = 0.00625
    pedestrian_class_weight: float = 2.0
    loss_corner_distance: float = 0.05
    loss_polygon_giou: float = 0.0
    loss_bbox_giou: float = 0.0
    loss_visibility: float = 0.003
    scheduler: str = "onecycle"
    onecycle_pct_start: float = 0.1
    final_lr: float = 0.000015
    device: str = "auto"
    dry_run: bool = False
    compile_model: bool = False
    resume: str = ""
    init_checkpoint: str = ""
    cache_block_shuffle: int = 0


def parse_bool_arg(parser, name, default, help_text=""):
    flag = "--" + name.replace("_", "-")
    no_flag = "--no-" + name.replace("_", "-")
    if default:
        parser.add_argument(no_flag, dest=name, action="store_false", help=help_text)
        parser.set_defaults(**{name: default})
    else:
        parser.add_argument(flag, dest=name, action="store_true", default=default, help=help_text)


def parse_args():
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        arg = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            parse_bool_arg(parser, key, value)
        else:
            parser.add_argument(arg, type=type(value), default=value)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def read_manifest(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_class_names(value):
    if isinstance(value, (list, tuple)):
        names = tuple(str(item).strip() for item in value if str(item).strip())
    else:
        names = tuple(
            item.strip()
            for item in str(value or "").split(",")
            if item.strip()
        )
    if not names:
        raise ValueError("class_names must contain at least one class")
    if len(set(names)) != len(names):
        raise ValueError("class_names contains duplicates: {}".format(names))
    return names


def validate_model_schema(cfg):
    class_names = parse_class_names(cfg.class_names)
    if int(cfg.num_classes) != len(class_names):
        raise ValueError(
            "num_classes={} does not match class_names={}".format(
                cfg.num_classes,
                class_names,
            )
        )
    if int(cfg.num_anchors) <= 0:
        raise ValueError("num_anchors must be positive")
    if str(cfg.class_activation).lower() not in ("softmax", "sigmoid"):
        raise ValueError(
            "class_activation must be softmax or sigmoid, got {}".format(
                cfg.class_activation
            )
        )
    if class_names[:2] != LEGACY_CLASS_NAMES:
        raise ValueError(
            "the first two classes must remain {} for runtime compatibility, got {}".format(
                LEGACY_CLASS_NAMES,
                class_names,
            )
        )
    return class_names


def polygon_channels_per_anchor(cfg):
    # objectness + mutually exclusive classes + 4 xy corners + 4 visibility
    return 1 + int(cfg.num_classes) + 8 + 4


def checkpoint_output_schema(checkpoint):
    cfg_dict = dict(checkpoint.get("config") or {})
    state = checkpoint.get("model_state") or checkpoint.get("state_dict") or {}

    num_classes = cfg_dict.get("num_classes")
    if num_classes is None:
        seg_weight = state.get("seg_head.out.weight")
        num_classes = (
            int(seg_weight.shape[0])
            if seg_weight is not None
            else len(LEGACY_CLASS_NAMES)
        )
    num_classes = int(num_classes)

    raw_names = cfg_dict.get("class_names")
    if raw_names:
        class_names = parse_class_names(raw_names)
    elif num_classes == len(LEGACY_CLASS_NAMES):
        class_names = LEGACY_CLASS_NAMES
    elif num_classes == len(DEFAULT_CLASS_NAMES):
        class_names = DEFAULT_CLASS_NAMES
    else:
        class_names = tuple("class_{}".format(index) for index in range(num_classes))

    num_anchors = cfg_dict.get("num_anchors")
    if num_anchors is None:
        poly_weight = state.get("poly_head.net.2.weight")
        per_anchor = 1 + num_classes + 8 + 4
        num_anchors = (
            int(poly_weight.shape[0]) // per_anchor
            if poly_weight is not None
            else 1
        )
    return {
        "class_names": class_names,
        "num_classes": num_classes,
        "num_anchors": int(num_anchors),
    }


def train_config_from_checkpoint(checkpoint, overrides=None):
    cfg_dict = dict(checkpoint.get("config") or {})
    schema = checkpoint_output_schema(checkpoint)
    cfg_dict.setdefault("class_names", ",".join(schema["class_names"]))
    cfg_dict.setdefault("num_classes", schema["num_classes"])
    cfg_dict.setdefault("num_anchors", schema["num_anchors"])
    cfg_dict.setdefault(
        "class_activation",
        "sigmoid"
        if schema["num_classes"] == len(LEGACY_CLASS_NAMES)
        else "softmax",
    )
    if overrides:
        cfg_dict.update(overrides)
    defaults = asdict(TrainConfig())
    cfg = TrainConfig(
        **{
            key: cfg_dict.get(key, default)
            for key, default in defaults.items()
        }
    )
    validate_model_schema(cfg)
    return cfg


def normalize_target_arrays(target, cfg, source="target"):
    """Promote legacy 2-class/1-anchor targets into the requested schema."""
    class_names = validate_model_schema(cfg)
    num_classes = len(class_names)
    num_anchors = int(cfg.num_anchors)
    output_shape = (int(cfg.output_height), int(cfg.output_width))
    query_shape = (int(cfg.query_h), int(cfg.query_w))

    def array(name):
        if name not in target:
            raise RuntimeError("{} missing target key {}".format(source, name))
        return np.asarray(target[name])

    seg = array("seg_maps")
    center = array("center_maps")
    objectness = array("objectness")
    classes = array("class_targets")
    corners = array("corner_targets")
    visibility = array("visibility")
    valid = array("valid_mask")

    if seg.ndim != 3 or tuple(seg.shape[1:]) != output_shape:
        raise RuntimeError("{} bad seg_maps shape {}".format(source, seg.shape))
    if center.ndim != 3 or tuple(center.shape[1:]) != output_shape:
        raise RuntimeError("{} bad center_maps shape {}".format(source, center.shape))
    if objectness.ndim != 4 or tuple(objectness.shape[1:]) != (1,) + query_shape:
        raise RuntimeError("{} bad objectness shape {}".format(source, objectness.shape))
    if classes.ndim != 4 or tuple(classes.shape[2:]) != query_shape:
        raise RuntimeError("{} bad class_targets shape {}".format(source, classes.shape))
    if corners.ndim != 4 or tuple(corners.shape[1:]) != (8,) + query_shape:
        raise RuntimeError("{} bad corner_targets shape {}".format(source, corners.shape))
    if visibility.ndim != 4 or tuple(visibility.shape[1:]) != (4,) + query_shape:
        raise RuntimeError("{} bad visibility shape {}".format(source, visibility.shape))
    if valid.ndim != 4 or tuple(valid.shape[1:]) != (1,) + query_shape:
        raise RuntimeError("{} bad valid_mask shape {}".format(source, valid.shape))

    source_classes = int(seg.shape[0])
    source_anchors = int(objectness.shape[0])
    if int(center.shape[0]) != source_classes:
        raise RuntimeError("{} dense target class counts disagree".format(source))
    if int(classes.shape[0]) != source_anchors:
        raise RuntimeError("{} anchor target counts disagree".format(source))
    if int(classes.shape[1]) != source_classes:
        raise RuntimeError("{} dense/polygon class counts disagree".format(source))
    for name, value in (
        ("corner_targets", corners),
        ("visibility", visibility),
        ("valid_mask", valid),
    ):
        if int(value.shape[0]) != source_anchors:
            raise RuntimeError("{} {} anchor count disagrees".format(source, name))
    if source_classes > num_classes:
        raise RuntimeError(
            "{} has {} classes but model accepts {}".format(
                source,
                source_classes,
                num_classes,
            )
        )
    if source_anchors > num_anchors:
        raise RuntimeError(
            "{} has {} anchors but model accepts {}".format(
                source,
                source_anchors,
                num_anchors,
            )
        )
    if source_classes < 2:
        raise RuntimeError("{} must contain parking and vehicle classes".format(source))

    result = {
        "seg_maps": np.zeros((num_classes,) + output_shape, dtype=np.float32),
        "center_maps": np.zeros((num_classes,) + output_shape, dtype=np.float32),
        "objectness": np.zeros(
            (num_anchors, 1) + query_shape,
            dtype=np.float32,
        ),
        "class_targets": np.zeros(
            (num_anchors, num_classes) + query_shape,
            dtype=np.float32,
        ),
        "corner_targets": np.zeros(
            (num_anchors, 8) + query_shape,
            dtype=np.float32,
        ),
        "visibility": np.zeros(
            (num_anchors, 4) + query_shape,
            dtype=np.float32,
        ),
        "valid_mask": np.zeros(
            (num_anchors, 1) + query_shape,
            dtype=np.float32,
        ),
    }
    result["seg_maps"][:source_classes] = seg.astype(np.float32, copy=False)
    result["center_maps"][:source_classes] = center.astype(np.float32, copy=False)
    result["objectness"][:source_anchors] = objectness.astype(np.float32, copy=False)
    result["class_targets"][
        :source_anchors,
        :source_classes,
    ] = classes.astype(np.float32, copy=False)
    result["corner_targets"][:source_anchors] = corners.astype(np.float32, copy=False)
    result["visibility"][:source_anchors] = visibility.astype(np.float32, copy=False)
    result["valid_mask"][:source_anchors] = valid.astype(np.float32, copy=False)
    return result


def normalize_camera_transform(value):
    if "location" in value or "rotation" in value:
        loc = value.get("location") or {}
        rot = value.get("rotation") or {}
        return {
            "x": float(loc.get("x", 0.0)),
            "y": float(loc.get("y", 0.0)),
            "z": float(loc.get("z", 0.0)),
            "pitch": float(rot.get("pitch", 0.0)),
            "yaw": float(rot.get("yaw", 0.0)),
            "roll": float(rot.get("roll", 0.0)),
        }
    return {
        "x": float(value.get("x", 0.0)),
        "y": float(value.get("y", 0.0)),
        "z": float(value.get("z", 0.0)),
        "pitch": float(value.get("pitch", 0.0)),
        "yaw": float(value.get("yaw", 0.0)),
        "roll": float(value.get("roll", 0.0)),
    }


def load_sample_calibration(scene_dir, cfg):
    scene_dir = Path(scene_dir)
    config_path = scene_dir / "calib" / "sensor_config.json"
    if not config_path.exists():
        raise RuntimeError("missing calibration file: {}".format(config_path))
    config = read_json(config_path)
    camera = config.get("camera") or {}
    intrinsics = config.get("rgb_camera_intrinsics") or {}
    transforms = config.get("rgb_camera_transforms") or {}
    camera_names = list(camera.get("names") or CAMERAS)
    if camera_names != list(CAMERAS):
        raise RuntimeError(
            "{} camera order mismatch: expected {} got {}".format(
                config_path,
                list(CAMERAS),
                camera_names,
            )
        )

    loaded_intrinsics = {}
    loaded_transforms = {}
    for cam in CAMERAS:
        intr = intrinsics.get(cam)
        transform = transforms.get(cam)
        if intr is None:
            raise RuntimeError("{} missing intrinsics for {}".format(config_path, cam))
        if transform is None:
            raise RuntimeError("{} missing transform for {}".format(config_path, cam))
        loaded_intrinsics[cam] = {
            "width": int(intr.get("width", camera.get("width", cfg.image_width))),
            "height": int(intr.get("height", camera.get("height", cfg.image_height))),
            "fov_deg": float(intr.get("fov_deg", camera.get("fov", cfg.fov))),
            "fx": float(intr["fx"]),
            "fy": float(intr["fy"]),
            "cx": float(intr["cx"]),
            "cy": float(intr["cy"]),
        }
        loaded_transforms[cam] = normalize_camera_transform(transform)

    return {
        "source": str(config_path),
        "camera": {
            "width": int(camera.get("width", cfg.image_width)),
            "height": int(camera.get("height", cfg.image_height)),
            "fov": float(camera.get("fov", cfg.fov)),
            "names": list(CAMERAS),
        },
        "intrinsics": loaded_intrinsics,
        "transforms": loaded_transforms,
    }


def assert_close(name, left, right, tol):
    if abs(float(left) - float(right)) > float(tol):
        raise RuntimeError("{} mismatch: {} vs {}".format(name, left, right))


def assert_calibration_matches(reference, other, tol):
    for key in ("width", "height", "fov"):
        assert_close("camera.{}".format(key), reference["camera"][key], other["camera"][key], tol)
    for cam in CAMERAS:
        for key in ("width", "height", "fov_deg", "fx", "fy", "cx", "cy"):
            assert_close(
                "{}.intrinsics.{}".format(cam, key),
                reference["intrinsics"][cam][key],
                other["intrinsics"][cam][key],
                tol,
            )
        for key in ("x", "y", "z", "pitch", "yaw", "roll"):
            assert_close(
                "{}.transform.{}".format(cam, key),
                reference["transforms"][cam][key],
                other["transforms"][cam][key],
                tol,
            )


def load_and_check_calibration(sample_dirs, cfg):
    if not sample_dirs:
        raise RuntimeError("cannot load calibration without samples")
    reference = load_sample_calibration(sample_dirs[0], cfg)
    if cfg.check_calibration:
        checked_files = set()
        reference_path = Path(sample_dirs[0]) / "calib" / "sensor_config.json"
        try:
            stat = reference_path.stat()
            checked_files.add((int(stat.st_dev), int(stat.st_ino), int(stat.st_size)))
        except OSError:
            checked_files.add(("path", str(reference_path.resolve())))
        for sample_dir in sample_dirs[1:]:
            config_path = Path(sample_dir) / "calib" / "sensor_config.json"
            try:
                stat = config_path.stat()
                identity = (int(stat.st_dev), int(stat.st_ino), int(stat.st_size))
            except OSError:
                identity = ("path", str(config_path.resolve()))
            if identity in checked_files:
                continue
            try:
                other = load_sample_calibration(sample_dir, cfg)
                assert_calibration_matches(reference, other, cfg.calib_tolerance)
                checked_files.add(identity)
            except RuntimeError as exc:
                raise RuntimeError("calibration check failed for {}: {}".format(sample_dir, exc)) from exc
    return reference


def list_samples(cfg):
    if cfg.manifest:
        manifest = read_manifest(cfg.manifest)
        root = Path(manifest.get("sessions_root") or cfg.sessions_root)
        train_names = manifest.get("splits", {}).get("train", [])
        val_names = manifest.get("splits", {}).get("val", [])
        train = [root / name for name in train_names]
        val = [root / name for name in val_names]
    else:
        root = Path(cfg.sessions_root)
        samples = [
            p
            for p in sorted(root.iterdir())
            if p.is_dir()
            and (p / "targets" / "000000.npz").exists()
            and (p / "labels" / "000000.json").exists()
        ]
        rng = random.Random(cfg.seed)
        rng.shuffle(samples)
        if len(samples) < 2:
            train, val = samples, []
        else:
            n_val = max(1, int(round(len(samples) * float(cfg.val_ratio))))
            n_val = min(n_val, len(samples) - 1)
            val = sorted(samples[:n_val])
            train = sorted(samples[n_val:])

    if cfg.max_train_samples and len(train) > cfg.max_train_samples:
        train = train[: cfg.max_train_samples]
    if cfg.max_val_samples and len(val) > cfg.max_val_samples:
        val = val[: cfg.max_val_samples]
    if not train:
        raise RuntimeError("no train samples found")
    if not val:
        raise RuntimeError("no val samples found")
    return train, val


def image_to_tensor(path, width, height):
    with Image.open(str(path)) as image:
        image = image.convert("RGB")
        if image.size != (width, height):
            image = image.resize((width, height), Image.BILINEAR)
        arr = np.asarray(image, dtype=np.float32)
    tensor = torch.from_numpy(arr).permute(2, 0, 1) / 255.0
    return (tensor - CAMERA_MEAN) / CAMERA_STD


class ManualCVTParkingDataset(Dataset):
    def __init__(self, sample_dirs, cfg):
        self.sample_dirs = [Path(item) for item in sample_dirs]
        self.cfg = cfg

    def __len__(self):
        return len(self.sample_dirs)

    def __getitem__(self, index):
        scene_dir = self.sample_dirs[index]
        cfg = self.cfg
        images = [
            image_to_tensor(
                scene_dir / "images" / cam / "000000.png",
                cfg.image_width,
                cfg.image_height,
            )
            for cam in CAMERAS
        ]
        target_path = scene_dir / "targets" / "000000.npz"
        with np.load(str(target_path), allow_pickle=False) as raw_target:
            target = normalize_target_arrays(
                raw_target,
                cfg,
                source=str(target_path),
            )
        item = {
            "images": torch.stack(images, dim=0),
            "seg_maps": torch.from_numpy(target["seg_maps"]),
            "center_maps": torch.from_numpy(target["center_maps"]),
            "objectness": torch.from_numpy(target["objectness"]),
            "class_targets": torch.from_numpy(target["class_targets"]),
            "corner_targets": torch.from_numpy(target["corner_targets"]),
            "visibility": torch.from_numpy(target["visibility"]),
            "valid_mask": torch.from_numpy(target["valid_mask"]),
            "session": scene_dir.name,
        }
        return item


class MemmapCVTParkingDataset(Dataset):
    def __init__(self, cache_dir, split, cfg):
        self.cache_dir = Path(cache_dir)
        self.split = str(split)
        self.cfg = cfg
        meta_path = self.cache_dir / "meta.json"
        if not meta_path.exists():
            raise RuntimeError("missing cache meta file: {}".format(meta_path))
        meta = read_json(meta_path)
        split_meta = meta.get("splits", {}).get(self.split)
        if not split_meta:
            raise RuntimeError("missing cache split '{}' in {}".format(self.split, meta_path))
        self.names = list(split_meta.get("names") or [])
        self.length = int(split_meta.get("count", len(self.names)))
        if self.length != len(self.names):
            raise RuntimeError(
                "cache split '{}' count mismatch: {} vs {}".format(
                    self.split,
                    self.length,
                    len(self.names),
                )
            )
        self.arrays = None

    def __len__(self):
        return self.length

    def _open_arrays(self):
        if self.arrays is not None:
            return self.arrays
        prefix = self.cache_dir / self.split
        arrays = {
            "images": np.load(str(prefix / "images_uint8.npy"), mmap_mode="r"),
            "seg_maps": np.load(str(prefix / "seg_maps_float16.npy"), mmap_mode="r"),
            "center_maps": np.load(str(prefix / "center_maps_float16.npy"), mmap_mode="r"),
            "objectness": np.load(str(prefix / "objectness_float16.npy"), mmap_mode="r"),
            "class_targets": np.load(str(prefix / "class_targets_float16.npy"), mmap_mode="r"),
            "corner_targets": np.load(str(prefix / "corner_targets_float16.npy"), mmap_mode="r"),
            "visibility": np.load(str(prefix / "visibility_float16.npy"), mmap_mode="r"),
            "valid_mask": np.load(str(prefix / "valid_mask_float16.npy"), mmap_mode="r"),
        }
        if int(arrays["images"].shape[0]) != self.length:
            raise RuntimeError(
                "cache split '{}' image count mismatch: {} vs {}".format(
                    self.split,
                    arrays["images"].shape[0],
                    self.length,
                )
            )
        self.arrays = arrays
        return arrays

    def __getitem__(self, index):
        arrays = self._open_arrays()
        images = torch.from_numpy(np.asarray(arrays["images"][index], dtype=np.float32)) / 255.0
        images = (images - CAMERA_MEAN.view(1, 3, 1, 1)) / CAMERA_STD.view(1, 3, 1, 1)
        target = normalize_target_arrays(
            {
                key: arrays[key][index]
                for key in (
                    "seg_maps",
                    "center_maps",
                    "objectness",
                    "class_targets",
                    "corner_targets",
                    "visibility",
                    "valid_mask",
                )
            },
            self.cfg,
            source="{} cache index {}".format(self.split, index),
        )
        item = {
            "images": images,
            "seg_maps": torch.from_numpy(target["seg_maps"]),
            "center_maps": torch.from_numpy(target["center_maps"]),
            "objectness": torch.from_numpy(target["objectness"]),
            "class_targets": torch.from_numpy(target["class_targets"]),
            "corner_targets": torch.from_numpy(target["corner_targets"]),
            "visibility": torch.from_numpy(target["visibility"]),
            "valid_mask": torch.from_numpy(target["valid_mask"]),
            "session": self.names[index],
        }
        return item


class BlockShuffleSampler(Sampler):
    def __init__(self, length, block_size, seed=42):
        self.length = int(length)
        self.block_size = max(1, int(block_size))
        self.seed = int(seed)
        self.iteration = 0

    def __len__(self):
        return self.length

    def __iter__(self):
        blocks = [
            list(range(start, min(start + self.block_size, self.length)))
            for start in range(0, self.length, self.block_size)
        ]
        rng = random.Random(self.seed + self.iteration)
        self.iteration += 1
        rng.shuffle(blocks)
        for block in blocks:
            for index in block:
                yield index


def conv_bn_act(in_ch, out_ch, kernel=3, stride=1, padding=None):
    if padding is None:
        padding = kernel // 2
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(inplace=True),
    )


class SmallBackbone(nn.Module):
    def __init__(self, image_height, image_width):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                conv_bn_act(3, 32, stride=2),
                conv_bn_act(32, 48, stride=2),
                conv_bn_act(48, 96, stride=2),
                conv_bn_act(96, 160, stride=2),
            ]
        )
        self.endpoint_indices = [2, 3]
        self.out_channels, self.out_shapes = self._infer_shapes(image_height, image_width)
        self.actual_name = "small"

    def _infer_shapes(self, image_height, image_width):
        was_training = self.training
        self.eval()
        outputs = []
        with torch.no_grad():
            x = torch.zeros(1, 3, int(image_height), int(image_width))
            for index, block in enumerate(self.blocks):
                x = block(x)
                if index in self.endpoint_indices:
                    outputs.append(x)
        self.train(was_training)
        return [int(t.shape[1]) for t in outputs], [(int(t.shape[-2]), int(t.shape[-1])) for t in outputs]

    def forward(self, x):
        outputs = []
        for index, block in enumerate(self.blocks):
            x = block(x)
            if index in self.endpoint_indices:
                outputs.append(x)
        return outputs


class TorchvisionEfficientNetBackbone(nn.Module):
    def __init__(self, name, pretrained, endpoints, image_height, image_width):
        super().__init__()
        try:
            from torchvision import models
        except ImportError as exc:
            raise RuntimeError("torchvision is required for EfficientNet backbones") from exc

        requested_name = name
        if name == "efficientnet_v2_b0":
            # Torchvision does not expose EfficientNetV2-B0. Use V2-S as the
            # closest in-tree option; use --backbone efficientnet_b0 for a
            # lighter non-V2 backbone.
            name = "efficientnet_v2_s"

        factories = {
            "efficientnet_v2_s": (
                models.efficientnet_v2_s,
                getattr(models, "EfficientNet_V2_S_Weights", None),
            ),
            "efficientnet_v2_l": (
                models.efficientnet_v2_l,
                getattr(models, "EfficientNet_V2_L_Weights", None),
            ),
            "efficientnet_b0": (
                models.efficientnet_b0,
                getattr(models, "EfficientNet_B0_Weights", None),
            ),
            "efficientnet_b4": (
                models.efficientnet_b4,
                getattr(models, "EfficientNet_B4_Weights", None),
            ),
        }
        if name not in factories:
            raise ValueError("unsupported backbone: {}".format(requested_name))
        factory, weights_cls = factories[name]
        weights = None
        if pretrained and weights_cls is not None:
            weights = weights_cls.DEFAULT
        model = factory(weights=weights)

        layers = list(model.features.children())
        if not layers:
            raise RuntimeError("EfficientNet features are empty")
        self.features = nn.ModuleList(layers)
        self.endpoint_indices = []
        for item in endpoints:
            idx = int(item)
            if idx < 0:
                idx = len(layers) + idx
            self.endpoint_indices.append(max(0, min(idx, len(layers) - 1)))
        self.endpoint_indices = sorted(set(self.endpoint_indices))
        self.out_channels, self.out_shapes = self._infer_shapes(image_height, image_width)
        self.actual_name = name
        self.requested_name = requested_name

    def _infer_shapes(self, image_height, image_width):
        was_training = self.training
        self.eval()
        outputs = []
        with torch.no_grad():
            x = torch.zeros(1, 3, int(image_height), int(image_width))
            for index, layer in enumerate(self.features):
                x = layer(x)
                if index in self.endpoint_indices:
                    outputs.append(x)
        self.train(was_training)
        return [int(t.shape[1]) for t in outputs], [(int(t.shape[-2]), int(t.shape[-1])) for t in outputs]

    def forward(self, x):
        outputs = []
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index in self.endpoint_indices:
                outputs.append(x)
        return outputs


def make_backbone(cfg):
    if cfg.backbone == "small":
        return SmallBackbone(cfg.image_height, cfg.image_width)
    endpoints = [int(item.strip()) for item in cfg.backbone_endpoints.split(",") if item.strip()]
    return TorchvisionEfficientNetBackbone(
        cfg.backbone,
        cfg.pretrained,
        endpoints,
        cfg.image_height,
        cfg.image_width,
    )


def rotation_matrix_carla(pitch_deg, yaw_deg, roll_deg):
    pitch = math.radians(float(pitch_deg))
    yaw = math.radians(float(yaw_deg))
    roll = math.radians(float(roll_deg))
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.asarray(
        [
            [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
            [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
            [sp, -cp * sr, cp * cr],
        ],
        dtype=np.float32,
    )


def make_geometry_raw(feature_h, feature_w, cfg, calibration):
    j = np.arange(feature_w, dtype=np.float32)
    i = np.arange(feature_h, dtype=np.float32)

    per_cam = []
    for cam in CAMERAS:
        intr = calibration["intrinsics"][cam]
        image_width = float(intr["width"])
        image_height = float(intr["height"])
        fx, fy, cx, cy = float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])
        uu, vv = np.meshgrid(
            (j + 0.5) * (image_width / float(feature_w)),
            (i + 0.5) * (image_height / float(feature_h)),
        )
        right = (uu - cx) / fx
        up = -(vv - cy) / fy
        forward = np.ones_like(right)
        ray_cam = np.stack([forward, right, up], axis=-1)
        ray_cam = ray_cam / np.maximum(np.linalg.norm(ray_cam, axis=-1, keepdims=True), 1e-6)
        u_norm = (uu / max(1.0, image_width - 1.0)) * 2.0 - 1.0
        v_norm = (vv / max(1.0, image_height - 1.0)) * 2.0 - 1.0

        transform = calibration["transforms"][cam]
        rot = rotation_matrix_carla(transform["pitch"], transform["yaw"], transform["roll"])
        origin = np.asarray([transform["x"], transform["y"], transform["z"]], dtype=np.float32)
        ray_ego = ray_cam.reshape(-1, 3).dot(rot.T).reshape(feature_h, feature_w, 3)
        origin_grid = np.broadcast_to(origin.reshape(1, 1, 3), (feature_h, feature_w, 3))
        geom = np.concatenate(
            [
                ray_ego,
                origin_grid,
                u_norm[..., None],
                v_norm[..., None],
            ],
            axis=-1,
        )
        per_cam.append(geom.astype(np.float32))
    return torch.from_numpy(np.stack(per_cam, axis=0))


def make_bev_xy(cfg):
    # Match parking_data_collector.label_cell_center_xy:
    # BEV/detection row 0 is ego +x/front, while rows increase toward -x.
    cell_x = (cfg.bev_x_max - cfg.bev_x_min) / float(cfg.query_h)
    cell_y = (cfg.bev_y_max - cfg.bev_y_min) / float(cfg.query_w)
    rows = np.arange(int(cfg.query_h), dtype=np.float32)
    cols = np.arange(int(cfg.query_w), dtype=np.float32)
    xs = cfg.bev_x_max - (rows + 0.5) * cell_x
    ys = cfg.bev_y_min + (cols + 0.5) * cell_y
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    return torch.from_numpy(np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2))


class CrossViewAttentionBlock(nn.Module):
    def __init__(self, dim, heads, ffn_dim, dropout):
        super().__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, query, image_tokens):
        attn_out, _ = self.attn(
            self.q_norm(query),
            self.kv_norm(image_tokens),
            self.kv_norm(image_tokens),
            need_weights=False,
        )
        query = query + self.dropout(attn_out)
        query = query + self.ffn(self.ffn_norm(query))
        return query


class UpsampleHead(nn.Module):
    def __init__(self, in_dim, out_channels):
        super().__init__()
        self.conv1 = conv_bn_act(in_dim, 192)
        self.conv2 = conv_bn_act(192, 128)
        self.conv3 = conv_bn_act(128, 96)
        self.out = nn.Conv2d(96, out_channels, 1)

    def forward(self, x, output_size):
        x = self.conv1(x)
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.conv2(x)
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.conv3(x)
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return self.out(x)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = conv_bn_act(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.conv2(self.conv1(x)))


class PolygonResNetDecoder(nn.Module):
    def __init__(self, in_dim, channels, blocks):
        super().__init__()
        channels = int(channels)
        blocks = int(blocks)
        if channels <= 0:
            channels = int(in_dim)
        self.out_dim = channels
        self.in_proj = conv_bn_act(in_dim, channels)
        self.blocks = nn.Sequential(
            *[ResidualConvBlock(channels) for _ in range(max(0, blocks))]
        )

    def forward(self, x):
        return self.blocks(self.in_proj(x))


class PolygonYoloHead(nn.Module):
    def __init__(self, dim, num_anchors, num_classes):
        super().__init__()
        self.num_anchors = int(num_anchors)
        self.num_classes = int(num_classes)
        self.channels_per_anchor = 1 + self.num_classes + 8 + 4
        self.net = nn.Sequential(
            conv_bn_act(dim, dim),
            conv_bn_act(dim, dim),
            nn.Conv2d(
                dim,
                self.num_anchors * self.channels_per_anchor,
                1,
            ),
        )

    def forward(self, x):
        out = self.net(x)
        bsz, _, h, w = out.shape
        return out.view(
            bsz,
            self.num_anchors,
            self.channels_per_anchor,
            h,
            w,
        )


class CAAGridCVTParkingModel(nn.Module):
    def __init__(self, cfg, calibration):
        super().__init__()
        self.cfg = cfg
        self.class_names = validate_model_schema(cfg)
        self.calibration = calibration
        self.backbone = make_backbone(cfg)
        dim = int(cfg.d_model)
        self.feature_projs = nn.ModuleList(
            [nn.Conv2d(ch, dim, 1) for ch in self.backbone.out_channels]
        )
        self.geometry_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(8, dim),
                    nn.GELU(),
                    nn.Linear(dim, dim),
                )
                for _ in self.backbone.out_channels
            ]
        )
        for index, shape in enumerate(self.backbone.out_shapes):
            geom = make_geometry_raw(shape[0], shape[1], cfg, calibration)
            self.register_buffer("geometry_raw_{}".format(index), geom, persistent=False)

        self.camera_embed = nn.Parameter(torch.randn(len(CAMERAS), dim) * 0.02)
        self.level_embed = nn.Parameter(torch.randn(len(self.backbone.out_channels), dim) * 0.02)
        self.bev_queries = nn.Parameter(torch.randn(1, cfg.query_h * cfg.query_w, dim) * 0.02)
        self.register_buffer("bev_xy", make_bev_xy(cfg), persistent=False)
        self.bev_pos_mlp = nn.Sequential(
            nn.Linear(2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.cross_blocks = nn.ModuleList(
            [
                CrossViewAttentionBlock(dim, cfg.heads, cfg.ffn_dim, cfg.dropout)
                for _ in self.backbone.out_channels
            ]
        )
        self.out_norm = nn.LayerNorm(dim)
        self.seg_head = UpsampleHead(dim, cfg.num_classes)
        self.center_head = UpsampleHead(dim, cfg.num_classes)
        if bool(cfg.poly_resnet_decoder):
            self.poly_decoder = PolygonResNetDecoder(
                dim,
                cfg.poly_decoder_channels,
                cfg.poly_decoder_blocks,
            )
            poly_dim = self.poly_decoder.out_dim
        else:
            self.poly_decoder = nn.Identity()
            poly_dim = dim
        self.poly_head = PolygonYoloHead(
            poly_dim,
            cfg.num_anchors,
            cfg.num_classes,
        )

    def make_image_tokens(self, feature, level_index):
        cfg = self.cfg
        bcam, _, h, w = feature.shape
        bsz = bcam // len(CAMERAS)
        feat = self.feature_projs[level_index](feature)
        feat = feat.view(bsz, len(CAMERAS), cfg.d_model, h, w).permute(0, 1, 3, 4, 2)
        geom_raw = getattr(self, "geometry_raw_{}".format(level_index)).to(
            device=feature.device,
            dtype=feature.dtype,
        )
        geom = self.geometry_mlps[level_index](geom_raw)
        cam = self.camera_embed.view(1, len(CAMERAS), 1, 1, cfg.d_model)
        level = self.level_embed[level_index].view(1, 1, 1, 1, cfg.d_model)
        tokens = feat + geom.unsqueeze(0) + cam + level
        return tokens.reshape(bsz, len(CAMERAS) * h * w, cfg.d_model)

    def forward(self, batch):
        images = batch["images"]
        bsz, cams, channels, height, width = images.shape
        if cams != len(CAMERAS):
            raise ValueError("expected {} cameras, got {}".format(len(CAMERAS), cams))
        x = images.reshape(bsz * cams, channels, height, width)
        features = self.backbone(x)
        bev_pos = self.bev_pos_mlp(self.bev_xy.to(device=images.device, dtype=images.dtype))
        bev = self.bev_queries.to(dtype=images.dtype) + bev_pos.unsqueeze(0)
        bev = bev.expand(bsz, -1, -1)
        for level_index, feature in enumerate(features):
            tokens = self.make_image_tokens(feature, level_index)
            bev = self.cross_blocks[level_index](bev, tokens)
        bev_tokens = self.out_norm(bev)
        bev_map = (
            bev_tokens.view(bsz, self.cfg.query_h, self.cfg.query_w, self.cfg.d_model)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        seg_logits = self.seg_head(bev_map, (self.cfg.output_height, self.cfg.output_width))
        center_logits = self.center_head(bev_map, (self.cfg.output_height, self.cfg.output_width))
        poly_features = self.poly_decoder(bev_map)
        poly_raw = self.poly_head(poly_features)
        return {
            "bev_tokens": bev_tokens,
            "bev_map": bev_map,
            "poly_features": poly_features,
            "seg_logits": seg_logits,
            "center_logits": center_logits,
            "poly_raw": poly_raw,
        }


def masked_mean(loss, mask):
    mask = mask.expand_as(loss)
    denom = mask.sum().clamp_min(1.0)
    return (loss * mask).sum() / denom


def cell_center_grid(cfg, device, dtype):
    xy = make_bev_xy(cfg).to(device=device, dtype=dtype)
    xy = xy.view(cfg.query_h, cfg.query_w, 2).permute(2, 0, 1)
    return xy.view(1, 1, 1, 2, cfg.query_h, cfg.query_w)


def offsets_to_xy(offsets, cfg):
    bsz, anchors, _, h, w = offsets.shape
    pts = offsets.view(bsz, anchors, 4, 2, h, w)
    centers = cell_center_grid(cfg, offsets.device, offsets.dtype)
    return centers + pts * float(cfg.offset_scale)


def cross2d(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def polygon_area_xy(points):
    x = points[:, 0]
    y = points[:, 1]
    area2 = (x * torch.roll(y, -1) - y * torch.roll(x, -1)).sum()
    return 0.5 * area2.abs()


def polygon_area_batch(points):
    x = points[..., 0]
    y = points[..., 1]
    area2 = (x * torch.roll(y, -1, dims=1) - y * torch.roll(x, -1, dims=1)).sum(dim=1)
    return 0.5 * area2.abs()


def order_polygon_ccw(points):
    center = points.mean(dim=0)
    angles = torch.atan2(points[:, 1] - center[1], points[:, 0] - center[0])
    order = torch.argsort(angles)
    return points[order]


def order_polygon_ccw_batch(points):
    center = points.mean(dim=1, keepdim=True)
    angles = torch.atan2(points[..., 1] - center[..., 1], points[..., 0] - center[..., 0])
    order = torch.argsort(angles, dim=1)
    return points.gather(1, order.unsqueeze(-1).expand(-1, -1, 2))


def masked_polygon_area(points, valid):
    count = valid.long().sum(dim=1)
    weights = valid.to(dtype=points.dtype).unsqueeze(-1)
    center = (points * weights).sum(dim=1, keepdim=True) / count.clamp_min(1).to(points.dtype).view(-1, 1, 1)
    angles = torch.atan2(points[..., 1] - center[..., 1], points[..., 0] - center[..., 0])
    angles = torch.where(valid, angles, angles.new_full(angles.shape, 1.0e9))
    order = torch.argsort(angles, dim=1)
    sorted_points = points.gather(1, order.unsqueeze(-1).expand(-1, -1, 2))
    m = int(points.shape[1])
    pos = torch.arange(m, device=points.device).view(1, m)
    edge_mask = pos < count.view(-1, 1)
    next_points = torch.roll(sorted_points, -1, dims=1)
    first_points = sorted_points[:, :1, :].expand(-1, m, -1)
    last_valid = pos == (count.view(-1, 1) - 1)
    next_points = torch.where(last_valid.unsqueeze(-1), first_points, next_points)
    area2 = (cross2d(sorted_points, next_points) * edge_mask.to(points.dtype)).sum(dim=1)
    area = 0.5 * area2.abs()
    return torch.where(count >= 3, area, area.new_zeros(area.shape))


def points_in_convex_polygon(points, polygon, eps=1e-6):
    edge_start = polygon
    edge_end = torch.roll(polygon, -1, dims=1)
    edges = edge_end - edge_start
    rel = points.unsqueeze(2) - edge_start.unsqueeze(1)
    cross = cross2d(edges.unsqueeze(1), rel)
    return (cross >= -eps).all(dim=2)


def segment_intersections_batch(poly_a, poly_b, eps=1e-6):
    a0 = poly_a
    a1 = torch.roll(poly_a, -1, dims=1)
    b0 = poly_b
    b1 = torch.roll(poly_b, -1, dims=1)
    p = a0.unsqueeze(2)
    r = (a1 - a0).unsqueeze(2)
    q = b0.unsqueeze(1)
    s = (b1 - b0).unsqueeze(1)
    denom = cross2d(r, s)
    safe = torch.where(denom.abs() < eps, denom.new_full(denom.shape, eps), denom)
    qmp = q - p
    t = cross2d(qmp, s) / safe
    u = cross2d(qmp, r) / safe
    valid = (denom.abs() >= eps) & (t >= -eps) & (t <= 1.0 + eps) & (u >= -eps) & (u <= 1.0 + eps)
    points = p + t.unsqueeze(-1) * r
    return points.reshape(poly_a.shape[0], 16, 2), valid.reshape(poly_a.shape[0], 16)


def point_in_triangle_batch(point, a, b, c, eps=1e-7):
    area = cross2d(b - a, c - a)
    s1 = cross2d(b - a, point - a)
    s2 = cross2d(c - b, point - b)
    s3 = cross2d(a - c, point - c)
    pos = (s1 >= -eps) & (s2 >= -eps) & (s3 >= -eps)
    neg = (s1 <= eps) & (s2 <= eps) & (s3 <= eps)
    return (area.abs() > eps) & (pos | neg)


_HULL_TRIANGLE_CACHE = {}


def hull_vertex_mask(points):
    n = int(points.shape[1])
    key = (n, points.device.type, points.device.index)
    triples = _HULL_TRIANGLE_CACHE.get(key)
    if triples is None:
        triples = []
        for i in range(n):
            item = []
            for a in range(n):
                for b in range(a + 1, n):
                    for c in range(b + 1, n):
                        if i not in (a, b, c):
                            item.append((a, b, c))
            triples.append(item)
        _HULL_TRIANGLE_CACHE[key] = triples
    keep = torch.ones(points.shape[:2], dtype=torch.bool, device=points.device)
    for i, item in enumerate(triples):
        inside_any = torch.zeros(points.shape[0], dtype=torch.bool, device=points.device)
        point = points[:, i, :]
        for a, b, c in item:
            inside_any = inside_any | point_in_triangle_batch(point, points[:, a, :], points[:, b, :], points[:, c, :])
        keep[:, i] = ~inside_any
    return keep


def convex_polygon_giou_batch(pred_points, target_points, eps=1e-6):
    pred = order_polygon_ccw_batch(pred_points)
    target = order_polygon_ccw_batch(target_points)
    pred_area = polygon_area_batch(pred)
    target_area = polygon_area_batch(target)
    pred_inside = points_in_convex_polygon(pred, target)
    target_inside = points_in_convex_polygon(target, pred)
    inter_points, inter_valid = segment_intersections_batch(pred, target)
    candidates = torch.cat([pred, target, inter_points], dim=1)
    valid = torch.cat([pred_inside, target_inside, inter_valid], dim=1)
    inter_area = masked_polygon_area(candidates, valid)
    union = (pred_area + target_area - inter_area).clamp_min(eps)
    iou = inter_area / union

    hull_points = torch.cat([pred, target], dim=1)
    hull_valid = hull_vertex_mask(hull_points)
    enclosing_area = masked_polygon_area(hull_points, hull_valid).clamp_min(eps)
    return iou - (enclosing_area - union) / enclosing_area


def convex_polygon_giou_loss(pred_offsets, target_offsets, valid_mask, cfg):
    pred_offsets = pred_offsets.float()
    target_offsets = target_offsets.float()
    valid_mask = valid_mask.float()
    pred_xy = offsets_to_xy(pred_offsets, cfg)
    target_xy = offsets_to_xy(target_offsets, cfg)
    pred_polys = pred_xy.permute(0, 1, 4, 5, 2, 3)
    target_polys = target_xy.permute(0, 1, 4, 5, 2, 3)
    valid = valid_mask.squeeze(2) > 0.5
    if int(valid.sum().detach().cpu()) == 0:
        return pred_offsets.sum() * 0.0

    pred_valid = pred_polys[valid]
    target_valid = target_polys[valid]
    giou = convex_polygon_giou_batch(pred_valid, target_valid)
    return (1.0 - giou).mean()


def binary_focal_loss_with_logits(logits, targets, alpha=0.25, gamma=2.0, reduction="mean"):
    prob = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * (1.0 - p_t).pow(gamma) * ce
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def soft_dice_loss_with_logits(logits, targets, eps=1.0):
    prob = torch.sigmoid(logits)
    prob = prob.flatten(2)
    targets = targets.flatten(2)
    intersection = (prob * targets).sum(dim=2)
    denom = prob.sum(dim=2) + targets.sum(dim=2)
    dice = (2.0 * intersection + eps) / (denom + eps)
    return 1.0 - dice.mean()


def effective_loss_weights(cfg):
    polygon_giou_weight = float(getattr(cfg, "loss_polygon_giou", 0.0))
    if polygon_giou_weight == 0.0:
        polygon_giou_weight = float(getattr(cfg, "loss_bbox_giou", 0.0))
    weights = {
        "seg": cfg.loss_seg,
        "center": cfg.loss_center,
        "objectness": cfg.loss_objectness,
        "class": cfg.loss_class,
        "corner": cfg.loss_corner_distance,
        "polygon_giou": polygon_giou_weight,
        "visibility": cfg.loss_visibility,
    }
    if cfg.loss_stage <= 1:
        weights.update({"objectness": 0.0, "class": 0.0, "corner": 0.0, "polygon_giou": 0.0, "visibility": 0.0})
    elif cfg.loss_stage == 2:
        weights.update({"polygon_giou": 0.0, "visibility": 0.0})
    return weights


def compute_loss(outputs, batch, cfg):
    class_names = validate_model_schema(cfg)
    num_classes = len(class_names)
    weights = effective_loss_weights(cfg)
    seg_targets = batch["seg_maps"]
    center_targets = batch["center_maps"]
    object_targets = batch["objectness"]
    class_targets = batch["class_targets"]
    corner_targets = batch["corner_targets"]
    visibility_targets = batch["visibility"]
    valid_mask = batch["valid_mask"]

    poly = outputs["poly_raw"]
    expected_poly_channels = polygon_channels_per_anchor(cfg)
    if int(poly.shape[1]) != int(cfg.num_anchors):
        raise RuntimeError(
            "poly anchor mismatch: output={} config={}".format(
                poly.shape[1],
                cfg.num_anchors,
            )
        )
    if int(poly.shape[2]) != expected_poly_channels:
        raise RuntimeError(
            "poly channel mismatch: output={} expected={}".format(
                poly.shape[2],
                expected_poly_channels,
            )
        )
    if int(outputs["seg_logits"].shape[1]) != num_classes:
        raise RuntimeError("segmentation class count mismatch")
    if int(outputs["center_logits"].shape[1]) != num_classes:
        raise RuntimeError("center class count mismatch")

    class_start = 1
    class_end = class_start + num_classes
    corner_end = class_end + 8
    visibility_end = corner_end + 4
    object_logits = poly[:, :, 0:1]
    class_logits = poly[:, :, class_start:class_end]
    corner_pred = poly[:, :, class_end:corner_end]
    visibility_logits = poly[:, :, corner_end:visibility_end]

    losses = {}
    losses["seg_focal"] = binary_focal_loss_with_logits(
        outputs["seg_logits"],
        seg_targets,
        alpha=cfg.focal_alpha,
        gamma=cfg.focal_gamma,
    )
    losses["seg_dice"] = soft_dice_loss_with_logits(outputs["seg_logits"], seg_targets)
    losses["seg"] = losses["seg_focal"] + float(cfg.loss_seg_dice) * losses["seg_dice"]
    losses["center"] = binary_focal_loss_with_logits(
        outputs["center_logits"],
        center_targets,
        alpha=cfg.focal_alpha,
        gamma=cfg.focal_gamma,
    )
    losses["objectness"] = binary_focal_loss_with_logits(
        object_logits,
        object_targets,
        alpha=cfg.focal_alpha,
        gamma=cfg.focal_gamma,
    )
    positive_mask = valid_mask.squeeze(2) > 0.5
    if bool(positive_mask.any()):
        if str(cfg.class_activation).lower() == "sigmoid":
            class_raw = F.binary_cross_entropy_with_logits(
                class_logits,
                class_targets,
                reduction="none",
            )
            losses["class"] = masked_mean(class_raw, valid_mask)
        else:
            class_ids = class_targets.argmax(dim=2)
            logits_at_objects = (
                class_logits.permute(0, 1, 3, 4, 2)[positive_mask]
            )
            ids_at_objects = class_ids[positive_mask]
            class_weights = class_logits.new_ones((num_classes,))
            if "pedestrian" in class_names:
                class_weights[class_names.index("pedestrian")] = float(
                    cfg.pedestrian_class_weight
                )
            losses["class"] = F.cross_entropy(
                logits_at_objects,
                ids_at_objects,
                weight=class_weights,
            )
    else:
        losses["class"] = class_logits.sum() * 0.0
    corner_raw = F.smooth_l1_loss(corner_pred, corner_targets, reduction="none")
    losses["corner"] = masked_mean(corner_raw, valid_mask)
    if float(weights.get("polygon_giou", 0.0)) > 0.0:
        losses["polygon_giou"] = convex_polygon_giou_loss(corner_pred, corner_targets, valid_mask, cfg)
    else:
        losses["polygon_giou"] = corner_pred.sum() * 0.0
    vis_raw = F.binary_cross_entropy_with_logits(visibility_logits, visibility_targets, reduction="none")
    parking_mask = valid_mask * class_targets[:, :, 0:1]
    if float(weights.get("visibility", 0.0)) > 0.0:
        losses["visibility"] = masked_mean(vis_raw, parking_mask)
    else:
        losses["visibility"] = visibility_logits.sum() * 0.0

    total = torch.zeros((), device=outputs["seg_logits"].device)
    for key, weight in weights.items():
        total = total + float(weight) * losses[key]
    losses["total"] = total
    return losses


def batch_to_device(batch, device):
    result = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            result[key] = value.to(device, non_blocking=True)
        else:
            result[key] = value
    return result


def autocast_context(device, cfg):
    if not cfg.amp or device.type != "cuda":
        return torch.amp.autocast(device_type=device.type, enabled=False)
    dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
    return torch.amp.autocast(device_type=device.type, dtype=dtype)


def make_scaler(device, cfg):
    enabled = bool(cfg.amp and device.type == "cuda" and cfg.amp_dtype == "fp16")
    return torch.amp.GradScaler("cuda", enabled=enabled)


def make_scheduler(optimizer, cfg, steps_per_epoch):
    if str(cfg.scheduler).lower() in ("", "none", "off"):
        return None
    if str(cfg.scheduler).lower() != "onecycle":
        raise ValueError("unsupported scheduler: {}".format(cfg.scheduler))
    if steps_per_epoch <= 0:
        raise ValueError("steps_per_epoch must be positive for OneCycleLR")
    div_factor = max(float(cfg.lr_max) / max(float(cfg.lr_start), 1e-12), 1.0)
    final_div_factor = max(float(cfg.lr_start) / max(float(cfg.final_lr), 1e-12), 1.0)
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(cfg.lr_max),
        epochs=int(cfg.epochs),
        steps_per_epoch=int(steps_per_epoch),
        pct_start=float(cfg.onecycle_pct_start),
        div_factor=div_factor,
        final_div_factor=final_div_factor,
    )


def format_metrics(prefix, metrics):
    keys = (
        "total",
        "seg",
        "seg_focal",
        "seg_dice",
        "center",
        "objectness",
        "class",
        "corner",
        "polygon_giou",
        "visibility",
    )
    parts = [prefix]
    for key in keys:
        if key in metrics:
            parts.append("{}={:.5f}".format(key, float(metrics[key])))
    return " ".join(parts)


def run_epoch(model, loader, cfg, device, optimizer=None, scaler=None, scheduler=None, epoch=0):
    training = optimizer is not None
    model.train(training)
    sums = {}
    count = 0
    start = time.time()
    for step, batch in enumerate(loader, start=1):
        batch = batch_to_device(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, cfg):
            outputs = model(batch)
            losses = compute_loss(outputs, batch, cfg)
        if training:
            scaler.scale(losses["total"]).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip))
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

        bsz = int(batch["images"].shape[0])
        count += bsz
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + float(value.detach().cpu()) * bsz
        if training and cfg.log_every > 0 and step % cfg.log_every == 0:
            avg = {key: value / max(1, count) for key, value in sums.items()}
            print(
                "epoch={} step={}/{} {} elapsed={:.1f}s".format(
                    epoch,
                    step,
                    len(loader),
                    format_metrics("train", avg),
                    time.time() - start,
                ),
                flush=True,
            )
    return {key: value / max(1, count) for key, value in sums.items()}


def save_checkpoint(path, model, optimizer, scheduler, cfg, epoch, val_loss, train_samples, val_samples):
    module = model.module if hasattr(model, "module") else model
    class_names = validate_model_schema(cfg)
    payload = {
        "model_state": module.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "config": asdict(cfg),
        "calibration": getattr(module, "calibration", None),
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "train_samples": [Path(p).name for p in train_samples],
        "val_samples": [Path(p).name for p in val_samples],
        "saved_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "camera_names": CAMERAS,
        "target_schema": {
            "version": "cvt_parking_vehicle_pedestrian_v1"
            if "pedestrian" in class_names
            else "cvt_parking_vehicle_legacy_v1",
            "class_names": list(class_names),
            "num_classes": int(cfg.num_classes),
            "num_anchors": int(cfg.num_anchors),
            "class_activation": str(cfg.class_activation),
            "channels_per_anchor": int(
                polygon_channels_per_anchor(cfg)
            ),
        },
    }
    torch.save(payload, str(path))


def load_resume_checkpoint(path, model, optimizer, scheduler, device):
    checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    if optimizer is not None and checkpoint.get("optimizer_state") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler is not None and checkpoint.get("scheduler_state") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    return checkpoint


def load_init_checkpoint(path, model, cfg):
    """Load shared weights and expand legacy output heads into a new schema."""
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    source_state = checkpoint.get("model_state") or checkpoint.get("state_dict")
    if source_state is None:
        raise RuntimeError("init checkpoint has no model state: {}".format(path))
    source_schema = checkpoint_output_schema(checkpoint)
    target_schema = {
        "class_names": validate_model_schema(cfg),
        "num_classes": int(cfg.num_classes),
        "num_anchors": int(cfg.num_anchors),
    }
    target_state = model.state_dict()
    copied_exact = []
    skipped = []
    special_keys = {
        "seg_head.out.weight",
        "seg_head.out.bias",
        "center_head.out.weight",
        "center_head.out.bias",
        "poly_head.net.2.weight",
        "poly_head.net.2.bias",
    }
    for key, source_value in source_state.items():
        if key in special_keys:
            continue
        target_value = target_state.get(key)
        if target_value is not None and tuple(target_value.shape) == tuple(source_value.shape):
            target_state[key] = source_value.to(dtype=target_value.dtype)
            copied_exact.append(key)
        else:
            skipped.append(key)

    shared_classes = min(
        int(source_schema["num_classes"]),
        int(target_schema["num_classes"]),
    )
    for prefix in ("seg_head.out", "center_head.out"):
        for suffix in ("weight", "bias"):
            key = "{}.{}".format(prefix, suffix)
            source_value = source_state.get(key)
            target_value = target_state.get(key)
            if source_value is None or target_value is None:
                continue
            if tuple(source_value.shape[1:]) != tuple(target_value.shape[1:]):
                skipped.append(key)
                continue
            expanded = target_value.clone()
            expanded[:shared_classes] = source_value[:shared_classes].to(
                dtype=expanded.dtype
            )
            target_state[key] = expanded

    source_classes = int(source_schema["num_classes"])
    source_anchors = int(source_schema["num_anchors"])
    target_classes = int(target_schema["num_classes"])
    target_anchors = int(target_schema["num_anchors"])
    source_per_anchor = 1 + source_classes + 8 + 4
    target_per_anchor = 1 + target_classes + 8 + 4
    for suffix in ("weight", "bias"):
        key = "poly_head.net.2.{}".format(suffix)
        source_value = source_state.get(key)
        target_value = target_state.get(key)
        if source_value is None or target_value is None:
            continue
        if int(source_value.shape[0]) != source_anchors * source_per_anchor:
            raise RuntimeError("{} source schema/shape mismatch".format(key))
        if int(target_value.shape[0]) != target_anchors * target_per_anchor:
            raise RuntimeError("{} target schema/shape mismatch".format(key))
        if tuple(source_value.shape[1:]) != tuple(target_value.shape[1:]):
            skipped.append(key)
            continue
        source_view = source_value.view(
            source_anchors,
            source_per_anchor,
            *source_value.shape[1:]
        )
        expanded = target_value.clone().view(
            target_anchors,
            target_per_anchor,
            *target_value.shape[1:]
        )
        for target_anchor in range(target_anchors):
            source_anchor = min(target_anchor, source_anchors - 1)
            expanded[target_anchor, 0] = source_view[source_anchor, 0].to(
                dtype=expanded.dtype
            )
            expanded[
                target_anchor,
                1:1 + shared_classes,
            ] = source_view[
                source_anchor,
                1:1 + shared_classes,
            ].to(dtype=expanded.dtype)
            source_corner_start = 1 + source_classes
            target_corner_start = 1 + target_classes
            expanded[
                target_anchor,
                target_corner_start:target_corner_start + 8,
            ] = source_view[
                source_anchor,
                source_corner_start:source_corner_start + 8,
            ].to(dtype=expanded.dtype)
            source_visibility_start = source_corner_start + 8
            target_visibility_start = target_corner_start + 8
            expanded[
                target_anchor,
                target_visibility_start:target_visibility_start + 4,
            ] = source_view[
                source_anchor,
                source_visibility_start:source_visibility_start + 4,
            ].to(dtype=expanded.dtype)
        target_state[key] = expanded.reshape_as(target_value)

    model.load_state_dict(target_state, strict=True)
    return {
        "path": str(path),
        "source_schema": source_schema,
        "target_schema": target_schema,
        "copied_exact_tensors": len(copied_exact),
        "skipped_tensors": sorted(set(skipped)),
    }


def load_best_state_for_resume(resume_path, fallback_checkpoint):
    best_path = Path(resume_path).with_name("best.pt")
    if best_path.exists():
        best_checkpoint = torch.load(str(best_path), map_location="cpu", weights_only=False)
        best_val = float(best_checkpoint.get("val_loss", math.inf))
        best_epoch = int(best_checkpoint.get("epoch", 0))
        return best_val, best_epoch
    best_val = float(fallback_checkpoint.get("val_loss", math.inf))
    best_epoch = int(fallback_checkpoint.get("epoch", 0))
    return best_val, best_epoch


def build_loaders(cfg, device):
    train_samples, val_samples = list_samples(cfg)
    calibration = load_and_check_calibration(train_samples + val_samples, cfg)
    if cfg.cache_dir:
        train_ds = MemmapCVTParkingDataset(cfg.cache_dir, "train", cfg)
        val_ds = MemmapCVTParkingDataset(cfg.cache_dir, "val", cfg)
        if len(train_ds) != len(train_samples):
            raise RuntimeError(
                "train cache length mismatch: cache={} manifest={}".format(
                    len(train_ds),
                    len(train_samples),
                )
            )
        if len(val_ds) != len(val_samples):
            raise RuntimeError(
                "val cache length mismatch: cache={} manifest={}".format(
                    len(val_ds),
                    len(val_samples),
                )
            )
    else:
        train_ds = ManualCVTParkingDataset(train_samples, cfg)
        val_ds = ManualCVTParkingDataset(val_samples, cfg)
    loader_kwargs = {
        "num_workers": int(cfg.num_workers),
        "pin_memory": device.type == "cuda",
    }
    if cfg.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    train_sampler = None
    train_shuffle = True
    if cfg.cache_dir and int(cfg.cache_block_shuffle) > 0:
        train_sampler = BlockShuffleSampler(
            len(train_ds),
            int(cfg.cache_block_shuffle),
            int(cfg.seed),
        )
        train_shuffle = False
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        drop_last=False,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    return train_loader, val_loader, train_samples, val_samples, calibration


def main():
    args = parse_args()
    cfg = TrainConfig(**{key: getattr(args, key) for key in asdict(TrainConfig()).keys()})
    class_names = validate_model_schema(cfg)
    if cfg.resume and cfg.init_checkpoint:
        raise ValueError("--resume and --init-checkpoint are mutually exclusive")
    set_seed(cfg.seed)
    device = select_device(cfg.device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    train_loader, val_loader, train_samples, val_samples, calibration = build_loaders(cfg, device)
    model = CAAGridCVTParkingModel(cfg, calibration).to(device)
    init_report = None
    if cfg.init_checkpoint:
        init_report = load_init_checkpoint(cfg.init_checkpoint, model, cfg)
        print(
            "initialized checkpoint={} source_schema={} target_schema={} copied_exact={}".format(
                cfg.init_checkpoint,
                init_report["source_schema"],
                init_report["target_schema"],
                init_report["copied_exact_tensors"],
            ),
            flush=True,
        )
    if cfg.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)
        print("torch.compile enabled", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg.lr_start),
        weight_decay=float(cfg.weight_decay),
    )
    scheduler = make_scheduler(optimizer, cfg, len(train_loader))
    scaler = make_scaler(device, cfg)

    resume_epoch = 0
    best_val = math.inf
    best_epoch = 0
    if cfg.resume:
        resume_path = Path(cfg.resume)
        resume_checkpoint = load_resume_checkpoint(resume_path, model, optimizer, scheduler, device)
        resume_epoch = int(resume_checkpoint.get("epoch", 0))
        best_val, best_epoch = load_best_state_for_resume(resume_path, resume_checkpoint)
        print(
            "resumed checkpoint={} epoch={} best_epoch={} best_val={:.5f}".format(
                resume_path,
                resume_epoch,
                best_epoch,
                best_val,
            ),
            flush=True,
        )

    actual_backbone = getattr(model.backbone, "actual_name", cfg.backbone)
    print("device={}".format(device), flush=True)
    if device.type == "cuda":
        print("gpu={}".format(torch.cuda.get_device_name(0)), flush=True)
    print("samples train={} val={}".format(len(train_samples), len(val_samples)), flush=True)
    print("cache_dir={}".format(cfg.cache_dir if cfg.cache_dir else "none"), flush=True)
    print("cache_block_shuffle={}".format(cfg.cache_block_shuffle), flush=True)
    print(
        "target_schema classes={} num_classes={} num_anchors={} channels_per_anchor={}".format(
            class_names,
            cfg.num_classes,
            cfg.num_anchors,
            polygon_channels_per_anchor(cfg),
        ),
        flush=True,
    )
    print("calibration_source={}".format(calibration["source"]), flush=True)
    print(
        "calibration camera={} fov={}".format(
            (calibration["camera"]["width"], calibration["camera"]["height"]),
            calibration["camera"]["fov"],
        ),
        flush=True,
    )
    print(
        "model backbone={} actual={} endpoints={} feature_shapes={} d_model={}".format(
            cfg.backbone,
            actual_backbone,
            getattr(model.backbone, "endpoint_indices", "n/a"),
            getattr(model.backbone, "out_shapes", "n/a"),
            cfg.d_model,
        ),
        flush=True,
    )
    print(
        "loss_stage={} weights={}".format(cfg.loss_stage, effective_loss_weights(cfg)),
        flush=True,
    )
    print(
        "poly_resnet_decoder={} blocks={} channels={}".format(
            cfg.poly_resnet_decoder,
            cfg.poly_decoder_blocks,
            cfg.poly_decoder_channels,
        ),
        flush=True,
    )
    print(
        "optimizer=adamw lr_start={} lr_max={} scheduler={}".format(
            cfg.lr_start,
            cfg.lr_max,
            cfg.scheduler,
        ),
        flush=True,
    )

    if cfg.dry_run:
        batch = next(iter(train_loader))
        batch = batch_to_device(batch, device)
        model.train()
        with autocast_context(device, cfg):
            outputs = model(batch)
            losses = compute_loss(outputs, batch, cfg)
        print(format_metrics("dry_run", {key: float(value.detach().cpu()) for key, value in losses.items()}), flush=True)
        for key in ("images", "seg_maps", "center_maps", "objectness", "class_targets", "corner_targets"):
            print("{}={}".format(key, tuple(batch[key].shape)), flush=True)
        for key in ("bev_tokens", "bev_map", "poly_features", "seg_logits", "center_logits", "poly_raw"):
            print("{}={}".format(key, tuple(outputs[key].shape)), flush=True)
        return 0

    bad_epochs = 0
    start_epoch = resume_epoch + 1
    if start_epoch > int(cfg.epochs):
        print(
            "resume checkpoint epoch={} is already at or beyond epochs={}".format(
                resume_epoch,
                cfg.epochs,
            ),
            flush=True,
        )
        return 0
    for epoch in range(start_epoch, int(cfg.epochs) + 1):
        print("\n[epoch {}/{}]".format(epoch, cfg.epochs), flush=True)
        train_metrics = run_epoch(
            model,
            train_loader,
            cfg,
            device,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            epoch=epoch,
        )
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, cfg, device, optimizer=None, scaler=None, epoch=epoch)
        print(format_metrics("train", train_metrics), flush=True)
        print(format_metrics("val  ", val_metrics), flush=True)
        save_checkpoint(out_dir / "last.pt", model, optimizer, scheduler, cfg, epoch, val_metrics["total"], train_samples, val_samples)
        if val_metrics["total"] < best_val:
            best_val = val_metrics["total"]
            best_epoch = epoch
            bad_epochs = 0
            save_checkpoint(out_dir / "best.pt", model, optimizer, scheduler, cfg, epoch, best_val, train_samples, val_samples)
            print("saved best.pt val_total={:.5f}".format(best_val), flush=True)
        else:
            bad_epochs += 1
            print("no improvement bad_epochs={}/{}".format(bad_epochs, cfg.patience), flush=True)
            if cfg.patience > 0 and bad_epochs >= cfg.patience:
                print("early stop epoch={} best_epoch={} best_val={:.5f}".format(epoch, best_epoch, best_val), flush=True)
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
