"""Town05 parking-lot ground truth used by CVT collection and RL training.

The loader deliberately consumes the same ``parking_slots.json`` artifact that
was written by ``parking_data_collector.py``.  Training therefore fails fast
when the real map is unavailable instead of silently switching to a synthetic
lot with invented dimensions.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple


EXPECTED_CARLA_MAP = "Town05"
EXPECTED_SLOT_COUNT = 60

# These are the manually clicked Town05 parking-block corners used by the CVT
# collector.  They are world coordinates, not tunable RL parameters.
PARKING_LOT_CORNERS_WORLD = (
    (-36.93, -49.29),
    (17.96, -48.57),
    (17.39, -12.30),
    (-36.48, -11.23),
)

CANONICAL_SLOT_MAP = Path(
    r"C:\CARLA_DATA\collected_data_4cam_L\20260719_015619_940237\slot_map\parking_slots.json"
)


@dataclass(frozen=True)
class ParkingSlotGT:
    slot_id: str
    row: str
    center: Tuple[float, float]
    yaw_rad: float
    length_m: float
    width_m: float
    polygon_world: Tuple[Tuple[float, float], ...]


@dataclass(frozen=True)
class FullParkingMapGT:
    source_path: str
    source_sha256: str
    carla_map: str
    lot_polygon_world: Tuple[Tuple[float, float], ...]
    slots: Tuple[ParkingSlotGT, ...]

    @property
    def rows(self) -> Tuple[str, ...]:
        return tuple(sorted({slot.row for slot in self.slots}))


def _candidate_paths(explicit_path: Optional[str]) -> Sequence[Path]:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())
    configured = os.environ.get("CARLA_RL_OGM_GT_MAP", "").strip()
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.append(CANONICAL_SLOT_MAP)
    root = Path(r"C:\CARLA_DATA\collected_data_4cam_L")
    if root.is_dir():
        candidates.extend(
            sorted(root.glob("*/slot_map/parking_slots.json"), reverse=True)
        )
    unique = []
    seen = set()
    for path in candidates:
        key = str(path.resolve()) if path.exists() else str(path)
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def resolve_full_map_path(explicit_path: Optional[str] = None) -> Path:
    for path in _candidate_paths(explicit_path):
        if path.is_file():
            return path.resolve()
    if explicit_path:
        raise FileNotFoundError("configured CVT parking-slot GT map does not exist: {}".format(explicit_path))
    raise FileNotFoundError(
        "CVT Town05 parking_slots.json was not found; set CARLA_RL_OGM_GT_MAP "
        "or pass --parking-map. Synthetic fallback is intentionally disabled."
    )


def _sensor_config_for(slot_path: Path) -> Optional[Mapping[str, object]]:
    candidate = slot_path.parent.parent / "calib" / "sensor_config.json"
    if not candidate.is_file():
        return None
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def load_full_parking_map(explicit_path: Optional[str] = None) -> FullParkingMapGT:
    path = resolve_full_map_path(explicit_path)
    raw_bytes = path.read_bytes()
    payload = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError("parking-slot GT must be a JSON list: {}".format(path))
    if len(payload) != EXPECTED_SLOT_COUNT:
        raise ValueError(
            "expected {} Town05 GT slots, got {} in {}".format(
                EXPECTED_SLOT_COUNT, len(payload), path
            )
        )
    slots = []
    ids = set()
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("each parking-slot GT entry must be an object")
        slot_id = str(item["slot_id"])
        if slot_id in ids:
            raise ValueError("duplicate parking slot id: {}".format(slot_id))
        ids.add(slot_id)
        polygon = tuple(
            (float(point[0]), float(point[1])) for point in item["polygon_world"]
        )
        if len(polygon) != 4:
            raise ValueError("slot {} must contain four world corners".format(slot_id))
        length = float(item["length"])
        width = float(item["width"])
        if abs(length - 5.0) > 1e-4 or abs(width - 2.55) > 1e-4:
            raise ValueError("slot {} disagrees with the CVT 5.0 x 2.55 m contract".format(slot_id))
        slots.append(
            ParkingSlotGT(
                slot_id=slot_id,
                row=str(item["row"]),
                center=(float(item["x"]), float(item["y"])),
                yaw_rad=math.radians(float(item["yaw"])),
                length_m=length,
                width_m=width,
                polygon_world=polygon,
            )
        )
    sensor = _sensor_config_for(path)
    carla_map = str((sensor or {}).get("carla_map", "Carla/Maps/Town05"))
    if EXPECTED_CARLA_MAP not in carla_map:
        raise ValueError("slot GT is not from Town05: {}".format(carla_map))
    return FullParkingMapGT(
        source_path=str(path),
        source_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        carla_map=carla_map,
        lot_polygon_world=PARKING_LOT_CORNERS_WORLD,
        slots=tuple(slots),
    )
