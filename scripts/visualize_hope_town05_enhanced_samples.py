"""Shared scene renderer plus legacy DLP sample entry point."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.hope_town05.config import SystemConfig
from scripts.hope_town05.dlp_bank import CarlaAdaptedDLPScenarioBank
from scripts.hope_town05.geometry import vehicle_polygon
from scripts.hope_town05.vehicle import TeslaModel3Spec


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKGROUND = (242, 246, 250)
PANEL = (255, 255, 255)
TEXT = (27, 34, 45)
MUTED = (88, 98, 113)
GRID = (222, 229, 237)
LOT = (124, 136, 151)
PARKED = (101, 109, 121)
PARKED_EDGE = (47, 53, 63)
PEDESTRIAN = (222, 76, 71)
START = (38, 116, 214)
START_FILL = (142, 191, 245)
GOAL = (25, 151, 80)
GOAL_FILL = (169, 231, 190)
SLOT = (16, 172, 125)


def _font(size: int, bold: bool = False):
    names = (
        "arialbd.ttf" if bold else "arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _points(value: Iterable[Sequence[float]]) -> list[tuple[float, float]]:
    return [(float(row[0]), float(row[1])) for row in value]


def _bounds(scene) -> tuple[float, float, float, float]:
    points = _points(scene.slot_polygon) + _points(scene.goal_vehicle_box)
    points += [(scene.start.x, scene.start.y)]
    for obstacle in scene.obstacle_polygons:
        points.extend(_points(obstacle))
    min_x = min(point[0] for point in points) - 4.0
    max_x = max(point[0] for point in points) + 4.0
    min_y = min(point[1] for point in points) - 4.0
    max_y = max(point[1] for point in points) + 4.0
    # A stable minimum viewport makes the procedural panels directly comparable.
    if max_x - min_x < 17.0:
        middle = 0.5 * (min_x + max_x)
        min_x, max_x = middle - 8.5, middle + 8.5
    if max_y - min_y < 17.0:
        middle = 0.5 * (min_y + max_y)
        min_y, max_y = middle - 8.5, middle + 8.5
    return min_x, min_y, max_x, max_y


def _transform(bounds, viewport):
    min_x, min_y, max_x, max_y = bounds
    left, top, right, bottom = viewport
    scale = min((right - left) / (max_x - min_x), (bottom - top) / (max_y - min_y))
    used_w, used_h = (max_x - min_x) * scale, (max_y - min_y) * scale
    offset_x = left + 0.5 * ((right - left) - used_w)
    offset_y = top + 0.5 * ((bottom - top) - used_h)

    def project(point):
        return (
            offset_x + (float(point[0]) - min_x) * scale,
            offset_y + (max_y - float(point[1])) * scale,
        )

    return project, scale


def _inside_view(polygon, bounds) -> bool:
    min_x, min_y, max_x, max_y = bounds
    xs = [float(point[0]) for point in polygon]
    ys = [float(point[1]) for point in polygon]
    return not (max(xs) < min_x or min(xs) > max_x or max(ys) < min_y or min(ys) > max_y)


def _draw_polygon(draw, project, polygon, fill, outline, width=3):
    points = [project(point) for point in polygon]
    draw.polygon(points, fill=fill)
    draw.line(points + [points[0]], fill=outline, width=width, joint="curve")


def _draw_heading(draw, project, pose, color, scale, length_m=2.5):
    origin = project(pose[:2])
    tip = project((pose[0] + length_m * math.cos(pose[2]), pose[1] + length_m * math.sin(pose[2])))
    draw.line((origin, tip), fill=color, width=max(3, int(0.08 * scale)))
    angle = math.atan2(tip[1] - origin[1], tip[0] - origin[0])
    size = max(9.0, 0.25 * scale)
    left = (tip[0] - size * math.cos(angle - 0.6), tip[1] - size * math.sin(angle - 0.6))
    right = (tip[0] - size * math.cos(angle + 0.6), tip[1] - size * math.sin(angle + 0.6))
    draw.polygon((tip, left, right), fill=color)


def _draw_panel(image, rect, scene, title, index, vehicle):
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = rect
    draw.rounded_rectangle(rect, radius=22, fill=PANEL, outline=(204, 213, 224), width=3)
    draw.text((left + 25, top + 18), f"{index}. {title}", font=_font(29, True), fill=TEXT)
    source = scene.metadata["source"]
    if source == "hope_dlp_carla_adapted":
        source_label = "HOPE DLP bank -> CARLA geometry"
    elif source == "hope_tactics2d_procedural_carla_adapted":
        source_label = "HOPE 2-D procedural -> CARLA geometry"
    else:
        source_label = str(source)
    draw.text((left + 25, top + 57), f"{scene.family}  |  {source_label}", font=_font(18), fill=MUTED)
    draw.text((right - 305, top + 22), "NO ROUTE PRECOMPUTED", font=_font(18, True), fill=PEDESTRIAN)

    bounds = _bounds(scene)
    viewport = (left + 24, top + 92, right - 24, bottom - 82)
    project, scale = _transform(bounds, viewport)
    min_x, min_y, max_x, max_y = bounds
    x = math.ceil(min_x / 5.0) * 5.0
    while x <= max_x:
        draw.line((project((x, min_y)), project((x, max_y))), fill=GRID, width=1)
        x += 5.0
    y = math.ceil(min_y / 5.0) * 5.0
    while y <= max_y:
        draw.line((project((min_x, y)), project((max_x, y))), fill=GRID, width=1)
        y += 5.0

    for obstacle in scene.obstacle_polygons:
        if not _inside_view(obstacle, bounds):
            continue
        pedestrian = len(obstacle) > 8
        _draw_polygon(
            draw, project, obstacle,
            PEDESTRIAN if pedestrian else PARKED,
            (151, 41, 40) if pedestrian else PARKED_EDGE,
            3,
        )

    slot_points = [project(point) for point in scene.slot_polygon]
    draw.line(slot_points + [slot_points[0]], fill=SLOT, width=7)
    _draw_polygon(draw, project, scene.goal_vehicle_box, GOAL_FILL, GOAL, 5)
    start_box = list(vehicle_polygon(vehicle, scene.start.pose).exterior.coords[:-1])
    _draw_polygon(draw, project, start_box, START_FILL, START, 5)
    _draw_heading(draw, project, scene.start.pose, START, scale)
    _draw_heading(draw, project, scene.goal_rear_pose, GOAL, scale)

    distance = math.hypot(scene.start.x - scene.goal_rear_pose[0], scene.start.y - scene.goal_rear_pose[1])
    yaw = abs(math.degrees(math.atan2(
        math.sin(scene.start.yaw - scene.goal_rear_pose[2]),
        math.cos(scene.start.yaw - scene.goal_rear_pose[2]),
    )))
    kinds = tuple(scene.metadata.get("obstacle_kinds", ()))
    vehicles = sum(item == "parked_vehicle" for item in kinds)
    pedestrians = sum(item == "static_pedestrian" for item in kinds)
    if scene.family == "dlp_bank":
        detail = "DLP case {} / retained {} cars".format(
            scene.metadata["dlp_case_id"], scene.metadata["dlp_retained_obstacle_count"]
        )
    elif scene.metadata.get("source") == "hope_tactics2d_procedural_carla_adapted":
        detail = "{} {} / free {:.2f} m / approach {:.1f} m".format(
            scene.metadata["parking_type"], scene.metadata["difficulty"],
            scene.metadata["parking_space_m"], scene.metadata["approach_clearance_m"],
        )
    else:
        detail = "procedural scene"
    stats = (
        f"slot {scene.metadata['slot_id']}  |  start {distance:.1f} m / yaw {yaw:.0f} deg  |  "
        f"parked {vehicles} / pedestrian {pedestrians}  |  {detail}"
    )
    draw.text((left + 25, bottom - 57), stats, font=_font(17), fill=TEXT)
    draw.text(
        (left + 25, bottom - 32),
        "reset check: start/goal/obstacle geometry only  |  RL begins without RS/lattice/Hybrid A* precheck",
        font=_font(15), fill=MUTED,
    )


def _draw_legend(image, rect):
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = rect
    draw.rounded_rectangle(rect, radius=22, fill=(248, 250, 253), outline=(204, 213, 224), width=3)
    draw.text((left + 35, top + 30), "How to read the actual training samples", font=_font(30, True), fill=TEXT)
    entries = (
        (START_FILL, START, "Blue vehicle: sampled start pose and heading"),
        (GOAL_FILL, GOAL, "Green vehicle/box: target pose and 5.0 x 2.55 m slot"),
        (PARKED, PARKED_EDGE, "Gray polygons: parked Tesla Model 3 obstacles"),
        (PEDESTRIAN, (151, 41, 40), "Red polygon: static pedestrian footprint"),
    )
    y = top + 100
    for fill, edge, label in entries:
        draw.rounded_rectangle((left + 38, y, left + 126, y + 35), radius=6, fill=fill, outline=edge, width=3)
        draw.text((left + 150, y + 3), label, font=_font(20), fill=TEXT)
        y += 60
    notes = (
        "Every panel comes only from the public DLP scenario bank.",
        "DLP keeps placement structure but rebuilds slot, ego and parked cars to CARLA specs.",
        "No RS, lattice, Hybrid A* or teacher trajectory is computed before learning.",
        "A yellow policy path can be drawn only after a trained policy plans it online.",
    )
    y += 18
    for note in notes:
        draw.text((left + 38, y), note, font=_font(18), fill=MUTED)
        y += 35


def render(output_dir: Path):
    specifications = (
        (1193, "Easy - short aligned approach"),
        (14, "Medium - close turning approach"),
        (5, "Medium/Hard - opposite heading"),
        (130, "Hard - dense 90-degree approach"),
        (29, "Hard - long dense approach"),
        (22, "Extreme - dense opposite heading"),
        (173, "Extreme - second held layout"),
    )
    config = SystemConfig()
    vehicle = TeslaModel3Spec()
    scenes = []
    for seed, title in specifications:
        bank = CarlaAdaptedDLPScenarioBank(config, vehicle, seed=seed)
        scenes.append((bank.generate(), title, seed))

    width, height = 2400, 2900
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((55, 25), "DLP-only HOPE-CARLA - actual generated samples", font=_font(45, True), fill=TEXT)
    draw.text((57, 80), "No Town05 map data; public DLP layouts rebuilt with the CARLA slot and vehicle contract", font=_font(23), fill=MUTED)
    margin, gap, top = 50, 32, 125
    panel_w = (width - 2 * margin - gap) // 2
    panel_h = 660
    rects = []
    for row in range(4):
        for column in range(2):
            left = margin + column * (panel_w + gap)
            panel_top = top + row * (panel_h + 28)
            rects.append((left, panel_top, left + panel_w, panel_top + panel_h))
    for index, (scene, title, _) in enumerate(scenes, start=1):
        _draw_panel(image, rects[index - 1], scene, title, index, vehicle)
    _draw_legend(image, rects[-1])

    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "hope_dlp_carla_all_samples.png"
    json_path = output_dir / "hope_dlp_carla_all_samples.json"
    image.save(image_path, optimize=True)
    payload = []
    for scene, title, seed in scenes:
        payload.append({
            "title": title,
            "seed": seed,
            "scenario_id": scene.scenario_id,
            "family": scene.family,
            "slot_id": scene.metadata["slot_id"],
            "source": scene.metadata["source"],
            "generation_mode": scene.metadata["generation_mode"],
            "route_precomputed": scene.metadata["route_precomputed"],
            "start": [scene.start.x, scene.start.y, scene.start.yaw],
            "goal": list(scene.goal_rear_pose),
            "parked_vehicle_count": sum(
                item == "parked_vehicle" for item in scene.metadata.get("obstacle_kinds", ())
            ),
            "pedestrian_count": sum(
                item == "static_pedestrian" for item in scene.metadata.get("obstacle_kinds", ())
            ),
            "dlp_case_id": scene.metadata.get("dlp_case_id"),
        })
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return image_path, json_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "docs" / "assets")
    args = parser.parse_args()
    image_path, json_path = render(args.output_dir.resolve())
    print(image_path)
    print(json_path)


if __name__ == "__main__":
    main()
