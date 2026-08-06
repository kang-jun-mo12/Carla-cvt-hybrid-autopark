"""Render deterministic examples from HOPE's original parking-map generator.

This script intentionally imports the unmodified generator under
``third_party/HOPE``.  It does not approximate or reimplement HOPE's scene
sampling rules; only the visualization is local to this project.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[1]
HOPE_ROOT = REPO_ROOT / "third_party" / "HOPE"
HOPE_SRC = HOPE_ROOT / "src"
sys.path.insert(0, str(HOPE_SRC))

from configs import LENGTH, WIDTH  # noqa: E402
from env.parking_map_normal import (  # noqa: E402
    generate_bay_parking_case,
    generate_parallel_parking_case,
)
from env.vehicle import State  # noqa: E402


CANVAS_BG = (246, 248, 251)
PANEL_BG = (255, 255, 255)
GRID = (224, 229, 236)
OBSTACLE = (99, 107, 118)
OBSTACLE_EDGE = (42, 48, 57)
START = (45, 116, 218)
START_EDGE = (16, 67, 137)
GOAL = (45, 174, 96)
GOAL_EDGE = (18, 112, 55)
TEXT = (25, 30, 38)
MUTED = (92, 101, 114)
HARD = (202, 57, 57)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["arialbd.ttf" if bold else "arial.ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _xy(value: Sequence[float]) -> list[float]:
    return [float(value[0]), float(value[1])]


def _box(raw_state: Sequence[float]) -> list[list[float]]:
    return [_xy(point) for point in State(list(raw_state)).create_box().coords]


def _bounds(polygons: Iterable[Sequence[Sequence[float]]], points: Iterable[Sequence[float]]) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for polygon in polygons:
        for x, y in polygon:
            xs.append(float(x))
            ys.append(float(y))
    for x, y in points:
        xs.append(float(x))
        ys.append(float(y))
    return min(xs), min(ys), max(xs), max(ys)


def _scene(case_type: str, level: str, seed: int) -> dict:
    np.random.seed(seed)
    generator = generate_bay_parking_case if case_type == "bay" else generate_parallel_parking_case
    start, goal, obstacles = generator(level)
    obstacle_polygons = [[_xy(point) for point in obstacle.coords] for obstacle in obstacles]
    start = [float(value) for value in start]
    goal = [float(value) for value in goal]
    goal_box = State(goal).create_box()
    clearance = min(float(goal_box.distance(obstacle)) for obstacle in obstacles)
    return {
        "case_type": case_type,
        "level": level,
        "seed": seed,
        "start": start,
        "goal": goal,
        "obstacles": obstacle_polygons,
        "goal_clearance_m": clearance,
        "start_goal_distance_m": math.dist(start[:2], goal[:2]),
        "start_goal_yaw_delta_deg": abs(math.degrees(math.atan2(math.sin(start[2] - goal[2]), math.cos(start[2] - goal[2])))),
    }


def _transform(bounds: tuple[float, float, float, float], viewport: tuple[int, int, int, int]):
    min_x, min_y, max_x, max_y = bounds
    left, top, right, bottom = viewport
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    pad_m = 1.4
    min_x -= pad_m
    max_x += pad_m
    min_y -= pad_m
    max_y += pad_m
    span_x = max_x - min_x
    span_y = max_y - min_y
    scale = min((right - left) / span_x, (bottom - top) / span_y)
    used_w = span_x * scale
    used_h = span_y * scale
    offset_x = left + ((right - left) - used_w) / 2.0
    offset_y = top + ((bottom - top) - used_h) / 2.0

    def project(point: Sequence[float]) -> tuple[float, float]:
        x, y = float(point[0]), float(point[1])
        return offset_x + (x - min_x) * scale, offset_y + (max_y - y) * scale

    return project, scale, (min_x, min_y, max_x, max_y)


def _arrow(draw: ImageDraw.ImageDraw, project, state: Sequence[float], color: tuple[int, int, int], scale: float) -> None:
    origin = project(state[:2])
    length_m = 2.7
    tip_world = (state[0] + length_m * math.cos(state[2]), state[1] + length_m * math.sin(state[2]))
    tip = project(tip_world)
    width = max(4, int(scale * 0.10))
    draw.line([origin, tip], fill=color, width=width)
    angle = math.atan2(tip[1] - origin[1], tip[0] - origin[0])
    head = max(11.0, scale * 0.32)
    wing_a = (tip[0] - head * math.cos(angle - 0.6), tip[1] - head * math.sin(angle - 0.6))
    wing_b = (tip[0] - head * math.cos(angle + 0.6), tip[1] - head * math.sin(angle + 0.6))
    draw.polygon([tip, wing_a, wing_b], fill=color)


def _draw_panel(image: Image.Image, rect: tuple[int, int, int, int], scene: dict, number: int) -> None:
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = rect
    draw.rounded_rectangle(rect, radius=24, fill=PANEL_BG, outline=(210, 216, 225), width=3)

    title = "Bay parking" if scene["case_type"] == "bay" else "Parallel parking"
    level = scene["level"]
    color = HARD if level in {"Complex", "Extrem"} else START_EDGE
    draw.text((left + 30, top + 20), f"{number}. {title} / {level}", font=_font(31, True), fill=color)

    if scene["case_type"] == "bay":
        min_width = WIDTH + (0.85 if level == "Normal" else 0.40)
        max_width = WIDTH + (1.20 if level == "Normal" else 0.85)
        gap = f"slot width {min_width:.2f}-{max_width:.2f} m"
    else:
        min_length, max_length = {
            "Normal": (1.25 * LENGTH, 1.25 * LENGTH + 0.50),
            "Complex": (LENGTH + 0.90, 1.25 * LENGTH),
            "Extrem": (LENGTH + 0.60, LENGTH + 0.90),
        }[level]
        gap = f"slot length {min_length:.2f}-{max_length:.2f} m"
    subtitle = f"seed {scene['seed']}  |  {gap}  |  generated obstacles {len(scene['obstacles'])}"
    draw.text((left + 31, top + 61), subtitle, font=_font(20), fill=MUTED)

    start_box = _box(scene["start"])
    goal_box = _box(scene["goal"])
    bounds = _bounds(scene["obstacles"] + [start_box, goal_box], [scene["start"][:2], scene["goal"][:2]])
    viewport = (left + 26, top + 103, right - 26, bottom - 77)
    project, scale, metric_bounds = _transform(bounds, viewport)

    min_x, min_y, max_x, max_y = metric_bounds
    grid_start_x = math.ceil(min_x / 5.0) * 5.0
    grid_start_y = math.ceil(min_y / 5.0) * 5.0
    x = grid_start_x
    while x <= max_x:
        p1, p2 = project((x, min_y)), project((x, max_y))
        draw.line([p1, p2], fill=GRID, width=1)
        x += 5.0
    y = grid_start_y
    while y <= max_y:
        p1, p2 = project((min_x, y)), project((max_x, y))
        draw.line([p1, p2], fill=GRID, width=1)
        y += 5.0

    for polygon in scene["obstacles"]:
        points = [project(point) for point in polygon]
        draw.polygon(points, fill=OBSTACLE, outline=OBSTACLE_EDGE)
        draw.line(points, fill=OBSTACLE_EDGE, width=2, joint="curve")

    goal_points = [project(point) for point in goal_box]
    draw.polygon(goal_points, fill=(183, 235, 197), outline=GOAL_EDGE)
    draw.line(goal_points, fill=GOAL_EDGE, width=5, joint="curve")
    _arrow(draw, project, scene["goal"], GOAL_EDGE, scale)

    start_points = [project(point) for point in start_box]
    draw.polygon(start_points, fill=(145, 190, 244), outline=START_EDGE)
    draw.line(start_points, fill=START_EDGE, width=5, joint="curve")
    _arrow(draw, project, scene["start"], START_EDGE, scale)

    sx, sy = project(scene["start"][:2])
    gx, gy = project(scene["goal"][:2])
    draw.ellipse((sx - 7, sy - 7, sx + 7, sy + 7), fill=START_EDGE)
    draw.ellipse((gx - 7, gy - 7, gx + 7, gy + 7), fill=GOAL_EDGE)
    draw.text((sx + 10, sy - 31), "START", font=_font(19, True), fill=START_EDGE, stroke_width=3, stroke_fill=PANEL_BG)
    draw.text((gx + 10, gy - 31), "GOAL", font=_font(19, True), fill=GOAL_EDGE, stroke_width=3, stroke_fill=PANEL_BG)

    stats = (
        f"start-goal {scene['start_goal_distance_m']:.1f} m  |  yaw difference "
        f"{scene['start_goal_yaw_delta_deg']:.0f} deg  |  target clearance {scene['goal_clearance_m']:.2f} m"
    )
    draw.text((left + 31, bottom - 54), stats, font=_font(20), fill=TEXT)


def _draw_legend_panel(image: Image.Image, rect: tuple[int, int, int, int]) -> None:
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = rect
    draw.rounded_rectangle(rect, radius=24, fill=(241, 246, 252), outline=(190, 205, 222), width=3)
    draw.text((left + 42, top + 32), "How to read these scenes", font=_font(34, True), fill=TEXT)
    legend = [
        (START, START_EDGE, "Blue: sampled start pose and heading"),
        (GOAL, GOAL_EDGE, "Green: sampled target pose and heading"),
        (OBSTACLE, OBSTACLE_EDGE, "Gray: collision geometry (wall, parked car, extra obstacle)"),
    ]
    y = top + 102
    for fill, edge, label in legend:
        draw.rounded_rectangle((left + 45, y, left + 135, y + 42), radius=7, fill=fill, outline=edge, width=4)
        draw.text((left + 160, y + 5), label, font=_font(22), fill=TEXT)
        y += 76

    notes = [
        "Difficulty comes mainly from tighter slot dimensions,",
        "narrower aisle/wall distance, and more sampled obstacles.",
        "The public HOPE generator samples start yaw near 0 or pi;",
        "it does not uniformly sample all 360-degree headings.",
        f"Active vehicle: {LENGTH:.2f} m x {WIDTH:.2f} m.",
        "Source: jiamiya/HOPE, src/env/parking_map_normal.py",
    ]
    y += 18
    for line in notes:
        draw.text((left + 45, y), line, font=_font(22), fill=TEXT if not line.startswith("Source") else MUTED)
        y += 38


def render(output_dir: Path, hard_only: bool = False) -> tuple[Path, Path]:
    if hard_only:
        specifications = [
            ("bay", "Complex", 101),
            ("bay", "Complex", 117),
            ("parallel", "Complex", 103),
            ("parallel", "Complex", 131),
            ("parallel", "Extrem", 104),
            ("parallel", "Extrem", 149),
        ]
    else:
        specifications = [
            ("bay", "Normal", 100),
            ("bay", "Complex", 101),
            ("parallel", "Normal", 102),
            ("parallel", "Complex", 103),
            ("parallel", "Extrem", 104),
        ]
    scenes = [_scene(*spec) for spec in specifications]

    width, height = 2400, 2210
    image = Image.new("RGB", (width, height), CANVAS_BG)
    draw = ImageDraw.Draw(image)
    heading = "Current HOPE Tesla training - Complex and Extreme samples" if hard_only else \
        "HOPE original scenario generator - deterministic difficulty examples"
    draw.text((55, 25), heading, font=_font(46, True), fill=TEXT)
    draw.text(
        (57, 82),
        "Direct output from the unmodified public generator; only the drawing code is local.",
        font=_font(24),
        fill=MUTED,
    )

    margin_x, gap_x = 50, 34
    top_y, gap_y = 130, 30
    panel_w = (width - 2 * margin_x - gap_x) // 2
    panel_h = 660
    rects: list[tuple[int, int, int, int]] = []
    for row in range(3):
        for col in range(2):
            left = margin_x + col * (panel_w + gap_x)
            top = top_y + row * (panel_h + gap_y)
            rects.append((left, top, left + panel_w, top + panel_h))
    for index, scene in enumerate(scenes, start=1):
        _draw_panel(image, rects[index - 1], scene, index)
    if not hard_only:
        _draw_legend_panel(image, rects[-1])

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "hope_tesla_complex_extreme_samples" if hard_only else \
        "hope_original_scenarios_by_difficulty"
    image_path = output_dir / f"{stem}.png"
    metadata_path = output_dir / f"{stem}.json"
    image.save(image_path, optimize=True)
    metadata_path.write_text(
        json.dumps(
            {
                "generator": "jiamiya/HOPE src/env/parking_map_normal.py",
                "vehicle": {"length_m": LENGTH, "width_m": WIDTH},
                "scenes": scenes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return image_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "assets",
        help="Directory for the PNG and JSON metadata.",
    )
    parser.add_argument(
        "--hard-only", action="store_true",
        help="Render two Complex bay, two Complex parallel, and two Extreme parallel scenes.",
    )
    args = parser.parse_args()
    image_path, metadata_path = render(args.output_dir.resolve(), hard_only=args.hard_only)
    print(image_path)
    print(metadata_path)


if __name__ == "__main__":
    main()
