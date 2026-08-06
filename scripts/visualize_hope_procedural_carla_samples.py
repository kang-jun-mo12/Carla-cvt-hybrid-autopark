"""Render deterministic HOPE paper-style procedural CARLA scenes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.hope_town05.config import SystemConfig
from scripts.hope_town05.procedural import HOPEProceduralScenarioGenerator
from scripts.hope_town05.vehicle import TeslaModel3Spec
from scripts.visualize_hope_town05_enhanced_samples import (
    BACKGROUND,
    GOAL_FILL,
    MUTED,
    PANEL,
    PARKED,
    PARKED_EDGE,
    SLOT,
    START,
    START_FILL,
    TEXT,
    _draw_panel,
    _font,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def render(output_dir: Path):
    specifications = (
        (11, "procedural_normal", "vertical", "Normal vertical / bay"),
        (12, "procedural_normal", "parallel", "Normal parallel"),
        (21, "procedural_complex", "vertical", "Complex vertical / bay"),
        (22, "procedural_complex", "parallel", "Complex parallel"),
        (31, "procedural_extreme", "parallel", "Extreme parallel"),
        (43, "procedural_extreme", "parallel", "Extreme parallel / dense variant"),
    )
    config, vehicle = SystemConfig(), TeslaModel3Spec()
    scenes = []
    for seed, family, parking_type, title in specifications:
        generator = HOPEProceduralScenarioGenerator(
            config, vehicle, seed=seed, split="all"
        )
        scene = generator.generate(family, parking_type=parking_type)
        scenes.append((scene, title, seed))

    width, height = 2400, 2240
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text(
        (55, 24), "HOPE procedural simulation cases adapted to CARLA",
        font=_font(45, True), fill=TEXT,
    )
    draw.text(
        (57, 79),
        "Paper distribution: Normal/Complex bay+parallel, Extreme parallel | no Town05 data and no route precomputation",
        font=_font(22), fill=MUTED,
    )
    margin, gap, top = 50, 32, 124
    panel_w = (width - 2 * margin - gap) // 2
    panel_h = 635
    rectangles = []
    for row in range(3):
        for column in range(2):
            left = margin + column * (panel_w + gap)
            panel_top = top + row * (panel_h + 28)
            rectangles.append((left, panel_top, left + panel_w, panel_top + panel_h))
    for index, (scene, title, _) in enumerate(scenes, start=1):
        _draw_panel(image, rectangles[index - 1], scene, title, index, vehicle)

    legend_top = 2120
    draw.rounded_rectangle(
        (50, legend_top, width - 50, height - 25), radius=18,
        fill=PANEL, outline=(204, 213, 224), width=2,
    )
    entries = (
        (START_FILL, START, "sampled ego start"),
        (GOAL_FILL, SLOT, "5.0 x 2.55 m target"),
        (PARKED, PARKED_EDGE, "parked cars / polygon obstacles / walls"),
    )
    x = 80
    for fill, edge, label in entries:
        draw.rounded_rectangle((x, legend_top + 25, x + 70, legend_top + 60),
                               radius=5, fill=fill, outline=edge, width=3)
        draw.text((x + 85, legend_top + 29), label, font=_font(18), fill=TEXT)
        x += 700

    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "hope_procedural_carla_difficulty_samples.png"
    json_path = output_dir / "hope_procedural_carla_difficulty_samples.json"
    image.save(image_path, optimize=True)
    payload = []
    for scene, title, seed in scenes:
        relative_yaw = math.degrees(math.atan2(
            math.sin(scene.start.yaw - scene.goal_rear_pose[2]),
            math.cos(scene.start.yaw - scene.goal_rear_pose[2]),
        ))
        payload.append({
            "title": title,
            "seed": seed,
            "family": scene.family,
            "parking_type": scene.metadata["parking_type"],
            "difficulty": scene.metadata["difficulty"],
            "parking_space_m": scene.metadata["parking_space_m"],
            "parking_space_range_m": scene.metadata["parking_space_range_m"],
            "approach_clearance_m": scene.metadata["approach_clearance_m"],
            "start_distance_m": math.hypot(
                scene.start.x - scene.goal_rear_pose[0],
                scene.start.y - scene.goal_rear_pose[1],
            ),
            "relative_yaw_deg": relative_yaw,
            "obstacle_count": len(scene.obstacle_polygons),
            "parked_vehicle_count": scene.metadata["parked_vehicle_count"],
            "irregular_obstacle_count": scene.metadata["irregular_obstacle_count"],
            "route_precomputed": scene.metadata["route_precomputed"],
            "source": scene.metadata["source"],
        })
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return image_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "docs" / "assets"
    )
    args = parser.parse_args()
    image_path, json_path = render(args.output_dir.resolve())
    print(image_path)
    print(json_path)


if __name__ == "__main__":
    main()

