"""Render only the latest CARLA-adapted public HOPE DLP training samples."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.hope_town05.config import SystemConfig
from scripts.hope_town05.dlp_bank import CarlaAdaptedDLPScenarioBank
from scripts.hope_town05.vehicle import TeslaModel3Spec
from scripts.visualize_hope_town05_enhanced_samples import (
    BACKGROUND,
    MUTED,
    TEXT,
    _draw_panel,
    _font,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def render(output_dir: Path):
    # Public DLP has no difficulty labels. These deterministic samples are
    # display bins chosen by start distance, relative yaw and retained density.
    specifications = (
        (1193, "Easy - short aligned approach"),
        (14, "Medium - close turning approach"),
        (5, "Medium/Hard - short opposite heading"),
        (130, "Hard - dense 90-degree approach"),
        (29, "Hard - long dense approach"),
        (22, "Extreme - dense opposite heading"),
    )
    config = SystemConfig()
    vehicle = TeslaModel3Spec()
    scenes = []
    for seed, title in specifications:
        bank = CarlaAdaptedDLPScenarioBank(config, vehicle, seed=seed)
        scenes.append((bank.generate(), title, seed))

    width, height = 2400, 2200
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text(
        (55, 25),
        "Latest HOPE DLP bank samples adapted to CARLA",
        font=_font(45, True),
        fill=TEXT,
    )
    draw.text(
        (57, 80),
        "All panels use a 5.0 x 2.55 m target slot and CARLA Tesla Model 3 ego/parked-car geometry",
        font=_font(23),
        fill=MUTED,
    )
    margin, gap, top = 50, 32, 125
    panel_w = (width - 2 * margin - gap) // 2
    panel_h = 630
    rects = []
    for row in range(3):
        for column in range(2):
            left = margin + column * (panel_w + gap)
            panel_top = top + row * (panel_h + 28)
            rects.append((left, panel_top, left + panel_w, panel_top + panel_h))
    for index, (scene, title, _) in enumerate(scenes, start=1):
        _draw_panel(image, rects[index - 1], scene, title, index, vehicle)
    draw.text(
        (58, 2115),
        "Difficulty names are visualization bins derived from start distance, relative yaw and density; the public DLP file has no difficulty labels.",
        font=_font(18),
        fill=MUTED,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "hope_dlp_carla_adapted_latest_samples.png"
    json_path = output_dir / "hope_dlp_carla_adapted_latest_samples.json"
    image.save(image_path, optimize=True)
    payload = []
    for scene, title, seed in scenes:
        distance = math.hypot(
            scene.start.x - scene.goal_rear_pose[0],
            scene.start.y - scene.goal_rear_pose[1],
        )
        relative_yaw = abs(math.degrees(math.atan2(
            math.sin(scene.start.yaw - scene.goal_rear_pose[2]),
            math.cos(scene.start.yaw - scene.goal_rear_pose[2]),
        )))
        payload.append({
            "title": title,
            "seed": seed,
            "scenario_id": scene.scenario_id,
            "dlp_case_id": scene.metadata["dlp_case_id"],
            "start_candidate_id": scene.metadata["dlp_start_candidate_id"],
            "start_distance_m": distance,
            "relative_yaw_deg": relative_yaw,
            "retained_carla_vehicle_count": len(scene.obstacle_polygons),
            "slot_m": [5.0, 2.55],
            "ego_m": [vehicle.length_m, vehicle.width_m],
            "source": scene.metadata["source"],
            "route_precomputed": scene.metadata["route_precomputed"],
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
