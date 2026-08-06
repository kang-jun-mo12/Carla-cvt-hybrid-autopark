"""Render a certified RL-OGM training scenario in Town05 and local OGM frames."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hybrid_astar_8ch_bev import VehicleConfig, rectangle_polygon
from rl_ogm.env import StaticParkingEnv
from rl_ogm.procedural import CURRICULUM, PEDESTRIAN_RADIUS_M, ProceduralParkingSampler


WIDTH, HEIGHT = 1800, 1050
MAP_PANEL = (45, 175, 875, 935)
OGM_PANEL = (925, 175, 1755, 935)


def _font(size: int, bold: bool = False):
    candidates = (
        Path(r"C:\Windows\Fonts\malgunbd.ttf" if bold else r"C:\Windows\Fonts\malgun.ttf"),
        Path(r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


TITLE = _font(34, True)
SUBTITLE = _font(20)
PANEL = _font(22, True)
LABEL = _font(16, True)
SMALL = _font(14)
TINY = _font(12)


def _local_to_world(point, origin, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (
        float(origin[0]) + c * float(point[0]) - s * float(point[1]),
        float(origin[1]) + s * float(point[0]) + c * float(point[1]),
    )


def _actor_polygon(item):
    return rectangle_polygon(
        (float(item["x"]), float(item["y"])),
        math.radians(float(item["yaw_deg"])),
        float(item["length_m"]),
        float(item["width_m"]),
    )


class Mapper:
    def __init__(self, bounds, panel, padding=35):
        min_x, max_x, min_y, max_y = bounds
        left, top, right, bottom = panel
        scale = min(
            (right - left - 2 * padding) / (max_x - min_x),
            (bottom - top - 2 * padding) / (max_y - min_y),
        )
        used_w = (max_x - min_x) * scale
        used_h = (max_y - min_y) * scale
        self.left = left + (right - left - used_w) * 0.5
        self.bottom = bottom - (bottom - top - used_h) * 0.5
        self.min_x, self.min_y, self.scale = min_x, min_y, scale

    def point(self, value):
        x, y = map(float, value[:2])
        return (
            int(round(self.left + (x - self.min_x) * self.scale)),
            int(round(self.bottom - (y - self.min_y) * self.scale)),
        )

    def polygon(self, values):
        return [self.point(value) for value in values]


def _draw_pose(draw, mapper, vehicle, pose, fill, outline, label):
    polygon = vehicle.corners_from_rear(float(pose[0]), float(pose[1]), float(pose[2]))
    draw.polygon(mapper.polygon(polygon), fill=fill, outline=outline)
    center = vehicle.rear_to_center(float(pose[0]), float(pose[1]), float(pose[2]))
    base = mapper.point(center)
    tip = mapper.point(
        (
            center[0] + 2.4 * math.cos(float(pose[2])),
            center[1] + 2.4 * math.sin(float(pose[2])),
        )
    )
    draw.line((base, tip), fill=outline, width=5)
    draw.text((base[0] + 8, base[1] + 5), label, font=LABEL, fill=outline)


def _draw_route(draw, mapper, states, width=6, dashed=False):
    if len(states) < 2:
        return
    for index in range(1, len(states)):
        if dashed and (index // 4) % 2:
            continue
        if dashed:
            color = (224, 62, 58)
        else:
            color = (0, 139, 232) if float(states[index, 3]) >= 0 else (166, 67, 210)
        draw.line(
            (mapper.point(states[index - 1, :2]), mapper.point(states[index, :2])),
            fill=color,
            width=width,
        )


def _target_from_metadata(metadata):
    pose = metadata["target_world_pose"]
    return SimpleNamespace(
        slot_id=metadata["target_slot_id"],
        center=(float(pose[0]), float(pose[1])),
        yaw_rad=math.radians(float(pose[2])),
        length_m=float(metadata["slot_length_m"]),
        width_m=float(metadata["slot_width_m"]),
        polygon_world=tuple(tuple(map(float, point)) for point in metadata["target_polygon_world"]),
    )


def _sample(
    seed: int,
    stage: int,
    direct_required: Optional[bool],
    parking_type: Optional[str],
    start_pose_mode: Optional[str],
    position_sector: Optional[int],
    yaw_sector: Optional[int],
):
    sampler = ProceduralParkingSampler(seed=seed)
    scenario = sampler.sample(
        stage,
        ensure_route=True,
        direct_connector_required=direct_required,
        parking_type=parking_type,
        start_pose_mode=start_pose_mode,
        start_position_sector=position_sector,
        start_yaw_sector=yaw_sector,
    )
    env = StaticParkingEnv()
    env.reset(scenario, defer_observation=True)
    connector = env.try_connector(commit=False)
    if direct_required is not None and bool(connector.success) != bool(direct_required):
        raise RuntimeError("sample did not satisfy requested direct-connector type")
    return sampler, scenario, connector


def render(
    seed: int,
    stage: int,
    direct_required: Optional[bool],
    parking_type: Optional[str],
    output: Path,
    start_pose_mode: Optional[str] = None,
    position_sector: Optional[int] = None,
    yaw_sector: Optional[int] = None,
):
    sampler, scenario, connector = _sample(
        seed,
        stage,
        direct_required,
        parking_type,
        start_pose_mode,
        position_sector,
        yaw_sector,
    )
    metadata = dict(scenario.metadata or {})
    route_local = np.asarray(metadata["known_route_states_local"], dtype=np.float64)
    if metadata.get("pedestrian_induced_detour_certified", False):
        counterfactual_local = np.asarray(
            metadata.get("counterfactual_without_pedestrians_constructive_states_local", []),
            dtype=np.float64,
        ).reshape((-1, 5))
    else:
        counterfactual_local = np.empty((0, 5), dtype=np.float64)
    vehicle = VehicleConfig()
    target = _target_from_metadata(metadata)
    origin = tuple(map(float, metadata["ego_start_world_pose"][:2]))
    start_yaw = math.radians(float(metadata["ego_start_world_pose"][2]))

    def route_to_world(states):
        return np.asarray(
            [
                [
                    *_local_to_world(row[:2], origin, start_yaw),
                    float(row[2]) + start_yaw,
                    float(row[3]),
                    float(row[4]),
                ]
                for row in states
            ],
            dtype=np.float64,
        ).reshape((-1, 5))

    route_world = route_to_world(route_local)
    counterfactual_world = route_to_world(counterfactual_local)
    start_rear_world = vehicle.center_to_rear(origin[0], origin[1], start_yaw)
    goal_rear_world = vehicle.center_to_rear(target.center[0], target.center[1], target.yaw_rad)
    parked = [_actor_polygon(item) for item in metadata["parked_vehicles"]]
    pedestrians = [(float(item["x"]), float(item["y"])) for item in metadata["pedestrians"]]

    image = Image.new("RGB", (WIDTH, HEIGHT), (243, 247, 250))
    draw = ImageDraw.Draw(image)
    difficulty = metadata.get("paper_difficulty", CURRICULUM[stage].name)
    title_type = "평행주차" if metadata.get("parking_type") == "parallel" else "직각주차"
    draw.text(
        (45, 24),
        f"RL-OGM 학습 장면 — {title_type} / {difficulty}",
        font=TITLE,
        fill=(21, 34, 48),
    )
    draw.text(
        (48, 73),
        (
            f"Stage {stage} {CURRICULUM[stage].name} | seed {seed} | 목표 {target.slot_id} | "
            f"차량 {metadata['parked_vehicle_count']}대 | 정적 보행자 {metadata['pedestrian_count']}명 | "
            f"경로 {metadata['known_route_length_m']:.2f}m / 전후진 전환 {metadata['known_route_gear_switches']}회"
        ),
        font=SUBTITLE,
        fill=(55, 70, 84),
    )
    banner = (
        "채택 기준: 전체 경로가 차량 기구학·추론기 OGM 충돌 검사를 통과할 것 — Hybrid A* 성공은 요구하지 않음"
    )
    draw.rounded_rectangle((45, 112, 1755, 158), radius=10, fill=(222, 234, 244))
    draw.text((64, 125), banner, font=LABEL, fill=(35, 66, 95))

    for panel in (MAP_PANEL, OGM_PANEL):
        draw.rounded_rectangle(panel, radius=18, fill=(255, 255, 255), outline=(193, 204, 214), width=2)
    draw.text((70, 190), "A. Town05 전체 주차장과 보장 경로", font=PANEL, fill=(24, 48, 70))
    draw.text((950, 190), "B. 정책 입력: 시작 자세 기준 20×20m 단일 OGM", font=PANEL, fill=(24, 48, 70))

    lot = sampler.map.lot_polygon_world
    xs, ys = [point[0] for point in lot], [point[1] for point in lot]
    world = Mapper((min(xs) - 2, max(xs) + 2, min(ys) - 2, max(ys) + 2), MAP_PANEL, 55)
    draw.polygon(world.polygon(lot), fill=(235, 239, 243), outline=(72, 83, 94))
    for slot in sampler.map.slots:
        draw.polygon(world.polygon(slot.polygon_world), outline=(166, 176, 186))
    draw.polygon(world.polygon(target.polygon_world), fill=(126, 224, 165), outline=(18, 132, 72))
    for polygon in parked:
        draw.polygon(world.polygon(polygon), fill=(77, 99, 121), outline=(39, 53, 67))
    for index, center in enumerate(pedestrians, 1):
        px, py = world.point(center)
        radius = max(5, int(round(PEDESTRIAN_RADIUS_M * world.scale)))
        draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=(235, 70, 75), outline=(137, 20, 28), width=2)
        blocker = metadata["pedestrians"][index - 1].get("placement_mode") == "nominal_route_edge_blocker"
        if blocker:
            draw.ellipse((px - radius - 6, py - radius - 6, px + radius + 6, py + radius + 6), outline=(255, 196, 0), width=4)
        draw.text((px + 7, py - 15), f"P{index}" + (" BLOCK" if blocker else ""), font=TINY, fill=(137, 20, 28))
    _draw_route(draw, world, counterfactual_world, width=4, dashed=True)
    _draw_route(draw, world, route_world)
    _draw_pose(draw, world, vehicle, start_rear_world, (255, 181, 68), (170, 91, 3), "START")
    _draw_pose(draw, world, vehicle, goal_rear_world, (92, 219, 144), (0, 113, 63), "GOAL")

    ogm = scenario.ogm.raster[0]
    rgb = np.full((*ogm.shape, 3), 246, dtype=np.uint8)
    rgb[ogm == 255] = (47, 57, 67)
    rgb[ogm == 127] = (145, 151, 158)
    ogm_box = (995, 245, 1685, 915)
    image.paste(
        Image.fromarray(rgb, mode="RGB").resize(
            (ogm_box[2] - ogm_box[0], ogm_box[3] - ogm_box[1]),
            resample=Image.Resampling.NEAREST,
        ),
        ogm_box[:2],
    )
    draw.rectangle(ogm_box, outline=(76, 88, 100), width=2)

    def local_pixel(value):
        x, y = map(float, value[:2])
        return (
            int(round(ogm_box[0] + (y + 10.0) / 20.0 * (ogm_box[2] - ogm_box[0]))),
            int(round(ogm_box[1] + (10.0 - x) / 20.0 * (ogm_box[3] - ogm_box[1]))),
        )

    for states, dashed in ((counterfactual_local, True), (route_local, False)):
        for index in range(1, len(states)):
            if dashed and (index // 4) % 2:
                continue
            color = (224, 62, 58) if dashed else ((0, 139, 232) if states[index, 3] >= 0 else (166, 67, 210))
            draw.line((local_pixel(states[index - 1]), local_pixel(states[index])), fill=color, width=4 if dashed else 6)
    start_poly_local = vehicle.corners_from_rear(*scenario.start_rear_pose)
    goal_poly_local = vehicle.corners_from_rear(*scenario.goal_rear_pose)
    draw.polygon([local_pixel(point) for point in start_poly_local], fill=(255, 181, 68), outline=(170, 91, 3))
    draw.line([local_pixel(point) for point in goal_poly_local + [goal_poly_local[0]]], fill=(0, 113, 63), width=4)
    draw.text((1010, 257), "전방 +x ↑", font=LABEL, fill=(235, 105, 13))
    draw.text((1010, 885), "파랑=전진 | 보라=후진 | 빨간 점선=보행자 없는 반사실 경로", font=SMALL, fill=(30, 43, 55))

    direct_text = (
        f"시작점 RS 직접 연결 성공 / clearance {connector.min_clearance_m:.3f}m"
        if connector.success
        else "시작점 RS 직접 연결 실패 — 자세 변경과 다단 전·후진이 필요한 표본"
    )
    draw.text((55, 965), direct_text, font=LABEL, fill=(0, 112, 66) if connector.success else (176, 39, 49))
    draw.text(
        (925, 965),
        (
            f"보장 경로 clearance {metadata['known_route_min_clearance_m']:.3f}m | "
            f"Hybrid A* 생성 게이트 {metadata.get('hybrid_astar_generation_gate', False)}"
        ),
        font=SMALL,
        fill=(76, 50, 126),
    )
    draw.text((55, 1000), "주황=시작 차량 | 초록=목표 차량/칸 | 빨강=P(정적 보행자) | 회색=주차 차량", font=SMALL, fill=(61, 72, 83))

    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    manifest = {
        "image": str(output.resolve()),
        "scenario_id": scenario.scenario_id,
        "seed": int(seed),
        "stage": int(stage),
        "stage_name": CURRICULUM[stage].name,
        "parking_type": metadata.get("parking_type", parking_type),
        "direct_connector_required": direct_required,
        "direct_connector_success": bool(connector.success),
        "metadata": metadata,
    }
    output.with_suffix(".json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in manifest.items() if key != "metadata"}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stage", type=int, required=True, choices=range(len(CURRICULUM)))
    parser.add_argument(
        "--parking-type",
        choices=("auto", "parallel", "perpendicular"),
        default="perpendicular",
    )
    parser.add_argument(
        "--start-pose-mode",
        choices=("standard", "parallel_side_aligned", "cross_aisle", "omnidirectional"),
    )
    parser.add_argument("--position-sector", type=int, choices=range(12))
    parser.add_argument("--yaw-sector", type=int, choices=range(12))
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--any-connector", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    direct_required = None if args.any_connector else bool(args.direct)
    render(
        args.seed,
        args.stage,
        direct_required,
        None if args.parking_type == "auto" else args.parking_type,
        args.output,
        start_pose_mode=args.start_pose_mode,
        position_sector=args.position_sector,
        yaw_sector=args.yaw_sector,
    )


if __name__ == "__main__":
    main()
