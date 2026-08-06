"""Python 3.11 sidecar API for live CARLA policy planning requests."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from shapely.geometry import box
from shapely.ops import unary_union

from .config import SystemConfig
from .contracts import EpisodeMemory, KinematicState, ParkingScene
from .environment import HOPEParkingEnv
from .geometry import goal_metrics, vehicle_polygon
from .planner import HOPEPolicyPlanner
from .sac import ShieldedSAC
from .vehicle import TeslaModel3Spec


def occupancy_runs_to_polygons(
    occupancy: np.ndarray,
    extent_m: float = 20.0,
) -> Tuple[Tuple[Tuple[float, float], ...], ...]:
    """Vectorize contiguous raster runs without requiring OpenCV."""

    mask = np.asarray(occupancy, dtype=bool)
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
        raise ValueError("occupancy must be a square [H,W] raster")
    size = mask.shape[0]
    resolution = float(extent_m) / size
    half = 0.5 * float(extent_m)
    rectangles = []
    for row in range(size):
        padded = np.pad(mask[row].astype(np.int8), (1, 1))
        changes = np.diff(padded)
        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)
        x_high = round(half - row * resolution, 9)
        x_low = round(half - (row + 1) * resolution, 9)
        for start, end in zip(starts, ends):
            y_low = round(-half + start * resolution, 9)
            y_high = round(-half + end * resolution, 9)
            rectangles.append(box(x_low, y_low, x_high, y_high))
    if not rectangles:
        return ()
    merged = unary_union(rectangles)
    parts = [merged] if merged.geom_type == "Polygon" else list(merged.geoms)
    return tuple(
        tuple((float(x), float(y)) for x, y in polygon.exterior.coords[:-1])
        for polygon in parts if not polygon.is_empty
    )


class HOPETown05WorkerAPI:
    def __init__(self, checkpoint_path: str, device: str = "cuda"):
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        raw = Path(self.checkpoint_path).read_bytes()
        self.checkpoint_sha256 = hashlib.sha256(raw).hexdigest()
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        mode = str(((checkpoint.get("config") or {}).get("network") or {}).get("mode", "enhanced"))
        self.config = SystemConfig.reference() if mode == "reference" else SystemConfig()
        self.vehicle = TeslaModel3Spec()
        self.agent = ShieldedSAC(self.config, device)
        self.agent.load_state_dict(checkpoint, load_optimizers=False)
        # reset(scene=...) never consults a procedural generator.
        self.environment = HOPEParkingEnv(None, self.config, self.vehicle)
        self.planner = HOPEPolicyPlanner(self.agent, self.environment, self.config)
        self.actual_episode_memories: Dict[str, EpisodeMemory] = {}

    def status(self) -> Dict[str, object]:
        return {
            "ok": True, "available": True,
            "checkpoint": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "device": str(self.agent.device),
            "mode": self.config.network.mode,
        }

    def _scene(self, request: Mapping[str, object]) -> ParkingScene:
        start = KinematicState(*map(float, request["start_rear_pose"][:3]))  # type: ignore[index]
        goal = tuple(map(float, request["goal_rear_pose"][:3]))  # type: ignore[index]
        occupancy = np.asarray(request["safety_occupancy"], dtype=np.uint8)
        obstacles = occupancy_runs_to_polygons(occupancy, self.config.grid.extent_m)
        goal_box = tuple(vehicle_polygon(self.vehicle, goal).exterior.coords)[:-1]
        half = 0.5 * self.config.grid.extent_m
        return ParkingScene(
            scenario_id=str(request.get("scenario_id", "carla-live")),
            family=str(request.get("family", "procedural_normal")),
            start=start,
            goal_rear_pose=goal,
            slot_polygon=request["goal_polygon"],  # type: ignore[arg-type]
            goal_vehicle_box=goal_box,
            obstacle_polygons=obstacles,
            drivable_polygon=((-half, -half), (half, -half), (half, half), (-half, half)),
            metadata={"source": "carla-sidecar", "noise_injection": False},
        )

    def plan(self, request: Mapping[str, object]) -> Dict[str, object]:
        started = time.perf_counter()
        scene = self._scene(request)
        episode_id = str(request.get("episode_id", scene.scenario_id))
        if bool(request.get("reset_episode", False)):
            self.actual_episode_memories.pop(episode_id, None)
        metrics = goal_metrics(scene, scene.start, self.vehicle)
        actual_memory = self.actual_episode_memories.get(episode_id)
        if actual_memory is None:
            actual_memory = EpisodeMemory(
                decision=0,
                max_decisions=self.config.scenario.max_decisions,
                best_goal_coverage=metrics.goal_coverage,
                initial_goal_distance_m=metrics.position_error_m,
                history_world=[(scene.start.x, scene.start.y)],
            )
            self.actual_episode_memories[episode_id] = actual_memory
        else:
            actual_memory.decision += 1
            actual_memory.best_goal_coverage = max(
                actual_memory.best_goal_coverage, metrics.goal_coverage
            )
            actual_memory.history_world.append((scene.start.x, scene.start.y))
        lidar_points = request.get("obstacle_lidar_points_ego")
        initial_lidar = None
        if lidar_points is not None:
            from .carla_adapter import semantic_lidar_120
            initial_lidar = semantic_lidar_120(
                np.asarray(lidar_points, dtype=np.float32),
                self.config.grid.lidar_rays,
                self.config.grid.lidar_range_m,
            )
        elif request.get("semantic_lidar_points_ego") is not None:
            from .carla_adapter import semantic_lidar_obstacles_120
            if request.get("semantic_lidar_tags") is None:
                raise ValueError(
                    "raw semantic_lidar_points_ego requires semantic_lidar_tags; "
                    "otherwise send obstacle_lidar_points_ego"
                )
            initial_lidar = semantic_lidar_obstacles_120(
                np.asarray(request["semantic_lidar_points_ego"], dtype=np.float32),
                np.asarray(request["semantic_lidar_tags"]),
                (
                    None if request.get("semantic_lidar_object_ids") is None
                    else np.asarray(request["semantic_lidar_object_ids"])
                ),
                (
                    None if request.get("ego_object_id") is None
                    else int(request["ego_object_id"])
                ),
                self.config.grid.lidar_rays,
                self.config.grid.lidar_range_m,
                dynamic_object_ids=tuple(map(int, request.get("dynamic_object_ids", ()))),
            )
        result = self.planner.plan(
            scene,
            stochastic_candidates=int(request.get(
                "stochastic_candidates",
                self.config.training.stochastic_inference_candidates,
            )),
            initial_lidar=initial_lidar,
            actual_episode_memory=actual_memory.copy(),
        )
        origin = tuple(map(float, request.get("actor_origin_pose", (0.0, 0.0, 0.0))))
        payload = self.planner.follower_payload(scene, result, path_origin_pose=origin)
        return {
            "ok": True,
            "success": bool(result.success),
            "message": result.message,
            "states": payload["states"],
            "plan": payload,
            "metadata": dict(result.metadata),
            "checkpoint_sha256": self.checkpoint_sha256,
            "worker_latency_ms": 1000.0 * (time.perf_counter() - started),
            "actual_episode_decision": actual_memory.decision,
        }
