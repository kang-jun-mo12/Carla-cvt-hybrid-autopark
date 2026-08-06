"""Python 3.11 worker API for the trained original-HOPE Tesla policy.

The live CARLA process supplies a selected-slot goal and a 200 x 200 safety
occupancy raster in its frozen BEV0 frame.  This module reconstructs the exact
HOPE Pygame observation contract, rolls the policy and retained Reeds-Shepp
suffix out in HOPE's kinematic simulator, and returns a dense rear-axle path.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HOPE_SOURCE = PROJECT_ROOT / "third_party" / "HOPE" / "src"
DEFAULT_BEV_CONFIG = {
    "x_min": -10.0,
    "x_max": 10.0,
    "y_min": -10.0,
    "y_max": 10.0,
    "output_h": 200,
    "output_w": 200,
}
TESLA_RUNTIME_SPEC = {
    "length": 4.7917795,
    "width": 2.16345,
    "wheel_base": 3.004647,
}


def _activate_original_hope() -> None:
    # Runtime geometry must never inherit a stale shell profile: the policy
    # was trained specifically with the CARLA Tesla Model 3 dimensions.
    os.environ["HOPE_VEHICLE_PROFILE"] = "tesla_model3"
    os.environ["HOPE_FAST_EGO_RENDER"] = "1"
    os.environ["HOPE_FAST_KINEMATICS"] = "1"
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    source = str(HOPE_SOURCE)
    if source not in sys.path:
        sys.path.insert(0, source)
    loaded = sys.modules.get("configs")
    if loaded is not None and str(getattr(loaded, "VEHICLE_PROFILE", "")) != "tesla_model3":
        raise RuntimeError(
            "HOPE configs were imported before the Tesla runtime profile was activated"
        )


def _trusted_torch_load(path: Path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


class OriginalHopeActor:
    """Actor-only loader for the params-only checkpoint produced by training."""

    def __init__(self, checkpoint_path, device: str = "auto") -> None:
        _activate_original_hope()
        # Register the checkpoint's SACConfig and StateNorm classes before the
        # trusted local pickle is deserialized.
        from model.agent import sac_agent as _sac_agent  # noqa: F401
        from model.network import MultiObsEmbedding

        self.path = Path(checkpoint_path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError("original HOPE checkpoint not found: {}".format(self.path))
        checkpoint = _trusted_torch_load(self.path)
        saved_config = checkpoint.get("configs")
        if saved_config is None or not hasattr(saved_config, "actor_layers"):
            raise RuntimeError("checkpoint does not contain the original-HOPE SAC configuration")
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.actor = MultiObsEmbedding(saved_config.actor_layers)
        self.actor.load_state_dict(checkpoint["actor_net"], strict=True)
        self.actor.to(self.device).eval()
        log_std = checkpoint.get("log", checkpoint.get("log_std"))
        if log_std is None:
            raise RuntimeError("checkpoint is missing the SAC action log standard deviation")
        self.log_std = torch.as_tensor(log_std, dtype=torch.float32, device=self.device).reshape(1, 2)
        self.state_normalize = checkpoint["state_norm"]
        self.observation_shape = dict(saved_config.observation_shape)
        expected_shapes = {
            "action_mask": (42,),
            "img": (3, 64, 64),
            "lidar": (120,),
            "target": (5,),
        }
        actual_shapes = {
            key: tuple(value) for key, value in self.observation_shape.items()
        }
        if actual_shapes != expected_shapes:
            raise RuntimeError(
                "checkpoint observation contract does not match original HOPE: {}".format(
                    actual_shapes
                )
            )
        self.checkpoint_sha256 = _sha256_file(self.path)

    @torch.inference_mode()
    def act(self, observation: Dict[str, np.ndarray], deterministic: bool) -> np.ndarray:
        normalized = self.state_normalize.state_norm(
            {key: np.asarray(value).copy() for key, value in observation.items()}
        )
        tensors = {
            key: torch.as_tensor(
                normalized[key], dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            for key in self.observation_shape
        }
        mean = torch.clamp(self.actor(tensors), -1.0, 1.0)
        if deterministic:
            action = mean
        else:
            action = mean + torch.exp(self.log_std.expand_as(mean)) * torch.randn_like(mean)
        return torch.clamp(action, -1.0, 1.0)[0].cpu().numpy().astype(np.float32)

    def get_log_prob(self, _observation, _action) -> np.ndarray:
        # RsPlanner requests this only for training bookkeeping.  Live rollout
        # does not optimize the model, so no probability calculation is needed.
        return np.zeros(2, dtype=np.float32)

    def status(self) -> dict:
        return {
            "checkpoint": str(self.path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "device": str(self.device),
            "vehicle_profile": "tesla_model3",
            "bev_raw_shape": [200, 200, 3],
            "bev_policy_shape": [3, 64, 64],
            "lidar_beams": 120,
            "target_dim": 5,
            "action_mask_dim": 42,
        }


class _CandidatePolicy:
    def __init__(self, actor: OriginalHopeActor, deterministic: bool) -> None:
        self.actor = actor
        self.deterministic = bool(deterministic)

    def get_action(self, observation):
        return self.actor.act(observation, deterministic=self.deterministic), np.zeros(2, dtype=np.float32)

    def get_log_prob(self, observation, action):
        return self.actor.get_log_prob(observation, action)


def _row_spans(row: np.ndarray) -> List[Tuple[int, int]]:
    columns = np.flatnonzero(row)
    if not len(columns):
        return []
    spans: List[Tuple[int, int]] = []
    begin = previous = int(columns[0])
    for value in columns[1:]:
        value = int(value)
        if value != previous + 1:
            spans.append((begin, previous))
            begin = value
        previous = value
    spans.append((begin, previous))
    return spans


def _mask_rectangles(mask: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Merge identical horizontal runs across adjacent rows."""

    source = np.asarray(mask, dtype=bool)
    active: Dict[Tuple[int, int], int] = {}
    rectangles: List[Tuple[int, int, int, int]] = []
    for row_index, row in enumerate(source):
        spans = set(_row_spans(row))
        for span, start_row in list(active.items()):
            if span not in spans:
                rectangles.append((start_row, row_index, span[0], span[1] + 1))
                del active[span]
        for span in spans:
            active.setdefault(span, row_index)
    for span, start_row in active.items():
        rectangles.append((start_row, source.shape[0], span[0], span[1] + 1))
    return rectangles


def _areas_from_mask(mask: np.ndarray, bev_config: dict):
    _activate_original_hope()
    from shapely.geometry import LinearRing
    from env.map_base import Area

    source = np.asarray(mask, dtype=bool)
    height, width = source.shape
    x_min = float(bev_config["x_min"])
    x_max = float(bev_config["x_max"])
    y_min = float(bev_config["y_min"])
    y_max = float(bev_config["y_max"])
    x_resolution = (x_max - x_min) / float(height)
    y_resolution = (y_max - y_min) / float(width)
    output = []
    for row0, row1, col0, col1 in _mask_rectangles(source):
        high_x = x_max - float(row0) * x_resolution
        low_x = x_max - float(row1) * x_resolution
        low_y = y_min + float(col0) * y_resolution
        high_y = y_min + float(col1) * y_resolution
        ring = LinearRing(
            ((low_x, low_y), (high_x, low_y), (high_x, high_y), (low_x, high_y))
        )
        output.append(Area(shape=ring, subtype="obstacle", color=(150, 150, 150, 255)))
    return output


def _validate_live_vehicle_specs(specs) -> None:
    if not specs:
        return
    actual = {
        "length": 2.0 * float(specs.get("half_length", 0.0)),
        "width": 2.0 * float(specs.get("half_width", 0.0)),
        "wheel_base": float(specs.get("wheel_base", 0.0)),
    }
    for key, expected in TESLA_RUNTIME_SPEC.items():
        if abs(actual[key] - expected) > 0.03:
            raise ValueError(
                "live ego {}={:.6f} does not match trained Tesla value {:.6f}".format(
                    key, actual[key], expected
                )
            )


class _FixedParkingMap:
    def __init__(
        self,
        start_pose,
        goal_pose,
        occupancy,
        bev_config,
        render_start_pose=None,
        render_history=None,
    ) -> None:
        _activate_original_hope()
        from env.vehicle import State

        self.case_id = 0
        self.map_level = "LiveCARLA"
        self.start = State(list(map(float, start_pose[:3])) + [0.0, 0.0])
        self.dest = State(list(map(float, goal_pose[:3])) + [0.0, 0.0])
        render_start = State(
            list(
                map(
                    float,
                    (render_start_pose or start_pose)[:3],
                )
            )
            + [0.0, 0.0]
        )
        self.start_box = render_start.create_box()
        history_rows = list(render_history or [])[-20:]
        self.render_history = [
            State(list(map(float, row[:3])) + [0.0, 0.0])
            for row in history_rows
            if len(row) >= 3
        ]
        # Original HOPE trains against a vehicle-sized target box, not the
        # complete painted slot.  The live adapter selects a feasible vehicle
        # pose inside that slot before constructing this map.
        self.dest_box = self.dest.create_box()
        self.xmin = float(bev_config["x_min"])
        self.xmax = float(bev_config["x_max"])
        self.ymin = float(bev_config["y_min"])
        self.ymax = float(bev_config["y_max"])
        self.obstacles = _areas_from_mask(occupancy, bev_config)
        self.n_obstacle = len(self.obstacles)

    def reset(self, _case_id=None, _path=None):
        return self.start


@dataclass
class _RolloutResult:
    success: bool
    states: np.ndarray
    speeds_mps: np.ndarray
    status: str
    decisions: int
    rs_decisions: int
    position_error_m: float
    yaw_error_rad: float
    cost: float


def _wrap_pi(value: float) -> float:
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


def _dense_states(states: Sequence[object]) -> Tuple[np.ndarray, np.ndarray]:
    rows = []
    speeds = []
    direction = 1
    for state in states:
        speed = float(state.speed)
        if abs(speed) > 1.0e-5:
            direction = 1 if speed > 0.0 else -1
        row = [
            float(state.loc.x),
            float(state.loc.y),
            _wrap_pi(float(state.heading)),
            float(direction),
            float(state.steering),
        ]
        if rows:
            delta = math.hypot(row[0] - rows[-1][0], row[1] - rows[-1][1])
            yaw_delta = abs(_wrap_pi(row[2] - rows[-1][2]))
            if delta < 1.0e-7 and yaw_delta < 1.0e-7 and int(row[3]) == int(rows[-1][3]):
                rows[-1] = row
                speeds[-1] = speed
                continue
        rows.append(row)
        speeds.append(speed)
    if len(rows) > 1 and abs(float(speeds[0])) <= 1.0e-5:
        rows[0][3] = rows[1][3]
    return np.asarray(rows, dtype=np.float64), np.asarray(speeds, dtype=np.float64)


def _rollout_cost(states: np.ndarray, success: bool) -> float:
    if len(states) < 2:
        return 1.0e9
    distance = np.hypot(np.diff(states[:, 0]), np.diff(states[:, 1]))
    moving = [int(value) for value in states[1:, 3] if abs(value) > 0]
    switches = sum(left != right for left, right in zip(moving, moving[1:]))
    steering_variation = float(np.abs(np.diff(states[:, 4])).sum())
    return (
        float(distance.sum())
        + 2.0 * float(switches)
        + 0.20 * steering_variation
        + (0.0 if success else 1_000.0)
    )


class OriginalHopeWorkerAPI:
    def __init__(
        self,
        checkpoint_path,
        device: str = "auto",
        stochastic_candidates: int = 3,
        max_decisions: int = 200,
    ) -> None:
        self.policy = OriginalHopeActor(checkpoint_path, device=device)
        from model.action_mask import ActionMask

        self.shared_action_filter = ActionMask()
        self.stochastic_candidates = max(0, int(stochastic_candidates))
        self.max_decisions = max(1, int(max_decisions))

    def _prepare_environment(self, message):
        _activate_original_hope()
        from env.car_parking_base import CarParking
        from env.env_wrapper import CarParkingWrapper

        _validate_live_vehicle_specs(message.get("vehicle_specs"))
        bev_config = dict(DEFAULT_BEV_CONFIG)
        bev_config.update(message.get("bev_config") or {})
        for key, expected in DEFAULT_BEV_CONFIG.items():
            actual = bev_config.get(key)
            if abs(float(actual) - float(expected)) > 1.0e-9:
                raise ValueError(
                    "HOPE live BEV contract requires {}={}, received {}".format(
                        key, expected, actual
                    )
                )
        occupancy = np.asarray(message["safety_occupancy"], dtype=np.uint8)
        if occupancy.shape != (
            int(bev_config["output_h"]),
            int(bev_config["output_w"]),
        ):
            raise ValueError("HOPE live safety occupancy must match the configured 200 x 200 BEV")
        fixed_map = _FixedParkingMap(
            message["start_rear_pose"],
            message["goal_rear_pose"],
            occupancy,
            bev_config,
            render_start_pose=message.get("render_start_rear_pose"),
            render_history=message.get("trajectory_history"),
        )
        raw_env = CarParking(
            render_mode="rgb_array",
            fps=0,
            verbose=False,
            fast_ego_render=True,
            fast_kinematics=True,
            shared_action_filter=self.shared_action_filter,
        )
        raw_env.map = fixed_map
        env = CarParkingWrapper(raw_env)
        return raw_env, env, fixed_map

    @staticmethod
    def _safe_dense_states(raw_env, fixed_map):
        # tmp_trajectory retains HOPE's internal 20 Hz rollout.  The released
        # environment retreats its control state after contact but retains the
        # attempted sample in this diagnostic list, so exclude that sample.
        safe_states = []
        for state in raw_env.vehicle.tmp_trajectory:
            vehicle_box = state.create_box()
            if any(vehicle_box.intersects(area.shape) for area in fixed_map.obstacles):
                continue
            safe_states.append(state)
        return _dense_states(safe_states)

    def _rollout(self, message, deterministic: bool) -> _RolloutResult:
        _activate_original_hope()
        from env.vehicle import Status
        from model.agent.parking_agent import ParkingAgent, RsPlanner
        from configs import VALID_SPEED

        raw_env, env, fixed_map = self._prepare_environment(message)
        proxy = _CandidatePolicy(self.policy, deterministic=deterministic)
        step_ratio = (
            raw_env.vehicle.kinetic_model.step_len
            * raw_env.vehicle.kinetic_model.n_step
            * float(VALID_SPEED[1])
        )
        parking_agent = ParkingAgent(proxy, RsPlanner(step_ratio))
        try:
            observation = env.reset()
            parking_agent.reset()
            done = False
            info = {"status": Status.CONTINUE, "path_to_dest": None}
            decisions = 0
            rs_decisions = 0
            while not done and decisions < self.max_decisions:
                decisions += 1
                if parking_agent.executing_rs:
                    rs_decisions += 1
                action, _ = parking_agent.get_action(observation)
                observation, _reward, done, info = env.step(action)
                if info.get("path_to_dest") is not None:
                    parking_agent.set_planner_path(info["path_to_dest"])

            states, speeds = self._safe_dense_states(raw_env, fixed_map)
            success = info.get("status") == Status.ARRIVED
            final = states[-1] if len(states) else np.asarray(message["start_rear_pose"][:3])
            goal = np.asarray(message["goal_rear_pose"][:3], dtype=np.float64)
            position_error = math.hypot(float(final[0]) - goal[0], float(final[1]) - goal[1])
            yaw_error = abs(_wrap_pi(float(final[2]) - goal[2]))
            return _RolloutResult(
                success=bool(success),
                states=states,
                speeds_mps=speeds,
                status=info.get("status").name,
                decisions=decisions,
                rs_decisions=rs_decisions,
                position_error_m=float(position_error),
                yaw_error_rad=float(yaw_error),
                cost=_rollout_cost(states, bool(success)),
            )
        finally:
            raw_env.close()

    def decide(self, message) -> dict:
        """Make one live 0.5 s HOPE decision from a fresh CARLA snapshot."""

        _activate_original_hope()
        from configs import RS_MAX_DIST, VALID_SPEED, VALID_STEER
        from env.vehicle import Status
        from model.agent.parking_agent import RsPlanner

        started = time.perf_counter()
        raw_env, env, fixed_map = self._prepare_environment(message)
        mode = "policy"
        normalized_action = None
        rs_available_after_action = False
        rs_action_count = 0
        rs_arrival_gate_reached = False
        try:
            observation = env.reset()
            initial_arrived = bool(raw_env._check_arrived())
            status = Status.ARRIVED if initial_arrived else Status.CONTINUE
            done = status == Status.ARRIVED
            if done:
                mode = "arrived"
            else:
                distance_to_goal = raw_env.vehicle.state.loc.distance(fixed_map.dest.loc)
                rs_path = None
                if bool(message.get("allow_rs", True)) and distance_to_goal < float(RS_MAX_DIST):
                    rs_path = raw_env.find_rs_path(Status.CONTINUE)
                if rs_path is not None:
                    mode = "rs"
                    step_ratio = (
                        raw_env.vehicle.kinetic_model.step_len
                        * raw_env.vehicle.kinetic_model.n_step
                        * float(VALID_SPEED[1])
                    )
                    rs_planner = RsPlanner(step_ratio)
                    rs_planner.set_rs_path(rs_path)
                    info = {"status": Status.CONTINUE}
                    # Keep the released HOPE terminal rule here as well as in
                    # training: stop the suffix as soon as the vehicle covers
                    # 95% of the target box.  Driving the remaining geometric
                    # RS samples after this gate can push an already parked
                    # physical CARLA vehicle into the obstacle at the far end
                    # of a tight slot.
                    while rs_planner.route is not None and not done:
                        action = np.asarray(rs_planner.get_action(), dtype=np.float32)
                        _observation, _reward, done, info = env.step(action)
                        rs_action_count += 1
                        step_status = info.get("status", Status.CONTINUE)
                        if step_status == Status.ARRIVED:
                            rs_arrival_gate_reached = True
                        elif step_status != Status.CONTINUE:
                            break
                    status = info.get("status", Status.CONTINUE)
                else:
                    deterministic = bool(message.get("deterministic", False))
                    normalized_action = self.policy.act(
                        observation,
                        deterministic=deterministic,
                    )
                    _observation, _reward, done, info = env.step(normalized_action)
                    status = info.get("status", Status.CONTINUE)
                    rs_available_after_action = info.get("path_to_dest") is not None

            states, speeds = self._safe_dense_states(raw_env, fixed_map)
            goal = np.asarray(message["goal_rear_pose"][:3], dtype=np.float64)
            final = states[-1, :3] if len(states) else np.asarray(
                message["start_rear_pose"][:3], dtype=np.float64
            )
            arrived = status == Status.ARRIVED
            trajectory = [
                {
                    "target_speed_kmh": abs(float(speed)) * 3.6,
                    "time_s": float(index) * 0.05,
                }
                for index, speed in enumerate(speeds)
            ]
            physical_action = None
            if normalized_action is not None:
                physical_action = [
                    float(normalized_action[0]) * float(VALID_STEER[1]),
                    float(normalized_action[1]) * float(VALID_SPEED[1]),
                ]
            policy_step_safe = bool(
                mode == "policy"
                and status in (Status.CONTINUE, Status.ARRIVED)
                and len(states) >= 2
            )
            return {
                "ok": True,
                "success": bool(arrived or policy_step_safe),
                "arrived": bool(arrived),
                "mode": mode,
                "message": (
                    "original HOPE target overlap reached"
                    if arrived
                    else "fresh-snapshot collision-free RS suffix"
                    if mode == "rs"
                    else "fresh-snapshot SAC action for 0.5 s"
                ),
                "states": states.tolist(),
                "trajectory": trajectory,
                "normalized_action": (
                    normalized_action.tolist() if normalized_action is not None else None
                ),
                "physical_action": physical_action,
                "metadata": {
                    "live_closed_loop": True,
                    "decision_index": int(message.get("decision_index", 0)),
                    "allow_rs": bool(message.get("allow_rs", True)),
                    "mode": mode,
                    "status": status.name,
                    # Distinguish the actual fresh CARLA reset pose from an
                    # ARRIVED status reached only after simulating a policy/RS
                    # suffix in the 2D environment.
                    "initial_arrived": bool(initial_arrived),
                    "rs_action_count": int(rs_action_count),
                    "rs_arrival_gate_reached": bool(rs_arrival_gate_reached),
                    "rs_available_after_action": bool(rs_available_after_action),
                    "position_error_m": float(
                        math.hypot(float(final[0] - goal[0]), float(final[1] - goal[1]))
                    ),
                    "yaw_error_deg": math.degrees(
                        abs(_wrap_pi(float(final[2] - goal[2])))
                    ),
                    "obstacle_rectangles": len(
                        _mask_rectangles(np.asarray(message["safety_occupancy"]))
                    ),
                    "rgb_contract": "released_pygame_rgb_with_history",
                    "render_history_count": len(fixed_map.render_history),
                },
                "worker_latency_ms": 1000.0 * (time.perf_counter() - started),
                "checkpoint_sha256": self.policy.checkpoint_sha256,
            }
        finally:
            raw_env.close()

    def plan(self, message) -> dict:
        started = time.perf_counter()
        stochastic = max(
            0,
            int(message.get("stochastic_candidates", self.stochastic_candidates)),
        )
        candidates = [self._rollout(message, deterministic=True)]
        candidates.extend(
            self._rollout(message, deterministic=False) for _ in range(stochastic)
        )
        successful = [candidate for candidate in candidates if candidate.success]
        if successful:
            selected = min(successful, key=lambda candidate: candidate.cost)
        else:
            selected = min(
                candidates,
                key=lambda candidate: (
                    candidate.position_error_m,
                    candidate.yaw_error_rad,
                    candidate.cost,
                ),
            )
        selected_index = next(
            index for index, candidate in enumerate(candidates) if candidate is selected
        )
        trajectory = [
            {
                "target_speed_kmh": abs(float(speed)) * 3.6,
                "time_s": float(index) * 0.05,
            }
            for index, speed in enumerate(selected.speeds_mps)
        ]
        return {
            "ok": True,
            "success": bool(selected.success),
            "message": (
                "original HOPE policy reached the selected slot"
                if selected.success
                else "original HOPE virtual rollout did not reach the selected slot"
            ),
            "states": selected.states.tolist(),
            "trajectory": trajectory,
            "metadata": {
                "candidate_count": len(candidates),
                "successful_candidate_count": len(successful),
                "selected_candidate_index": selected_index,
                "candidate_costs": [float(item.cost) for item in candidates],
                "candidate_statuses": [item.status for item in candidates],
                "decisions": int(selected.decisions),
                "rs_decisions": int(selected.rs_decisions),
                "rs_usage_rate": float(selected.rs_decisions) / float(max(1, selected.decisions)),
                "position_error_m": float(selected.position_error_m),
                "yaw_error_deg": math.degrees(float(selected.yaw_error_rad)),
                "obstacle_rectangles": len(_mask_rectangles(np.asarray(message["safety_occupancy"]))),
            },
            "worker_latency_ms": 1000.0 * (time.perf_counter() - started),
            "checkpoint_sha256": self.policy.checkpoint_sha256,
        }

    def status(self) -> dict:
        output = {
            "ok": True,
            "available": True,
            "stochastic_candidates": self.stochastic_candidates,
            "max_decisions": self.max_decisions,
            "virtual_simulator": "original_hope_tactics2d_pygame",
            "live_decision_dt_s": 0.5,
            "live_closed_loop_api": True,
        }
        output.update(self.policy.status())
        return output


__all__ = [
    "DEFAULT_BEV_CONFIG",
    "TESLA_RUNTIME_SPEC",
    "OriginalHopeActor",
    "OriginalHopeWorkerAPI",
    "_mask_rectangles",
    "_validate_live_vehicle_specs",
]
