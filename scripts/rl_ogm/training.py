"""Curriculum and optimization loop for procedural or direct-CARLA envs."""

from __future__ import annotations

import json
import math
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np

from .config import EnvConfig, SACConfig
from .env import StaticParkingEnv
from .expert import add_scenario_expert_samples
from .procedural import CURRICULUM, ProceduralParkingSampler
from .replay import ExpertReplay, NStepAccumulator, PrioritizedReplay, RawTransition
from .sac import SACAgent


@dataclass(frozen=True)
class TrainingConfig:
    total_environment_steps: int = 500000
    seed: int = 42
    checkpoint_every: int = 100000
    log_every: int = 1000
    evaluation_every: int = 50000
    evaluation_episodes: int = 12
    final_evaluation_episodes: int = 100
    curriculum_window: int = 100
    curriculum_min_episodes: int = 150
    curriculum_success_threshold: float = 0.97
    curriculum_start_stage: int = 0
    resume_replay_min_transitions: int = 4096
    curriculum_mastery_probe_probability: float = 0.25
    continue_until_final_mastery: bool = False
    output_dir: str = "checkpoints/rl_ogm_static"
    parking_map_path: str = ""
    pretrained_encoder_path: str = ""
    training_connector_min_decisions: int = 0
    direct_connector_keep_probability: float = 0.25
    scenario_workers: int = 8
    scenario_prefetch: int = 24
    hard_scenario_replay_probability: float = 0.35
    hard_scenario_capacity: int = 256
    omni_single_switch_environment_steps: int = 30000
    omni_three_switch_environment_steps: int = 70000


MASTERY_GROUPS_BY_STAGE = (
    ("perpendicular_standard",),
    ("perpendicular_standard",),
    ("perpendicular_standard", "perpendicular_omnidirectional"),
    (
        "perpendicular_standard",
        "perpendicular_omnidirectional",
        "parallel_standard",
    ),
    (
        "perpendicular_standard",
        "perpendicular_omnidirectional",
        "parallel_standard",
        "parallel_omnidirectional",
    ),
    (
        "perpendicular_standard",
        "perpendicular_omnidirectional",
        "perpendicular_pedestrian_detour",
        "parallel_standard",
        "parallel_omnidirectional",
    ),
    (
        "perpendicular_standard",
        "perpendicular_omnidirectional",
        "perpendicular_pedestrian_detour",
        "parallel_standard",
        "parallel_omnidirectional",
    ),
)
OMNIDIRECTIONAL_MASTERY_GROUPS = {
    "perpendicular_omnidirectional",
    "parallel_omnidirectional",
}


def _scenario_mastery_group(metadata: dict) -> str:
    parking_type = str(metadata.get("parking_type", "perpendicular"))
    omnidirectional = (
        metadata.get("start_pose_distribution")
        == "12x12_position_bearing_and_yaw"
    )
    if parking_type == "parallel":
        return (
            "parallel_omnidirectional"
            if omnidirectional
            else "parallel_standard"
        )
    if bool(metadata.get("pedestrian_route_blocker_required", False)):
        return "perpendicular_pedestrian_detour"
    return (
        "perpendicular_omnidirectional"
        if omnidirectional
        else "perpendicular_standard"
    )


def _sample_scenario_task(
    seed: int,
    stage: int,
    parking_map_path: str,
    env_config,
    direct_connector_required: bool,
):
    sampler = ProceduralParkingSampler(
        seed=int(seed),
        parking_map_path=parking_map_path or None,
        env_config=env_config,
    )
    scenario = sampler.sample(
        int(stage),
        ensure_route=True,
        direct_connector_required=bool(direct_connector_required),
    )
    metadata = dict(scenario.metadata or {})
    metadata.update(
        {
            "scenario_generation_seed": int(seed),
            "requested_direct_connector": bool(direct_connector_required),
        }
    )
    return replace(
        scenario,
        scenario_id="{}-seed{}".format(scenario.scenario_id, int(seed)),
        metadata=metadata,
    )


class ScenarioPrefetcher:
    """Generate route-guaranteed maps in CPU processes while SAC is running."""

    def __init__(self, config: TrainingConfig, env_config):
        self.config = config
        self.env_config = env_config
        self.executor = (
            ProcessPoolExecutor(max_workers=int(config.scenario_workers))
            if int(config.scenario_workers) > 0
            else None
        )
        self.pending = deque()
        self.counter = 0
        self.stage = None
        self.failed_scenarios = 0

    def _direct_requirement(self, stage: int, seed: int) -> bool:
        # Stage 0 is the paper-style easy bootstrap. Later stages deliberately
        # contain mostly non-direct scenes so the RS suffix cannot replace RL.
        if int(stage) == 0:
            return True
        selector = np.random.default_rng(int(seed) ^ 0x5EED5EED)
        return bool(
            selector.random()
            < float(self.config.direct_connector_keep_probability)
        )

    def _submit(self, stage: int) -> None:
        seed = int(self.config.seed) + 104729 * (self.counter + 1)
        self.counter += 1
        direct_required = self._direct_requirement(stage, seed)
        future = self.executor.submit(
            _sample_scenario_task,
            seed,
            int(stage),
            self.config.parking_map_path,
            self.env_config,
            direct_required,
        )
        self.pending.append((int(stage), direct_required, future))

    def _fill(self, stage: int) -> None:
        if self.executor is None:
            return
        if self.stage != int(stage):
            while self.pending:
                _old_stage, _direct_required, future = self.pending.popleft()
                future.cancel()
            self.stage = int(stage)
        target = max(int(self.config.scenario_workers), int(self.config.scenario_prefetch))
        while len(self.pending) < target:
            self._submit(stage)

    def get(self, stage: int, fallback_sampler: ProceduralParkingSampler):
        if self.executor is None:
            seed = int(self.config.seed) + 104729 * (self.counter + 1)
            self.counter += 1
            direct_required = self._direct_requirement(stage, seed)
            scenario = fallback_sampler.sample(
                int(stage),
                ensure_route=True,
                direct_connector_required=direct_required,
            )
            metadata = dict(scenario.metadata or {})
            metadata["requested_direct_connector"] = direct_required
            return replace(scenario, metadata=metadata)
        self._fill(stage)
        consecutive_sampling_failures = 0
        while self.pending:
            matching = [item for item in self.pending if item[0] == int(stage)]
            if not matching:
                self._fill(stage)
                continue
            ready = next((item for item in matching if item[2].done()), None)
            if ready is None:
                completed, _pending = wait(
                    [item[2] for item in matching],
                    return_when=FIRST_COMPLETED,
                )
                completed_future = next(iter(completed))
                ready = next(item for item in matching if item[2] is completed_future)
            self.pending.remove(ready)
            _queued_stage, _direct_required, future = ready
            try:
                scenario = future.result()
            except RuntimeError as exc:
                if "failed to sample a route-certified" not in str(exc):
                    raise
                self.failed_scenarios += 1
                consecutive_sampling_failures += 1
                self._fill(stage)
                if consecutive_sampling_failures >= max(
                    16,
                    4 * int(self.config.scenario_workers),
                ):
                    raise RuntimeError(
                        "scenario workers repeatedly exhausted the certified "
                        "sampling budget"
                    ) from exc
                continue
            self._fill(stage)
            return scenario
        raise RuntimeError("scenario prefetch queue unexpectedly became empty")

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)


class CurriculumManager:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.stage = max(
            0,
            min(len(CURRICULUM) - 1, int(config.curriculum_start_stage)),
        )
        self.stage_episodes = 0
        self.group_recent = {}

    @property
    def required_groups(self):
        return MASTERY_GROUPS_BY_STAGE[self.stage]

    @property
    def required_success_rate(self) -> float:
        # Intermediate curricula should move on once the policy is reliably
        # competent; only the final deployment distribution remains strict.
        if self.stage == len(CURRICULUM) - 1:
            return 1.0
        return float(np.clip(self.config.curriculum_success_threshold, 0.0, 1.0))

    def _window(self, group: str):
        if group not in self.group_recent:
            self.group_recent[group] = deque(
                maxlen=int(self.config.curriculum_window)
            )
        return self.group_recent[group]

    def record(
        self,
        success: bool,
        group: str,
        position_sector=None,
        yaw_sector=None,
    ) -> bool:
        if group not in self.required_groups:
            return False
        self._window(group).append(
            {
                "success": bool(success),
                "position_sector": (
                    None if position_sector is None else int(position_sector)
                ),
                "yaw_sector": None if yaw_sector is None else int(yaw_sector),
            }
        )
        self.stage_episodes += 1
        can_advance = (
            self.stage < len(CURRICULUM) - 1
            and self.mastered
        )
        if can_advance:
            self.stage += 1
            self.stage_episodes = 0
            self.group_recent.clear()
            return True
        return False

    @property
    def success_rate(self) -> float:
        rates = [
            item["success_rate"]
            for item in self.mastery_status["groups"].values()
        ]
        return float(min(rates)) if rates else 0.0

    @property
    def mastery_status(self) -> dict:
        groups = {}
        window_size = int(self.config.curriculum_window)
        required_rate = self.required_success_rate
        required_successes = int(
            math.ceil(required_rate * float(window_size) - 1e-12)
        )
        for group in self.required_groups:
            rows = list(self._window(group))
            successes = sum(bool(row["success"]) for row in rows)
            position_sectors = {
                int(row["position_sector"])
                for row in rows
                if row["position_sector"] is not None
            }
            yaw_sectors = {
                int(row["yaw_sector"])
                for row in rows
                if row["yaw_sector"] is not None
            }
            sector_complete = bool(
                group not in OMNIDIRECTIONAL_MASTERY_GROUPS
                or (
                    len(position_sectors) == 12
                    and len(yaw_sectors) == 12
                )
            )
            complete = bool(
                len(rows) == window_size
                and successes >= required_successes
                and sector_complete
            )
            groups[group] = {
                "samples": len(rows),
                "required_samples": window_size,
                "required_successes": required_successes,
                "successes": successes,
                "success_rate": (
                    successes / float(len(rows)) if rows else 0.0
                ),
                "position_sector_coverage": len(position_sectors),
                "yaw_sector_coverage": len(yaw_sectors),
                "sector_complete": sector_complete,
                "complete": complete,
            }
        return {
            "required_success_rate": required_rate,
            "required_successes": required_successes,
            "window": window_size,
            "groups": groups,
            "mastered": bool(
                groups and all(item["complete"] for item in groups.values())
            ),
        }

    @property
    def mastered(self) -> bool:
        return bool(self.mastery_status["mastered"])

    @property
    def final_mastered(self) -> bool:
        return bool(
            self.stage == len(CURRICULUM) - 1 and self.mastered
        )


def _write_json_line(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


def _connector_action(result, vehicle) -> np.ndarray:
    """Convert the first exact RS primitive into the normalized SAC action."""

    if not result.success or len(result.states) < 2:
        raise ValueError("a successful connector with at least two states is required")
    row = result.states[1]
    return np.asarray(
        [
            np.clip(float(row[4]) / max(1e-6, float(vehicle.max_steer)), -1.0, 1.0),
            1.0 if float(row[3]) >= 0.0 else -1.0,
        ],
        dtype=np.float32,
    )


def evaluate_agent(
    agent: SACAgent,
    sampler: ProceduralParkingSampler,
    stage: int,
    episodes: int,
    env_config,
    direct_connector_keep_probability: float = 0.25,
):
    successes = 0
    direct_successes = 0
    policy_attempts = 0
    policy_successes = 0
    decisions = []
    evaluation_rng = np.random.default_rng(7919 + int(stage))
    for _ in range(int(episodes)):
        direct_required = bool(
            int(stage) == 0
            or evaluation_rng.random() < float(direct_connector_keep_probability)
        )
        env = StaticParkingEnv(config=env_config)
        observation, _ = env.reset(
            sampler.sample(
                stage,
                ensure_route=True,
                direct_connector_required=direct_required,
            ),
            defer_observation=True,
        )
        connector = env.try_connector(commit=True)
        if connector.success:
            successes += 1
            direct_successes += 1
            decisions.append(0)
            continue
        policy_attempts += 1
        observation = env.observation()
        for _step in range(env_config.max_decisions):
            action = agent.act(observation, deterministic=True)
            observation, _reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                succeeded = bool(info.get("success", False))
                successes += int(succeeded)
                policy_successes += int(succeeded)
                decisions.append(env.steps)
                break
    return {
        "episodes": int(episodes),
        "success_rate": successes / float(max(1, episodes)),
        "direct_connector_rate": direct_successes / float(max(1, episodes)),
        "policy_attempts": int(policy_attempts),
        "policy_success_rate": policy_successes / float(max(1, policy_attempts)),
        "mean_decisions": float(np.mean(decisions)) if decisions else float("nan"),
    }


def train_procedural(
    train_config: TrainingConfig = TrainingConfig(),
    sac_config: SACConfig = SACConfig(),
    env_config: EnvConfig = EnvConfig(),
    device: str = "auto",
    resume: str = "",
    actor_init: str = "",
):
    if not 0.0 <= float(train_config.direct_connector_keep_probability) <= 1.0:
        raise ValueError("direct_connector_keep_probability must be in [0, 1]")
    if not 0.0 <= float(train_config.curriculum_mastery_probe_probability) <= 1.0:
        raise ValueError(
            "curriculum_mastery_probe_probability must be in [0, 1]"
        )
    if not 0.0 <= float(train_config.curriculum_success_threshold) <= 1.0:
        raise ValueError("curriculum_success_threshold must be in [0, 1]")
    if not 0.0 <= float(train_config.hard_scenario_replay_probability) <= 1.0:
        raise ValueError("hard_scenario_replay_probability must be in [0, 1]")
    if resume and actor_init:
        raise ValueError("resume and actor_init are mutually exclusive")
    output = Path(train_config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    training_env_config = replace(
        env_config,
        connector_min_decisions=max(
            int(env_config.connector_min_decisions),
            int(train_config.training_connector_min_decisions),
        ),
    )
    sampler = ProceduralParkingSampler(
        seed=train_config.seed,
        parking_map_path=train_config.parking_map_path or None,
        env_config=training_env_config,
    )
    scenario_prefetcher = ScenarioPrefetcher(train_config, training_env_config)
    minimum_replay_for_updates = max(
        int(sac_config.batch_size),
        (
            int(train_config.resume_replay_min_transitions)
            if resume
            else int(sac_config.batch_size)
        ),
    )
    with (output / "resolved_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "training": asdict(train_config),
                "resume": {
                    "checkpoint": str(resume),
                    "actor_initialization_checkpoint": str(actor_init),
                    "replay_refill_min_transitions": int(
                        minimum_replay_for_updates
                    ),
                },
                "sac": asdict(sac_config),
                "deployment_environment": asdict(env_config),
                "training_environment": asdict(training_env_config),
                "full_map_gt": {
                    "path": sampler.map.source_path,
                    "sha256": sampler.map.source_sha256,
                    "carla_map": sampler.map.carla_map,
                    "slot_count": len(sampler.map.slots),
                    "rows": list(sampler.map.rows),
                },
                "scenario_feasibility": {
                    "required": True,
                    "terminal_contract": "exact_hard_safety_straight_reverse_v1",
                    "full_route_contract": "exact_kinematic_start_to_terminal_dock_v1",
                    "non_direct_oracle": "constructive_omnidirectional_all_obstacles_v5",
                    "hybrid_astar_per_sample": False,
                    "curriculum": [asdict(stage) for stage in CURRICULUM],
                    "start_pose_sampling": {
                        "position_bearing_bins": 12,
                        "relative_vehicle_yaw_bins": 12,
                        "independent_position_and_yaw": True,
                        "distance_bands_m": {
                            "near": [3.2, 4.4],
                            "medium": [4.4, 5.8],
                            "far": [5.8, 7.2],
                        },
                        "schedule": (
                            "no pedestrians: perpendicular core -> perpendicular "
                            "omnidirectional -> parallel normal; then static "
                            "pedestrians -> pedestrian detours -> full extreme"
                        ),
                    },
                    "stage0_direct_connector_required": True,
                    "later_stage_direct_connector_probability": float(
                        train_config.direct_connector_keep_probability
                    ),
                    "terminal_reverse_candidates_m": list(
                        training_env_config.terminal_reverse_candidates
                    ),
                    "sample_spacing_m": training_env_config.connector_sample_m,
                },
            },
            handle,
            indent=2,
        )
    agent = SACAgent(
        sac_config,
        env_config.shield,
        device=device,
        pretrained_encoder_path=("" if resume else train_config.pretrained_encoder_path),
    )
    if resume:
        agent.load(resume, load_optimizers=True)
    elif actor_init:
        agent.load_actor_initialization(actor_init)
    replay = PrioritizedReplay(
        sac_config.replay_capacity,
        sac_config.vector_dim,
        (2, env_config.shield.steering_bins),
        obstacle_dim=sac_config.obstacle_dim,
        alpha=sac_config.per_alpha,
        seed=train_config.seed,
    )
    expert_replay = ExpertReplay(
        sac_config.expert_capacity,
        sac_config.vector_dim,
        (2, env_config.shield.steering_bins),
        obstacle_dim=sac_config.obstacle_dim,
        seed=train_config.seed + 911,
    )
    nstep = NStepAccumulator(sac_config.n_step, sac_config.gamma)
    curriculum = CurriculumManager(train_config)
    rng = np.random.default_rng(train_config.seed + 17)
    hard_scenarios = deque(maxlen=max(1, int(train_config.hard_scenario_capacity)))
    hard_scenario_ids = set()
    stage_start_environment_step = int(agent.environment_steps)
    episode = 0
    last_metrics = {}
    wall_start = time.perf_counter()
    last_log_wall = wall_start
    last_log_step = agent.environment_steps
    timing = {
        "scenario_sampling_s": 0.0,
        "action_selection_s": 0.0,
        "env_step_s": 0.0,
        "replay_sample_s": 0.0,
        "optimizer_update_s": 0.0,
        "expert_pretraining_s": 0.0,
        "evaluation_s": 0.0,
        "optimizer_updates": 0,
        "rs_policy_steps": 0,
        "rl_policy_steps": 0,
        "random_policy_steps": 0,
        "scenario_worker_failures": 0,
        "expert_samples_added": 0,
        "hard_replay_episodes": 0,
        "difficulty_rejections": 0,
    }
    def training_incomplete():
        return bool(
            agent.environment_steps < train_config.total_environment_steps
            or (
                train_config.continue_until_final_mastery
                and not curriculum.final_mastered
            )
        )

    while training_incomplete():
        direct_connector_rejections = 0
        non_direct_connector_rejections = 0
        sampling_started = time.perf_counter()
        initial_direct_connector = False
        env = StaticParkingEnv(config=training_env_config)
        failed_scenarios_before = scenario_prefetcher.failed_scenarios
        use_hard_replay = bool(
            hard_scenarios
            and agent.environment_steps >= sac_config.warmup_steps
            and rng.random() < float(train_config.hard_scenario_replay_probability)
        )
        if use_hard_replay:
            scenario = hard_scenarios[int(rng.integers(0, len(hard_scenarios)))]
            timing["hard_replay_episodes"] += 1
        else:
            scenario = scenario_prefetcher.get(curriculum.stage, sampler)
            stage_environment_steps = max(
                0,
                int(agent.environment_steps) - int(stage_start_environment_step),
            )
            allowed_route_switches = None
            if int(curriculum.stage) == 2:
                if stage_environment_steps < int(
                    train_config.omni_single_switch_environment_steps
                ):
                    allowed_route_switches = 1
                elif stage_environment_steps < int(
                    train_config.omni_three_switch_environment_steps
                ):
                    allowed_route_switches = 3
            while (
                allowed_route_switches is not None
                and int(
                    (scenario.metadata or {}).get(
                        "known_route_gear_switches", 0
                    )
                )
                > int(allowed_route_switches)
            ):
                timing["difficulty_rejections"] += 1
                scenario = scenario_prefetcher.get(curriculum.stage, sampler)
        timing["scenario_worker_failures"] += (
            scenario_prefetcher.failed_scenarios - failed_scenarios_before
        )
        scenario_metadata = scenario.metadata or {}
        mastery_group = _scenario_mastery_group(scenario_metadata)
        target_direct_connector = bool(
            scenario_metadata.get("requested_direct_connector", False)
        )
        mastery_probe = bool(
            (curriculum.stage == 0 or not target_direct_connector)
            and mastery_group in curriculum.required_groups
            and agent.environment_steps >= sac_config.warmup_steps
            and len(replay) >= minimum_replay_for_updates
            and rng.random()
            < float(train_config.curriculum_mastery_probe_probability)
        )
        requirement_rejections = int(
            scenario_metadata.get("direct_requirement_rejections", 0)
        )
        if target_direct_connector:
            non_direct_connector_rejections = requirement_rejections
        else:
            direct_connector_rejections = requirement_rejections
        observation, _ = env.reset(scenario, defer_observation=True)
        expert_added = 0
        if not use_hard_replay:
            expert_added = add_scenario_expert_samples(
                expert_replay,
                scenario,
                training_env_config,
                max_samples=sac_config.expert_samples_per_scenario,
                vehicle=env.vehicle,
            )
            timing["expert_samples_added"] += int(expert_added)
        expert_ready = len(expert_replay) >= max(
            int(sac_config.expert_min_samples),
            int(sac_config.expert_batch_size),
        )
        if (
            expert_ready
            and agent.environment_steps < sac_config.warmup_steps
            and not use_hard_replay
        ):
            pretrain_started = time.perf_counter()
            for _ in range(int(sac_config.expert_pretrain_updates_per_scenario)):
                last_metrics.update(
                    agent.behavior_clone(
                        expert_replay.sample(sac_config.expert_batch_size)
                    )
                )
            timing["expert_pretraining_s"] += (
                time.perf_counter() - pretrain_started
            )
        timing["scenario_sampling_s"] += time.perf_counter() - sampling_started
        nstep.clear()
        episode_reward = 0.0
        episode_success = False
        ended = False
        info = {"success": False}
        observation = env.observation()
        for _ in range(env_config.max_decisions):
            action_started = time.perf_counter()
            connector_preview = env.try_connector(commit=False)
            if env.steps == 0:
                initial_direct_connector = bool(connector_preview.success)
            if connector_preview.success:
                action = _connector_action(connector_preview, env.vehicle)
                timing["rs_policy_steps"] += 1
            elif agent.environment_steps < sac_config.warmup_steps:
                action = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                if abs(float(action[1])) < 0.15:
                    action[1] = math.copysign(0.15, float(action[1]) if action[1] != 0.0 else 1.0)
                timing["random_policy_steps"] += 1
            else:
                action = agent.act(
                    observation,
                    deterministic=mastery_probe,
                )
                timing["rl_policy_steps"] += 1
            timing["action_selection_s"] += time.perf_counter() - action_started
            env_step_started = time.perf_counter()
            next_observation, reward, terminated, truncated, info = env.step(action)
            timing["env_step_s"] += time.perf_counter() - env_step_started
            ended = bool(terminated or truncated)
            emitted = nstep.append(
                RawTransition(observation, action, reward, next_observation, ended)
            )
            for item in emitted:
                replay.add(**item)
            observation = next_observation
            episode_reward += reward
            agent.environment_steps += 1
            should_update = (
                not mastery_probe
                and len(replay) >= minimum_replay_for_updates
                and agent.environment_steps >= sac_config.warmup_steps
                and agent.environment_steps % max(1, int(sac_config.update_every)) == 0
            )
            if should_update:
                beta_progress = min(1.0, agent.environment_steps / float(max(1, sac_config.per_beta_steps)))
                beta = sac_config.per_beta_start + beta_progress * (1.0 - sac_config.per_beta_start)
                for _update in range(sac_config.updates_per_step):
                    sample_started = time.perf_counter()
                    batch = replay.sample(sac_config.batch_size, beta)
                    timing["replay_sample_s"] += time.perf_counter() - sample_started
                    update_started = time.perf_counter()
                    metrics = agent.update(
                        batch,
                        replay=replay,
                        expert_batch=(
                            expert_replay.sample(sac_config.expert_batch_size)
                            if len(expert_replay)
                            >= max(
                                int(sac_config.expert_min_samples),
                                int(sac_config.expert_batch_size),
                            )
                            else None
                        ),
                        expert_bc_weight=(
                            float(sac_config.expert_bc_initial_weight)
                            + min(
                                1.0,
                                agent.environment_steps
                                / float(max(1, sac_config.expert_bc_anneal_steps)),
                            )
                            * (
                                float(sac_config.expert_bc_final_weight)
                                - float(sac_config.expert_bc_initial_weight)
                            )
                        ),
                        collect_metrics=(
                            agent.environment_steps % train_config.log_every == 0
                            and _update == sac_config.updates_per_step - 1
                        ),
                    )
                    timing["optimizer_update_s"] += time.perf_counter() - update_started
                    timing["optimizer_updates"] += 1
                    if metrics:
                        last_metrics = metrics
            if agent.environment_steps % train_config.log_every == 0:
                log_wall = time.perf_counter()
                interval_seconds = max(1e-9, log_wall - last_log_wall)
                interval_steps = agent.environment_steps - last_log_step
                payload = {
                    "type": "train",
                    "environment_steps": agent.environment_steps,
                    "update_steps": agent.update_steps,
                    "episode": episode,
                    "stage": curriculum.stage,
                    "stage_name": CURRICULUM[curriculum.stage].name,
                    "stage_success_rate": curriculum.success_rate,
                    "mastery": curriculum.mastery_status,
                    "episode_reward": episode_reward,
                    "minimum_replay_for_updates": minimum_replay_for_updates,
                    "resume_replay_ready": (
                        len(replay) >= minimum_replay_for_updates
                    ),
                    "replay": replay.storage_stats,
                    "expert_replay": expert_replay.storage_stats,
                    "hard_scenario_bank": len(hard_scenarios),
                    "elapsed_s": time.perf_counter() - wall_start,
                    "timing": {
                        **timing,
                        "interval_environment_steps": int(interval_steps),
                        "interval_s": float(interval_seconds),
                        "environment_steps_per_s": interval_steps / interval_seconds,
                        "updates_per_s": timing["optimizer_updates"] / interval_seconds,
                    },
                }
                payload.update(last_metrics)
                _write_json_line(output / "train.jsonl", payload)
                print(json.dumps(payload, ensure_ascii=False), flush=True)
                last_log_wall = log_wall
                last_log_step = agent.environment_steps
                timing = {key: 0 if key == "optimizer_updates" else 0.0 for key in timing}
            if (
                train_config.checkpoint_every > 0
                and agent.environment_steps
                and agent.environment_steps % train_config.checkpoint_every == 0
            ):
                agent.save(output / ("step_{:09d}.pt".format(agent.environment_steps)))
                agent.save(output / "latest.pt")
            if (
                train_config.evaluation_every > 0
                and agent.environment_steps
                and agent.environment_steps % train_config.evaluation_every == 0
            ):
                evaluation_started = time.perf_counter()
                evaluation_sampler = ProceduralParkingSampler(
                    seed=train_config.seed + 1000003 + 1009 * curriculum.stage,
                    parking_map_path=train_config.parking_map_path or None,
                    env_config=env_config,
                )
                metrics = evaluate_agent(
                    agent,
                    evaluation_sampler,
                    curriculum.stage,
                    train_config.evaluation_episodes,
                    env_config,
                    train_config.direct_connector_keep_probability,
                )
                evaluation_elapsed = time.perf_counter() - evaluation_started
                timing["evaluation_s"] += evaluation_elapsed
                metrics.update(
                    {
                        "type": "evaluation",
                        "environment_steps": agent.environment_steps,
                        "stage": curriculum.stage,
                        "elapsed_s": evaluation_elapsed,
                    }
                )
                _write_json_line(output / "evaluation.jsonl", metrics)
            episode_success = bool(info.get("success", False)) if ended else False
            if ended or (
                agent.environment_steps >= train_config.total_environment_steps
                and not (
                    train_config.continue_until_final_mastery
                    and not curriculum.final_mastered
                )
            ):
                break
        requested_start_pose = scenario_metadata.get("requested_start_pose") or {}
        requested_position_sector = requested_start_pose.get(
            "position_sector",
            scenario_metadata.get("start_position_sector"),
        )
        requested_yaw_sector = requested_start_pose.get(
            "yaw_sector",
            scenario_metadata.get("start_yaw_sector"),
        )
        scenario_stage = curriculum.stage
        curriculum_eligible = bool(
            mastery_probe
            and (scenario_stage == 0 or not initial_direct_connector)
        )
        advanced = (
            curriculum.record(
                episode_success,
                mastery_group,
                position_sector=requested_position_sector,
                yaw_sector=requested_yaw_sector,
            )
            if curriculum_eligible
            else False
        )
        if advanced:
            stage_start_environment_step = int(agent.environment_steps)
            hard_scenarios.clear()
            hard_scenario_ids.clear()
        mastery_status = curriculum.mastery_status
        scenario_key = str(scenario.scenario_id)
        hard_eligible = bool(
            scenario_stage > 0
            and not initial_direct_connector
            and mastery_group in curriculum.required_groups
        )
        if hard_eligible and not episode_success:
            if scenario_key not in hard_scenario_ids:
                if len(hard_scenarios) == hard_scenarios.maxlen:
                    removed = hard_scenarios.popleft()
                    hard_scenario_ids.discard(str(removed.scenario_id))
                hard_scenarios.append(scenario)
                hard_scenario_ids.add(scenario_key)
        elif use_hard_replay and episode_success and scenario_key in hard_scenario_ids:
            hard_scenarios = deque(
                (item for item in hard_scenarios if str(item.scenario_id) != scenario_key),
                maxlen=max(1, int(train_config.hard_scenario_capacity)),
            )
            hard_scenario_ids.discard(scenario_key)
        _write_json_line(
            output / "episodes.jsonl",
            {
                "episode": episode,
                "environment_steps": agent.environment_steps,
                "reward": episode_reward,
                "success": episode_success,
                "decisions": env.steps,
                "stage": curriculum.stage,
                "scenario_stage": scenario_stage,
                "advanced": advanced,
                "mastery_probe": mastery_probe,
                "mastery_group": mastery_group,
                "mastery": mastery_status,
                "scenario_id": scenario.scenario_id,
                "parking_type": (scenario.metadata or {}).get(
                    "parking_type", "perpendicular"
                ),
                "paper_difficulty": (scenario.metadata or {}).get(
                    "paper_difficulty"
                ),
                "scenario_family": (scenario.metadata or {}).get(
                    "scenario_family", "perpendicular_standard"
                ),
                "start_pose_distribution": (scenario.metadata or {}).get(
                    "start_pose_distribution", "standard"
                ),
                "start_position_sector": (scenario.metadata or {}).get(
                    "start_position_sector"
                ),
                "start_yaw_sector": (scenario.metadata or {}).get(
                    "start_yaw_sector"
                ),
                "requested_start_position_sector": requested_position_sector,
                "requested_start_yaw_sector": requested_yaw_sector,
                "start_distance_m": (scenario.metadata or {}).get(
                    "start_distance_m"
                ),
                "start_bearing_deg": (scenario.metadata or {}).get(
                    "start_bearing_deg"
                ),
                "start_relative_yaw_deg": (scenario.metadata or {}).get(
                    "start_relative_yaw_deg"
                ),
                "target_slot_id": (scenario.metadata or {}).get("target_slot_id"),
                "slot_length_m": (scenario.metadata or {}).get("slot_length_m"),
                "paper_equivalent_physical_gap_m": (scenario.metadata or {}).get(
                    "paper_equivalent_physical_gap_m"
                ),
                "parked_vehicle_count": (scenario.metadata or {}).get("parked_vehicle_count"),
                "pedestrian_count": (scenario.metadata or {}).get("pedestrian_count"),
                "pedestrian_route_blocker_required": (scenario.metadata or {}).get(
                    "pedestrian_route_blocker_required", False
                ),
                "pedestrian_induced_detour_certified": (scenario.metadata or {}).get(
                    "pedestrian_induced_detour_certified", False
                ),
                "pedestrian_detour_rejections": (scenario.metadata or {}).get(
                    "pedestrian_detour_rejections", 0
                ),
                "direct_connector_rejections": direct_connector_rejections,
                "non_direct_connector_rejections": non_direct_connector_rejections,
                "initial_direct_connector": initial_direct_connector,
                "target_direct_connector": target_direct_connector,
                "curriculum_eligible": curriculum_eligible,
                "resume_replay_ready": (
                    len(replay) >= minimum_replay_for_updates
                ),
                "known_route_kind": (scenario.metadata or {}).get("known_route_kind"),
                "known_route_length_m": (scenario.metadata or {}).get(
                    "known_route_length_m"
                ),
                "known_route_gear_switches": (scenario.metadata or {}).get(
                    "known_route_gear_switches", 0
                ),
                "expert_samples_added": int(expert_added),
                "hard_replay": bool(use_hard_replay),
                "hard_scenario_bank": len(hard_scenarios),
                "known_route_min_clearance_m": (scenario.metadata or {}).get(
                    "known_route_min_clearance_m"
                ),
                "hybrid_astar_generation_gate": (scenario.metadata or {}).get(
                    "hybrid_astar_generation_gate", False
                ),
                "route_gate_rejections": (scenario.metadata or {}).get("route_gate_rejections", 0),
            },
        )
        episode += 1
    scenario_prefetcher.close()
    agent.save(output / "final.pt")
    agent.save(output / "latest.pt")
    if train_config.final_evaluation_episodes > 0:
        final_sampler = ProceduralParkingSampler(
            seed=train_config.seed + 2000003 + 1009 * curriculum.stage,
            parking_map_path=train_config.parking_map_path or None,
            env_config=env_config,
        )
        final_metrics = evaluate_agent(
            agent,
            final_sampler,
            curriculum.stage,
            train_config.final_evaluation_episodes,
            env_config,
            train_config.direct_connector_keep_probability,
        )
        final_metrics.update(
            {
                "type": "final_evaluation",
                "environment_steps": agent.environment_steps,
                "stage": curriculum.stage,
            }
        )
        _write_json_line(output / "evaluation.jsonl", final_metrics)
    return agent
