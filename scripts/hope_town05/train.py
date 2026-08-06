"""End-to-end procedural-only HOPE-CARLA training and fixed validation."""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import SystemConfig
from .environment import HOPEParkingEnv
from .replay import FAMILIES, StratifiedPrioritizedReplay
from .sac import ShieldedSAC
from .scenario import HOPEScenarioGenerator
from .scheduler import VulnerabilityFamilyScheduler
from .vehicle import TeslaModel3Spec


def _duration(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "unknown"
    seconds = max(0, int(seconds))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, _ = divmod(seconds, 60)
    return ("{}d ".format(days) if days else "") + "{:02d}:{:02d}".format(hours, minutes)


def scheduled_update_count(
    previous_transition: int,
    current_transition: int,
    warmup_transitions: int,
    update_interval_transitions: int,
) -> int:
    """Count update boundaries crossed after replay warmup.

    The collector can add several transitions at once when multiple workers are
    active. Counting crossed boundaries preserves exactly one optimizer update
    per configured number of *global* environment transitions.
    """

    if current_transition < previous_transition:
        raise ValueError("current transition must not precede previous transition")
    if update_interval_transitions < 1:
        raise ValueError("update interval must be positive")
    eligible_before = max(0, int(previous_transition) - int(warmup_transitions))
    eligible_after = max(0, int(current_transition) - int(warmup_transitions))
    return (
        eligible_after // int(update_interval_transitions)
        - eligible_before // int(update_interval_transitions)
    )


class Dashboard:
    def __init__(self, maximum_steps: int, maximum_episodes: int, warmup_transitions: int = 10_000):
        self.maximum_steps = maximum_steps
        self.maximum_episodes = maximum_episodes
        self.warmup_transitions = int(warmup_transitions)
        self.started = time.perf_counter()
        self.last_step = 0
        self.last_episode = 0
        self.last_time = self.started
        self.episode_success = deque(maxlen=100)
        self.family_success = {family: deque(maxlen=100) for family in FAMILIES}
        self.losses: Dict[str, float] = {}

    def complete_episode(self, family: str, success: bool) -> None:
        self.episode_success.append(float(success))
        self.family_success[family].append(float(success))

    def update_loss(self, values: Dict[str, float]) -> None:
        self.losses = dict(values)

    def print(self, step: int, episode: int, scene_info: Mapping[str, object], replay_size: int) -> Dict[str, object]:
        now = time.perf_counter()
        interval_speed = (step - self.last_step) / max(1.0e-6, now - self.last_time)
        overall_speed = step / max(1.0e-6, now - self.started)
        episode_speed = episode / max(1.0e-6, now - self.started)
        step_eta = (self.maximum_steps - step) / max(1.0e-6, overall_speed)
        episode_eta = (
            (self.maximum_episodes - episode) / episode_speed
            if episode_speed > 0.0 else math.inf
        )
        eta = min(step_eta, episode_eta)
        success = 100.0 * float(np.mean(self.episode_success)) if self.episode_success else 0.0
        family = str(scene_info.get("family", "-"))
        family_rate = 100.0 * float(np.mean(self.family_success[family])) if self.family_success[family] else 0.0
        print(
            "[episode {:>7,}/{:,} {:5.1f}%] transition {:>9,}/{:,} | {} | slot {} | {}".format(
                episode, self.maximum_episodes, 100.0 * episode / self.maximum_episodes,
                step, self.maximum_steps, family,
                scene_info.get("slot_id", "-"), scene_info.get("source", "-"),
            ), flush=True,
        )
        print("  success recent100: all {:5.1f}% / current family {:5.1f}% | replay {:,}".format(
            success, family_rate, replay_size), flush=True)
        if self.losses:
            print(
                "  critic {:.4f} | actor {:.4f} | intervention {:.4f} | alpha {:.4f} | TD {:.4f}".format(
                    self.losses["critic_loss"], self.losses["actor_loss"],
                    self.losses.get("historical_intervention_loss", 0.0), self.losses["alpha"],
                    self.losses["td_abs"],
                ), flush=True,
            )
        else:
            print("  optimizer: replay warmup (starts after {:,} transitions)".format(
                self.warmup_transitions
            ), flush=True)
        print("  speed {:.2f} step/s (recent {:.2f}) | elapsed {} | ETA {}".format(
            overall_speed, interval_speed, _duration(now - self.started), _duration(eta)), flush=True)
        self.last_step, self.last_episode, self.last_time = step, episode, now
        return {
            "step": step, "episode": episode, "success_recent100": success / 100.0,
            "family": family, "family_success_recent100": family_rate / 100.0,
            "replay_size": replay_size, "steps_per_second": overall_speed,
            "eta_seconds": eta, **self.losses,
        }


def choose_decision_action(
    environment: HOPEParkingEnv,
    observation,
    agent: ShieldedSAC,
    deterministic: bool,
    random_policy_action: bool = False,
) -> Tuple[np.ndarray, str, bool]:
    """Original HOPE fusion: test RS at every decision, SAC only on failure."""

    rs_action = environment.rs_suffix_action()
    if rs_action is not None:
        return np.asarray(rs_action, dtype=np.float32), "rs", False
    if random_policy_action:
        action = np.random.uniform(-1.0, 1.0, 2).astype(np.float32)
    else:
        action = agent.act(observation.as_dict(), deterministic=deterministic)
    return np.asarray(action, dtype=np.float32), "rl", True


def _capture_global_rng() -> Dict[str, object]:
    state: Dict[str, object] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_global_rng(state: Mapping[str, object]) -> None:
    random.setstate(state["python"])  # type: ignore[arg-type]
    np.random.set_state(state["numpy"])  # type: ignore[arg-type]
    torch.set_rng_state(state["torch_cpu"])  # type: ignore[arg-type]
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])  # type: ignore[arg-type]


def _write_replay(path: Path, replay: StratifiedPrioritizedReplay) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(replay, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def save_checkpoint(
    output_dir: Path,
    name: str,
    step: int,
    episode: int,
    agent: ShieldedSAC,
    replay: StratifiedPrioritizedReplay,
    save_replay: bool,
    training_state: Mapping[str, object],
    update_latest: bool = False,
) -> Path:
    directory = output_dir / "checkpoints"
    checkpoint = directory / "{}.pt".format(name)
    replay_file = None
    if save_replay:
        replay_path = directory / "{}.replay.pkl".format(name)
        _write_replay(replay_path, replay)
        replay_file = replay_path.name
    extra = {
        "step": int(step), "episode": int(episode),
        "replay_file": replay_file, "training_state": dict(training_state),
    }
    agent.save(checkpoint, extra)
    if update_latest:
        agent.save(directory / "latest.pt", extra)
    return checkpoint


def load_resume(
    checkpoint: str,
    agent: ShieldedSAC,
) -> Tuple[int, int, Optional[StratifiedPrioritizedReplay], Dict[str, object]]:
    checkpoint_path = Path(checkpoint).resolve()
    payload = torch.load(checkpoint_path, map_location=agent.device, weights_only=False)
    agent.load_state_dict(payload, load_optimizers=True)
    extra = dict(payload.get("extra") or {})
    replay = None
    replay_file = extra.get("replay_file")
    if replay_file:
        replay_path = checkpoint_path.parent / str(replay_file)
        if not replay_path.is_file():
            raise FileNotFoundError("checkpoint-paired replay is missing: {}".format(replay_path))
        with replay_path.open("rb") as handle:
            replay = pickle.load(handle)
    return (
        int(extra.get("step", 0)), int(extra.get("episode", 0)), replay,
        dict(extra.get("training_state") or {}),
    )


def fixed_validation(
    agent: ShieldedSAC,
    config: SystemConfig,
    vehicle: TeslaModel3Spec,
    episodes_per_family: int,
) -> Dict[str, object]:
    """Evaluate the immutable seed set with the same RS/SAC fusion as deployment."""

    generator = HOPEScenarioGenerator(
        config, vehicle, seed=991_731, split="validation"
    )
    environment = HOPEParkingEnv(generator, config, vehicle)
    totals = defaultdict(float)
    family_metrics: Dict[str, Dict[str, float]] = {}
    started = time.perf_counter()
    for family in FAMILIES:
        values = defaultdict(float)
        count = max(1, int(episodes_per_family))
        for _ in range(count):
            observation, _ = environment.reset(family)
            last_direction = 0
            while True:
                action, source, raw_valid = choose_decision_action(
                    environment, observation, agent, deterministic=True
                )
                result = environment.step(
                    action, raw_action_valid=raw_valid, stage="fixed_validation"
                )
                executed = np.asarray(result.info["executed_unit_action"], dtype=np.float32)
                direction = int(np.sign(executed[1]))
                speed_limit = (
                    config.dynamics.forward_speed_mps if direction >= 0
                    else config.dynamics.reverse_speed_mps
                )
                values["path_cost"] += abs(float(executed[1])) * speed_limit * config.dynamics.decision_dt_s
                if direction and last_direction and direction != last_direction:
                    values["path_cost"] += 2.0
                if direction:
                    last_direction = direction
                values["decisions"] += 1.0
                values["rs_decisions"] += float(source == "rs")
                values["shield_overrides"] += float(result.info["shield_override"])
                values["globally_blocked"] += float(result.info["globally_blocked"])
                observation = result.observation
                if result.done:
                    break
            values["hope_success"] += float(result.info["hope_success"])
            values["deployment_success"] += float(result.info["deployment_success"])
            values["strict_success"] += float(result.info["strict_success"])
            values["collisions"] += float(result.info["collision"])
            values["position_error_m"] += float(result.info["position_error_m"])
            values["yaw_error_deg"] += float(result.info["yaw_error_deg"])
            values["completion_time_s"] += (
                float(result.info["decision"]) * config.dynamics.decision_dt_s
            )
        decision_count = max(1.0, values["decisions"])
        family_metrics[family] = {
            "hope_success": values["hope_success"] / count,
            "deployment_success": values["deployment_success"] / count,
            "strict_success": values["strict_success"] / count,
            "collision_rate": values["collisions"] / count,
            "position_error_m": values["position_error_m"] / count,
            "yaw_error_deg": values["yaw_error_deg"] / count,
            "completion_time_s": values["completion_time_s"] / count,
            "path_cost": values["path_cost"] / count,
            "rs_usage_rate": values["rs_decisions"] / decision_count,
            "shield_override_rate": values["shield_overrides"] / decision_count,
            "globally_blocked_rate": values["globally_blocked"] / decision_count,
        }
        for key, value in family_metrics[family].items():
            totals[key] += value
    summary = {key: value / len(FAMILIES) for key, value in totals.items()}
    deployment_by_family = {
        family: family_metrics[family]["deployment_success"] for family in FAMILIES
    }
    return {
        "families": family_metrics,
        "family_deployment_success": deployment_by_family,
        "minimum_family_deployment_success": min(deployment_by_family.values()),
        **summary,
        "elapsed_s": time.perf_counter() - started,
    }


def is_better_validation(
    candidate: Mapping[str, object],
    incumbent: Optional[Mapping[str, object]],
    deployment_tolerance: float = 0.005,
) -> bool:
    """Deployment-first lexicographic checkpoint selection."""

    if incumbent is None:
        return True
    primary = float(candidate["deployment_success"]) - float(incumbent["deployment_success"])
    if primary > deployment_tolerance:
        return True
    if primary < -deployment_tolerance:
        return False
    comparisons = (
        ("strict_success", True),
        ("collision_rate", False),
        ("completion_time_s", False),
        ("path_cost", False),
    )
    for key, higher_is_better in comparisons:
        left, right = float(candidate[key]), float(incumbent[key])
        if abs(left - right) <= 1.0e-9:
            continue
        return left > right if higher_is_better else left < right
    return False


def _training_state(
    environments: Sequence[HOPEParkingEnv],
    generators: Sequence[HOPEScenarioGenerator],
    scheduler: VulnerabilityFamilyScheduler,
    scene_infos: Sequence[Mapping[str, object]],
    episode_returns: Sequence[float],
    best_validation: Optional[Mapping[str, object]],
    validations_without_improvement: int,
    mastery_streak: int,
    recent_validation_scores: Sequence[float],
    target_steps: int,
    target_episodes: int,
) -> Dict[str, object]:
    return {
        "global_rng": _capture_global_rng(),
        "generator_rng": [generator.rng.bit_generator.state for generator in generators],
        "scheduler": scheduler.state_dict(),
        "environments": [environment.snapshot() for environment in environments],
        "scene_infos": [dict(info) for info in scene_infos],
        "episode_returns": list(map(float, episode_returns)),
        "best_validation": None if best_validation is None else dict(best_validation),
        "validations_without_improvement": int(validations_without_improvement),
        "mastery_streak": int(mastery_streak),
        "recent_validation_scores": list(map(float, recent_validation_scores)),
        "target_steps": int(target_steps),
        "target_episodes": int(target_episodes),
    }


def train(args: argparse.Namespace) -> None:
    config = SystemConfig.reference() if args.mode == "reference" else SystemConfig()
    if args.max_steps is not None:
        config = replace(config, training=replace(
            config.training, maximum_transitions=int(args.max_steps)
        ))
    if args.max_episodes is not None:
        config = replace(config, training=replace(
            config.training, maximum_episodes=int(args.max_episodes)
        ))
    if args.warmup_transitions is not None:
        config = replace(config, sac=replace(
            config.sac, warmup_transitions=int(args.warmup_transitions)
        ))
    if args.bev_pretrained_checkpoint:
        config = replace(
            config,
            network=replace(
                config.network,
                bev_pretrained_checkpoint=str(Path(args.bev_pretrained_checkpoint).resolve()),
            ),
        )
    config.validate()
    random.seed(config.training.seed)
    np.random.seed(config.training.seed)
    torch.manual_seed(config.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.training.seed)
        torch.set_float32_matmul_precision("high")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(config.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log_path = output_dir / "training.jsonl"
    vehicle = TeslaModel3Spec()
    agent = ShieldedSAC(config, args.device)
    replay = StratifiedPrioritizedReplay(
        config.sac.replay_capacity, config.sac.per_alpha,
        config.sac.priority_cap, config.training.seed,
        stratified=(config.network.mode == "enhanced"),
    )
    scheduler = VulnerabilityFamilyScheduler(
        config.scenario.families,
        config.training.family_uniform_probability,
        config.training.seed + 700_001,
    )
    step, episode, resumed_state = 0, 0, {}
    if args.resume:
        step, episode, resumed_replay, resumed_state = load_resume(args.resume, agent)
        if resumed_replay is not None:
            replay = resumed_replay
        elif args.require_exact_resume:
            raise RuntimeError("exact resume requested but checkpoint has no paired replay")

    target_steps = int(resumed_state.get("target_steps", config.training.maximum_transitions))
    target_episodes = int(resumed_state.get("target_episodes", config.training.maximum_episodes))
    dashboard = Dashboard(
        target_steps, target_episodes, config.sac.warmup_transitions
    )
    worker_count = max(1, int(args.workers or config.training.worker_count))
    generators = [
        HOPEScenarioGenerator(
            config, vehicle,
            config.training.seed + 10_007 * worker_index,
            split="train",
        )
        for worker_index in range(worker_count)
    ]
    environments = [HOPEParkingEnv(generator, config, vehicle) for generator in generators]
    executor = ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="hope-env")

    best_validation = resumed_state.get("best_validation")
    validations_without_improvement = int(resumed_state.get("validations_without_improvement", 0))
    mastery_streak = int(resumed_state.get("mastery_streak", 0))
    recent_validation_scores = deque(
        resumed_state.get("recent_validation_scores", ()), maxlen=3
    )
    if resumed_state:
        scheduler.load_state_dict(resumed_state["scheduler"])
        generator_states = list(resumed_state["generator_rng"])
        snapshots = list(resumed_state["environments"])
        if len(snapshots) != worker_count:
            raise ValueError("resume worker count must equal checkpoint worker count")
        for generator, state in zip(generators, generator_states):
            generator.rng.bit_generator.state = state
        restored = [environment.restore(snapshot) for environment, snapshot in zip(environments, snapshots)]
        observations = [item[0] for item in restored]
        scene_infos = [dict(item) for item in resumed_state["scene_infos"]]
        episode_returns = list(map(float, resumed_state["episode_returns"]))
        _restore_global_rng(resumed_state["global_rng"])
        print("exact resume at step {:,}, episode {:,}, replay {:,}".format(
            step, episode, len(replay)), flush=True)
    else:
        reset_futures = [
            executor.submit(environment.reset, scheduler.sample_family())
            for environment in environments
        ]
        resets = [future.result() for future in reset_futures]
        observations = [item[0] for item in resets]
        scene_infos = [item[1] for item in resets]
        episode_returns = [0.0 for _ in environments]

    stop_requested = False
    next_log = 1 if step == 0 else ((step // config.training.log_interval) + 1) * config.training.log_interval
    next_checkpoint = ((step // config.training.checkpoint_interval) + 1) * config.training.checkpoint_interval
    next_validation = ((step // config.training.validation_interval) + 1) * config.training.validation_interval
    episode_checkpoint_interval = config.training.episode_checkpoint_interval
    next_episode_checkpoint = (
        ((episode // episode_checkpoint_interval) + 1) * episode_checkpoint_interval
        if episode_checkpoint_interval > 0 else 2_147_483_647
    )
    try:
        while step < target_steps and episode < target_episodes and not stop_requested:
            previous_step = step
            active_count = min(
                worker_count,
                target_steps - step,
                target_episodes - episode,
            )
            actions = [None] * active_count
            sources = ["rl"] * active_count
            raw_valid = [True] * active_count

            rs_futures = {
                index: executor.submit(environments[index].rs_suffix_action)
                for index in range(active_count)
            }
            policy_indices = []
            for index, future in rs_futures.items():
                rs_action = future.result()
                if rs_action is not None:
                    actions[index] = rs_action
                    sources[index] = "rs"
                    raw_valid[index] = False
                elif step + index < config.sac.warmup_transitions:
                    actions[index] = np.random.uniform(-1.0, 1.0, 2).astype(np.float32)
                else:
                    policy_indices.append(index)
            if policy_indices:
                policy_actions = agent.act_batch(
                    [observations[index].as_dict() for index in policy_indices],
                    deterministic=False,
                )
                for index, action in zip(policy_indices, policy_actions):
                    actions[index] = action
            step_futures = [
                executor.submit(
                    environments[index].step,
                    actions[index],
                    raw_valid[index],
                    "hope_mixed/{}".format(scene_infos[index]["family"]),
                )
                for index in range(active_count)
            ]
            results = [future.result() for future in step_futures]

            completed_indices = []
            for index, result in enumerate(results):
                replay.add(
                    observations[index],
                    result.info["raw_action_unit"],
                    bool(result.info["raw_action_valid"]),
                    result.info["executed_unit_action"],
                    result.reward,
                    result.observation,
                    result.done,
                    str(scene_infos[index]["family"]),
                    sources[index],
                    str(result.info["stage"]),
                    bool(result.info["shield_override"]),
                    bool(result.info["motion_available_for_sample"]),
                    bool(result.info["globally_blocked"]),
                    float(result.info["intervention_ratio"]),
                )
                observations[index] = result.observation
                episode_returns[index] += result.reward
                step += 1
                if result.done:
                    completed_family = str(scene_infos[index]["family"])
                    completed_success = bool(result.info["success"])
                    dashboard.complete_episode(completed_family, completed_success)
                    scheduler.record_episode(completed_family, completed_success)
                    episode += 1
                    with log_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({
                            "type": "episode", "step": step, "episode": episode,
                            "worker": index, "return": episode_returns[index],
                            "action_source_at_terminal": sources[index],
                            **scene_infos[index], **result.info,
                        }, ensure_ascii=False, default=lambda value: value.tolist() if isinstance(value, np.ndarray) else str(value)) + "\n")
                    completed_indices.append(index)

            if completed_indices:
                reset_futures = {
                    index: executor.submit(environments[index].reset, scheduler.sample_family())
                    for index in completed_indices
                }
                for index, future in reset_futures.items():
                    observations[index], scene_infos[index] = future.result()
                    episode_returns[index] = 0.0

            if len(replay) >= max(config.sac.batch_size, config.sac.warmup_transitions):
                beta_fraction = min(1.0, step / float(config.sac.per_beta_steps))
                beta = config.sac.per_beta_start + beta_fraction * (1.0 - config.sac.per_beta_start)
                updates_due = scheduled_update_count(
                    previous_step,
                    step,
                    config.sac.warmup_transitions,
                    config.sac.update_interval_transitions,
                )
                for _ in range(updates_due):
                    dashboard.update_loss(agent.update(replay, beta))

            if step >= next_log:
                row = dashboard.print(step, episode, scene_infos[0], len(replay))
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"type": "dashboard", **row}, ensure_ascii=False) + "\n")
                while next_log <= step:
                    next_log += config.training.log_interval

            def current_training_state() -> Dict[str, object]:
                return _training_state(
                    environments, generators, scheduler, scene_infos, episode_returns,
                    best_validation if isinstance(best_validation, Mapping) else None,
                    validations_without_improvement, mastery_streak,
                    recent_validation_scores, target_steps, target_episodes,
                )

            if episode >= next_episode_checkpoint:
                name = "episode_{:06d}".format(episode)
                path = save_checkpoint(
                    output_dir, name, step, episode, agent, replay,
                    args.save_replay, current_training_state(), update_latest=True,
                )
                print("  checkpoint: {}".format(path), flush=True)
                while next_episode_checkpoint <= episode:
                    next_episode_checkpoint += episode_checkpoint_interval

            if step >= next_checkpoint:
                name = "step_{:09d}".format(step)
                path = save_checkpoint(
                    output_dir, name, step, episode, agent, replay,
                    args.save_replay, current_training_state(), update_latest=True,
                )
                print("  checkpoint: {}".format(path), flush=True)
                while next_checkpoint <= step:
                    next_checkpoint += config.training.checkpoint_interval

            if config.training.online_validation and step >= next_validation:
                validation = fixed_validation(
                    agent, config, vehicle, args.evaluation_episodes
                )
                score = float(validation["minimum_family_deployment_success"])
                recent_validation_scores.append(score)
                if score >= config.training.promotion_deployment_rate:
                    mastery_streak += 1
                else:
                    mastery_streak = 0
                if is_better_validation(
                    validation,
                    best_validation if isinstance(best_validation, Mapping) else None,
                ):
                    best_validation = dict(validation)
                    validations_without_improvement = 0
                    save_checkpoint(
                        output_dir, "best", step, episode, agent, replay,
                        args.save_replay, current_training_state(), update_latest=False,
                    )
                else:
                    validations_without_improvement += 1
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "type": "validation", "step": step,
                        "mastery_streak": mastery_streak, **validation,
                    }, ensure_ascii=False) + "\n")
                print(
                    "  validation deployment {:.1f}% | strict {:.1f}% | worst {:.1f}% | collision {:.2f}%".format(
                        100.0 * float(validation["deployment_success"]),
                        100.0 * float(validation["strict_success"]), 100.0 * score,
                        100.0 * float(validation["collision_rate"]),
                    ), flush=True,
                )
                print("  mastery {}/{} | RS {:.1f}% | shield {:.1f}% | {:.1f} min".format(
                    mastery_streak, config.training.mastery_consecutive_validations,
                    100.0 * float(validation["rs_usage_rate"]),
                    100.0 * float(validation["shield_override_rate"]),
                    float(validation["elapsed_s"]) / 60.0,
                ), flush=True)
                if mastery_streak >= config.training.mastery_consecutive_validations:
                    print("  mastery gate reached on consecutive fixed validations", flush=True)
                    stop_requested = True
                elif validations_without_improvement >= config.training.early_stop_patience:
                    print("  early stop: lexicographic validation did not improve for {} checks".format(
                        config.training.early_stop_patience), flush=True)
                    stop_requested = True
                while next_validation <= step:
                    next_validation += config.training.validation_interval
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    final_state = _training_state(
        environments, generators, scheduler, scene_infos, episode_returns,
        best_validation if isinstance(best_validation, Mapping) else None,
        validations_without_improvement, mastery_streak, recent_validation_scores,
        target_steps, target_episodes,
    )
    path = save_checkpoint(
        output_dir, "step_{:09d}".format(step), step, episode, agent, replay,
        args.save_replay, final_state, update_latest=True,
    )
    print("training complete: {}".format(path), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="logs/hope_procedural_carla_enhanced_seed42")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--warmup-transitions", type=int)
    parser.add_argument("--resume")
    parser.add_argument("--bev-pretrained-checkpoint")
    parser.add_argument("--save-replay", action="store_true", help="save checkpoint-paired compressed replay")
    parser.add_argument("--require-exact-resume", action="store_true")
    parser.add_argument("--mode", choices=("enhanced", "reference"), default="enhanced")
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=None)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
