#!/usr/bin/env python3
"""Train the full-resolution static RL-OGM SAC+RS policy."""

import argparse
from dataclasses import replace

from rl_ogm.config import EnvConfig, SACConfig
from rl_ogm.training import TrainingConfig, train_procedural


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-steps", type=int, default=500000)
    parser.add_argument("--output-dir", default="checkpoints/rl_ogm_static")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", default="")
    parser.add_argument(
        "--actor-init",
        default="",
        help="warm-start Actor only; Critic, entropy, replay and counters start fresh",
    )
    parser.add_argument(
        "--pretrained-encoder",
        default="",
        help="planning-aware single-OGM encoder checkpoint used before SAC",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--parking-map",
        default="",
        help="CVT Town05 slot_map/parking_slots.json (auto-discovered when omitted)",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--replay-capacity", type=int, default=150000)
    parser.add_argument("--warmup-steps", type=int, default=10240)
    parser.add_argument("--update-every", type=int, default=10)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--policy-delay", type=int, default=2)
    parser.add_argument("--curriculum-start-stage", type=int, default=0)
    parser.add_argument("--resume-replay-min-transitions", type=int, default=4096)
    parser.add_argument("--mastery-probe-probability", type=float, default=0.25)
    parser.add_argument("--curriculum-success-threshold", type=float, default=0.97)
    parser.add_argument("--continue-until-final-mastery", action="store_true")
    parser.add_argument("--scenario-workers", type=int, default=8)
    parser.add_argument("--scenario-prefetch", type=int, default=24)
    parser.add_argument("--hard-replay-probability", type=float, default=0.35)
    parser.add_argument("--hard-replay-capacity", type=int, default=256)
    parser.add_argument("--checkpoint-every", type=int, default=100000)
    parser.add_argument("--evaluation-every", type=int, default=50000)
    parser.add_argument("--evaluation-episodes", type=int, default=12)
    parser.add_argument("--final-evaluation-episodes", type=int, default=100)
    parser.add_argument("--training-connector-min-decisions", type=int, default=0)
    parser.add_argument("--direct-connector-keep-probability", type=float, default=0.25)
    parser.add_argument("--drq-translation-augmentation", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
        default="default",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run a tiny pipeline check; it is not a useful trained policy",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    total_steps = 64 if args.smoke else int(args.total_steps)
    training = TrainingConfig(
        total_environment_steps=total_steps,
        seed=args.seed,
        checkpoint_every=(64 if args.smoke else args.checkpoint_every),
        log_every=(8 if args.smoke else 1000),
        evaluation_every=(10 ** 9 if args.smoke else args.evaluation_every),
        evaluation_episodes=(0 if args.smoke else args.evaluation_episodes),
        final_evaluation_episodes=(0 if args.smoke else args.final_evaluation_episodes),
        output_dir=args.output_dir,
        parking_map_path=args.parking_map,
        pretrained_encoder_path=args.pretrained_encoder,
        training_connector_min_decisions=args.training_connector_min_decisions,
        direct_connector_keep_probability=args.direct_connector_keep_probability,
        curriculum_start_stage=args.curriculum_start_stage,
        resume_replay_min_transitions=args.resume_replay_min_transitions,
        curriculum_mastery_probe_probability=args.mastery_probe_probability,
        curriculum_success_threshold=args.curriculum_success_threshold,
        continue_until_final_mastery=args.continue_until_final_mastery,
        scenario_workers=(0 if args.smoke else args.scenario_workers),
        scenario_prefetch=(0 if args.smoke else args.scenario_prefetch),
        hard_scenario_replay_probability=(
            0.0 if args.smoke else args.hard_replay_probability
        ),
        hard_scenario_capacity=(8 if args.smoke else args.hard_replay_capacity),
    )
    sac = SACConfig(
        batch_size=(8 if args.smoke else args.batch_size),
        replay_capacity=(128 if args.smoke else args.replay_capacity),
        warmup_steps=(16 if args.smoke else args.warmup_steps),
        update_every=(1 if args.smoke else args.update_every),
        updates_per_step=(1 if args.smoke else args.updates_per_step),
        policy_delay=args.policy_delay,
        per_beta_steps=total_steps,
        drq_translation_augmentation=args.drq_translation_augmentation,
        compile_model=bool(args.compile and not args.no_compile and not args.smoke),
        compile_mode=args.compile_mode,
        expert_capacity=(128 if args.smoke else SACConfig().expert_capacity),
        expert_batch_size=(8 if args.smoke else SACConfig().expert_batch_size),
        expert_min_samples=(8 if args.smoke else SACConfig().expert_min_samples),
        expert_samples_per_scenario=(
            2 if args.smoke else SACConfig().expert_samples_per_scenario
        ),
        expert_pretrain_updates_per_scenario=(
            1 if args.smoke else SACConfig().expert_pretrain_updates_per_scenario
        ),
    )
    train_procedural(
        train_config=training,
        sac_config=sac,
        env_config=EnvConfig(),
        device=args.device,
        resume=args.resume,
        actor_init=args.actor_init,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
