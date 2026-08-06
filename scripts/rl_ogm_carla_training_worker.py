#!/usr/bin/env python3
"""PyTorch 3.11 server for direct CARLA RL-OGM fine tuning."""

import argparse
import traceback
from multiprocessing.connection import Listener

from rl_ogm.config import EnvConfig, SACConfig
from rl_ogm.remote_training import RemoteSACTrainingSession


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=47674)
    parser.add_argument("--authkey", default="rl-ogm-train")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="checkpoints/rl_ogm_carla")
    parser.add_argument("--resume", default="")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--replay-capacity", type=int, default=120000)
    parser.add_argument("--warmup-steps", type=int, default=10000)
    parser.add_argument("--update-every", type=int, default=2)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--policy-delay", type=int, default=2)
    parser.add_argument("--checkpoint-every", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
        default="default",
    )
    return parser.parse_args()


def serve(args):
    sac = SACConfig(
        batch_size=args.batch_size,
        replay_capacity=args.replay_capacity,
        warmup_steps=args.warmup_steps,
        update_every=args.update_every,
        updates_per_step=args.updates_per_step,
        policy_delay=args.policy_delay,
        compile_model=not args.no_compile,
        compile_mode=args.compile_mode,
    )
    session = RemoteSACTrainingSession(
        args.output_dir,
        sac_config=sac,
        env_config=EnvConfig(),
        device=args.device,
        resume=args.resume,
        checkpoint_every=args.checkpoint_every,
        seed=args.seed,
    )
    listener = Listener((args.host, args.port), authkey=args.authkey.encode("utf-8"))
    print("[rl-ogm-train] listening on {}:{}".format(args.host, args.port), flush=True)
    running = True
    try:
        while running:
            connection = listener.accept()
            try:
                while True:
                    try:
                        message = connection.recv()
                    except EOFError:
                        break
                    try:
                        command = message.get("cmd")
                        if command == "ping":
                            connection.send(session.status())
                        elif command == "rl_ogm_train_reset":
                            connection.send(session.reset(message))
                        elif command == "rl_ogm_train_transition":
                            connection.send(session.transition(message))
                        elif command == "save":
                            connection.send({"ok": True, "path": session.save(message.get("name", "latest.pt"))})
                        elif command == "close":
                            connection.send({"ok": True})
                            break
                        elif command == "shutdown":
                            session.save("latest.pt")
                            connection.send({"ok": True})
                            running = False
                            break
                        else:
                            connection.send({"ok": False, "error": "unknown cmd {}".format(command)})
                    except Exception as exc:
                        connection.send({"ok": False, "error": str(exc), "traceback": traceback.format_exc()})
            finally:
                connection.close()
    finally:
        listener.close()


def main():
    serve(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
