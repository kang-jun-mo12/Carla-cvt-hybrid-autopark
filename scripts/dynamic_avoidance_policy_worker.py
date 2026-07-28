#!/usr/bin/env python
"""PyTorch policy server for the Python 3.7 CARLA inference process."""

from __future__ import print_function

import argparse
import json
import os
import traceback
from multiprocessing.connection import Listener

import numpy as np
import torch

from dynamic_avoidance_sac import SACAgent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=47675)
    parser.add_argument("--authkey", default="caa-grid-cvt-dynamic")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def load_actor(path, device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        # torch's Windows C++ file opener cannot handle every non-ASCII path;
        # a Python binary stream keeps Korean workspace paths reliable.
        with open(path, "rb") as handle:
            actor = torch.jit.load(handle, map_location=device).eval()
        metadata = {"format": "torchscript"}
        metadata_path = os.path.join(os.path.dirname(path), "metadata.json")
        if os.path.isfile(metadata_path):
            with open(metadata_path, "r") as handle:
                metadata.update(json.load(handle))
            metadata["format"] = "torchscript"
    except Exception:
        agent, metadata = SACAgent.load(path, device=device)
        actor = agent.actor.eval()
        metadata = dict(metadata or {})
        metadata["format"] = "sac-checkpoint"
    return actor, torch.device(device), metadata


def main():
    args = parse_args()
    checkpoint = os.path.abspath(args.checkpoint)
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(checkpoint)
    actor, device, metadata = load_actor(checkpoint, args.device)
    listener = Listener(
        (args.host, int(args.port)),
        authkey=args.authkey.encode("utf-8"),
    )
    print(
        "[dynamic-policy-worker] listening {}:{} checkpoint={} device={}".format(
            args.host, args.port, checkpoint, device
        ),
        flush=True,
    )
    running = True
    while running:
        connection = listener.accept()
        try:
            while True:
                request = connection.recv()
                command = str(request.get("cmd", ""))
                if command == "ping":
                    connection.send(
                        {
                            "ok": True,
                            "checkpoint": checkpoint,
                            "device": str(device),
                            "metadata": metadata,
                        }
                    )
                elif command == "predict":
                    observation = np.asarray(
                        request.get("observation"), dtype=np.float32
                    ).reshape(1, -1)
                    with torch.no_grad():
                        tensor = torch.as_tensor(observation, device=device)
                        action = actor(tensor).detach().cpu().numpy()[0]
                    connection.send(
                        {
                            "ok": True,
                            # A plain list is intentionally used here. NumPy
                            # 2.x pickles cannot always be read by CARLA's
                            # Python 3.7 / NumPy 1.21 process.
                            "action": [
                                float(value)
                                for value in action.astype(np.float32)
                            ],
                        }
                    )
                elif command == "close":
                    connection.send({"ok": True})
                    running = False
                    break
                else:
                    connection.send(
                        {"ok": False, "error": "unknown command {}".format(command)}
                    )
        except EOFError:
            pass
        except Exception as exc:
            print(
                "[dynamic-policy-worker-error] {}\n{}".format(
                    exc,
                    traceback.format_exc(),
                ),
                flush=True,
            )
            try:
                connection.send(
                    {
                        "ok": False,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
            except Exception:
                pass
        finally:
            connection.close()
    listener.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
