#!/usr/bin/env python3
"""Load CVT + original HOPE in one worker and verify the IPC planning route."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
EXPECTED_HOPE_SHA256 = (
    "58b1b69c07f6d32bb5f8b252fe4fd537dedfe3d25f4e7a80b86276ab76eb2d83"
)


def _default_cvt_checkpoint() -> Path:
    relative = (
        Path("checkpoints")
        / "caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719"
        / "best.pt"
    )
    for candidate in (ROOT / relative, PARENT / relative):
        if candidate.is_file():
            return candidate
    return ROOT / relative


def _default_cvt_model4_checkpoint() -> Path:
    relative = (
        Path("checkpoints")
        / "caa_grid_cvt_parking_v2l_resnet_polygiou_newdata_ext4_ubuntu"
        / "best.pt"
    )
    for candidate in (ROOT / relative, PARENT / relative):
        if candidate.is_file():
            return candidate
    return ROOT / relative


def _default_hope_checkpoint() -> Path:
    return (
        ROOT
        / "third_party"
        / "HOPE"
        / "src"
        / "log"
        / "exp"
        / "hope_original_pygame_tesla_20m_fast_v2_seed42"
        / "SAC_best.pt"
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cvt-checkpoint", default=str(_default_cvt_checkpoint()))
    parser.add_argument(
        "--cvt-model4-checkpoint",
        default=str(_default_cvt_model4_checkpoint()),
    )
    parser.add_argument("--hope-checkpoint", default=str(_default_hope_checkpoint()))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    return parser.parse_args()


def main():
    args = parse_args()
    cvt_checkpoint = Path(args.cvt_checkpoint).resolve()
    cvt_model4_checkpoint = Path(args.cvt_model4_checkpoint).resolve()
    hope_checkpoint = Path(args.hope_checkpoint).resolve()
    if not cvt_checkpoint.is_file():
        raise FileNotFoundError(cvt_checkpoint)
    if not cvt_model4_checkpoint.is_file():
        raise FileNotFoundError(cvt_model4_checkpoint)
    if not hope_checkpoint.is_file():
        raise FileNotFoundError(hope_checkpoint)

    port = _free_port()
    authkey = "hope-cvt-smoke"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "caa_grid_cvt_parking_inference_worker.py"),
        "--checkpoint",
        str(cvt_checkpoint),
        "--checkpoint-model4",
        str(cvt_model4_checkpoint),
        "--checkpoint-model5",
        str(cvt_checkpoint),
        "--initial-model-id",
        "5",
        "--hope-checkpoint",
        str(hope_checkpoint),
        "--hope-stochastic-candidates",
        "0",
        "--device",
        str(args.device),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--authkey",
        authkey,
    ]
    process = subprocess.Popen(
        command,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    connection = None
    try:
        deadline = time.time() + float(args.timeout_s)
        last_error = None
        while time.time() < deadline and process.poll() is None:
            try:
                connection = Client(("127.0.0.1", port), authkey=authkey.encode("ascii"))
                break
            except Exception as exc:
                last_error = exc
                time.sleep(0.25)
        if connection is None:
            stdout, stderr = process.communicate(timeout=5.0)
            raise RuntimeError(
                "worker did not accept IPC: {}\nstdout:\n{}\nstderr:\n{}".format(
                    last_error, stdout, stderr
                )
            )

        connection.send({"cmd": "ping"})
        status = connection.recv()
        hope_status = status.get("hope_original") or {}
        if not status.get("ok") or not hope_status.get("available"):
            raise RuntimeError("worker HOPE status failed: {}".format(hope_status))
        if hope_status.get("checkpoint_sha256") != EXPECTED_HOPE_SHA256:
            raise RuntimeError("unexpected HOPE checkpoint hash: {}".format(hope_status))
        if status.get("model_id") != "5":
            raise RuntimeError("worker did not start with CVT Model 5: {}".format(status))

        blank_images = np.zeros((4, 300, 400, 3), dtype=np.uint8)
        cvt_results = []
        for frame in (1, 2):
            cvt_started = time.perf_counter()
            connection.send(
                {
                    "cmd": "predict",
                    "frame": frame,
                    "images_bgr": blank_images,
                    "make_visualization": False,
                }
            )
            cvt_result = connection.recv()
            cvt_result["roundtrip_ms"] = 1000.0 * (
                time.perf_counter() - cvt_started
            )
            if not cvt_result.get("ok"):
                raise RuntimeError("CVT smoke prediction failed: {}".format(cvt_result))
            cvt_results.append(cvt_result)

        switch_results = []
        for model_id, frame in (("4", 3), ("5", 4)):
            connection.send(
                {"cmd": "switch_cvt_model", "model_id": model_id}
            )
            switch_result = connection.recv()
            if not switch_result.get("ok") or switch_result.get("model_id") != model_id:
                raise RuntimeError(
                    "CVT Model {} switch failed: {}".format(
                        model_id, switch_result
                    )
                )
            connection.send(
                {
                    "cmd": "predict",
                    "frame": frame,
                    "images_bgr": blank_images,
                    "make_visualization": False,
                }
            )
            switched_prediction = connection.recv()
            if (
                not switched_prediction.get("ok")
                or switched_prediction.get("model_id") != model_id
            ):
                raise RuntimeError(
                    "CVT Model {} prediction failed after switch: {}".format(
                        model_id, switched_prediction
                    )
                )
            switch_results.append(
                {
                    "model_id": model_id,
                    "epoch": switch_result.get("epoch"),
                    "switch_latency_ms": switch_result.get(
                        "switch_latency_ms"
                    ),
                    "prediction_latency_ms": switched_prediction.get(
                        "latency_ms"
                    ),
                }
            )

        connection.send(
            {
                "cmd": "hope_original_plan",
                "safety_occupancy": np.zeros((200, 200), dtype=np.uint8),
                "start_rear_pose": [-3.0, 0.0, 0.0],
                "goal_rear_pose": [3.0, 0.0, 0.0],
                "vehicle_specs": {
                    "half_length": 4.7917795 / 2.0,
                    "half_width": 2.16345 / 2.0,
                    "wheel_base": 3.004647,
                },
                "bev_config": {
                    "x_min": -10.0,
                    "x_max": 10.0,
                    "y_min": -10.0,
                    "y_max": 10.0,
                    "output_h": 200,
                    "output_w": 200,
                },
                "stochastic_candidates": 0,
            }
        )
        plan = connection.recv()
        if not plan.get("ok") or not plan.get("success") or len(plan.get("states") or []) < 2:
            raise RuntimeError("worker HOPE plan failed: {}".format(plan))
        live_base = {
            "cmd": "hope_original_decide",
            "safety_occupancy": np.zeros((200, 200), dtype=np.uint8),
            "start_rear_pose": [-3.0, 0.0, 0.0],
            "goal_rear_pose": [3.0, 0.0, 0.0],
            "vehicle_specs": {
                "half_length": 4.7917795 / 2.0,
                "half_width": 2.16345 / 2.0,
                "wheel_base": 3.004647,
            },
            "bev_config": {
                "x_min": -10.0,
                "x_max": 10.0,
                "y_min": -10.0,
                "y_max": 10.0,
                "output_h": 200,
                "output_w": 200,
            },
            "deterministic": True,
            "render_start_rear_pose": [-4.0, 0.5, 0.1],
            "trajectory_history": [
                [-4.0, 0.5, 0.1],
                [-3.5, 0.2, 0.05],
                [-3.0, 0.0, 0.0],
            ],
        }
        first_live = dict(live_base)
        first_live.update(
            {"decision_index": 0, "allow_rs": False}
        )
        connection.send(first_live)
        first_live_result = connection.recv()
        if (
            not first_live_result.get("ok")
            or first_live_result.get("mode") != "policy"
            or len(first_live_result.get("states") or []) < 2
            or (first_live_result.get("metadata") or {}).get(
                "render_history_count"
            ) != 3
            or (first_live_result.get("metadata") or {}).get(
                "initial_arrived"
            ) is not False
        ):
            raise RuntimeError(
                "worker first live decision failed: {}".format(first_live_result)
            )
        second_live = dict(live_base)
        second_live.update(
            {"decision_index": 1, "allow_rs": True}
        )
        connection.send(second_live)
        second_live_result = connection.recv()
        if (
            not second_live_result.get("ok")
            or second_live_result.get("mode") != "rs"
            or not second_live_result.get("arrived")
            or (second_live_result.get("metadata") or {}).get(
                "initial_arrived"
            ) is not False
        ):
            raise RuntimeError(
                "worker RS live decision failed: {}".format(second_live_result)
            )
        connection.send({"cmd": "shutdown"})
        shutdown = connection.recv()
        if not shutdown.get("ok"):
            raise RuntimeError("worker shutdown failed: {}".format(shutdown))
        connection.close()
        connection = None
        stdout, stderr = process.communicate(timeout=30.0)
        print(
            json.dumps(
                {
                    "ok": True,
                    "cvt_epoch": status.get("epoch"),
                    "cvt_device": status.get("device"),
                    "hope_checkpoint_sha256": hope_status.get("checkpoint_sha256"),
                    "hope_states": len(plan["states"]),
                    "hope_worker_latency_ms": plan.get("worker_latency_ms"),
                    "hope_metadata": plan.get("metadata"),
                    "warm_cvt_model_latency_ms": cvt_results[-1].get(
                        "latency_ms"
                    ),
                    "warm_cvt_roundtrip_ms": cvt_results[-1].get(
                        "roundtrip_ms"
                    ),
                    "cvt_model_switches": switch_results,
                    "live_first_mode": first_live_result.get("mode"),
                    "live_first_latency_ms": first_live_result.get(
                        "worker_latency_ms"
                    ),
                    "live_second_mode": second_live_result.get("mode"),
                    "live_second_latency_ms": second_live_result.get(
                        "worker_latency_ms"
                    ),
                    "worker_stdout": stdout.strip().splitlines(),
                    "worker_stderr": stderr.strip().splitlines(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    finally:
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    raise SystemExit(main())
