"""Build and verify the single-file review bundle for the active HOPE run.

The generated Markdown deliberately contains source and text manifests only.
Large runtime artifacts (model weights, replay checkpoints, TensorBoard events,
logs, and rendered samples) remain outside the bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[1]
OUTPUT = REPOSITORY / "docs" / "HOPE_CARLA_COMPLETE_SOURCE_REVIEW.md"

# This is the exact implementation surface used by
# hope_original_pygame_tesla_20m_fast_v2_seed42. Town05-HOPE is intentionally
# absent because it is not part of the active training pipeline.
FILES = (
    "train_hope_original_tesla.ps1",
    "start_hope_original_tesla_training.cmd",
    "open_hope_original_tesla_monitor.cmd",
    "start_hope_cvt_inference.ps1",
    "start_hope_cvt_inference.cmd",
    "start_model5.ps1",
    "run_caa_grid_cvt_parking_inference.ps1",
    "requirements-worker.txt",
    "docs/HOPE_ORIGINAL_CARLA_CVT_INTEGRATION_KR.md",
    "docs/LI_ITERATIVE_OCP_IMPLEMENTATION_KR.md",
    "scripts/monitor_hope_original_tesla.ps1",
    "scripts/monitor_hope_final_evaluation.ps1",
    "scripts/pretrain_hope_original_tesla_bev.py",
    "scripts/benchmark_hope_renderers.py",
    "scripts/check_hope_action_mask_equivalence.py",
    "scripts/check_hope_kinematics_equivalence.py",
    "scripts/check_hope_replay_equivalence.py",
    "scripts/visualize_hope_scenario_difficulty.py",
    "scripts/build_hope_original_tesla_review_bundle.py",
    "scripts/hope_original/__init__.py",
    "scripts/hope_original/worker_api.py",
    "scripts/hope_original/live_adapter.py",
    "scripts/hope_original/live_session.py",
    "scripts/li_iterative_planner.py",
    "scripts/li_iterative_live_adapter.py",
    "scripts/smoke_test_hope_cvt_worker.py",
    "scripts/caa_grid_cvt_parking_inference_worker.py",
    "scripts/run_caa_grid_cvt_parking_inference.py",
    "scripts/advanced_parking_planners.py",
    "scripts/live_cvt_hybrid_astar.py",
    "scripts/hybrid_astar_8ch_bev.py",
    "scripts/carla_hybrid_path_follower.py",
    "scripts/rl_ogm/collision.py",
    "tests/test_hope_original_carla_adapter.py",
    "scripts/hope_town05/build_review_bundle.py",
    "third_party/HOPE/requirements.txt",
    "third_party/HOPE/src/configs.py",
    "third_party/HOPE/src/env/__init__.py",
    "third_party/HOPE/src/env/map_base.py",
    "third_party/HOPE/src/env/map_level.py",
    "third_party/HOPE/src/env/vehicle.py",
    "third_party/HOPE/src/env/lidar_simulator.py",
    "third_party/HOPE/src/env/observation_processor.py",
    "third_party/HOPE/src/env/parking_map_normal.py",
    "third_party/HOPE/src/env/parking_map_dlp.py",
    "third_party/HOPE/src/env/reeds_shepp.py",
    "third_party/HOPE/src/env/car_parking_base.py",
    "third_party/HOPE/src/env/env_wrapper.py",
    "third_party/HOPE/src/evaluation/eval_utils.py",
    "third_party/HOPE/src/model/__init__.py",
    "third_party/HOPE/src/model/attention.py",
    "third_party/HOPE/src/model/network.py",
    "third_party/HOPE/src/model/action_mask.py",
    "third_party/HOPE/src/model/agent_base.py",
    "third_party/HOPE/src/model/replay_memory.py",
    "third_party/HOPE/src/model/state_norm.py",
    "third_party/HOPE/src/model/agent/parking_agent.py",
    "third_party/HOPE/src/model/agent/sac_agent.py",
    "third_party/HOPE/src/train/train_HOPE_sac.py",
)


def language(path: Path) -> str:
    return {
        ".py": "python",
        ".ps1": "powershell",
        ".cmd": "batch",
        ".md": "markdown",
        ".txt": "text",
        ".json": "json",
    }.get(path.suffix.lower(), "text")


def _read_inputs() -> list[tuple[str, Path, bytes]]:
    missing = [relative for relative in FILES if not (REPOSITORY / relative).is_file()]
    if missing:
        raise FileNotFoundError(
            "active HOPE review-bundle inputs are missing: {}".format(missing)
        )
    return [
        (relative, REPOSITORY / relative, (REPOSITORY / relative).read_bytes())
        for relative in FILES
    ]


def render() -> str:
    inputs = _read_inputs()
    sections = [
        "# Active HOPE Original Pygame + Tesla complete source review bundle\n\n",
        "이 문서는 현재 학습 중인 `hope_original_pygame_tesla_20m_fast_v2_seed42` "
        "파이프라인의 단일 검토 문서입니다. 이전 `scripts/hope_town05` 구현 묶음을 "
        "대체하며, 아래에 적힌 원본 파일이 항상 최종 권위입니다. 수정 후 "
        "`python scripts/build_hope_original_tesla_review_bundle.py`를 다시 실행하십시오.\n\n",
        "## Exact active pipeline\n\n",
        "- Simulator: vendored original HOPE Tactics2D/Pygame procedural simulator. "
        "CARLA and Town05 do not run during this training.\n",
        "- Scenarios: procedural `Normal`, `Complex`, and `Extrem`; "
        "`HOPE_INCLUDE_DLP=0`, so the DLP episode bank is not sampled.\n",
        "- Vehicle: CARLA `vehicle.tesla.model3` geometry converted to HOPE's rear-axle "
        "frame: length 4.7917795 m, width 2.1634500 m, wheelbase 3.0046470 m, "
        "equivalent bicycle max steer 0.980993 rad.\n",
        "- Observation: ego-centred 20 m x 20 m Pygame semantic RGB BEV rendered at "
        "200 x 200 and resized to 3 x 64 x 64, LiDAR-120, Target-5, and ActionMask-42.\n",
        "- Target-5 order: raw distance, cosine/sine of ego-frame target bearing, "
        "and cosine/sine of relative goal yaw. Saved StateNorm statistics normalize it.\n",
        "- Policy: public-HOPE multimodal attention SAC with independent Q1/Q2 and "
        "target Q1/Q2 networks. The semantic image encoder is pretrained and frozen.\n",
        "- Hybrid execution: while no suffix is active SAC acts; inside 10 m the "
        "environment checks collision-free Reeds-Shepp paths every decision. An accepted "
        "suffix is stored and executed until HOPE's 95%-overlap arrival gate is reached. "
        "CARLA brakes immediately on entering that accepted pose instead of driving the "
        "remaining geometric suffix samples.\n",
        "- Success: `Status.ARRIVED`, implemented as vehicle-box intersection divided "
        "by target-box area greater than 0.95. The reported training success is therefore "
        "the complete stochastic SAC + RS hybrid result, not pure SAC.\n",
        "- Training: 100,000 episodes, replay capacity 10,240, batch 32, one SAC update "
        "per 10 environment transitions after replay fill. Scenario sampling targets are "
        "Normal 95%, Complex 95%, Extrem 90%.\n",
        "- Runtime accelerations: direct ego-local renderer and closed-form kinematics. "
        "Both have dedicated equivalence checks included below.\n",
        "- Resume: paired model/runtime checkpoints restore replay, curriculum history, "
        "episode/step counts, cumulative successes, and Python/NumPy/Torch RNG state. "
        "A weights-only resume uses replay refill, critic stabilization, and actor-LR ramp.\n\n",
        "## Entrypoint chain\n\n",
        "```text\n",
        "start_hope_original_tesla_training.cmd\n",
        "  -> train_hope_original_tesla.ps1\n",
        "     -> scripts/pretrain_hope_original_tesla_bev.py\n",
        "     -> third_party/HOPE/src/train/train_HOPE_sac.py\n",
        "        -> CarParking + CarParkingWrapper\n",
        "        -> ParkingAgent(SACAgent, RsPlanner)\n",
        "```\n\n",
        "## Deliberate exclusions\n\n",
        "Model/autoencoder weights (`*.pt`), replay/runtime checkpoints, TensorBoard "
        "events, live logs/status files, generated plots, and scenario images are excluded "
        "because they are binary or changing runtime artifacts. `parking_map_dlp.py` is "
        "included only because `CarParking` imports the class; DLP sampling is disabled by "
        "the active launcher.\n\n",
        "## Verification\n\n",
        "Run from the repository root with the training environment:\n\n",
        "```powershell\n",
        "..\\.venv-train311\\Scripts\\python.exe scripts\\check_hope_action_mask_equivalence.py\n",
        "..\\.venv-train311\\Scripts\\python.exe scripts\\check_hope_kinematics_equivalence.py\n",
        "..\\.venv-train311\\Scripts\\python.exe scripts\\check_hope_replay_equivalence.py\n",
        "..\\.venv-train311\\Scripts\\python.exe scripts\\benchmark_hope_renderers.py --steps 600 --comparison-frames 180\n",
        "..\\.venv-train311\\Scripts\\python.exe scripts\\build_hope_original_tesla_review_bundle.py --check\n",
        "```\n\n",
        "## SHA-256 manifest\n\n",
    ]

    contents: list[str] = []
    for relative, path, raw in inputs:
        digest = hashlib.sha256(raw).hexdigest()
        sections.append("- `{}` — `{}`\n".format(relative, digest))
        source = raw.decode("utf-8-sig")
        contents.extend(
            (
                "\n## `{}`\n\n".format(relative),
                "```{}\n".format(language(path)),
                source,
                "" if source.endswith("\n") else "\n",
                "```\n",
            )
        )

    sections.append("\n# Complete source\n")
    sections.extend(contents)
    return "".join(sections)


def build() -> Path:
    rendered = render().encode("utf-8")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    temporary.write_bytes(rendered)
    os.replace(temporary, OUTPUT)
    return OUTPUT


def check() -> Path:
    if not OUTPUT.is_file():
        raise FileNotFoundError("review bundle has not been generated: {}".format(OUTPUT))
    expected = render().encode("utf-8")
    actual = OUTPUT.read_bytes()
    if actual != expected:
        raise RuntimeError(
            "review bundle is stale; run: python "
            "scripts/build_hope_original_tesla_review_bundle.py"
        )
    return OUTPUT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify that the existing bundle exactly matches all current sources",
    )
    args = parser.parse_args()
    path = check() if args.check else build()
    print("current review bundle verified:" if args.check else "wrote current review bundle:", path)


if __name__ == "__main__":
    main()
