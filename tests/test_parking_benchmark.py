import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from parking_benchmark import (  # noqa: E402
    ParkingEpisodeRecorder,
    classify_outcome,
    local_pose_to_world,
    parking_pose_errors,
    summarize_rows,
)


def transform(x=0.0, y=0.0, yaw_deg=0.0):
    return SimpleNamespace(
        location=SimpleNamespace(x=float(x), y=float(y)),
        rotation=SimpleNamespace(yaw=float(yaw_deg)),
    )


class ParkingBenchmarkTests(unittest.TestCase):
    def test_local_pose_is_rotated_into_world(self):
        pose = local_pose_to_world(
            {"x": 10.0, "y": 20.0, "yaw_deg": 90.0},
            2.0,
            1.0,
            -90.0,
        )
        self.assertAlmostEqual(pose["x"], 9.0, places=6)
        self.assertAlmostEqual(pose["y"], 22.0, places=6)
        self.assertAlmostEqual(pose["yaw_deg"], 0.0, places=6)

    def test_pose_errors_use_target_longitudinal_and_lateral_axes(self):
        errors = parking_pose_errors(
            {"x": 10.0, "y": 20.0, "yaw_deg": 90.0},
            {"x": 10.2, "y": 20.8, "yaw_deg": 93.0},
        )
        self.assertAlmostEqual(errors["lateral_error_m"], 0.2, places=6)
        self.assertAlmostEqual(errors["longitudinal_error_m"], 0.8, places=6)
        self.assertAlmostEqual(errors["orientation_error_deg"], 3.0, places=6)

    def test_collision_has_priority_over_geometric_success(self):
        errors = {
            "lateral_error_m": 0.1,
            "longitudinal_error_m": 0.1,
            "orientation_error_deg": 1.0,
        }
        success, outcome = classify_outcome(
            errors,
            completed=True,
            timed_out=False,
            collision_count=1,
        )
        self.assertFalse(success)
        self.assertEqual(outcome, "collision")

    def test_episode_recorder_writes_auditable_success_row(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parking_benchmark_episodes.csv"
            recorder = ParkingEpisodeRecorder(str(path))
            recorder.start(
                {
                    "id": "slot-7",
                    "center_xy": [2.0, 0.0],
                    "yaw_deg": 0.0,
                },
                transform(),
                start_wall_time=100.0,
                start_sim_time=10.0,
                start_frame=200,
                model="5:v2l-fullweather-stage3",
                weather="ClearNoon",
                inference_time_s=0.09,
            )
            recorder.update_from_plan(
                {
                    "target_slot": {
                        "id": "slot-7",
                        "center_xy": [2.0, 0.0],
                    },
                    "selected_slot_center_xy": [2.0, 0.0],
                    "goal_yaw_deg": 0.0,
                    "elapsed_s": 0.5,
                }
            )
            # A later HOPE decision is expressed in the current ego frame.
            # Its local x=0.5 target at world x=1.5 is still the same fixed
            # world x=2.0 target and must not be interpreted from BEV0.
            recorder.update_from_plan(
                {
                    "target_slot": {
                        "id": "slot-7",
                        "center_xy": [0.5, 0.0],
                    },
                    "selected_slot_center_xy": [0.5, 0.0],
                    "goal_yaw_deg": 0.0,
                    "elapsed_s": 0.2,
                },
                plan_origin_transform=transform(x=1.5),
            )
            self.assertAlmostEqual(
                recorder.active["target"]["x"], 2.0, places=6
            )
            row = recorder.finish(
                transform(x=2.1, y=0.2, yaw_deg=2.0),
                end_wall_time=120.0,
                end_sim_time=30.0,
                end_frame=600,
                completed=True,
                termination_reason="AUTO PARK COMPLETE",
            )
            recorder.close()

            self.assertEqual(row["outcome"], "target_success")
            self.assertEqual(row["success"], 1)
            self.assertAlmostEqual(float(row["duration_s"]), 20.0)
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))

        summary = summarize_rows(rows)
        self.assertEqual(summary["episodes_eligible"], 1)
        self.assertAlmostEqual(summary["tsr"], 1.0)
        self.assertAlmostEqual(summary["ape_m"], (0.1 ** 2 + 0.2 ** 2) ** 0.5, places=6)
        self.assertAlmostEqual(summary["ait_s"], 0.09, places=6)


if __name__ == "__main__":
    unittest.main()
