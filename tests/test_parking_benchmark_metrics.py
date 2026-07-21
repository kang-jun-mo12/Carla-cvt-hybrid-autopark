import csv
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from parking_benchmark_metrics import (  # noqa: E402
    EPISODE_FIELDS,
    classify_outcome,
    pose_errors,
    summarize_rows,
    write_episode_csv,
)


class ParkingBenchmarkMetricTests(unittest.TestCase):
    def test_pose_errors_are_projected_in_target_frame(self):
        errors = pose_errors(
            final_x=10.25,
            final_y=21.5,
            final_yaw_deg=92.0,
            target_x=10.0,
            target_y=20.0,
            target_yaw_deg=90.0,
        )
        self.assertAlmostEqual(errors["longitudinal_error_m"], 1.5, places=6)
        self.assertAlmostEqual(errors["lateral_error_m"], 0.25, places=6)
        self.assertAlmostEqual(errors["position_error_m"], (2.3125) ** 0.5, places=6)
        self.assertAlmostEqual(errors["orientation_error_deg"], 2.0, places=6)

    def test_paper_threshold_boundaries_are_inclusive(self):
        errors = {
            "lateral_error_m": 0.6,
            "longitudinal_error_m": 1.0,
            "orientation_error_deg": 10.0,
        }
        self.assertEqual(classify_outcome(errors), "target_success")
        errors["orientation_error_deg"] = 10.0001
        self.assertEqual(classify_outcome(errors), "target_failure")

    def test_collision_and_timeout_take_precedence(self):
        perfect = {
            "lateral_error_m": 0.0,
            "longitudinal_error_m": 0.0,
            "orientation_error_deg": 0.0,
        }
        self.assertEqual(
            classify_outcome(perfect, collision_count=1, timed_out=True),
            "collision",
        )
        self.assertEqual(classify_outcome(perfect, timed_out=True), "timeout")

    def test_non_target_success_uses_nearest_slot_errors(self):
        target_errors = {
            "lateral_error_m": 3.0,
            "longitudinal_error_m": 4.0,
            "orientation_error_deg": 90.0,
        }
        nearest_errors = {
            "lateral_error_m": 0.1,
            "longitudinal_error_m": 0.2,
            "orientation_error_deg": 1.0,
        }
        self.assertEqual(
            classify_outcome(
                target_errors,
                nearest_slot_is_target=False,
                nearest_slot_errors=nearest_errors,
            ),
            "non_target_success",
        )

    def test_summary_uses_only_target_successes_for_ape_aoe_apt(self):
        rows = [
            {
                "protocol": "test",
                "weather": "Same",
                "outcome": "target_success",
                "position_error_m": "0.2",
                "orientation_error_deg": "1.0",
                "duration_s": "20.0",
                "inference_time_s": "0.08",
            },
            {
                "protocol": "test",
                "weather": "Same",
                "outcome": "collision",
                "position_error_m": "9.0",
                "orientation_error_deg": "99.0",
                "duration_s": "5.0",
                "inference_time_s": "0.10",
            },
        ]
        summary = summarize_rows(rows)
        self.assertEqual(summary["episodes"], 2)
        self.assertAlmostEqual(summary["TSR_percent"], 50.0)
        self.assertAlmostEqual(summary["CR_percent"], 50.0)
        self.assertAlmostEqual(summary["APE_m"], 0.2)
        self.assertAlmostEqual(summary["AOE_deg"], 1.0)
        self.assertAlmostEqual(summary["APT_s"], 20.0)
        self.assertAlmostEqual(summary["AIT_s"], 0.09)

    def test_csv_schema_is_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark_episodes.csv"
            write_episode_csv(str(path), [{"episode_id": 1, "outcome": "timeout"}])
            with path.open(newline="") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
            self.assertEqual(tuple(reader.fieldnames), EPISODE_FIELDS)
            self.assertEqual(rows[0]["outcome"], "timeout")


if __name__ == "__main__":
    unittest.main()
