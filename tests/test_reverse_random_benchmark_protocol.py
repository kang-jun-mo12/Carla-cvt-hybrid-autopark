import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import parking_data_collector as pdc  # noqa: E402
from evaluate_caa_grid_cvt_parking_benchmark import (  # noqa: E402
    REVERSE_RANDOM_POSE_COUNT,
    footprint_boundary_clearance,
    reverse_random_transform,
    task_manifest,
)


def protocol_args(weather_set="core"):
    return SimpleNamespace(
        weather_set=weather_set,
        repeats=1,
        seed=42,
        start_pose_protocol="reverse-random-six",
        reverse_start_min_radius_m=4.70,
        reverse_start_max_radius_m=6.50,
        reverse_start_yaw_noise_deg=4.0,
        lane_offset_m=4.5,
        initial_start_direction=1,
    )


class ReverseRandomBenchmarkProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.slot = pdc.build_parking_slot_specs(pdc.LIDAR_CONFIG)[0]

    def test_reverse_transform_points_vehicle_rear_at_slot(self):
        transform = reverse_random_transform(
            self.slot,
            radius_m=5.5,
            bearing_offset_deg=24.0,
            yaw_noise_deg=0.0,
        )
        yaw = math.radians(float(transform.rotation.yaw))
        rear = np.asarray([-math.cos(yaw), -math.sin(yaw)])
        to_slot = np.asarray(
            [
                float(self.slot["x"]) - float(transform.location.x),
                float(self.slot["y"]) - float(transform.location.y),
            ]
        )
        to_slot /= np.linalg.norm(to_slot)
        self.assertGreater(float(np.dot(rear, to_slot)), 0.9999)

    def test_manifest_has_six_reproducible_reverse_starts(self):
        tasks = task_manifest(protocol_args(), [self.slot])
        self.assertEqual(len(tasks), REVERSE_RANDOM_POSE_COUNT)
        self.assertEqual(
            {int(task["initial_start_direction"]) for task in tasks},
            {-1},
        )
        repeated = task_manifest(protocol_args(), [self.slot])
        self.assertEqual(
            [task["initial_x"] for task in tasks],
            [task["initial_x"] for task in repeated],
        )

    def test_weather_variants_reuse_the_same_six_poses(self):
        tasks = task_manifest(protocol_args(weather_set="ood"), [self.slot])
        by_weather = {}
        for task in tasks:
            by_weather.setdefault(task["weather"], []).append(
                (
                    task["initial_x"],
                    task["initial_y"],
                    task["initial_yaw_deg"],
                )
            )
        self.assertEqual(by_weather["Same"], by_weather["Mild"])
        self.assertEqual(by_weather["Same"], by_weather["Large"])

    def test_boundary_clearance_uses_footprint_corners(self):
        lot = np.asarray(
            [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
            dtype=np.float32,
        )
        footprint = np.asarray(
            [[2.0, 3.0], [4.0, 3.0], [4.0, 5.0], [2.0, 5.0]],
            dtype=np.float32,
        )
        self.assertAlmostEqual(
            footprint_boundary_clearance(footprint, lot),
            2.0,
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
