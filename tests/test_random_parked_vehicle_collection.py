import math
import random
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

try:
    import parking_data_collector as pdc  # noqa: E402
except ImportError:
    pdc = None


@unittest.skipIf(pdc is None, "CARLA collector dependencies are unavailable")
class RandomParkedVehicleCollectionTests(unittest.TestCase):
    def test_random_layout_respects_occupancy_and_changes_from_previous(self):
        slots = pdc.build_parking_slot_specs()
        first = pdc.select_random_parked_slots(slots, rng=random.Random(2026))
        first_signature = tuple(sorted(slot["slot_id"] for slot in first))
        second = pdc.select_random_parked_slots(
            slots,
            previous_signature=first_signature,
            rng=random.Random(2026),
        )
        second_signature = tuple(sorted(slot["slot_id"] for slot in second))

        expected_min = max(
            1,
            int(math.ceil(len(slots) * pdc.AUTO_PARKED_MIN_OCCUPANCY)),
        )
        expected_max = min(
            len(slots),
            max(
                expected_min,
                int(math.floor(len(slots) * pdc.AUTO_PARKED_MAX_OCCUPANCY)),
            ),
        )
        self.assertGreaterEqual(len(first), expected_min)
        self.assertLessEqual(len(first), expected_max)
        self.assertEqual(len(first_signature), len(set(first_signature)))
        self.assertNotEqual(first_signature, second_signature)

    def test_vehicle_pose_jitter_stays_inside_configured_bounds(self):
        slot = pdc.build_parking_slot_specs()[0]
        transform = pdc.randomized_parked_vehicle_transform(
            slot,
            rng=random.Random(99),
        )
        distance = math.hypot(
            float(transform.location.x) - float(slot["x"]),
            float(transform.location.y) - float(slot["y"]),
        )
        max_distance = math.hypot(
            pdc.AUTO_PARKED_LONGITUDINAL_JITTER_M,
            pdc.AUTO_PARKED_LATERAL_JITTER_M,
        )
        self.assertLessEqual(distance, max_distance + 1e-6)

        yaw_delta = (float(transform.rotation.yaw) - float(slot["yaw"])) % 360.0
        nearest_direction_delta = min(
            abs(yaw_delta),
            abs(yaw_delta - 180.0),
            abs(yaw_delta - 360.0),
        )
        self.assertLessEqual(
            nearest_direction_delta,
            pdc.AUTO_PARKED_YAW_JITTER_DEG + 1e-6,
        )


if __name__ == "__main__":
    unittest.main()
