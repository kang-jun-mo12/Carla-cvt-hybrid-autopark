import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

try:
    import parking_data_collector as pdc  # noqa: E402
except ImportError:
    pdc = None


@unittest.skipIf(pdc is None, "CARLA collector dependencies are unavailable")
class CvtCameraStorageTests(unittest.TestCase):
    def test_png_round_trip_preserves_standard_rgb_colors(self):
        legacy_rgb = np.asarray(
            [[[255, 0, 0], [0, 255, 0], [0, 0, 255]]],
            dtype=np.uint8,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "camera.png")
            pdc.write_legacy_camera_image(
                path,
                legacy_rgb,
                [cv2.IMWRITE_PNG_COMPRESSION, 1],
            )
            decoded_bgr = cv2.imread(path, cv2.IMREAD_COLOR)

        self.assertIsNotNone(decoded_bgr)
        np.testing.assert_array_equal(decoded_bgr, legacy_rgb[:, :, ::-1])
        decoded_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(decoded_rgb, legacy_rgb)


if __name__ == "__main__":
    unittest.main()
