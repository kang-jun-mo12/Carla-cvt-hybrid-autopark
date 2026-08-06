#!/usr/bin/env python3

import os
import sys
import unittest

import numpy as np
import torch


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from la3t_neural_sampler import (  # noqa: E402
    LA3TNeuralSampler,
    rasterize_waypoints,
    sampler_loss,
    trajectory_waypoints_in_current_ego,
    unpack_epoch34_bev,
)


class LA3TNeuralSamplerTests(unittest.TestCase):
    def test_unpack_epoch34_bev_preserves_all_eight_channels(self):
        bev = np.zeros((8, 200, 200), dtype=np.uint8)
        bev[2, 10, 17] = 1
        bev[7, 190, 181] = 1
        packed = np.packbits(bev, axis=-1, bitorder="big")
        unpacked = unpack_epoch34_bev(packed)
        self.assertEqual(unpacked.shape, (8, 200, 200))
        self.assertEqual(float(unpacked[2, 10, 17]), 1.0)
        self.assertEqual(float(unpacked[7, 190, 181]), 1.0)

    def test_world_trajectory_is_converted_to_current_rear_axle_states(self):
        xy = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        yaw = np.zeros(3)
        reverse = np.asarray([False, False, True])
        points, valid, length = trajectory_waypoints_in_current_ego(
            xy,
            yaw,
            reverse,
            current_index=0,
            waypoint_count=3,
            rear_axle_x_m=-1.0,
        )
        np.testing.assert_allclose(points[:, 0], [-1.0, 0.0, 1.0], atol=1e-5)
        np.testing.assert_allclose(points[:, 1], 0.0, atol=1e-5)
        np.testing.assert_allclose(points[:, 2], 0.0, atol=1e-5)
        np.testing.assert_allclose(points[:, 3], 1.0, atol=1e-5)
        self.assertEqual(points[-1, 4], -1.0)
        self.assertTrue(np.all(valid))
        self.assertAlmostEqual(length, 2.0)

    def test_raster_labels_include_yaw_and_direction(self):
        points = np.asarray(
            [[0.0, 0.0, 0.0, 1.0, 1.0], [1.0, 0.4, 1.0, 0.0, -1.0]],
            dtype=np.float32,
        )
        labels = rasterize_waypoints(points, np.ones(2, dtype=np.uint8))
        self.assertEqual(labels["heatmap"].shape, (50, 50))
        self.assertEqual(int(labels["class_mask"].sum()), 2)
        directions = labels["direction_target"][labels["class_mask"].astype(bool)]
        self.assertEqual(set(directions.tolist()), {0, 1})
        self.assertGreater(float(labels["heatmap"].max()), 0.99)

    def test_model_and_loss_contract(self):
        model = LA3TNeuralSampler(base_channels=8)
        bev = torch.zeros((2, 8, 200, 200), dtype=torch.float32)
        output = model(bev)
        self.assertEqual(tuple(output["path_logits"].shape), (2, 1, 50, 50))
        self.assertEqual(tuple(output["yaw_logits"].shape), (2, 36, 50, 50))
        self.assertEqual(tuple(output["direction_logits"].shape), (2, 2, 50, 50))
        self.assertEqual(tuple(output["confidence_logit"].shape), (2,))
        batch = {
            "heatmap": torch.zeros((2, 50, 50), dtype=torch.float32),
            "class_mask": torch.zeros((2, 50, 50), dtype=torch.uint8),
            "yaw_target": torch.zeros((2, 50, 50), dtype=torch.int64),
            "direction_target": torch.zeros((2, 50, 50), dtype=torch.int64),
        }
        batch["heatmap"][:, 25, 25] = 1.0
        batch["class_mask"][:, 25, 25] = 1
        loss, metrics = sampler_loss(output, batch)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertIn("dice", metrics)


if __name__ == "__main__":
    unittest.main()
