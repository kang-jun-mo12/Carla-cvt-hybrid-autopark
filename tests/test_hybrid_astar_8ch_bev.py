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

import reeds_shepp_path as rs  # noqa: E402
from hybrid_astar_8ch_bev import (  # noqa: E402
    BEV_SIZE,
    CollisionChecker,
    HybridAStarPlanner,
    PlannerConfig,
    SearchNode,
    VehicleConfig,
    build_trajectory_records,
    directed_slot_yaw,
    euclidean_distance_transform,
    point_in_polygon,
    path_quality_metrics,
    rectangle_polygon,
)
from hybrid_astar_bev_planner import vehicle_specs_from_actor  # noqa: E402


class ReedsSheppTests(unittest.TestCase):
    def test_all_returned_candidates_reach_exact_goal(self):
        curvature = math.tan(math.radians(35.0)) / 2.85
        goals = (
            (3.0, 2.0, 1.0),
            (-3.0, -4.0, math.pi / 2.0),
            (0.0, 5.0, -1.2),
            (8.0, 0.0, 3.0),
            (-5.0, 3.0, -2.2),
        )
        for goal in goals:
            paths = rs.generate_paths((0.0, 0.0, 0.0), goal, curvature)
            self.assertTrue(paths)
            for path in paths:
                rs.sample_path(path, (0.0, 0.0, 0.0), curvature, step_size=0.1)
                self.assertLess(math.hypot(path.x[-1] - goal[0], path.y[-1] - goal[1]), 1e-5)
                self.assertLess(abs(rs.wrap_pi(path.yaw[-1] - goal[2])), 1e-5)
                self.assertEqual(len(path.x), len(path.directions))


class RasterGeometryTests(unittest.TestCase):
    def test_live_planner_uses_documented_model3_wheel_geometry(self):
        actor = SimpleNamespace(
            type_id="vehicle.tesla.model3",
            bounding_box=SimpleNamespace(
                extent=SimpleNamespace(x=2.395889759, y=1.081725001),
                location=SimpleNamespace(x=0.029219968, y=0.000005),
            ),
            get_physics_control=lambda: SimpleNamespace(wheels=[]),
        )
        specs = vehicle_specs_from_actor(actor)
        self.assertAlmostEqual(specs["wheel_base"], 3.004647, places=6)
        self.assertAlmostEqual(specs["rear_axle_x"], -1.386417, places=6)
        self.assertAlmostEqual(specs["track_width"], 1.666828, places=6)
        self.assertAlmostEqual(specs["front_wheel_max_steer_deg"], 70.0, places=6)
        self.assertIn("tesla_model3_runtime_spec", specs["spec_source"])

    def test_carla_model3_runtime_spec_is_reflected(self):
        vehicle = VehicleConfig()
        self.assertEqual(vehicle.blueprint, "vehicle.tesla.model3")
        self.assertAlmostEqual(vehicle.length, 4.7917795, places=6)
        self.assertAlmostEqual(vehicle.width, 2.16345, places=6)
        self.assertAlmostEqual(vehicle.wheel_base, 3.004647, places=6)
        self.assertAlmostEqual(vehicle.rear_axle_to_center, 1.41563697, places=6)
        self.assertAlmostEqual(vehicle.front_track, 1.666828, places=6)
        self.assertAlmostEqual(vehicle.front_wheel_max_steer_deg, 70.0, places=6)
        self.assertAlmostEqual(vehicle.steering_scale_at_speed(0.0), 1.0, places=6)
        self.assertAlmostEqual(vehicle.steering_scale_at_speed(20.0), 0.9, places=6)
        self.assertAlmostEqual(vehicle.steering_scale_at_speed(60.0), 0.8, places=6)
        inner, outer = vehicle.ackermann_wheel_angles(vehicle.max_steer)
        self.assertAlmostEqual(math.degrees(inner), 68.6, places=5)
        self.assertLess(abs(outer), abs(inner))
        self.assertAlmostEqual(vehicle.max_speed_for_bicycle_steer_kmh(vehicle.max_steer, 1), 4.0, places=5)
        self.assertLessEqual(abs(vehicle.required_carla_steer_command(vehicle.max_steer, 4.0)), 1.0 + 1e-8)
        rear = vehicle.center_to_rear(vehicle.bbox_center_x, vehicle.bbox_center_y, 0.0)
        self.assertAlmostEqual(rear[0], -1.386417, places=6)
        self.assertAlmostEqual(rear[1], 0.000002, places=6)
        center = vehicle.rear_to_center(*rear)
        self.assertAlmostEqual(center[0], vehicle.bbox_center_x, places=8)
        self.assertAlmostEqual(center[1], vehicle.bbox_center_y, places=8)

    def test_distance_transform_single_pixel(self):
        obstacle = np.zeros((BEV_SIZE, BEV_SIZE), dtype=bool)
        obstacle[100, 100] = True
        distance = euclidean_distance_transform(obstacle, 0.1)
        self.assertAlmostEqual(float(distance[100, 100]), 0.0, places=6)
        self.assertAlmostEqual(float(distance[100, 110]), 1.0, places=5)
        self.assertAlmostEqual(float(distance[90, 100]), 1.0, places=5)

    def test_single_occupied_cell_inside_vehicle_is_detected(self):
        obstacle = np.zeros((BEV_SIZE, BEV_SIZE), dtype=bool)
        obstacle[99, 100] = True
        vehicle = VehicleConfig()
        checker = CollisionChecker(obstacle, vehicle)
        rear = vehicle.center_to_rear(0.0, 0.0, 0.0)
        self.assertFalse(checker.pose_ok(rear)[0])
        self.assertTrue(checker.pose_ok((rear[0] + 6.0, rear[1], rear[2]))[0])

    def test_directed_slot_axis_resolves_pi_ambiguity(self):
        polygon = rectangle_polygon((-3.0, -4.0), math.pi / 2.0, 5.0, 2.55)
        yaw_a = directed_slot_yaw(polygon, math.radians(80.0))
        yaw_b = directed_slot_yaw(polygon, math.radians(-100.0))
        self.assertLess(abs(rs.wrap_pi(yaw_a - math.pi / 2.0)), 1e-6)
        self.assertLess(abs(rs.wrap_pi(yaw_b + math.pi / 2.0)), 1e-6)
        for corner in rectangle_polygon((-3.0, -4.0), yaw_a, 4.79, 2.16):
            self.assertTrue(point_in_polygon(corner, polygon, tolerance=1e-6))


class HybridAStarTests(unittest.TestCase):
    def test_motion_primitives_ramp_only_to_adjacent_steering_bins(self):
        obstacle = np.zeros((BEV_SIZE, BEV_SIZE), dtype=bool)
        vehicle = VehicleConfig()
        planner = HybridAStarPlanner(vehicle, PlannerConfig(), obstacle)
        center = len(planner.steers) // 2
        start = vehicle.center_to_rear(vehicle.bbox_center_x, 0.0, 0.0)
        node = SearchNode(
            x=start[0],
            y=start[1],
            yaw=start[2],
            direction=1,
            steer=0.0,
            steer_index=center,
            cost=0.0,
            parent=None,
            segment=np.asarray([[start[0], start[1], start[2], 1.0, 0.0]], dtype=np.float64),
        )

        same_gear = planner._successor_steer_indices(node, 1)
        switched_gear = planner._successor_steer_indices(node, -1)
        self.assertEqual(same_gear, [center, center - 1, center + 1])
        self.assertEqual(switched_gear, [center, center - 1, center + 1])

        target_index = center + 1
        child = planner._simulate(node, 1, float(planner.steers[target_index]), target_index)
        self.assertIsNotNone(child)
        self.assertGreater(len(child.segment), 2)
        self.assertGreater(child.segment[0, 4], 0.0)
        self.assertLess(child.segment[0, 4], child.segment[-1, 4])
        self.assertTrue(np.all(np.diff(child.segment[:, 4]) >= -1e-12))
        self.assertAlmostEqual(child.segment[-1, 4], planner.steers[target_index], places=10)

    def test_empty_perpendicular_parking_reaches_exact_pose(self):
        obstacle = np.zeros((BEV_SIZE, BEV_SIZE), dtype=bool)
        vehicle = VehicleConfig()
        config = PlannerConfig(max_time_s=2.0, max_expansions=5000)
        planner = HybridAStarPlanner(vehicle, config, obstacle)
        start = vehicle.center_to_rear(vehicle.bbox_center_x, 0.0, 0.0)
        goal = vehicle.center_to_rear(-3.5, -4.0, math.pi / 2.0)
        result = planner.plan_with_terminal_dock(start, goal, start_direction=1)
        self.assertTrue(result.success, result.message)
        self.assertGreater(len(result.states), 2)
        end = result.states[-1]
        self.assertLess(math.hypot(end[0] - goal[0], end[1] - goal[1]), 1e-5)
        self.assertLess(abs(rs.wrap_pi(end[2] - goal[2])), 1e-5)
        self.assertEqual(result.terminal_dock["mode"], "aligned_zero_steer_reverse")
        terminal_start = result.terminal_dock["terminal_start_index"]
        terminal = result.states[terminal_start + 1 :]
        terminal_length = np.hypot(
            np.diff(result.states[terminal_start:, 0]),
            np.diff(result.states[terminal_start:, 1]),
        ).sum()
        self.assertGreaterEqual(terminal_length, config.terminal_dock_min_length_m)
        self.assertTrue(np.all(terminal[:, 3] < 0.0))
        self.assertLessEqual(float(np.abs(terminal[:, 4]).max()), 1e-12)
        self.assertLessEqual(float(np.abs(terminal[:, 2] - goal[2]).max()), 1e-12)
        self.assertTrue(planner.collision.check_poses(result.states[:, 0], result.states[:, 1], result.states[:, 2])[0])
        records = build_trajectory_records(result.states, vehicle)
        self.assertTrue(records)
        self.assertLessEqual(max(abs(item["required_carla_steer_command"]) for item in records), 1.0 + 1e-6)
        self.assertLessEqual(max(abs(item["speed_kmh"]) for item in records), vehicle.forward_speed_limit_kmh + 1e-6)
        quality = path_quality_metrics(result.states, vehicle)
        steer_bin_deg = 2.0 * vehicle.max_steer_deg / float(config.steering_samples - 1)
        self.assertGreaterEqual(result.expansions, config.analytic_min_expansions)
        self.assertLessEqual(quality["max_same_gear_steer_jump_deg"], 2.0 * steer_bin_deg + 1e-6)

    def test_goal_collision_is_rejected(self):
        obstacle = np.zeros((BEV_SIZE, BEV_SIZE), dtype=bool)
        obstacle[35:85, 20:50] = True
        vehicle = VehicleConfig()
        planner = HybridAStarPlanner(vehicle, PlannerConfig(max_time_s=1.0), obstacle)
        start = vehicle.center_to_rear(vehicle.bbox_center_x, 0.0, 0.0)
        goal = vehicle.center_to_rear(4.0, -7.0, 0.0)
        result = planner.plan(start, goal)
        self.assertFalse(result.success)
        self.assertIn("goal pose is in collision", result.message)


if __name__ == "__main__":
    unittest.main()
