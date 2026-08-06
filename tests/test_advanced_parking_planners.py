#!/usr/bin/env python3

import os
import sys
import unittest

import numpy as np


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from advanced_parking_planners import (  # noqa: E402
    HJBAStarPlanner,
    LA3TStarPlanner,
    PLANNER_HJBA_STAR,
    PLANNER_LA3T_STAR,
    PLANNER_LI_ITERATIVE_OCP,
    create_parking_planner,
    normalize_planner_algorithm,
)
from hybrid_astar_8ch_bev import (  # noqa: E402
    CollisionChecker,
    PlannerConfig,
    VehicleConfig,
    rectangle_polygon,
)
from hjba_paper_planner import (  # noqa: E402
    HamiltonJacobiReachability,
    rectangle_raster_signed_distance_qp,
)
from li_iterative_planner import (  # noqa: E402
    LightweightIterativeParkingPlanner,
    li_iterative_status,
)
from live_cvt_hybrid_astar import plan_live_cvt_prediction  # noqa: E402


class AdvancedParkingPlannerTests(unittest.TestCase):
    def setUp(self):
        self.obstacle = np.zeros((200, 200), dtype=np.uint8)
        self.vehicle = VehicleConfig(
            length=4.2,
            width=1.9,
            wheel_base=2.8,
            safety_margin=0.05,
        )

    def test_runtime_aliases_and_factory(self):
        self.assertEqual(normalize_planner_algorithm("2"), PLANNER_HJBA_STAR)
        self.assertEqual(normalize_planner_algorithm("HJBA*"), PLANNER_HJBA_STAR)
        self.assertEqual(normalize_planner_algorithm("3"), PLANNER_LI_ITERATIVE_OCP)
        self.assertEqual(normalize_planner_algorithm("FTHA"), PLANNER_LI_ITERATIVE_OCP)
        self.assertEqual(normalize_planner_algorithm("LA3T*"), PLANNER_LA3T_STAR)
        config = PlannerConfig(max_time_s=0.2)
        self.assertIsInstance(
            create_parking_planner("hjba_star", self.vehicle, config, self.obstacle),
            HJBAStarPlanner,
        )
        self.assertIsInstance(
            create_parking_planner("la3t_star", self.vehicle, config, self.obstacle),
            LA3TStarPlanner,
        )
        self.assertIsInstance(
            create_parking_planner(
                "li_iterative_ocp", self.vehicle, config, self.obstacle
            ),
            LightweightIterativeParkingPlanner,
        )
        with self.assertRaises(ValueError):
            normalize_planner_algorithm("unknown")

    def test_hjba_uses_real_hji_brt_with_reverse_dubins_reachability(self):
        tube = HamiltonJacobiReachability(self.vehicle).solve()
        self.assertEqual(tube.value.shape, (41, 41, 72))
        self.assertGreater(tube.steps, 1)
        self.assertTrue(tube.contains(0.0, 0.0, 0.0))
        # With the paper layer configured for constant reverse speed, a pose
        # in front of the goal reaches it by backing straight into the target.
        self.assertTrue(tube.contains(3.0, 0.0, 0.0))
        self.assertFalse(tube.contains(-3.0, 0.0, 0.0))

    def test_li_iterative_mode_runs_paper_box_ocp(self):
        self.assertTrue(li_iterative_status()["available"])
        config = PlannerConfig(
            max_time_s=2.0,
            max_expansions=12000,
            analytic_refine_expansions=30,
            terminal_dock_enabled=False,
        )
        planner = create_parking_planner(
            PLANNER_LI_ITERATIVE_OCP,
            self.vehicle,
            config,
            self.obstacle,
        )
        result = planner.plan((0.0, 0.0, 0.0), (4.0, 0.0, 0.0), 1)
        self.assertTrue(result.success, result.message)
        self.assertGreater(len(result.states), 20)
        self.assertEqual(
            result.validation.get("planner_algorithm"),
            PLANNER_LI_ITERATIVE_OCP,
        )
        self.assertIn("FTHA", result.validation.get("paper_method", ""))
        self.assertEqual(
            result.validation.get("ocp_constraints"),
            "box_only; nonlinear equalities externally penalized",
        )
        self.assertLess(result.validation.get("final_infeasibility"), 0.05)
        self.assertTrue(result.validation.get("dense_exact_collision_free"))

    def test_li_ftha_completes_failed_hybrid_route_then_optimizes_detour(self):
        obstacle = np.zeros((200, 200), dtype=np.uint8)

        def cell(x, y):
            return int((10.0 - x) / 0.1), int((y + 10.0) / 0.1)

        row0, col0 = cell(1.0, -1.0)
        row1, col1 = cell(-1.0, 1.0)
        obstacle[
            min(row0, row1) : max(row0, row1) + 1,
            min(col0, col1) : max(col0, col1) + 1,
        ] = 1
        planner = create_parking_planner(
            PLANNER_LI_ITERATIVE_OCP,
            self.vehicle,
            PlannerConfig(
                max_time_s=6.0,
                max_expansions=50000,
                analytic_refine_expansions=80,
                terminal_dock_enabled=False,
            ),
            obstacle,
        )
        result = planner.plan((-5.0, 0.0, 0.0), (5.0, 0.0, 0.0), 1)
        self.assertTrue(result.success, result.message)
        self.assertTrue(result.validation.get("ftha_used"))
        self.assertTrue(result.validation.get("ftha_2d_astar_completion"))
        self.assertFalse(result.validation.get("ftha_hybrid_astar_success"))
        self.assertTrue(result.validation.get("dense_exact_collision_free"))
        self.assertGreater(np.max(np.abs(result.states[:, 1])), 2.0)

    def test_qp_equivalent_rectangle_signed_distance_has_correct_sign(self):
        obstacle = np.zeros((200, 200), dtype=np.uint8)
        obstacle[99:101, 99:101] = 1
        collision = CollisionChecker(obstacle, self.vehicle)
        centered_rear_x = -float(self.vehicle.rear_axle_to_center)
        self.assertLessEqual(
            rectangle_raster_signed_distance_qp(
                collision,
                (centered_rear_x, 0.0, 0.0),
            ),
            0.0,
        )
        self.assertGreater(
            rectangle_raster_signed_distance_qp(
                collision,
                (5.0, 5.0, 0.0),
            ),
            0.0,
        )

    def test_hjba_samples_twenty_qp_safe_connected_states(self):
        planner = HJBAStarPlanner(
            self.vehicle,
            PlannerConfig(max_time_s=1.0),
            self.obstacle,
        )
        connected, stats = planner._sample_connected_states(
            (0.0, 0.0, 0.0),
            (-4.0, 0.0, 0.0),
            count=20,
        )
        self.assertEqual(len(connected), 20)
        self.assertEqual(stats["safe_pool_accepted"], 20)
        self.assertGreaterEqual(stats["qp_checks"], 20)

    def test_both_planners_share_exact_terminal_reverse_dock(self):
        for algorithm in (PLANNER_HJBA_STAR, PLANNER_LA3T_STAR):
            config = PlannerConfig(
                max_time_s=0.8,
                max_expansions=15000,
                terminal_dock_distances_m=(1.2,),
                terminal_dock_min_length_m=1.15,
                terminal_candidate_total_time_multiplier=1.0,
            )
            result = create_parking_planner(
                algorithm,
                self.vehicle,
                config,
                self.obstacle,
            ).plan_with_terminal_dock(
                (0.0, 0.0, 0.0),
                (4.0, 0.0, 0.0),
                start_direction=1,
            )
            self.assertTrue(result.success, (algorithm, result.message))
            self.assertGreater(len(result.states), 2)
            self.assertEqual(
                result.terminal_dock.get("mode"),
                "aligned_zero_steer_reverse",
            )
            self.assertEqual(int(result.states[-1, 3]), -1)
            self.assertAlmostEqual(float(result.states[-1, 4]), 0.0, places=6)
            self.assertEqual(
                result.validation.get("planner_algorithm"),
                algorithm,
            )

    def test_live_payload_identifies_runtime_selected_planner(self):
        polygon = rectangle_polygon(
            (-3.5, -4.0),
            np.pi / 2.0,
            5.0,
            2.55,
        )
        slot = {
            "class": "parking",
            "center_xy": [-3.5, -4.0],
            "polygon_xy": polygon,
            "length": 5.0,
            "width": 2.55,
            "yaw_deg": 90.0,
            "occupied": False,
        }
        prediction = {
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "free_slots": [slot],
            "slots": [slot],
            "vehicles": [],
        }
        specs = {
            "half_length": 2.1,
            "half_width": 0.95,
            "wheel_base": 2.8,
            "bbox_center_x": 0.0,
            "bbox_center_y": 0.0,
            "rear_axle_to_center": 1.4,
            "front_wheel_max_steer_deg": 70.0,
        }
        for algorithm in (PLANNER_HJBA_STAR, PLANNER_LA3T_STAR):
            plan = plan_live_cvt_prediction(
                prediction,
                specs,
                max_time_s=1.5,
                target_slot=slot,
                compare_opposite_start=False,
                planner_algorithm=algorithm,
            )
            self.assertTrue(plan["trackable"], plan["message"])
            self.assertEqual(plan["planner_algorithm"], algorithm)
            self.assertIn(algorithm, plan["planner_kind"])
            self.assertEqual(
                plan["planner_diagnostics"].get("planner_algorithm"),
                algorithm,
            )


if __name__ == "__main__":
    unittest.main()
