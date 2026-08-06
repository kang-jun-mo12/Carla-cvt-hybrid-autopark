import math
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from advanced_parking_planners import (  # noqa: E402
    PLANNER_HOPE_SAC,
    normalize_planner_algorithm,
    planner_display_name,
)
from carla_hybrid_path_follower import (  # noqa: E402
    FollowerConfig,
    HybridPathFollower,
)
from hope_original.live_adapter import (  # noqa: E402
    _append_precision_terminal_tail,
    decide_live_hope_original,
    live_static_lidar_emergency_stop,
    plan_live_hope_original,
    validate_live_hope_rs_path,
)
from hope_original.live_session import (  # noqa: E402
    accept_hope_live_plan,
    hope_live_decision_due,
    hope_rs_tracking_stop_required,
    hope_live_rs_safety_refresh_due,
    hope_live_render_context_in_current_ego,
    hope_live_target_in_current_ego,
    invalidate_hope_live_rs,
    new_hope_live_session,
    record_hope_live_actor_pose,
    request_hope_live_safety_recovery,
)
from hope_original.worker_api import (  # noqa: E402
    OriginalHopeWorkerAPI,
    _mask_rectangles,
    _validate_live_vehicle_specs,
)
from rl_ogm.collision import ExactRasterFootprintCollisionChecker  # noqa: E402
from live_cvt_hybrid_astar import (  # noqa: E402
    obstacle_mask_from_prediction,
    vehicle_config_from_live_specs,
)


CHECKPOINT = os.path.join(
    ROOT,
    "third_party",
    "HOPE",
    "src",
    "log",
    "exp",
    "hope_original_pygame_tesla_20m_fast_v2_seed42",
    "SAC_best.pt",
)


class _FakeConnection(object):
    def __init__(self):
        self.request = None

    def send(self, request):
        self.request = request

    def recv(self):
        start = list(self.request["start_rear_pose"])
        goal = list(self.request["goal_rear_pose"])
        if self.request["cmd"] == "hope_original_decide":
            policy_end = [start[0] + 0.5, start[1], start[2]]
            return {
                "ok": True,
                "success": True,
                "arrived": False,
                "mode": "policy",
                "message": "fake fresh SAC action",
                "states": [start + [1.0, 0.0], policy_end + [1.0, 0.0]],
                "trajectory": [
                    {"target_speed_kmh": 2.0, "time_s": 0.0},
                    {"target_speed_kmh": 2.0, "time_s": 0.05},
                ],
                "metadata": {"live_closed_loop": True},
                "worker_latency_ms": 1.0,
                "checkpoint_sha256": "test",
                "normalized_action": [0.0, 0.5],
                "physical_action": [0.0, 1.25],
            }
        states = [start + [1.0, 0.0], goal + [1.0, 0.0]]
        return {
            "ok": True,
            "success": True,
            "message": "fake HOPE success",
            "states": states,
            "trajectory": [
                {"target_speed_kmh": 2.0, "time_s": 0.0},
                {"target_speed_kmh": 0.0, "time_s": 0.05},
            ],
            "metadata": {"decisions": 1, "rs_decisions": 1},
            "worker_latency_ms": 1.0,
            "checkpoint_sha256": "test",
        }


class HopeOriginalCarlaAdapterTest(unittest.TestCase):
    def test_arrived_rs_gets_only_a_short_same_gear_exact_goal_tail(self):
        class ClearCollision(object):
            @staticmethod
            def check_poses(xs, ys, yaws):
                del xs, ys, yaws
                return True, 0.50

        vehicle = vehicle_config_from_live_specs({})
        states = np.asarray(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0],
                [0.80, 0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )

        aligned, diagnostics = _append_precision_terminal_tail(
            states,
            (1.0, 0.0, 0.0),
            vehicle,
            ClearCollision(),
        )

        self.assertTrue(diagnostics["precision_tail_appended"])
        self.assertEqual(diagnostics["precision_tail_start_index"], 1)
        self.assertLessEqual(diagnostics["precision_tail_length_m"], 1.20)
        self.assertGreater(len(aligned), len(states))
        self.assertTrue(np.all(aligned[len(states):, 3] > 0.0))
        np.testing.assert_allclose(aligned[-1, :3], [1.0, 0.0, 0.0], atol=1e-6)

    def test_final_yaw_correction_may_use_bounded_parking_shuffle(self):
        class ClearCollision(object):
            @staticmethod
            def check_poses(xs, ys, yaws):
                del xs, ys, yaws
                return True, 0.50

        vehicle = vehicle_config_from_live_specs({})
        start_yaw = math.radians(3.0)
        states = np.asarray(
            [
                [-0.20, 0.0, start_yaw, 1.0, 0.0],
                [0.0, 0.0, start_yaw, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        goal_center_x = float(vehicle.rear_to_center(0.0, 0.0, 0.0)[0])
        polygon = [
            [goal_center_x - 2.50, -1.275],
            [goal_center_x + 2.50, -1.275],
            [goal_center_x + 2.50, 1.275],
            [goal_center_x - 2.50, 1.275],
        ]

        aligned, diagnostics = _append_precision_terminal_tail(
            states,
            (0.0, 0.0, 0.0),
            vehicle,
            ClearCollision(),
            goal_polygon=polygon,
        )

        self.assertTrue(diagnostics["precision_tail_appended"])
        self.assertLessEqual(diagnostics["precision_tail_gear_switches"], 2)
        self.assertGreater(diagnostics["precision_tail_gear_switches"], 0)
        self.assertLessEqual(diagnostics["precision_tail_length_m"], 1.20)
        np.testing.assert_allclose(aligned[-1, :3], [0.0, 0.0, 0.0], atol=1e-6)

    def test_ego_cleanup_does_not_erase_close_explicit_vehicle(self):
        vehicle = vehicle_config_from_live_specs({})
        dense = np.zeros((2, 200, 200), dtype=np.uint8)
        # Simulate an ego-segmentation remnant at the BEV origin.
        dense[1, 99:102, 99:102] = 1
        prediction = {
            "seg_mask": dense,
            "vehicles": [
                {
                    "class": "vehicle",
                    # Its centre is close enough that the former broad
                    # ego-box heuristic discarded it entirely.
                    "polygon_xy": [
                        [2.70, -0.20],
                        [3.10, -0.20],
                        [3.10, 0.20],
                        [2.70, 0.20],
                    ],
                }
            ],
        }
        mask = obstacle_mask_from_prediction(
            prediction,
            {},
            vehicle,
            {
                "x_min": -10.0,
                "x_max": 10.0,
                "y_min": -10.0,
                "y_max": 10.0,
            },
        )
        self.assertFalse(mask[100, 100])
        vehicle_rows = slice(67, 75)
        vehicle_cols = slice(96, 104)
        self.assertTrue(np.any(mask[vehicle_rows, vehicle_cols]))

    def test_live_policy_uses_exact_collision_without_extra_clearance_reserve(self):
        connection = _FakeConnection()
        target = {
            "occupied": False,
            "center_xy": [7.0, 0.0],
            "polygon_xy": [
                [4.5, -1.5],
                [9.5, -1.5],
                [9.5, 1.5],
                [4.5, 1.5],
            ],
        }
        segmentation = np.zeros((2, 200, 200), dtype=np.uint8)
        # A cell whose edge stays physically separate from the simulated
        # 0.5 m action, but leaves only about 0.10 m deployment clearance.
        segmentation[1, 69, 99:101] = 1
        result = decide_live_hope_original(
            connection,
            {
                "frame": 991,
                "seg_mask": segmentation,
                "vehicles": [],
            },
            target,
            {},
            {
                "x_min": -10.0,
                "x_max": 10.0,
                "y_min": -10.0,
                "y_max": 10.0,
                "output_h": 200,
                "output_w": 200,
            },
            decision_index=0,
            deterministic=True,
        )
        self.assertTrue(result["trackable"])
        diagnostics = result["planner_diagnostics"]
        self.assertEqual(
            diagnostics["collision_validation"],
            "exact_vehicle_obb_vs_occupied_cells",
        )
        self.assertNotIn("deployment_clearance_reason", diagnostics)

    def test_raw_lidar_static_guard_stops_forward_but_allows_reverse_escape(self):
        points = np.asarray(
            [
                [2.80, -0.05, 0.50],
                [2.82, 0.05, 0.65],
                [2.85, 0.10, 0.80],
            ],
            dtype=np.float32,
        )
        tags = np.asarray([10, 10, 10], dtype=np.int32)
        specs = {"half_length": 2.39588975, "half_width": 1.081725}
        forward = live_static_lidar_emergency_stop(
            points,
            tags,
            {"reverse": False, "steer": 0.0},
            4.5,
            specs,
            goal_distance_m=5.0,
        )
        reverse = live_static_lidar_emergency_stop(
            points,
            tags,
            {"reverse": True, "steer": 0.0},
            4.5,
            specs,
            goal_distance_m=5.0,
        )
        self.assertTrue(forward["stop"])
        self.assertLess(forward["minimum_gap_m"], 0.50)
        self.assertFalse(reverse["stop"])

    def test_runtime_safety_stop_requires_full_stop_then_policy_recovery(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self):
                self.location = Value()
                self.rotation = Value()
                self.location.x = 0.0
                self.location.y = 0.0
                self.rotation.yaw = 0.0

        target = {
            "center_xy": [4.0, 0.0],
            "polygon_xy": [
                [1.0, -1.5],
                [7.0, -1.5],
                [7.0, 1.5],
                [1.0, 1.5],
            ],
        }
        session = new_hope_live_session(
            target,
            {"goal_center_xy": [4.0, 0.0], "goal_yaw_deg": 0.0},
            Transform(),
            frame=100,
            fps=20,
        )
        request_hope_live_safety_recovery(
            session,
            frame=105,
            reason="front vehicle",
            source="semantic_lidar_proximity",
        )
        self.assertTrue(session["recovery_stop_pending"])
        self.assertTrue(session["force_policy_after_rs_stop"])
        self.assertFalse(
            hope_live_decision_due(
                session, 106, path_active=False, vehicle_stopped=False
            )
        )
        self.assertTrue(
            hope_live_decision_due(
                session, 106, path_active=False, vehicle_stopped=True
            )
        )

    def test_rs_tracking_error_is_debounced_but_large_error_stops_immediately(self):
        session = {
            "active": True,
            "latched_rs_active": True,
            "rs_tracking_error_frames": 0,
        }
        self.assertFalse(
            hope_rs_tracking_stop_required(session, 0.3506, 0.35)
        )
        self.assertFalse(
            hope_rs_tracking_stop_required(session, 0.37, 0.35)
        )
        self.assertTrue(
            hope_rs_tracking_stop_required(session, 0.38, 0.35)
        )
        self.assertEqual(session["rs_tracking_error_frames"], 3)
        self.assertFalse(
            hope_rs_tracking_stop_required(session, 0.30, 0.35)
        )
        self.assertEqual(session["rs_tracking_error_frames"], 0)
        self.assertTrue(
            hope_rs_tracking_stop_required(session, 0.56, 0.35)
        )

    def test_exact_raster_checker_uses_physical_box_without_hidden_inflation(self):
        vehicle = SimpleNamespace(
            length=4.0,
            width=2.0,
            rear_axle_to_center=0.0,
            rear_axle_lateral_offset=0.0,
        )
        separated = np.zeros((200, 200), dtype=np.uint8)
        # Cell centre y=1.15, so its lower edge is 1.10 m. The physical
        # vehicle side ends at y=1.00 m and must remain collision-free.
        separated[99, 111] = 1
        checker = ExactRasterFootprintCollisionChecker(separated, vehicle)
        self.assertTrue(checker.pose_ok((0.0, 0.0, 0.0))[0])

        touching = np.zeros((200, 200), dtype=np.uint8)
        # Cell centre y=1.05: its lower edge touches/overlaps the vehicle.
        touching[99, 110] = 1
        checker = ExactRasterFootprintCollisionChecker(touching, vehicle)
        self.assertFalse(checker.pose_ok((0.0, 0.0, 0.0))[0])

    def test_planner_registry_exposes_key_five(self):
        self.assertEqual(normalize_planner_algorithm("5"), PLANNER_HOPE_SAC)
        self.assertEqual(normalize_planner_algorithm("hope-original"), PLANNER_HOPE_SAC)
        self.assertIn("HOPE", planner_display_name(PLANNER_HOPE_SAC))

    def test_mask_rectangles_cover_mask_exactly(self):
        source = np.zeros((7, 9), dtype=np.uint8)
        source[1:4, 2:6] = 1
        source[5:7, 1:3] = 1
        reconstructed = np.zeros_like(source)
        for row0, row1, col0, col1 in _mask_rectangles(source):
            reconstructed[row0:row1, col0:col1] = 1
        np.testing.assert_array_equal(reconstructed, source)

    def test_worker_rejects_vehicle_geometry_not_used_for_training(self):
        _validate_live_vehicle_specs(
            {
                "half_length": 4.7917795 / 2.0,
                "half_width": 2.16345 / 2.0,
                "wheel_base": 3.004647,
            }
        )
        with self.assertRaises(ValueError):
            _validate_live_vehicle_specs(
                {"half_length": 2.0, "half_width": 0.9, "wheel_base": 2.5}
            )

    def test_live_adapter_sends_cvt_safety_contract_and_returns_trackable_plan(self):
        connection = _FakeConnection()
        target = {
            "occupied": False,
            "center_xy": [4.0, 0.0],
            "polygon_xy": [[1.0, -1.5], [7.0, -1.5], [7.0, 1.5], [1.0, 1.5]],
        }
        prediction = {
            "frame": 123,
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "vehicles": [],
        }
        bev = {
            "x_min": -10.0,
            "x_max": 10.0,
            "y_min": -10.0,
            "y_max": 10.0,
            "output_h": 200,
            "output_w": 200,
        }
        result = plan_live_hope_original(
            connection,
            prediction,
            target,
            {},
            bev,
            stochastic_candidates=2,
        )
        self.assertTrue(result["trackable"], result.get("message"))
        self.assertEqual(result["planner_algorithm"], PLANNER_HOPE_SAC)
        self.assertEqual(connection.request["cmd"], "hope_original_plan")
        self.assertEqual(connection.request["scenario_id"], "live-frame-123")
        self.assertEqual(connection.request["safety_occupancy"].shape, (200, 200))
        self.assertEqual(connection.request["vehicle_specs"], {})
        self.assertEqual(connection.request["stochastic_candidates"], 2)
        self.assertEqual(result["reference_point"], "rear_axle")

    def test_live_adapter_accepts_one_cell_cvt_slot_boundary_jitter(self):
        connection = _FakeConnection()
        target = {
            "occupied": False,
            "center_xy": [4.0, 0.0],
            # The Tesla training box is about 4.79 x 2.16 m.  This detected
            # polygon is smaller by less than one 0.10 m CVT cell per side.
            "polygon_xy": [
                [1.675, -1.0],
                [6.325, -1.0],
                [6.325, 1.0],
                [1.675, 1.0],
            ],
        }
        prediction = {
            "frame": 124,
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "vehicles": [],
        }
        bev = {
            "x_min": -10.0,
            "x_max": 10.0,
            "y_min": -10.0,
            "y_max": 10.0,
            "output_h": 200,
            "output_w": 200,
        }

        result = plan_live_hope_original(connection, prediction, target, {}, bev)

        self.assertTrue(result["trackable"], result.get("message"))
        diagnostics = result["planner_diagnostics"]
        self.assertEqual(diagnostics["goal_inside_strict_candidates"], 0)
        self.assertGreaterEqual(
            diagnostics["goal_inside_cvt_tolerance_candidates"], 1
        )
        self.assertFalse(diagnostics["final_inside_slot_strict"])
        self.assertTrue(diagnostics["final_inside_slot"])

    def test_live_adapter_does_not_relax_real_fit_or_collision_validation(self):
        connection = _FakeConnection()
        target = {
            "occupied": False,
            "center_xy": [4.0, 0.0],
            # Even after the CVT tolerance this polygon cannot contain the
            # trained Tesla box, so the worker must not be called.
            "polygon_xy": [
                [2.0, -0.75],
                [6.0, -0.75],
                [6.0, 0.75],
                [2.0, 0.75],
            ],
        }
        prediction = {
            "frame": 125,
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "vehicles": [],
        }
        bev = {
            "x_min": -10.0,
            "x_max": 10.0,
            "y_min": -10.0,
            "y_max": 10.0,
            "output_h": 200,
            "output_w": 200,
        }

        result = plan_live_hope_original(connection, prediction, target, {}, bev)

        self.assertFalse(result["trackable"])
        self.assertIsNone(connection.request)
        diagnostics = result["planner_diagnostics"]
        self.assertGreater(diagnostics["goal_collision_free_candidates"], 0)
        self.assertEqual(
            diagnostics["goal_inside_cvt_tolerance_candidates"], 0
        )

    def test_live_decision_uses_fresh_worker_command_and_first_step_disables_rs(self):
        connection = _FakeConnection()
        target = {
            "occupied": False,
            "center_xy": [4.0, 0.0],
            "polygon_xy": [[1.0, -1.5], [7.0, -1.5], [7.0, 1.5], [1.0, 1.5]],
        }
        prediction = {
            "frame": 456,
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "vehicles": [],
        }
        result = decide_live_hope_original(
            connection,
            prediction,
            target,
            {},
            {
                "x_min": -10.0,
                "x_max": 10.0,
                "y_min": -10.0,
                "y_max": 10.0,
                "output_h": 200,
                "output_w": 200,
            },
            decision_index=0,
            deterministic=True,
            render_start_rear_pose=[-4.0, 0.5, 0.1],
            trajectory_history=[
                [-4.0, 0.5, 0.1],
                [-2.0, 0.2, 0.05],
                [-1.386417, 0.000002, 0.0],
            ],
        )
        self.assertTrue(result["trackable"], result.get("message"))
        self.assertTrue(result["live_closed_loop"])
        self.assertEqual(result["live_mode"], "policy")
        self.assertEqual(connection.request["cmd"], "hope_original_decide")
        self.assertFalse(connection.request["allow_rs"])
        self.assertEqual(connection.request["decision_index"], 0)
        self.assertEqual(
            connection.request["render_start_rear_pose"],
            [-4.0, 0.5, 0.1],
        )
        self.assertEqual(len(connection.request["trajectory_history"]), 3)

    def test_simulated_rs_arrival_is_trackable_while_current_carla_pose_is_far(self):
        class ArrivedRSConnection(_FakeConnection):
            def recv(self):
                start = list(self.request["start_rear_pose"])
                goal = list(self.request["goal_rear_pose"])
                # The 2D suffix reaches the paper's overlap condition, but the
                # fresh CARLA reset pose has not arrived yet.
                final = [goal[0] + 0.08, goal[1], goal[2]]
                return {
                    "ok": True,
                    "success": True,
                    "arrived": True,
                    "mode": "rs",
                    "message": "simulated RS suffix arrived",
                    "states": [start + [1.0, 0.0], final + [1.0, 0.0]],
                    "trajectory": [
                        {"target_speed_kmh": 2.0, "time_s": 0.0},
                        {"target_speed_kmh": 0.0, "time_s": 0.5},
                    ],
                    "metadata": {
                        "live_closed_loop": True,
                        "initial_arrived": False,
                    },
                    "worker_latency_ms": 1.0,
                    "checkpoint_sha256": "test",
                }

        connection = ArrivedRSConnection()
        target = {
            "occupied": False,
            "center_xy": [4.0, 0.0],
            "polygon_xy": [
                [1.0, -1.5],
                [7.0, -1.5],
                [7.0, 1.5],
                [1.0, 1.5],
            ],
        }
        result = decide_live_hope_original(
            connection,
            {
                "frame": 789,
                "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
                "vehicles": [],
            },
            target,
            {},
            {
                "x_min": -10.0,
                "x_max": 10.0,
                "y_min": -10.0,
                "y_max": 10.0,
                "output_h": 200,
                "output_w": 200,
            },
            decision_index=1,
            deterministic=True,
        )
        self.assertFalse(result["arrived"])
        self.assertTrue(result["trackable"], result.get("message"))
        self.assertTrue(result["planner_diagnostics"]["final_inside_slot"])
        self.assertFalse(
            result["planner_diagnostics"]["initial_hope_arrived"]
        )

    def test_world_fixed_goal_reprojects_after_vehicle_motion(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self, x, y, yaw_deg):
                self.location = Value()
                self.rotation = Value()
                self.location.x = x
                self.location.y = y
                self.rotation.yaw = yaw_deg

        initial = Transform(10.0, -4.0, 30.0)
        target = {
            "occupied": False,
            "center_xy": [4.0, 1.0],
            "polygon_xy": [[1.0, -0.5], [7.0, -0.5], [7.0, 2.5], [1.0, 2.5]],
        }
        first_plan = {"goal_center_xy": [4.0, 1.0], "goal_yaw_deg": 20.0}
        session = new_hope_live_session(target, first_plan, initial, frame=100, fps=20)
        self.assertEqual(session["next_decision_frame"], 110)
        moved = Transform(11.2, -3.4, 42.0)
        current_target, current_goal_yaw = hope_live_target_in_current_ego(
            session, moved
        )
        rebuilt = new_hope_live_session(
            current_target,
            {
                "goal_center_xy": current_target["center_xy"],
                "goal_yaw_deg": current_goal_yaw,
            },
            moved,
            frame=110,
            fps=20,
        )
        np.testing.assert_allclose(
            rebuilt["target_polygon_world"],
            session["target_polygon_world"],
            atol=1.0e-9,
        )
        np.testing.assert_allclose(
            rebuilt["goal_center_world"], session["goal_center_world"], atol=1.0e-9
        )
        self.assertAlmostEqual(
            rebuilt["goal_yaw_world"], session["goal_yaw_world"], places=9
        )

    def test_live_rs_suffix_stays_latched_until_follower_finishes(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self):
                self.location = Value()
                self.rotation = Value()
                self.location.x = 0.0
                self.location.y = 0.0
                self.rotation.yaw = 0.0

        target = {
            "center_xy": [4.0, 0.0],
            "polygon_xy": [[1.0, -1.5], [7.0, -1.5], [7.0, 1.5], [1.0, 1.5]],
        }
        session = new_hope_live_session(
            target,
            {"goal_center_xy": [4.0, 0.0], "goal_yaw_deg": 0.0},
            Transform(),
            frame=100,
            fps=20,
        )
        self.assertTrue(hope_live_decision_due(session, 110, path_active=True))

        latched = accept_hope_live_plan(
            session,
            {
                "trackable": True,
                "live_mode": "rs",
                "live_decision_index": 1,
            },
            frame=110,
        )
        self.assertTrue(latched)
        self.assertFalse(hope_live_decision_due(session, 120, path_active=True))
        self.assertFalse(hope_live_decision_due(session, 500, path_active=True))
        self.assertTrue(
            hope_live_rs_safety_refresh_due(session, 120, path_active=True)
        )
        self.assertTrue(hope_live_decision_due(session, 120, path_active=False))

        invalidate_hope_live_rs(session, 120, "fresh obstacle")
        self.assertFalse(session["latched_rs_active"])
        self.assertTrue(session["recovery_stop_pending"])
        self.assertTrue(session["force_policy_after_rs_stop"])
        self.assertFalse(
            hope_live_decision_due(
                session,
                121,
                path_active=False,
                vehicle_stopped=False,
            )
        )
        self.assertTrue(
            hope_live_decision_due(
                session,
                121,
                path_active=False,
                vehicle_stopped=True,
            )
        )

        accept_hope_live_plan(
            session,
            {
                "trackable": True,
                "live_mode": "policy",
                "live_decision_index": 2,
            },
            frame=120,
        )
        self.assertFalse(session["latched_rs_active"])
        self.assertFalse(session["recovery_stop_pending"])
        self.assertFalse(session["force_policy_after_rs_stop"])
        self.assertTrue(hope_live_decision_due(session, 121, path_active=True))

    def test_rs_safety_stop_forces_one_policy_decision_before_rs_retry(self):
        class Connection(object):
            def __init__(self):
                self.request = None

            def send(self, request):
                self.request = request

            def recv(self):
                return {
                    "ok": True,
                    "success": True,
                    "arrived": False,
                    "mode": "policy",
                    "message": "policy recovery",
                    "states": [
                        [-1.386417, 0.0, 0.0, 1, 0.0],
                        [-1.0, 0.0, 0.0, 1, 0.0],
                    ],
                    "trajectory": [
                        {"target_speed_kmh": 1.0, "time_s": 0.0},
                        {"target_speed_kmh": 1.0, "time_s": 0.5},
                    ],
                    "metadata": {"initial_arrived": False},
                }

        connection = Connection()
        target = {
            "occupied": False,
            "center_xy": [4.0, 0.0],
            "polygon_xy": [
                [1.0, -1.5],
                [7.0, -1.5],
                [7.0, 1.5],
                [1.0, 1.5],
            ],
        }
        prediction = {
            "frame": 123,
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "vehicles": [],
        }
        result = decide_live_hope_original(
            connection,
            prediction,
            target,
            {},
            {
                "x_min": -10.0,
                "x_max": 10.0,
                "y_min": -10.0,
                "y_max": 10.0,
                "output_h": 200,
                "output_w": 200,
            },
            decision_index=5,
            allow_rs=False,
        )
        self.assertFalse(connection.request["allow_rs"])
        self.assertEqual(result["live_mode"], "policy")

    def test_fresh_cvt_lidar_revalidates_latched_rs_suffix(self):
        target = {
            "occupied": False,
            "center_xy": [8.0, 0.0],
            "polygon_xy": [
                [6.0, -1.5],
                [10.0, -1.5],
                [10.0, 1.5],
                [6.0, 1.5],
            ],
        }
        bev = {
            "x_min": -10.0,
            "x_max": 10.0,
            "y_min": -10.0,
            "y_max": 10.0,
            "output_h": 200,
            "output_w": 200,
        }
        remaining = [
            [-1.386417, 0.0, 0.0, 1, 0.0],
            [0.0, 0.0, 0.0, 1, 0.0],
            [4.0, 0.0, 0.0, 1, 0.0],
        ]
        clear_prediction = {
            "frame": 900,
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "vehicles": [],
        }
        clear = validate_live_hope_rs_path(
            clear_prediction, target, {}, bev, remaining
        )
        self.assertTrue(clear["safe"], clear["message"])

        blocked_prediction = dict(clear_prediction)
        blocked_prediction["frame"] = 901
        blocked_prediction["vehicles"] = [
            {
                "class": "vehicle",
                "polygon_xy": [
                    [4.0, -1.0],
                    [5.0, -1.0],
                    [5.0, 1.0],
                    [4.0, 1.0],
                ],
            }
        ]
        blocked = validate_live_hope_rs_path(
            blocked_prediction, target, {}, bev, remaining
        )
        self.assertFalse(blocked["safe"])
        self.assertIsNotNone(blocked["first_collision_index"])
        self.assertGreater(blocked["first_collision_index"], 0)

    def test_training_rgb_start_box_and_twenty_pose_history_are_world_fixed(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self, x, y, yaw_deg):
                self.location = Value()
                self.rotation = Value()
                self.location.x = x
                self.location.y = y
                self.rotation.yaw = yaw_deg

        initial = Transform(8.0, 2.0, 20.0)
        target = {
            "center_xy": [4.0, 0.0],
            "polygon_xy": [[1.0, -1.5], [7.0, -1.5], [7.0, 1.5], [1.0, 1.5]],
        }
        session = new_hope_live_session(
            target,
            {"goal_center_xy": [4.0, 0.0], "goal_yaw_deg": 0.0},
            initial,
            frame=10,
            fps=20,
            vehicle_specs={"rear_axle_x": -1.386417, "rear_axle_y": 0.000002},
        )
        for index in range(1, 26):
            record_hope_live_actor_pose(
                session,
                Transform(8.0 + 0.1 * index, 2.0, 20.0),
            )
        current = Transform(10.5, 2.0, 20.0)
        context = hope_live_render_context_in_current_ego(session, current)
        self.assertEqual(len(context["trajectory_history"]), 20)
        np.testing.assert_allclose(
            context["trajectory_history"][-1],
            [-1.386417, 0.000002, 0.0],
            atol=1.0e-6,
        )
        self.assertLess(context["render_start_rear_pose"][0], -3.0)

    def test_live_policy_horizon_is_not_mistaken_for_terminal_docking(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self):
                self.location = Value()
                self.rotation = Value()
                self.location.x = 0.0
                self.location.y = 0.0
                self.rotation.yaw = 0.0

        specs = {
            "rear_axle_x": -1.386417,
            "rear_axle_y": 0.000002,
            "wheel_base": 3.004647,
            "max_steer_rad": 0.980993,
            "track_width": 1.666828,
            "front_wheel_max_steer_deg": 70.0,
        }
        rear_x = specs["rear_axle_x"]
        plan = {
            "trackable": True,
            "live_closed_loop": True,
            "live_mode": "policy",
            "states": [
                [rear_x, 0.0, 0.0, 1, 0.0],
                [rear_x + 0.50, 0.0, 0.0, 1, 0.0],
            ],
            "trajectory": [
                {"target_speed_kmh": 0.4, "time_s": 0.0},
                {"target_speed_kmh": 0.4, "time_s": 0.5},
            ],
            "target_slot": {
                "polygon_xy": [
                    [3.0, -1.5],
                    [8.0, -1.5],
                    [8.0, 1.5],
                    [3.0, 1.5],
                ]
            },
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, Transform())
        command = follower.update(Transform(), speed_kmh=0.0)
        self.assertEqual(command["phase"], "TRACK")
        self.assertAlmostEqual(command["planned_speed_kmh"], 0.4, places=6)
        self.assertGreater(command["throttle"], 0.0)

    def test_live_rs_uses_standard_terminal_tracking(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self):
                self.location = Value()
                self.rotation = Value()
                self.location.x = 0.0
                self.location.y = 0.0
                self.rotation.yaw = 0.0

        specs = {
            "rear_axle_x": -1.386417,
            "rear_axle_y": 0.000002,
            "wheel_base": 3.004647,
            "max_steer_rad": 0.980993,
            "track_width": 1.666828,
            "front_wheel_max_steer_deg": 70.0,
        }
        rear_x = specs["rear_axle_x"]
        plan = {
            "trackable": True,
            "live_closed_loop": True,
            "live_mode": "rs",
            "terminal_dock": {"arrival_gate_reached": True},
            "states": [
                [rear_x, 0.0, 0.0, 1, 0.0],
                [rear_x + 0.40, 0.0, 0.0, 1, 0.0],
                [rear_x + 0.80, 0.0, 0.0, 1, 0.0],
            ],
            "trajectory": [
                {"target_speed_kmh": 9.0, "time_s": 0.0},
                {"target_speed_kmh": 9.0, "time_s": 0.5},
                {"target_speed_kmh": 9.0, "time_s": 1.0},
            ],
            "target_slot": {
                "polygon_xy": [
                    [-1.8, -1.5],
                    [3.4, -1.5],
                    [3.4, 1.5],
                    [-1.8, 1.5],
                ]
            },
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, Transform())
        command = follower.update(Transform(), speed_kmh=0.0)
        self.assertNotIn("precision_hope_dock", command)
        self.assertEqual(command["phase"], "INSERT")
        self.assertAlmostEqual(command["planned_speed_kmh"], 2.8, places=6)
        self.assertGreater(command["throttle"], 0.14)

    def test_baseline_has_no_added_precision_dock_mode(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self):
                self.location = Value()
                self.rotation = Value()
                self.location.x = 0.0
                self.location.y = 0.0
                self.rotation.yaw = 0.0

        specs = {
            "rear_axle_x": -1.386417,
            "rear_axle_y": 0.000002,
            "wheel_base": 3.004647,
            "max_steer_rad": 0.980993,
            "track_width": 1.666828,
            "front_wheel_max_steer_deg": 70.0,
        }
        rear_x = specs["rear_axle_x"]

        def plan(arrival_gate_reached, live_mode="rs"):
            return {
                "trackable": True,
                "planner_algorithm": "hope_sac",
                "live_closed_loop": True,
                "live_mode": live_mode,
                "terminal_dock": {
                    "arrival_gate_reached": bool(arrival_gate_reached),
                },
                "states": [
                    [rear_x, 0.0, 0.0, 1, 0.0],
                    [rear_x + 0.35, 0.02, 0.03, 1, 0.10],
                    [rear_x + 0.70, 0.08, 0.08, 1, 0.12],
                ],
                "trajectory": [
                    {"target_speed_kmh": 4.0, "time_s": 0.05 * index}
                    for index in range(3)
                ],
                "target_slot": {"polygon_xy": []},
            }

        verified = HybridPathFollower(specs)
        verified.start(plan(True), Transform())
        verified_command = verified.update(Transform(), speed_kmh=0.0)
        self.assertNotIn("precision_hope_dock", verified_command)
        self.assertNotEqual(verified_command["phase"], "HOPE_DOCK")

        unverified = HybridPathFollower(specs)
        unverified.start(plan(False), Transform())
        unverified_command = unverified.update(Transform(), speed_kmh=0.0)
        self.assertNotIn("precision_hope_dock", unverified_command)
        self.assertNotEqual(unverified_command["phase"], "HOPE_DOCK")

        non_final_plan = plan(True)
        non_final_plan["states"] = [
            [rear_x, 0.0, 0.0, 1, 0.0],
            [rear_x + 0.35, 0.02, 0.03, 1, 0.10],
            [rear_x + 0.55, 0.08, 0.08, -1, -0.12],
            [rear_x + 0.25, 0.10, 0.03, -1, -0.08],
        ]
        non_final_plan["trajectory"] = [
            {"target_speed_kmh": 4.0, "time_s": 0.05 * index}
            for index in range(4)
        ]
        non_final = HybridPathFollower(specs)
        non_final.start(non_final_plan, Transform())
        non_final_command = non_final.update(Transform(), speed_kmh=0.0)
        self.assertFalse(non_final_command.get("precision_hope_dock", False))
        self.assertNotEqual(non_final_command.get("phase"), "HOPE_DOCK")

        policy = HybridPathFollower(specs)
        policy.start(plan(True, live_mode="policy"), Transform())
        policy_command = policy.update(Transform(), speed_kmh=0.0)
        self.assertNotIn("precision_hope_dock", policy_command)
        self.assertNotEqual(policy_command["phase"], "HOPE_DOCK")

    def test_precision_alignment_activates_only_after_entering_appended_tail(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self, x=0.0, y=0.0, yaw_deg=0.0):
                self.location = Value()
                self.rotation = Value()
                self.location.x = float(x)
                self.location.y = float(y)
                self.rotation.yaw = float(yaw_deg)

        specs = {
            "rear_axle_x": -1.386417,
            "rear_axle_y": 0.000002,
            "bbox_center_x": 0.029220,
            "bbox_center_y": 0.0,
            "wheel_base": 3.004647,
            "max_steer_rad": 0.980993,
            "track_width": 1.666828,
            "front_wheel_max_steer_deg": 70.0,
        }
        rear_x = specs["rear_axle_x"]
        plan = {
            "trackable": True,
            "planner_algorithm": "hope_sac",
            "live_closed_loop": True,
            "live_mode": "rs",
            "states": [
                [rear_x, 0.0, 0.0, 1, 0.0],
                [rear_x + 0.20, 0.0, 0.0, 1, 0.0],
                [rear_x + 0.40, 0.0, 0.0, 1, 0.0],
            ],
            "trajectory": [
                {"target_speed_kmh": 4.0, "time_s": 0.0},
                {"target_speed_kmh": 1.0, "time_s": 0.05},
                {"target_speed_kmh": 0.0, "time_s": 0.10},
            ],
            "terminal_dock": {
                "arrival_gate_reached": True,
                "precision_tail_appended": True,
                "precision_tail_start_index": 1,
            },
            "target_slot": {
                "polygon_xy": [
                    [-3.0, -2.0],
                    [3.0, -2.0],
                    [3.0, 2.0],
                    [-3.0, 2.0],
                ]
            },
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, Transform())

        before_tail = follower.update(Transform(), speed_kmh=0.0)
        self.assertFalse(before_tail["hope_precision_active"])
        self.assertNotEqual(before_tail["phase"], "HOPE_FINAL_ALIGN")

        in_tail = follower.update(Transform(x=0.20), speed_kmh=0.0)
        self.assertTrue(in_tail["hope_precision_active"])
        self.assertEqual(in_tail["phase"], "HOPE_FINAL_ALIGN")
        self.assertLessEqual(
            in_tail["planned_speed_kmh"],
            follower.config.hope_precision_speed_kmh,
        )

        # The generic 30 cm completion radius must not stop this precision
        # route 24 cm before the exact final rear-axle pose.
        premature = follower.update(Transform(x=0.16), speed_kmh=0.0)
        self.assertFalse(follower.completed)
        self.assertFalse(premature.get("hand_brake", False))

    def test_precision_tail_does_not_skip_short_correction_before_cusp(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self):
                self.location = Value()
                self.rotation = Value()
                self.location.x = 0.0
                self.location.y = 0.0
                self.rotation.yaw = 0.0

        specs = {
            "rear_axle_x": -1.386417,
            "rear_axle_y": 0.000002,
            "wheel_base": 3.004647,
            "max_steer_rad": 0.980993,
            "track_width": 1.666828,
            "front_wheel_max_steer_deg": 70.0,
        }
        rear_x = specs["rear_axle_x"]
        plan = {
            "trackable": True,
            "planner_algorithm": "hope_sac",
            "live_closed_loop": True,
            "live_mode": "rs",
            "states": [
                [rear_x, 0.0, 0.0, 1, 0.10],
                [rear_x + 0.13, 0.0, math.radians(1.5), 1, -0.10],
                [rear_x, 0.0, 0.0, -1, 0.10],
            ],
            "trajectory": [
                {"target_speed_kmh": 0.85, "time_s": 0.0},
                {"target_speed_kmh": 0.0, "time_s": 0.5},
                {"target_speed_kmh": 0.0, "time_s": 1.0},
            ],
            "terminal_dock": {
                "arrival_gate_reached": True,
                "precision_tail_appended": True,
                "precision_tail_start_index": 0,
            },
            "target_slot": {"polygon_xy": []},
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, Transform())

        command = follower.update(Transform(), speed_kmh=0.0)

        # The ordinary 38 cm cusp gate would skip this 13 cm correction at
        # once.  Precision mode must physically execute it first.
        self.assertEqual(follower.segment_index, 0)
        self.assertFalse(command["reverse"])
        self.assertTrue(command["hope_precision_active"])

    def test_baseline_has_no_added_verified_rs_terminal_capture(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self, x=0.0, y=0.0, yaw_deg=0.0):
                self.location = Value()
                self.rotation = Value()
                self.location.x = float(x)
                self.location.y = float(y)
                self.rotation.yaw = float(yaw_deg)

        specs = {
            "rear_axle_x": -1.386417,
            "rear_axle_y": 0.000002,
            "bbox_center_x": 0.029220,
            "bbox_center_y": 0.0,
            "wheel_base": 3.004647,
            "max_steer_rad": 0.980993,
            "track_width": 1.666828,
            "front_wheel_max_steer_deg": 70.0,
        }
        rear_x = specs["rear_axle_x"]

        def plan(arrival_gate_reached):
            return {
                "trackable": True,
                "planner_algorithm": "hope_sac",
                "live_closed_loop": True,
                "live_mode": "rs",
                "terminal_dock": {
                    "arrival_gate_reached": bool(arrival_gate_reached),
                },
                "states": [
                    [rear_x, 0.0, 0.0, 1, 0.0],
                    [rear_x + 0.35, 0.0, 0.0, 1, 0.0],
                    [rear_x + 0.70, 0.0, 0.0, 1, 0.0],
                ],
                "trajectory": [
                    {"target_speed_kmh": 4.0, "time_s": 0.05 * index}
                    for index in range(3)
                ],
                "target_slot": {
                    "polygon_xy": [
                        [-2.5, -2.0],
                        [3.0, -2.0],
                        [3.0, 2.0],
                        [-2.5, 2.0],
                    ]
                },
            }

        # The final sample is only 28 cm laterally away.  This fails the
        # generic 24 cm axis tolerance but is inside the verified HOPE capture
        # envelope and must brake instead of steering beyond the endpoint.
        captured_pose = Transform(x=0.70, y=-0.28)
        follower = HybridPathFollower(specs)
        follower.start(plan(True), Transform())
        command = follower.update(captured_pose, speed_kmh=0.0)
        self.assertGreater(command["throttle"], 0.0)
        self.assertNotIn("hope_terminal_capture_ready", command)
        self.assertFalse(follower.completed)

        unverified = HybridPathFollower(specs)
        unverified.start(plan(False), Transform())
        unverified_command = unverified.update(captured_pose, speed_kmh=0.0)
        self.assertGreater(unverified_command["throttle"], 0.0)
        self.assertNotIn("hope_terminal_capture_ready", unverified_command)

    def test_live_hope_straight_rs_speed_is_capped_for_carla_tracking(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self):
                self.location = Value()
                self.rotation = Value()
                self.location.x = 0.0
                self.location.y = 0.0
                self.rotation.yaw = 0.0

        specs = {
            "rear_axle_x": -1.386417,
            "rear_axle_y": 0.000002,
            "wheel_base": 3.004647,
            "max_steer_rad": 0.980993,
            "track_width": 1.666828,
            "front_wheel_max_steer_deg": 70.0,
        }
        rear_x = specs["rear_axle_x"]
        plan = {
            "trackable": True,
            "planner_algorithm": "hope_sac",
            "live_closed_loop": True,
            "live_mode": "rs",
            "states": [
                [rear_x + 0.25 * index, 0.0, 0.0, 1, 0.0]
                for index in range(25)
            ],
            "trajectory": [
                {"target_speed_kmh": 9.0, "time_s": 0.05 * index}
                for index in range(25)
            ],
            "target_slot": {"polygon_xy": []},
        }
        follower = HybridPathFollower(
            specs,
            FollowerConfig(forward_speed_kmh=4.0),
        )
        follower.start(plan, Transform())
        command = follower.update(Transform(), speed_kmh=0.0)
        self.assertAlmostEqual(
            command["planned_speed_kmh"],
            follower.config.hope_rs_straight_speed_cap_kmh,
            places=6,
        )
        self.assertAlmostEqual(
            command["hope_rs_speed_cap_kmh"],
            follower.config.hope_rs_straight_speed_cap_kmh,
            places=6,
        )

    def test_live_hope_full_lock_rs_uses_curvature_speed_cap(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self):
                self.location = Value()
                self.rotation = Value()
                self.location.x = 0.0
                self.location.y = 0.0
                self.rotation.yaw = 0.0

        max_steer = 0.980993
        specs = {
            "rear_axle_x": -1.386417,
            "rear_axle_y": 0.000002,
            "wheel_base": 3.004647,
            "max_steer_rad": max_steer,
            "track_width": 1.666828,
            "front_wheel_max_steer_deg": 70.0,
        }
        rear_x = specs["rear_axle_x"]
        plan = {
            "trackable": True,
            "planner_algorithm": "hope_sac",
            "live_closed_loop": True,
            "live_mode": "rs",
            "states": [
                [rear_x + 0.25 * index, 0.0, 0.0, 1, max_steer]
                for index in range(25)
            ],
            "trajectory": [
                {"target_speed_kmh": 9.0, "time_s": 0.05 * index}
                for index in range(25)
            ],
            "target_slot": {"polygon_xy": []},
        }
        follower = HybridPathFollower(
            specs,
            FollowerConfig(forward_speed_kmh=4.5),
        )
        follower.start(plan, Transform())
        command = follower.update(Transform(), speed_kmh=0.0)
        self.assertAlmostEqual(
            command["planned_speed_kmh"],
            follower.config.hope_rs_full_steer_speed_cap_kmh,
            places=6,
        )
        self.assertLess(
            command["planned_speed_kmh"],
            follower.config.hope_rs_straight_speed_cap_kmh,
        )

    def test_live_rs_cusp_overshoot_brakes_then_changes_gear(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self, x=0.0):
                self.location = Value()
                self.rotation = Value()
                self.location.x = float(x)
                self.location.y = 0.0
                self.rotation.yaw = 0.0

        specs = {
            "rear_axle_x": -1.386417,
            "rear_axle_y": 0.000002,
            "wheel_base": 3.004647,
            "max_steer_rad": 0.980993,
            "track_width": 1.666828,
            "front_wheel_max_steer_deg": 70.0,
        }
        rear_x = specs["rear_axle_x"]
        plan = {
            "trackable": True,
            "planner_algorithm": "hope_sac",
            "live_closed_loop": True,
            "live_mode": "rs",
            "states": [
                [rear_x, 0.0, 0.0, 1, 0.0],
                [rear_x + 1.0, 0.0, 0.0, 1, 0.0],
                [rear_x + 0.5, 0.0, 0.0, -1, 0.0],
            ],
            "target_slot": {"polygon_xy": []},
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, Transform())

        braking = follower.update(Transform(x=1.70), speed_kmh=1.0)
        self.assertEqual(braking["phase"], "RS_CUSP_BRAKE")
        self.assertEqual(braking["brake"], 1.0)
        self.assertEqual(follower.segment_index, 0)

        changed = follower.update(Transform(x=1.70), speed_kmh=0.0)
        self.assertEqual(follower.segment_index, 1)
        self.assertTrue(changed["reverse"])

    def test_live_rs_final_endpoint_overshoot_stops_for_fresh_plan(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self, x=0.0):
                self.location = Value()
                self.rotation = Value()
                self.location.x = float(x)
                self.location.y = 0.0
                self.rotation.yaw = 0.0

        specs = {
            "rear_axle_x": -1.386417,
            "rear_axle_y": 0.000002,
            "wheel_base": 3.004647,
            "max_steer_rad": 0.980993,
            "track_width": 1.666828,
            "front_wheel_max_steer_deg": 70.0,
        }
        rear_x = specs["rear_axle_x"]
        plan = {
            "trackable": True,
            "planner_algorithm": "hope_sac",
            "live_closed_loop": True,
            "live_mode": "rs",
            "states": [
                [rear_x, 0.0, 0.0, 1, 0.0],
                [rear_x + 1.0, 0.0, 0.0, 1, 0.0],
            ],
            "target_slot": {"polygon_xy": []},
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, Transform())

        braking = follower.update(Transform(x=1.45), speed_kmh=1.0)
        self.assertEqual(braking["phase"], "RS_ENDPOINT_BRAKE")
        self.assertEqual(braking["brake"], 1.0)

        replanning = follower.update(Transform(x=1.45), speed_kmh=0.0)
        self.assertEqual(replanning["phase"], "RS_ENDPOINT_REPLAN")
        self.assertTrue(follower.aborted)

    def test_live_rs_brakes_immediately_inside_safe_arrival_pose(self):
        class Value(object):
            pass

        class Transform(object):
            def __init__(self):
                self.location = Value()
                self.rotation = Value()
                self.location.x = 0.0
                self.location.y = 0.0
                self.rotation.yaw = 0.0

        specs = {
            "rear_axle_x": -1.386417,
            "rear_axle_y": 0.000002,
            "wheel_base": 3.004647,
            "max_steer_rad": 0.980993,
            "track_width": 1.666828,
            "front_wheel_max_steer_deg": 70.0,
        }
        rear_x = specs["rear_axle_x"]
        plan = {
            "trackable": True,
            "live_closed_loop": True,
            "live_mode": "rs",
            "states": [
                [rear_x - 0.25, 0.0, 0.0, 1, 0.0],
                [rear_x + 0.20, 0.0, 0.0, 1, 0.0],
            ],
            "trajectory": [
                {"target_speed_kmh": 1.0, "time_s": 0.0},
                {"target_speed_kmh": 0.5, "time_s": 0.5},
            ],
            "target_slot": {
                "polygon_xy": [
                    [-2.0, -1.5],
                    [3.0, -1.5],
                    [3.0, 1.5],
                    [-2.0, 1.5],
                ]
            },
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, Transform())
        command = follower.update(Transform(), speed_kmh=1.0)
        self.assertEqual(command["throttle"], 0.0)
        self.assertEqual(command["brake"], 1.0)
        self.assertIn("final pose reached; braking", command["status"])

    @unittest.skipUnless(os.path.isfile(CHECKPOINT), "trained HOPE checkpoint is absent")
    def test_completed_checkpoint_generates_original_hope_rs_path(self):
        worker = OriginalHopeWorkerAPI(
            CHECKPOINT,
            device="cpu",
            stochastic_candidates=0,
            max_decisions=40,
        )
        raw_env, wrapped_env, fixed_map = worker._prepare_environment(
            {
                "safety_occupancy": np.zeros((200, 200), dtype=np.uint8),
                "start_rear_pose": [-3.0, 0.0, 0.0],
                "goal_rear_pose": [3.0, 0.0, 0.0],
                "render_start_rear_pose": [-6.0, 0.5, 0.1],
                "trajectory_history": [
                    [-4.0, 0.2, 0.05],
                    [-3.5, 0.1, 0.02],
                    [-3.0, 0.0, 0.0],
                ],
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
            }
        )
        try:
            observation = wrapped_env.reset()
            self.assertEqual(observation["img"].shape, (3, 64, 64))
            self.assertEqual(len(raw_env.vehicle.trajectory), 3)
            self.assertEqual(len(raw_env.vehicle.tmp_trajectory), 1)
            from env.vehicle import State

            expected_start_box = State([-6.0, 0.5, 0.1]).create_box()
            np.testing.assert_allclose(
                np.asarray(fixed_map.start_box.coords),
                np.asarray(expected_start_box.coords),
                atol=1.0e-9,
            )
            self.assertAlmostEqual(fixed_map.start.loc.x, -3.0, places=5)
        finally:
            raw_env.close()
        result = worker.plan(
            {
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
        self.assertTrue(result["success"], result.get("metadata"))
        self.assertGreaterEqual(len(result["states"]), 2)
        self.assertGreater(result["metadata"]["rs_decisions"], 0)

        first_decision = worker.decide(
            {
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
                "decision_index": 0,
                "allow_rs": False,
                "deterministic": True,
            }
        )
        self.assertEqual(first_decision["mode"], "policy")
        self.assertFalse(first_decision["arrived"])
        self.assertGreaterEqual(len(first_decision["states"]), 2)

        rs_decision = worker.decide(
            {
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
                "decision_index": 1,
                "allow_rs": True,
                "deterministic": True,
            }
        )
        self.assertEqual(rs_decision["mode"], "rs")
        self.assertTrue(rs_decision["arrived"])
        self.assertTrue(
            rs_decision["metadata"]["rs_arrival_gate_reached"]
        )


if __name__ == "__main__":
    unittest.main()
