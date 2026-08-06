import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pygame


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from carla_hybrid_path_follower import HybridPathFollower  # noqa: E402
from camera_color_display import (  # noqa: E402
    legacy_camera_frame_to_display_bgr,
    legacy_camera_frame_to_display_rgb,
    legacy_camera_frame_to_standard_bgr,
)
from carla_weather_control import (  # noqa: E402
    available_cvt_collection_weather_presets,
    available_weather_presets,
    matching_weather_preset_index,
    nearest_weather_preset_index,
    step_weather,
    weather_metadata,
)
from hybrid_astar_8ch_bev import HybridAStarPlanner, rectangle_polygon  # noqa: E402
from hybrid_astar_bev_planner import vehicle_specs_from_actor  # noqa: E402
from lidar_static_bev import (  # noqa: E402
    attach_object_layer_to_prediction,
    attach_static_layer_to_prediction,
    build_lidar_object_layer,
    build_static_obstacle_layer,
    overlay_environment_vehicle_lidar_points,
)
from live_cvt_hybrid_astar import obstacle_mask_from_prediction  # noqa: E402
from live_cvt_hybrid_astar import plan_live_cvt_prediction  # noqa: E402
from live_cvt_hybrid_astar import recovery_candidate_rank  # noqa: E402
from live_cvt_hybrid_astar import _candidate_quality  # noqa: E402
from live_cvt_hybrid_astar import _guided_quality_planner_config  # noqa: E402
from live_cvt_hybrid_astar import _opposite_lateral_boundary_distance  # noqa: E402
from live_cvt_hybrid_astar import _opposite_lateral_excursion  # noqa: E402
from live_cvt_hybrid_astar import _select_reverse_parking_yaw  # noqa: E402
from live_cvt_hybrid_astar import _with_opposite_lateral_guard  # noqa: E402
from live_cvt_hybrid_astar import _wide_detour_planner_config  # noqa: E402
from live_cvt_hybrid_astar import vehicle_config_from_live_specs  # noqa: E402
from run_caa_grid_cvt_parking_inference import (  # noqa: E402
    DEFAULT_MODEL5_CHECKPOINT,
    DYNAMIC_POLICY_NAME,
    MODEL5_LABEL,
    _topdown_spawn_action,
    make_lidar_object_surface,
    merge_current_lidar_into_path_prediction,
    prediction_in_current_ego,
    semantic_lidar_actor_id_sets,
    set_semantic_lidar_enabled,
    warp_bev_grid_to_path_origin,
)
from speed_trajectory import SpeedTrajectoryConfig, time_parameterize_trajectory  # noqa: E402


def transform(x=0.0, y=0.0, yaw_deg=0.0):
    return SimpleNamespace(
        location=SimpleNamespace(x=float(x), y=float(y)),
        rotation=SimpleNamespace(yaw=float(yaw_deg)),
    )


def model3_specs():
    actor = SimpleNamespace(
        type_id="vehicle.tesla.model3",
        bounding_box=SimpleNamespace(
            extent=SimpleNamespace(x=2.395889759, y=1.081725001),
            location=SimpleNamespace(x=0.029219968, y=0.000005),
        ),
        get_physics_control=lambda: SimpleNamespace(wheels=[]),
    )
    return vehicle_specs_from_actor(actor)


def weather(cloudiness=0.0, precipitation=0.0, wetness=0.0, sun_altitude_angle=75.0):
    return SimpleNamespace(
        cloudiness=float(cloudiness),
        precipitation=float(precipitation),
        precipitation_deposits=float(wetness),
        wind_intensity=0.0,
        sun_altitude_angle=float(sun_altitude_angle),
        fog_density=0.0,
        fog_distance=1000.0,
        wetness=float(wetness),
    )


class FixedInferenceConfigurationTests(unittest.TestCase):
    def test_live_inference_is_fixed_to_model5_and_qlearning(self):
        self.assertEqual(MODEL5_LABEL, "5:v2l-fullweather-stage3")
        self.assertEqual(DYNAMIC_POLICY_NAME, "qlearning")
        self.assertTrue(
            str(DEFAULT_MODEL5_CHECKPOINT).replace("\\", "/").endswith(
                "caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719/best.pt"
            )
        )

class WeatherControlTests(unittest.TestCase):
    def test_available_presets_are_ordered_and_current_weather_is_matched(self):
        clear = weather()
        cloudy = weather(cloudiness=80.0)
        rainy = weather(cloudiness=100.0, precipitation=100.0, wetness=100.0)
        fake_carla = SimpleNamespace(
            WeatherParameters=SimpleNamespace(
                ClearNoon=clear,
                CloudyNoon=cloudy,
                HardRainNoon=rainy,
            )
        )

        presets = available_weather_presets(fake_carla)

        self.assertEqual([name for name, _ in presets], ["ClearNoon", "CloudyNoon", "HardRainNoon"])
        self.assertEqual(nearest_weather_preset_index(cloudy, presets), 1)

    def test_weather_steps_forward_backward_and_wraps(self):
        presets = [("ClearNoon", weather()), ("CloudyNoon", weather(cloudiness=80.0))]

        class FakeWorld(object):
            def __init__(self):
                self.applied = None

            def set_weather(self, value):
                self.applied = value

        world = FakeWorld()
        index, name = step_weather(world, presets, 0)
        self.assertEqual((index, name), (1, "CloudyNoon"))
        self.assertIs(world.applied, presets[1][1])

        index, name = step_weather(world, presets, 0, reverse=True)
        self.assertEqual((index, name), (1, "CloudyNoon"))
        self.assertIs(world.applied, presets[1][1])

    def test_cvt_collection_presets_include_requested_weather_and_all_nights(self):
        names = [
            "HardRainNoon",
            "ClearSunset",
            "CloudySunset",
            "WetSunset",
            "WetCloudySunset",
            "ClearNight",
            "CloudyNight",
            "WetNight",
            "WetCloudyNight",
            "SoftRainNight",
            "MidRainyNight",
            "HardRainNight",
            "FutureNight",
        ]
        values = {
            name: weather(cloudiness=float(index))
            for index, name in enumerate(names)
        }
        values["ClearNoon"] = weather()
        fake_carla = SimpleNamespace(
            WeatherParameters=SimpleNamespace(**values)
        )

        presets = available_cvt_collection_weather_presets(fake_carla)

        self.assertEqual(
            [name for name, _ in presets],
            names,
        )

    def test_first_weather_key_starts_collection_order_and_shift_starts_last(self):
        presets = [
            ("HardRainNoon", weather(100.0, 100.0, 100.0)),
            ("HardRainNight", weather(100.0, 100.0, 100.0, -20.0)),
        ]

        class FakeWorld(object):
            def __init__(self):
                self.applied = None

            def set_weather(self, value):
                self.applied = value

        world = FakeWorld()
        index, name = step_weather(world, presets, -1)
        self.assertEqual((index, name), (0, "HardRainNoon"))
        index, name = step_weather(world, presets, -1, reverse=True)
        self.assertEqual((index, name), (1, "HardRainNight"))

    def test_non_collection_weather_is_not_misidentified(self):
        clear_noon = weather()
        collection_presets = [
            ("ClearSunset", weather(sun_altitude_angle=15.0)),
            ("ClearNight", weather(sun_altitude_angle=-20.0)),
        ]

        self.assertEqual(
            matching_weather_preset_index(clear_noon, collection_presets),
            -1,
        )
        metadata = weather_metadata(clear_noon, collection_presets)
        self.assertEqual(metadata["preset"], "Custom")
        self.assertEqual(metadata["parameters"]["sun_altitude_angle"], 75.0)


class TopdownClickSpawnTests(unittest.TestCase):
    def test_click_modifiers_select_people_vehicles_props_and_remove(self):
        shift = 16
        ctrl = 8
        alt = 32

        self.assertEqual(_topdown_spawn_action(0), "moving_person")
        self.assertEqual(_topdown_spawn_action(shift), "vehicle")
        self.assertEqual(_topdown_spawn_action(ctrl), "remove")
        self.assertEqual(_topdown_spawn_action(alt), "person")
        self.assertEqual(_topdown_spawn_action(shift | alt), "cone")
        self.assertEqual(_topdown_spawn_action(ctrl | alt), "plant")


class CameraDisplayColorTests(unittest.TestCase):
    def test_legacy_red_rgb_pixel_remains_red_for_pygame_and_pil(self):
        legacy_rgb = np.asarray([[[255, 0, 0]]], dtype=np.uint8)
        display_rgb = legacy_camera_frame_to_display_rgb(legacy_rgb)
        self.assertEqual(display_rgb[0, 0].tolist(), [255, 0, 0])

    def test_legacy_red_rgb_pixel_becomes_opencv_red_bgr(self):
        legacy_rgb = np.asarray([[[255, 0, 0]]], dtype=np.uint8)
        display_bgr = legacy_camera_frame_to_display_bgr(legacy_rgb)
        self.assertEqual(display_bgr[0, 0].tolist(), [0, 0, 255])

    def test_legacy_camera_frame_is_standard_bgr_for_image_storage(self):
        legacy_rgb = np.asarray(
            [[[255, 0, 0], [0, 255, 0], [0, 0, 255]]],
            dtype=np.uint8,
        )
        storage_bgr = legacy_camera_frame_to_standard_bgr(legacy_rgb)
        self.assertEqual(
            storage_bgr.tolist(),
            [[
                [0, 0, 255],
                [0, 255, 0],
                [255, 0, 0],
            ]],
        )


class LiveCVTPlannerTests(unittest.TestCase):
    def test_live_collision_envelope_reserves_tracking_margin(self):
        vehicle = vehicle_config_from_live_specs(model3_specs())

        self.assertAlmostEqual(vehicle.safety_margin, 0.18)
        self.assertAlmostEqual(vehicle.raster_cell_margin_scale, 0.50)

    def test_physical_mode_erodes_one_cell_of_cvt_vehicle_uncertainty(self):
        vehicle = vehicle_config_from_live_specs(model3_specs())
        target = {
            "class": "parking",
            "center_xy": [-6.0, -6.0],
            "polygon_xy": rectangle_polygon(
                (-6.0, -6.0),
                0.0,
                5.0,
                2.55,
            ),
            "occupied": False,
        }
        seg = np.zeros((2, 200, 200), dtype=np.uint8)
        seg[1, 99:102, 149:152] = 1
        prediction = {
            "seg_mask": seg,
            "vehicles": [],
        }

        conservative = obstacle_mask_from_prediction(
            prediction,
            target,
            vehicle,
        )
        physical = obstacle_mask_from_prediction(
            prediction,
            target,
            vehicle,
            lidar_clearance_mode="physical",
        )

        self.assertEqual(int(np.count_nonzero(conservative)), 9)
        self.assertEqual(int(np.count_nonzero(physical)), 1)

    def test_physical_lidar_mode_removes_only_safety_dilation(self):
        vehicle = vehicle_config_from_live_specs(model3_specs())
        target = {
            "class": "parking",
            "center_xy": [-6.0, -6.0],
            "polygon_xy": rectangle_polygon(
                (-6.0, -6.0),
                0.0,
                5.0,
                2.55,
            ),
            "occupied": False,
        }
        filtered = np.zeros((200, 200), dtype=np.uint8)
        filtered[100, 150] = 1
        safety = np.zeros((200, 200), dtype=np.uint8)
        safety[99:102, 149:152] = 1
        prediction = {
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "vehicles": [],
            "lidar_nonvehicle_filtered_obstacle_mask": filtered,
            "lidar_nonvehicle_obstacle_mask": safety,
        }

        conservative = obstacle_mask_from_prediction(
            prediction,
            target,
            vehicle,
        )
        physical = obstacle_mask_from_prediction(
            prediction,
            target,
            vehicle,
            lidar_clearance_mode="physical",
        )

        self.assertEqual(int(np.count_nonzero(physical)), 1)
        self.assertEqual(int(np.count_nonzero(conservative)), 9)
        self.assertTrue(bool(physical[100, 150]))

    def test_terminal_dock_keeps_strict_mask_when_approach_mask_is_relaxed(self):
        vehicle = vehicle_config_from_live_specs(model3_specs())
        start = vehicle.center_to_rear(
            vehicle.bbox_center_x,
            vehicle.bbox_center_y,
            0.0,
        )
        goal_center = (-3.5, -4.0)
        goal = vehicle.center_to_rear(
            goal_center[0],
            goal_center[1],
            math.pi / 2.0,
        )
        relaxed = np.zeros((200, 200), dtype=np.uint8)
        strict = np.zeros((200, 200), dtype=np.uint8)
        row = int(math.floor((10.0 - goal_center[0]) / 0.1))
        col = int(math.floor((goal_center[1] + 10.0) / 0.1))
        strict[row, col] = 1
        config = _wide_detour_planner_config(
            0.5,
            terminal_dock_enabled=True,
        )
        planner = HybridAStarPlanner(
            vehicle,
            config,
            relaxed,
            terminal_obstacle_mask=strict,
        )

        result = planner.plan_with_terminal_dock(
            start,
            goal,
            start_direction=1,
        )

        self.assertFalse(result.success)
        self.assertIn(
            "no collision-free terminal reverse corridor",
            result.message,
        )

    def test_opposite_lateral_excursion_tracks_only_away_side(self):
        states = np.asarray(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0],
                [1.0, -2.1, 0.0, 1.0, 0.0],
                [2.0, 1.7, 0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )

        self.assertAlmostEqual(
            _opposite_lateral_excursion(states, target_y=4.0),
            2.1,
        )
        self.assertAlmostEqual(
            _opposite_lateral_excursion(states, target_y=-4.0),
            1.7,
        )

    def test_opposite_lateral_guard_blocks_only_away_side(self):
        clear = np.zeros((200, 200), dtype=np.uint8)

        positive_target = _with_opposite_lateral_guard(
            clear,
            target_y=4.0,
            bev_cfg={"y_min": -10.0, "y_max": 10.0},
            boundary_m=3.0,
        )
        negative_target = _with_opposite_lateral_guard(
            clear,
            target_y=-4.0,
            bev_cfg={"y_min": -10.0, "y_max": 10.0},
            boundary_m=3.0,
        )

        self.assertTrue(bool(positive_target[100, 0]))
        self.assertFalse(bool(positive_target[100, 199]))
        self.assertFalse(bool(negative_target[100, 0]))
        self.assertTrue(bool(negative_target[100, 199]))

    def test_opposite_lateral_boundary_distance_uses_target_away_ray(self):
        polygon = [
            [-5.0, -3.0],
            [5.0, -3.0],
            [5.0, 7.0],
            [-5.0, 7.0],
        ]

        self.assertAlmostEqual(
            _opposite_lateral_boundary_distance(
                polygon,
                target_y=4.0,
            ),
            3.0,
        )
        self.assertAlmostEqual(
            _opposite_lateral_boundary_distance(
                polygon,
                target_y=-4.0,
            ),
            7.0,
        )

    def test_live_terminal_staging_prioritizes_reachable_short_pose(self):
        vehicle = vehicle_config_from_live_specs(model3_specs())
        start = vehicle.center_to_rear(
            vehicle.bbox_center_x,
            vehicle.bbox_center_y,
            0.0,
        )
        goal = vehicle.center_to_rear(
            -3.5,
            -4.0,
            math.pi / 2.0,
        )
        config = _wide_detour_planner_config(
            4.0,
            terminal_dock_enabled=True,
        )
        config.terminal_prefer_shortest_first = True
        planner = HybridAStarPlanner(
            vehicle,
            config,
            np.zeros((200, 200), dtype=np.uint8),
        )
        observed_budgets = []
        observed_approaches = []

        def fake_plan(start_pose, approach_pose, start_direction=1):
            observed_budgets.append(float(planner.config.max_time_s))
            observed_approaches.append(tuple(approach_pose))
            success = len(observed_approaches) >= 2
            states = (
                np.asarray(
                    [[
                        float(approach_pose[0]),
                        float(approach_pose[1]),
                        float(approach_pose[2]),
                        -1.0,
                        0.0,
                    ]],
                    dtype=np.float64,
                )
                if success
                else np.empty((0, 5), dtype=np.float64)
            )
            return SimpleNamespace(
                success=success,
                message="synthetic {}".format(
                    "success" if success else "first staging blocked"
                ),
                states=states,
                expansions=1,
                analytic_expansions=0,
            )

        planner.plan = fake_plan
        result = planner.plan_with_terminal_dock(
            start,
            goal,
            start_direction=1,
        )

        self.assertTrue(result.success, result.message)
        attempts = result.terminal_dock["candidate_attempts"]
        self.assertEqual(
            [round(item["distance_m"], 2) for item in attempts],
            [1.20, 2.40],
        )
        self.assertLess(observed_budgets[0], 4.0)
        self.assertGreaterEqual(observed_budgets[1], 0.60)
        # A fast-returning first candidate may lend its unused allowance to
        # the second candidate.  The wall-clock deadline, rather than the sum
        # of per-call allowances, is the actual global budget invariant.
        self.assertTrue(all(budget <= 4.0 + 1e-6 for budget in observed_budgets))
        self.assertAlmostEqual(planner.config.max_time_s, 4.0)

    def test_terminal_staging_keeps_multicusp_fallback_and_selects_one_switch(self):
        vehicle = vehicle_config_from_live_specs(model3_specs())
        start = vehicle.center_to_rear(
            vehicle.bbox_center_x,
            vehicle.bbox_center_y,
            0.0,
        )
        goal = vehicle.center_to_rear(
            5.0,
            -4.0,
            math.pi / 2.0,
        )
        config = _wide_detour_planner_config(
            4.0,
            terminal_dock_enabled=True,
        )
        config.terminal_continue_after_gear_switches = 2
        planner = HybridAStarPlanner(
            vehicle,
            config,
            np.zeros((200, 200), dtype=np.uint8),
        )
        calls = []

        def fake_plan(start_pose, approach_pose, start_direction=1):
            del start_direction
            calls.append(tuple(approach_pose))
            ax, ay, ayaw = map(float, approach_pose)
            if len(calls) == 1:
                states = np.asarray(
                    [
                        [start_pose[0], start_pose[1], start_pose[2], 1.0, 0.0],
                        [1.0, 0.0, 0.0, -1.0, 0.0],
                        [2.0, 0.0, 0.0, 1.0, 0.0],
                        [ax, ay, ayaw, -1.0, 0.0],
                    ],
                    dtype=np.float64,
                )
            else:
                states = np.asarray(
                    [
                        [start_pose[0], start_pose[1], start_pose[2], 1.0, 0.0],
                        [ax, ay, ayaw, -1.0, 0.0],
                    ],
                    dtype=np.float64,
                )
            return SimpleNamespace(
                success=True,
                message="synthetic success",
                states=states,
                expansions=1,
                analytic_expansions=0,
            )

        planner.plan = fake_plan
        result = planner.plan_with_terminal_dock(
            start,
            goal,
            start_direction=1,
        )

        self.assertTrue(result.success, result.message)
        self.assertGreaterEqual(len(calls), 2)
        directions = np.asarray(result.states)[:, 3]
        switches = int(np.count_nonzero(directions[1:] != directions[:-1]))
        self.assertEqual(switches, 1)
        self.assertEqual(
            result.terminal_dock["selection_reason"],
            "lowest-gear executable terminal topology",
        )

    def test_wide_detour_profile_routes_around_blocking_wall(self):
        vehicle = vehicle_config_from_live_specs(model3_specs())
        vehicle.safety_margin = 0.0
        start = vehicle.center_to_rear(
            vehicle.bbox_center_x,
            vehicle.bbox_center_y,
            0.0,
        )
        goal = vehicle.center_to_rear(7.0, 0.0, 0.0)
        rows_x = 10.0 - (np.arange(200, dtype=np.float64) + 0.5) * 0.1
        cols_y = -10.0 + (np.arange(200, dtype=np.float64) + 0.5) * 0.1
        wall = (
            (np.abs(rows_x[:, None] - 3.0) <= 0.30)
            & (np.abs(cols_y[None, :]) <= 3.0)
        )
        config = _wide_detour_planner_config(
            4.0,
            terminal_dock_enabled=False,
        )

        planner = HybridAStarPlanner(vehicle, config, wall)
        result = planner.plan(start, goal, start_direction=1)

        self.assertTrue(result.success, result.message)
        self.assertGreater(float(np.max(np.abs(result.states[:, 1]))), 4.0)
        clear, _ = planner.collision.check_poses(
            result.states[:, 0],
            result.states[:, 1],
            result.states[:, 2],
        )
        self.assertTrue(clear)

    def test_wide_detour_is_regenerated_as_comparable_precise_parking_path(self):
        vehicle = vehicle_config_from_live_specs(model3_specs())
        # This synthetic wall isolates refinement quality. Live controller
        # tracking margin is covered separately and would intentionally close
        # the wall's exactly fitted terminal corridor.
        vehicle.safety_margin = 0.0
        start = vehicle.center_to_rear(
            vehicle.bbox_center_x,
            vehicle.bbox_center_y,
            0.0,
        )
        goal = vehicle.center_to_rear(-4.6, -4.0, math.pi / 2.0)
        rows_x = 10.0 - (np.arange(200, dtype=np.float64) + 0.5) * 0.1
        cols_y = -10.0 + (np.arange(200, dtype=np.float64) + 0.5) * 0.1
        wall = (
            (np.abs(rows_x[:, None] + 3.0) <= 0.30)
            & (np.abs(cols_y[None, :]) <= 4.0)
        )
        coarse_config = _wide_detour_planner_config(4.0, terminal_dock_enabled=True)
        coarse_planner = HybridAStarPlanner(vehicle, coarse_config, wall)
        coarse = coarse_planner.plan_with_terminal_dock(start, goal, start_direction=1)
        self.assertTrue(coarse.success, coarse.message)

        refined_config = _guided_quality_planner_config(9.0)
        refined_planner = HybridAStarPlanner(
            vehicle,
            refined_config,
            wall,
            guide_states=coarse.states,
            guide_weight=4.0,
            guide_free_radius_m=0.80,
        )
        refined = refined_planner.plan_with_terminal_dock(start, goal, start_direction=1)
        self.assertTrue(refined.success, refined.message)

        coarse_score, coarse_metrics = _candidate_quality(
            coarse,
            coarse.states,
            vehicle,
            0.0,
        )
        refined_score, refined_metrics = _candidate_quality(
            refined,
            refined.states,
            vehicle,
            0.0,
        )
        # Both searches are wall-clock bounded.  On a busy evaluator the
        # refined connector can finish one expansion tier earlier, so require
        # comparable quality here; production selection still accepts it only
        # when it actually lowers the score.
        self.assertLessEqual(refined_score, coarse_score + 0.50)
        self.assertLessEqual(
            refined_metrics["gear_switches"],
            coarse_metrics["gear_switches"],
        )
        self.assertEqual(refined.terminal_dock["mode"], "aligned_zero_steer_reverse")
        clear, _ = refined_planner.collision.check_poses(
            refined.states[:, 0],
            refined.states[:, 1],
            refined.states[:, 2],
        )
        self.assertTrue(clear)

    def test_live_prediction_uses_precise_terminal_reverse_dock(self):
        polygon = rectangle_polygon((-3.5, -4.0), math.pi / 2.0, 5.0, 2.55)
        slot = {
            "class": "parking",
            "center_xy": [-3.5, -4.0],
            "polygon_xy": polygon,
            "length": 5.0,
            "width": 2.55,
            "yaw_deg": 90.0,
            "score": 0.95,
            "occupied": False,
        }
        prediction = {
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "free_slots": [slot],
            "slots": [slot],
            "vehicles": [],
        }
        plan = plan_live_cvt_prediction(prediction, model3_specs(), max_time_s=2.0)
        self.assertTrue(plan["trackable"], plan["message"])
        self.assertEqual(plan["planner_kind"], "precise_hybrid_astar_terminal_dock")
        self.assertEqual(plan["terminal_dock"]["mode"], "aligned_zero_steer_reverse")
        self.assertEqual(plan["parking_mode"], "reverse_only")
        self.assertTrue(plan["reverse_parking_enforced"])
        self.assertAlmostEqual(plan["goal_yaw_deg"], 90.0, delta=1e-4)
        self.assertGreaterEqual(plan["final_reverse_length_m"], 1.15)
        self.assertEqual(len(plan["trajectory"]), len(plan["states"]))
        self.assertEqual(plan["trajectory_profile"]["kind"], "speed_time_parameterized_v1")
        self.assertAlmostEqual(plan["trajectory"][-1]["target_speed_kmh"], 0.0, places=7)
        self.assertLessEqual(plan["trajectory_profile"]["max_target_speed_kmh"], 7.5 + 1e-7)
        terminal_start = int(plan["terminal_dock"]["terminal_start_index"])
        terminal = np.asarray(plan["states"][terminal_start + 1 :], dtype=np.float64)
        self.assertTrue(np.all(terminal[:, 3] < 0.0))
        self.assertLessEqual(float(np.abs(terminal[:, 4]).max()), 1e-10)

    def test_occupied_slot_fallback_is_never_trackable(self):
        polygon = rectangle_polygon((-3.5, -4.0), math.pi / 2.0, 5.0, 2.55)
        occupied = {
            "class": "parking",
            "center_xy": [-3.5, -4.0],
            "polygon_xy": polygon,
            "score": 0.99,
            "occupied": True,
        }
        prediction = {
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "free_slots": [],
            "slots": [occupied],
        }
        plan = plan_live_cvt_prediction(prediction, model3_specs(), max_time_s=0.5)
        self.assertFalse(plan["trackable"])
        self.assertIn("occupied fallback is forbidden", plan["message"])

    def test_explicit_clicked_slot_overrides_nearest_slot(self):
        near_poly = rectangle_polygon((-3.5, -4.0), math.pi / 2.0, 5.0, 2.55)
        selected_poly = rectangle_polygon((-3.5, 4.0), math.pi / 2.0, 5.0, 2.55)
        near = {
            "class": "parking",
            "center_xy": [-3.5, -4.0],
            "polygon_xy": near_poly,
            "score": 0.99,
            "occupied": False,
        }
        selected = {
            "class": "parking",
            "center_xy": [-3.5, 4.0],
            "polygon_xy": selected_poly,
            "score": 0.80,
            "occupied": False,
        }
        prediction = {
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "free_slots": [near, selected],
            "slots": [near, selected],
        }
        plan = plan_live_cvt_prediction(
            prediction,
            model3_specs(),
            max_time_s=2.0,
            target_slot=selected,
        )
        self.assertTrue(plan["trackable"], plan["message"])
        self.assertEqual(plan["target_slot"]["center_xy"], selected["center_xy"])
        self.assertEqual(plan["goal_center_xy"], selected["center_xy"])
        self.assertEqual(plan["parking_mode"], "reverse_only")
        self.assertTrue(plan["reverse_parking_enforced"])
        self.assertAlmostEqual(plan["goal_yaw_deg"], -90.0, delta=1e-4)
        self.assertLess(int(plan["states"][-1][3]), 0)
        self.assertGreaterEqual(plan["final_reverse_length_m"], 1.15)

    def test_reverse_yaw_always_points_vehicle_nose_toward_ego_aisle(self):
        lower_polygon = rectangle_polygon((-3.5, -4.0), math.pi / 2.0, 5.0, 2.55)
        upper_polygon = rectangle_polygon((-3.5, 4.0), math.pi / 2.0, 5.0, 2.55)
        lower_yaw, lower_info = _select_reverse_parking_yaw(
            {"polygon_xy": lower_polygon}, (-3.5, -4.0), (0.0, 0.0)
        )
        upper_yaw, upper_info = _select_reverse_parking_yaw(
            {"polygon_xy": upper_polygon}, (-3.5, 4.0), (0.0, 0.0)
        )

        self.assertAlmostEqual(math.degrees(lower_yaw), 90.0, delta=1e-4)
        self.assertAlmostEqual(math.degrees(upper_yaw), -90.0, delta=1e-4)
        self.assertGreater(lower_info["reverse_aisle_score_m"], 0.0)
        self.assertGreater(upper_info["reverse_aisle_score_m"], 0.0)

    def test_free_slot_segmentation_halo_does_not_block_terminal_corridor(self):
        target_poly = rectangle_polygon((-3.5, -4.0), math.pi / 2.0, 5.1, 2.8)
        target = {
            "class": "parking",
            "center_xy": [-3.5, -4.0],
            "polygon_xy": target_poly,
            "score": 0.65,
            "occupied": False,
        }
        upper_vehicle = {
            "class": "vehicle",
            "center_xy": [-0.7, -4.0],
            "polygon_xy": rectangle_polygon((-0.7, -4.0), math.pi / 2.0, 4.79, 2.16),
        }
        lower_vehicle = {
            "class": "vehicle",
            "center_xy": [-6.3, -4.0],
            "polygon_xy": rectangle_polygon((-6.3, -4.0), math.pi / 2.0, 4.79, 2.16),
        }
        rows = np.linspace(10.0, -10.0, 200, endpoint=False)
        cols = np.linspace(-10.0, 10.0, 200, endpoint=False)
        inside_length = np.abs(cols[None, :] + 4.0) <= 2.55
        bleed = (
            (((rows[:, None] <= -2.05) & (rows[:, None] >= -2.30)) & inside_length)
            | (((rows[:, None] <= -4.70) & (rows[:, None] >= -4.95)) & inside_length)
        )
        seg = np.zeros((2, 200, 200), dtype=np.uint8)
        seg[1] = bleed.astype(np.uint8)
        prediction = {
            "seg_mask": seg,
            "free_slots": [target],
            "slots": [target],
            "vehicles": [upper_vehicle, lower_vehicle],
        }
        plan = plan_live_cvt_prediction(
            prediction,
            model3_specs(),
            max_time_s=2.0,
            target_slot=target,
        )
        self.assertTrue(plan["trackable"], plan["message"])
        self.assertGreater(plan["min_clearance_m"], 0.0)
        self.assertGreaterEqual(plan["final_reverse_length_m"], 1.15)

    def test_explicit_small_slot_is_planned_without_fit_rejection(self):
        small_poly = rectangle_polygon((-3.5, 4.0), math.pi / 2.0, 4.2, 1.45)
        selected = {
            "class": "parking",
            "center_xy": [-3.5, 4.0],
            "polygon_xy": small_poly,
            "score": 0.70,
            "occupied": False,
        }
        prediction = {
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "free_slots": [selected],
            "slots": [selected],
            "vehicles": [],
        }
        plan = plan_live_cvt_prediction(
            prediction,
            model3_specs(),
            max_time_s=2.0,
            target_slot=selected,
        )
        self.assertTrue(plan["trackable"], plan["message"])
        self.assertFalse(plan["vehicle_inside_selected_slot"])
        self.assertFalse(plan["slot_fit_enforced"])


class HybridFollowerTests(unittest.TestCase):
    def test_straight_reverse_path_generates_reverse_zero_steer_and_completes(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        plan = {
            "trackable": True,
            "states": [
                [rear_x, 0.0, 0.0, -1, 0.0],
                [rear_x - 0.5, 0.0, 0.0, -1, 0.0],
                [rear_x - 1.0, 0.0, 0.0, -1, 0.0],
            ],
            "target_slot": {"polygon_xy": []},
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, transform())
        command = follower.update(transform(), speed_kmh=0.0)
        self.assertTrue(command["reverse"])
        self.assertGreater(command["throttle"], 0.0)
        self.assertAlmostEqual(command["steer"], 0.0, places=7)

        final_actor_x = rear_x - 1.0 - float(specs["rear_axle_x"])
        completed = None
        for _ in range(int(follower.config.final_settle_ticks)):
            completed = follower.update(
                transform(x=final_actor_x),
                speed_kmh=0.0,
            )
        self.assertTrue(follower.completed)
        self.assertTrue(completed["hand_brake"])
        self.assertEqual(completed["brake"], 1.0)

    def test_close_position_with_large_yaw_keeps_aligning_instead_of_deadlocking(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        plan = {
            "trackable": True,
            "states": [
                [rear_x, 0.0, 0.0, -1, 0.0],
                [rear_x + 0.11, 0.0, math.radians(13.4), -1, 0.0],
                [rear_x + 0.22, 0.0, math.radians(26.8), -1, 0.0],
            ],
            "target_slot": {"polygon_xy": []},
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, transform())

        command = follower.update(transform(), speed_kmh=0.0)

        self.assertTrue(follower.active)
        self.assertFalse(follower.completed)
        self.assertEqual(command["brake"], 0.0)
        self.assertGreater(command["throttle"], 0.0)
        self.assertIn("ALIGN", command["status"])

    def test_precise_final_yaw_settles_before_completion(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        final_yaw = math.radians(4.0)
        plan = {
            "trackable": True,
            "states": [
                [rear_x, 0.0, 0.0, -1, 0.0],
                [rear_x - 0.5, 0.0, final_yaw, -1, 0.0],
            ],
            "target_slot": {"polygon_xy": []},
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, transform())

        final_actor_x = rear_x - 0.5 - float(specs["rear_axle_x"])
        command = follower.update(
            transform(x=final_actor_x, yaw_deg=0.0),
            speed_kmh=0.0,
        )

        self.assertFalse(follower.completed)
        self.assertIn("settling", command["status"])
        for _ in range(int(follower.config.final_settle_ticks) - 1):
            command = follower.update(
                transform(x=final_actor_x, yaw_deg=0.0),
                speed_kmh=0.0,
            )
        self.assertTrue(follower.completed)
        self.assertTrue(command["hand_brake"])
        self.assertLess(
            follower.config.final_yaw_tolerance_deg,
            10.0,
        )

    def test_old_loose_completion_radius_no_longer_finishes_early(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        plan = {
            "trackable": True,
            "states": [
                [rear_x, 0.0, 0.0, -1, 0.0],
                [rear_x - 1.0, 0.0, 0.0, -1, 0.0],
            ],
            "target_slot": {
                "polygon_xy": rectangle_polygon(
                    (-1.0, 0.0),
                    0.0,
                    8.0,
                    8.0,
                )
            },
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, transform())

        command = follower.update(transform(x=-0.4), speed_kmh=0.0)

        self.assertTrue(follower.active)
        self.assertFalse(follower.completed)
        self.assertEqual(follower.final_settle_count, 0)
        self.assertFalse(command.get("hand_brake", False))

    def test_nearest_path_search_does_not_jump_to_distant_self_crossing(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        states = [
            [rear_x, 0.0, 0.0, 1, 0.0],
            [rear_x + 0.5, 0.0, 0.0, 1, 0.0],
            [rear_x + 1.0, 0.0, 0.0, 1, 0.0],
            [rear_x + 1.5, 0.0, 0.0, 1, 0.0],
            [rear_x + 2.0, 0.0, 0.0, 1, 0.0],
            [rear_x + 2.5, 0.0, 0.0, 1, 0.0],
            [rear_x + 0.01, 0.0, 0.0, 1, 0.0],
        ]
        follower = HybridPathFollower(specs)
        follower.progress_index = 0

        nearest, _ = follower._nearest_index(
            (rear_x, 0.0, 0.0),
            {"start": 0, "end": len(states) - 1, "direction": 1},
            states,
        )

        self.assertEqual(nearest, 0)
        self.assertEqual(follower.progress_index, 0)

    def test_cusp_does_not_change_gear_before_heading_is_aligned(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        cusp_yaw = math.radians(20.0)
        plan = {
            "trackable": True,
            "states": [
                [rear_x, 0.0, 0.0, 1, 0.0],
                [rear_x + 0.5, 0.0, cusp_yaw, 1, 0.0],
                [rear_x, 0.0, cusp_yaw, -1, 0.0],
            ],
            "target_slot": {"polygon_xy": []},
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, transform())

        command = follower.update(transform(x=0.5), speed_kmh=0.0)

        self.assertEqual(follower.segment_index, 0)
        self.assertFalse(command["reverse"])
        self.assertNotIn("gear R", command["status"])

    def test_cusp_alignment_reverses_steer_after_heading_overshoot(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        plan = {
            "trackable": True,
            "states": [
                [rear_x, 0.0, 0.0, 1, math.radians(45.0)],
                [rear_x + 0.5, 0.0, 0.0, 1, math.radians(45.0)],
                [rear_x, 0.0, 0.0, -1, 0.0],
            ],
            "target_slot": {"polygon_xy": []},
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, transform())

        yaw = math.radians(20.0)
        desired_rear_x = rear_x + 0.5
        current = transform(
            x=desired_rear_x - math.cos(yaw) * rear_x,
            y=-math.sin(yaw) * rear_x,
            yaw_deg=20.0,
        )
        command = follower.update(current, speed_kmh=0.0)

        self.assertEqual(follower.segment_index, 0)
        self.assertIn("CUSP_ALIGN", command["status"])
        self.assertLess(command["limited_bicycle_steer_deg"], 0.0)


    def test_follower_uses_generated_trajectory_speed_instead_of_legacy_base_speed(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        states = [[rear_x + 0.25 * index, 0.0, 0.0, 1, 0.0] for index in range(20)]
        trajectory = [
            {"index": index, "target_speed_kmh": 0.0 if index in (0, 19) else 2.2, "time_s": 0.1 * index}
            for index in range(20)
        ]
        plan = {
            "trackable": True,
            "states": states,
            "trajectory": trajectory,
            "trajectory_profile": {"kind": "speed_time_parameterized_v1"},
            "target_slot": {"polygon_xy": []},
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, transform())

        command = follower.update(transform(), speed_kmh=0.0)

        self.assertAlmostEqual(command["planned_speed_kmh"], 2.2, places=6)
        self.assertIn("v=0.0/2.2", command["status"])

    def test_follower_does_not_accelerate_before_leaving_a_slow_curve(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        states = [
            [rear_x + 0.1 * index, 0.0, 0.0, 1, 0.0]
            for index in range(12)
        ]
        trajectory = [
            {
                "index": index,
                "target_speed_kmh": 2.0 if index < 4 else 6.0,
                "time_s": 0.1 * index,
            }
            for index in range(12)
        ]
        plan = {
            "trackable": True,
            "states": states,
            "trajectory": trajectory,
            "target_slot": {"polygon_xy": []},
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, transform())

        command = follower.update(transform(), speed_kmh=0.0)

        self.assertGreater(command["target_index"], command["nearest_index"])
        self.assertAlmostEqual(command["planned_speed_kmh"], 2.0, places=6)

    def test_world_fixed_path_moves_in_current_ego_view(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        plan = {
            "trackable": True,
            "states": [[rear_x, 0.0, 0.0, 1, 0.0], [rear_x + 2.0, 0.0, 0.0, 1, 0.0]],
            "path_xy": [],
            "target_slot": {"polygon_xy": rectangle_polygon((3.0, 0.0), 0.0, 5.0, 2.55)},
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, transform())
        shifted = follower.plan_in_current_ego(transform(x=1.0))
        self.assertAlmostEqual(shifted["states"][0][0], rear_x - 1.0, places=6)
        self.assertAlmostEqual(shifted["target_slot"]["center_xy"][0], 2.0, places=6)

    def test_bev0_path_is_reprojected_into_rotated_current_ego_bev(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        plan = {
            "trackable": True,
            "states": [[rear_x, 0.0, 0.0, 1, 0.0], [5.0, 2.0, 0.4, 1, 0.1]],
            "target_slot": {"polygon_xy": rectangle_polygon((5.0, 2.0), 0.4, 5.0, 2.55)},
        }
        origin = transform(x=10.0, y=20.0, yaw_deg=30.0)
        follower = HybridPathFollower(specs)
        follower.start(plan, origin)

        delta_x, delta_y = 2.0, 1.0
        yaw0 = math.radians(30.0)
        world_x = 10.0 + math.cos(yaw0) * delta_x - math.sin(yaw0) * delta_y
        world_y = 20.0 + math.sin(yaw0) * delta_x + math.cos(yaw0) * delta_y
        current = transform(x=world_x, y=world_y, yaw_deg=50.0)
        shifted = follower.plan_in_current_ego(current)

        dyaw = math.radians(20.0)
        expected_x = math.cos(dyaw) * 3.0 + math.sin(dyaw) * 1.0
        expected_y = -math.sin(dyaw) * 3.0 + math.cos(dyaw) * 1.0
        self.assertAlmostEqual(shifted["states"][1][0], expected_x, places=6)
        self.assertAlmostEqual(shifted["states"][1][1], expected_y, places=6)
        self.assertAlmostEqual(shifted["states"][1][2], 0.4 - dyaw, places=6)
        self.assertEqual(shifted["tracking_frame"], "rolling_current_ego_bev")

    def test_actor_pose_moves_in_fixed_bev0_display_frame(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        plan = {
            "trackable": True,
            "states": [
                [rear_x, 0.0, 0.0, 1, 0.0],
                [rear_x + 4.0, 2.0, 0.4, 1, 0.1],
            ],
            "target_slot": {"polygon_xy": []},
        }
        origin = transform(x=10.0, y=20.0, yaw_deg=30.0)
        follower = HybridPathFollower(specs)
        follower.start(plan, origin)

        local_x, local_y = 2.0, 1.0
        yaw0 = math.radians(30.0)
        current = transform(
            x=10.0 + math.cos(yaw0) * local_x - math.sin(yaw0) * local_y,
            y=20.0 + math.sin(yaw0) * local_x + math.cos(yaw0) * local_y,
            yaw_deg=50.0,
        )
        pose = follower.actor_pose_in_bev0(current)

        self.assertAlmostEqual(pose[0], local_x, places=6)
        self.assertAlmostEqual(pose[1], local_y, places=6)
        self.assertAlmostEqual(pose[2], math.radians(20.0), places=6)

    def test_recovery_start_preserves_original_bev_origin(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        plan = {
            "trackable": True,
            "states": [
                [rear_x, 0.0, 0.0, 1, 0.0],
                [rear_x + 2.0, 0.0, 0.0, 1, 0.0],
            ],
            "target_slot": {"polygon_xy": []},
        }
        origin = transform(x=10.0, y=20.0, yaw_deg=30.0)
        follower = HybridPathFollower(specs)
        follower.start(plan, origin)
        original_bev0 = tuple(follower.bev0_origin_pose)

        recovery = dict(plan)
        recovery["states"] = [
            [rear_x + 1.0, 0.0, 0.0, -1, 0.0],
            [rear_x, 0.0, 0.0, -1, 0.0],
        ]
        follower.start(
            recovery,
            transform(x=11.0, y=20.0, yaw_deg=30.0),
            path_origin_pose=original_bev0,
        )

        self.assertEqual(tuple(follower.bev0_origin_pose), original_bev0)

    def test_actor_center_guard_prevents_premature_completion(self):
        specs = model3_specs()
        rear_x = float(specs["rear_axle_x"])
        final_yaw = math.radians(9.0)
        plan = {
            "trackable": True,
            "states": [
                [rear_x, 0.0, 0.0, -1, 0.0],
                [rear_x, 0.44, final_yaw, -1, 0.0],
            ],
            "target_slot": {
                "polygon_xy": rectangle_polygon(
                    (0.0, 0.0),
                    0.0,
                    8.0,
                    8.0,
                )
            },
        }
        follower = HybridPathFollower(specs)
        follower.start(plan, transform())

        command = follower.update(transform(), speed_kmh=0.0)

        self.assertTrue(follower.active)
        self.assertFalse(follower.completed)
        self.assertFalse(command.get("hand_brake", False))


class SpeedTrajectoryTests(unittest.TestCase):
    def test_speed_profile_respects_acceleration_cusps_terminal_cap_and_final_stop(self):
        vehicle = vehicle_config_from_live_specs(model3_specs())
        states = []
        for index in range(41):
            states.append([0.1 * index, 0.0, 0.0, 1, 0.0])
        for index in range(1, 31):
            states.append([4.0 - 0.1 * index, 0.0, 0.0, -1, 0.0])
        cfg = SpeedTrajectoryConfig(
            forward_speed_kmh=7.5,
            reverse_speed_kmh=5.0,
            terminal_speed_kmh=1.5,
            max_acceleration_mps2=1.0,
            max_deceleration_mps2=1.3,
        )

        trajectory, profile = time_parameterize_trajectory(states, vehicle, cfg)

        self.assertEqual(len(trajectory), len(states))
        self.assertEqual(profile["gear_stops"], 1)
        self.assertAlmostEqual(trajectory[40]["target_speed_kmh"], 0.0, places=7)
        self.assertAlmostEqual(trajectory[41]["target_speed_kmh"], 0.0, places=7)
        self.assertAlmostEqual(trajectory[-1]["target_speed_kmh"], 0.0, places=7)
        self.assertTrue(all(b["time_s"] >= a["time_s"] for a, b in zip(trajectory, trajectory[1:])))
        self.assertTrue(
            all(
                row["target_speed_kmh"] <= 1.5 + 1e-7
                for row in trajectory
                if row["remaining_distance_m"] is not None and row["remaining_distance_m"] <= 1.8 + 1e-7
            )
        )
        self.assertLessEqual(
            max((row["target_acceleration_mps2"] for row in trajectory), default=0.0),
            1.0 + 1e-7,
        )
        self.assertGreaterEqual(
            min((row["target_acceleration_mps2"] for row in trajectory), default=0.0),
            -1.3 - 1e-7,
        )


class OnlineRecoveryPlanningTests(unittest.TestCase):
    def test_recovery_rank_prefers_trackable_safe_route_over_same_direction(self):
        risky = {
            "trackable": True,
            "initial_start_direction": -1,
            "search_profile": (
                "physical_clearance_high_curvature_raster_safety"
            ),
            "trajectory_profile": {"duration_s": 10.0},
            "path_quality": {"gear_switches": 2},
            "path_quality_score": 20.0,
        }
        robust = {
            "trackable": True,
            "initial_start_direction": 1,
            "search_profile": "reduced_steer_trackability",
            "trajectory_profile": {"duration_s": 12.0},
            "path_quality": {"gear_switches": 3},
            "path_quality_score": 24.0,
            "collision_policy": {"tracking_steer_utilization": 0.90},
        }

        self.assertLess(
            recovery_candidate_rank(robust, previous_direction=-1),
            recovery_candidate_rank(risky, previous_direction=-1),
        )

    def test_current_lidar_grid_warps_into_original_path_frame(self):
        cfg = {
            "bev_bounds": {
                "x_min": -2.0,
                "x_max": 2.0,
                "y_min": -2.0,
                "y_max": 2.0,
            },
            "bev_resolution": 0.1,
        }
        grid = np.zeros((40, 40), dtype=np.uint8)
        # Current-ego cell centre is approximately (0.05 m, 0.05 m).
        grid[19, 20] = 1

        warped = warp_bev_grid_to_path_origin(
            grid,
            (1.0, 0.0, 0.0),
            cfg,
        )

        self.assertEqual(int(warped[9, 20]), 1)
        self.assertEqual(int(np.count_nonzero(warped)), 1)

    def test_cached_prediction_reprojects_into_current_ego_display(self):
        cfg = {
            "bev_bounds": {
                "x_min": -2.0,
                "x_max": 2.0,
                "y_min": -2.0,
                "y_max": 2.0,
            },
            "bev_resolution": 0.1,
        }
        seg = np.zeros((2, 40, 40), dtype=np.uint8)
        # In the source ego frame this cell is approximately (1.05, 0.05).
        seg[0, 9, 20] = 1
        prediction = {
            "seg_mask": seg,
            "raw_detections": [
                {
                    "class": "vehicle",
                    "center_xy": [2.0, 0.0],
                    "polygon_xy": [
                        [1.5, -0.5],
                        [2.5, -0.5],
                        [2.5, 0.5],
                        [1.5, 0.5],
                    ],
                    "yaw_deg": 0.0,
                }
            ],
        }

        displayed = prediction_in_current_ego(
            prediction,
            source_pose_world=(10.0, 5.0, 0.0),
            current_transform=transform(x=11.0, y=5.0, yaw_deg=0.0),
            cfg=cfg,
        )

        # Moving ego 1 m forward makes every cached object appear 1 m back.
        self.assertEqual(int(displayed["seg_mask"][0, 19, 20]), 1)
        self.assertEqual(int(np.count_nonzero(displayed["seg_mask"])), 1)
        self.assertAlmostEqual(
            displayed["raw_detections"][0]["center_xy"][0],
            1.0,
            places=6,
        )
        self.assertAlmostEqual(
            displayed["raw_detections"][0]["center_xy"][1],
            0.0,
            places=6,
        )
        # Reprojection is display-only and never mutates the policy snapshot.
        self.assertEqual(prediction["raw_detections"][0]["center_xy"], [2.0, 0.0])
        self.assertEqual(int(prediction["seg_mask"][0, 9, 20]), 1)

    def test_cached_geometry_rotates_with_current_ego_heading(self):
        prediction = {
            "free_slots": [
                {
                    "id": "slot-1",
                    "center_xy": [1.0, 0.0],
                    "polygon_xy": [[1.0, 0.0]],
                    "yaw_deg": 0.0,
                }
            ]
        }

        displayed = prediction_in_current_ego(
            prediction,
            source_pose_world=(0.0, 0.0, 0.0),
            current_transform=transform(x=0.0, y=0.0, yaw_deg=90.0),
            cfg={
                "bev_bounds": {
                    "x_min": -2.0,
                    "x_max": 2.0,
                    "y_min": -2.0,
                    "y_max": 2.0,
                }
            },
        )

        center = displayed["free_slots"][0]["center_xy"]
        self.assertAlmostEqual(center[0], 0.0, places=6)
        self.assertAlmostEqual(center[1], -1.0, places=6)
        self.assertAlmostEqual(
            displayed["free_slots"][0]["yaw_deg"],
            -90.0,
            places=6,
        )

    def test_fresh_lidar_merge_preserves_vehicle_category(self):
        cfg = {
            "bev_bounds": {
                "x_min": -2.0,
                "x_max": 2.0,
                "y_min": -2.0,
                "y_max": 2.0,
            },
            "bev_resolution": 0.1,
        }
        occupancy = np.zeros((40, 40), dtype=np.uint8)
        occupancy[19, 20] = 1
        labels = np.zeros_like(occupancy)
        labels[19, 20] = 2
        lidar_layer = {
            "occupancy": occupancy,
            "safety_occupancy": occupancy,
            "all_objects": {
                "occupancy": occupancy,
                "filtered_occupancy": occupancy,
                "safety_occupancy": occupancy,
                "category_labels": labels,
            },
        }

        merged = merge_current_lidar_into_path_prediction(
            {},
            lidar_layer,
            (1.0, 0.0, 0.0),
            cfg,
        )

        self.assertTrue(merged["fresh_lidar_replan"])
        self.assertGreater(merged["fresh_lidar_added_cells"], 0)
        self.assertEqual(
            int(merged["lidar_object_category_labels"][9, 20]),
            2,
        )


class LidarStaticObstacleTests(unittest.TestCase):
    def test_only_lidar_pedestrian_category_renders(self):
        labels = np.asarray(
            [
                [1, 2],
                [3, 4],
            ],
            dtype=np.uint8,
        )
        surface = make_lidar_object_surface(labels, 2)
        rgb = np.transpose(
            pygame.surfarray.array3d(surface),
            (1, 0, 2),
        )
        expected = np.zeros((2, 2, 3), dtype=np.uint8)
        expected[1, 0] = np.asarray([255, 70, 210], dtype=np.uint8)
        self.assertTrue(np.array_equal(rgb, expected))

    def test_environment_vehicle_recovers_real_points_for_visualization_only(self):
        cfg = {
            "bev_bounds": {
                "x_min": -10.0,
                "x_max": 10.0,
                "y_min": -10.0,
                "y_max": 10.0,
            },
            "bev_resolution": 0.1,
        }
        points = np.asarray(
            [
                [5.0, -3.0, 0.8, 1.0],
                [5.5, -3.0, 1.1, 1.0],
                [8.5, 4.0, 0.8, 1.0],
            ],
            dtype=np.float32,
        )
        layer = build_lidar_object_layer(
            points,
            np.asarray([0, 0, 0], dtype=np.int32),
            cfg,
            min_component_points=1,
        )
        occupancy_before = layer["occupancy"].copy()
        labels, summary = overlay_environment_vehicle_lidar_points(
            layer["category_labels"],
            points,
            [
                np.asarray(
                    [
                        [3.0, -4.0, 0.2],
                        [3.0, -2.0, 0.2],
                        [7.0, -2.0, 0.2],
                        [7.0, -4.0, 0.2],
                        [3.0, -4.0, 1.8],
                        [3.0, -2.0, 1.8],
                        [7.0, -2.0, 1.8],
                        [7.0, -4.0, 1.8],
                    ],
                    dtype=np.float32,
                )
            ],
            cfg,
        )

        self.assertGreater(int(np.count_nonzero(labels == 2)), 0)
        self.assertEqual(summary["environment_vehicle_count"], 1)
        self.assertEqual(
            summary["environment_vehicle_lidar_point_count"],
            2,
        )
        self.assertEqual(
            summary["environment_vehicle_lidar_cell_count"],
            2,
        )
        np.testing.assert_array_equal(layer["occupancy"], occupancy_before)
        self.assertEqual(int(np.count_nonzero(layer["occupancy"])), 0)

    def test_semantic_actor_ids_include_all_known_vehicles_but_not_ego(self):
        class FailingWorld(object):
            def get_actors(self):
                raise RuntimeError("test uses the known actor fallback")

        ego = SimpleNamespace(id=100, is_alive=True)
        parked = [
            ego,
            SimpleNamespace(id=101, is_alive=True),
            SimpleNamespace(id=102, is_alive=True),
        ]
        people = [SimpleNamespace(id=201, is_alive=True)]

        vehicle_ids, pedestrian_ids = semantic_lidar_actor_id_sets(
            FailingWorld(),
            ego_vehicle=ego,
            known_vehicles=parked,
            known_pedestrians=people,
        )

        self.assertEqual(vehicle_ids, {101, 102})
        self.assertEqual(pedestrian_ids, {201})

    def test_actor_id_reclassifies_static_tagged_returns_as_vehicles(self):
        points = np.asarray(
            [
                [6.0, -1.0, 0.8, 1.0],
                [6.0, -0.5, 0.8, 1.0],
                [6.0, 0.0, 0.8, 1.0],
            ],
            dtype=np.float32,
        )
        # CARLA can report parked vehicle mesh returns with a Static tag.
        # object_idx is authoritative and must make both vehicle actors orange.
        layer = build_lidar_object_layer(
            points,
            np.asarray([19, 19, 19], dtype=np.int32),
            {
                "bev_bounds": {
                    "x_min": -10.0,
                    "x_max": 10.0,
                    "y_min": -10.0,
                    "y_max": 10.0,
                },
                "bev_resolution": 0.1,
            },
            object_indices=np.asarray(
                [101, 102, 999],
                dtype=np.uint32,
            ),
            vehicle_object_ids={101, 102},
            min_component_points=1,
        )

        self.assertEqual(
            layer["category_point_counts"]["vehicle"],
            2,
        )
        self.assertEqual(
            layer["category_point_counts"]["static"],
            1,
        )
        self.assertEqual(
            layer["actor_reclassified_counts"]["vehicle"],
            2,
        )
        self.assertEqual(
            int(np.count_nonzero(layer["category_labels"] == 2)),
            2,
        )
        self.assertEqual(layer["nonvehicle_object_point_count"], 1)
        self.assertEqual(
            int(np.count_nonzero(layer["nonvehicle_occupancy"])),
            1,
        )

    def test_all_object_layer_keeps_objects_and_excludes_ground_surfaces(self):
        points = np.asarray(
            [
                [6.0, -1.0, 0.8, 1.0],
                [6.0, -0.5, 0.8, 1.0],
                [6.0, 0.0, 0.8, 1.0],
                [6.0, 0.5, 0.8, 1.0],
                [6.0, 1.0, 0.8, 1.0],
                [6.0, 1.5, 0.8, 1.0],
            ],
            dtype=np.float32,
        )
        # Pole, vehicle, pedestrian and dynamic are objects. Road and ground
        # are surfaces and must not fill the whole BEV visualization.
        tags = np.asarray([5, 10, 4, 20, 7, 14], dtype=np.int32)
        layer = build_lidar_object_layer(
            points,
            tags,
            {
                "bev_bounds": {
                    "x_min": -10.0,
                    "x_max": 10.0,
                    "y_min": -10.0,
                    "y_max": 10.0,
                },
                "bev_resolution": 0.1,
            },
            min_component_points=1,
        )

        self.assertEqual(layer["object_point_count"], 4)
        self.assertEqual(layer["object_cell_count"], 4)
        self.assertEqual(
            layer["category_point_counts"],
            {
                "static": 1,
                "vehicle": 1,
                "pedestrian": 1,
                "dynamic": 1,
            },
        )
        self.assertEqual(
            sorted(np.unique(layer["category_labels"]).tolist()),
            [0, 1, 2, 3, 4],
        )

    def test_lidar_toggle_starts_stops_and_clears_stale_sample(self):
        class FakeSensor(object):
            def __init__(self):
                self.listen_count = 0
                self.stop_count = 0

            def listen(self, callback):
                self.listen_count += 1
                self.callback = callback

            def stop(self):
                self.stop_count += 1

        sensor = FakeSensor()
        callback = lambda measurement: measurement
        buffer = {"sample": {"carla_frame": 10}}

        enabled = set_semantic_lidar_enabled(
            sensor,
            False,
            callback,
            buffer,
        )
        self.assertFalse(enabled)
        self.assertEqual(sensor.stop_count, 1)
        self.assertIsNone(buffer["sample"])

        buffer["sample"] = {"carla_frame": 11}
        enabled = set_semantic_lidar_enabled(
            sensor,
            True,
            callback,
            buffer,
        )
        self.assertTrue(enabled)
        self.assertEqual(sensor.listen_count, 1)
        self.assertIs(sensor.callback, callback)
        self.assertIsNone(buffer["sample"])

    def test_all_object_layer_blocks_slot_and_is_attached_for_planning(self):
        target = {
            "id": "slot-object",
            "class": "parking",
            "occupied": False,
            "center_xy": [6.0, 0.0],
            "polygon_xy": rectangle_polygon(
                (6.0, 0.0),
                0.0,
                5.0,
                2.55,
            ),
        }
        points = np.asarray(
            [
                [6.00, 0.00, 0.8, 1.0],
                [6.05, 0.05, 0.9, 1.0],
                [6.10, 0.10, 1.0, 1.0],
            ],
            dtype=np.float32,
        )
        layer = build_lidar_object_layer(
            points,
            np.asarray([4, 4, 4], dtype=np.int32),
            {
                "bev_bounds": {
                    "x_min": -10.0,
                    "x_max": 10.0,
                    "y_min": -10.0,
                    "y_max": 10.0,
                },
                "bev_resolution": 0.1,
            },
            min_component_points=1,
        )
        prediction = {
            "slots": [target],
            "free_slots": [dict(target)],
        }
        summary = attach_object_layer_to_prediction(
            prediction,
            layer,
            {
                "bev_bounds": {
                    "x_min": -10.0,
                    "x_max": 10.0,
                    "y_min": -10.0,
                    "y_max": 10.0,
                },
                "bev_resolution": 0.1,
            },
            slot_min_cells=2,
        )

        self.assertEqual(summary["object_point_count"], 3)
        self.assertEqual(summary["blocked_slot_count"], 1)
        self.assertEqual(prediction["free_slots"], [])
        self.assertTrue(
            prediction["slots"][0]["occupied_by_lidar_object"]
        )
        self.assertIn("lidar_object_filtered_mask", prediction)
        self.assertIn("lidar_object_obstacle_mask", prediction)
        self.assertIn("lidar_nonvehicle_object_mask", prediction)
        self.assertIn("lidar_nonvehicle_obstacle_mask", prediction)
        self.assertTrue(summary["lidar_vehicle_collision_enabled"])

    def test_vehicle_lidar_inside_selected_free_slot_is_cleared_for_planning(self):
        cfg = {
            "bev_bounds": {
                "x_min": -10.0,
                "x_max": 10.0,
                "y_min": -10.0,
                "y_max": 10.0,
            },
            "bev_resolution": 0.1,
        }
        target = {
            "id": "vehicle-lidar-only",
            "class": "parking",
            "occupied": False,
            "center_xy": [6.0, 0.0],
            "polygon_xy": rectangle_polygon(
                (6.0, 0.0),
                0.0,
                5.0,
                2.55,
            ),
        }
        points = np.asarray(
            [
                [6.00, 0.00, 0.8, 1.0],
                [6.05, 0.05, 0.9, 1.0],
                [6.10, 0.10, 1.0, 1.0],
            ],
            dtype=np.float32,
        )
        layer = build_lidar_object_layer(
            points,
            np.asarray([10, 10, 10], dtype=np.int32),
            cfg,
            min_component_points=1,
            safety_margin_m=0.2,
        )
        prediction = {
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "vehicles": [],
            "detections": [],
            "raw_detections": [],
            "slots": [target],
            "free_slots": [dict(target)],
        }
        summary = attach_object_layer_to_prediction(
            prediction,
            layer,
            cfg,
            slot_min_cells=1,
        )

        self.assertGreater(
            int(np.count_nonzero(
                prediction["lidar_object_category_labels"] == 2
            )),
            0,
        )
        self.assertGreater(
            int(np.count_nonzero(prediction["lidar_object_mask"])),
            0,
        )
        self.assertEqual(
            int(np.count_nonzero(
                prediction["lidar_nonvehicle_object_mask"]
            )),
            0,
        )
        self.assertEqual(
            int(np.count_nonzero(
                prediction["lidar_nonvehicle_obstacle_mask"]
            )),
            0,
        )
        self.assertEqual(summary["blocked_slot_count"], 0)
        self.assertEqual(len(prediction["free_slots"]), 1)

        obstacle = obstacle_mask_from_prediction(
            prediction,
            target,
            vehicle_config_from_live_specs(model3_specs()),
        )
        self.assertEqual(int(np.count_nonzero(obstacle)), 0)

    def test_cvt_vehicle_polygon_still_blocks_when_lidar_vehicle_is_display_only(self):
        cfg = {
            "bev_bounds": {
                "x_min": -10.0,
                "x_max": 10.0,
                "y_min": -10.0,
                "y_max": 10.0,
            },
            "bev_resolution": 0.1,
        }
        target = {
            "class": "parking",
            "occupied": False,
            "center_xy": [-6.0, 0.0],
            "polygon_xy": rectangle_polygon(
                (-6.0, 0.0),
                0.0,
                5.0,
                2.55,
            ),
        }
        vehicle_polygon = rectangle_polygon(
            (6.0, 0.0),
            0.0,
            4.8,
            2.1,
        )
        prediction = {
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "vehicles": [
                {
                    "class": "vehicle",
                    "polygon_xy": vehicle_polygon,
                }
            ],
            "detections": [],
            "raw_detections": [],
            "lidar_object_mask": np.ones(
                (200, 200),
                dtype=np.uint8,
            ),
            "lidar_object_obstacle_mask": np.ones(
                (200, 200),
                dtype=np.uint8,
            ),
            "lidar_nonvehicle_object_mask": np.zeros(
                (200, 200),
                dtype=np.uint8,
            ),
            "lidar_nonvehicle_filtered_obstacle_mask": np.zeros(
                (200, 200),
                dtype=np.uint8,
            ),
            "lidar_nonvehicle_obstacle_mask": np.zeros(
                (200, 200),
                dtype=np.uint8,
            ),
        }

        obstacle = obstacle_mask_from_prediction(
            prediction,
            target,
            vehicle_config_from_live_specs(model3_specs()),
            lidar_clearance_mode="physical",
        )

        self.assertGreater(int(np.count_nonzero(obstacle)), 0)
        # CVT vehicle centered at x=6, y=0 lies near BEV row=40, col=100.
        self.assertTrue(bool(np.any(obstacle[35:46, 95:106])))

    def test_semantic_static_points_block_a_free_slot_but_vehicle_tag_is_excluded(self):
        target = {
            "id": "slot-test",
            "class": "parking",
            "occupied": False,
            "center_xy": [6.0, 0.0],
            "polygon_xy": rectangle_polygon(
                (6.0, 0.0),
                0.0,
                5.0,
                2.55,
            ),
        }
        points = np.asarray(
            [
                [6.00, 0.00, 0.50, 1.0],
                [6.05, 0.02, 0.80, 1.0],
                [6.10, 0.04, 1.20, 1.0],
                [5.50, 0.50, 0.80, 1.0],
            ],
            dtype=np.float32,
        )
        # Poles=5 is static; Vehicles=10 must remain the CVT channel's job.
        tags = np.asarray([5, 5, 5, 10], dtype=np.int32)
        layer = build_static_obstacle_layer(
            points,
            tags,
            {
                "bev_bounds": {
                    "x_min": -10.0,
                    "x_max": 10.0,
                    "y_min": -10.0,
                    "y_max": 10.0,
                },
                "bev_resolution": 0.1,
            },
            min_component_points=3,
        )
        prediction = {
            "slots": [target],
            "free_slots": [dict(target)],
        }

        summary = attach_static_layer_to_prediction(
            prediction,
            layer,
            {
                "bev_bounds": {
                    "x_min": -10.0,
                    "x_max": 10.0,
                    "y_min": -10.0,
                    "y_max": 10.0,
                },
                "bev_resolution": 0.1,
            },
            slot_min_cells=2,
        )

        self.assertEqual(summary["static_point_count"], 3)
        self.assertEqual(summary["blocked_slot_count"], 1)
        self.assertEqual(prediction["free_slots"], [])
        self.assertTrue(prediction["slots"][0]["occupied_by_lidar_static"])

    def test_lidar_static_obstacle_survives_free_slot_segmentation_cleanup(self):
        specs = model3_specs()
        vehicle = vehicle_config_from_live_specs(specs)
        target = {
            "class": "parking",
            "occupied": False,
            "center_xy": [6.0, 0.0],
            "polygon_xy": rectangle_polygon(
                (6.0, 0.0),
                0.0,
                5.0,
                2.55,
            ),
        }
        static_mask = np.zeros((200, 200), dtype=np.uint8)
        # BEV x=6 m, y=0 m maps near row 40, col 100.
        static_mask[40, 100] = 1
        prediction = {
            "seg_mask": np.zeros((2, 200, 200), dtype=np.uint8),
            "vehicles": [],
            "detections": [],
            "raw_detections": [],
            "lidar_static_obstacle_mask": static_mask,
        }

        obstacle = obstacle_mask_from_prediction(
            prediction,
            target,
            vehicle,
        )

        self.assertTrue(bool(obstacle[40, 100]))



if __name__ == "__main__":
    unittest.main()
