#!/usr/bin/env python
"""World-fixed target state for original-HOPE 2 Hz CARLA inference."""

from __future__ import print_function

import math

import numpy as np


def carla_actor_pose(transform):
    return (
        float(transform.location.x),
        float(transform.location.y),
        math.radians(float(transform.rotation.yaw)),
    )


def rear_pose_from_actor_transform(transform, rear_axle_x, rear_axle_y):
    actor_x, actor_y, actor_yaw = carla_actor_pose(transform)
    c, s = math.cos(actor_yaw), math.sin(actor_yaw)
    return (
        actor_x + c * float(rear_axle_x) - s * float(rear_axle_y),
        actor_y + s * float(rear_axle_x) + c * float(rear_axle_y),
        actor_yaw,
    )


def local_xy_to_world_xy(points, actor_pose):
    rows = np.asarray(points, dtype=np.float64).reshape((-1, 2))
    ox, oy, yaw = actor_pose
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    output = np.empty_like(rows)
    output[:, 0] = float(ox) + c * rows[:, 0] - s * rows[:, 1]
    output[:, 1] = float(oy) + s * rows[:, 0] + c * rows[:, 1]
    return output


def world_xy_to_local_xy(points, actor_pose):
    rows = np.asarray(points, dtype=np.float64).reshape((-1, 2))
    ox, oy, yaw = actor_pose
    dx = rows[:, 0] - float(ox)
    dy = rows[:, 1] - float(oy)
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    output = np.empty_like(rows)
    output[:, 0] = c * dx + s * dy
    output[:, 1] = -s * dx + c * dy
    return output


def new_hope_live_session(
    target_slot,
    first_plan,
    transform,
    frame,
    fps,
    vehicle_specs=None,
):
    actor_pose = carla_actor_pose(transform)
    polygon_local = np.asarray(
        target_slot.get("polygon_xy") or [], dtype=np.float64
    ).reshape((-1, 2))
    goal_center_local = np.asarray(
        first_plan.get("goal_center_xy") or target_slot.get("center_xy") or [],
        dtype=np.float64,
    ).reshape((-1, 2))
    if len(polygon_local) < 3 or len(goal_center_local) != 1:
        raise ValueError("cannot freeze HOPE target without slot and goal geometry")
    polygon_world = local_xy_to_world_xy(polygon_local, actor_pose)
    goal_center_world = local_xy_to_world_xy(goal_center_local, actor_pose)[0]
    goal_yaw_world = (
        float(actor_pose[2])
        + math.radians(float(first_plan.get("goal_yaw_deg", 0.0)))
    )
    interval_frames = max(1, int(round(0.5 * float(fps))))
    specs = dict(vehicle_specs or {})
    rear_axle_x = float(specs.get("rear_axle_x", -1.386417))
    rear_axle_y = float(specs.get("rear_axle_y", 0.000002))
    initial_rear_world = rear_pose_from_actor_transform(
        transform, rear_axle_x, rear_axle_y
    )
    return {
        "active": True,
        "target_polygon_world": polygon_world.tolist(),
        "goal_center_world": goal_center_world.tolist(),
        "goal_yaw_world": float(goal_yaw_world),
        "target_template": dict(target_slot),
        "decision_index": 1,
        "next_decision_frame": int(frame) + interval_frames,
        "interval_frames": interval_frames,
        "consecutive_failures": 0,
        "last_cvt_frame": int(frame),
        # Original HOPE keeps RsPlanner.route across policy decisions.  Live
        # CARLA must mirror that state machine: once an RS suffix is accepted,
        # do not discard it and solve a different suffix every 0.5 seconds.
        "latched_rs_active": False,
        "latched_rs_decision_index": None,
        "latched_rs_start_frame": None,
        "rs_tracking_error_frames": 0,
        "last_rs_tracking_error_m": None,
        # A latched RS route suppresses policy replacement, not perception.
        # Fresh CVT/LiDAR observations still revalidate the remaining route at
        # the same 2 Hz cadence used by the released HOPE policy.
        "rs_safety_refresh_count": 0,
        "rs_safety_invalidation_count": 0,
        "runtime_safety_stop_count": 0,
        "last_runtime_safety_stop": None,
        "recovery_stop_pending": False,
        # If a fresh CARLA observation invalidates an RS suffix, the next
        # decision must be an SAC recovery action.  Immediately asking the RS
        # connector again can reproduce the same rejected suffix forever.
        "force_policy_after_rs_stop": False,
        "last_rs_safety": None,
        # The released HOPE RGB observation contains the episode's original
        # start outline and the most recent 20 vehicle boxes. Preserve both in
        # world coordinates while the CVT BEV itself rolls with the ego car.
        "rear_axle_x": rear_axle_x,
        "rear_axle_y": rear_axle_y,
        "render_start_rear_world": list(initial_rear_world),
        "trajectory_rear_world": [list(initial_rear_world)],
    }


def accept_hope_live_plan(session, plan, frame):
    """Update the persistent live mode after accepting a fresh HOPE plan."""

    if not bool((session or {}).get("active", False)):
        return False
    mode = str((plan or {}).get("live_mode", "policy"))
    latched = bool(mode == "rs" and (plan or {}).get("trackable", False))
    session["last_accepted_mode"] = mode
    session["latched_rs_active"] = latched
    session["rs_tracking_error_frames"] = 0
    session["last_rs_tracking_error_m"] = None
    session["recovery_stop_pending"] = False
    if mode == "policy" and (plan or {}).get("trackable", False):
        # One valid SAC horizon has moved the real vehicle away from the
        # invalid RS state.  Subsequent fresh decisions may inspect RS again.
        session["force_policy_after_rs_stop"] = False
    if latched:
        session["latched_rs_decision_index"] = int(
            (plan or {}).get(
                "live_decision_index",
                session.get("decision_index", 1),
            )
        )
        session["latched_rs_start_frame"] = int(frame)
    else:
        session["latched_rs_decision_index"] = None
        session["latched_rs_start_frame"] = None
    return latched


def hope_live_decision_due(
    session,
    frame,
    path_active,
    vehicle_stopped=True,
):
    """Return whether a new policy/CVT decision may replace the active plan.

    A policy action is a 0.5 s receding horizon and is replaced on schedule.
    An RS suffix is a persistent original-HOPE planner mode and remains active
    until the follower finishes or aborts it.
    """

    if not bool((session or {}).get("active", False)):
        return False
    if bool(session.get("recovery_stop_pending", False)) and not bool(
        vehicle_stopped
    ):
        return False
    if bool(session.get("latched_rs_active", False)) and bool(path_active):
        return False
    return int(frame) >= int(session.get("next_decision_frame", frame))


def hope_live_rs_safety_refresh_due(session, frame, path_active):
    """Keep sensing a latched RS route without asking SAC for a new action."""

    if not bool((session or {}).get("active", False)):
        return False
    return bool(
        session.get("latched_rs_active", False)
        and path_active
        and int(frame) >= int(session.get("next_decision_frame", frame))
    )


def hope_rs_tracking_stop_required(
    session,
    path_error_m,
    limit_m,
    stable_frames=3,
    emergency_limit_m=0.55,
):
    """Debounce ordinary follower error while retaining an immediate hard gate."""

    if not bool((session or {}).get("active", False)) or not bool(
        session.get("latched_rs_active", False)
    ):
        if session is not None:
            session["rs_tracking_error_frames"] = 0
            session["last_rs_tracking_error_m"] = None
        return False
    if path_error_m is None:
        session["rs_tracking_error_frames"] = 0
        session["last_rs_tracking_error_m"] = None
        return False
    error = max(0.0, float(path_error_m))
    limit = max(0.0, float(limit_m))
    session["last_rs_tracking_error_m"] = error
    if error <= limit:
        session["rs_tracking_error_frames"] = 0
        return False
    count = int(session.get("rs_tracking_error_frames", 0)) + 1
    session["rs_tracking_error_frames"] = count
    emergency = max(limit, float(emergency_limit_m))
    return bool(
        error >= emergency or count >= max(1, int(stable_frames))
    )


def invalidate_hope_live_rs(session, frame, reason):
    """Release an unsafe RS route and require a full stop before replanning."""

    if not bool((session or {}).get("active", False)):
        return
    request_hope_live_safety_recovery(
        session,
        frame,
        reason,
        source="rs_suffix_validation",
    )
    session["rs_safety_invalidation_count"] = int(
        session.get("rs_safety_invalidation_count", 0)
    ) + 1
    session["last_rs_safety"] = {
        "safe": False,
        "frame": int(frame),
        "reason": str(reason),
    }


def request_hope_live_safety_recovery(
    session,
    frame,
    reason,
    source="runtime_safety_guard",
):
    """Stop the current HOPE motion and force a fresh SAC escape decision."""

    if not bool((session or {}).get("active", False)):
        return
    session["latched_rs_active"] = False
    session["latched_rs_decision_index"] = None
    session["latched_rs_start_frame"] = None
    session["rs_tracking_error_frames"] = 0
    session["last_rs_tracking_error_m"] = None
    session["recovery_stop_pending"] = True
    session["force_policy_after_rs_stop"] = True
    session["runtime_safety_stop_count"] = int(
        session.get("runtime_safety_stop_count", 0)
    ) + 1
    session["last_runtime_safety_stop"] = {
        "frame": int(frame),
        "reason": str(reason),
        "source": str(source),
    }
    session["next_decision_frame"] = int(frame) + 1


def record_hope_live_actor_pose(session, transform, max_states=20):
    if not bool((session or {}).get("active", False)):
        return
    rear_world = rear_pose_from_actor_transform(
        transform,
        float(session.get("rear_axle_x", -1.386417)),
        float(session.get("rear_axle_y", 0.000002)),
    )
    history = list(session.get("trajectory_rear_world") or [])
    history.append(list(rear_world))
    session["trajectory_rear_world"] = history[-max(1, int(max_states)):]


def hope_live_render_context_in_current_ego(session, transform):
    actor_pose = carla_actor_pose(transform)

    def local_rear_pose(world_pose):
        local_xy = world_xy_to_local_xy([world_pose[:2]], actor_pose)[0]
        local_yaw = (
            float(world_pose[2]) - float(actor_pose[2]) + math.pi
        ) % (2.0 * math.pi) - math.pi
        return [float(local_xy[0]), float(local_xy[1]), float(local_yaw)]

    render_start = local_rear_pose(session["render_start_rear_world"])
    history = [
        local_rear_pose(row)
        for row in list(session.get("trajectory_rear_world") or [])[-20:]
    ]
    return {
        "render_start_rear_pose": render_start,
        "trajectory_history": history,
    }


def hope_live_target_in_current_ego(session, transform):
    actor_pose = carla_actor_pose(transform)
    polygon_local = world_xy_to_local_xy(
        session["target_polygon_world"], actor_pose
    )
    center_local = world_xy_to_local_xy(
        [session["goal_center_world"]], actor_pose
    )[0]
    target = dict(session.get("target_template") or {})
    target["polygon_xy"] = polygon_local.tolist()
    target["center_xy"] = center_local.tolist()
    target["occupied"] = False
    goal_yaw_local = (
        float(session["goal_yaw_world"]) - float(actor_pose[2])
    )
    goal_yaw_local = (goal_yaw_local + math.pi) % (2.0 * math.pi) - math.pi
    target["yaw_deg"] = math.degrees(goal_yaw_local)
    return target, math.degrees(goal_yaw_local)


__all__ = [
    "carla_actor_pose",
    "rear_pose_from_actor_transform",
    "local_xy_to_world_xy",
    "world_xy_to_local_xy",
    "new_hope_live_session",
    "accept_hope_live_plan",
    "hope_live_decision_due",
    "hope_live_rs_safety_refresh_due",
    "hope_rs_tracking_stop_required",
    "invalidate_hope_live_rs",
    "request_hope_live_safety_recovery",
    "record_hope_live_actor_pose",
    "hope_live_render_context_in_current_ego",
    "hope_live_target_in_current_ego",
]
