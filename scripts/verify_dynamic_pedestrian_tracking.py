#!/usr/bin/env python
"""Spawn one temporary walker so the live dynamic tracker can be verified."""

from __future__ import print_function

import argparse
import math
import time

import carla


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--duration-s", type=float, default=3.0)
    return parser.parse_args()


def find_live_ego(world):
    actors = world.get_actors()
    sensors = [
        actor
        for actor in actors
        if str(actor.type_id).startswith("sensor.")
    ]
    sensors.sort(key=lambda actor: int(actor.id), reverse=True)
    for sensor in sensors:
        parent = getattr(sensor, "parent", None)
        if parent is not None and str(parent.type_id).startswith("vehicle."):
            return parent
    vehicles = list(actors.filter("vehicle.*"))
    if vehicles:
        # The live runner spawns parked actors first and the ego last.
        return max(vehicles, key=lambda actor: int(actor.id))
    raise RuntimeError(
        "live ego vehicle was not found; actors={}".format(
            [(int(actor.id), str(actor.type_id)) for actor in actors]
        )
    )


def main():
    args = parse_args()
    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world = client.get_world()
    world.wait_for_tick(2.0)
    ego = find_live_ego(world)
    transform = ego.get_transform()
    yaw = math.radians(float(transform.rotation.yaw))
    forward = (math.cos(yaw), math.sin(yaw))
    right = (-math.sin(yaw), math.cos(yaw))
    blueprints = list(world.get_blueprint_library().filter("walker.pedestrian.*"))
    if not blueprints:
        raise RuntimeError("walker blueprint unavailable")
    blueprint = blueprints[0]
    if blueprint.has_attribute("is_invincible"):
        blueprint.set_attribute("is_invincible", "false")
    actor = None
    for forward_m, right_m in ((5.0, 1.4), (5.5, -1.4), (6.0, 0.8)):
        location = carla.Location(
            x=float(transform.location.x) + forward[0] * forward_m + right[0] * right_m,
            y=float(transform.location.y) + forward[1] * forward_m + right[1] * right_m,
            z=float(transform.location.z) + 0.55,
        )
        actor = world.try_spawn_actor(
            blueprint,
            carla.Transform(
                location,
                carla.Rotation(yaw=float(transform.rotation.yaw) + 90.0),
            ),
        )
        if actor is not None:
            break
    if actor is None:
        raise RuntimeError("all temporary walker spawn positions were blocked")
    try:
        actor.apply_control(
            carla.WalkerControl(
                direction=carla.Vector3D(x=right[0], y=right[1], z=0.0),
                speed=0.65,
                jump=False,
            )
        )
        print(
            "[verify-dynamic] walker id={} ego={} duration={:.1f}s".format(
                int(actor.id),
                int(ego.id),
                float(args.duration_s),
            ),
            flush=True,
        )
        time.sleep(max(0.5, float(args.duration_s)))
    finally:
        actor.destroy()
        print("[verify-dynamic] temporary walker destroyed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
