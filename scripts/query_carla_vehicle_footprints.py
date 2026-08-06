#!/usr/bin/env python
"""Query exact CARLA bounding-box footprints for the configured parking fleet."""

from __future__ import print_function

import argparse
import json

import carla


DEFAULT_BLUEPRINTS = (
    "vehicle.audi.tt",
    "vehicle.citroen.c3",
    "vehicle.mini.cooper_s",
    "vehicle.nissan.micra",
    "vehicle.toyota.prius",
    "vehicle.tesla.model3",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("blueprints", nargs="*", default=DEFAULT_BLUEPRINTS)
    return parser.parse_args()


def main():
    args = parse_args()
    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    world = client.get_world()
    library = world.get_blueprint_library()
    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise RuntimeError("CARLA map has no spawn points")
    results = []
    for index, blueprint_id in enumerate(args.blueprints):
        blueprint = library.find(str(blueprint_id))
        transform = spawn_points[index % len(spawn_points)]
        transform.location.z += 1.0
        actor = world.try_spawn_actor(blueprint, transform)
        if actor is None:
            raise RuntimeError("failed to spawn {}".format(blueprint_id))
        try:
            box = actor.bounding_box
            results.append(
                {
                    "blueprint": str(blueprint_id),
                    "length_m": 2.0 * float(box.extent.x),
                    "width_m": 2.0 * float(box.extent.y),
                    "height_m": 2.0 * float(box.extent.z),
                    "bbox_center_x_m": float(box.location.x),
                    "bbox_center_y_m": float(box.location.y),
                    "bbox_center_z_m": float(box.location.z),
                }
            )
        finally:
            actor.destroy()
    print(json.dumps({"map": world.get_map().name, "vehicles": results}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
