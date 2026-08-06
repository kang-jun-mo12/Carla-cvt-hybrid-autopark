"""Tesla Model 3 planning geometry shared by 2-D training and CARLA."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class TeslaModel3Spec:
    """Measured values from the repository's CARLA Model 3 blueprint."""

    blueprint: str = "vehicle.tesla.model3"
    length_m: float = 4.7917795
    width_m: float = 2.16345
    wheelbase_m: float = 3.004647
    rear_axle_to_center_m: float = 1.41563697
    front_track_m: float = 1.666828
    inner_wheel_max_steer_deg: float = 70.0
    planning_steer_utilization: float = 0.98

    @property
    def max_steer_rad(self) -> float:
        inner = math.radians(self.inner_wheel_max_steer_deg * self.planning_steer_utilization)
        inner_radius = self.wheelbase_m / max(1.0e-9, math.tan(inner))
        center_radius = inner_radius + 0.5 * self.front_track_m
        return math.atan(self.wheelbase_m / max(1.0e-9, center_radius))

    @property
    def minimum_turning_radius_m(self) -> float:
        return self.wheelbase_m / max(1.0e-9, math.tan(self.max_steer_rad))

    @property
    def rear_overhang_m(self) -> float:
        return 0.5 * self.length_m - self.rear_axle_to_center_m

    @property
    def front_from_rear_axle_m(self) -> float:
        return 0.5 * self.length_m + self.rear_axle_to_center_m

    @property
    def local_corners_from_rear_axle(self) -> Tuple[Tuple[float, float], ...]:
        half_width = 0.5 * self.width_m
        return (
            (self.front_from_rear_axle_m, half_width),
            (self.front_from_rear_axle_m, -half_width),
            (-self.rear_overhang_m, -half_width),
            (-self.rear_overhang_m, half_width),
        )

