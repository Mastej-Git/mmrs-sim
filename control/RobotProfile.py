from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

PROFILES_DIR = Path(__file__).resolve().parent.parent / "robot_profiles"


@dataclass(frozen=True)
class RobotProfile:
    name: str
    radius: float
    wheel_separation: float
    wheel_radius: float
    max_wheel_speed: float
    max_angular_speed: float
    max_acceleration: float
    # Largest distance of the robot from its path; the collision sectors allow for it
    tracking_tolerance: float
    # Largest distance from the path of the reference the robot tracks, a part of tracking_tolerance
    reference_tolerance: float
    # Share of the limits the reference may use; the rest is left to feedback
    reference_ratio: float
    # Gap the robot keeps to others on top of its tracking tolerance, two robots keep the sum of theirs
    safety_margin: float = 0.0
    # Largest distance of the robot's pose estimate from its true pose, a part of tracking_tolerance
    localization_tolerance: float = 0.0

    def __post_init__(self):
        if (min(self.reference_tolerance, self.localization_tolerance) < 0.0
                or self.reference_tolerance + self.localization_tolerance > self.tracking_tolerance):
            raise ValueError("reference_tolerance and localization_tolerance must not be negative "
                             "and together must not exceed tracking_tolerance")
        if not 0.0 < self.reference_ratio < 1.0:
            raise ValueError("reference_ratio must lie between 0 and 1, feedback needs the rest of the limits")
        if self.safety_margin < 0.0:
            raise ValueError("safety_margin must not be negative")

    @property
    def safety_radius(self) -> float:
        return self.radius + self.tracking_tolerance + self.safety_margin

    @property
    def reference_speed(self) -> float:
        return self.reference_ratio * self.max_wheel_speed

    @property
    def reference_acceleration(self) -> float:
        return self.reference_ratio * self.max_acceleration

    @property
    def reference_angular_speed(self) -> float:
        return self.reference_ratio * self.max_angular_speed

    @property
    def controller_tolerance(self) -> float:
        """Largest distance of the robot's pose estimate from its reference the motion controller has to keep."""
        return self.tracking_tolerance - self.reference_tolerance - self.localization_tolerance


@lru_cache
def load_profile(name: str) -> RobotProfile:
    with open(PROFILES_DIR / f"{name}.yaml") as f:
        return RobotProfile(name=name, **yaml.safe_load(f))
