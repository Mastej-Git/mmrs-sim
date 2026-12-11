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
    # Largest lateral deviation from the path the motion controller has to keep
    tracking_tolerance: float
    # Share of the limits the reference may use; the rest is left to feedback
    reference_ratio: float

    @property
    def safety_radius(self) -> float:
        return self.radius + self.tracking_tolerance

    @property
    def reference_speed(self) -> float:
        return self.reference_ratio * self.max_wheel_speed

    @property
    def reference_acceleration(self) -> float:
        return self.reference_ratio * self.max_acceleration


@lru_cache
def load_profile(name: str) -> RobotProfile:
    with open(PROFILES_DIR / f"{name}.yaml") as f:
        return RobotProfile(name=name, **yaml.safe_load(f))
