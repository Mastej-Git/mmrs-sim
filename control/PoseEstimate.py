import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LocalizationNoise:
    """Error of a robot's localization, a Gauss–Markov process: the standard deviations of each position
    coordinate and of the heading, and the time over which the error stays correlated."""
    sigma: float
    sigma_heading: float
    correlation_time: float


class PoseEstimate:
    """Pose of a robot as its localization reports it, the true pose of its plant plus an error that
    follows noise, its position part clipped to tolerance. Without noise it is the true pose."""

    def __init__(self, plant, tolerance: float, noise: LocalizationNoise | None = None, seed=0):
        self.plant = plant
        self.tolerance = tolerance
        self.noise = noise
        self._rng = np.random.default_rng(seed)
        self._error = np.zeros(3)
        self.dx = self.dy = self.dheading = 0.0
        if noise is not None:
            self._error = self._scale * self._rng.standard_normal(3)
            self._clip()

    @property
    def _scale(self) -> np.ndarray:
        return np.array([self.noise.sigma, self.noise.sigma, self.noise.sigma_heading])

    def update(self, dt: float) -> None:
        if self.noise is None:
            return
        a = math.exp(-dt / self.noise.correlation_time)
        self._error = a * self._error + math.sqrt(1 - a * a) * self._scale * self._rng.standard_normal(3)
        self._clip()

    def _clip(self) -> None:
        dx, dy, self.dheading = (float(e) for e in self._error)
        norm = math.hypot(dx, dy)
        scale = self.tolerance / norm if norm > self.tolerance else 1.0
        self.dx, self.dy = dx * scale, dy * scale

    @property
    def x(self) -> float:
        return self.plant.x + self.dx

    @property
    def y(self) -> float:
        return self.plant.y + self.dy

    @property
    def heading(self) -> float:
        return self.plant.heading + self.dheading
