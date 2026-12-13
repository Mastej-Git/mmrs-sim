import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np

from control.RobotProfile import RobotProfile
from control.TubeReference import TubeReference

_EPS = 1e-12


@dataclass(frozen=True)
class HorizonLimit:
    """Largest u = v² at the samples first, first + 1, ... of the reference from which the robot can
    still stop at the horizon, where it is lower than the one of the whole reference."""
    horizon: float
    first: int
    values: list[float]


def turn_time(angle: float, angular_speed: float, angular_acceleration: float) -> float:
    """Shortest time of a turn in place by angle from rest to rest."""
    if angle * angular_acceleration >= angular_speed ** 2:
        return angle / angular_speed + angular_speed / angular_acceleration
    return 2 * math.sqrt(angle / angular_acceleration)


def turn_angle(time: float, angle: float, angular_speed: float, angular_acceleration: float) -> float:
    """Angle turned after time of the shortest turn in place by angle from rest to rest; the turn being
    symmetric, also the angle left to turn when time of it is left."""
    total = turn_time(angle, angular_speed, angular_acceleration)
    rise = min(angular_speed / angular_acceleration, total / 2)
    time = min(max(time, 0.0), total)
    if time <= rise:
        return angular_acceleration * time ** 2 / 2
    if time >= total - rise:
        return angle - angular_acceleration * (total - time) ** 2 / 2
    return angular_acceleration * rise ** 2 / 2 + angular_speed * (time - rise)


class SpeedProfile:
    """Fastest motion of a differential-drive robot along its reference that can still stop where it
    has to: at the end, at the stops of the reference, where it turns in place, and at a horizon.

    The wheels, half the wheel separation h from the centre, keep within the reference speed and
    acceleration of the robot profile, its turn rate within the reference angular speed. At speed v
    on curvature k a wheel moves at v (1 ± h k) and accelerates at a (1 ± h k) ± h k' v², linear in the
    tangential acceleration a and in u = v². With a constant between samples of the reference, u is
    linear in arc length and the limits are linear constraints on (u, a) at the samples.
    controllable[i] is the largest u at sample i from which the robot can keep them and stop where it
    has to, computed backwards; with a HorizonLimit these are the controllable sets of time-optimal
    path parametrisation by reachability analysis (Pham & Pham, 2018). Moving forwards, the robot
    accelerates as hard as the limits let it without leaving the controllable sets.
    """

    def __init__(self, reference: TubeReference, profile: RobotProfile):
        grid = np.asarray(reference.sample_s, dtype=float)
        half = profile.wheel_separation / 2
        acceleration = profile.reference_acceleration
        kappa = reference.curvature(grid)
        dkappa = reference.curvature_derivative((grid[1:] + grid[:-1]) / 2)
        with np.errstate(divide="ignore"):
            self._top = np.minimum((profile.reference_speed / (1 + half * np.abs(kappa))) ** 2,
                                   (profile.reference_angular_speed / np.abs(kappa)) ** 2)
        side = np.array([1.0, -1.0])
        c = 1 + side * half * kappa[:-1, None]
        c = np.where(np.abs(c) < _EPS, _EPS, c)
        # Per wheel: a within half_width[i] of -slope[i] * u
        self._slopes = side * half * dkappa[:, None] / c
        self._half_widths = acceleration / np.abs(c)
        self._slope, self._half_width = self._slopes.tolist(), self._half_widths.tolist()

        self.grid = grid.tolist()
        self.length = self.grid[-1]
        self._ub, self._alpha, self._beta = self._bounds(np.arange(len(grid) - 1), np.diff(grid))
        stops = {int(np.searchsorted(grid, stop)): k for k, stop in enumerate(reference.stops)}
        controllable = [0.0] * len(grid)
        for i in range(len(grid) - 2, -1, -1):
            if i in stops:
                continue
            nxt = controllable[i + 1]
            controllable[i] = max(0.0, min(self._ub[i], self._alpha[i][0] * nxt + self._beta[i][0],
                                           self._alpha[i][1] * nxt + self._beta[i][1]))
        self.controllable = controllable

        self._turn_speed = min(profile.reference_angular_speed, profile.reference_speed / half)
        self._turn_acceleration = acceleration / half
        # Time and signed angle of the turn in place at each stop
        self._turns = {}
        for i, k in stops.items():
            before = reference.splines[k](reference.offsets[k + 1] - reference.offsets[k], 1)
            after = reference.splines[k + 1](0.0, 1)
            angle = math.atan2(float(before[0] * after[1] - before[1] * after[0]), float(before @ after))
            self._turns[i] = (turn_time(abs(angle), self._turn_speed, self._turn_acceleration), angle)

    def _bounds(self, idx: np.ndarray, delta: np.ndarray) -> tuple[list, list, list]:
        """For the stretches of lengths delta from the samples idx: the largest u at their start the
        limits allow, and the slopes and offsets of the affine bounds on it in the u reached at their end."""
        slope, half_width = self._slopes[idx], self._half_widths[idx]
        step = 2 * delta[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            ub = np.minimum(self._top[idx], (half_width[:, 0] + half_width[:, 1])
                            / np.abs(slope[:, 0] - slope[:, 1]))
            braking = np.where(step * slope > 1, half_width * step / (step * slope - 1), np.inf)
            ub = np.minimum(ub, braking.min(axis=1))
            reaching = 1 - step * slope > 0
            alpha = np.where(reaching, 1 / (1 - step * slope), 0.0)
            beta = np.where(reaching, step * half_width / (1 - step * slope), np.inf)
        return ub.tolist(), alpha.tolist(), beta.tolist()

    def limit(self, horizon: float) -> HorizonLimit | None:
        """Limit of the robot that has to be able to stop at the arc length horizon; None past the end."""
        grid = self.grid
        if horizon >= self.length:
            return None
        if horizon <= grid[0]:
            return HorizonLimit(horizon, 0, [])
        j = bisect_right(grid, horizon) - 1
        if horizon - grid[j] <= _EPS:
            value = 0.0
        else:
            ub, alpha, beta = self._bounds(np.array([j]), np.array([horizon - grid[j]]))
            value = max(0.0, min(ub[0], beta[0][0], beta[0][1]))
        values = [value]
        for i in range(j - 1, -1, -1):
            value = max(0.0, min(self._ub[i], self._alpha[i][0] * value + self._beta[i][0],
                                 self._alpha[i][1] * value + self._beta[i][1]))
            if value >= self.controllable[i]:
                break
            values.append(value)
        return HorizonLimit(horizon, j - len(values) + 1, values[::-1])

    def _cap(self, i: int, limit: HorizonLimit | None) -> float:
        cap = self.controllable[i]
        if limit is not None and limit.first <= i < limit.first + len(limit.values):
            cap = min(cap, limit.values[i - limit.first])
        return cap

    def max_acceleration(self, i: int, u: float) -> float:
        slope, half_width = self._slope[i], self._half_width[i]
        return min(half_width[0] - slope[0] * u, half_width[1] - slope[1] * u)

    def min_acceleration(self, i: int, u: float) -> float:
        slope, half_width = self._slope[i], self._half_width[i]
        return max(-half_width[0] - slope[0] * u, -half_width[1] - slope[1] * u)

    def speed_limit(self, s: float, limit: HorizonLimit | None = None) -> float:
        """Largest speed at arc length s from which the robot can still stop where it has to."""
        if limit is not None and s >= limit.horizon:
            return 0.0
        grid = self.grid
        i = min(bisect_right(grid, s) - 1, len(grid) - 2)
        end, cap = grid[i + 1], self._cap(i + 1, limit)
        if limit is not None and limit.horizon < end:
            end, cap = limit.horizon, 0.0
        share = (s - grid[i]) / (end - grid[i])
        return math.sqrt(max(0.0, (1 - share) * self._cap(i, limit) + share * cap))

    def advance(self, s: float, v: float, dt: float, limit: HorizonLimit | None = None,
                turning: float = 0.0, speed_cap: float = math.inf) -> tuple[float, float, float]:
        """Arc length and speed after dt of the robot at s with speed v, and the time left of its turn
        in place, which it has turning time left of at s. Above speed_cap the robot brakes as hard as
        it may down to it."""
        grid = self.grid
        horizon = math.inf if limit is None else limit.horizon
        while dt > 0:
            if turning > 0:
                spent = min(turning, dt)
                turning, dt = turning - spent, dt - spent
                continue
            if s >= self.length or s >= horizon:
                return s, 0.0, 0.0
            i = min(bisect_right(grid, s) - 1, len(grid) - 2)
            end, cap = grid[i + 1], self._cap(i + 1, limit)
            if horizon < end:
                end, cap = horizon, 0.0
            u, distance = v * v, end - s
            u_end = max(0.0, min(cap, u + 2 * distance * self.max_acceleration(i, u)))
            if u_end > speed_cap * speed_cap:
                u_end = min(u_end, max(speed_cap * speed_cap, u + 2 * distance * self.min_acceleration(i, u)))
            if u + u_end <= 0.0:
                # From rest to rest: accelerate, then brake
                rise, fall = self.max_acceleration(i, 0.0), -self.min_acceleration(i, 0.0)
                middle = s + distance * fall / (rise + fall)
                if middle > s:
                    end, u_end, distance = middle, 2 * rise * (middle - s), middle - s
            v_end = math.sqrt(u_end)
            duration = 2 * distance / (v + v_end) if v + v_end > 0 else 0.0
            if duration > dt:
                a = (u_end - u) / (2 * distance)
                s, v, dt = min(s + v * dt + a * dt * dt / 2, end), max(0.0, v + a * dt), 0.0
            else:
                s, v, dt = end, v_end, dt - duration
                if end == grid[i + 1] and i + 1 in self._turns:
                    turning = self._turns[i + 1][0]
        return s, v, turning

    def remaining_turn(self, s: float, left: float) -> float:
        """Signed angle still to turn in place at the stop at s when time left of the turn is left."""
        _, angle = self._turns[bisect_left(self.grid, s)]
        return math.copysign(turn_angle(left, abs(angle), self._turn_speed, self._turn_acceleration), angle)

    def stopping_point(self, s: float, v: float) -> float:
        """Arc length at which the robot at s with speed v comes to rest braking as hard as it may."""
        grid = self.grid
        u = v * v
        i = min(bisect_right(grid, s) - 1, len(grid) - 2)
        while u > 0.0 and i < len(grid) - 1:
            a = self.min_acceleration(i, u)
            end = grid[i + 1]
            if a < 0.0 and u + 2 * (end - s) * a <= 0.0:
                return s - u / (2 * a)
            u, s, i = max(0.0, u + 2 * (end - s) * a), end, i + 1
        return s
