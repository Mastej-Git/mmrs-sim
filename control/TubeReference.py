import copy
import math
from bisect import bisect_right

import numpy as np
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_solve_banded, cholesky_banded

from control import Bezier
from control.PathCoordinate import PathCoordinate
from control.RobotProfile import RobotProfile

_EPS = 1e-9


def smooth_in_tube(points: np.ndarray, radii: np.ndarray, weight: float, tolerance: float = 1e-6,
                   max_iterations: int = 20000) -> np.ndarray:
    """Points x minimising the sum of squared second differences plus weight times the sum of
    squared distances to points, each x[i] within radii[i] of points[i] (a zero radius pins it).

    A convex quadratic program with disc constraints, solved by ADMM (Boyd et al., 2011): a banded
    linear solve, a projection onto the discs and a dual update per iteration, with the penalty
    balancing the primal and dual residuals. Stops when both are below tolerance.
    """
    points = np.asarray(points, dtype=float)
    radii = np.asarray(radii, dtype=float)
    n = len(points)
    if n < 3:
        return points.copy()
    d = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    hessian = (d.T @ d).tocsr()
    bands = np.zeros((3, n))
    for offset in range(3):
        bands[2 - offset, offset:] = hessian.diagonal(offset)
    bands[2] += weight

    def factor(rho):
        shifted = bands.copy()
        shifted[2] += rho
        return cholesky_banded(shifted)

    rho = 1e-2
    chol = factor(rho)
    z, u = points.copy(), np.zeros_like(points)
    for iteration in range(max_iterations):
        x = cho_solve_banded((chol, False), weight * points + rho * (z - u))
        offset = x + u - points
        distance = np.linalg.norm(offset, axis=1)
        scale = np.where(distance > radii, radii / np.maximum(distance, 1e-300), 1.0)
        z_next = points + offset * scale[:, None]
        u += x - z_next
        primal, dual = np.abs(x - z_next).max(), np.abs(z_next - z).max()
        z = z_next
        if primal < tolerance and dual < tolerance:
            break
        if iteration % 50 == 49 and max(primal, dual) > 10 * min(primal, dual):
            change = 2.0 if primal > dual else 0.5
            rho *= change
            u /= change
            chol = factor(rho)
    return z


def _samples(path: list, coord: PathCoordinate, spacing: float, start: float = 0.0,
             end: float | None = None) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Points of the path from the path coordinate start to end at most spacing apart, evenly in arc
    length on each curve, their path coordinate s and the index of the sample at the end of each curve."""
    end = coord.total if end is None else end
    first = coord.locate(start)
    points, path_s, ends = [Bezier.point(path[first[0]], first[1])[None]], [np.array([start])], []
    count = 1
    for curve, arc, offset in zip(path, coord.arcs, coord.offsets):
        lo, hi = max(start, offset), min(end, offset + arc.length)
        if hi <= lo:
            continue
        t_lo = 0.0 if lo <= offset else arc.t(lo - offset)
        t_hi = 1.0 if hi >= offset + arc.length else arc.t(hi - offset)
        n = max(1, math.ceil((hi - lo) / spacing))
        share = np.arange(1, n + 1) / n
        if len(curve) == 2:
            t = t_lo + share * (t_hi - t_lo)
        else:
            # Arc length inverted on a fine grid of chords
            fine = np.linspace(t_lo, t_hi, 16 * n + 1)
            chords = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Bezier.point(curve, fine), axis=0), axis=1))])
            t = np.interp(share * chords[-1], chords, fine)
        curve_points = Bezier.point(curve, t)
        curve_points[-1] = curve[-1] if t_hi == 1.0 else Bezier.point(curve, t_hi)
        points.append(curve_points)
        path_s.append(lo + share * (hi - lo))
        count += n
        ends.append(count - 1)
    return np.concatenate(points), np.concatenate(path_s), ends


class TubeReference:
    """Curve the motion controller tracks: the robot path smoothed within a tube around it.

    The path is sampled every SPACING. Reference sample points[i] lies within
    profile.reference_tolerance of path_points[i], the path point at the path coordinate
    sample_path_s[i], and within MARKED_STATE_TOLERANCE of it where that is a marked state, so
    progress along the reference maps to the path coordinate the supervisor works with, and the robot,
    tracking the reference within profile.controller_tolerance, stays within
    profile.tracking_tolerance of the path. Among such curves it is the smoothest one (squared second
    differences) that keeps close to the path where smoothing does not need the tube;
    SMOOTHING_LENGTH is the scale below which the path is smoothed.

    The reference starts at the start of the path along its tangent and ends at its end. A corner
    of the path (a jump of its tangent) too sharp to be rounded within the tube into a radius of at
    least twice the controller tolerance is a stop: the reference keeps the corner and the robot
    turns there in place; stops holds their arc lengths. Between stops the reference is a cubic
    spline in its arc length, which is sample_s[i] at sample i.
    """

    SPACING = 0.01
    SMOOTHING_LENGTH = 0.1
    MARKED_STATE_TOLERANCE = 0.01
    # Stretch before and after a replaced part of the path over which the reference is smoothed again
    BLEND_LENGTH = 0.5

    def __init__(self, path: list, coord: PathCoordinate, marked_states: list, profile: RobotProfile):
        self.profile = profile
        self.marked_states = np.asarray(marked_states, dtype=float).reshape(-1, 2)
        samples, path_s, ends = _samples(path, coord, self.SPACING)
        radii = self._radii(samples)

        floor = 2 * profile.controller_tolerance
        cuts = [0]
        for k, end in enumerate(ends[:-1]):
            turn = self._turn(path[k], path[k + 1])
            if turn > 1e-3 and (turn >= math.pi - _EPS
                                or radii[end] / (1 / math.cos(turn / 2) - 1) < floor):
                cuts.append(end)
        cuts.append(len(samples) - 1)

        points = []
        for a, b in zip(cuts, cuts[1:]):
            piece_radii = radii[a:b + 1].copy()
            piece_radii[:2] = 0.0
            piece_radii[-1] = 0.0
            if b != cuts[-1]:
                piece_radii[-2] = 0.0
            piece = smooth_in_tube(samples[a:b + 1], piece_radii, self._weight)
            points.append(piece if a == 0 else piece[1:])
        self._fit(np.concatenate(points), samples, path_s, cuts[1:-1])

    @property
    def _weight(self) -> float:
        return (self.SPACING / self.SMOOTHING_LENGTH) ** 4

    def _radii(self, samples: np.ndarray) -> np.ndarray:
        radii = np.full(len(samples), self.profile.reference_tolerance)
        for state in self.marked_states:
            on_state = np.linalg.norm(samples - state, axis=1) < _EPS
            radii[on_state] = min(self.profile.reference_tolerance, self.MARKED_STATE_TOLERANCE)
        return radii

    def _fit(self, points: np.ndarray, path_points: np.ndarray, path_s: np.ndarray, stops: list[int]) -> None:
        """Splines through the reference samples between the stops, given as sample indices."""
        keep = np.concatenate([[True], np.linalg.norm(np.diff(points, axis=0), axis=1) > _EPS])
        index = np.cumsum(keep) - 1
        self.points, self.path_points, self.sample_path_s = points[keep], path_points[keep], path_s[keep]
        self._stop_samples = [int(index[i]) for i in stops]
        self.sample_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))])
        bounds = [0, *self._stop_samples, len(self.points) - 1]
        self.splines = [CubicSpline(self.sample_s[a:b + 1] - self.sample_s[a], self.points[a:b + 1])
                        for a, b in zip(bounds, bounds[1:])]
        self.offsets = [float(self.sample_s[a]) for a in bounds[:-1]]
        self.stops = self.offsets[1:]
        self.length = float(self.sample_s[-1])
        self._knots = [spline.x.tolist() for spline in self.splines]
        self._coefficients = [spline.c.transpose(1, 0, 2).reshape(-1, 8).tolist() for spline in self.splines]

    def rerouted(self, path: list, coord: PathCoordinate, start: float, old_end: float,
                 new_end: float) -> "TubeReference | None":
        """Reference of a path made from this one's by replacing its stretch from start to old_end
        (path coordinates) with one ending at new_end.

        The reference is smoothed again from BLEND_LENGTH before start to BLEND_LENGTH past the end,
        between two samples of this reference pinned on each side, and is kept elsewhere, so its
        samples behind start - BLEND_LENGTH do not move. None if a stop lies in that stretch.
        """
        shift = new_end - old_end
        a = max(int(np.searchsorted(self.sample_path_s, start - self.BLEND_LENGTH, side="right")), 2)
        b = min(int(np.searchsorted(self.sample_path_s, old_end + self.BLEND_LENGTH)), len(self.points) - 2)
        if any(a - 2 <= i <= b + 1 for i in self._stop_samples):
            return None
        samples, path_s, _ = _samples(path, coord, self.SPACING, self.sample_path_s[a - 1],
                                      self.sample_path_s[b] + shift)
        samples, path_s = samples[1:-1], path_s[1:-1]
        radii = np.concatenate([np.zeros(2), self._radii(samples), np.zeros(2)])
        smoothed = smooth_in_tube(np.concatenate([self.points[a - 2:a], samples, self.points[b:b + 2]]), radii,
                                  self._weight)[2:-2]
        reference = copy.copy(self)
        reference._fit(np.concatenate([self.points[:a], smoothed, self.points[b:]]),
                       np.concatenate([self.path_points[:a], samples, self.path_points[b:]]),
                       np.concatenate([self.sample_path_s[:a], path_s, self.sample_path_s[b:] + shift]),
                       [i if i < a else i + len(samples) - (b - a) for i in self._stop_samples])
        return reference

    @staticmethod
    def _turn(curve, following) -> float:
        a, b = Bezier.unit_tangent(curve, 1.0), Bezier.unit_tangent(following, 0.0)
        return math.atan2(abs(float(a[0] * b[1] - a[1] * b[0])), float(a @ b))

    def _evaluate(self, s, order: int) -> np.ndarray:
        shape = np.shape(s)
        s = np.clip(np.atleast_1d(np.asarray(s, dtype=float)), 0.0, self.length)
        piece = np.clip(np.searchsorted(self.offsets, s, side="right") - 1, 0, len(self.offsets) - 1)
        out = np.zeros(s.shape + (2,))
        for k in np.unique(piece):
            mask = piece == k
            out[mask] = self.splines[k](s[mask] - self.offsets[k], order)
        return out.reshape(shape + (2,))

    def point(self, s) -> np.ndarray:
        return self._evaluate(s, 0)

    def tangent(self, s) -> np.ndarray:
        d1 = self._evaluate(s, 1)
        return d1 / np.linalg.norm(d1, axis=-1, keepdims=True)

    def curvature(self, s) -> np.ndarray:
        """Signed curvature, positive where the reference turns left."""
        d1, d2 = self._evaluate(s, 1), self._evaluate(s, 2)
        return (d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]) / np.linalg.norm(d1, axis=-1) ** 3

    def curvature_derivative(self, s) -> np.ndarray:
        """Derivative of the signed curvature with respect to arc length."""
        d1, d2, d3 = self._evaluate(s, 1), self._evaluate(s, 2), self._evaluate(s, 3)
        norm = np.linalg.norm(d1, axis=-1)
        cross12 = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
        cross13 = d1[..., 0] * d3[..., 1] - d1[..., 1] * d3[..., 0]
        dot12 = np.sum(d1 * d2, axis=-1)
        return (cross13 / norm ** 3 - 3 * cross12 * dot12 / norm ** 5) / norm

    def min_radius(self, start: float = 0.0, end: float = math.inf) -> float:
        """Smallest radius of curvature between the path coordinates start and end, at the samples and
        halfway between them."""
        s = self.sample_s[(self.sample_path_s >= start) & (self.sample_path_s <= end)]
        s = np.union1d(s, (s[1:] + s[:-1]) / 2)
        kappa = np.abs(self.curvature(s)).max() if len(s) else 0.0
        return 1 / kappa if kappa > 0 else math.inf

    def path_s(self, s):
        """Path coordinate of the reference point at arc length s."""
        return np.interp(s, self.sample_s, self.sample_path_s)

    def reference_s(self, path_s):
        """Arc length of the reference point matching the path coordinate path_s."""
        return np.interp(path_s, self.sample_path_s, self.sample_s)

    def _piece(self, s: float) -> int:
        return min(max(bisect_right(self.offsets, s) - 1, 0), len(self.offsets) - 1)

    def _local(self, s: float, piece: int) -> tuple[float, float, float, float, float, float]:
        """Point and first two derivatives of a piece of the reference at the arc length s."""
        knots = self._knots[piece]
        x = min(max(s - self.offsets[piece], 0.0), knots[-1])
        i = min(bisect_right(knots, x) - 1, len(knots) - 2)
        h = x - knots[i]
        ax, ay, bx, by, cx, cy, dx, dy = self._coefficients[piece][i]
        return (((ax * h + bx) * h + cx) * h + dx, ((ay * h + by) * h + cy) * h + dy,
                (3 * ax * h + 2 * bx) * h + cx, (3 * ay * h + 2 * by) * h + cy,
                6 * ax * h + 2 * bx, 6 * ay * h + 2 * by)

    def frame(self, s: float) -> tuple[float, float, float, float]:
        """Point (x, y), heading and curvature of the reference at the arc length s."""
        x, y, dx, dy, ddx, ddy = self._local(s, self._piece(s))
        return x, y, math.atan2(dy, dx), (dx * ddy - dy * ddx) / math.hypot(dx, dy) ** 3

    def project(self, x: float, y: float, s: float) -> float:
        """Arc length of the reference point closest to (x, y), found by Newton's method from s on
        the piece of the reference between stops that s lies on."""
        piece = self._piece(s)
        low = self.offsets[piece]
        high = self.offsets[piece + 1] if piece + 1 < len(self.offsets) else self.length
        for _ in range(8):
            px, py, dx, dy, ddx, ddy = self._local(s, piece)
            rx, ry = px - x, py - y
            speed = dx * dx + dy * dy
            curving = speed + rx * ddx + ry * ddy
            new = min(max(s - (rx * dx + ry * dy) / (curving if curving > 0 else speed), low), high)
            if abs(new - s) <= 1e-12:
                return new
            s = new
        return s
