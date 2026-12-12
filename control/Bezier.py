"""Planar Bézier curves of any degree, given by their control points."""
from bisect import bisect_right
from math import comb

import numpy as np


def _lerp(p: np.ndarray, q: np.ndarray, t: float) -> np.ndarray:
    return p + t * (q - p)


def _as_tuple(p) -> tuple:
    return tuple(float(x) for x in p)


def point(verts, t):
    """Point at t; for an array of t one point per row."""
    n = len(verts) - 1
    if isinstance(t, (float, int)):
        t = float(t)
        s = 1.0 - t
        x = y = 0.0
        for i, (px, py) in enumerate(verts):
            c = comb(n, i) * s ** (n - i) * t ** i
            x, y = x + c * px, y + c * py
        return np.array([x, y])
    pts = np.asarray(verts, dtype=float)
    t = np.asarray(t, dtype=float)
    s = 1.0 - t
    out = 0.0
    for i in range(n + 1):
        out = out + (comb(n, i) * s ** (n - i) * t ** i)[..., None] * pts[i]
    return out


def hodograph(verts) -> np.ndarray:
    """Control points of the derivative curve dB/dt."""
    pts = np.asarray(verts, dtype=float)
    return (len(pts) - 1) * np.diff(pts, axis=0)


def derivative(verts, t):
    return point(hodograph(verts), t)


def curvature(verts, t):
    """Signed curvature at t, positive where the curve turns left."""
    if len(verts) < 3:
        return np.zeros(np.shape(t))
    first = hodograph(verts)
    d1, d2 = point(first, t), point(hodograph(first), t)
    return (d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]) / np.linalg.norm(d1, axis=-1) ** 3


def unit_tangent(verts, t: float) -> np.ndarray:
    """Unit tangent at t; the chord direction where the derivative vanishes."""
    d = derivative(verts, t)
    norm = np.linalg.norm(d)
    if norm > 1e-12:
        return d / norm
    chord = np.asarray(verts[-1], dtype=float) - np.asarray(verts[0], dtype=float)
    return chord / max(np.linalg.norm(chord), 1e-12)


def split(verts, t: float) -> tuple[list, list]:
    """De Casteljau split at t into the curves over [0, t] and [t, 1]."""
    row = [np.asarray(v, dtype=float) for v in verts]
    left, right = [row[0]], [row[-1]]
    while len(row) > 1:
        row = [_lerp(p, q, t) for p, q in zip(row, row[1:])]
        left.append(row[0])
        right.append(row[-1])
    return [_as_tuple(p) for p in left], [_as_tuple(p) for p in reversed(right)]


def elevate(verts) -> list:
    """The same curve with one more control point."""
    pts = np.asarray(verts, dtype=float)
    n = len(pts) - 1
    inner = [i / (n + 1) * pts[i - 1] + (1 - i / (n + 1)) * pts[i] for i in range(1, n + 1)]
    return [_as_tuple(p) for p in (pts[0], *inner, pts[-1])]


def _real_roots(coeffs) -> list[float]:
    """Real roots of a polynomial given highest degree first."""
    coeffs = list(coeffs)
    while coeffs and abs(coeffs[0]) <= 1e-12:
        coeffs.pop(0)
    if len(coeffs) == 2:
        return [-coeffs[1] / coeffs[0]]
    if len(coeffs) == 3:
        a, b, c = coeffs
        disc = b * b - 4 * a * c
        if disc < 0:
            return []
        sq = disc ** 0.5
        return [(-b - sq) / (2 * a), (-b + sq) / (2 * a)]
    if len(coeffs) > 3:
        return [float(r.real) for r in np.roots(coeffs) if abs(r.imag) <= 1e-12]
    return []


def aabb(verts, padding: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact axis-aligned bounding box, from the end points and the zeros of the derivative."""
    pts = np.asarray(verts, dtype=float)
    hodo = hodograph(pts)
    m = len(hodo) - 1
    candidates = [pts[0], pts[-1]]
    for axis in range(2):
        # Power-basis coefficients of the derivative component, highest degree first
        coeffs = [sum((-1) ** (k - i) * comb(m, k) * comb(k, i) * hodo[i, axis] for i in range(k + 1))
                  for k in range(m, -1, -1)]
        for root in _real_roots(coeffs):
            if 0.0 < root < 1.0:
                candidates.append(point(pts, root))
    candidates = np.array(candidates)
    return np.min(candidates, axis=0) - padding, np.max(candidates, axis=0) + padding


def max_speed(verts) -> float:
    """Upper bound of |dB/dt| on [0, 1]: the largest control point of the derivative."""
    return float(np.max(np.linalg.norm(hodograph(verts), axis=1)))


def chord_length(verts, samples: int):
    """Length of the polyline through the curve points at samples uniform values of t."""
    pts = point(verts, np.linspace(0.0, 1.0, samples))
    return np.sum(np.sqrt(np.sum(np.diff(pts, axis=0) ** 2, axis=1)))


_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(5)


class ArcLength:
    """Arc length s(t) of a curve and its inverse t(s).

    The length is integrated by Gauss-Legendre quadrature up to uniform knots of t. Between
    knots s(t) is the monotone cubic Hermite interpolant of the length and of the speed
    |dB/dt|, and t(s) inverts that same interpolant, so the two maps are exact inverses.
    A line segment has constant speed, so there s = t * length.
    """

    PIECES = 64

    def __init__(self, verts):
        if len(verts) == 2:
            self._s = None
            self.length = float(np.hypot(*np.subtract(verts[1], verts[0], dtype=float)))
            return
        n = self.PIECES
        knots = np.linspace(0.0, 1.0, n + 1)
        a, b = knots[:-1], knots[1:]
        nodes = (a + b)[:, None] / 2 + (b - a)[:, None] / 2 * _GL_NODES
        speed = np.linalg.norm(derivative(verts, nodes.ravel()), axis=1).reshape(nodes.shape)
        cumulative = np.concatenate([[0.0], np.cumsum(speed @ _GL_WEIGHTS * (b - a) / 2)])
        # Slopes with respect to the local parameter of a piece, limited to keep it monotone (Fritsch-Carlson)
        slopes = np.linalg.norm(derivative(verts, knots), axis=1) / n
        for k in range(n):
            rise = cumulative[k + 1] - cumulative[k]
            if rise <= 0.0:
                slopes[k] = slopes[k + 1] = 0.0
                continue
            alpha, beta = slopes[k] / rise, slopes[k + 1] / rise
            if alpha * alpha + beta * beta > 9.0:
                tau = 3.0 / (alpha * alpha + beta * beta) ** 0.5
                slopes[k], slopes[k + 1] = tau * alpha * rise, tau * beta * rise
        self._s = cumulative.tolist()
        self._slopes = slopes.tolist()
        self.length = self._s[-1]

    def _hermite(self, k: int, u: float) -> tuple[float, float]:
        """Interpolated length and its derivative at the local parameter u of piece k."""
        s0, s1, d0, d1 = self._s[k], self._s[k + 1], self._slopes[k], self._slopes[k + 1]
        u2 = u * u
        u3 = u2 * u
        value = (2 * u3 - 3 * u2 + 1) * s0 + (u3 - 2 * u2 + u) * d0 + (3 * u2 - 2 * u3) * s1 + (u3 - u2) * d1
        slope = (6 * u2 - 6 * u) * (s0 - s1) + (3 * u2 - 4 * u + 1) * d0 + (3 * u2 - 2 * u) * d1
        return value, slope

    def s(self, t: float) -> float:
        if self._s is None:
            return min(max(t, 0.0), 1.0) * self.length
        x = min(max(t, 0.0), 1.0) * self.PIECES
        k = min(int(x), self.PIECES - 1)
        return self._hermite(k, x - k)[0]

    def t(self, s: float) -> float:
        if s <= 0.0:
            return 0.0
        if s >= self.length:
            return 1.0
        if self._s is None:
            return s / self.length
        n = self.PIECES
        k = min(bisect_right(self._s, s) - 1, n - 1)
        rise = self._s[k + 1] - self._s[k]
        if rise <= 0.0:
            return k / n
        # Newton's method kept inside a shrinking bracket
        low, high = 0.0, 1.0
        u = (s - self._s[k]) / rise
        for _ in range(60):
            value, slope = self._hermite(k, u)
            error = value - s
            if abs(error) <= 1e-13:
                break
            if error > 0.0:
                high = u
            else:
                low = u
            u = u - error / slope if slope > 0.0 else -1.0
            if not low < u < high:
                u = (low + high) / 2
        return (k + u) / n
