"""Planar Bézier curves of any degree, given by their control points."""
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
