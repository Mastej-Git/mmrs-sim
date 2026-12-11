from bisect import bisect_right

from control.Bezier import ArcLength


class PathCoordinate:
    """Global arc-length coordinate s along a robot path made of consecutive Bézier curves.

    s(curve_idx, t) is the distance travelled from the start of the path and locate(s)
    its inverse; both use the same arc-length tables of the curves (see ArcLength).
    """

    def __init__(self, curves: list):
        self.arcs = [ArcLength(curve) for curve in curves]
        self.lengths = [arc.length for arc in self.arcs]
        self.offsets = []
        total = 0.0
        for length in self.lengths:
            self.offsets.append(total)
            total += length
        self.total = total

    @classmethod
    def straight(cls, lengths: list[float]) -> "PathCoordinate":
        """Coordinate of a straight path of segments with the given lengths; s is linear in t."""
        curves, x = [], 0.0
        for length in lengths:
            curves.append([(x, 0.0), (x + length, 0.0)])
            x += length
        return cls(curves)

    def s(self, curve_idx: int, t: float) -> float:
        return self.offsets[curve_idx] + self.arcs[curve_idx].s(t)

    def locate(self, s: float) -> tuple[int, float]:
        """Inverse of s(): (curve_idx, t) of a distance along the path."""
        if not self.arcs:
            return 0, 0.0
        curve_idx = min(max(bisect_right(self.offsets, s) - 1, 0), len(self.arcs) - 1)
        return curve_idx, self.arcs[curve_idx].t(s - self.offsets[curve_idx])
