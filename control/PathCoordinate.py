from bisect import bisect_right


class PathCoordinate:
    """Global distance coordinate s along a robot path made of consecutive curves.

    Uses the same per-curve lengths as the robot motion (t advances by v * dt / L),
    so s = offset[curve] + t * length[curve] grows exactly with the travelled distance.
    """

    def __init__(self, lengths: list[float]):
        self.lengths = [float(length) for length in lengths]
        self.offsets = []
        total = 0.0
        for length in self.lengths:
            self.offsets.append(total)
            total += length
        self.total = total

    def s(self, curve_idx: int, t: float) -> float:
        return self.offsets[curve_idx] + t * self.lengths[curve_idx]

    def locate(self, s: float) -> tuple[int, float]:
        """Inverse of s(): (curve_idx, t) of a distance along the path."""
        if not self.lengths:
            return 0, 0.0
        curve_idx = min(max(bisect_right(self.offsets, s) - 1, 0), len(self.lengths) - 1)
        length = self.lengths[curve_idx]
        t = (s - self.offsets[curve_idx]) / length if length > 0 else 0.0
        return curve_idx, min(max(t, 0.0), 1.0)
