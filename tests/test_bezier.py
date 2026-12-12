import unittest
from math import comb

import numpy as np

from control import Bezier
from control.CollisionSectorDetector import CollisionSectorDetector
from tests.test_collision_sectors import uncovered_conflicts

QUADRATIC = [(0.0, 0.0), (2.0, 3.0), (5.0, 1.0)]
CUBIC = [(0.0, 0.0), (1.0, 4.0), (4.0, -2.0), (6.0, 1.0)]
QUINTIC = [(0.0, 0.0), (1.0, 2.0), (2.5, -1.0), (4.0, 3.0), (5.0, 0.5), (7.0, 1.0)]
GRID = np.linspace(0.0, 1.0, 201)


def bernstein_point(verts, t):
    n = len(verts) - 1
    return sum(comb(n, i) * (1 - t) ** (n - i) * t ** i * np.asarray(p, dtype=float) for i, p in enumerate(verts))


class BezierTest(unittest.TestCase):

    def test_quadratic_point_is_the_closed_form(self):
        p0, p1, p2 = map(np.array, QUADRATIC)
        for t in GRID:
            expected = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
            np.testing.assert_array_equal(Bezier.point(QUADRATIC, t), expected)

    def test_vectorised_points_match_single_points(self):
        for verts in (QUADRATIC, CUBIC, QUINTIC):
            np.testing.assert_allclose(Bezier.point(verts, GRID), [Bezier.point(verts, t) for t in GRID], atol=1e-12)
            np.testing.assert_allclose(Bezier.point(verts, GRID), [bernstein_point(verts, t) for t in GRID],
                                       atol=1e-12)

    def test_derivative_matches_finite_differences(self):
        h = 1e-6
        for verts in (QUADRATIC, CUBIC, QUINTIC):
            for t in np.linspace(0.05, 0.95, 10):
                numeric = (Bezier.point(verts, t + h) - Bezier.point(verts, t - h)) / (2 * h)
                np.testing.assert_allclose(Bezier.derivative(verts, t), numeric, atol=1e-5)

    def test_curvature_of_a_circle_and_its_sign(self):
        k = 4 / 3 * np.tan(np.pi / 8)
        arc = [(2.0, 0.0), (2.0, 2 * k), (2 * k, 2.0), (0.0, 2.0)]
        np.testing.assert_allclose(Bezier.curvature(arc, GRID), 0.5, rtol=0.025)
        np.testing.assert_allclose(Bezier.curvature(arc[::-1], GRID), -0.5, rtol=0.025)
        self.assertEqual(Bezier.curvature(QUADRATIC[::2], 0.3), 0.0)

    def test_unit_tangent_falls_back_to_the_chord(self):
        verts = [(0.0, 0.0), (0.0, 0.0), (3.0, 4.0)]
        np.testing.assert_allclose(Bezier.unit_tangent(verts, 0.0), [0.6, 0.8])

    def test_split_halves_trace_the_curve(self):
        for verts in (QUADRATIC, CUBIC, QUINTIC):
            left, right = Bezier.split(verts, 0.3)
            self.assertEqual((len(left), len(right)), (len(verts), len(verts)))
            for u in np.linspace(0, 1, 7):
                np.testing.assert_allclose(Bezier.point(left, u), Bezier.point(verts, 0.3 * u), atol=1e-12)
                np.testing.assert_allclose(Bezier.point(right, u), Bezier.point(verts, 0.3 + 0.7 * u),
                                           atol=1e-12)

    def test_elevation_keeps_the_curve_and_its_parameter(self):
        for verts in (QUADRATIC, CUBIC, QUINTIC):
            raised = Bezier.elevate(verts)
            self.assertEqual(len(raised), len(verts) + 1)
            np.testing.assert_allclose(Bezier.point(raised, GRID), Bezier.point(verts, GRID), atol=1e-12)

    def test_aabb_is_tight(self):
        dense = np.linspace(0.0, 1.0, 20001)
        for verts in (QUADRATIC, CUBIC, QUINTIC):
            low, high = Bezier.aabb(verts)
            pts = Bezier.point(verts, dense)
            np.testing.assert_allclose(low, pts.min(axis=0), atol=1e-6)
            np.testing.assert_allclose(high, pts.max(axis=0), atol=1e-6)
            self.assertTrue(np.all(low <= pts.min(axis=0) + 1e-12) and np.all(pts.max(axis=0) <= high + 1e-12))

    def test_max_speed_bounds_the_derivative(self):
        for verts in (QUADRATIC, CUBIC, QUINTIC):
            speeds = np.linalg.norm(Bezier.derivative(verts, GRID), axis=1)
            self.assertLessEqual(speeds.max(), Bezier.max_speed(verts) + 1e-12)

    def test_chord_length_converges_to_the_arc_length(self):
        straight = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]
        self.assertAlmostEqual(Bezier.chord_length(straight, 20), 3 * np.sqrt(2))
        self.assertLess(Bezier.chord_length(CUBIC, 20), Bezier.chord_length(CUBIC, 2000))
        self.assertAlmostEqual(Bezier.chord_length(CUBIC, 1000), Bezier.chord_length(CUBIC, 2000), places=4)



class ArcLengthTest(unittest.TestCase):

    def test_length_is_the_arc_length(self):
        for verts in (QUADRATIC, CUBIC, QUINTIC):
            self.assertAlmostEqual(Bezier.ArcLength(verts).length, Bezier.chord_length(verts, 200000), places=6)

    def test_t_inverts_s(self):
        for verts in (QUADRATIC, CUBIC, QUINTIC):
            arc = Bezier.ArcLength(verts)
            for t in GRID:
                self.assertAlmostEqual(arc.t(arc.s(t)), t, places=10)

    def test_s_is_monotone_from_zero_to_the_length(self):
        arc = Bezier.ArcLength(QUINTIC)
        values = [arc.s(t) for t in np.linspace(0.0, 1.0, 5001)]
        self.assertEqual(values[0], 0.0)
        self.assertEqual(values[-1], arc.length)
        self.assertTrue(all(b >= a for a, b in zip(values, values[1:])))

    def test_curve_that_turns_back_on_itself(self):
        arc = Bezier.ArcLength([(0.0, 0.0), (1.0, 0.0), (0.0, 0.0)])
        self.assertAlmostEqual(arc.length, 1.0)
        for t in GRID:
            self.assertAlmostEqual(arc.t(arc.s(t)), t, places=9)

    def test_line_segment_is_exact(self):
        arc = Bezier.ArcLength([(1.0, 1.0), (4.0, 5.0)])
        self.assertEqual(arc.length, 5.0)
        self.assertEqual((arc.s(0.2), arc.t(1.0)), (1.0, 0.2))

    def test_point_curve_has_zero_length(self):
        arc = Bezier.ArcLength([(1.0, 1.0)] * 3)
        self.assertEqual(arc.length, 0.0)
        self.assertEqual(arc.t(0.0), 0.0)


class HigherDegreeSectorTest(unittest.TestCase):

    def test_elevated_curves_get_the_same_conflicts(self):
        detector = CollisionSectorDetector()
        arch, line = [(0, 0), (5, 10), (10, 0)], [(-1, 2), (5, 2), (11, 2)]
        quadratic = detector.process_curve_pair_multi(0, 0, arch, 1, 0, line, 0.88)
        cubic = detector.process_curve_pair_multi(0, 0, Bezier.elevate(arch), 1, 0, Bezier.elevate(line), 0.88)
        self.assertEqual(len(quadratic[0]), len(cubic[0]))
        for a, b in zip(quadratic[0] + quadratic[1], cubic[0] + cubic[1]):
            self.assertAlmostEqual(a.t_l[0], b.t_l[0], delta=0.01)
            self.assertAlmostEqual(a.t_u[0], b.t_u[0], delta=0.01)

    def test_every_conflict_of_cubic_curves_lies_in_a_sector(self):
        detector = CollisionSectorDetector()
        rng = np.random.default_rng(3)
        for _ in range(20):
            verts1 = [tuple(p) for p in rng.uniform(0, 10, size=(4, 2))]
            verts2 = [tuple(p) for p in rng.uniform(0, 10, size=(4, 2))]
            sectors1, sectors2 = detector.process_curve_pair_multi(0, 0, verts1, 1, 0, verts2, 0.88)
            self.assertEqual(uncovered_conflicts(verts1, verts2, sectors1, sectors2), 0)


if __name__ == "__main__":
    unittest.main()
