import unittest

import numpy as np

from control import Bezier
from control.PathCoordinate import PathCoordinate
from tests.test_sector_layout import make_agv

CURVED = [[(0.0, 0.0), (2.0, 3.0), (5.0, 1.0)], [(5.0, 1.0), (8.0, -1.0), (9.0, 2.0)],
          [(9.0, 2.0), (10.0, 5.0), (6.0, 6.0)]]


class PathCoordinateTest(unittest.TestCase):

    def setUp(self):
        self.coord = PathCoordinate.straight([2.0, 3.0, 5.0])

    def test_s_accumulates_curve_lengths(self):
        self.assertEqual(self.coord.total, 10.0)
        self.assertAlmostEqual(self.coord.s(0, 0.5), 1.0)
        self.assertAlmostEqual(self.coord.s(1, 0.0), 2.0)
        self.assertAlmostEqual(self.coord.s(2, 1.0), 10.0)

    def test_end_of_curve_is_start_of_next(self):
        self.assertAlmostEqual(self.coord.s(0, 1.0), self.coord.s(1, 0.0))
        self.assertAlmostEqual(self.coord.s(1, 1.0), self.coord.s(2, 0.0))

    def test_locate_inverts_s(self):
        for curve_idx, t in [(0, 0.25), (1, 0.5), (2, 0.9)]:
            located_idx, located_t = self.coord.locate(self.coord.s(curve_idx, t))
            self.assertEqual(located_idx, curve_idx)
            self.assertAlmostEqual(located_t, t)

    def test_locate_clamps_outside_path(self):
        self.assertEqual(self.coord.locate(-1.0), (0, 0.0))
        self.assertEqual(self.coord.locate(11.0), (2, 1.0))

    def test_empty_path(self):
        empty = PathCoordinate([])
        self.assertEqual(empty.total, 0.0)
        self.assertEqual(empty.locate(3.0), (0, 0.0))


class CurvedPathCoordinateTest(unittest.TestCase):

    def setUp(self):
        self.coord = PathCoordinate(CURVED)

    def test_lengths_are_arc_lengths(self):
        for curve, length in zip(CURVED, self.coord.lengths):
            self.assertAlmostEqual(length, Bezier.chord_length(curve, 200000), places=6)

    def test_locate_inverts_s(self):
        for s in np.linspace(0.0, self.coord.total, 301):
            self.assertAlmostEqual(self.coord.s(*self.coord.locate(s)), s, places=10)

    def test_equal_steps_of_s_are_equal_distances(self):
        ds = self.coord.total / 2000
        points = [Bezier.point(CURVED[i], t) for i, t in (self.coord.locate(k * ds) for k in range(2001))]
        np.testing.assert_allclose(np.linalg.norm(np.diff(points, axis=0), axis=1), ds, rtol=5e-3)

    def test_robot_moves_at_its_velocity(self):
        agv = make_agv(CURVED)
        dt = 0.01
        position = agv.get_render_pos()
        for _ in range(100000):
            agv.step(dt)
            if agv.state.status == "finished":
                break
            new_position = agv.get_render_pos()
            self.assertAlmostEqual(np.linalg.norm(new_position - position),
                                   agv.motion_controller.current_velocity * dt, delta=1e-4 * dt)
            position = new_position
        self.assertEqual(agv.state.status, "finished")


if __name__ == "__main__":
    unittest.main()
