import unittest

from control.PathCoordinate import PathCoordinate


class PathCoordinateTest(unittest.TestCase):

    def setUp(self):
        self.coord = PathCoordinate([2.0, 3.0, 5.0])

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


if __name__ == "__main__":
    unittest.main()
