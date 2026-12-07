import unittest

import numpy as np

from control.CollisionSectorDetector import CollisionSectorDetector, Sector, bezier_point

RADIUS = 0.4


def uncovered_conflicts(verts1, verts2, sectors1, sectors2, radius=RADIUS, n=300):
    """Dense-grid points closer than R that no paired sector box contains."""
    R = 2 * radius * 1.1
    grid = np.linspace(0, 1, n)
    pts1 = np.array([bezier_point(verts1, t) for t in grid])
    pts2 = np.array([bezier_point(verts2, t) for t in grid])
    dist = np.linalg.norm(pts1[:, None, :] - pts2[None, :, :], axis=2)
    boxes = [(a.t_l[0], a.t_u[0], b.t_l[0], b.t_u[0]) for a, b in zip(sectors1, sectors2)]
    return sum(
        not any(tl <= grid[i] <= tu and vl <= grid[j] <= vu for tl, tu, vl, vu in boxes)
        for i, j in zip(*np.nonzero(dist < R))
    )


class ProcessCurvePairTest(unittest.TestCase):

    def setUp(self):
        self.detector = CollisionSectorDetector()

    def detect(self, verts1, verts2, radius=RADIUS):
        return self.detector.process_curve_pair_multi(0, 0, verts1, 1, 0, verts2, radius, radius)

    def test_far_curves_have_no_sectors(self):
        self.assertEqual(self.detect([(0, 0), (5, 0), (10, 0)], [(0, 9), (5, 9), (10, 9)]), ([], []))

    def test_double_crossing_gives_one_resource_per_cluster(self):
        arch = [(0, 0), (5, 10), (10, 0)]
        line = [(-1, 2), (5, 2), (11, 2)]
        sectors1, sectors2 = self.detect(arch, line)

        self.assertEqual(len(sectors1), 2)
        self.assertEqual(len(sectors2), 2)
        ids = [s.resource_ids for s in sectors1]
        self.assertEqual(ids, [s.resource_ids for s in sectors2])
        self.assertEqual(len({rid for r in ids for rid in r}), 2)
        self.assertEqual(uncovered_conflicts(arch, line, sectors1, sectors2), 0)

    def test_conflict_at_curve_ends_reaches_the_end(self):
        curve1 = [(0, 0), (5, 0), (10, 0)]
        curve2 = [(0, 3), (5, 3), (10, 0.5)]
        sectors1, sectors2 = self.detect(curve1, curve2)

        self.assertEqual(sectors1[-1].t_u[0], 1.0)
        self.assertEqual(sectors2[-1].t_u[0], 1.0)
        self.assertEqual(uncovered_conflicts(curve1, curve2, sectors1, sectors2), 0)

    def test_curves_converging_at_their_ends(self):
        curve1 = [(2.0, 24.0), (2.0, 23.2), (8.0, 19.0)]
        curve2 = [(14.0, 24.0), (14.0, 23.2), (9.0, 19.0)]
        sectors1, sectors2 = self.detect(curve1, curve2, radius=0.8)

        self.assertEqual(len(sectors1), 1)
        self.assertEqual(uncovered_conflicts(curve1, curve2, sectors1, sectors2, radius=0.8), 0)
        self.assertLess(sectors2[0].t_l[0], 0.95)

    def test_random_pairs_are_fully_covered(self):
        rng = np.random.default_rng(7)
        for _ in range(25):
            verts1 = [tuple(p) for p in rng.uniform(0, 10, (3, 2))]
            verts2 = [tuple(p) for p in rng.uniform(0, 10, (3, 2))]
            sectors1, sectors2 = self.detect(verts1, verts2)
            self.assertEqual(len(sectors1), len(sectors2))
            self.assertEqual(uncovered_conflicts(verts1, verts2, sectors1, sectors2), 0,
                             f"uncovered conflict for {verts1} x {verts2}")


class MergeSectorsTest(unittest.TestCase):

    def test_merge_keeps_original_parts(self):
        detector = CollisionSectorDetector()
        raw = [
            Sector((0.1, 0), (0.3, 0), ["a"]),
            Sector((0.25, 0), (0.4, 0), ["b"]),
            Sector((0.6, 0), (0.7, 0), ["c"]),
        ]
        merged = detector.merge_sectors(raw)

        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].resource_ids, ["a", "b"])
        self.assertEqual(merged[0].parts, [(0.1, 0.3, ["a"]), (0.25, 0.4, ["b"])])
        self.assertEqual(merged[1].parts, [(0.6, 0.7, ["c"])])

    def test_gap_merge_keeps_parts(self):
        detector = CollisionSectorDetector()
        raw = [Sector((0.1, 0), (0.3, 0), ["a"]), Sector((0.32, 0), (0.5, 0), ["b"])]
        merged = detector.merge_sectors(raw, gap_tolerance=0.05)

        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].t_l[0], merged[0].t_u[0]), (0.1, 0.5))
        self.assertEqual([p[2] for p in merged[0].parts], [["a"], ["b"]])

    def test_private_sector_has_no_parts(self):
        self.assertEqual(Sector((0.0, 0), (1.0, 0), []).parts, [])


if __name__ == "__main__":
    unittest.main()
