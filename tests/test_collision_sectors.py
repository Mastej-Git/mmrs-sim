import unittest

import numpy as np

from control import Bezier
from control.CollisionSectorDetector import CollisionSectorDetector, Sector, is_convoy_cell

MIN_DIST = 0.88


def uncovered_conflicts(verts1, verts2, sectors1, sectors2, min_dist=MIN_DIST, n=300):
    """Dense-grid points closer than min_dist that no paired sector box contains."""
    boxes = [(a.t_l[0], a.t_u[0], b.t_l[0], b.t_u[0]) for a, b in zip(sectors1, sectors2)]
    return uncovered_by_boxes(verts1, verts2, boxes, min_dist, n)


def uncovered_by_boxes(verts1, verts2, boxes, min_dist=MIN_DIST, n=300):
    """Dense-grid points closer than min_dist that no (tl, tu, vl, vu) box contains."""
    grid = np.linspace(0, 1, n)
    pts1 = Bezier.point(verts1, grid)
    pts2 = Bezier.point(verts2, grid)
    dist = np.linalg.norm(pts1[:, None, :] - pts2[None, :, :], axis=2)
    return sum(
        not any(tl <= grid[i] <= tu and vl <= grid[j] <= vu for tl, tu, vl, vu in boxes)
        for i, j in zip(*np.nonzero(dist < min_dist))
    )


class ProcessCurvePairTest(unittest.TestCase):

    def setUp(self):
        self.detector = CollisionSectorDetector()

    def detect(self, verts1, verts2, min_dist=MIN_DIST):
        return self.detector.process_curve_pair_multi(0, 0, verts1, 1, 0, verts2, min_dist)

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
        sectors1, sectors2 = self.detect(curve1, curve2, min_dist=1.76)

        self.assertEqual(len(sectors1), 1)
        self.assertEqual(uncovered_conflicts(curve1, curve2, sectors1, sectors2, min_dist=1.76), 0)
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


class ConvoyCellsTest(unittest.TestCase):

    CELL = 0.24
    SAFETY = 0.48
    LANE = [(0.0, 0.0), (1.5, 0.0), (3.0, 0.0)]

    def zones(self, verts1, verts2, cell=CELL):
        return CollisionSectorDetector().curve_pair_zones(verts1, verts2, self.SAFETY, cell)

    def assert_cells(self, verts1, verts2, length):
        """The conflicts of curves the robots drive the same way are cut into cells `length` m long
        along them, passed in the same order on both curves and covering every conflict."""
        zones = self.zones(verts1, verts2)
        self.assertTrue(all(cell is not None for _, cell, _ in zones))
        boxes = [box for _, _, box in zones]
        self.assertGreaterEqual(len(boxes), int(length / self.CELL))
        for index in (0, 1, 2, 3):
            starts = [box[index] for box in boxes]
            self.assertEqual(starts, sorted(starts))
        self.assertEqual(uncovered_by_boxes(verts1, verts2, boxes, self.SAFETY), 0)
        return boxes

    def test_a_lane_driven_the_same_way_is_cut_into_cells(self):
        boxes = self.assert_cells(self.LANE, self.LANE, 3.0)
        # A cell spans its length and the conflict around it on each path, the band of the safety distance
        for tl, tu, vl, vu in boxes[1:-1]:
            self.assertLess((tu - tl) * 3.0, self.CELL + self.SAFETY + 0.1)

    def test_a_shared_arc_and_lanes_side_by_side_are_cut_into_cells(self):
        arc = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]
        self.assert_cells(arc, arc, 3.0)
        beside = [(0.0, 0.46), (1.5, 0.46), (3.0, 0.46)]
        self.assert_cells(self.LANE, beside, 3.0)

    def test_head_on_and_right_angle_conflicts_stay_whole(self):
        crossing = [(1.5, -1.5), (1.5, 0.0), (1.5, 1.5)]
        for other in (self.LANE[::-1], crossing):
            self.assertEqual([cell for _, cell, _ in self.zones(self.LANE, other)], [None])

    def test_without_a_cell_length_every_cluster_is_one_zone(self):
        detector = CollisionSectorDetector()
        self.assertEqual(self.zones(self.LANE, self.LANE, None),
                         [(0, None, box) for box in detector.curve_pair_boxes(self.LANE, self.LANE, self.SAFETY)])

    def test_cells_are_told_by_their_resource_ids(self):
        detector = CollisionSectorDetector()
        self.assertTrue(is_convoy_cell(detector.get_resource_key(0, "1", 1, "b2", 0, 3)))
        self.assertFalse(is_convoy_cell(detector.get_resource_key(0, "1", 1, "b2", 0)))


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
