"""Mutation tests for the corridor trace to exact-permit boundary (stdlib only)."""

import copy
from fractions import Fraction
import json
from pathlib import Path
import unittest

from export_corridor import segments, tree, validate


TRACE = (
    Path(__file__).resolve().parents[3]
    / "docs/maneuver-reservations/evidence/corridor-executor.json"
)


class CorridorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = json.loads(TRACE.read_text())

    def changed(self, phase, robot, change):
        data = copy.deepcopy(self.trace)
        capture = next(c for c in data["captures"] if c["phase"] == phase)
        change(capture["vehicles"][robot])
        with self.assertRaises((ValueError, KeyError)):
            validate(data)

    def test_selected_inverse_bins_enclose_both_permissions(self):
        old, new = validate(self.trace)
        self.assertEqual(old[0]["executor"]["enclosing_end"], [1, 9 / 64])
        self.assertEqual(old[1]["enclosing_start"], [1, 6 / 64])
        self.assertEqual(segments(self.trace, old[1]), segments(self.trace, new[1]))
        self.assertEqual(len(segments(self.trace, old[0])), 2)
        pieces = segments(self.trace, new[0])
        self.assertGreater(len(pieces), 21)
        for (prev, _, hi), (nxt, lo, _) in zip(pieces, pieces[1:]):
            self.assertEqual((hi, lo), (1, 0))
            self.assertEqual(prev[-1], nxt[0])

    def test_route_substitution_with_same_scalar(self):
        old = self.trace["captures"][0]["vehicles"][0]
        self.changed(
            "after_commit", 0, lambda v: v.update(route_and_coordinate=old["route_and_coordinate"])
        )

    def test_stale_horizon_claimed_as_published(self):
        self.changed("after_commit", 0, lambda v: v.update(executor=v["supervisor"]))

    def test_route_end_cannot_represent_a_shorter_interval(self):
        self.changed("after_sync", 0, lambda v: v["executor"].update(end=[10, 1.0]))

    def test_raw_endpoint_is_shorter_than_certified_knot_cover(self):
        self.changed(
            "before_commit", 0, lambda v: v["executor"].update(enclosing_end=v["executor"]["end"])
        )

    def test_cannot_use_physical_radius_alone(self):
        self.changed("before_commit", 0, lambda v: v.update(safety_radius_m=v["radius_m"]))

    def test_shuffling_synchronization_and_motion_fails(self):
        data = copy.deepcopy(self.trace)
        data["captures"][2], data["captures"][3] = data["captures"][3], data["captures"][2]
        with self.assertRaisesRegex(ValueError, "scheduler"):
            validate(data)

    def test_tangent_and_overlapping_closed_discs_have_no_witness(self):
        p = (((0, 0),) * 3, Fraction(0), Fraction(0))
        for x in (2, 1):
            q = (((x, 0),) * 3, Fraction(0), Fraction(0))
            with self.subTest(x=x), self.assertRaisesRegex(ValueError, "inconclusive"):
                tree(p, q, Fraction(2))


if __name__ == "__main__":
    unittest.main()
