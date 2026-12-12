"""Checks at the current-simulator to quadratic-certificate extraction boundary."""
import contextlib
from fractions import Fraction
import io
import math
from types import SimpleNamespace
import unittest

from export_permits import refine_permits, replay, snapshot, validate_partition
from regression_fixture import build_regression_supervisor


def interval_union(pieces):
    """Canonical covered parameter sets, grouped by the unchanged parent curve."""
    by_parent = {}
    for parent, lo, hi in pieces:
        by_parent.setdefault(parent, []).append((lo, hi))
    result = {}
    for parent, intervals in by_parent.items():
        merged = []
        for lo, hi in sorted(intervals):
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
            else:
                merged.append((lo, hi))
        result[parent] = merged
    return result


class ExportBoundaryTest(unittest.TestCase):
    def test_radius_is_the_complete_current_profile_safety_radius(self):
        with contextlib.redirect_stdout(io.StringIO()):
            supervisor = build_regression_supervisor()
        rows = snapshot(supervisor)
        for robot in supervisor.agvs:
            self.assertEqual(rows[robot.id][0], Fraction(robot.profile.safety_radius))
            self.assertGreater(rows[robot.id][0], Fraction(robot.radius))

    def test_cubic_runtime_path_is_rejected(self):
        robot = SimpleNamespace(
            id=0, radius=0.4, safety_radius=0.44,
            path=[[(0, 0), (1, 0), (2, 0), (3, 0)]],
            coord=SimpleNamespace(lengths=[3]),
            state=SimpleNamespace(current_curve_idx=0, current_t=0),
        )
        supervisor = SimpleNamespace(
            agvs=[robot],
            net_supervisor=SimpleNamespace(stages={0: SimpleNamespace(acquired=0)}),
            mmrs_net=SimpleNamespace(routes={0: SimpleNamespace(acquisitions=[], horizon=lambda _: math.inf)}),
        )
        with self.assertRaisesRegex(ValueError, "requires degree 2, got 3"):
            snapshot(supervisor)

    def test_exact_partition_accepts_non_dyadic_endpoints(self):
        parent = ((0, 0), (1, 1), (2, 0))
        lo, hi = Fraction(1, 7), Fraction(13, 17)
        bounds = [lo + (hi - lo) * k / 4 for k in range(5)]
        validate_partition((parent, lo, hi), [(parent, a, b) for a, b in zip(bounds, bounds[1:])])

    def test_partition_rejects_gaps_overlap_extension_or_parent_change(self):
        parent = ((0, 0), (1, 1), (2, 0))
        other = ((0, 0), (1, 2), (2, 0))
        half = Fraction(1, 2)
        bad = [
            [],
            [(parent, 0, half)],
            [(parent, 0, half), (parent, Fraction(3, 4), 1)],
            [(parent, 0, Fraction(3, 4)), (parent, half, 1)],
            [(parent, 0, 2)],
            [(parent, 0, half), (other, half, 1)],
        ]
        for parts in bad:
            with self.subTest(parts=parts), self.assertRaises(ValueError):
                validate_partition((parent, 0, 1), parts)

    def test_actual_event_refinement_preserves_all_old_and_new_permissions(self):
        with contextlib.redirect_stdout(io.StringIO()):
            events = replay()
        changed = False
        for name, _, before, after in events:
            refined_before, refined_after = refine_permits(before, after)
            for original, refined in [(before, refined_before), (after, refined_after)]:
                self.assertEqual(set(original), set(refined), name)
                for robot, (radius, pieces) in original.items():
                    new_radius, new_pieces = refined[robot]
                    self.assertEqual(radius, new_radius, (name, robot))
                    self.assertEqual(interval_union(pieces), interval_union(new_pieces), (name, robot))
                    changed |= len(new_pieces) > len(pieces)
        self.assertTrue(changed, "the regression must exercise nontrivial interval refinement")

    def test_overlapping_permissions_fail_instead_of_being_omitted(self):
        parked = (((0, 0), (0, 0), (0, 0)), Fraction(0), Fraction(0))
        rows = {0: (Fraction(1), [parked]), 1: (Fraction(1), [parked])}
        with self.assertRaisesRegex(ValueError, "no geometric certificate"):
            refine_permits(rows, rows)


if __name__ == "__main__":
    unittest.main()
