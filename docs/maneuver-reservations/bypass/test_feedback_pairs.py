"""Clock alignment and intersample checks for paired centre traces."""

import unittest

from feedback_pairs import centres, matched


class PairedTraceTests(unittest.TestCase):
    def test_curved_interval_requires_an_interior_allowance(self):
        # The robot heading starts tangent to both comparison paths.
        start = [[0.0, 0.0, 0.0, 0.010, 0.010]]
        left = dict(initial=start, trace=[[[0.008, 0.012]]])
        right = dict(initial=start, trace=[[[0.010, 0.010]], [[0.010, 0.010]]])
        result = centres(left, right, 0.01)
        self.assertEqual(result["common_wheel_intervals"], 1)
        self.assertEqual(result["extra_wheel_intervals"], [0, 1])
        self.assertGreater(result["interval_upper_mm"], result["sampled_peak_mm"])

    def test_shifted_initial_pose_is_rejected(self):
        a = dict(initial=[[0, 0, 0, 0, 0]])
        b = dict(initial=[[0, 0.01, 0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "different states"):
            centres(a, b, 0.01)

    def test_incomplete_pair_is_rejected(self):
        row = dict(setting="guarded", initial_offset_m=.010, dt=.050, h=.010, feedback="kanayama")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            list(matched([row]))
