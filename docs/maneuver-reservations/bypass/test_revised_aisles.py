"""Regression tests for the revised, matched stopped-workstation comparison."""

import copy
import gzip
import json
from pathlib import Path
import unittest

from revised_aisles_verify import check_motion, reported_permissions, verify_native, wheel_step


class RevisedAislesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(Path(__file__).with_name("revised_aisles.json.gz"), "rt") as source:
            data = json.load(source)
        cls.case = next(case for case in data["layouts"] if case["name"] == "parallel_toward")
        cls.fixed, cls.native = cls.case["runs"][:2]
        cls.trace = data["trajectories"][cls.fixed["trajectory"]]

    def test_partial_blocker_list(self):
        changed = copy.deepcopy(self.native)
        changed["native_audit"]["blocked_resources"].pop()
        with self.assertRaisesRegex(ValueError, "blocker set"):
            verify_native(changed, self.case["geometry"])

    def test_cutoff_before_rejoin(self):
        changed = copy.deepcopy(self.native)
        changed["native_audit"]["end_s"] += 0.1
        with self.assertRaisesRegex(ValueError, "acquisition cutoff"):
            verify_native(changed, self.case["geometry"])

    def test_withdrawn_neighbour_permission(self):
        changed = copy.deepcopy(self.native)
        changed["before"]["horizons_m"]["B"] = 2.30
        with self.assertRaisesRegex(ValueError, "incorrect pre-offer horizon"):
            reported_permissions(changed, self.case["geometry"])

    def test_rejoin_before_arrival(self):
        changed = copy.deepcopy(self.fixed)
        changed["rejoin_ack_s"] = changed["offer_s"] + changed["h"]
        with self.assertRaisesRegex(ValueError, "rejoin acknowledged"):
            check_motion(changed, self.case["geometry"], self.trace)

    def test_excess_wheel_acceleration(self):
        with self.assertRaisesRegex(ValueError, "wheel acceleration"):
            wheel_step([0, 0, 0, 0, 0], [0.2, 0.2], 0.01)

    def test_invalid_firing(self):
        changed = copy.deepcopy(self.native)
        witness = changed["native_audit"]["witness"]
        witness["sequence"] *= 2
        with self.assertRaisesRegex(ValueError, "disabled native firing"):
            verify_native(changed, self.case["geometry"])


if __name__ == "__main__":
    unittest.main()
