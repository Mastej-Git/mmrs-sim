"""Fault-injection regressions for the steering-limited prospective-stop audit."""

import copy
import gzip
import json
import unittest
from pathlib import Path

from feedback_braking_verify import audit_run
from verify_layouts import read_geometry


class BrakeReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(Path(__file__).with_name("feedback_braking.json.gz")) as source:
            data = json.load(source)
        cls.g, cls.splines = data["geometry"], data["splines"]
        _, cls.tokens, cls.reservation, _ = read_geometry(cls.g)
        cls.run_data = next(
            r
            for r in data["runs"]
            if r["law"] == "samson"
            and r["offset_m"] == 0.025
            and r["yaw_rad_s"] == 0.30
            and r["dt_s"] == 0.05
        )

    def verify(self, run):
        return audit_run(run, self.g, self.splines, self.tokens, self.reservation)

    def test_recorded_brake(self):
        result = self.verify(self.run_data)
        self.assertEqual(
            (result["brake_trigger_s"], result["final_rest_s"]), (8.32, 8.60)
        )
        self.assertFalse(result["goals_s"])
        self.assertLessEqual(result["body_guide_upper_mm"], 50.0)

    def test_wrong_controller(self):
        run = copy.deepcopy(self.run_data)
        run["law"] = "kanayama"
        with self.assertRaisesRegex(ValueError, "applied wheels"):
            self.verify(run)

    def test_changed_proposed_stop(self):
        run = copy.deepcopy(self.run_data)
        run["alarm"]["candidate_bounds_m"][0] -= 0.002
        with self.assertRaisesRegex(ValueError, "prospective stop bound"):
            self.verify(run)

    def test_reference_advances_while_braking(self):
        run = copy.deepcopy(self.run_data)
        run["trace"][run["alarm"]["step"]]["ref"] = run["alarm"]["proposed_ref"]
        with self.assertRaisesRegex(
            ValueError, "reference advanced after protective brake"
        ):
            self.verify(run)

    def test_lost_cover(self):
        run = copy.deepcopy(self.run_data)
        run["final_allocation"]["owners"].clear()
        with self.assertRaisesRegex(ValueError, "end allocation"):
            self.verify(run)

    def test_edited_spline(self):
        run = copy.deepcopy(self.run_data)
        run["trace"][50]["ref"][0][4] += 0.003
        with self.assertRaisesRegex(ValueError, "spline pose"):
            self.verify(run)


if __name__ == "__main__":
    unittest.main()
