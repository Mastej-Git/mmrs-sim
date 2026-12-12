"""Mutation checks for the wheel comparison and the archived crossing control."""

import copy
import gzip
import json
import unittest
from hashlib import sha256
from pathlib import Path

from feedback_cases_verify import inspect_run, replay_tracking


class FeedbackCasesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).parent
        with gzip.open(root / "feedback_cases.jsonl.gz", "rt") as source:
            cls.geometry = json.loads(next(source))["geometry"]["cross_reference"]
            cls.kanayama = json.loads(next(source))
            cls.samson = json.loads(next(source))
        cls.paths = {
            "A": cls.geometry["revised_path_A"],
            "B": cls.geometry["nominal"]["B"],
        }
        with gzip.open(root / "revised_aisles.json.gz", "rt") as source:
            old = json.load(source)["layouts"][0]["runs"]
            cls.published = next(
                r for r in old if r["policy"] == "fixed_offer" and r["dt"] == 0.05
            )

    def test_published_crossing_control(self):
        ticks = [[r[:6] for r in row] for row in self.kanayama["trace"]]
        raw = json.dumps(ticks, allow_nan=False, separators=(",", ":")).encode()
        self.assertEqual(sha256(raw).hexdigest(), self.published["trajectory"])
        self.assertEqual(self.kanayama["fixed_events"], self.published["fixed_events"])

    def test_swapping_law_label_changes_wheel_commands(self):
        altered = dict(self.samson, feedback="kanayama")
        with self.assertRaisesRegex(ValueError, "wheel command"):
            replay_tracking(altered, self.paths, ("A", "B"))

    def test_forged_initial_pose(self):
        altered = dict(self.kanayama, initial=copy.deepcopy(self.kanayama["initial"]))
        altered["initial"][0][1] += 0.005
        with self.assertRaisesRegex(ValueError, "wrong offset"):
            replay_tracking(altered, self.paths, ("A", "B"))

    def test_forged_reference_step(self):
        row = copy.deepcopy(self.kanayama["trace"][0])
        row[0][-1] += 0.008
        altered = dict(self.kanayama, trace=[row])
        with self.assertRaisesRegex(ValueError, "wheel command"):
            replay_tracking(altered, self.paths, ("A", "B"))

    def test_rejoin_while_wheels_are_moving(self):
        altered = dict(self.kanayama, rejoin_ack_s=self.kanayama["rejoin_ack_s"] - 0.25)
        with self.assertRaisesRegex(ValueError, "rejoin acknowledged"):
            inspect_run(altered, self.geometry)


if __name__ == "__main__":
    unittest.main()
