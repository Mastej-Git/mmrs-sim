"""Fault injection for the paired bypass evidence. Uses the frozen run bundle."""

import gzip
import json
import unittest
from copy import deepcopy

from verify_dual_bypass import HERE, audit_run, event_history, model, physical_motion


class DualBypassMutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(HERE / "dual_bypass.json.gz", "rt") as source:
            cls.report = json.load(source)
        cls.geometry = model(cls.report, "shared")
        cls.record = next(
            run
            for run in cls.report["runs"]
            if run["setting"] == "shared"
            and run["order"] == ["A", "B"]
            and run["physical_dt_s"] == 0.01
        )
        cls.native = dict(cls.record["trace"])
        cls.physical = {t: (refs, poses) for t, refs, poses in cls.record["physical_trace"]}

    def replay(self, events):
        return event_history(
            self.geometry, events, self.record["order"], self.native, self.physical
        )

    def test_omitted_common_cell(self):
        report = dict(self.report, settings=deepcopy(self.report["settings"]))
        report["settings"]["shared"]["certificates"]["B"]["zone_cells"].remove([1, 1])
        with self.assertRaisesRegex(ValueError, "floor-cell cover"):
            model(report, "shared")

    def test_missing_blocker(self):
        events = deepcopy(self.record["events"])
        denied = next(e for e in events if e["kind"] == "denied")
        denied["blocking"].pop("zone:1,1")
        with self.assertRaisesRegex(ValueError, "intersection"):
            self.replay(events)

    def test_double_grant(self):
        events = deepcopy(self.record["events"])
        retry = deepcopy(
            next(e for e in events if e["kind"] == "start_maneuver" and e["robot"] == "B")
        )
        retry["t_s"] = self.record["offer_s"]
        events.insert(next(i for i, e in enumerate(events) if e["kind"] == "denied"), retry)
        with self.assertRaisesRegex(ValueError, "nonexclusive covers"):
            self.replay(events)

    def test_invalid_banker_witness(self):
        events = deepcopy(self.record["events"])
        grant = next(e for e in events if e["kind"] == "start_maneuver")
        grant["state"]["order"] = ["A", "A"]
        with self.assertRaisesRegex(ValueError, "Banker order"):
            self.replay(events)

    def test_release_before_measured_stop(self):
        events = deepcopy(self.record["events"])
        release = next(e for e in events if e["kind"] == "finish_maneuver")
        release["t_s"] = round(release["t_s"] - 0.1, 9)
        with self.assertRaisesRegex(ValueError, "stopped reference|physical stop"):
            self.replay(events)

    def test_missing_retry(self):
        run = dict(self.record, attempts={**self.record["attempts"], "B": 1})
        with self.assertRaisesRegex(ValueError, "retry count"):
            audit_run(self.report, self.geometry, run)

    def test_wheel_pose_jump(self):
        marks, grants, *_ = self.replay(self.record["events"])
        trace = self.record["physical_trace"].copy()
        trace[1] = deepcopy(trace[1])
        trace[1][2][0][0] += 0.001
        with self.assertRaisesRegex(ValueError, "inconsistent differential-drive pose"):
            physical_motion(
                self.geometry,
                dict(self.record, physical_trace=trace),
                marks,
                grants,
                0.17,
                0.05,
                0.025,
            )

    def test_premature_goal(self):
        marks, grants, *_ = self.replay(self.record["events"])
        run = dict(self.record, physical_goal_s=self.record["completion_s"])
        with self.assertRaisesRegex(ValueError, "parking clocks"):
            physical_motion(self.geometry, run, marks, grants, 0.17, 0.05, 0.025)


if __name__ == "__main__":
    unittest.main()
