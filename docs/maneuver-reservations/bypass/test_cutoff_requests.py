"""Mutation checks for an acknowledged return, release and dispatch on adjacent ticks."""

import gzip
import json
import unittest
from copy import deepcopy

from verify_cutoff_requests import (
    HERE,
    check_matrix,
    event_index,
    focal_evidence,
    shared_prefix,
)


class CutoffEvidenceMutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(HERE / "cutoff_requests.json.gz", "rt") as source:
            cls.report = json.load(source)
        cls.cfg = cls.report["geometry"]["boundary"]
        cls.base = next(
            r
            for r in cls.report["runs"]
            if r["focal_policy"] == "newest"
            and r["offset_ticks"] == 0
            and r["receipt_order"] == "after_choice"
            and r["native_dt_s"] == 0.05
        )
        cls.raw = dict(
            cls.base, **cls.report["trajectories"][cls.base["trajectory_id"]]
        )

    def test_missing_before_choice_control(self):
        rows = [r for r in self.report["runs"] if r["receipt_order"] != "before_choice"]
        with self.assertRaisesRegex(ValueError, "incomplete cutoff comparisons"):
            check_matrix(rows)

    def test_receipt_phase_swapped(self):
        with self.assertRaisesRegex(ValueError, "wrong side of dispatch"):
            focal_evidence(dict(self.raw, receipt_order="before_choice"), self.cfg)

    def test_false_offset(self):
        with self.assertRaisesRegex(ValueError, "release offset"):
            focal_evidence(dict(self.raw, offset_ticks=1), self.cfg)

    def test_earlier_publication_on_stop(self):
        events = deepcopy(self.raw["events"])
        ready = events[event_index(events, "ready", "A2")]
        ready["pending"]["A2"] = ready["t_s"]
        with self.assertRaisesRegex(ValueError, "published A2 early"):
            focal_evidence(dict(self.raw, events=events), self.cfg)

    def test_received_after_choice_listed_as_eligible(self):
        events = deepcopy(self.raw["events"])
        t = events[event_index(events, "release", "C1")]["t_s"]
        choice = next(e for e in events if e["kind"] == "choice" and e["t_s"] == t)
        choice["eligible"].append("A2")
        with self.assertRaisesRegex(ValueError, "eligible alternatives"):
            focal_evidence(dict(self.raw, events=events), self.cfg)

    def test_false_stop_timestamp(self):
        # The next observation is one supervisor tick later. A hold at the
        # workstation does not turn it into the first measured stopping time.
        events = deepcopy(self.raw["events"])
        ready = events[event_index(events, "ready", "A2")]
        ready["t_s"] = round(ready["t_s"] + self.raw["native_dt_s"], 9)
        with self.assertRaisesRegex(ValueError, "readiness|chronology"):
            focal_evidence(dict(self.raw, events=events), self.cfg)

    def test_wheels_restart_during_delivery(self):
        r = next(
            r
            for r in self.report["runs"]
            if r["offset_ticks"] == 1 and r["native_dt_s"] == 0.05
        )
        raw = dict(r, **self.report["trajectories"][r["trajectory_id"]])
        events = raw["events"]
        begin = events[event_index(events, "ready", "A2")]["t_s"]
        end = events[event_index(events, "offer", "A2")]["t_s"]
        samples = list(raw["physical_trace"])
        i = next(i for i, row in enumerate(samples) if begin < row[0] < end)
        samples[i] = deepcopy(samples[i])
        samples[i][2][0][3] = 1e-4
        with self.assertRaisesRegex(ValueError, "wheel state changed"):
            focal_evidence(dict(raw, physical_trace=samples), self.cfg)

    def test_prefix_checks_wheel_motion_at_release(self):
        events = self.raw["events"]
        t = events[event_index(events, "ready", "C1")]["t_s"]
        prefix = shared_prefix(self.raw, t)
        samples = list(self.raw["physical_trace"])
        i = next(i for i, row in enumerate(samples) if row[0] == t)
        samples[i] = deepcopy(samples[i])
        samples[i][2][1][0] += 0.0001
        self.assertNotEqual(
            prefix, shared_prefix(dict(self.raw, physical_trace=samples), t)
        )


if __name__ == "__main__":
    unittest.main()
