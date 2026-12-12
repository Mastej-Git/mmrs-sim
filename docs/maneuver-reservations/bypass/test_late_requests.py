"""Fault injections for the later-request specimen. All tests replay recorded evidence."""

import gzip
import json
import unittest
from copy import deepcopy

from verify_dual_bypass import physical_motion
from verify_late_requests import HERE, audit_run, geometry, replay_events


class LaterRequestMutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(HERE / "late_requests.json.gz", "rt") as source:
            cls.report = json.load(source)
        cls.g = geometry(cls.report, cls.report["geometry"])
        cls.run_ab = next(
            r
            for r in cls.report["runs"]
            if r["arrival"] == "during" and r["policy"] == "fifo" and r["physical_dt_s"] == 0.01
        )

    def test_missing_common_cell(self):
        changed = deepcopy(self.report["geometry"])
        changed["certificates"]["C"]["zone_cells"].remove([1, 1])
        with self.assertRaisesRegex(ValueError, "floor-cell cover"):
            geometry(self.report, changed)

    def test_missing_foreign_guard(self):
        changed = deepcopy(self.report["geometry"])
        changed["certificates"]["C"]["foreign_guard_stages"].clear()
        with self.assertRaisesRegex(ValueError, "wrong foreign guards"):
            geometry(self.report, changed)

    def test_lost_older_request(self):
        events = [
            e for e in self.run_ab["events"] if not (e["kind"] == "offer" and e["robot"] == "B")
        ]
        with self.assertRaisesRegex(ValueError, "spurious request denial"):
            replay_events(self.g, dict(self.run_ab, events=events))

    def test_wrong_queue(self):
        with self.assertRaisesRegex(ValueError, "queue order violated"):
            replay_events(self.g, dict(self.run_ab, policy="newest"))

    def test_corrupted_blocker(self):
        events = deepcopy(self.run_ab["events"])
        denied = next(e for e in events if e["kind"] == "denied" and e["robot"] == "C")
        denied["blocking"]["zone:1,1"] = "B"
        with self.assertRaisesRegex(ValueError, "wrong blocking tokens"):
            replay_events(self.g, dict(self.run_ab, events=events))

    def test_release_before_measured_rejoin(self):
        events = deepcopy(self.run_ab["events"])
        release = next(e for e in events if e["kind"] == "finish_maneuver")
        release["t_s"] = round(release["t_s"] - 0.05, 9)
        with self.assertRaisesRegex(ValueError, "measured standstill|stopped reference"):
            replay_events(self.g, dict(self.run_ab, events=events))

    def test_missing_retry(self):
        attempts = dict(self.run_ab["attempts"], B=1)
        with self.assertRaisesRegex(ValueError, "retry count"):
            audit_run(self.report, self.g, dict(self.run_ab, attempts=attempts))

    def test_late_request_teleports(self):
        r = self.run_ab
        marks, offers, starts, *_ = replay_events(self.g, r)
        trace = r["physical_trace"].copy()
        trace[1] = deepcopy(trace[1])
        trace[1][2][2][0] += 0.1
        with self.assertRaisesRegex(ValueError, "inconsistent differential-drive pose"):
            physical_motion(
                self.g,
                dict(r, offer_s=offers["A"], physical_trace=trace),
                marks,
                starts,
                0.17,
                0.05,
                0.025,
            )


if __name__ == "__main__":
    unittest.main()
