"""Mutations that distinguish an occupied reconnect guard from occupied floor."""

import gzip
import json
import unittest
from copy import deepcopy

from verify_guard_requests import (
    HERE,
    audit_case,
    check_model,
    check_reflection,
    check_scans,
    event,
    reconnect_witness,
)


class GuardEvidenceMutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(HERE / "guard_requests.json.gz", "rt") as source:
            cls.report = json.load(source)
        cls.cfg = cls.report["geometry"]["guarded"]
        cls.model = check_model(cls.cfg, True)
        run = next(
            r
            for r in cls.report["runs"]
            if r["setting"] == "guarded"
            and r["dispatch"] == "release_batch"
            and r["policy"] == "receipt"
            and r["native_dt_s"] == 0.05
        )
        cls.trial = dict(run, **cls.report["trajectories"][run["trajectory_id"]])
        cls.first = {}
        for e in run["events"]:
            if e["kind"] == "scan":
                cls.first.update(e["first_eligible"])

    def test_false_cell_free_diagnosis(self):
        events = deepcopy(self.trial["events"])
        scan = next(
            e for e in events if e["kind"] == "scan" and "A2" in e["unavailable"]
        )
        scan["unavailable"]["A2"]["occupied"]["zone:4,2"] = "C"
        with self.assertRaisesRegex(ValueError, "eligibility or blockers"):
            check_scans(dict(self.trial, events=events), self.model[1], self.first, True)

    def test_false_banker_denial(self):
        events = deepcopy(self.trial["events"])
        scan = next(
            e for e in events if e["kind"] == "scan" and "A2" in e["unavailable"]
        )
        scan["unavailable"]["A2"]["reason"] = "unsafe_allocation"
        with self.assertRaisesRegex(ValueError, "eligibility or blockers"):
            check_scans(dict(self.trial, events=events), self.model[1], self.first, True)

    def test_request_time_substituted_for_eligibility(self):
        events = deepcopy(self.trial["events"])
        scan = next(
            e for e in events if e["kind"] == "scan" and "A2" in e["unavailable"]
        )
        scan["first_eligible"]["A2"] = event(events, "offer", "A2")["t_s"]
        with self.assertRaisesRegex(ValueError, "first-eligibility timestamp"):
            check_scans(dict(self.trial, events=events), self.model[1], self.first, True)

    def test_wrong_gate_at_competition(self):
        events = deepcopy(self.trial["events"])
        scan = next(
            e
            for e in events
            if e["kind"] == "scan" and e["batch_closed"] and "B1" in e["eligible"]
        )
        scan["batch_closed"] = False
        with self.assertRaisesRegex(ValueError, "dispatch hold"):
            check_scans(dict(self.trial, events=events), self.model[1], self.first, True)

    def test_priority_names_interchanged(self):
        with self.assertRaisesRegex(ValueError, "wrong selection or eligible set"):
            audit_case(
                self.report,
                self.cfg,
                self.model,
                dict(self.trial, policy="first_eligible"),
            )

    def test_cell_only_cover(self):
        geometry = deepcopy(self.cfg)
        geometry["patches"]["C1"]["foreign_guard_stages"].remove("A6")
        with self.assertRaisesRegex(ValueError, "wrong foreign guards"):
            check_model(geometry, True)

    def test_control_endpoints_changed(self):
        clear = deepcopy(self.report["geometry"]["clear"])
        clear["patches"]["C1"]["pieces"][-1][-1][1] += 0.005
        with self.assertRaisesRegex(ValueError, "reflected bypass"):
            check_reflection(self.cfg, clear)

    def test_guard_witness_must_hit_nominal_stage(self):
        with self.assertRaisesRegex(ValueError, "no overlapping centre-path"):
            reconnect_witness(self.report["geometry"]["clear"])


if __name__ == "__main__":
    unittest.main()
