"""Fault-injection tests for the physical returns and arbitration evidence."""

from copy import deepcopy
import gzip
import json
import unittest

from verify_recurring_requests import (
    HERE,
    audit_wheel_steps,
    check_parking,
    footprint_geometry,
    replay,
)


class RecurringRequestsMutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(HERE / "recurring_requests.json.gz", "rt") as source:
            cls.report = json.load(source)
        cls.cfg = cls.report["geometry"]["short"]
        cls.raw = next(
            r
            for r in cls.report["runs"]
            if r["setting"] == "short"
            and r["policy"] == "newest"
            and r["native_dt_s"] == 0.05
        )
        cls.static, cls.covers, _ = footprint_geometry(cls.cfg, 0.17, 0.05)
        cls.offers, cls.grants, cls.releases, _, _ = replay(
            cls.cfg, cls.raw, cls.static, cls.covers
        )

    def test_age_reset_on_retry(self):
        events = deepcopy(self.raw["events"])
        choice = next(
            e for e in events if e["kind"] == "choice" and e["ticket"] == "C1"
        )
        choice["pending"]["B1"] = choice["t_s"]
        with self.assertRaisesRegex(ValueError, "pending ages"):
            replay(self.cfg, dict(self.raw, events=events), self.static, self.covers)

    def test_wrong_eligible_set(self):
        events = deepcopy(self.raw["events"])
        choice = next(
            e for e in events if e["kind"] == "choice" and e["ticket"] == "A2"
        )
        choice["eligible"].remove("B1")
        with self.assertRaisesRegex(ValueError, "wrong selection"):
            replay(self.cfg, dict(self.raw, events=events), self.static, self.covers)

    def test_false_policy(self):
        with self.assertRaisesRegex(ValueError, "wrong selection"):
            replay(self.cfg, dict(self.raw, policy="fifo"), self.static, self.covers)

    def test_missing_floor_cell_on_return(self):
        cfg = deepcopy(self.cfg)
        cfg["patches"]["A2"]["zone_cells"].pop()
        with self.assertRaisesRegex(ValueError, "floor-cell cover"):
            footprint_geometry(cfg, 0.17, 0.05)

    def test_wrong_owner_at_grant(self):
        events = deepcopy(self.raw["events"])
        ev = next(e for e in events if e["kind"] == "grant" and e["ticket"] == "C2")
        ev["owners"][next(t for t in ev["owners"] if t.startswith("zone:"))] = "B"
        with self.assertRaisesRegex(ValueError, "ownership snapshot"):
            replay(self.cfg, dict(self.raw, events=events), self.static, self.covers)

    def test_heading_reset_during_measured_turn(self):
        rows = self.raw["physical_trace"]
        j = next(i for i, row in enumerate(rows) if row[0] > self.releases["A1"] + 4)
        section = deepcopy(rows[j : j + 2])
        section[1][2][0][2] += 1.3
        with self.assertRaisesRegex(ValueError, "differential-drive pose"):
            audit_wheel_steps(section, 0.01, 0.17, 0.05)

    def test_parked_stop_misreported(self):
        run = dict(
            self.raw,
            physical_goal_s=self.raw["physical_goal_s"] | {"B": self.grants["B1"]},
        )
        with self.assertRaisesRegex(ValueError, "reported goal"):
            check_parking(self.cfg, run, self.offers, self.grants, self.releases)

    def test_ticket_without_completed_turn(self):
        events = deepcopy(self.raw["events"])
        e = next(e for e in events if e["kind"] == "offer" and e["ticket"] == "A2")
        events.remove(e)
        e["t_s"] = self.releases["A1"]
        insert = next(
            i + 1
            for i, event in enumerate(events)
            if event["kind"] == "release" and event["ticket"] == "A1"
        )
        events.insert(insert, e)
        with self.assertRaisesRegex(ValueError, "invalid or duplicated job"):
            replay(self.cfg, dict(self.raw, events=events), self.static, self.covers)


if __name__ == "__main__":
    unittest.main()
