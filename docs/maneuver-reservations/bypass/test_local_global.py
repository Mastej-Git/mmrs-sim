"""Reject altered lock ownership, handover times, wheel movement and geometry."""
from copy import deepcopy
import gzip
import json
import unittest

from local_global_verify import HERE, NAMES, TOKEN, check_pair_geometry, cover_for_policy, moving_together
from verify_dual_bypass import event_history, model


class LockEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(HERE / "local_global.json.gz", "rt") as source:
            data = json.load(source)
        cls.models = {s: model(data, s) for s in ("shared", "disjoint")}
        cls.trial = next(r for r in data["runs"] if r["setting"] == "disjoint"
                       and r["policy"] == "global" and r["order"] == ["A","B"] and r["native_dt_s"] == .05)
        motion = data["trajectories"][cls.trial["trajectory_id"]]
        cls.native = dict(motion["trace"])
        cls.physical = {t: (refs, poses) for t, refs, poses in motion["physical_trace"]}

    def replay(self, events, policy="global", physical=None):
        geometry = cover_for_policy(self.models["disjoint"], policy)
        event_history(geometry, events, self.trial["order"], self.native,
                      self.physical if physical is None else physical)

    def test_missing_global_owner(self):
        events = deepcopy(self.trial["events"])
        first = next(e for e in events if e["kind"] == "start_maneuver")
        del first["state"]["owners"][TOKEN]
        with self.assertRaisesRegex(ValueError, "reservation marking"):
            self.replay(events)

    def test_false_cell_contention(self):
        events = deepcopy(self.trial["events"])
        denied = next(e for e in events if e["kind"] == "denied")
        denied["blocking"] = {"zone:0,0": denied["blocking"].pop(TOKEN)}
        with self.assertRaisesRegex(ValueError, "denial"):
            self.replay(events)

    def test_release_before_measured_stop(self):
        ev = next(e for e in self.trial["events"] if e["kind"] == "finish_maneuver")
        t = ev["t_s"]
        refs, poses = deepcopy(self.physical[t])
        poses[NAMES.index(ev["robot"])][3] = .002
        with self.assertRaisesRegex(ValueError, "transfer before physical stop"):
            self.replay(self.trial["events"], physical=self.physical | {t:(refs, poses)})

    def test_omitted_local_rejoin_guard(self):
        events = deepcopy(self.trial["events"])
        first = next(e for e in events if e["kind"] == "start_maneuver")
        del first["state"]["owners"]["guard:A1"]
        with self.assertRaisesRegex(ValueError, "reservation marking"):
            self.replay(events)

    def test_comparator_mislabeled_as_local(self):
        with self.assertRaisesRegex(ValueError, "reservation marking"):
            self.replay(self.trial["events"], policy="local")

    def test_asymmetric_control(self):
        geometries = deepcopy(self.models)
        # Displace a control point in B's reflected spline while keeping its endpoints.
        piece = list(geometries["disjoint"]["maneuvers"]["B"][0])
        x, y = piece[1]
        piece[1] = (x, y+.01)
        geometries["disjoint"]["maneuvers"]["B"][0] = piece
        with self.assertRaisesRegex(ValueError, "reflection"):
            check_pair_geometry(geometries)

    def test_translation_restricted_to_bypass_and_moving_centres(self):
        # Both mechanisms hold permits for one second. A turns on the spot
        # while B advances; both translate during the following nominal stage.
        spin, move = [0,0,0,-.1,.1], [0,0,0,.1,.1]
        run = {"physical_dt_s":1., "physical_trace":[[0,[],[move,move]],
               [1,[],[spin,move]], [2,[],[move,move]]]}
        self.assertEqual(moving_together(run, {"A":0,"B":0},{"A":1,"B":2}), (1.,0.))


if __name__ == "__main__":
    unittest.main()
