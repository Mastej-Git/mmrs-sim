"""Focused transition tests for the finite crossing reference. Run with unittest discovery."""
import unittest
from copy import deepcopy

import paper_controller as ctl


def example():
    shared = {"A": [(), ("x",), ("y",), ()], "B": [(), ("y",), ("x",), ()]}
    routes = {
        r: tuple(ctl.Stage(f"{r}{i}", r, frozenset(resources)) for i, resources in enumerate(stages))
        for r, stages in shared.items()
    }
    model = ctl.Model(routes, frozenset({"cell"}))
    s = ctl.initial_state(model)
    for r in routes:
        s = ctl.commit_episode(model, s, r)
    return model, s


class PaperControllerTests(unittest.TestCase):
    def test_free_transfer_can_still_destroy_banker_order(self):
        model, state = example()
        state = ctl.advance(model, state, "A")
        # B's next stage is unoccupied, but it would hold y while waiting for x.
        self.assertTrue(model.stage("B", 1).cover.isdisjoint(state.owner))
        before = deepcopy(state)
        with self.assertRaisesRegex(ctl.AdmissionError, "unsafe_allocation"):
            ctl.advance(model, state, "B")
        self.assertEqual(state, before)
        self.assertEqual(ctl.find_safe_order(model, state), ["A", "B"])
        self.assertFalse(ctl.check_safe_order(model, state, ["A", "A"]))

    def test_release_at_reconnect_keeps_nominal_resources(self):
        model, state = example()
        nominal = model.stage("A", 2).cover
        guard = ctl.Token.guard("B1")
        zone = ctl.Token.zone("cell")
        maneuver = ctl.Maneuver("A", 2, nominal | {guard}, {zone}, {"B1"})
        state = ctl.start_maneuver(model, state, maneuver)
        self.assertEqual(ctl.claim(model, state, "A"), model.stage("A", 3).cover)
        self.assertEqual(state.owner[guard], "A")
        self.assertEqual(state.owner[zone], "A")
        state = ctl.finish_maneuver(model, state, "A")
        self.assertEqual({t for t, r in state.owner.items() if r == "A"}, nominal)
        with self.assertRaisesRegex(ctl.AdmissionError, "occupied_token"):
            ctl.advance(model, state, "B")
        state = ctl.advance(model, state, "A")
        self.assertIsNone(state.episode["A"].target)
        self.assertEqual(ctl.advance(model, state, "B").q["B"], 1)

    def test_bypass_may_not_skip_a_private_episode_target(self):
        routes = {"A": tuple(ctl.Stage(f"A{i}", "A", frozenset()) for i in range(3))}
        model = ctl.Model(routes, frozenset())
        state = ctl.commit_episode(model, ctl.initial_state(model), "A")
        self.assertEqual(state.episode["A"].target, 1)
        disallowed = ctl.Maneuver("A", 2, model.stage("A", 2).cover, set(), set())
        with self.assertRaisesRegex(ctl.AdmissionError, "reconnection_outside_open_episode"):
            ctl.start_maneuver(model, state, disallowed)
