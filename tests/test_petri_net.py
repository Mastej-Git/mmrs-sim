import unittest

from control.petri_nets.Marking import Marking
from control.petri_nets.PetriNet import NotEnabledError, PetriNet, StateSpaceLimitError


def mutual_exclusion_net() -> PetriNet:
    """Two robots alternating between an idle stage and a shared zone r."""
    net = PetriNet("mutex")
    for robot in ("A", "B"):
        net.add_place(f"{robot}_idle", tokens=1)
        net.add_place(f"{robot}_zone")
    net.add_place("r", tokens=1)
    for robot in ("A", "B"):
        net.add_transition(f"{robot}_enter", [f"{robot}_idle", "r"], [f"{robot}_zone"])
        net.add_transition(f"{robot}_exit", [f"{robot}_zone"], [f"{robot}_idle", "r"])
    return net


def crossing_net() -> PetriNet:
    """Robot A passes zones r1 then r2, robot B passes r2 then r1; both stop at the end."""
    net = PetriNet("crossing")
    for robot in ("A", "B"):
        for stage in range(4):
            net.add_place(f"{robot}{stage}", tokens=1 if stage == 0 else 0)
    net.add_place("r1", tokens=1)
    net.add_place("r2", tokens=1)
    for robot, first, second in (("A", "r1", "r2"), ("B", "r2", "r1")):
        net.add_transition(f"{robot}_enter_{first}", [f"{robot}0", first], [f"{robot}1"])
        net.add_transition(f"{robot}_enter_{second}", [f"{robot}1", second], [f"{robot}2", first])
        net.add_transition(f"{robot}_leave_{second}", [f"{robot}2"], [f"{robot}3", second])
    return net


class MarkingTest(unittest.TestCase):

    def test_missing_places_hold_no_tokens(self):
        m = Marking({"a": 2, "b": 0})
        self.assertEqual(m["a"], 2)
        self.assertEqual(m["b"], 0)
        self.assertEqual(m["c"], 0)
        self.assertNotIn("b", m)
        self.assertEqual(len(m), 1)

    def test_equality_and_hash_ignore_empty_places(self):
        self.assertEqual(Marking({"a": 1, "b": 0}), Marking({"a": 1}))
        self.assertEqual(hash(Marking({"a": 1, "b": 0})), hash(Marking({"a": 1})))
        self.assertEqual(Marking({"a": 1}), {"a": 1, "z": 0})

    def test_add_returns_new_marking(self):
        m = Marking({"a": 1})
        moved = m.add({"a": -1, "b": 2})
        self.assertEqual(moved, Marking({"b": 2}))
        self.assertEqual(m, Marking({"a": 1}))

    def test_negative_tokens_are_rejected(self):
        with self.assertRaises(ValueError):
            Marking({"a": -1})
        with self.assertRaises(ValueError):
            Marking({"a": 1}).add({"a": -2})


class StructureTest(unittest.TestCase):

    def test_duplicate_names_are_rejected(self):
        net = PetriNet()
        net.add_place("p")
        net.add_transition("t", ["p"], [])
        with self.assertRaises(ValueError):
            net.add_place("p")
        with self.assertRaises(ValueError):
            net.add_transition("t", [], ["p"])

    def test_arcs_must_use_known_places_and_positive_weights(self):
        net = PetriNet()
        net.add_place("p")
        with self.assertRaises(ValueError):
            net.add_transition("t1", ["missing"], [])
        with self.assertRaises(ValueError):
            net.add_transition("t2", {"p": 0}, [])
        with self.assertRaises(ValueError):
            net.add_transition("t3", {"p": 1.5}, [])

    def test_place_tokens_must_fit_capacity(self):
        net = PetriNet()
        with self.assertRaises(ValueError):
            net.add_place("p", tokens=2, capacity=1)

    def test_repeated_places_in_arc_list_add_up(self):
        net = PetriNet()
        net.add_place("p")
        self.assertEqual(net.add_transition("t", ["p", "p"], []).inputs, {"p": 2})

    def test_metadata_is_kept(self):
        net = PetriNet()
        place = net.add_place("p", description="stage", robot=3)
        transition = net.add_transition("t", ["p"], [], s=1.5)
        self.assertEqual((place.description, place.data), ("stage", {"robot": 3}))
        self.assertEqual(transition.data, {"s": 1.5})

    def test_place_can_be_removed_only_when_unused_and_empty(self):
        net = mutual_exclusion_net()
        with self.assertRaises(ValueError):
            net.remove_place("A_zone")
        net.remove_transition("A_enter")
        net.remove_transition("A_exit")
        net.remove_place("A_zone")
        self.assertNotIn("A_zone", net.places)
        with self.assertRaises(ValueError):
            net.remove_place("A_idle")

    def test_set_marking_validates_places_and_capacity(self):
        net = PetriNet()
        net.add_place("p", capacity=1)
        with self.assertRaises(ValueError):
            net.set_marking({"missing": 1})
        with self.assertRaises(ValueError):
            net.set_marking({"p": 2})
        net.set_marking({"p": 1})
        self.assertEqual(net.marking, {"p": 1})


class FiringTest(unittest.TestCase):

    def test_firing_moves_tokens(self):
        net = mutual_exclusion_net()
        net.fire_transition("A_enter")
        self.assertEqual(net.marking, {"A_zone": 1, "B_idle": 1})

    def test_disabled_transition_cannot_fire(self):
        net = mutual_exclusion_net()
        net.fire_transition("A_enter")
        self.assertFalse(net.is_enabled("B_enter"))
        with self.assertRaises(NotEnabledError):
            net.fire_transition("B_enter")

    def test_fire_with_explicit_marking_leaves_the_net_unchanged(self):
        net = mutual_exclusion_net()
        start = net.marking
        after = net.fire("B_enter", start)
        self.assertEqual(after["B_zone"], 1)
        self.assertEqual(net.marking, start)

    def test_enabled_transitions(self):
        net = mutual_exclusion_net()
        self.assertEqual(net.enabled_transitions(), ["A_enter", "B_enter"])

    def test_weighted_arcs(self):
        net = PetriNet()
        net.add_place("p", tokens=3)
        net.add_place("q")
        net.add_transition("t", {"p": 2}, {"q": 1})
        net.fire_transition("t")
        self.assertEqual(net.marking, {"p": 1, "q": 1})
        self.assertFalse(net.is_enabled("t"))

    def test_capacity_blocks_firing_into_a_full_place(self):
        net = PetriNet()
        net.add_place("src", tokens=2)
        net.add_place("dst", capacity=1)
        net.add_transition("t", ["src"], ["dst"])
        net.fire_transition("t")
        self.assertFalse(net.is_enabled("t"))

    def test_self_loop_on_a_full_place_is_enabled(self):
        net = PetriNet()
        net.add_place("p", tokens=1, capacity=1)
        net.add_transition("loop", ["p"], ["p"])
        self.assertTrue(net.is_enabled("loop"))

    def test_reverse_fire_restores_the_marking(self):
        net = mutual_exclusion_net()
        start = net.marking
        net.fire_transition("A_enter")
        net.reverse_fire_transition("A_enter")
        self.assertEqual(net.marking, start)

    def test_reverse_fire_needs_the_output_tokens(self):
        net = mutual_exclusion_net()
        self.assertFalse(net.can_reverse_fire("A_enter"))
        with self.assertRaises(NotEnabledError):
            net.reverse_fire_transition("A_enter")


class AnalysisTest(unittest.TestCase):

    def test_mutual_exclusion_is_a_p_invariant(self):
        net = mutual_exclusion_net()
        invariant = {"r": 1, "A_zone": 1, "B_zone": 1}
        self.assertTrue(net.is_p_invariant(invariant))
        self.assertFalse(net.is_p_invariant({"r": 1, "A_zone": 1}))
        for marking in net.reachability_graph():
            self.assertEqual(net.weighted_sum(invariant, marking), 1)
            self.assertLessEqual(marking["A_zone"] + marking["B_zone"], 1)

    def test_incidence_matrix(self):
        net = mutual_exclusion_net()
        places, transitions, matrix = net.incidence_matrix()
        r_row = matrix[places.index("r")]
        self.assertEqual(r_row[transitions.index("A_enter")], -1)
        self.assertEqual(r_row[transitions.index("A_exit")], 1)

    def test_crossing_robots_can_deadlock_or_finish(self):
        net = crossing_net()
        deadlock = Marking({"A1": 1, "B1": 1})
        final = Marking({"A3": 1, "B3": 1, "r1": 1, "r2": 1})

        self.assertCountEqual(net.dead_markings(), [deadlock, final])
        self.assertEqual(len(net.find_firing_sequence(deadlock)), 2)
        sequence = net.find_firing_sequence(final)
        self.assertEqual(len(sequence), 6)
        marking = net.marking
        for name in sequence:
            marking = net.fire(name, marking)
        self.assertEqual(marking, final)

    def test_zone_invariants_of_the_crossing(self):
        net = crossing_net()
        self.assertTrue(net.is_p_invariant({"r1": 1, "A1": 1, "B2": 1}))
        self.assertTrue(net.is_p_invariant({"r2": 1, "A2": 1, "B1": 1}))

    def test_firing_sequence_to_a_predicate(self):
        net = crossing_net()
        sequence = net.find_firing_sequence(lambda m: m["A3"] == 1)
        self.assertEqual(sequence, ["A_enter_r1", "A_enter_r2", "A_leave_r2"])

    def test_unreachable_target(self):
        net = crossing_net()
        self.assertIsNone(net.find_firing_sequence({"A3": 1, "B0": 1}))

    def test_state_space_limit(self):
        net = PetriNet()
        net.add_place("p")
        net.add_transition("produce", [], ["p"])
        with self.assertRaises(StateSpaceLimitError):
            net.reachability_graph(max_states=50)
        with self.assertRaises(StateSpaceLimitError):
            net.find_firing_sequence({"p": 1000}, max_states=50)


class CopyTest(unittest.TestCase):

    def test_copy_is_independent(self):
        net = mutual_exclusion_net()
        clone = net.copy()
        clone.fire_transition("A_enter")
        clone.add_place("extra")
        clone.add_transition("bypass", ["A_zone"], ["extra"])

        self.assertEqual(net.marking["A_idle"], 1)
        self.assertNotIn("extra", net.places)
        self.assertNotIn("bypass", net.transitions)
        self.assertEqual(clone.marking["A_zone"], 1)


if __name__ == "__main__":
    unittest.main()
