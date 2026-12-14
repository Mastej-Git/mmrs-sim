import contextlib
import glob
import io
import os
import unittest
from types import SimpleNamespace

from control.CollisionSectorDetector import CollisionSectorDetector, Sector, is_convoy_cell
from control.MMRSNet import ACQUIRE, RELEASE, MMRSNet, path_blocks
from control.PathCoordinate import PathCoordinate
from control.petri_nets.Marking import Marking
from tests.test_sector_layout import ROOT, prepared_supervisor


def robot(robot_id, zones, lengths=(10.0,), max_v=1.0, max_a=1.0):
    """Stand-in AGV; zones are (curve_idx, s_l, s_u, resources) with s measured on that curve."""
    path_sectors = {}
    for curve_idx, s_l, s_u, resources in zones:
        length = lengths[curve_idx]
        sector = Sector((s_l / length, curve_idx), (s_u / length, curve_idx), list(resources))
        path_sectors.setdefault(curve_idx, []).append(sector)
    return SimpleNamespace(id=robot_id, path_sectors=path_sectors, coord=PathCoordinate.straight(lengths),
                           state=SimpleNamespace(max_v=max_v, max_a=max_a))


def sector_spans(agv, merged):
    """(s_l, s_u, resources) of the robot's collision sectors, merged or the original ones inside them."""
    spans = []
    for curve_idx, sectors in agv.path_sectors.items():
        for sector in sectors:
            if sector.is_private:
                continue
            pieces = [(sector.t_l[0], sector.t_u[0], sector.resource_ids)] if merged else sector.parts
            spans += [(agv.coord.s(curve_idx, t_l), agv.coord.s(curve_idx, t_u), set(ids)) for t_l, t_u, ids in pieces]
    return spans


def crossing(lookahead):
    """Robot 0 passes zone r1 then r2, robot 1 passes r2 then r1."""
    a = robot(0, [(0, 2, 3, ["r1"]), (0, 5, 6, ["r2"])])
    b = robot(1, [(0, 2, 3, ["r2"]), (0, 5, 6, ["r1"])])
    return MMRSNet.from_agvs([a, b], acquire_lookahead=lookahead)


def reuse(lookahead):
    """Each robot passes its own zone, then a zone shared with the other one using that resource again."""
    a = robot(0, [(0, 2, 3, ["a"]), (0, 3.5, 4.5, ["a", "b"])])
    b = robot(1, [(0, 2, 3, ["b"]), (0, 3.5, 4.5, ["a", "b"])])
    return MMRSNet.from_agvs([a, b], acquire_lookahead=lookahead)


def stage_resources(mmrs, robot_id):
    """Resources held along the path when every request is granted at once."""
    route = mmrs.routes[robot_id]
    return [set(route.stages[0].resources)] + [set(route.targets[name].resources) for name in route.transitions]


def kinds(mmrs, robot_id):
    return [mmrs.net.transitions[name].data["kind"] for name in mmrs.routes[robot_id].transitions]


def replay(mmrs, sequence, marking=None):
    m = mmrs.net.marking if marking is None else marking
    for name in sequence:
        m = mmrs.net.fire(name, m)
    return m


class RouteConstructionTest(unittest.TestCase):

    def test_touching_sectors_form_one_block_across_curves(self):
        agv = robot(0, [(0, 4, 5, ["r1"]), (1, 0, 1, ["r1", "r2"]), (1, 3, 4, ["r3"])], lengths=(5.0, 5.0))
        blocks = path_blocks(agv)
        self.assertEqual([(b.s_l, b.s_u, set(b.resources)) for b in blocks],
                         [(4.0, 6.0, {"r1", "r2"}), (8.0, 9.0, {"r3"})])
        self.assertEqual(len(blocks[0].parts), 2)

    def test_long_lookahead_requests_the_next_zone_before_leaving_the_current_one(self):
        mmrs = crossing(lookahead=2.5)
        self.assertEqual(stage_resources(mmrs, 0), [set(), {"r1"}, {"r1", "r2"}, {"r2"}, set()])
        self.assertEqual(kinds(mmrs, 0), [ACQUIRE, ACQUIRE, RELEASE, RELEASE])
        second = mmrs.net.transitions[mmrs.routes[0].transitions[1]].data
        self.assertEqual((second["s"], second["entry_s"]), (2.5, 5.0))

    def test_a_zone_passed_while_its_successor_is_requested_is_released_first(self):
        route = crossing(lookahead=2.5).routes[0]
        holding = route.targets[route.transitions[0]]
        self.assertEqual((holding.resources, holding.acquired, holding.released), ({"r1"}, 1, 0))
        self.assertIsNotNone(holding.acquire)
        passed = route.targets[holding.release]
        self.assertEqual(passed.resources, set())
        self.assertEqual(route.targets[passed.acquire].resources, {"r2"})
        self.assertEqual(len(route.stages), 6)

    def test_without_lookahead_zones_are_never_held_together(self):
        mmrs = crossing(lookahead=0.0)
        self.assertEqual(stage_resources(mmrs, 0), [set(), {"r1"}, set(), {"r2"}, set()])
        self.assertEqual(mmrs.net.dead_markings(), [mmrs.final_marking])

    def test_releases_come_before_acquisitions_at_the_same_position(self):
        agv = robot(0, [(0, 2, 3, ["r1"]), (0, 5, 6, ["r2"])])
        mmrs = MMRSNet.from_agvs([agv], acquire_lookahead=2.0)
        self.assertEqual(kinds(mmrs, 0), [ACQUIRE, RELEASE, ACQUIRE, RELEASE])

    def test_resource_used_again_soon_is_kept(self):
        agv = robot(0, [(0, 2, 3, ["r"]), (0, 4, 5, ["r"])])
        kept = MMRSNet.from_agvs([agv], acquire_lookahead=1.5)
        self.assertEqual(stage_resources(kept, 0), [set(), {"r"}, set()])
        released = MMRSNet.from_agvs([agv], acquire_lookahead=0.5)
        self.assertEqual(stage_resources(released, 0), [set(), {"r"}, set(), {"r"}, set()])

    def test_gradual_release_frees_each_original_sector_once_passed(self):
        agv = robot(0, [])
        agv.path_sectors = {0: CollisionSectorDetector().merge_sectors(
            [Sector((0.2, 0), (0.5, 0), ["a"]), Sector((0.3, 0), (0.6, 0), ["b"])])}
        gradual = MMRSNet.from_agvs([agv], acquire_lookahead=0.0)
        self.assertEqual(stage_resources(gradual, 0), [set(), {"a", "b"}, {"b"}, set()])
        self.assertEqual([gradual.net.transitions[t].data["s"] for t in gradual.routes[0].transitions], [2.0, 5.0, 6.0])
        block = MMRSNet.from_agvs([agv], acquire_lookahead=0.0, gradual_release=False)
        self.assertEqual(stage_resources(block, 0), [set(), {"a", "b"}, set()])

    def test_gradual_release_follows_the_original_sectors_across_curves(self):
        # global_merge stretches both sectors to the curve boundary and gives them all resources
        agv = robot(0, [], lengths=(5.0, 5.0))
        agv.path_sectors = {0: [Sector((0.6, 0), (1.0, 0), ["a", "b"], parts=[(0.6, 0.8, ["a"])])],
                            1: [Sector((0.0, 1), (0.4, 1), ["a", "b"], parts=[(0.1, 0.4, ["b"])])]}
        mmrs = MMRSNet.from_agvs([agv], acquire_lookahead=0.0, group_acquisition=False)
        self.assertEqual(stage_resources(mmrs, 0), [set(), {"a", "b"}, {"b"}, set()])
        self.assertEqual(mmrs.stage_at(0, 4.5).resources, {"b"})

    def test_groups_split_a_merged_sector_at_its_gaps(self):
        agv = robot(0, [])
        agv.path_sectors = {0: CollisionSectorDetector().merge_sectors(
            [Sector((0.2, 0), (0.3, 0), ["a"]), Sector((0.35, 0), (0.45, 0), ["b"])], gap_tolerance=0.1)}
        self.assertEqual([set(b.resources) for b in path_blocks(agv, groups=False)], [{"a", "b"}])
        self.assertEqual([set(b.resources) for b in path_blocks(agv)], [{"a"}, {"b"}])

    def test_groups_keep_original_sectors_touching_at_a_curve_joint_together(self):
        agv = robot(0, [], lengths=(5.0, 5.0))
        agv.path_sectors = {0: [Sector((0.6, 0), (1.0, 0), ["a", "b"], parts=[(0.6, 1.0, ["a"])])],
                            1: [Sector((0.0, 1), (0.4, 1), ["a", "b"], parts=[(0.0, 0.4, ["b"])])]}
        self.assertEqual([(b.s_l, b.s_u, set(b.resources)) for b in path_blocks(agv)], [(3.0, 7.0, {"a", "b"})])

    def test_gradual_release_keeps_a_resource_until_its_last_original_sector(self):
        agv = robot(0, [(0, 2, 4, ["a", "b"]), (0, 4, 6, ["b"])])
        mmrs = MMRSNet.from_agvs([agv], acquire_lookahead=0.0)
        self.assertEqual(stage_resources(mmrs, 0), [set(), {"a", "b"}, {"b"}, set()])

    def test_zone_at_the_start_is_held_and_zone_at_the_end_is_parked(self):
        agv = robot(0, [(0, 0, 1, ["start"]), (0, 9, 10, ["end"])])
        mmrs = MMRSNet.from_agvs([agv])
        self.assertEqual(stage_resources(mmrs, 0)[0], {"start"})
        self.assertEqual(mmrs.routes[0].final_stage.resources, {"end"})
        self.assertEqual(mmrs.net.marking["start"], 0)
        self.assertEqual(kinds(mmrs, 0), [RELEASE, ACQUIRE])
        self.assertEqual(mmrs.final_marking, Marking({"agv0_a1r1": 1, "start": 1}))

    def test_convoy_cells_are_entered_one_after_another(self):
        cells = [CollisionSectorDetector().get_resource_key(0, "0", 1, "0", 0, j) for j in range(3)]
        agv = robot(0, [(0, 2 + 0.5 * j, 3 + 0.5 * j, [cell]) for j, cell in enumerate(cells)])
        self.assertEqual([set(b.resources) for b in path_blocks(agv)], [{cell} for cell in cells])
        mmrs = MMRSNet.from_agvs([agv], acquire_lookahead=0.0)
        c0, c1, c2 = cells
        self.assertEqual(stage_resources(mmrs, 0), [set(), {c0}, {c0, c1}, {c0, c1, c2}, {c1, c2}, {c2}, set()])
        self.assertEqual(path_blocks(agv, groups=False)[0].resources, set(cells))

    def test_a_zone_joins_a_block_holding_more_than_convoy_cells_where_it_starts(self):
        c0, c1 = (CollisionSectorDetector().get_resource_key(0, "0", 1, "0", 0, j) for j in range(2))
        # c0 starts inside x and joins it; c1 starts once x is released and is entered on its own
        agv = robot(0, [(0, 2, 4, ["x"]), (0, 3, 5, [c0]), (0, 4.5, 6, [c1])])
        self.assertEqual([set(b.resources) for b in path_blocks(agv)], [{"x", c0}, {c1}])
        # Released at the block exit, x is held over the entry of c1
        self.assertEqual([set(b.resources) for b in path_blocks(agv, gradual_release=False)], [{"x", c0, c1}])
        # A zone starting inside a convoy cell is entered on its own
        agv = robot(0, [(0, 2, 4, [c0]), (0, 3, 5, ["x"])])
        self.assertEqual([set(b.resources) for b in path_blocks(agv)], [{c0}, {"x"}])

    def test_a_zone_ending_at_the_entry_of_the_next_block_is_released_once_that_is_acquired(self):
        c0, c1 = (CollisionSectorDetector().get_resource_key(0, "0", 1, "0", 0, j) for j in range(2))
        agv = robot(0, [(0, 2, 3, [c0]), (0, 3, 4, [c1])])
        mmrs = MMRSNet.from_agvs([agv], acquire_lookahead=0.0)
        self.assertEqual(kinds(mmrs, 0), [ACQUIRE, ACQUIRE, RELEASE, RELEASE])
        self.assertEqual(stage_resources(mmrs, 0), [set(), {c0}, {c0, c1}, {c1}, set()])
        self.assertEqual(mmrs.routes[0].occupancy_stage(3.0).resources, {c0})

    def test_stage_at_position(self):
        mmrs = crossing(lookahead=0.0)
        self.assertEqual(mmrs.stage_at(0, 1.0).index, 0)
        self.assertEqual(mmrs.stage_at(0, 2.5).resources, {"r1"})
        self.assertEqual(mmrs.stage_at(0, 4.0).resources, set())
        self.assertEqual(mmrs.stage_at(0, 10.0).index, 4)


class SyntheticFeasibilityTest(unittest.TestCase):

    def test_crossing_has_no_deadlock_when_passed_zones_are_released(self):
        mmrs = crossing(lookahead=2.5)
        self.assertEqual(mmrs.net.dead_markings(), [mmrs.final_marking])

    def test_waiting_while_holding_a_resource_used_again_can_deadlock(self):
        mmrs = reuse(lookahead=1.0)
        deadlock = Marking({"agv0_a1r0": 1, "agv1_a1r0": 1})
        self.assertCountEqual(mmrs.net.dead_markings(), [deadlock, mmrs.final_marking])
        self.assertIsNone(mmrs.sequential_order(deadlock))
        self.assertIsNone(mmrs.find_completion(deadlock))

        report = mmrs.check_feasibility()
        self.assertTrue(report.feasible)
        self.assertEqual(replay(mmrs, report.sequence), mmrs.final_marking)

    def test_paths_must_start_and_end_in_private_sectors(self):
        starts_in_zone = MMRSNet.from_agvs([robot(0, [(0, 0, 1, ["r"])]), robot(1, [(0, 3, 4, ["r"])])])
        report = starts_in_zone.check_feasibility()
        self.assertEqual(report.verdict, "invalid")
        self.assertIn("robot 0 starts", report.reason)

        ends_in_zone = MMRSNet.from_agvs([robot(0, [(0, 3, 4, ["r"])]), robot(1, [(0, 8, 10, ["r"])])])
        self.assertEqual(ends_in_zone.endpoint_violations(), ["robot 1 ends in a collision zone"])

    def test_robots_start_with_free_resources_and_can_go_one_by_one(self):
        report = crossing(lookahead=2.5).check_feasibility()
        self.assertEqual(report.order, (0, 1))

    def test_releases_ahead_are_passed_before_the_order_is_chosen(self):
        # Each robot is inside its first zone, which the other one needs next
        mmrs = crossing(lookahead=0.0)
        marking = Marking({"agv0_a1r0": 1, "agv1_a1r0": 1})
        order = mmrs.sequential_order(marking)
        self.assertIsNotNone(order)
        self.assertEqual(replay(mmrs, mmrs.order_sequence(order, marking), marking), mmrs.final_marking)


class ScenarioNetTest(unittest.TestCase):

    SCENARIOS = ["two_parabolas_2.yaml", "three_robots_close_paths.yaml",
                 "six_circles.yaml", "three_circles.yaml", "three_agvs_star.yaml", "twisted_path_1_new.yaml"]
    # Scenarios known to break the rule that paths start and end in private sectors
    INVALID = {"two_parabolas_uerror_2.yaml": "robot 0 starts", "two_parabolas_uerror.yaml": "robot 1 ends",
               "three_agvs.yaml": "robot 1 ends", "twisted_path_2.yaml": "robot 2 starts"}

    @classmethod
    def setUpClass(cls):
        with contextlib.redirect_stdout(io.StringIO()):
            cls.supervisors = {name: prepared_supervisor(name) for name in cls.SCENARIOS + list(cls.INVALID)}

    def nets(self):
        for name in self.SCENARIOS:
            yield name, self.supervisors[name].mmrs_net

    def test_invariants_are_p_invariants_and_hold_initially(self):
        for name, mmrs in self.nets():
            for weights in [*mmrs.mutual_exclusion_invariants().values(), *mmrs.robot_invariants().values()]:
                self.assertTrue(mmrs.net.is_p_invariant(weights), name)
            self.assertEqual(mmrs.invariant_violations(), [], name)

    def test_each_transition_moves_its_robot_one_event_forward(self):
        for name, mmrs in self.nets():
            for route in mmrs.routes.values():
                self.assertEqual((route.stages[0].acquired, route.stages[0].released), (0, 0), name)
                self.assertEqual(route.final_stage.acquire, route.final_stage.release, name)
                for stage in route.stages:
                    for transition_name, step in ((stage.acquire, (1, 0)), (stage.release, (0, 1))):
                        if transition_name is None:
                            continue
                        t, target = mmrs.net.transitions[transition_name], route.targets[transition_name]
                        moved = t.data["resources"]
                        self.assertTrue(moved, name)
                        self.assertEqual((target.acquired - stage.acquired, target.released - stage.released),
                                         step, name)
                        if t.data["kind"] == ACQUIRE:
                            self.assertEqual(t.inputs, {stage.place: 1, **{r: 1 for r in moved}}, name)
                            self.assertEqual(t.outputs, {target.place: 1}, name)
                        else:
                            self.assertEqual(t.inputs, {stage.place: 1}, name)
                            self.assertEqual(t.outputs, {target.place: 1, **{r: 1 for r in moved}}, name)

    def test_every_stage_holds_the_sectors_the_robot_can_be_in(self):
        """A robot is in a stage between its last events and the next release or ungranted entry.

        Original sectors in every configuration, whole merged sectors with blocks released at once.
        """
        configurations = [(gradual, groups) for gradual in (True, False) for groups in (True, False)]
        for name in self.SCENARIOS:
            agvs = self.supervisors[name].agvs
            for gradual, groups in configurations:
                mmrs = MMRSNet.from_agvs(agvs, gradual_release=gradual, group_acquisition=groups)
                for agv in agvs:
                    route = mmrs.routes[agv.id]
                    acq, rel = route.acquisitions, route.releases
                    for merged in {False, not gradual and not groups}:
                        for stage in route.stages:
                            a, b = stage.acquired, stage.released
                            low = max(acq[a - 1].s if a else 0.0, rel[b - 1].s if b else 0.0)
                            high = min(acq[a].ref_s if a < len(acq) else agv.coord.total,
                                       rel[b].s if b < len(rel) else agv.coord.total)
                            for s_l, s_u, resources in sector_spans(agv, merged):
                                if max(low, s_l) < min(high, s_u) - 1e-9:
                                    self.assertTrue(resources <= stage.resources,
                                                    f"{name} agv{agv.id} {gradual=} {groups=} {merged=} {stage.place}")

    def test_a_robot_waiting_at_an_entry_holds_the_sectors_ending_there(self):
        """A robot standing at the entry of a block is still in the sectors ending there, e.g. a
        convoy cell ending at a curve joint where the next block starts."""
        for name, mmrs in self.nets():
            for agv in self.supervisors[name].agvs:
                route = mmrs.routes[agv.id]
                for stage in route.stages:
                    stage = route.release_closure(stage)[1]
                    entry = route.horizon(stage)
                    for s_l, s_u, resources in sector_spans(agv, False):
                        if s_l + 1e-9 < entry <= s_u + 1e-9:
                            self.assertTrue(resources <= stage.resources, f"{name} {stage.place} at {entry:.3f}")

    def test_a_robot_waits_holding_nothing_but_convoy_cells(self):
        """No hold and wait outside convoy cells: before its next acquisition a robot has released
        everything else, and everything when it enters whole merged blocks."""
        for name in self.SCENARIOS:
            for groups in (True, False):
                mmrs = MMRSNet.from_agvs(self.supervisors[name].agvs, group_acquisition=groups)
                for route in mmrs.routes.values():
                    for stage in route.stages:
                        held = route.release_closure(stage)[1].resources
                        self.assertEqual({r for r in held if not (groups and is_convoy_cell(r))}, set(),
                                         f"{name} {groups=} {stage.place}")

    def test_feasibility_witness_reaches_the_final_marking(self):
        for name, mmrs in self.nets():
            report = self.supervisors[name].feasibility
            self.assertEqual(report.verdict, "feasible", name)
            self.assertEqual(replay(mmrs, report.sequence), mmrs.final_marking, name)

    def test_scenarios_breaking_the_endpoint_rule_are_invalid(self):
        for name, message in self.INVALID.items():
            report = self.supervisors[name].feasibility
            self.assertEqual(report.verdict, "invalid", name)
            self.assertIn(message, report.reason, name)

    def test_searches_agree_with_the_generic_reachability_analysis(self):
        cases = [("crossing", crossing(lookahead=2.5)), ("reuse", reuse(lookahead=1.0))]
        cases += [(name, self.supervisors[name].mmrs_net) for name in ("two_parabolas_2.yaml", "three_circles.yaml")]
        for name, mmrs in cases:
            final = mmrs.final_marking
            graph = mmrs.net.reachability_graph()
            for marking in graph:
                exact = mmrs.net.find_firing_sequence(final, marking) is not None
                self.assertEqual(mmrs.find_completion(marking) is not None, exact, name)
                order = mmrs.sequential_order(marking)
                if order is not None:
                    self.assertEqual(replay(mmrs, mmrs.order_sequence(order, marking), marking), final, name)


class ScenarioCatalogueTest(unittest.TestCase):

    def test_every_other_scenario_starts_and_ends_in_private_sectors(self):
        for path in sorted(glob.glob(os.path.join(ROOT, "agvs_desc", "sketches", "*.yaml"))):
            name = os.path.basename(path)
            if name in ScenarioNetTest.INVALID:
                continue
            with self.subTest(name), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(prepared_supervisor(name).mmrs_net.endpoint_violations(), [])


if __name__ == "__main__":
    unittest.main()
