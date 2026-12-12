import contextlib
import io
import math
import unittest
import warnings

import numpy as np

from control.AGV import AGV
from control.MMRSNet import MMRSNet
from control.NetSupervisor import NetSupervisor, Request
from control.PathCoordinate import PathCoordinate
from control import Bezier
from control.RouteBypass import RAMP, bypass_polygon, marked_state_positions, quadratic_bspline, replace_fragment
from control.StageTransitionControl import ControlMethod, StageTransitionControl
from tests.test_mmrs_net import crossing, reuse, robot, sector_spans
from tests.test_net_supervisor import FakeRobot
from tests.test_sector_layout import make_agv, prepared_supervisor, test_profile

STRAIGHT = [[(0.0, 0.0), (2.5, 0.0), (5.0, 0.0)], [(5.0, 0.0), (7.5, 0.0), (10.0, 0.0)],
            [(10.0, 0.0), (12.5, 0.0), (15.0, 0.0)]]


def straight_coord(path=STRAIGHT):
    return PathCoordinate(path)


def corridor(mode, path=None, marked_states=((-2.0, 0.0),)):
    """Robot 1 drives along robot 0's path, 0.5 m beside it, and gets there first."""
    a = AGV(0, list(marked_states), (1, 0), test_profile(0.25), "r", "r")
    a.path = path or [[(-2.0, 0.0), (1.0, 0.0), (4.0, 0.0)], [(4.0, 0.0), (9.0, 0.0), (14.0, 0.0)],
                      [(14.0, 0.0), (17.0, 0.0), (20.0, 0.0)]]
    b = AGV(1, [(4, 4)], (0, -1), test_profile(0.25), "b", "b")
    b.path = [[(4.0, 4.0), (4.0, 0.5), (6.0, 0.5)], [(6.0, 0.5), (9.0, 0.5), (12.0, 0.5)],
              [(12.0, 0.5), (14.0, 0.5), (14.0, 4.0)]]
    sup = StageTransitionControl()
    sup.set_control_method(mode)
    sup.load_agvs({"a": a, "b": b})
    for agv in sup.agvs:
        agv.init_path_lengths()
    with contextlib.redirect_stdout(io.StringIO()):
        sup.prepare_simulation()
    return sup


def run(sup, max_steps=4000, check=None):
    """Simulate; returns the finish time of every robot."""
    finish = {}
    for step in range(1, max_steps + 1):
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore", RuntimeWarning)
            sup.step_all(0.05)
        if check is not None:
            check()
        for agv in sup.agvs:
            if agv.state.status == "finished":
                finish.setdefault(agv.id, round(step * 0.05, 2))
        if sup.all_finished():
            break
    return finish


class GeometryTest(unittest.TestCase):

    def test_split_halves_trace_the_curve(self):
        verts = [(0.0, 0.0), (2.0, 3.0), (5.0, 1.0)]
        left, right = Bezier.split(verts, 0.3)
        for u in np.linspace(0, 1, 7):
            np.testing.assert_allclose(Bezier.point(left, u), Bezier.point(verts, 0.3 * u), atol=1e-12)
            np.testing.assert_allclose(Bezier.point(right, u), Bezier.point(verts, 0.3 + 0.7 * u), atol=1e-12)

    def test_bspline_pieces_join_with_a_continuous_tangent(self):
        polygon = [np.array(p, dtype=float) for p in [(0, 0), (1, 0), (2, 1), (4, 1), (5, 0), (6, 0)]]
        pieces = quadratic_bspline(polygon)
        self.assertEqual(len(pieces), len(polygon) - 2)
        np.testing.assert_allclose(pieces[0][0], polygon[0])
        np.testing.assert_allclose(pieces[-1][2], polygon[-1])
        np.testing.assert_allclose(Bezier.unit_tangent(pieces[0], 0.0), [1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(Bezier.unit_tangent(pieces[-1], 1.0), [1.0, 0.0], atol=1e-12)
        for a, b in zip(pieces, pieces[1:]):
            np.testing.assert_allclose(a[2], b[0])
            np.testing.assert_allclose(Bezier.unit_tangent(a, 1.0), Bezier.unit_tangent(b, 0.0), atol=1e-12)

    def test_detour_rejoins_the_path_along_its_tangent_on_the_chosen_side(self):
        coord = straight_coord()
        for side in (1, -1):
            polygon, s1 = bypass_polygon(STRAIGHT, coord, 3.0, 5.0, 9.0, 1.0, side, math.radians(75), 24)
            pieces = quadratic_bspline(polygon)
            np.testing.assert_allclose(pieces[0][0], (3.0, 0.0), atol=1e-12)
            np.testing.assert_allclose(pieces[-1][2], (s1, 0.0), atol=1e-12)
            np.testing.assert_allclose(Bezier.unit_tangent(pieces[0], 0.0), [1.0, 0.0], atol=1e-12)
            np.testing.assert_allclose(Bezier.unit_tangent(pieces[-1], 1.0), [1.0, 0.0], atol=1e-12)
            offsets = [side * Bezier.point(piece, u)[1] for piece in pieces for u in np.linspace(0, 1, 11)
                       if 5.5 <= Bezier.point(piece, u)[0] <= 8.5]
            self.assertTrue(offsets)
            self.assertGreater(min(offsets), 0.9)

    def test_detour_rejoins_by_the_given_point(self):
        polygon, s1 = bypass_polygon(STRAIGHT, straight_coord(), 3.0, 5.0, 9.0, 1.0, 1, math.radians(75), 24,
                                     rejoin_by=10.0)
        self.assertEqual(s1, 10.0)
        np.testing.assert_allclose(polygon[-1], (10.0, 0.0), atol=1e-12)

    def test_marked_states_are_found_at_curve_ends(self):
        states = [(0.0, 0.0), (5.0, 0.0), (7.0, 0.0), (15.0, 0.0)]
        np.testing.assert_allclose(marked_state_positions(STRAIGHT, straight_coord(), states), [5.0, 15.0])

    def test_a_detour_too_steep_for_its_ramp_is_refused(self):
        polygon, _ = bypass_polygon(STRAIGHT, straight_coord(), 4.8, 5.0, 9.0, 3.0, 1, math.radians(75), 24)
        self.assertIsNone(polygon)

    def test_replacing_a_fragment_keeps_the_rest_of_the_path(self):
        labels = ["0", "1", "2"]
        coord = straight_coord()
        curves = [[(3.0, 0.0), (5.0, 1.0), (6.0, 1.0)], [(6.0, 1.0), (7.0, 1.0), (9.0, 0.0)]]
        counter = iter(range(100))
        path, new_labels, smooth, first = replace_fragment(STRAIGHT, labels, set(), coord, 3.0, 9.0, curves,
                                                           lambda: f"b{next(counter)}")
        self.assertEqual(first, 1)
        np.testing.assert_allclose(path[0][0], (0.0, 0.0))
        np.testing.assert_allclose(path[0][2], (3.0, 0.0))
        self.assertEqual(path[1:3], curves)
        np.testing.assert_allclose(path[3][0], (9.0, 0.0))
        np.testing.assert_allclose(path[3][2], (10.0, 0.0))
        self.assertEqual(path[4], STRAIGHT[2])
        self.assertEqual(new_labels[4], "2")
        self.assertEqual(len(set(new_labels)), len(new_labels))
        self.assertTrue({"0", "1"}.isdisjoint(new_labels))
        # The split joints and the joint inside the detour are smooth, the original joint is not
        self.assertEqual(smooth, {0, 1, 2})


class SmoothJointTest(unittest.TestCase):

    def test_robot_keeps_its_speed_through_a_smooth_joint(self):
        def setpoint(smooth):
            agv = make_agv([[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)], [(10.0, 0.0), (15.0, 0.0), (20.0, 0.0)]])
            agv.smooth_joints = smooth
            agv.horizon_s = math.inf
            agv.update_position(0.995, 0)
            return agv.stage_pass.get_setpoint()
        self.assertAlmostEqual(setpoint({0}), 1.0)
        self.assertLess(setpoint(set()), 0.5)


class NetHelpersTest(unittest.TestCase):

    def test_occupancy_stage_holds_the_zones_the_robot_is_inside(self):
        mmrs = MMRSNet.from_agvs([robot(0, [(0, 2, 3, ["r1"]), (0, 5, 6, ["r2"])])], acquire_lookahead=1.0)
        route = mmrs.routes[0]
        held = {s: set(route.occupancy_stage(s).resources) for s in (0.0, 1.5, 2.0, 2.5, 3.0, 5.5, 7.0)}
        self.assertEqual(held, {0.0: set(), 1.5: set(), 2.0: set(), 2.5: {"r1"}, 3.0: set(), 5.5: {"r2"},
                                7.0: set()})

    def test_take_over_keeps_the_request_order_except_the_rerouted_robot(self):
        robots = [FakeRobot(0), FakeRobot(1)]
        old = NetSupervisor(crossing(lookahead=2.0), robots)
        robots[0].s, robots[1].s = 0.5, 0.5
        old.requests = {1: Request(1), 0: Request(0)}
        old.version, old.safety_denials = 7, 3
        new = NetSupervisor(crossing(lookahead=2.0), robots)
        new.take_over(old, {robot_id: route.stages[0] for robot_id, route in new.mmrs.routes.items()}, dropped=0)
        self.assertEqual(list(new.requests), [1])
        self.assertEqual((new.version, new.safety_denials), (8, 3))
        self.assertEqual(new.net.marking, new.initial_marking)
        new.take_over(old, new.stages)
        self.assertEqual(list(new.requests), [1, 0])


class CorridorBypassTest(unittest.TestCase):

    def approaching_corridor(self, *robot_0):
        """Corridor in DEFAULT mode stopped when robot 0, coming to the zone robot 1 holds, may
        first turn aside."""
        sup = corridor(ControlMethod.DEFAULT, *robot_0)
        for _ in range(2000):
            sup.step_all(0.05)
            supervisor, agv = sup.net_supervisor, sup.agvs[0]
            entry = supervisor.mmrs.routes[0].acquisitions[supervisor.stages[0].acquired].ref_s
            if supervisor.stages[1].resources and entry - agv.get_s() - sup.bypass.lead(agv) <= RAMP * 0.55:
                return sup
        self.fail("robot 0 never came to the held zone")

    def test_detour_away_from_the_occupied_corridor_is_committed(self):
        default = run(corridor(ControlMethod.DEFAULT))
        sup = corridor(ControlMethod.DYNAMIC)
        dynamic = run(sup)
        self.assertEqual(sup.dynamic_reconfig_count, 1)
        self.assertEqual(sup.bypass.stats["rejected_blocked"], 1)
        self.assertEqual(sup.bypass.stats["accepted"], 1)
        self.assertLess(dynamic[0], default[0] - 2.0)
        self.assertEqual(dynamic[1], default[1])
        self.assertEqual(sup.collision_count, 0)
        self.assertEqual(sup.mmrs_net.net.marking, sup.mmrs_net.final_marking)
        # Robot 0 swerved to the side away from robot 1
        self.assertLess(min(point[1] for curve in sup.bypass.curves[0] for point in curve), -0.5)

    def test_rejected_candidate_changes_nothing(self):
        sup = self.approaching_corridor()
        agv = sup.agvs[0]
        before = (sup.mmrs_net, sup.net_supervisor, sup.net_supervisor.net.marking, agv.path,
                  [a.path_sectors for a in sup.agvs], agv.state.current_curve_idx, agv.state.current_t,
                  {robot_id: list(labels) for robot_id, labels in sup.curve_labels.items()})
        stage = sup.net_supervisor.stages[0]
        event = sup.mmrs_net.routes[0].acquisitions[stage.acquired]
        zone_end = sup.mmrs_net.routes[0].blocks[0].s_u
        verdict, reconfiguration = sup.bypass.evaluate(agv, event.ref_s, zone_end, 0.55, 1)
        self.assertIsNone(reconfiguration)
        self.assertTrue(verdict.startswith("rejected"))
        after = (sup.mmrs_net, sup.net_supervisor, sup.net_supervisor.net.marking, agv.path,
                 [a.path_sectors for a in sup.agvs], agv.state.current_curve_idx, agv.state.current_t,
                 sup.curve_labels)
        self.assertEqual(before, after)

    def test_committed_net_keeps_the_marking_consistent_and_safe(self):
        sup = self.approaching_corridor()
        agv, other = sup.agvs
        old_horizon = sup.net_supervisor.horizon(1)
        held_by_other = set(sup.net_supervisor.stages[1].resources)
        self.assertTrue(held_by_other)
        stage = sup.net_supervisor.stages[0]
        event = sup.mmrs_net.routes[0].acquisitions[stage.acquired]
        s, lead, old_reference = agv.get_s(), sup.bypass.lead(agv), agv.reference
        verdict, reconfiguration = sup.bypass.evaluate(agv, event.ref_s, sup.mmrs_net.routes[0].blocks[0].s_u,
                                                       0.55, -1)
        self.assertEqual(verdict, "accepted")
        position = agv.get_render_pos()
        sup.bypass.commit(reconfiguration)
        supervisor = sup.net_supervisor
        np.testing.assert_allclose(agv.get_render_pos(), position, atol=1e-9)
        self.assertAlmostEqual(agv.get_s(), s, delta=1e-9)
        # The detour leaves the lead ahead of the robot, and the reference up to the robot is kept
        self.assertGreaterEqual(agv.coord.s(reconfiguration.first, 0.0), s + lead - 1e-9)
        self.assertIs(agv.reference, reconfiguration.reference)
        behind = np.linspace(0.0, s, 50)
        np.testing.assert_allclose(agv.reference.point(agv.reference.reference_s(behind)),
                                   old_reference.point(old_reference.reference_s(behind)), atol=1e-9)
        self.assertEqual(sup.mmrs_net.invariant_violations(), [])
        self.assertIsNotNone(sup.mmrs_net.sequential_order())
        self.assertEqual(supervisor.stages[0].resources, frozenset())
        self.assertGreater(supervisor.horizon(0), agv.get_s())
        self.assertGreaterEqual(supervisor.horizon(1), old_horizon)
        # The other robot still holds the zones it is in; ids of zones away from the detour are kept
        for s_l, s_u, resources in sector_spans(other, False):
            if s_l < other.get_s() < s_u:
                self.assertTrue(resources <= supervisor.stages[1].resources)
        self.assertEqual(held_by_other - supervisor.stages[1].resources, held_by_other & set(event.resources))

    def test_bypasses_leave_ahead_of_the_robot_and_keep_its_reference_behind(self):
        sup = corridor(ControlMethod.DYNAMIC)
        commits = []
        commit = sup.bypass.commit

        def recorded_commit(reconfiguration):
            agv = next(agv for agv in sup.agvs if agv.id == reconfiguration.robot_id)
            robot = reconfiguration.robots[agv.id]
            commits.append((agv.get_s(), sup.bypass.lead(agv), robot.coord.s(reconfiguration.first, 0.0),
                            agv.reference, reconfiguration.reference, robot))
            commit(reconfiguration)

        sup.bypass.commit = recorded_commit
        run(sup)
        self.assertTrue(sup.all_finished())
        self.assertGreater(len(commits), 0)
        for s, lead, start, old, new, rerouted in commits:
            self.assertGreaterEqual(start, s + lead - 1e-9)
            behind = np.linspace(0.0, s, 100)
            np.testing.assert_allclose(new.point(new.reference_s(behind)), old.point(old.reference_s(behind)),
                                       atol=1e-9)
            self.assertLessEqual(np.linalg.norm(new.points - new.path_points, axis=1).max(),
                                 rerouted.profile.reference_tolerance + 1e-9)
            for i in range(0, len(new.points), 11):
                curve_idx, t = rerouted.coord.locate(new.sample_path_s[i])
                np.testing.assert_allclose(new.path_points[i], Bezier.point(rerouted.path[curve_idx], t), atol=1e-6)
            self.assertGreaterEqual(new.min_radius(), 2 * rerouted.profile.controller_tolerance)

    def test_detour_skips_no_marked_state(self):
        # Marked states just before and after the zone: the detour leaves at one and rejoins at the other
        path = [[(-2.0, 0.0), (1.5, 0.0), (5.0, 0.0)], [(5.0, 0.0), (9.15, 0.0), (13.3, 0.0)],
                [(13.3, 0.0), (16.65, 0.0), (20.0, 0.0)]]
        marked_states = [(-2.0, 0.0), (5.0, 0.0), (13.3, 0.0), (20.0, 0.0)]
        sup = corridor(ControlMethod.DYNAMIC, path, marked_states)
        run(sup)
        self.assertEqual(sup.dynamic_reconfig_count, 1)
        agv = sup.agvs[0]
        self.assertEqual(len(marked_state_positions(agv.path, agv.coord, marked_states)), 3)
        detour = sup.bypass.curves[0]
        np.testing.assert_allclose(detour[0][0], (5.0, 0.0), atol=1e-9)
        np.testing.assert_allclose(detour[-1][-1], (13.3, 0.0), atol=1e-9)

    def test_zone_with_a_marked_state_is_not_bypassed(self):
        path = [[(-2.0, 0.0), (1.0, 0.0), (4.0, 0.0)], [(4.0, 0.0), (6.5, 0.0), (9.0, 0.0)],
                [(9.0, 0.0), (11.5, 0.0), (14.0, 0.0)], [(14.0, 0.0), (17.0, 0.0), (20.0, 0.0)]]
        sup = self.approaching_corridor(path, [(-2.0, 0.0), (9.0, 0.0)])
        agv = sup.agvs[0]
        event = sup.mmrs_net.routes[0].acquisitions[sup.net_supervisor.stages[0].acquired]
        verdict, reconfiguration = sup.bypass.evaluate(agv, event.ref_s, sup.mmrs_net.routes[0].blocks[0].s_u,
                                                       0.55, -1)
        self.assertEqual((verdict, reconfiguration), ("rejected_marked_state", None))

    def corridor_stages(self, sup, s0, s1):
        """Stages of the corridor robots at the given positions, holding the zones they are in."""
        return {robot_id: sup.mmrs_net.routes[robot_id].occupancy_stage(s)
                for robot_id, s in ((0, s0), (1, s1))}

    def test_check_refuses_a_resource_needed_by_two_robots(self):
        sup = corridor(ControlMethod.DEFAULT)
        inside = [(route.blocks[0].s_l + route.blocks[0].s_u) / 2 for route in sup.mmrs_net.routes.values()]
        stages = self.corridor_stages(sup, *inside)
        self.assertEqual(sup.bypass.check(sup.mmrs_net, stages, 0, math.inf), "rejected_occupied")

    def test_check_refuses_a_detour_into_a_held_zone_and_accepts_one_ending_before_it(self):
        sup = corridor(ControlMethod.DEFAULT)
        block_a, block_b = (route.blocks[0] for route in sup.mmrs_net.routes.values())
        stages = self.corridor_stages(sup, 0.0, (block_b.s_l + block_b.s_u) / 2)
        self.assertEqual(sup.bypass.check(sup.mmrs_net, stages, 0, block_a.s_u), "rejected_blocked")
        self.assertEqual(sup.bypass.check(sup.mmrs_net, stages, 0, block_a.s_l - 0.1), "accepted")

    def test_check_refuses_an_unsafe_marking(self):
        mmrs = reuse(lookahead=2.0)
        stages = {robot_id: route.stage_with(1, 0) for robot_id, route in mmrs.routes.items()}
        self.assertEqual([set(stage.resources) for stage in stages.values()], [{"a"}, {"b"}])
        sup = corridor(ControlMethod.DEFAULT)
        self.assertEqual(sup.bypass.check(mmrs, stages, 0, 0.0), "rejected_unsafe")

    def test_mapping_keeps_a_permission_granted_ahead_of_the_zone(self):
        sup = corridor(ControlMethod.DEFAULT)
        entry = sup.mmrs_net.routes[1].blocks[0].s_l
        for _ in range(2000):
            sup.step_all(0.05)
            if sup.net_supervisor.stages[1].acquired == 1:
                break
        other = sup.agvs[1]
        self.assertLess(other.get_s(), entry)
        positions = {agv.id: agv.get_s() for agv in sup.agvs}
        verdict, stages = sup.bypass.map_stages(sup.mmrs_net, {1: other}, positions, bypassing=0)
        self.assertEqual(stages, sup.net_supervisor.stages)
        # The permission cannot be kept once the other robot is in the zone
        positions[0] = (sup.mmrs_net.routes[0].blocks[0].s_l + sup.mmrs_net.routes[0].blocks[0].s_u) / 2
        verdict, stages = sup.bypass.map_stages(sup.mmrs_net, {0: sup.agvs[0], 1: other}, positions, bypassing=0)
        self.assertEqual((verdict, stages), ("rejected_revoke", None))

    def test_expected_delay_is_the_time_until_the_holder_has_passed(self):
        sup = self.approaching_corridor()
        supervisor = sup.net_supervisor
        agv, other = sup.agvs
        event = sup.mmrs_net.routes[0].acquisitions[supervisor.stages[0].acquired]
        exit_s = max(e.s for e in sup.mmrs_net.routes[1].releases if e.resources & event.resources)
        expected = (exit_s - other.get_s()) / other.state.max_v - (event.ref_s - agv.get_s()) / agv.state.max_v
        self.assertAlmostEqual(sup.bypass.expected_delay(0, event.resources, event.ref_s), expected)
        self.assertEqual(sup.bypass.expected_delay(0, {"unknown"}, event.ref_s), math.inf)

    def test_reset_restores_the_original_paths_and_net(self):
        sup = corridor(ControlMethod.DYNAMIC)
        path, sectors, mmrs = list(sup.agvs[0].path), sup.agvs[1].path_sectors, sup.mmrs_net
        first = run(sup)
        self.assertNotEqual(sup.agvs[0].path, path)
        sup.reset_all()
        self.assertEqual(sup.agvs[0].path, path)
        self.assertIs(sup.agvs[1].path_sectors, sectors)
        self.assertIs(sup.mmrs_net, mmrs)
        self.assertEqual(sup.agvs[0].smooth_joints, set())
        self.assertEqual((sup.dynamic_reconfig_count, dict(sup.bypass.stats)), (0, {}))
        self.assertEqual(run(sup), first)


class DynamicSimulationSafetyTest(unittest.TestCase):

    SCENARIOS = ["three_circles.yaml", "six_circles.yaml"]

    def test_runs_with_bypasses_are_safe(self):
        for name in self.SCENARIOS:
            with contextlib.redirect_stdout(io.StringIO()):
                sup = prepared_supervisor(name)
                sup.set_control_method(ControlMethod.DYNAMIC)
                sup.prepare_simulation()
            zones = {}

            def check():
                if zones.get("version") != sup.dynamic_reconfig_count:
                    zones.update({agv.id: sector_spans(agv, False) for agv in sup.agvs},
                                 version=sup.dynamic_reconfig_count)
                    self.assertEqual(sup.mmrs_net.invariant_violations(), [], name)
                owners = {}
                for agv in sup.agvs:
                    s = agv.get_s()
                    self.assertLessEqual(s, agv.horizon_s + 1e-9, name)
                    for res_id in agv.state.PH:
                        self.assertNotIn(res_id, owners, name)
                        owners[res_id] = agv.id
                    for s_l, s_u, resources in zones[agv.id]:
                        if s_l + 1e-9 < s < s_u - 1e-9:
                            self.assertTrue(resources <= agv.state.PH, f"{name} agv{agv.id} s={s:.3f}")
                self.assertIsNotNone(sup.mmrs_net.sequential_order(), name)

            run(sup, max_steps=6000, check=check)
            self.assertTrue(sup.all_finished(), name)
            self.assertEqual(sup.collision_count, 0, name)
            self.assertEqual(sup.mmrs_net.net.marking, sup.mmrs_net.final_marking, name)



if __name__ == "__main__":
    unittest.main()
