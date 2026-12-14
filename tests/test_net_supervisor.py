import contextlib
import io
import math
import os
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

from benchmark import build_supervisor
from control.CollisionSectorDetector import is_convoy_cell
from control.MMRSNet import ACQUIRE, MMRSNet
from control.NetSupervisor import NetSupervisor
from control.StageTransitionControl import ControlMethod
from tests.test_mmrs_net import crossing, reuse, robot, sector_spans
from tests.test_sector_layout import ROOT, make_agv, prepared_supervisor


class FakeRobot:
    """Robot reduced to its path coordinate; moves by a fixed step up to its horizon."""

    def __init__(self, robot_id, total=10.0):
        self.id = robot_id
        self.s = 0.0
        self.total = total
        self.horizon_s = math.inf
        self.state = SimpleNamespace(status="running", PH=set(), R=set())

    def get_s(self):
        return self.s

    def move(self, step=0.5):
        self.s = min(self.s + step, self.horizon_s, self.total)


class GrantRecordingRequests(dict):
    """Observe the real grant boundary before its selected request is removed.

    The supervisor still owns iteration, caching, admission and firing. Retain
    Request objects to check identity separately from copied cache metadata.
    """

    def __init__(self, supervisor):
        super().__init__(supervisor.requests)
        self.supervisor = supervisor
        self.grants = []

    def __delitem__(self, robot_id):
        supervisor = self.supervisor
        pending = tuple(self)
        self.grants.append({
            "pending": pending,
            "requests": dict(self),
            "checked_versions": {rid: self[rid].checked_version for rid in pending},
            "version": supervisor.version,
            "marking": supervisor.net.marking,
            "grantable": {rid: supervisor.grantable(rid) for rid in pending},
            "selected": robot_id,
        })
        super().__delitem__(robot_id)


def drive(supervisor, robots, cycles=200):
    for _ in range(cycles):
        supervisor.update()
        if all(r.s >= r.total for r in robots):
            return True
        for r in robots:
            r.move()
    return False


class NetSupervisorTest(unittest.TestCase):

    def test_release_fires_only_after_the_robot_passes_the_zone(self):
        mmrs = MMRSNet.from_agvs([robot(0, [(0, 2, 3, ["r"])])], acquire_lookahead=0.0)
        r = FakeRobot(0)
        supervisor = NetSupervisor(mmrs, [r])
        r.s = 2.0
        supervisor.update()
        self.assertEqual(r.state.PH, {"r"})
        r.s = 2.999
        supervisor.update()
        self.assertEqual(r.state.PH, {"r"})
        r.s = 3.0
        supervisor.update()
        self.assertEqual(r.state.PH, set())

    def test_horizon_is_the_entry_of_the_next_ungranted_zone(self):
        mmrs = MMRSNet.from_agvs([robot(0, [(0, 2, 3, ["r"])]), robot(1, [(0, 4, 5, ["r"])])],
                                 acquire_lookahead=1.0)
        a, b = FakeRobot(0), FakeRobot(1)
        supervisor = NetSupervisor(mmrs, [a, b])
        supervisor.update()
        self.assertEqual((a.horizon_s, b.horizon_s), (2.0, 4.0))

        a.s, b.s = 1.0, 3.0
        supervisor.update()
        self.assertEqual(a.horizon_s, math.inf)
        self.assertEqual(b.horizon_s, 4.0)
        self.assertEqual(b.state.R, {"r"})
        self.assertEqual(b.state.status, "running")

        b.s = 4.0
        supervisor.update()
        self.assertEqual(b.state.status, "iddling")

    def test_requests_are_granted_first_come_first_served(self):
        mmrs = MMRSNet.from_agvs([robot(i, [(0, 2, 3, ["r"])]) for i in range(3)], acquire_lookahead=0.0)
        robots = [FakeRobot(i) for i in range(3)]
        supervisor = NetSupervisor(mmrs, robots)
        robots[0].s = 2.0
        supervisor.update()
        robots[2].s = 2.0
        supervisor.update()
        robots[1].s = 2.0
        supervisor.update()
        self.assertEqual(list(supervisor.requests), [2, 1])

        robots[0].s = 3.0
        supervisor.update()
        self.assertEqual(robots[2].state.PH, {"r"})
        self.assertEqual(list(supervisor.requests), [1])

    def test_grant_rechecks_oldest_after_banker_release_closure_changes(self):
        # B=0 keeps x until its later {x,y} block. H=1 keeps y into its
        # {y,z} block, but can release y,z before its later x. C=2 needs x.
        # Acquiring z changes H's hypothetical Banker release closure even
        # though the physical coordinate has not reached any actual release.
        mmrs = MMRSNet.from_agvs([
            robot(0, [(0, 2, 3, ["x"]), (0, 3.5, 4.5, ["x", "y"])]),
            robot(1, [(0, 2, 3, ["y"]), (0, 3.5, 4.5, ["y", "z"]), (0, 7, 8, ["x"])]),
            robot(2, [(0, 2, 3, ["x"])]),
        ], acquire_lookahead=1.0)
        b, h, c = robots = [FakeRobot(i) for i in range(3)]
        supervisor = NetSupervisor(mmrs, robots)
        supervisor.requests = observed = GrantRecordingRequests(supervisor)
        firings = []
        original_fire = supervisor._fire

        def observe_fire(robot_id, name):
            self.assertTrue(supervisor.net.is_enabled(name))
            stage = original_fire(robot_id, name)
            firings.append((robot_id, supervisor.net.transitions[name].data["kind"]))
            self.assertEqual(mmrs.invariant_violations(), [])
            return stage

        def update():
            supervisor.update()
            self.assertIsNotNone(mmrs.sequential_order())
            for vehicle in robots:
                self.assertLessEqual(vehicle.get_s(), vehicle.horizon_s)

        self.assertEqual(mmrs.endpoint_violations(), [])
        with mock.patch.object(supervisor, "_fire", side_effect=observe_fire):
            update()  # Publish initial horizons before any movement.
            h.move(1.0)
            self.assertEqual(h.get_s(), 1.0)
            update()
            self.assertEqual(h.state.PH, {"y"})

            b.move(1.0)
            self.assertEqual(b.get_s(), 1.0)
            update()
            self.assertEqual(list(supervisor.requests), [b.id])
            self.assertTrue(supervisor.net.is_enabled(supervisor.stages[b.id].acquire))
            self.assertFalse(supervisor.grantable(b.id))
            waiting_request = supervisor.requests[b.id]
            refused_version = supervisor.version
            self.assertEqual(waiting_request.checked_version, refused_version)

            # An unchanged marking preserves both request identity and the
            # cached refusal. The later acquisition must invalidate that cache.
            refusals = supervisor.safety_denials
            marking = supervisor.net.marking
            update()
            self.assertEqual(supervisor.net.marking, marking)
            self.assertEqual(supervisor.safety_denials, refusals)
            self.assertIs(supervisor.requests[b.id], waiting_request)

            h.move(1.5)
            c.move(1.0)
            self.assertEqual((h.get_s(), c.get_s()), (2.5, 1.0))
            focal_start = len(observed.grants)
            update()

        focal = observed.grants[focal_start:]
        self.assertEqual(len(focal), 2)
        self.assertEqual(focal[0]["pending"], (b.id, h.id, c.id))
        self.assertEqual(focal[0]["grantable"], {b.id: False, h.id: True, c.id: True})
        self.assertTrue(focal[1]["grantable"][b.id])
        self.assertTrue(all(kind == ACQUIRE for _, kind in firings))
        self.assertEqual([grant["selected"] for grant in focal], [h.id, b.id],
                         "H's acquisition makes B grantable before the next elementary grant")
        self.assertEqual(list(supervisor.requests), [c.id])
        self.assertEqual((b.state.PH, h.state.PH, c.state.PH), ({"x"}, {"y", "z"}, set()))
        self.assertIs(focal[0]["requests"][b.id], waiting_request)
        self.assertIs(focal[1]["requests"][b.id], waiting_request)
        self.assertEqual(focal[1]["version"], refused_version + 1)
        self.assertEqual(focal[1]["checked_versions"][b.id], focal[1]["version"])

        # Conformance observation covers every elementary grant, including
        # the initial holder; it does not replace the production dispatcher.
        for grant in observed.grants:
            with self.subTest(pending=grant["pending"], version=grant["version"]):
                first_eligible = next(rid for rid in grant["pending"] if grant["grantable"][rid])
                self.assertEqual(grant["selected"], first_eligible)
                self.assertEqual(mmrs.invariant_violations(grant["marking"]), [])

    def test_a_pending_request_does_not_hold_back_the_releases_the_robot_passes(self):
        robots = [FakeRobot(0), FakeRobot(1)]
        supervisor = NetSupervisor(crossing(lookahead=2.5), robots)
        supervisor.update()
        for r in robots:
            r.s = 2.5
        supervisor.update()
        self.assertEqual(set(supervisor.requests), {0, 1})
        robots[0].s = 3.0
        supervisor.update()
        self.assertEqual(robots[0].state.PH, set())
        self.assertEqual(robots[1].state.PH, {"r1", "r2"})
        self.assertTrue(drive(supervisor, robots))

    def test_banker_check_avoids_the_hold_and_wait_deadlock(self):
        robots = [FakeRobot(0), FakeRobot(1)]
        supervisor = NetSupervisor(reuse(lookahead=1.0), robots)
        self.assertTrue(drive(supervisor, robots))
        self.assertGreater(supervisor.safety_denials, 0)

    def test_without_the_banker_check_the_robots_deadlock(self):
        robots = [FakeRobot(0), FakeRobot(1)]
        supervisor = NetSupervisor(reuse(lookahead=1.0), robots)
        with mock.patch.object(MMRSNet, "sequential_order", return_value=[]):
            self.assertFalse(drive(supervisor, robots))
        self.assertEqual(supervisor.net.enabled_transitions(), [])

    def test_gradual_release_lets_a_waiting_robot_in_before_the_block_is_left(self):
        for gradual, expected in ((True, {"a"}), (False, set())):
            first = robot(0, [(0, 2, 4, ["a"]), (0, 4, 6, ["b"])])
            second = robot(1, [(0, 2, 3, ["a"])])
            mmrs = MMRSNet.from_agvs([first, second], acquire_lookahead=0.0, gradual_release=gradual)
            a, b = FakeRobot(0), FakeRobot(1)
            supervisor = NetSupervisor(mmrs, [a, b])
            a.s = 2.0
            supervisor.update()
            b.s = 2.0
            supervisor.update()
            a.s = 4.0
            supervisor.update()
            self.assertEqual(b.state.PH, expected, f"gradual={gradual}")

    def test_reset_restores_the_initial_state(self):
        robots = [FakeRobot(0), FakeRobot(1)]
        supervisor = NetSupervisor(crossing(lookahead=2.5), robots)
        start = supervisor.net.marking
        drive(supervisor, robots, cycles=5)
        supervisor.reset()
        self.assertEqual(supervisor.net.marking, start)
        self.assertEqual(supervisor.requests, {})
        self.assertEqual({stage.index for stage in supervisor.stages.values()}, {0})


class HorizonMotionTest(unittest.TestCase):

    def straight_agv(self):
        return make_agv([[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]])

    def test_speed_allows_stopping_at_the_horizon(self):
        agv = self.straight_agv()
        profile = agv.stage_pass.speed_profile
        self.assertAlmostEqual(profile.speed_limit(5.0, profile.limit(9.0)), 1.0)
        for s in (3.0, 3.5, 3.9, 4.0):
            self.assertAlmostEqual(profile.speed_limit(s, profile.limit(4.0)), min(1.0, math.sqrt(2 * 1.0 * (4.0 - s))))

    def test_robot_stops_at_the_horizon(self):
        agv = self.straight_agv()
        agv.horizon_s = 4.0
        speeds = [0.0]
        for _ in range(400):
            agv.step(0.05)
            speeds.append(agv.motion_controller.current_velocity)
        self.assertAlmostEqual(agv.get_s(), 4.0, places=9)
        self.assertEqual(speeds[-1], 0.0)
        # The robot brakes within its acceleration limit, it is never cut at the horizon
        changes = [b - a for a, b in zip(speeds, speeds[1:])]
        self.assertLessEqual(max(abs(change) for change in changes), 1.0 * 0.05 + 1e-9)


class SimulationSafetyTest(unittest.TestCase):

    SCENARIOS = ["two_parabolas_2.yaml", "three_circles.yaml", "thesis_experiment_2.yaml", "twisted_path_1_new.yaml"]

    def check_run(self, name, gradual_release=True, group_acquisition=True, max_steps=6000, sup=None):
        """Robots never pass the horizon, hold every sector they are in (whole merged ones when
        blocks are entered and released at once), never share a resource, never wait while
        holding one other than a convoy cell, stay safe and finish. A prepared supervisor is run
        as it is."""
        if sup is None:
            with contextlib.redirect_stdout(io.StringIO()):
                sup = prepared_supervisor(name)
                sup.gradual_release, sup.group_acquisition = gradual_release, group_acquisition
                sup.build_mmrs_net()
        sup.set_control_method(ControlMethod.DEFAULT)
        merged = not gradual_release and not group_acquisition
        zones = {agv.id: sector_spans(agv, merged) for agv in sup.agvs}
        for _ in range(max_steps):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sup.step_all(0.05)
            owners = {}
            for agv in sup.agvs:
                s = agv.get_s()
                self.assertLessEqual(s, agv.horizon_s + 1e-9, name)
                if agv.state.status == "iddling":
                    self.assertEqual({r for r in agv.state.PH if not is_convoy_cell(r)}, set(), name)
                for res_id in agv.state.PH:
                    self.assertNotIn(res_id, owners, name)
                    owners[res_id] = agv.id
                for s_l, s_u, resources in zones[agv.id]:
                    if s_l + 1e-9 < s < s_u - 1e-9:
                        self.assertTrue(resources <= agv.state.PH, f"{name} agv{agv.id} s={s:.3f}")
            self.assertIsNotNone(sup.mmrs_net.sequential_order(), name)
            if sup.all_finished():
                break
        self.assertTrue(sup.all_finished(), name)
        self.assertEqual(sup.collision_count, 0, name)
        self.assertEqual(sup.mmrs_net.net.marking, sup.mmrs_net.final_marking, name)

    def test_default_configuration_is_safe(self):
        for name in self.SCENARIOS:
            self.check_run(name)

    def test_robots_follow_one_another_through_a_convoy_lane(self):
        """Entering the lane whole each robot waits until the one ahead has left it, with convoy
        cells the robots drive it together."""
        makespans = {}
        for convoy in (True, False):
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sup = build_supervisor(os.path.join(ROOT, "scenarios", "convoy", "lane_n3.yaml"),
                                       ControlMethod.DEFAULT, convoy=convoy)
            self.check_run(f"lane_n3 {convoy=}", sup=sup)
            makespans[convoy] = max(sup.finish_times.values())
        self.assertLess(makespans[True], makespans[False] - 20.0)

    def test_whole_blocks_are_safe(self):
        for name in self.SCENARIOS[:3]:
            self.check_run(name, gradual_release=False, group_acquisition=False, max_steps=8000)

    def test_invalid_scenario_is_not_simulated(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sup = prepared_supervisor("two_parabolas_uerror_2.yaml")
        self.assertIsNone(sup.net_supervisor)
        sup.step_all(0.05)
        self.assertEqual([agv.get_s() for agv in sup.agvs], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
