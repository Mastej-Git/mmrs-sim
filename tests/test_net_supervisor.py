import contextlib
import io
import math
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

from control.CollisionSectorDetector import Sector
from control.MMRSNet import MMRSNet
from control.NetSupervisor import NetSupervisor
from control.StageTransitionControl import ControlMethod
from tests.test_mmrs_net import crossing, reuse, robot, sector_spans
from tests.test_sector_layout import make_agv, prepared_supervisor


class FakeRobot:
    """Robot reduced to its path coordinate; moves by a fixed step up to its horizon."""

    def __init__(self, robot_id, total=10.0):
        self.id = robot_id
        self.s = 0.0
        self.total = total
        self.horizon_s = None
        self.state = SimpleNamespace(status="running", PH=set(), R=set())

    def get_s(self):
        return self.s

    def move(self, step=0.5):
        self.s = min(self.s + step, self.horizon_s, self.total)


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
        agv = make_agv([[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]])
        agv.state.max_v = 2.0
        return agv

    def test_setpoint_allows_stopping_at_the_horizon(self):
        agv = self.straight_agv()
        agv.horizon_s = 5.0
        self.assertAlmostEqual(agv.stage_pass.get_setpoint(), 2.0)
        agv.horizon_s = 0.5
        self.assertLessEqual(agv.stage_pass.get_setpoint(), math.sqrt(2 * 1.0 * 0.5))

    def test_robot_stops_at_the_horizon(self):
        agv = self.straight_agv()
        agv.horizon_s = 4.0
        speeds = []
        for _ in range(400):
            agv.step(0.05)
            speeds.append(agv.motion_controller.current_velocity)
        self.assertAlmostEqual(agv.get_s(), 4.0, places=6)
        self.assertEqual(speeds[-1], 0.0)
        # Braking follows the profile, the horizon clamp never cuts a fast robot
        jumps = [a - b for a, b in zip(speeds, speeds[1:])]
        self.assertLess(max(jumps), 1.5 * 0.05 + 0.2)

    def test_released_resources_do_not_block_the_next_curve(self):
        agv = make_agv([[(0.0, 0.0), (2.5, 0.0), (5.0, 0.0)], [(5.0, 0.0), (7.5, 0.0), (10.0, 0.0)]])
        # Merged sector across the curve boundary; "a" was released after its original sector
        agv.path_sectors = {1: [Sector((0.0, 1), (0.5, 1), ["a", "b"])]}
        agv.state.PH = {"b"}
        agv.horizon_s = 10.0
        for _ in range(400):
            agv.step(0.05)
        self.assertEqual(agv.state.status, "finished")


class SimulationSafetyTest(unittest.TestCase):

    SCENARIOS = ["two_parabolas_2.yaml", "three_circles.yaml", "twisted_path_1.yaml", "thesis_experiment_2.yaml",
                 "twisted_path_2.yaml"]

    def check_run(self, name, gradual_release=True, group_acquisition=True, max_steps=6000):
        """Robots never pass the horizon, hold every sector they are in (whole merged ones when
        blocks are entered and released at once), never share a resource, never wait while
        holding one, stay safe and finish."""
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
                    self.assertEqual(agv.state.PH, set(), name)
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

    def test_whole_blocks_are_safe(self):
        for name in self.SCENARIOS[:3]:
            self.check_run(name, gradual_release=False, group_acquisition=False)

    def test_invalid_scenario_is_not_simulated(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sup = prepared_supervisor("two_parabolas_uerror_2.yaml")
        self.assertIsNone(sup.net_supervisor)
        sup.step_all(0.05)
        self.assertEqual([agv.get_s() for agv in sup.agvs], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
