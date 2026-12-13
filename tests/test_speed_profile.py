import math
import unittest

import numpy as np

from control.AGV import AGV
from control.RobotProfile import load_profile
from control.SpeedProfile import SpeedProfile, turn_time
from tests.test_sector_layout import make_agv

CURVED = [[(0.0, 0.0), (2.0, 3.0), (5.0, 1.0)], [(5.0, 1.0), (8.0, -1.0), (9.0, 2.0)],
          [(9.0, 2.0), (10.0, 5.0), (6.0, 6.0)]]
TIGHT = [[(0.0, 0.0), (2.0, 0.0), (2.0, 0.6)], [(2.0, 0.6), (2.0, 1.2), (0.0, 1.2)]]


def turtlebot(path, marked_states=None):
    agv = AGV(0, marked_states or [path[0][0], path[-1][-1]], (1, 0), load_profile("turtlebot4"), "r", "r")
    agv.path = path
    agv.init_path_lengths()
    return agv


def free_run(agv, dt):
    """Arc lengths and speeds of the plan of the robot driving its whole path without a horizon."""
    s, v = [0.0], [0.0]
    while agv.state.status != "finished":
        agv.step(dt)
        s.append(agv.stage_pass.target_s)
        v.append(agv.stage_pass.target_v)
    return np.array(s), np.array(v)


class SpeedProfileTest(unittest.TestCase):

    def test_straight_path_takes_the_trapezoidal_time(self):
        agv = make_agv([[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]])
        s, _ = free_run(agv, 0.05)
        # 10 m at 1 m/s, accelerating and braking at 1 m/s²
        self.assertAlmostEqual((len(s) - 1) * 0.05, 11.0, delta=0.05 + 1e-9)

    def test_robot_keeps_its_speed_through_a_straight_joint(self):
        agv = make_agv([[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)], [(10.0, 0.0), (15.0, 0.0), (20.0, 0.0)]])
        profile = agv.stage_pass.speed_profile
        self.assertAlmostEqual(profile.speed_limit(agv.reference.reference_s(10.0)), 1.0)

    def test_wheel_and_turn_limits_are_kept(self):
        agv = turtlebot(TIGHT)
        reference, robot = agv.reference, agv.profile
        dt = 0.01
        s, v = free_run(agv, dt)
        middle, speed, a = (s[1:] + s[:-1]) / 2, (v[1:] + v[:-1]) / 2, np.diff(v) / dt
        kappa, dkappa = reference.curvature(middle), reference.curvature_derivative(middle)
        side = np.array([1.0, -1.0]) * robot.wheel_separation / 2
        wheel_speed = speed[:, None] * (1 + side * kappa[:, None])
        wheel_acceleration = a[:, None] * (1 + side * kappa[:, None]) + side * dkappa[:, None] * speed[:, None] ** 2
        self.assertLess(np.abs(wheel_speed).max(), 1.01 * robot.reference_speed)
        self.assertLess(np.abs(speed * kappa).max(), 1.01 * robot.reference_angular_speed)
        self.assertLess(np.abs(wheel_acceleration).max(), 1.02 * robot.reference_acceleration)

    def test_robot_slows_down_to_the_wheel_limit_in_a_curve(self):
        agv = turtlebot(TIGHT)
        profile, robot = agv.stage_pass.speed_profile, agv.profile
        kappa = np.abs(agv.reference.curvature(np.array(profile.grid)))
        wheel_limit = robot.reference_speed / (1 + robot.wheel_separation / 2 * kappa)
        speed = np.sqrt(profile.controllable)
        self.assertTrue(np.all(speed <= wheel_limit + 1e-12))
        tightest = int(np.argmax(kappa))
        self.assertLess(wheel_limit[tightest], 0.75 * robot.reference_speed)
        self.assertGreater(speed[tightest], 0.95 * wheel_limit[tightest])

    def test_robot_turns_in_place_at_a_stop(self):
        path = [[(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)], [(2.0, 0.0), (2.0, 1.0), (2.0, 2.0)]]
        agv = turtlebot(path, [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)])
        stop = agv.reference.stops[0]
        dt = 0.01
        s, v = free_run(agv, dt)
        at_stop = np.flatnonzero(np.abs(s - stop) < 1e-12)
        self.assertTrue(np.all(v[at_stop] == 0.0))
        robot = agv.profile
        half = robot.wheel_separation / 2
        expected = turn_time(math.pi / 2, min(robot.reference_angular_speed, robot.reference_speed / half),
                             robot.reference_acceleration / half)
        self.assertAlmostEqual(len(at_stop) * dt, expected, delta=2 * dt)

    def test_plan_moves_at_its_speed(self):
        s, v = free_run(make_agv(CURVED), 0.01)
        np.testing.assert_allclose(np.diff(s), (v[1:] + v[:-1]) / 2 * 0.01, atol=1.0 * 0.01 ** 2)

    def test_robot_moves_on_to_a_horizon_just_ahead(self):
        agv = make_agv([[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]])
        agv.horizon_s = 4.0
        for _ in range(200):
            agv.step(0.05)
        agv.horizon_s = 4.004
        for _ in range(20):
            agv.step(0.05)
        self.assertAlmostEqual(agv.get_s(), 4.004, delta=1e-9)
        self.assertEqual(agv.stage_pass.target_v, 0.0)
        self.assertAlmostEqual(agv.motion_controller.current_velocity, 0.0, delta=1e-9)

    def test_plan_brakes_down_to_the_speed_cap(self):
        agv = make_agv([[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]])
        for _ in range(30):
            agv.step(0.05)
        agv.speed_cap = 0.2
        v = [agv.stage_pass.target_v]
        for _ in range(30):
            agv.step(0.05)
            v.append(agv.stage_pass.target_v)
        self.assertAlmostEqual(v[0], 1.0)
        # Braking at 1 m/s² takes 0.8 s
        self.assertGreaterEqual(np.diff(v).min(), -0.05 - 1e-9)
        np.testing.assert_allclose(v[17:], 0.2, atol=1e-9)

    def test_stopping_point_is_the_braking_distance_away(self):
        agv = make_agv([[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]])
        profile = SpeedProfile(agv.reference, agv.profile)
        self.assertAlmostEqual(profile.stopping_point(2.0, 0.8), 2.0 + 0.8 ** 2 / 2, delta=1e-9)
        self.assertEqual(profile.stopping_point(2.0, 0.0), 2.0)


if __name__ == "__main__":
    unittest.main()
