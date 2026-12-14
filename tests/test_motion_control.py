import math
import unittest

import numpy as np

from control.AGV import AGV
from control.DifferentialDrive import DifferentialDrive
from control.PoseEstimate import LocalizationNoise, PoseEstimate
from control.RobotMotionControl import RobotMotionControl
from control.RobotProfile import load_profile
from tests.test_speed_profile import CURVED, TIGHT, turtlebot

TB4 = load_profile("turtlebot4")
STRAIGHT = [[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]]


def frenet(agv) -> tuple[float, float]:
    """Distance of the robot to the left of its reference and the difference of their headings."""
    x, y, heading, _ = agv.reference.frame(agv.state.reference_s)
    plant = agv.plant
    return (math.cos(heading) * (plant.y - y) - math.sin(heading) * (plant.x - x),
            math.remainder(plant.heading - heading, math.tau))


class DifferentialDriveTest(unittest.TestCase):

    def test_robot_moves_along_the_arc_of_its_speeds(self):
        plant = DifferentialDrive(TB4, 1.0, 2.0, 0.3)
        plant.v, plant.omega = 0.2, 0.8
        for _ in range(100):
            plant.apply(0.2, 0.8, 0.05)
        centre = np.array([1.0, 2.0]) + 0.25 * np.array([-math.sin(0.3), math.cos(0.3)])
        self.assertAlmostEqual(math.dist((plant.x, plant.y), centre), 0.25, delta=1e-12)
        self.assertAlmostEqual(plant.heading, 0.3 + 0.8 * 5.0, delta=1e-12)
        self.assertAlmostEqual(math.atan2(plant.y - centre[1], plant.x - centre[0]),
                               math.remainder(plant.heading - math.pi / 2, math.tau), delta=1e-12)

    def test_wheels_keep_their_limits(self):
        plant = DifferentialDrive(TB4, 0.0, 0.0, 0.0)
        half = TB4.wheel_separation / 2
        wheels = (0.0, 0.0)
        for v, omega in [(5.0, 0.0)] * 20 + [(5.0, 9.0)] * 20 + [(-5.0, -9.0)] * 40:
            plant.apply(v, omega, 0.05)
            new = (plant.v + half * plant.omega, plant.v - half * plant.omega)
            for before, after in zip(wheels, new):
                self.assertLessEqual(abs(after), TB4.max_wheel_speed + 1e-12)
                self.assertLessEqual(abs(after - before), TB4.max_acceleration * 0.05 + 1e-12)
            self.assertLessEqual(abs(plant.omega), TB4.max_angular_speed + 1e-12)
            wheels = new


class TrackingTest(unittest.TestCase):

    def test_robot_tracks_its_reference(self):
        for path in (CURVED, TIGHT):
            agv = turtlebot(path)
            while agv.state.status != "finished":
                agv.step(0.05)
                self.assertLessEqual(agv.state.reference_s, agv.stage_pass.target_s + 1e-9)
                if agv.state.status != "finished":
                    self.assertAlmostEqual(agv.get_s(), float(agv.reference.path_s(agv.state.reference_s)),
                                           delta=1e-9)
            self.assertLess(agv.state.max_reference_error, 1e-4)
            self.assertLessEqual(agv.state.max_path_error, TB4.tracking_tolerance)
            self.assertEqual(agv.get_s(), agv.coord.total)
            self.assertLess(math.dist(agv.get_render_pos(), path[-1][-1]), 1e-5)

    def test_robot_starts_at_its_offset(self):
        path = [[(0.0, 0.0), (0.0, 1.0), (0.0, 2.0)]]
        agv = AGV(0, [(0.0, 0.0), (0.0, 2.0)], (0, 1), TB4, "r", "r", start_offset=(0.1, -0.3))
        agv.path = path
        agv.init_path_lengths()
        self.assertAlmostEqual(agv.plant.x, -0.1, delta=1e-12)
        self.assertAlmostEqual(agv.plant.y, 0.0, delta=1e-12)
        self.assertAlmostEqual(agv.plant.heading, math.pi / 2 - 0.3, delta=1e-12)
        with self.assertRaises(ValueError):
            AGV(0, [(0.0, 0.0), (0.0, 2.0)], (0, 1), TB4, "r", "r", start_offset=(0.0, math.pi / 2))

    def test_robot_converges_to_its_reference(self):
        k2 = 1 / RobotMotionControl.CONVERGENCE_LENGTH ** 2
        for offset, turn in [(0.05, 0.3), (0.1, -0.5)]:
            agv = turtlebot(STRAIGHT)
            agv.plant.y += offset
            agv.plant.heading += turn
            agv.locate()
            lyapunov = []
            while agv.state.status != "finished":
                agv.step(0.05)
                d, e = frenet(agv)
                lyapunov.append(d * d / 2 + e * e / (2 * k2))
                self.assertLessEqual(agv.state.reference_s, agv.stage_pass.target_s + 1e-9)
                if agv.state.reference_s > 1.0:
                    self.assertLess(abs(d), 1e-4)
            self.assertLessEqual(np.diff(lyapunov).max(), 1e-12)

    def test_robot_behind_the_plan_catches_up_without_passing_it(self):
        agv = turtlebot(STRAIGHT)
        agv.horizon_s = 6.0
        for step in range(600):
            if step == 60:
                agv.plant.x -= 0.3
                agv.locate()
            agv.step(0.05)
            self.assertLessEqual(agv.state.reference_s, agv.stage_pass.target_s + 1e-12)
            if step == 200:
                self.assertAlmostEqual(agv.state.reference_s, agv.stage_pass.target_s, delta=1e-6)
        self.assertAlmostEqual(agv.get_s(), 6.0, delta=1e-9)

    def test_robot_turns_in_place_at_a_stop(self):
        path = [[(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)], [(2.0, 0.0), (2.0, 1.0), (2.0, 2.0)]]
        agv = turtlebot(path, [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)])
        corner = agv.reference.point(agv.reference.stops[0])
        headings = []
        while agv.state.status != "finished":
            agv.step(0.05)
            if agv.stage_pass.turning > 0:
                self.assertLess(math.dist(agv.get_render_pos(), corner), 1e-4)
                headings.append(agv.plant.heading)
        self.assertLess(headings[0], 0.01)
        self.assertGreater(headings[-1], math.pi / 2 - 0.01)
        self.assertTrue(np.all(np.diff(headings) >= -1e-12))
        self.assertLess(agv.state.max_reference_error, 1e-4)
        self.assertAlmostEqual(agv.plant.heading, math.pi / 2, delta=1e-6)


class LocalizationTest(unittest.TestCase):

    NOISE = LocalizationNoise(sigma=0.01, sigma_heading=0.02, correlation_time=0.5)

    def test_without_noise_the_estimate_is_the_true_pose(self):
        plant = DifferentialDrive(TB4, 1.0, 2.0, 0.3)
        pose = PoseEstimate(plant, TB4.localization_tolerance)
        plant.apply(0.2, 0.5, 0.05)
        pose.update(0.05)
        self.assertEqual((pose.x, pose.y, pose.heading), (plant.x, plant.y, plant.heading))

    def test_the_position_error_keeps_within_the_tolerance(self):
        plant = DifferentialDrive(TB4, 0.0, 0.0, 0.0)
        wide = LocalizationNoise(sigma=0.05, sigma_heading=0.05, correlation_time=0.5)
        pose, exact = PoseEstimate(plant, 0.03, wide, seed=1), PoseEstimate(plant, 0.0, wide, seed=1)
        errors = []
        for _ in range(2000):
            pose.update(0.05)
            exact.update(0.05)
            errors.append(math.hypot(pose.x - plant.x, pose.y - plant.y))
            self.assertEqual((exact.x, exact.y), (plant.x, plant.y))
        self.assertLessEqual(max(errors), 0.03 + 1e-15)
        self.assertGreater(max(errors), 0.029)
        self.assertNotEqual(exact.heading, plant.heading)

    def test_the_error_has_its_standard_deviation_and_repeats_with_its_seed(self):
        plant = DifferentialDrive(TB4, 0.0, 0.0, 0.0)
        pose, again = PoseEstimate(plant, 1.0, self.NOISE, seed=7), PoseEstimate(plant, 1.0, self.NOISE, seed=7)
        samples = []
        for _ in range(20000):
            pose.update(0.05)
            again.update(0.05)
            samples.append((pose.dx, pose.dy, pose.dheading))
        self.assertEqual((pose.dx, pose.dy, pose.dheading), (again.dx, again.dy, again.dheading))
        std = np.std(samples, axis=0)
        np.testing.assert_allclose(std, [0.01, 0.01, 0.02], rtol=0.1)

    def test_robot_follows_its_estimate_within_the_tracking_tolerance(self):
        for path in (CURVED, TIGHT):
            agv = turtlebot(path)
            agv.localization_noise = self.NOISE
            apart, true_s = 0.0, 0.0
            while agv.state.status != "finished":
                agv.step(0.05)
                apart = max(apart, math.hypot(agv.pose.x - agv.plant.x, agv.pose.y - agv.plant.y))
                true_s = agv.reference.project(agv.plant.x, agv.plant.y, true_s)
                self.assertLessEqual(true_s, agv.stage_pass.target_s + TB4.localization_tolerance)
            self.assertEqual(agv.state.status, "finished")
            self.assertGreater(apart, 0.005)
            self.assertLessEqual(agv.state.max_path_error, TB4.tracking_tolerance)
            end = agv.reference.frame(agv.reference.length)
            self.assertLessEqual(math.hypot(agv.pose.x - end[0], agv.pose.y - end[1]), TB4.controller_tolerance)


if __name__ == "__main__":
    unittest.main()
