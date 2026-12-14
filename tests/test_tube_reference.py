import contextlib
import glob
import io
import math
import os
import unittest
import warnings

import numpy as np
from scipy.spatial import cKDTree

from control import Bezier
from control.AGV import AGV
from control.PathCoordinate import PathCoordinate
from control.PathGenerator import PathGenerator
from control.RobotProfile import RobotProfile, load_profile
from control.RouteBypass import bypass_polygon, quadratic_bspline, replace_fragment
from control.StageTransitionControl import StageTransitionControl
from control.TubeReference import TubeReference, smooth_in_tube
from tests.test_sector_layout import ROOT
from utils.YamlAGVLoader import YamlAGVLoader

TB4 = load_profile("turtlebot4")
T = np.linspace(0.0, 1.0, 2001)
MARKED_STATES = [(0.0, 0.0), (3.0, 0.0), (3.4, 2.0), (6.0, 2.4), (6.5, 0.5)]


def reference(path, marked_states=()):
    return TubeReference(path, PathCoordinate(path), list(marked_states), TB4)


def generated_path():
    return PathGenerator().create_path(list(MARKED_STATES), (1, 0), TB4.radius)


def path_point(path, coord, s):
    curve_idx, t = coord.locate(s)
    return Bezier.point(path[curve_idx], t)


def tangent_jumps(path):
    """Points where the tangent of the path jumps."""
    return [np.asarray(curve[-1], dtype=float) for curve, following in zip(path, path[1:])
            if Bezier.unit_tangent(curve, 1.0) @ Bezier.unit_tangent(following, 0.0) < math.cos(1e-3)]


class RobotProfileToleranceTest(unittest.TestCase):

    def test_controller_keeps_the_rest_of_the_tracking_tolerance(self):
        self.assertAlmostEqual(TB4.controller_tolerance,
                               TB4.tracking_tolerance - TB4.reference_tolerance - TB4.localization_tolerance)
        self.assertAlmostEqual(TB4.controller_tolerance, 0.02)

    def test_reference_and_localization_tolerances_cannot_exceed_the_tracking_tolerance(self):
        for reference, localization in [(0.06, 0.0), (0.03, 0.03), (0.03, -0.01)]:
            with self.assertRaises(ValueError):
                RobotProfile(name="bad", radius=0.2, wheel_separation=0.2, wheel_radius=0.02, max_wheel_speed=1.0,
                             max_angular_speed=1.0, max_acceleration=1.0, tracking_tolerance=0.05,
                             reference_tolerance=reference, reference_ratio=0.75,
                             localization_tolerance=localization)

    def test_safety_radius_keeps_the_safety_margin(self):
        self.assertAlmostEqual(TB4.safety_radius, TB4.radius + TB4.tracking_tolerance + TB4.safety_margin)
        with self.assertRaises(ValueError):
            RobotProfile(name="bad", radius=0.2, wheel_separation=0.2, wheel_radius=0.02, max_wheel_speed=1.0,
                         max_angular_speed=1.0, max_acceleration=1.0, tracking_tolerance=0.05,
                         reference_tolerance=0.03, reference_ratio=0.75, safety_margin=-0.01)


class SmoothInTubeTest(unittest.TestCase):

    def corner(self):
        points = np.array([(x, 0.0) for x in np.arange(0.0, 1.0, 0.01)] + [(1.0, y) for y in np.arange(0.0, 1.0, 0.01)])
        radii = np.full(len(points), 0.05)
        radii[[0, 1, -1]] = 0.0
        return points, radii

    @staticmethod
    def energy(points):
        return float((np.diff(points, n=2, axis=0) ** 2).sum())

    def test_points_stay_in_their_discs_and_pinned_points_stay_put(self):
        points, radii = self.corner()
        smoothed = smooth_in_tube(points, radii, 1e-4)
        self.assertTrue(np.all(np.linalg.norm(smoothed - points, axis=1) <= radii + 1e-12))
        np.testing.assert_array_equal(smoothed[[0, 1, -1]], points[[0, 1, -1]])

    def test_smoothing_cuts_the_corner(self):
        points, radii = self.corner()
        smoothed = smooth_in_tube(points, radii, 1e-4)
        self.assertLess(self.energy(smoothed), 0.1 * self.energy(points))
        self.assertGreater(np.linalg.norm(smoothed - points, axis=1).max(), 0.04)

    def test_evenly_spaced_line_is_left_as_it_is(self):
        points = np.column_stack([np.linspace(0.0, 1.0, 50), np.linspace(0.0, 0.5, 50)])
        np.testing.assert_allclose(smooth_in_tube(points, np.full(50, 0.05), 1e-4), points, atol=1e-9)


class TubeReferenceTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.path = generated_path()
        cls.coord = PathCoordinate(cls.path)
        cls.ref = TubeReference(cls.path, cls.coord, MARKED_STATES, TB4)

    def test_samples_are_matched_with_points_of_the_path(self):
        for point, s in zip(self.ref.path_points[::37], self.ref.sample_path_s[::37]):
            np.testing.assert_allclose(point, path_point(self.path, self.coord, s), atol=1e-6)

    def test_reference_stays_in_the_tube_and_closer_at_marked_states(self):
        distance = np.linalg.norm(self.ref.points - self.ref.path_points, axis=1)
        self.assertLessEqual(distance.max(), TB4.reference_tolerance + 1e-9)
        halfway = (self.ref.sample_s[1:] + self.ref.sample_s[:-1]) / 2
        between = [np.linalg.norm(self.ref.point(s) - path_point(self.path, self.coord, self.ref.path_s(s)))
                   for s in halfway[::11]]
        self.assertLessEqual(max(between), TB4.reference_tolerance + 1e-3)
        for state in MARKED_STATES:
            gap = np.linalg.norm(self.ref.points - state, axis=1).min()
            self.assertLessEqual(gap, TubeReference.MARKED_STATE_TOLERANCE + 1e-9, state)

    def test_reference_starts_along_the_path_and_ends_at_its_end(self):
        np.testing.assert_allclose(self.ref.point(0.0), self.path[0][0], atol=1e-12)
        np.testing.assert_allclose(self.ref.tangent(0.0), Bezier.unit_tangent(self.path[0], 0.0), atol=1e-3)
        np.testing.assert_allclose(self.ref.point(self.ref.length), self.path[-1][-1], atol=1e-12)

    def test_reference_is_much_smoother_than_the_path(self):
        path_radius = 1 / max(np.abs(Bezier.curvature(curve, T)).max() for curve in self.path)
        self.assertLess(path_radius, 0.03)
        self.assertGreater(self.ref.min_radius(), 3 * path_radius)
        self.assertGreaterEqual(self.ref.min_radius(), 2 * TB4.controller_tolerance)
        self.assertEqual(self.ref.stops, [])

    def test_curvature_is_continuous(self):
        knots = self.ref.sample_s[1:-1]
        jump = np.abs(self.ref.curvature(knots + 1e-7) - self.ref.curvature(knots - 1e-7)).max()
        self.assertLess(jump, 1e-3 * np.abs(self.ref.curvature(knots)).max())

    def test_progress_maps_to_the_path_coordinate_both_ways(self):
        self.assertEqual(self.ref.path_s(0.0), 0.0)
        self.assertAlmostEqual(float(self.ref.path_s(self.ref.length)), self.coord.total)
        s = np.linspace(0.0, self.ref.length, 500)
        self.assertTrue(np.all(np.diff(self.ref.path_s(s)) > 0))
        np.testing.assert_allclose(self.ref.reference_s(self.ref.path_s(s)), s, atol=1e-9)

    def test_frame_matches_the_point_tangent_and_curvature(self):
        for s in np.linspace(0.0, self.ref.length, 97):
            x, y, heading, curvature = self.ref.frame(float(s))
            np.testing.assert_allclose((x, y), self.ref.point(s), atol=1e-12)
            np.testing.assert_allclose((math.cos(heading), math.sin(heading)), self.ref.tangent(s), atol=1e-12)
            self.assertAlmostEqual(curvature, float(self.ref.curvature(s)), delta=1e-9)

    def test_projection_finds_the_closest_point_near_the_guess(self):
        for s in np.linspace(0.5, self.ref.length - 0.5, 41):
            x, y, heading, curvature = self.ref.frame(float(s))
            for offset in (-0.02, 0.0, 0.02):
                point = (x - offset * math.sin(heading), y + offset * math.cos(heading))
                self.assertAlmostEqual(self.ref.project(*point, float(s) + 0.01), s, delta=1e-9)


class CornerTest(unittest.TestCase):

    def test_corner_too_sharp_for_the_tube_is_a_stop(self):
        path = [[(0.0, 0.0), (2.0, 0.0)], [(2.0, 0.0), (0.2, 0.3)]]
        ref = reference(path)
        self.assertEqual(len(ref.stops), 1)
        np.testing.assert_allclose(ref.point(ref.stops[0]), (2.0, 0.0), atol=1e-12)
        np.testing.assert_allclose(ref.tangent(ref.stops[0] - 1e-6), (1.0, 0.0), atol=1e-3)
        np.testing.assert_allclose(ref.tangent(ref.stops[0] + 1e-6), Bezier.unit_tangent(path[1], 0.0), atol=1e-3)

    def test_gentle_corner_is_rounded_within_the_tube(self):
        path = [[(0.0, 0.0), (2.0, 0.0)], [(2.0, 0.0), (4.0, 0.7)]]
        ref = reference(path)
        self.assertEqual(ref.stops, [])
        self.assertLessEqual(np.linalg.norm(ref.points - ref.path_points, axis=1).max(), TB4.reference_tolerance + 1e-9)
        self.assertGreater(ref.min_radius(), 2 * TB4.controller_tolerance)

    def test_corner_at_a_marked_state_has_to_be_rounded_closer(self):
        path = [[(0.0, 0.0), (2.0, 0.0)], [(2.0, 0.0), (2.0, 2.0)]]
        self.assertEqual(reference(path).stops, [])
        self.assertEqual(len(reference(path, [(2.0, 0.0)]).stops), 1)


class ReroutedTest(unittest.TestCase):

    START = 5.0

    @classmethod
    def setUpClass(cls):
        cls.path = [[(x, 0.0), (x + 1.5, 0.0), (x + 3.0, 0.0)] for x in np.arange(0.0, 15.0, 3.0)]
        cls.coord = PathCoordinate(cls.path)
        cls.old = TubeReference(cls.path, cls.coord, [], TB4)
        polygon, cls.old_end = bypass_polygon(cls.path, cls.coord, cls.START, 6.0, 8.0, 0.44, 1, math.radians(75), 24)
        curves = quadratic_bspline(polygon)
        labels = iter(range(100))
        cls.new_path, _, first = replace_fragment(cls.path, [str(i) for i in range(5)], cls.coord, cls.START,
                                                  cls.old_end, curves, lambda: f"b{next(labels)}")
        cls.new_coord = PathCoordinate(cls.new_path)
        cls.new_end = cls.new_coord.s(first + len(curves) - 1, 1.0)
        cls.ref = cls.old.rerouted(cls.new_path, cls.new_coord, cls.START, cls.old_end, cls.new_end)

    def test_reference_before_and_after_the_blend_stretch_is_kept(self):
        blend = TubeReference.BLEND_LENGTH
        head = self.old.sample_path_s <= self.START - blend
        np.testing.assert_array_equal(self.ref.points[:head.sum()], self.old.points[head])
        tail = self.old.sample_path_s >= self.old_end + blend
        np.testing.assert_array_equal(self.ref.points[-tail.sum():], self.old.points[tail])
        np.testing.assert_allclose(self.ref.sample_path_s[-tail.sum():],
                                   self.old.sample_path_s[tail] + self.new_end - self.old_end, atol=1e-9)
        behind = np.linspace(0.0, self.START - blend - 0.1, 200)
        np.testing.assert_allclose(self.ref.point(self.ref.reference_s(behind)),
                                   self.old.point(self.old.reference_s(behind)), atol=1e-9)

    def test_rerouted_reference_follows_the_new_path_in_the_tube(self):
        ref = self.ref
        self.assertLessEqual(np.linalg.norm(ref.points - ref.path_points, axis=1).max(), TB4.reference_tolerance + 1e-9)
        for i in range(0, len(ref.points), 7):
            np.testing.assert_allclose(ref.path_points[i], path_point(self.new_path, self.new_coord,
                                                                      ref.sample_path_s[i]), atol=1e-6)
        self.assertTrue(np.all(np.diff(ref.sample_path_s) > 0))
        self.assertGreater(ref.min_radius(), 2 * TB4.controller_tolerance)
        self.assertAlmostEqual(float(ref.path_s(ref.length)), self.new_coord.total)

    def test_local_smoothing_is_close_to_smoothing_the_whole_new_path(self):
        full = TubeReference(self.new_path, self.new_coord, [], TB4)
        local = self.ref.point(np.linspace(0.0, self.ref.length, 20000))
        gap = cKDTree(full.point(np.linspace(0.0, full.length, 20000))).query(local)[0]
        self.assertLess(gap.max(), 5e-4)

    def test_a_stop_near_the_replaced_stretch_cannot_be_rerouted(self):
        path = [[(0.0, 0.0), (4.0, 0.0)], [(4.0, 0.0), (0.5, 0.4)]]
        coord = PathCoordinate(path)
        old = TubeReference(path, coord, [], TB4)
        self.assertEqual(len(old.stops), 1)
        new_path = [[(0.0, 0.0), (3.8, 0.0)], [(3.8, 0.0), (3.9, 0.1), (4.0, 0.0)], *path[1:]]
        new_coord = PathCoordinate(new_path)
        self.assertIsNone(old.rerouted(new_path, new_coord, 3.8, 4.0, new_coord.offsets[2]))


class AgvReferenceTest(unittest.TestCase):

    def test_reference_is_built_once_per_path(self):
        agv = AGV(agv_id=0, marked_states=list(MARKED_STATES), orientation=(1, 0), profile=TB4, color="r",
                  path_color="r")
        agv.path = generated_path()
        agv.init_path_lengths()
        first = agv.reference
        self.assertIs(agv.reference, first)
        agv.path = agv.path[:2]
        agv.init_path_lengths()
        self.assertIsNot(agv.reference, first)
        self.assertAlmostEqual(float(agv.reference.path_s(agv.reference.length)), agv.coord.total)


class ScenarioReferenceTest(unittest.TestCase):

    def test_references_stay_in_the_tube_and_stop_only_at_corners_of_the_path(self):
        for scenario in sorted(glob.glob(os.path.join(ROOT, "agvs_desc", "sketches", "*.yaml"))
                               + glob.glob(os.path.join(ROOT, "scenarios", "*", "*.yaml"))):
            name = os.path.relpath(scenario, ROOT)
            sup = StageTransitionControl()
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("ignore", RuntimeWarning)
                sup.load_agvs(YamlAGVLoader().load_agvs_yaml(scenario))
                sup.trigger_path_creation()
            for agv in sup.agvs:
                ref, where = agv.reference, (name, agv.id)
                tolerance = agv.profile.reference_tolerance
                self.assertLessEqual(np.linalg.norm(ref.points - ref.path_points, axis=1).max(), tolerance + 1e-9, where)
                self.assertGreaterEqual(ref.min_radius(), 2 * agv.profile.controller_tolerance, where)
                jumps = tangent_jumps(agv.path)
                for stop in ref.stops:
                    self.assertTrue(any(np.linalg.norm(ref.point(stop) - jump) < 1e-9 for jump in jumps), where)
                for state in agv.marked_states:
                    if np.linalg.norm(ref.path_points - state, axis=1).min() < 1e-9:
                        gap = np.linalg.norm(ref.points - state, axis=1).min()
                        self.assertLessEqual(gap, TubeReference.MARKED_STATE_TOLERANCE + 1e-9, (where, state))


if __name__ == "__main__":
    unittest.main()
