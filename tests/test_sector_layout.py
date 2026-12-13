import os
import unittest
import warnings
from itertools import combinations

import numpy as np

from control.AGV import AGV
from control import Bezier
from control.CollisionSectorDetector import Sector
from control.RobotProfile import RobotProfile
from control.StageTransitionControl import StageTransitionControl
from utils.YamlAGVLoader import YamlAGVLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENARIOS = ["two_parabolas_2.yaml", "three_robots_close_paths.yaml", "twisted_path_2.yaml", "six_circles.yaml"]


def prepared_supervisor(scenario: str) -> StageTransitionControl:
    sup = StageTransitionControl()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sup.load_agvs(YamlAGVLoader().load_agvs_yaml(os.path.join(ROOT, "agvs_desc", "sketches", scenario)))
        sup.trigger_path_creation()
        sup.prepare_simulation()
    return sup


def test_profile(radius: float, max_v: float = 1.0, max_a: float = 1.0) -> RobotProfile:
    """Profile whose safety radius is the former 1.1 radius margin and whose reference speed and
    acceleration are max_v and max_a."""
    return RobotProfile(name="test", radius=radius, wheel_separation=radius, wheel_radius=0.1 * radius,
                        max_wheel_speed=1.25 * max_v, max_angular_speed=2.5 * max_v / radius,
                        max_acceleration=1.25 * max_a, tracking_tolerance=0.1 * radius,
                        reference_tolerance=0.06 * radius, reference_ratio=0.8)


def make_agv(path) -> AGV:
    agv = AGV(agv_id=0, marked_states=[path[0][0]], orientation=(1, 0), profile=test_profile(0.4),
              color="r", path_color="r")
    agv.path = path
    agv.init_path_lengths()
    return agv


class ScenarioLayoutTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.supervisors = {name: prepared_supervisor(name) for name in SCENARIOS}

    def test_each_resource_is_one_contiguous_stretch_of_the_path(self):
        for name, sup in self.supervisors.items():
            for agv in sup.agvs:
                intervals = {}
                for curve_idx, sectors in agv.path_sectors.items():
                    for s in sectors:
                        for res_id in s.resource_ids:
                            intervals.setdefault(res_id, []).append(
                                (agv.coord.s(curve_idx, s.t_l[0]), agv.coord.s(curve_idx, s.t_u[0])))
                for res_id, spans in intervals.items():
                    spans.sort()
                    for (_, end), (start, _) in zip(spans, spans[1:]):
                        self.assertLessEqual(start, end + 1e-9, f"{name} agv{agv.id} {res_id} split: {spans}")

    def test_every_colliding_position_pair_shares_a_resource(self):
        grid = np.linspace(0, 1, 150)
        for name, sup in self.supervisors.items():
            for a1, a2 in combinations(sup.agvs, 2):
                r_sum = a1.safety_radius + a2.safety_radius
                for i, curve1 in enumerate(a1.path):
                    for j, curve2 in enumerate(a2.path):
                        pts1 = Bezier.point(curve1, grid)
                        pts2 = Bezier.point(curve2, grid)
                        dist = np.linalg.norm(pts1[:, None, :] - pts2[None, :, :], axis=2)
                        for ti, vi in zip(*np.nonzero(dist < r_sum)):
                            res1 = self._resources_at(a1, i, grid[ti])
                            res2 = self._resources_at(a2, j, grid[vi])
                            self.assertTrue(res1 & res2, f"{name}: agv{a1.id} c{i} t={grid[ti]:.3f} "
                                                         f"vs agv{a2.id} c{j} t={grid[vi]:.3f}")

    @staticmethod
    def _resources_at(agv, curve_idx, t):
        return {r for s in agv.path_sectors.get(curve_idx, [])
                if s.t_l[0] <= t <= s.t_u[0] for r in s.resource_ids}


class GlobalMergeTest(unittest.TestCase):

    def test_closed_route_end_is_not_joined_to_its_start(self):
        sup = StageTransitionControl()
        agv = make_agv([[(0, 0), (5, 5), (10, 0)], [(10, 0), (5, -5), (0, 0)]])
        agv.path_sectors = {0: [Sector((0.0, 0), (0.1, 0), ["start"])],
                            1: [Sector((0.9, 1), (1.0, 1), ["end"])]}
        sup.agvs = [agv]

        sup.global_merge()

        self.assertEqual(agv.path_sectors[0][0].resource_ids, ["start"])
        self.assertEqual(agv.path_sectors[1][0].resource_ids, ["end"])


if __name__ == "__main__":
    unittest.main()
