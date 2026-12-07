import os
import unittest
import warnings
from itertools import combinations

import numpy as np

from control.AGV import AGV
from control.CollisionSectorDetector import Sector, bezier_point
from control.StageTransitionControl import StageTransitionControl
from utils.YamlAGVLoader import YamlAGVLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENARIOS = ["two_parabolas_2.yaml", "three_robots_close_paths.yaml", "twisted_path_1.yaml", "six_circles.yaml"]


def prepared_supervisor(scenario: str) -> StageTransitionControl:
    sup = StageTransitionControl()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sup.load_agvs(YamlAGVLoader().load_agvs_yaml(os.path.join(ROOT, "agvs_desc", scenario)))
        sup.trigger_path_creation()
        sup.prepare_simulation()
    return sup


def make_agv(path) -> AGV:
    agv = AGV(agv_id=0, marked_states=[path[0][0]], orientation=(1, 0), radius=0.4,
              max_v=1.0, max_a=1.0, color="r", path_color="r")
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

    def test_release_point_lies_at_the_end_of_the_resource_stretch(self):
        for name, sup in self.supervisors.items():
            for agv in sup.agvs:
                used = {r for sectors in agv.path_sectors.values() for s in sectors for r in s.resource_ids}
                self.assertEqual(set(agv.resource_exit_s), used, name)
                for curve_idx, sectors in agv.path_sectors.items():
                    for s in sectors:
                        for res_id in s.resource_ids:
                            self.assertGreaterEqual(
                                agv.resource_exit_s[res_id],
                                agv.coord.s(curve_idx, s.t_u[0]) - 0.001 * agv.coord.lengths[curve_idx] - 1e-9)

    def test_every_colliding_position_pair_shares_a_resource(self):
        grid = np.linspace(0, 1, 150)
        for name, sup in self.supervisors.items():
            for a1, a2 in combinations(sup.agvs, 2):
                r_sum = a1.radius + a2.radius
                for i, curve1 in enumerate(a1.path):
                    for j, curve2 in enumerate(a2.path):
                        pts1 = np.array([bezier_point(curve1, t) for t in grid])
                        pts2 = np.array([bezier_point(curve2, t) for t in grid])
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


class ReleasePassedResourcesTest(unittest.TestCase):

    def setUp(self):
        self.sup = StageTransitionControl()
        self.agv = make_agv([[(0, 0), (5, 0), (10, 0)], [(10, 0), (15, 0), (20, 0)]])
        self.agv.path_sectors = {0: [Sector((0.5, 0), (0.9995, 0), ["r"])],
                                 1: [Sector((0.0, 1), (1.0, 1), [])]}
        self.sup.agvs = [self.agv]
        self.sup.ram.register_collision_pair("r", 0, 1)
        self.sup.build_release_schedule()
        self.sup.ram.global_resources["r"].get_access(self.agv.id)
        self.agv.state.R = {"r"}
        self.agv.state.PH = {"r"}

    def test_resource_is_released_after_jumping_to_the_next_curve(self):
        self.agv.state.current_curve_idx, self.agv.state.current_t = 1, 0.01

        self.sup._release_passed_resources(self.agv)

        self.assertEqual(self.agv.state.PH, set())
        self.assertEqual(self.sup.ram.global_resources["r"].priority_list, [])

    def test_resource_is_kept_inside_the_sector(self):
        self.agv.state.current_curve_idx, self.agv.state.current_t = 0, 0.8

        self.sup._release_passed_resources(self.agv)

        self.assertEqual(self.agv.state.PH, {"r"})


if __name__ == "__main__":
    unittest.main()
