import math
import tempfile
import unittest
from pathlib import Path

from benchmark import add_ratios, load_meta, run_one, unmet_expectations
from scenarios import build
from scenarios.build import Route
from utils.YamlAGVLoader import YamlAGVLoader


class RouteTest(unittest.TestCase):

    def test_arcs_keep_their_radius_and_turn(self):
        route = Route(1.0, 2.0, 90).arc(0.5, -180)
        self.assertEqual(len(route.curves), 8)
        self.assertAlmostEqual(route.x, 2.0, delta=1e-12)
        self.assertAlmostEqual(route.y, 2.0, delta=1e-12)
        self.assertAlmostEqual(route.heading, -math.pi / 2, delta=1e-12)
        for start, control, end in route.curves:
            self.assertAlmostEqual(math.dist(start, (1.5, 2.0)), 0.5, delta=1e-12)
            self.assertAlmostEqual(math.dist(end, (1.5, 2.0)), 0.5, delta=1e-12)
            self.assertAlmostEqual(math.dist(start, control), math.dist(control, end), delta=1e-12)


class SuiteTest(unittest.TestCase):

    def test_committed_scenarios_are_the_built_ones(self):
        """Except the random family, whose generator takes most of a minute; the committed ones were
        checked when they were built."""
        families = [family for family in build.FAMILIES if family != "random"]
        with tempfile.TemporaryDirectory() as out:
            built = {path.relative_to(out): path.read_text()
                     for path in build.build(Path(out), families, checked=False)}
        committed = {path.relative_to(build.ROOT): path.read_text()
                     for family in families for path in (build.ROOT / family).glob("*.yaml")}
        self.assertEqual(sorted(built), sorted(committed))
        for name, text in built.items():
            self.assertEqual(text, committed[name], name)

    def test_benchmark_lists_the_unmet_expectations_of_the_method(self):
        expect = {"all": {"outcome": "finished"}, "DEFAULT": {"collisions": 0, "wait_time": [0.05, None]},
                  "NO_COLLISION": {"collisions": [1, None]}}
        run = {"mode": "DEFAULT", "outcome": "finished", "collisions": 1, "wait_time": 0.0}
        self.assertEqual([u.split()[0] for u in unmet_expectations(run, expect)], ["collisions", "wait_time"])
        run.update(collisions=0, wait_time=2.5)
        self.assertEqual(unmet_expectations(run, expect), [])
        run.update(mode="NO_COLLISION", outcome="stalled")
        self.assertEqual([u.split()[0] for u in unmet_expectations(run, expect)], ["outcome", "collisions"])

    def test_bypass_scenarios_meet_their_expectations(self):
        for path in sorted((build.ROOT / "bypass").glob("*.yaml")):
            runs = [run_one(str(path), mode, 120.0, 60.0, {}) for mode in build.MODES]
            add_ratios(runs)
            for run in runs:
                self.assertEqual(unmet_expectations(run, load_meta(str(path))["expect"]), [],
                                 (path.name, run["mode"], run.get("error")))

    def test_benchmark_measures_clearance_and_restarts(self):
        parallel = run_one(str(build.ROOT / "pairs" / "parallel_050.yaml"), "DEFAULT", 120.0, 60.0, {})
        self.assertAlmostEqual(parallel["min_clearance"], 0.50 - 2 * 0.17, delta=0.01)
        self.assertEqual(parallel["restarts"], 0)
        crossing = run_one(str(build.ROOT / "pairs" / "cross_090.yaml"), "DEFAULT", 120.0, 60.0, {})
        self.assertGreater(crossing["min_clearance"], 0.0)
        self.assertEqual(crossing["restarts"], 1)
        alone = run_one(str(build.ROOT / "pairs" / "cross_090.yaml"), "NO_COLLISION", 120.0, 60.0, {})
        self.assertLess(alone["min_clearance"], 0.0)

    def test_ratios_compare_with_the_robots_driving_alone(self):
        runs = [{"scenario": "a", "mode": "NO_COLLISION", "outcome": "finished", "makespan": 10.0, "flowtime": 15.0,
                 "finish_times": {"0": 10.0, "1": 5.0}},
                {"scenario": "a", "mode": "DEFAULT", "outcome": "finished", "makespan": 12.0, "flowtime": 18.0},
                {"scenario": "a", "mode": "DYNAMIC", "outcome": "stalled", "makespan": None, "flowtime": None}]
        add_ratios(runs)
        self.assertEqual([(r["makespan_ratio"], r["flowtime_ratio"]) for r in runs],
                         [(1.0, 1.0), (1.2, 1.2), (None, None)])

    def test_loader_reads_the_start_offset(self):
        agvs = YamlAGVLoader().load_agvs_yaml(str(build.ROOT / "motion" / "offset_away.yaml"))
        self.assertEqual(agvs["agv0"].start_offset, (0.1, 0.5))
        agvs = YamlAGVLoader().load_agvs_yaml(str(build.ROOT / "motion" / "straight.yaml"))
        self.assertEqual(agvs["agv0"].start_offset, (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
