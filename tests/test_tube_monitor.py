import math
import tempfile
import unittest
from pathlib import Path

import yaml

from benchmark import build_supervisor
from control.RobotProfile import load_profile
from control.StageTransitionControl import ControlMethod
from control.TubeMonitor import TubeMonitor
from scenarios import build

DT = 0.05
TB4 = load_profile("turtlebot4")


def lane(i: int, x: float, y: float, length: float) -> dict:
    return {"id": f"agv{i}", "profile": "turtlebot4", "color": "r", "path_color": "r",
            "marked_states": [[x, y], [x + length, y]],
            "path": [[[x, y], [x + length / 2, y], [x + length, y]]]}


class TubeMonitorTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Lanes 0.56 m apart, just further than the sum of the safety radii, driven in opposite directions
        cls.folder = tempfile.TemporaryDirectory()
        cls.lanes = str(Path(cls.folder.name) / "lanes.yaml")
        Path(cls.lanes).write_text(yaml.safe_dump({"agvs": [lane(0, 0.0, 0.28, 5.0), lane(1, 5.0, -0.28, -5.0)]}))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def drive(self, push: float, monitored: bool = True, until: float = 40.0):
        """Pushes the first robot towards the other lane half a metre before the robots meet; returns
        the supervisor and the smallest distance between the robots."""
        sup = build_supervisor(self.lanes, ControlMethod.DEFAULT)
        if not monitored:
            sup.tube_monitor.update = lambda: None
        first, second = sup.agvs
        pushed, closest = False, math.inf
        while sup.sim_time < until and not sup.all_finished():
            if not pushed and second.plant.x - first.plant.x <= 0.5:
                first.plant.y -= push
                first.locate()
                pushed = True
            sup.step_all(DT)
            closest = min(closest, math.hypot(first.plant.x - second.plant.x, first.plant.y - second.plant.y))
        return sup, closest

    def test_robots_keep_their_margins_from_a_robot_out_of_its_tube(self):
        sup, closest = self.drive(0.2)
        self.assertTrue(sup.all_finished())
        self.assertEqual(sup.tube_monitor.exits, 1)
        self.assertEqual(sup.collision_count, 0)
        self.assertGreaterEqual(closest, 2 * (TB4.radius + TB4.safety_margin))

    def test_robots_stand_still_rather_than_collide(self):
        unmonitored, _ = self.drive(0.31, monitored=False)
        self.assertGreater(unmonitored.collision_count, 0)
        sup, _ = self.drive(0.31, until=25.0)
        self.assertEqual(sup.collision_count, 0)
        self.assertFalse(any(agv.state.status == "finished" for agv in sup.agvs))
        self.assertTrue(all(abs(agv.plant.v) < 1e-3 for agv in sup.agvs))

    def test_robot_out_of_its_tube_creeps_back_to_it(self):
        sup = build_supervisor(str(build.ROOT / "motion" / "offset_lateral_m010.yaml"), ControlMethod.DEFAULT)
        robot = sup.agvs[0]
        creep, fastest = TubeMonitor.CREEP_RATIO * TB4.reference_speed, 0.0
        while not sup.all_finished():
            sup.step_all(DT)
            if sup.tube_monitor.out:
                fastest = max(fastest, robot.stage_pass.target_v)
        self.assertEqual(sup.tube_monitor.exits, 1)
        self.assertGreater(fastest, 0.0)
        self.assertLessEqual(fastest, creep + 1e-9)
        self.assertEqual(sup.tube_monitor.out, set())

    def test_a_robot_is_out_of_its_tube_once_its_estimate_leaves_room_for_the_localization_error(self):
        sup = build_supervisor(str(build.ROOT / "motion" / "straight.yaml"), ControlMethod.DEFAULT)
        robot = sup.agvs[0]
        robot.plant.y += 0.03
        for error, out in [(0.0, set()), (TB4.tracking_tolerance - TB4.localization_tolerance - 0.031, set()),
                           (0.021, {robot.id})]:
            robot.pose.dy = error
            robot.locate()
            sup.tube_monitor.update()
            self.assertEqual(sup.tube_monitor.out, out, error)

    def test_robots_are_not_watched_without_coordination(self):
        sup = build_supervisor(str(build.ROOT / "motion" / "offset_lateral_m010.yaml"), ControlMethod.NO_COLLISION)
        while not sup.all_finished():
            sup.step_all(DT)
        self.assertEqual(sup.tube_monitor.exits, 0)


if __name__ == "__main__":
    unittest.main()
