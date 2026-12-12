"""Build the pinned synthetic three-circle case with the current simulator API.

The production three_circles.yaml now uses a scaled TurtleBot 4 profile and does
not exercise a rewrite. This separate regression input keeps the original
geometry and explicit synthetic dynamics; it is not a TurtleBot 4 experiment.
"""
from pathlib import Path

import yaml

from control.AGV import AGV
from control.RobotProfile import RobotProfile
from control.StageTransitionControl import ControlMethod, StageTransitionControl


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "three_circles_regression.yaml"
DT = 0.05


def build_regression_supervisor():
    with FIXTURE.open() as stream:
        config = yaml.safe_load(stream)
    profile = RobotProfile(**config["profile"])
    robots = {}
    for row in config["agvs"]:
        robot = AGV(
            agv_id=int(row["id"][3:]),
            marked_states=[tuple(point) for point in row["marked_states"]],
            orientation=tuple(row["orientation"]),
            profile=profile,
            color=row["color"],
            path_color=row["path_color"],
        )
        robot.path = [[tuple(point) for point in piece] for piece in row["path"]]
        robots[row["id"]] = robot
    supervisor = StageTransitionControl()
    supervisor.set_control_method(ControlMethod.DYNAMIC)
    supervisor.load_agvs(robots)
    supervisor.trigger_path_creation()
    supervisor.prepare_simulation()
    return supervisor
