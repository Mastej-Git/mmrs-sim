"""Replay the three-circle mission and sample the plant immediately before its bypass."""

import argparse
import contextlib
from collections import deque
import io
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


REVISION = "7a5b4d7bc3cf8bac141187b547ffa6458ffb48ad"
STEP = 0.05


def observe(simulator):
    head = subprocess.check_output(
        ["git", "-C", str(simulator), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != REVISION:
        raise ValueError(f"The three-circle fixture is from simulator revision {REVISION}")
    sys.path.insert(0, str(simulator))
    from control.StageTransitionControl import ControlMethod
    from tests.test_sector_layout import prepared_supervisor

    sup = prepared_supervisor("three_circles.yaml")
    sup.set_control_method(ControlMethod.DYNAMIC)
    sup.prepare_simulation()
    native_commit = sup.bypass.commit
    history = deque(maxlen=2)
    events = []

    def sample(robot):
        return {
            "time_s": round(tick * STEP, 2),
            "centre_m": robot.get_render_pos().tolist(),
            "route_coordinate_m": float(robot.get_s()),
            "controller_speed_mps": float(robot.motion_controller.current_velocity),
        }

    def observe_commit(candidate):
        robot = sup.agvs[candidate.robot_id]
        at_entry = sample(robot)
        previous = history[-2][robot.id]
        assert history[-1][robot.id] == at_entry
        events.append({
            "robot": robot.id,
            "before_previous_step": previous,
            "at_commit_before_installing_route": at_entry,
            "centre_displacement_previous_step_m": math.dist(
                previous["centre_m"], at_entry["centre_m"]
            ),
            "replacement_pieces": len(candidate.curves),
        })
        return native_commit(candidate)

    with patch.object(sup.bypass, "commit", observe_commit):
        for tick in range(12000):
            history.append({robot.id: sample(robot) for robot in sup.agvs})
            sup.step_all(STEP)
            if sup.all_finished():
                break
    assert sup.all_finished() and sup.collision_count == 0
    event, = events
    assert event["robot"] == 0 and event["replacement_pieces"] == 6
    assert event["at_commit_before_installing_route"]["time_s"] == 3.5
    assert event["centre_displacement_previous_step_m"] > 0
    return {
        "simulator": head,
        "fixture": "agvs_desc/three_circles.yaml",
        "step_s": STEP,
        "event": event,
        "completion_s": round((tick + 1) * STEP, 2),
        "collision_events": sup.collision_count,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path, help="Checkout at the archived fixture revision")
    with contextlib.redirect_stdout(io.StringIO()):
        record = observe(parser.parse_args().simulator.resolve())
    print(json.dumps(record, indent=2, allow_nan=False))
