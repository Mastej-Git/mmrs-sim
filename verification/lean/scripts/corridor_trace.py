"""Observe the unmodified two-robot corridor on the reference-smoothing simulator."""

import argparse
from bisect import bisect_right
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

REVISION = "3a345497fcec3e435fb3a0a84a4f02225c8d2054"
DT = 0.05


def fingerprint(obj):
    data = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def coordinate_data(coord):
    return {
        "offsets": list(map(float, coord.offsets)),
        "lengths": list(map(float, coord.lengths)),
        "total": float(coord.total),
        "knots": [list(map(float, arc._s)) for arc in coord.arcs],
        "slopes": [list(map(float, arc._slopes)) for arc in coord.arcs],
    }


def enclosing_knot(route, distance, upper):
    """ArcLength.t stays in its selected inverse-table bin. Include the entire bin."""
    offsets = route["offsets"]
    if distance >= route["total"]:
        return [len(offsets) - 1, 1.0]
    curve = max(0, bisect_right(offsets, distance) - 1)
    knots = route["knots"][curve]
    local = distance - offsets[curve]
    slot = min(max(bisect_right(knots, local) - 1, 0), len(knots) - 2)
    return [curve, (slot + int(upper)) / (len(knots) - 1)]


def record(root):
    sha = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if (
        sha != REVISION
        or subprocess.check_output(
            [
                "git",
                "-C",
                root,
                "status",
                "--porcelain",
                "--untracked-files=normal",
                "--",
                "control",
                "utils",
                "tests",
                "benchmark.py",
            ],
            text=True,
        ).strip()
    ):
        raise ValueError(f"need clean simulator and tests at {REVISION}")
    sys.path.insert(0, str(root))
    from control.AGV import AGV
    from control.NetSupervisor import NetSupervisor
    from control.PathCoordinate import PathCoordinate
    from control.StageTransitionControl import ControlMethod
    from tests.test_route_bypass import corridor

    fleet = corridor(ControlMethod.DYNAMIC)
    routes, captures, grants = {}, [], []
    identities = {}

    def route_id(robot):
        # Keep the actual objects alive, so replacing a path and coord cannot reuse a key.
        key = (robot.id, id(robot.path), id(robot.coord))
        if key not in identities:
            path = [[[float(x), float(y)] for x, y in piece] for piece in robot.path]
            if any(len(q) != 3 for q in path):
                raise ValueError("corridor certificate expects genuine quadratic pieces")
            data = coordinate_data(robot.coord)
            if data != coordinate_data(PathCoordinate(robot.path)):
                raise ValueError("coordinate tables do not belong to this path")
            if any(any(a >= b for a, b in zip(ks, ks[1:])) for ks in data["knots"]):
                raise ValueError("expected strictly increasing length knots")
            name = fingerprint([path, data])
            routes[name] = dict(path=path, **data)
            identities[key] = (name, robot.path, robot.coord)
        return identities[key][0]

    def horizon(robot, value, route):
        if value == math.inf:
            end = [len(robot.path) - 1, 1.0]
            return {"s_m": None, "end": end, "enclosing_end": end}
        s = float(robot.get_s())
        if not math.isfinite(value) or value < s:
            raise ValueError("unexpected finite horizon behind the vehicle")
        idx, t = robot.coord.locate(value)
        # One outward ulp also covers addition back to s after the room subtraction.
        end = enclosing_knot(route, math.nextafter(float(value), math.inf), True)
        if [idx, float(t)] > end:
            raise ValueError("reported endpoint lies outside inverse-table enclosure")
        return {"s_m": float(value), "end": [idx, float(t)], "enclosing_end": end}

    def observe(phase):
        rows = []
        for robot in fleet.agvs:
            key = route_id(robot)
            route = routes[key]
            start = [robot.state.current_curve_idx, float(robot.state.current_t)]
            s = float(robot.get_s())
            # Include both stored position and its inverse-table bin.
            lower = min(start, enclosing_knot(route, math.nextafter(s, -math.inf), False))
            net = fleet.net_supervisor
            stage = net.stages[robot.id]
            rows.append(
                {
                    "robot": robot.id,
                    "route_and_coordinate": key,
                    "s_m": s,
                    "position": start,
                    "enclosing_start": lower,
                    "xy_m": list(map(float, robot.get_render_pos())),
                    "speed_m_s": float(robot.motion_controller.current_velocity),
                    "radius_m": float(robot.radius),
                    "safety_radius_m": float(robot.safety_radius),
                    "reference_tolerance_m": float(robot.profile.reference_tolerance),
                    "stage": [stage.acquired, stage.released],
                    "holdings": sorted(map(str, stage.resources)),
                    "executor": horizon(robot, robot.horizon_s, route),
                    "supervisor": horizon(robot, net.horizon(robot.id), route),
                }
            )
        captures.append(
            {"phase": phase, "tick": tick, "sim_time_s": round(fleet.sim_time, 9), "vehicles": rows}
        )

    commit, update, motion, fire = (
        fleet.bypass.commit,
        NetSupervisor.update,
        AGV.step,
        NetSupervisor._fire,
    )
    commit_tick = None

    def observe_commit(candidate):
        nonlocal commit_tick
        if commit_tick is not None or candidate.robot_id != 0:
            raise ValueError("expected one rewrite by vehicle 0")
        commit_tick = tick
        observe("before_commit")
        commit(candidate)
        observe("after_commit")

    def observe_update(net):
        update(net)
        if tick == commit_tick:
            observe("after_sync")

    def observe_motion(robot, dt):
        if tick == commit_tick:
            observe(f"before_step_{robot.id}")
        motion(robot, dt)
        if tick == commit_tick:
            observe(f"after_step_{robot.id}")

    def observe_fire(net, robot_id, name):
        previous = net.stages[robot_id].acquired
        result = fire(net, robot_id, name)
        if commit_tick is not None and result.acquired > previous:
            grants.append([tick, robot_id, name])
        return result

    with (
        patch.object(fleet.bypass, "commit", observe_commit),
        patch.object(NetSupervisor, "update", observe_update),
        patch.object(NetSupervisor, "_fire", observe_fire),
        patch.object(AGV, "step", observe_motion),
        redirect_stdout(io.StringIO()),
    ):
        for tick in range(12000):
            fleet.step_all(DT)
            if len(fleet.finish_times) == len(fleet.agvs):
                break
        else:
            raise RuntimeError("mission did not finish")
    return {
        "simulator": REVISION,
        "fixture": "tests.test_route_bypass.corridor(DYNAMIC)",
        "dt_s": DT,
        "rewrite_tick": commit_tick,
        "finish_s": {str(k): round(v, 9) for k, v in sorted(fleet.finish_times.items())},
        "native_contacts": fleet.collision_count,
        "subsequent_grants": grants,
        "routes": routes,
        "captures": captures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(record(args.simulator.resolve()), indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
