"""Replay the three-circle handovers across the pre-smoothing and reference-smoothing simulator revisions.

Pass the old and new simulator checkouts and PR 74's original synthetic YAML.
The production scenario uses each revision's native loader and TurtleBot profile.
Repeat the archived synthetic input on the new revision at two explicit reference
allowances, preserving every legacy YAML field. The independent two-robot
positive control uses the new revision's upstream corridor fixture unchanged.
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


OLD = "31d5c1541735beeec57b5bbb35cafcefd47428ab"
NEW = "3a345497fcec3e435fb3a0a84a4f02225c8d2054"
DT = 0.05


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic(fixture, allowance):
    import yaml
    from control.AGV import AGV
    from control.RobotProfile import RobotProfile
    from control.StageTransitionControl import ControlMethod, StageTransitionControl

    config = yaml.safe_load(fixture.read_bytes())
    profile_args = dict(config["profile"])
    if allowance is not None:
        profile_args["reference_tolerance"] = allowance
    profile = RobotProfile(**profile_args)
    robots = {}
    for row in config["agvs"]:
        agv = AGV(int(row["id"][3:]), list(map(tuple, row["marked_states"])),
                  tuple(row["orientation"]), profile, row["color"], row["path_color"])
        agv.path = [list(map(tuple, curve)) for curve in row["path"]]
        robots[row["id"]] = agv
    sup = StageTransitionControl()
    sup.set_control_method(ControlMethod.DYNAMIC)
    sup.load_agvs(robots)
    sup.trigger_path_creation()
    sup.prepare_simulation()
    return sup


def replay(fleet):
    import benchmark
    from control.NetSupervisor import NetSupervisor

    changes = []
    waiting = {}
    awaiting_fleet_grant = []
    check_contacts = fleet._check_physical_collisions
    minimum_gap = math.inf

    def observe_contacts():
        nonlocal minimum_gap
        for a, b in combinations(fleet.agvs, 2):
            gap = math.dist(a.get_render_pos(), b.get_render_pos()) - a.radius - b.radius
            minimum_gap = min(gap, minimum_gap)

    def after_step():
        check_contacts()
        observe_contacts()

    commit = fleet.bypass.commit
    fire = NetSupervisor._fire

    def now():
        return round(fleet.sim_time, 6)

    def observe_commit(candidate):
        robot = candidate.robot_id
        agv = next(vehicle for vehicle in fleet.agvs if vehicle.id == robot)
        speed = float(agv.motion_controller.current_velocity)
        commit(candidate)
        change = {"robot": robot, "rewrite_s": now(), "speed_before_rewrite_m_s": round(speed, 9),
                  "next_resource_grant_s": None,
                  "first_subsequent_fleet_grant": None}
        awaiting_fleet_grant.append(change)
        changes.append(change)
        waiting[robot] = change

    def observe_fire(net, robot, name):
        acquired = net.stages[robot].acquired
        result = fire(net, robot, name)
        if net is fleet.net_supervisor and result.acquired > acquired:
            for change in awaiting_fleet_grant:
                change["first_subsequent_fleet_grant"] = {"robot": robot, "time_s": now()}
            awaiting_fleet_grant.clear()
            if robot in waiting:
                waiting.pop(robot)["next_resource_grant_s"] = now()
        return result

    observe_contacts()
    with (patch.object(fleet.bypass, "commit", observe_commit),
          patch.object(NetSupervisor, "_fire", observe_fire),
          patch.object(fleet, "_check_physical_collisions", after_step)):
        result = benchmark._simulate(fleet, fleet.control_method, 600, 60)
    if len(changes) != result["dynamic_reconfigs"]:
        raise ValueError("observer and simulator disagree about committed route changes")
    profile = fleet.agvs[0].profile
    return {
        "profile": profile.name, "radius_m": profile.radius,
        "tracking_tolerance_m": profile.tracking_tolerance,
        "reference_tolerance_m": getattr(profile, "reference_tolerance", None),
        "outcome": result["outcome"], "finish_s": result["finish_times"],
        "makespan_s": result["makespan"], "native_contact_events": result["collisions"],
        "minimum_sampled_guide_body_gap_m": round(minimum_gap, 9),
        "bypass_stats": result["bypass_stats"], "rewrites": changes,
    }


def one_checkout(root, fixture):
    revision = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if revision not in (OLD, NEW):
        raise ValueError(f"unsupported simulator revision {revision}")
    if subprocess.check_output(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"]).strip():
        raise ValueError("simulator has modified tracked files")
    sys.path.insert(0, str(root))
    with contextlib.redirect_stdout(io.StringIO()):
        import benchmark
        from control.StageTransitionControl import ControlMethod
        if benchmark.DT != DT:
            raise ValueError("unexpected benchmark time step")
        stock = root / "agvs_desc/three_circles.yaml"
        runs = {"production": replay(benchmark.build_supervisor(str(stock), ControlMethod.DYNAMIC))}
        for allowance in ([None] if revision == OLD else [0.02, 0.03]):
            name = "synthetic" if allowance is None else f"synthetic_{round(allowance*1000)}mm_reference"
            runs[name] = replay(synthetic(fixture, allowance))
        controls = {}
        if revision == NEW:
            from tests.test_route_bypass import corridor
            for mode in (ControlMethod.DEFAULT, ControlMethod.DYNAMIC):
                controls[mode.name] = replay(corridor(mode))
    return {"revision": revision, "upstream_corridor_control": controls, "production_map_sha256": sha(stock),
            "production_profile_sha256": sha(root / "robot_profiles/turtlebot4.yaml"), "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("simulators", type=Path, nargs="+")
    parser.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    fixture = args.fixture.resolve()
    if args.single:
        if len(args.simulators) != 1:
            parser.error("worker requires one checkout")
        print(json.dumps(one_checkout(args.simulators[0].resolve(), fixture)))
        return
    if len(args.simulators) != 2:
        parser.error("give the old simulator and the new simulator")
    env = dict(os.environ, PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    cases = [json.loads(subprocess.check_output([sys.executable, "-B", __file__, "--single",
                                                fixture, root.resolve()], env=env))
             for root in args.simulators]
    if [case["revision"] for case in cases] != [OLD, NEW]:
        parser.error("give checkouts in historical then current order")
    print(json.dumps({"step_s": DT, "synthetic_fixture_sha256": sha(fixture), "simulators": cases}, indent=2))


if __name__ == "__main__":
    main()
