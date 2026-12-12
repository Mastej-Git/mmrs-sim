"""Repeat the three-circle comparison with and without robot 2.

Run with the simulator's Python dependencies:
    python suite/third_robot.py /path/to/mmrs-sim > third-robot.json
The argument is a clean checkout of the recorded proof revision. All four
trials use the stock controller and benchmark. Only the input fleet changes.
"""

import argparse
import contextlib
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import yaml


REVISION = "94e9907e12b0b9c5a4058cc66896646edbf89d57"
SCENARIO = "agvs_desc/three_circles.yaml"
SCENARIO_SHA256 = "8a41eb565e91311c953c2b53819044c9adb75f8703716d37f66b2876c3dc294c"


def hypothetical_contact(supervisor, outgoing_limit, tick, dt):
    """Compare two control-polygon endpoints, hence actual points on the curves."""
    r0, r1 = supervisor.agvs[0], supervisor.agvs[1]
    p, q = r0.path[2][-1], r1.path[3][-1]
    s0, s1 = r0.coord.s(2, 1.0), r1.coord.s(3, 1.0)
    limit1 = supervisor.net_supervisor.horizon(1)
    assert r0.get_s() <= outgoing_limit < s0
    assert math.isinf(supervisor.net_supervisor.horizon(0))
    assert r1.get_s() <= limit1 < s1
    distance_sq = sum((Fraction(x) - Fraction(y)) ** 2 for x, y in zip(p, q))
    radii_sq = (Fraction(r0.radius) + Fraction(r1.radius)) ** 2
    assert distance_sq < radii_sq
    return {
        "time_s": round(tick * dt, 2),
        "comparison": "Granted robot-0 endpoint versus an ungranted future robot-1 endpoint",
        "robot_0": {"piece_index": 2, "parameter": 1, "point_m": list(p),
                    "coordinate_m": s0, "old_limit_m": outgoing_limit, "new_limit": "route_end"},
        "robot_1": {"piece_index": 3, "parameter": 1, "point_m": list(q),
                    "coordinate_m": s1, "actual_limit_m": limit1},
        "squared_distance_m2_exact": str(distance_sq),
        "squared_sum_physical_radii_m2_exact": str(radii_sq),
    }


def run_trial(benchmark, net_class, source, mode):
    supervisor = benchmark.build_supervisor(str(source), mode)
    grant_counts = {a.id: 0 for a in supervisor.agvs}
    commits = []
    witness = None
    tick = -1
    step = supervisor.step_all
    commit = supervisor.bypass.commit
    fire = net_class._fire

    def observe_step(dt):
        nonlocal tick
        tick += 1
        return step(dt)

    def observe_commit(candidate):
        robot = candidate.robot_id
        net = supervisor.net_supervisor
        stage = net.stages[robot]
        requested = net.mmrs.routes[robot].acquisitions[stage.acquired].resources
        holders = sorted(i for i, st in net.stages.items() if i != robot and requested & st.resources)
        commits.append({"robot": robot, "time_s": round(tick * benchmark.DT, 2),
                        "holders_of_requested_resources": holders})
        return commit(candidate)

    def observe_fire(net, robot, name):
        nonlocal witness
        is_grant = net.net.transitions[name].data["kind"] == "acquire"
        before = net.horizon(robot)
        result = fire(net, robot, name)
        if is_grant:
            grant_counts[robot] += 1
            if len(grant_counts) == 3 and robot == 0 and commits and witness is None:
                witness = hypothetical_contact(supervisor, before, tick, benchmark.DT)
        return result

    with (patch.object(supervisor, "step_all", observe_step),
          patch.object(supervisor.bypass, "commit", observe_commit),
          patch.object(net_class, "_fire", observe_fire)):
        result = benchmark._simulate(supervisor, mode, max_time=600, stall_time=60)
    assert result["outcome"] == "finished" and len(commits) == result["dynamic_reconfigs"]
    return {
        "robot_ids": sorted(grant_counts), "mode": mode.name, "outcome": result["outcome"],
        "makespan_s": result["makespan"], "completion_times_s": result["finish_times"],
        "grants_by_robot": grant_counts, "accepted_detours": commits,
        "bypass_attempts": (result["bypass_stats"] or {}).get("attempts", 0),
        "sampled_contact_onsets": result["collisions"],
    }, witness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    args = parser.parse_args()
    root = args.simulator.resolve()
    sha = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if sha != REVISION:
        parser.error(f"expected revision {REVISION}, found {sha}")
    subprocess.run(["git", "-C", root, "diff", "--quiet", "HEAD", "--",
                    "agvs_desc/three_circles.yaml", "benchmark.py", "control", "utils"], check=True)
    source = root / SCENARIO
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SCENARIO_SHA256
    sys.path.insert(0, str(root))
    import benchmark
    from control.NetSupervisor import NetSupervisor

    config = yaml.safe_load(source.read_text())
    assert [row["id"] for row in config["agvs"]] == ["agv0", "agv1", "agv2"]
    reduced = {**config, "agvs": config["agvs"][:2]}
    runs = []
    witnesses = []
    with tempfile.TemporaryDirectory() as work:
        pair = Path(work) / "two-retained-robots.yaml"
        pair.write_text(yaml.safe_dump(reduced, sort_keys=False))
        assert yaml.safe_load(pair.read_text()) == reduced
        with contextlib.redirect_stdout(io.StringIO()):
            for trial in (pair, source):
                for mode in (benchmark.ControlMethod.DEFAULT, benchmark.ControlMethod.DYNAMIC):
                    row, witness = run_trial(benchmark, NetSupervisor, trial, mode)
                    runs.append(row)
                    if witness is not None:
                        witnesses.append(witness)
    assert len(witnesses) == 1
    output = {"simulator_revision": sha, "fixture": SCENARIO, "fixture_sha256": SCENARIO_SHA256,
              "tick_s": benchmark.DT, "runs": runs, "hypothetical_contact": witnesses[0]}
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
