"""Check physical feedback, cover transfers, wheel motion and finite tracking tubes."""

import argparse
import gzip
import json
from itertools import pairwise
from math import floor, inf
from pathlib import Path

from verify import audit_geometry, audit_transitions, curve, stage_distance_um
from verify_tracking import (
    TOL,
    box_gap,
    brake_bound,
    on_path,
    planar,
    require,
    step_bounds,
)

HERE = Path(__file__).resolve().parent


def audit(run, g, tokens, cover, vehicle, twin, *, nominal_native=False, axes=(0, 1)):
    fixed = run["policy"] == "fixed"
    finished = run["status"] == "completed"
    names = ("A", "B")
    reference = [g["nominal"]["A"] if nominal_native else g["revised_path_A"], g["nominal"]["B"]]
    geometry = [(p, axis, [seg[-1][axis] for seg in p]) for p, axis in zip(reference, axes)]
    controls = list(map(curve, g["maneuver"]))
    trace = run["trace"]
    t0, starting, fleet = trace[0]
    end, _, stopped = trace[-1]
    index = {t: (p, f) for t, p, f in trace}
    events = run["measured_events"]
    require(
        t0 == run["offer_s"]
        and t0 == events[0]["t_s"]
        and end == run["end_s"]
        and len(index) == len(trace),
        "invalid physical run clock",
    )
    offset = run["initial_A_lateral_offset_m"]
    require(
        fleet[0][3:] == [0, 0]
        and abs(planar(starting[0], fleet[0]) - offset) < TOL
        and planar(starting[1], fleet[1]) < TOL,
        "wrong physical initial conditions",
    )
    snapshots = {}
    if fixed:
        snapshots, _ = audit_transitions(run, tokens, cover, g["reconnect"], complete=finished)
        qstage, moving = snapshots[max(t for t in snapshots if t <= t0)]
    tbr = inf
    completion = {}
    estimates = {}
    wait_time = None
    rejoined = None
    for e in events:
        t = e["t_s"]
        reference_poses, plant = index[t]
        require(
            e["actual"] == plant
            and all(planar(a, b) < TOL for a, b in zip(reference_poses, e["reference"])),
            f"event/trace mismatch at {t}",
        )
        a, kind = e.get("candidate_action"), e["kind"]
        if a:
            i = names.index(e["robot"])
            err = planar(reference_poses[i], plant[i])
            require(abs(err - e["error_m"]) < TOL, "wrong tracking residual at a gate")
            if kind == "measured_ack":
                require(
                    plant[i][3:] == [0, 0] and err <= g["tracking_allowance_m"],
                    "invalid physical acknowledgement",
                )
            if kind == "await_wheels":
                require(plant[i][3:] != [0, 0], "waiting for already stopped wheels")
        if a == "finish_maneuver":
            require(
                e["state"]["maneuver_active"]
                and {t for t, n in e["state"]["owners"].items() if n == "A"} == cover,
                "released before physical acknowledgement",
            )
            require(
                planar(g["maneuver"][-1][-1], reference_poses[0]) < TOL,
                "wrong reference point at rejoin",
            )
            if kind == "await_wheels":
                wait_time = t
            if kind == "measured_ack":
                rejoined = t
                estimates["reconnect_pose_error_m"] = planar(plant[0], g["maneuver"][-1][-1])
        if kind == "protective_brake":
            tbr = t
            if run["predictive"] and "current_brake_bounds_m" in e:
                dt = run["physical_dt_s"]
                candidate = e["proposed_end_poses"]
                anchor = e["proposed_reference"]
                require(
                    twin[t][1] == plant and twin[round(t + dt, 9)] == (anchor, candidate),
                    "proposed step does not reproduce the matched live run",
                )
                cur = []
                nxt = []
                for i, bot in enumerate(candidate):
                    _, v = step_bounds(plant[i], bot, dt, vehicle, run["yaw_limit_rad_s"])
                    cur.append(brake_bound(plant[i], reference_poses[i], dt, vehicle))
                    step = (
                        max(planar(plant[i], reference_poses[i]), planar(bot, anchor[i]))
                        + v * dt / 2
                    )
                    nxt.append(max(step, brake_bound(bot, anchor[i], dt, vehicle)))
                require(
                    max(cur) <= g["tracking_allowance_m"] < max(nxt)
                    and all(abs(v - y) < TOL for v, y in zip(cur, e["current_brake_bounds_m"]))
                    and all(
                        abs(v - y) < TOL for v, y in zip(nxt, e["next_step_and_brake_bounds_m"])
                    ),
                    "incorrect prospective refusal",
                )
                estimates.update(current_stop_enclosure_m=cur[0], proposed_stop_enclosure_m=nxt[0])
            require(
                e["state"] == events[-1]["state"] == run["events"][-1]["state"]
                and not any(ev["t_s"] > t for ev in run["events"]),
                "grant during emergency brake",
            )
            if e["state"]["maneuver_active"]:
                for label, p in [("alarm", plant[0]), ("rest", stopped[0])]:
                    target = curve([p[:2], p[:2]])
                    estimates[f"physical_distance_to_bypass_at_{label}_um"] = stage_distance_um(
                        controls, target
                    )
    require(
        run["reconnect_ack_s"] == rejoined and run["reconnect_reference_ready_s"] == wait_time,
        "wrong reconnect wait time",
    )
    require(
        (tbr == inf) == finished and all(x[3:] == [0, 0] for x in stopped),
        "wrong final brake state",
    )
    minimum = inf
    producer_min = inf
    eps = g["tracking_allowance_m"]
    radius = g["body_radius_m"]
    maxerr = [planar(a, b) for a, b in zip(fleet, starting)]
    tube = maxerr.copy()
    for (t, p, l), (tn, q, r) in pairwise(trace):
        dt = tn - t
        require(abs(dt - run["physical_dt_s"]) < TOL, "nonuniform physical clock")
        if t in snapshots:
            qstage, moving = snapshots[t]
        boxes = []
        speeds = []
        for i in range(2):
            on_path(geometry[i], q[i])
            if fixed:
                # Each route has a monotone coordinate in these layouts.
                axis = axes[i]
                zone = (
                    g["maneuver"]
                    if i == 0 and moving
                    else [g["nominal"][names[i]][qstage[names[i]]]]
                )
                require(
                    zone[0][0][axis] - TOL <= p[i][axis] <= q[i][axis] + TOL
                    and q[i][axis] <= zone[-1][-1][axis] + TOL,
                    "reference outside currently owned stage or maneuver",
                )
            err = planar(q[i], r[i])
            maxerr[i] = max(maxerr[i], err)
            b, v = step_bounds(l[i], r[i], dt, vehicle, run["yaw_limit_rad_s"])
            boxes.append(b)
            speeds.append(v)
            step = max(planar(l[i], p[i]), err) + v * dt / 2
            tube[i] = max(tube[i], step)
            if run["predictive"] and t < tbr:
                require(
                    max(step, brake_bound(r[i], q[i], dt, vehicle)) <= eps + TOL,
                    "continued despite insufficient conservative stopping envelope",
                )
            if run["predictive"] and t >= tbr:
                require(p[i] == q[i], "changed reference after selecting a certified stop")
            name = names[i]
            finish_at = run["reference_goal_time_s"].get(name)
            # Native goal state is resolved before physical substepping; the
            # last nominal tick ends at the reported native completion time.
            if (
                r[i][3:] == [0, 0]
                and finish_at is not None
                and tn >= finish_at - run["native_dt_s"] + dt - TOL
                and planar(r[i], reference[i][-1][-1]) <= vehicle["goal_tolerance_m"]
            ):
                completion.setdefault(name, tn)
        minimum = min(minimum, box_gap(*boxes) - 2 * radius - 2 * TOL)
        producer_min = min(
            producer_min, min(planar(*l), planar(*r)) - 2 * radius - dt * sum(speeds) / 2
        )
    require(
        minimum > 0
        and run["native_body_overlaps"] == 0
        and abs(producer_min - run["minimum_body_gap_lower_m"]) < TOL,
        "unsafe or incorrect reported clearance",
    )
    require(
        all(abs(a - b) < TOL for a, b in zip(maxerr, run["tracking_error_max_m"]))
        and all(abs(a - b) < TOL for a, b in zip(tube, run["tube_distance_upper_m"])),
        "incorrect reported tube/error bound",
    )
    first_rest = next(
        (t for t, _ref, fleet in trace if t >= tbr and all(bot[3:] == [0, 0] for bot in fleet)),
        None,
    )
    require(first_rest == run["braked_to_rest_s"], "incorrect first physical standstill")
    require(completion == run["goal_within_5mm_at_rest_s"], "incorrect physical goal time")
    if finished and fixed:
        require(
            rejoined is not None and max(tube) <= eps and len(completion) == 2,
            "uncertified successful fixed-plant run",
        )
    return dict(
        policy=run["policy"],
        native_dt_s=run["native_dt_s"],
        yaw_cap_rad_s=run["yaw_limit_rad_s"],
        offset_m=offset,
        predictive=run["predictive"],
        intervals=len(trace) - 1,
        continuous_body_clearance_lower_m=floor(minimum * 10000) / 10000,
        **estimates,
    )


def load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, default=HERE / "live.json.gz")
    parser.add_argument("--native", type=Path, default=HERE / "trials.json.gz")
    parser.add_argument("--tracking", type=Path, default=HERE / "tracking.json.gz")
    args = parser.parse_args()
    native = load(args.native)
    data = load(args.live)
    vehicle = {k: v for k, v in load(args.tracking).items() if k not in ("references", "runs")}
    g = native["geometry"]
    _, tokens, cover, _ = audit_geometry(g, g["body_radius_m"], g["tracking_allowance_m"])

    def key(r):
        return (
            r["policy"],
            r["native_dt_s"],
            r["initial_A_lateral_offset_m"],
            r["yaw_limit_rad_s"],
        )

    twins = {
        key(r): {t: (p, f) for t, p, f in r["trace"]} for r in data["runs"] if not r["predictive"]
    }
    require(len(data["runs"]) == 22 and len(twins) == 18, "missing live comparison")
    print(
        json.dumps(
            {"runs": [audit(r, g, tokens, cover, vehicle, twins[key(r)]) for r in data["runs"]]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
