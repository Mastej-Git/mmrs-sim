"""Independent wheel and stop replay of the steering-authority comparison."""

import argparse
import gzip
import json
from bisect import bisect_right
from itertools import product
from math import atan2, ceil, floor, inf
from pathlib import Path

from feedback_cases_verify import command_wheels
from revised_aisles_verify import VEHICLE, wheel_step
from tracking import distance_interval
from verify import audit_transitions, require
from verify_layouts import read_geometry
from verify_tracking import angle, brake_bound, control_eval, planar

HERE = Path(__file__).parent
EPS = 1e-8
COVER = 0.050
BRAKE_MODEL = {"wheel_track_m": 0.233, "wheel_rate_limit_m_s2": 0.9}


def close(x, y):
    return len(x) == len(y) and all(abs(a - b) < EPS for a, b in zip(x, y))


def spline_pose(pieces, s):
    piece = pieces[max(0, bisect_right([p["offset"] for p in pieces], s) - 1)]
    x = s - piece["offset"]
    knots = piece["knots"]
    require(-EPS <= x <= knots[-1] + EPS, "reference outside native spline")
    j = min(max(0, bisect_right(knots, x) - 1), len(knots) - 2)
    u = x - knots[j]
    a, b, c, d = (coefficient[j] for coefficient in piece["coefficients"])
    pos = [((a[i] * u + b[i]) * u + c[i]) * u + d[i] for i in range(2)]
    vel = [(3 * a[i] * u + 2 * b[i]) * u + c[i] for i in range(2)]
    return [*pos, atan2(vel[1], vel[0])]


def guide(path, q, spline):
    k, u, s, x, y, theta = q
    require(0 <= k < len(path) and 0 <= u <= 1, "invalid nominal parameter")
    p = spline_pose(spline, s)
    require(
        planar(p, (x, y)) < EPS and abs(angle(theta - p[2])) < EPS, "wrong spline pose"
    )
    return control_eval(path[k], u)


def up_mm(m):
    return ceil((m + EPS) * 1e6) / 1000


def audit_run(r, g, splines, tokens, reservation):
    h, yaw, dt = r["h_s"], r["yaw_rad_s"], r["dt_s"]
    law, offset = r["law"], r["offset_m"]
    paths = [g["revised_path_A"], g["nominal"]["B"]]
    state, old = r["initial"], r["initial_ref"]
    initial_guide = [guide(path, q, sp) for path, q, sp in zip(paths, old, splines)]
    require(
        close(state[0], [0, offset, 0, 0, 0])
        and planar(initial_guide[0], (0, 0)) < EPS,
        "wrong stopped robot or disturbance",
    )
    require(
        planar(state[1], initial_guide[1]) < EPS and state[1][3] == state[1][4] > 0,
        "wrong neighbor motion at offer",
    )
    require(
        r["offer_s"] == 5.15 and r["native_contacts"] == 0,
        "unexpected offer or contact",
    )
    alarm = r["alarm"]
    cutoff = alarm["step"] if alarm else len(r["trace"])
    snapshots, orders = audit_transitions(
        r, tokens, reservation, g["reconnect"], complete=not alarm
    )
    require(
        orders
        and next(e["t_s"] for e in r["events"] if e["kind"] == "start_maneuver")
        == r["offer_s"],
        "offer was not admitted",
    )
    require(r["final_allocation"] == r["events"][-1]["state"], "bad end allocation")
    times = sorted(snapshots)
    hold = r["offer_s"] + cutoff * h
    if alarm:
        require(
            0 <= cutoff < len(r["trace"])
            and max(times) <= hold + EPS
            and alarm["allocation"] == r["final_allocation"]
            and r["final_allocation"]["maneuver_active"],
            "brake did not retain the active reservation",
        )
    rejoin_time = next(
        (e["t_s"] for e in r["events"] if e["kind"] == "finish_maneuver"), None
    )
    rejoin = None

    def clock(n):
        return round(r["offer_s"] + n * h, 9)

    clearance, body_guide, body_ref, ref_guide = inf, 0.0, 0.0, 0.0
    brake_tube, alarm_center = None, None
    peak_timed_error = max(planar(p, q[3:]) for p, q in zip(state, old))
    goals = {}
    for j, row in enumerate(r["trace"]):
        nxt = row["ref"]
        braking = j >= cutoff
        mark_time = r["offer_s"] + (j // round(dt / h)) * dt
        stage, moving = snapshots[
            times[bisect_right(times, min(mark_time, hold) + EPS) - 1]
        ]
        after, speeds = [], []
        for i, (path, robot, p, q, n, wheels) in enumerate(
            zip(paths, ("A", "B"), state, old, nxt, row["wheels"], strict=True)
        ):
            before_pt, end_pt = guide(path, q, splines[i]), guide(path, n, splines[i])
            if robot == "A" and moving:
                low, high = g["maneuver"][0][0][0], g["maneuver"][-1][-1][0]
                require(
                    low - EPS <= min(before_pt[0], end_pt[0])
                    and max(before_pt[0], end_pt[0]) <= high + EPS,
                    "guide exceeds active maneuver",
                )
            else:
                segment = g["nominal"][robot][stage[robot]]
                for pt in (before_pt, end_pt):
                    require(
                        sum(planar(pt, end) for end in segment)
                        <= planar(*segment) + EPS,
                        "guide exceeds owned stage",
                    )
            if braking:
                require(q == n, "reference advanced after protective brake")
            require(n[2] >= q[2] - EPS, "reference reversed")
            commanded = command_wheels(law, p, q[3:], n[3:], n[2] - q[2], h, yaw=yaw)
            require(
                close(wheels, commanded),
                "applied wheels disagree with selected feedback or brake",
            )
            z, speed = wheel_step(p, wheels, h)
            require(
                abs(wheels[1] - wheels[0]) / VEHICLE["track"] <= yaw + EPS,
                "steering cap exceeded",
            )
            tube = max(planar(before_pt, p), planar(end_pt, z)) + speed * h / 2
            body_guide = max(body_guide, tube)
            peak_timed_error = max(peak_timed_error, planar(z, n[3:]))
            body_ref = max(
                body_ref, max(planar(q[3:], p), planar(n[3:], z)) + speed * h / 2
            )
            ref_guide = max(ref_guide, planar(q[3:], before_pt), planar(n[3:], end_pt))
            if not braking:
                require(
                    max(tube, brake_bound(z, end_pt, h, BRAKE_MODEL)) <= COVER + EPS,
                    "accepted step lacked protected stop",
                )
            elif j == cutoff:
                candidate = alarm["proposed_ref"][i]
                candidate_pt = guide(path, candidate, splines[i])
                cand_w = command_wheels(
                    law, p, q[3:], candidate[3:], candidate[2] - q[2], h, yaw=yaw
                )
                require(
                    close(cand_w, alarm["proposed_wheels"][i]),
                    "rejected command not from selected law",
                )
                candidate_end, cand_v = wheel_step(p, cand_w, h)
                predicted = max(
                    max(planar(before_pt, p), planar(candidate_pt, candidate_end))
                    + cand_v * h / 2,
                    brake_bound(candidate_end, candidate_pt, h, BRAKE_MODEL),
                )
                current = brake_bound(p, before_pt, h, BRAKE_MODEL)
                require(
                    abs(current - alarm["current_bounds_m"][i]) < EPS
                    and abs(predicted - alarm["candidate_bounds_m"][i]) < EPS,
                    "incorrect current or prospective stop bound",
                )
            if braking:
                brake_tube = max(brake_tube or 0, tube)
            if clock(j + 1) == rejoin_time and robot == "A":
                require(
                    wheels == [0, 0]
                    and planar(end_pt, g["maneuver"][-1][-1]) < EPS
                    and planar(end_pt, z) <= COVER,
                    "release without stopped rejoin",
                )
                rejoin = {
                    "time_s": rejoin_time,
                    "point_error_mm": up_mm(planar(end_pt, z)),
                }
            if (
                n[0] == len(path) - 1
                and n[1] >= 1 - EPS
                and wheels == [0, 0]
                and planar(z, path[-1][-1]) <= 0.005
            ):
                goals.setdefault(robot, clock(j + 1))
            speeds.append(speed)
            after.append(z)
        if alarm and j == cutoff:
            alarm_center = state[0]
            require(
                max(alarm["current_bounds_m"])
                <= COVER
                < max(alarm["candidate_bounds_m"]),
                "brake wasn't a first prospective refusal",
            )
        clearance = min(
            clearance,
            min(planar(*state), planar(*after))
            - 2 * VEHICLE["radius"]
            - sum(speeds) * h / 2,
        )
        state, old = after, nxt

    require(
        all(close(z, p) and z[3:] == [0, 0] for z, p in zip(state, r["final"])),
        "wrong stopped pose",
    )
    require(
        r["rejoined"] == (rejoin is not None)
        and r["native_finished"] == (len(goals) == 2),
        "discrete and physical completion disagree",
    )
    require(
        clearance > EPS and body_guide <= COVER + EPS,
        "separation or tube containment lost",
    )
    result = {
        "law": law,
        "dt_s": dt,
        "h_s": h,
        "offset_m": offset,
        "yaw_rad_s": yaw,
        "admitted": True,
        "wheel_intervals": len(r["trace"]),
        "brake_trigger_s": clock(cutoff) if alarm else None,
        "final_rest_s": clock(len(r["trace"])) if alarm else max(goals.values()),
        "trace_end_s": clock(len(r["trace"])),
        "goals_s": goals,
        "stopped_rejoin": rejoin,
        "body_clearance_lower_mm": floor((clearance - EPS) * 1e6) / 1000,
        "body_guide_upper_mm": up_mm(body_guide),
        "body_spline_upper_mm": up_mm(body_ref),
        "peak_sampled_timed_spline_error_upper_mm": up_mm(peak_timed_error),
        "sampled_spline_guide_upper_mm": up_mm(ref_guide),
        "final_goal_errors_mm": [
            up_mm(planar(z, path[-1][-1])) for z, path in zip(state, paths)
        ],
    }
    if alarm:
        require(
            not goals
            and rejoin is None
            and r["trace"][-2]["wheels"] != [[0, 0], [0, 0]],
            "spurious rejoin, early arrival or trailing brake samples",
        )
        result.update(
            trigger_stop_upper_mm=up_mm(max(alarm["current_bounds_m"])),
            rejected_step_and_stop_upper_mm=up_mm(max(alarm["candidate_bounds_m"])),
            brake_body_guide_upper_mm=up_mm(brake_tube),
            final_A_to_frozen_guide_point_mm=up_mm(
                planar(state[0], guide(paths[0], old[0], splines[0]))
            ),
            A_trigger_to_rest_displacement_mm=up_mm(planar(alarm_center, state[0])),
            final_A_to_bypass_interval_um=distance_interval(
                r["final"][0], g["maneuver"]
            ),
        )
    return result


def verify(data):
    require(
        data["simulator"] == "3a345497fcec3e435fb3a0a84a4f02225c8d2054"
        and data["layout"] == "cross_reference",
        "wrong simulator or crossing",
    )
    g = data["geometry"]
    _, tokens, reservation, _ = read_geometry(g)
    require(
        g["tracking_allowance_m"] == COVER and g["body_radius_m"] == VEHICLE["radius"],
        "wrong protected radius",
    )
    results = []
    by_pair = {}
    for r in data["runs"]:
        key = (r["dt_s"], r["h_s"], r["offset_m"], r["yaw_rad_s"])
        pair = by_pair.setdefault(key, {})
        require(r["law"] not in pair, "duplicate feedback trial")
        pair[r["law"]] = r
        results.append(audit_run(r, g, data["splines"], tokens, reservation))
    expected = {
        (dt, h, offset, yaw)
        for (dt, h), offset, yaw in product(
            ((0.05, 0.01), (0.025, 0.005)), (0.010, 0.025), (1.90, 0.30, 0.15)
        )
    }
    require(set(by_pair) == expected, "missing matched configuration")
    for pair in by_pair.values():
        require(set(pair) == {"samson", "kanayama"}, "missing feedback law")
        a, b = pair.values()
        require(
            a["initial"] == b["initial"]
            and a["initial_ref"] == b["initial_ref"]
            and a["offer_s"] == b["offer_s"],
            "unmatched initial conditions",
        )
        cut = min(r["alarm"]["step"] if r["alarm"] else len(r["trace"]) for r in (a, b))
        require(
            all(a["trace"][j]["ref"] == b["trace"][j]["ref"] for j in range(cut)),
            "different reference streams before first stop",
        )
    return {"results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", nargs="?", type=Path, default=HERE / "feedback_braking.json.gz"
    )
    args = parser.parse_args()
    with gzip.open(args.archive) as source:
        result = verify(json.load(source))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
