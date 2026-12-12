"""Independently replay wheel-limited unicycle runs against the saved native paths.

The native-path and physical-plant implementations are not imported. Timestamps
index both the physical clock and the native reference/permission clock.
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
from itertools import pairwise
from math import atan2, ceil, cos, floor, hypot, inf, pi, sin, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOL = 1e-8


def require(truth, msg):
    if not truth:
        raise ValueError(msg)


def angle(a):
    return atan2(sin(a), cos(a))


def planar(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def control_eval(c, t):
    p = list(c)
    while len(p) > 1:
        p = [tuple(a + t * (b - a) for a, b in zip(u, v)) for u, v in pairwise(p)]
    return p[0]


def on_path(geometry, p):
    # These chains are strictly monotone in x for A, in y for B. Invert that
    # coordinate of each linear/quadratic Bézier piece and check the other.
    route, axis, ends = geometry
    x = p[axis]
    c = route[min(bisect.bisect_left(ends, x), len(route) - 1)]
    require(c[0][axis] - TOL <= x <= c[-1][axis] + TOL, "reference outside path")
    dy = x - c[0][axis]
    if len(c) == 2:
        t = dy / (c[-1][axis] - c[0][axis])
    else:
        a, b = c[0][axis] - 2 * c[1][axis] + c[2][axis], 2 * (c[1][axis] - c[0][axis])
        disc = b * b + 4 * a * dy
        require(disc >= -TOL, "curve inverse undefined")
        t = 2 * dy / (b + sqrt(max(0.0, disc)))
    require(
        -TOL <= t <= 1 + TOL and planar(control_eval(c, t), p) < TOL,
        "reference centre off native curve",
    )
    derivative = [(v[0] - u[0], v[1] - u[1]) for u, v in pairwise(c)]
    dx, dy = control_eval(derivative, t)
    require(abs(angle(p[2] - atan2(dy, dx))) < TOL, "wrong reference tangent")


def audit_reference(record, native):
    refs = dict(record["reference"])
    trace = native["trace"]
    times = [t for t, _ in trace]
    geometry = [(p, i, [seg[-1][i] for seg in p]) for i, p in enumerate(native["paths"])]
    previous = None
    for t, poses in refs.items():
        if previous is not None:
            require(abs(t - previous - record["dt_s"]) < TOL, "bad reference period")
        previous = t
        k = bisect.bisect_left(times, t)
        t1, r1 = trace[k]
        t0, r0 = trace[max(0, k - 1)]
        weight = (t - t0) / (t1 - t0) if t1 != t0 else 1.0
        for i, p in enumerate(poses):
            on_path(geometry[i], p)
            delta = r0[i][3] + weight * (r1[i][3] - r0[i][3]) - p[3]
            require(abs(delta) < TOL, "invalid reference progress")
            if t == t1:
                require(planar(p, r1[i]) < TOL, "reference/native position mismatch")
    offer = next(e for e in native["events"] if e["kind"] == "offer")
    require(
        next(iter(refs)) == offer["t_s"] and refs and previous == times[-1], "incomplete reference"
    )
    return refs


def step_bounds(before, after, dt, data, cap):
    x, y, a, left0, right0 = before
    x1, y1, a1, left, right = after
    v = (left + right) / 2
    w = (right - left) / data["wheel_track_m"]
    require(
        abs(left) <= data["wheel_speed_limit_m_s"] + TOL
        and abs(right) <= data["wheel_speed_limit_m_s"] + TOL
        and abs(w) <= cap + TOL,
        "wheel or yaw limit exceeded",
    )
    require(
        max(abs(left - left0), abs(right - right0)) <= dt * data["wheel_rate_limit_m_s2"] + TOL,
        "wheel slew exceeded",
    )
    # Integrate the ODE for the held twist. Midpoint translation uses the
    # cardinal sine, with a quadratic expansion for tiny angles.
    h = a + w * dt / 2
    turn = w * dt / 2
    length = dt * v * (sin(turn) / turn if abs(turn) > 1e-5 else 1.0 - turn * turn / 6)
    require(
        hypot(x1 - x - length * cos(h), y1 - y - length * sin(h)) < TOL
        and abs(angle(a1 - a - w * dt)) < TOL,
        "inconsistent differential-drive pose",
    )
    # Along a short circular arc a coordinate attains its extrema only at a
    # tangent perpendicular to that axis. Where sign can change, the entire
    # coordinate fluctuation is bounded by the step's travelled length.
    b = [min(x, x1), min(y, y1), max(x, x1), max(y, y1)]
    lo, hi = sorted((a, a + w * dt))
    for i, angle_zero in enumerate((pi / 2, 0.0)):
        if lo < angle_zero + (floor((lo - angle_zero) / pi) + 1) * pi < hi:
            b[i] -= abs(v) * dt / 2
            b[i + 2] += abs(v) * dt / 2
    return b, abs(v)


def box_gap(a, b):
    return hypot(max(0.0, b[0] - a[2], a[0] - b[2]), max(0.0, b[1] - a[3], a[1] - b[3]))


def brake_bound(pose, anchor, dt, vehicle):
    """Closed-form emergency trajectory for the simulator's held wheel twists.

    Shared wheel slew scales both initial wheel speeds by the same factor.
    Braking therefore follows a single circular arc (or line) parameterised
    by the sum of those scales. Evaluate poses from the initial state directly.
    """
    x, y, start, l, r = pose
    velocity = (l + r) / 2
    omega = (r - l) / vehicle["wheel_track_m"]
    peak = max(abs(l), abs(r))
    previous = planar(pose, anchor)
    bound = previous
    if peak == 0:
        return bound
    elapsed = 0.0
    change = vehicle["wheel_rate_limit_m_s2"] * dt / peak
    for k in range(1, ceil(1 / change) + 1):
        factor = max(0.0, 1 - k * change)
        elapsed += dt * factor
        turn = omega * elapsed / 2
        length = (
            elapsed * velocity * (sin(turn) / turn if abs(turn) > 1e-5 else 1.0 - turn * turn / 6)
        )
        center = (x + length * cos(start + turn), y + length * sin(start + turn))
        error = planar(center, anchor)
        bound = max(bound, max(previous, error) + dt * abs(velocity) * factor / 2)
        previous = error
    return bound


def verify_prediction(e, r, refs, twin, data):
    dt = r["dt_s"]
    now = e["t_s"]
    ta = e["ref_t_s"]
    start = refs[ta]
    end = refs[round(ta + dt, 9)]
    require(twin[now] == e["pose"], "forecast lacks matched physical start")
    candidate = twin[round(now + dt, 9)]
    current = []
    future = []
    for i, bot in enumerate(candidate):
        v = abs((bot[3] + bot[4]) / 2)
        actual = e["pose"][i]
        current.append(brake_bound(actual, start[i], dt, data))
        step = max(planar(actual, start[i]), planar(bot, end[i])) + v * dt / 2
        future.append(max(step, brake_bound(bot, end[i], dt, data)))
    require(
        all(abs(a - b) < TOL for a, b in zip(current, e["current_brake_bounds_m"]))
        and all(abs(a - b) < TOL for a, b in zip(future, e["next_step_and_brake_bounds_m"]))
        and max(current) <= data["tracking_allowance_m"] < max(future),
        "wrong prospective brake classification",
    )
    return current


def audit_trace(r, refs, data, native, twin):
    trace = r["trace"]
    t0, initial, c0 = trace[0]
    tlast, final, cend = trace[-1]
    stop = next((e for e in r["guards"] if e["decision"] == "brake"), None)
    tstop = inf if stop is None else stop["t_s"]
    rlast = next(reversed(refs))
    last_ref = refs[rlast]

    def ref(clock):
        return last_ref if clock > rlast else refs[clock]

    require(
        t0 == c0 == next(iter(refs)) and tlast == r["stopped_at_s"] and cend == r["last_ref_clock"],
        "clocks inconsistent",
    )
    expected_offset = r["initial_offset_m"]
    require(
        abs(planar(initial[0], refs[c0][0]) - expected_offset) < TOL
        and planar(initial[1], refs[c0][1]) < TOL
        and initial[0][3:] == [0, 0],
        "incorrect stopped plant setup",
    )
    real_at = {t: (p, c) for t, p, c in trace}
    emergency_bounds = None
    for e in r["guards"]:
        poses, clock = real_at[e["t_s"]]
        refposes = ref(clock)
        err = [planar(a, b) for a, b in zip(poses, refposes)]
        within = max(err) <= data["tracking_allowance_m"]
        require(
            e["pose"] == poses
            and e["ref_t_s"] == clock
            and all(planar(a, b) < TOL for a, b in zip(refposes, e["reference"]))
            and all(abs(x - y) < TOL for x, y in zip(err, e["error_m"]))
            and within == e.get("within", within),
            "invalid guard state",
        )
        if e["guard"] == "predictive_stop":
            require(
                r["braking_preview"] and within and e["decision"] == "brake",
                "invalid prospective stop",
            )
            emergency_bounds = verify_prediction(e, r, refs, twin, data)
        else:
            require(
                e["decision"] == ("brake" if r["physical_monitor"] and not within else "continue"),
                "wrong guard decision",
            )
        if e["guard"] == "reconnect" and r["physical_monitor"]:
            require(
                poses[0][3:] == [0.0, 0.0] and within,
                "released reconnect before physical standstill",
            )
    require(
        r["status"] == ("guarded_stop" if stop else "completed_reference")
        and all(p[3:] == [0.0, 0.0] for p in final),
        "incorrect terminal state",
    )
    goal_err = [planar(a, b) for a, b in zip(final, last_ref)]
    require(
        all(abs(a - b) < TOL for a, b in zip(goal_err, r["goal_errors_m"]))
        and r["at_goal_5mm"] == [e <= data["goal_tolerance_m"] for e in goal_err],
        "goal classification",
    )
    if stop is not None and stop["t_s"] == t0:
        offer = next(e for e in native["events"] if e["kind"] == "offer")["native_poses"][1]
        distance = planar(final[1], initial[1])
        room = offer[5] - offer[3]
        require(
            distance <= room + TOL and abs(distance - r["entry_brake_B_distance_m"]) < TOL,
            "B entry braking range",
        )
    gap = inf
    prgap = inf
    max_error = [planar(a, b) for a, b in zip(initial, refs[c0])]
    tube = max_error.copy()
    cap = r["yaw_cap_rad_s"]
    radius = data["radius_m"]
    for (t, p, c), (tn, q, cn) in pairwise(trace):
        dt = tn - t
        require(
            abs(dt - r["dt_s"]) < TOL and (abs(cn - c - dt) < TOL or cn == c),
            "nonuniform interval or unexpected reference clock",
        )
        if t >= tstop:
            require(cn == c, "new permission after refusal")
        boxes = []
        speeds = []
        for i in range(2):
            b, v = step_bounds(p[i], q[i], dt, data, cap)
            boxes.append(b)
            speeds.append(v)
            if t < tstop:
                before = planar(p[i], ref(c)[i])
                after = planar(q[i], ref(cn)[i])
                max_error[i] = max(max_error[i], after)
                tube[i] = max(tube[i], max(before, after) + v * dt / 2)
        gap = min(gap, box_gap(*boxes) - 2 * radius - 2 * TOL)
        prgap = min(prgap, min(planar(*p), planar(*q)) - 2 * radius - sum(speeds) * dt / 2)
    if emergency_bounds is not None:
        tube = [max(a, b) for a, b in zip(tube, emergency_bounds)]
    require(
        gap > 0
        and abs(prgap - r["clearance_lower_m"]) < TOL
        and all(abs(a - b) < TOL for a, b in zip(max_error, r["phase_error_max_m"]))
        and all(abs(a - b) < TOL for a, b in zip(tube, r["tube_distance_upper_m"])),
        "incorrect motion/error bound",
    )
    return len(trace) - 1, gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=HERE / "trials.json.gz")
    parser.add_argument("--tracking", type=Path, default=HERE / "tracking.json.gz")
    args = parser.parse_args()
    with gzip.open(args.native, "rt") as f:
        native = json.load(f)
    with gzip.open(args.tracking, "rt") as f:
        data = json.load(f)
    nr = {(r["policy"], r["dt_s"]): r for r in native["runs"]}

    def key(r):
        return (r["policy"], r["native_dt_s"], r["dt_s"])

    references = {key(r): audit_reference(r, nr[key(r)[:2]]) for r in data["references"]}
    count = 0
    least = inf
    fixed_count = 0
    fixed_least = inf
    params = [
        (r["initial_offset_m"], r["yaw_cap_rad_s"], r["physical_monitor"], r["braking_preview"])
        for r in data["runs"]
    ]
    require(
        len(set(params)) == 10 and len(references) == 12 and len(data["runs"]) == 120,
        "unexpected trial set",
    )
    twins = {
        key(r): {t: robots for t, robots, c in r["trace"]}
        for r in data["runs"]
        if r["yaw_cap_rad_s"] == 0.30
        and r["initial_offset_m"] == 0.025
        and not r["physical_monitor"]
    }
    for r in data["runs"]:
        intervals, gap = audit_trace(r, references[key(r)], data, nr[key(r)[:2]], twins[key(r)])
        count += intervals
        least = min(least, gap)
        if r["policy"] == "fixed":
            fixed_count += intervals
            fixed_least = min(fixed_least, gap)
    print(
        json.dumps(
            {
                "trials": len(data["runs"]),
                "fleet_intervals": count,
                "body_clearance_lower_m": floor(least * 10000) / 10000,
                "fixed_fleet_intervals": fixed_count,
                "fixed_body_clearance_lower_m": floor(fixed_least * 10000) / 10000,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
