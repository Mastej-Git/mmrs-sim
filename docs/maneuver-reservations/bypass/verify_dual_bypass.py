"""Independent finite replay of two stopped bypass requests. Python standard library."""

import argparse
import gzip
import json
from fractions import Fraction
from itertools import combinations, pairwise, product
from math import atan2, ceil, cos, floor, inf, sin
from pathlib import Path
from textwrap import wrap

from export_banker import encode_frame
from verify import (
    bounding_distance_tube,
    box_gap_squared,
    check_centre,
    curve,
    outward_boxes_m,
    require,
    separated,
    sweep_cells,
    trajectory_box,
    valid_orders,
)
from verify_tracking import TOL, angle, box_gap, on_path, planar, step_bounds

HERE = Path(__file__).resolve().parent
NAMES = ("A", "B")


def lower_mm(m):
    """Report a lower bound conservatively to three decimal places in mm."""
    return floor(m * 1_000_000) / 1000


def outward_cells(pieces, pitch, radius, depth, scale):
    """Determine the cover from exact boxes of the restricted subarcs."""
    radius = Fraction(ceil(radius * scale), scale)
    cells = set()
    for b in outward_boxes_m(pieces, depth, scale):
        axes = [
            range(
                ceil((b[j] - radius) / pitch) - 1,
                floor((b[j + 2] + radius) / pitch) + 1,
            )
            for j in (0, 1)
        ]
        for col, row in product(*axes):
            cell = (col * pitch, row * pitch, (col + 1) * pitch, (row + 1) * pitch)
            if box_gap_squared(b, cell) <= radius**2:
                cells.add((col, row))
    return cells


def safe_holders(covers):
    owners = {}
    for robot, tokens in covers.items():
        require(set(tokens).isdisjoint(owners), "nonexclusive covers")
        owners.update(dict.fromkeys(tokens, robot))
    return owners


def encode_orders(
    runs,
    namespace="DualBypassOrders",
    provenance="the two-bypass event logs by verify_dual_bypass.py",
):
    frames = {}
    refs = []
    for run in runs:
        for ev in run["events"]:
            if "state" in ev:
                frame = encode_frame(ev["state"])
                refs.append(frames.setdefault(frame, len(frames)))
    require(refs, "no Banker event snapshots")
    indices = "\n".join("  " + s for s in wrap(", ".join(map(str, refs)), width=95))
    return (
        f"""import PublicBankerOrders

/-! Generated from {provenance}.
Each index is one recorded event. Equal ownership, claim and order records
share one frame. The imported predicate checks the Banker release order. -/
namespace {namespace}
open PublicBankerOrders

def frames : List Frame := [
"""
        + ",\n".join(frames)
        + "\n]\n\ndef records : List Nat := [\n"
        + indices
        + "\n]\n\n"
        + f"theorem counts : frames.length = {len(frames)} ∧ records.length = {len(refs)} := by decide +kernel\n"
        + """theorem valid_orders : frames.all (fun f => decide f.ValidOrder) = true := by decide +kernel
theorem valid_indices : records.all (fun i => decide (i < frames.length)) = true := by decide +kernel

theorem every_event {i : Nat} (hi : i ∈ records) :
    ∃ f, frames[i]? = some f ∧ f.ValidOrder := by
  have within : i < frames.length := of_decide_eq_true ((List.all_eq_true.mp valid_indices) i hi)
  exact ⟨frames[i], List.getElem?_eq_getElem within,
    of_decide_eq_true ((List.all_eq_true.mp valid_orders) _ (List.getElem_mem within))⟩

"""
        + f"end {namespace}\n"
    )


def owned_indices(geometry, robot, state, installed):
    q, moving = state[robot]
    if not installed:
        return {q}
    first = geometry["first"][robot]
    n = len(geometry["maneuvers"][robot])
    if moving:
        return set(range(first, first + n))
    return {first + n + q - geometry["rejoin"][robot]}


def native_motion(geometry, trace, dt, starts, markings, radius):
    lo, hi = inf, inf
    names = tuple(geometry["nominal"])
    for r, pose in zip(names, trace[0][1], strict=True):
        a, b = geometry["nominal"][r][0][:2]
        require(
            abs(angle(pose[2] - atan2(b[1] - a[1], b[0] - a[0]))) < TOL,
            "wrong initial direction",
        )
    for (t, before), (tn, after) in pairwise(trace):
        require(abs(tn - t - dt) < TOL, "nonuniform native clock")
        if t in markings:
            state = markings[t]
        boxes = []
        for i, robot in enumerate(names):
            installed = t >= starts[robot]
            route = (geometry["revised"] if installed else geometry["nominal"])[robot]
            p, q = before[i], after[i]
            require(p[3] <= p[5] + TOL and q[3] <= q[5] + TOL, "overran native horizon")
            j, u = p[6], Fraction(p[7])
            k, v = q[6], Fraction(q[7])
            check_centre(p[:2], route, j, u)
            check_centre(q[:2], route, k, v)
            allowed = owned_indices(geometry, robot, state, installed)
            occupied = {
                idx for idx in range(j, k + 1) if (u if idx == j else 0) < (v if idx == k else 1)
            }
            if occupied:
                for idx in occupied - allowed:
                    # Native cumulative arc-length arithmetic can place a stopped
                    # pose a few ulps onto the adjacent piece. Bound that entire
                    # excess arc inside the tolerance ball of the owned endpoint.
                    near = idx - 1 in allowed or idx + 1 in allowed
                    require(near, "traversed an unowned curve piece")
                    endpoint = route[idx][0] if idx - 1 in allowed else route[idx][-1]
                    excess = trajectory_box(
                        route, (idx, u if idx == j else 0), (idx, v if idx == k else 1)
                    )
                    require(
                        max(
                            planar(endpoint, (x, y))
                            for x in (excess[0], excess[2])
                            for y in (excess[1], excess[3])
                        )
                        < TOL,
                        "unowned motion exceeds projection tolerance",
                    )
            else:
                at = {j, j - 1} if u == 0 else {j, j + 1} if u == 1 else {j}
                if at.isdisjoint(allowed):
                    adjacent = [
                        e
                        for idx in allowed
                        if abs(j - idx) == 1
                        for e in [route[idx][-1] if j > idx else route[idx][0]]
                    ]
                    require(
                        any(planar(p, e) < TOL and planar(q, e) < TOL for e in adjacent),
                        "parked outside owned stage",
                    )
            boxes.append(trajectory_box(route, (j, u), (k, v)))
        lo = min(
            lo,
            *(bounding_distance_tube(pair, radius, (t, tn)) for pair in combinations(boxes, 2)),
        )
        hi = min(hi, *(planar(a, b) - 2 * radius for a, b in combinations(after, 2)))
    require(lo <= hi and lo > 0, "could not certify native clearance")
    return lower_mm(lo)


def geometric_model(
    nominal, revised, maneuvers, rejoins, first, cell_lists, pitch, radius, depth, scale
):
    nominal = {r: list(map(curve, nominal[r])) for r in NAMES}
    revised = {r: list(map(curve, revised[r])) for r in NAMES}
    maneuvers = {r: list(map(curve, maneuvers[r])) for r in NAMES}
    cells = {}
    covers = {}
    for robot, other in [("A", "B"), ("B", "A")]:
        original, route, bypass = nominal[robot], revised[robot], maneuvers[robot]
        fi, re = first[robot], rejoins[robot]
        require(
            fi == re == 1 and len(original) == 3 and len(bypass) == 5,
            "unexpected stop or reconnect stage",
        )
        require(all(p[-1] == q[0] for p, q in pairwise(route)), "disconnected new route")
        require(
            route[:fi] == original[:fi] and route[fi : fi + len(bypass)] == bypass,
            "wrong prefix or bypass",
        )
        suffix = route[fi + len(bypass) :]
        require(
            suffix[0][-1] == original[re][-1]
            and suffix[1:] == original[re + 1 :]
            and suffix[0][0][1] == original[re][0][1]
            and original[re][0][0] <= suffix[0][0][0] <= original[re][-1][0],
            "reconnect must land on the nominal stage",
        )
        require(
            all(p[0][0] < p[-1][0] and all(a[0] <= b[0] for a, b in pairwise(p)) for p in route),
            "nonmonotone path invalidates reference inversion",
        )
        require(
            all(
                separated(p, q, (2 * radius) ** 2)
                for p in original + bypass
                for q in nominal[other]
            ),
            "a foreign nominal stage is physically affected",
        )
        computed = outward_cells(bypass, pitch, radius, depth, scale)
        require(
            len(cell_lists[robot]) == len(computed)
            and computed == set(map(tuple, cell_lists[robot])),
            "wrong conservative floor-cell cover",
        )
        sweep_cells(bypass, pitch, radius, computed)
        cells[robot] = computed
        covers[robot] = {f"zone:{x},{y}" for x, y in computed} | {f"guard:{robot}{re}"}
    return {
        "nominal": nominal,
        "revised": revised,
        "maneuvers": maneuvers,
        "first": first,
        "rejoin": rejoins,
        "covers": covers,
        "cells": cells,
    }


def event_history(geometry, events, order, native, physical):
    """Reconstruct stage ownership, wait dependencies and episode claims in event order."""
    q = dict.fromkeys(NAMES, 0)
    target = dict.fromkeys(NAMES)
    moving = dict.fromkeys(NAMES, False)
    markings = {}
    starts, finishes = {}, {}
    rejected = []
    offer = None
    admit_orders = {}
    shared = geometry["covers"]["A"] & geometry["covers"]["B"]
    for event in events:
        require("state" in event, "event lacks its state snapshot")
        t, kind, robot = event["t_s"], event["kind"], event["robot"]
        require(t in native and (not markings or max(markings) <= t), "event clock mismatch")
        if kind == "initial":
            require(not markings, "duplicate initial event")
        elif kind == "commit_episode":
            require(
                target[robot] is None
                and not moving[robot]
                and q[robot] + 1 < len(geometry["nominal"][robot]),
                "invalid opening of episode",
            )
            target[robot] = q[robot] + 1  # all nominal stages are private in these layouts
        elif kind == "offer":
            require(
                offer is None
                and not starts
                and order == event["order"]
                and event["native_poses"] == native[t]
                and all(p[4] == 0 for p in native[t]),
                "wrong initial offer state",
            )
            offer = t
        elif kind == "advance":
            require(
                not moving[robot] and target[robot] == q[robot] + 1,
                "invalid nominal advance",
            )
            q[robot] += 1
            target[robot] = None
        elif kind == "start_maneuver":
            require(
                robot not in starts
                and not moving[robot]
                and q[robot] < geometry["rejoin"][robot]
                and target[robot] == geometry["rejoin"][robot],
                "bad maneuver admission",
            )
            moving[robot] = True
            starts[robot] = t
        elif kind == "finish_maneuver":
            require(moving[robot] and robot not in finishes, "finish without start")
            q[robot] = geometry["rejoin"][robot]
            require(target[robot] == q[robot], "wrong private target at rejoin")
            moving[robot] = False
            target[robot] = None
            finishes[robot] = t
        elif kind == "denied":
            require(event["reason"] == "occupied_token", "unexpected source of contention")
            require(
                robot not in starts and shared and moving[order[0]] and robot == order[1],
                "false denial of clean bypass",
            )
            require(
                event["blocking"] == dict.fromkeys(shared, order[0]),
                "denial is not exactly the intersection of the two cell sets",
            )
            rejected.append(t)
        else:
            raise ValueError(f"unknown state transition {kind}")
        covers = {r: geometry["covers"][r] if moving[r] else {f"guard:{r}{q[r]}"} for r in NAMES}
        owners = safe_holders(covers)
        active = {r for r in NAMES if target[r] is not None}
        claims = {
            r: {
                f"guard:{r}{k}"
                for k in range((geometry["rejoin"][r] if moving[r] else q[r]) + 1, target[r] + 1)
            }
            for r in active
        }
        s = event["state"]
        orders = valid_orders(owners, claims)
        require(
            s["q"] == q
            and s["episode_targets"] == target
            and s["owners"] == owners
            and s["maneuver_active"] == moving
            and sorted(s["active"]) == sorted(active),
            "reservation marking mismatch",
        )
        require(
            s["claims"] == {r: sorted(claims.get(r, set())) for r in NAMES}
            and tuple(s["order"]) in orders,
            "incorrect remaining claim or Banker order",
        )
        if kind == "start_maneuver":
            admit_orders[robot] = orders
        if kind in ("start_maneuver", "finish_maneuver", "denied"):
            idx = NAMES.index(robot)
            p = native[t][idx]
            expected = (
                geometry["maneuvers"][robot][-1][-1]
                if kind == "finish_maneuver"
                else geometry["maneuvers"][robot][0][0]
            )
            require(
                p[4] == 0 and planar(p, expected) < TOL,
                "transfer away from stopped reference",
            )
            if physical:
                refs, wheel_poses = physical[t]
                require(
                    wheel_poses[idx][3:] == [0, 0]
                    and planar(wheel_poses[idx], refs[idx]) <= 0.05 + TOL,
                    "transfer before physical stop or outside tube",
                )
        markings[t] = {r: (q[r], moving[r]) for r in NAMES}
    require(
        q == {r: len(geometry["nominal"][r]) - 1 for r in NAMES}
        and not any(moving.values())
        and all(v is None for v in target.values()),
        "did not reach both final private stages",
    )
    require(
        list(starts) == order and set(finishes) == set(NAMES),
        "wrong offer order or missing rejoin",
    )
    require(offer == starts[order[0]], "offer and first grant clocks differ")
    if shared:
        require(
            len(rejected) == 1
            and rejected[0] == starts[order[0]]
            and starts[order[1]] == finishes[order[0]],
            "shared cell was not held until rejoin and retried on release",
        )
    else:
        require(
            not rejected and starts[order[0]] == starts[order[1]],
            "disjoint requests failed to overlap",
        )
    return markings, starts, finishes, rejected, admit_orders


VEHICLE = {
    "wheel_track_m": 0.233,
    "wheel_speed_limit_m_s": 0.306,
    "wheel_rate_limit_m_s2": 0.9,
}


def physical_motion(g, run, marks, starts, radius, allowance, offset):
    names = tuple(g["nominal"])
    dt, h = run["native_dt_s"], run["physical_dt_s"]
    trace = run["physical_trace"]
    native = dict(run["trace"])
    t0, refs0, samples0 = trace[0]
    require(
        t0 == run["offer_s"] and trace[-1][0] == run["trace"][-1][0],
        "truncated wheel trace",
    )
    for p, q in zip(samples0, refs0, strict=True):
        require(
            abs(p[0] - q[0] + offset * sin(q[2])) < TOL
            and abs(p[1] - q[1] - offset * cos(q[2])) < TOL
            and abs(angle(p[2] - q[2])) < TOL
            and p[3:] == [0, 0],
            "missing initial physical offset or wrong starting wheel state",
        )
    lo, worst = inf, 0
    charts = {}
    for family in ("nominal", "revised"):
        for r in names:
            path = [[[float(z) for z in xy] for xy in segment] for segment in g[family][r]]
            # The physical checker inverts the first strictly monotone coordinate.
            axis = next(
                (
                    i
                    for i in (0, 1)
                    if all(
                        seg[0][i] < seg[-1][i] and all(a[i] <= b[i] for a, b in pairwise(seg))
                        for seg in path
                    )
                ),
                None,
            )
            require(
                axis is not None,
                "path has no increasing coordinate for independent replay",
            )
            charts[family, r] = (path, axis, [segment[-1][axis] for segment in path])
    goals = {}
    for (t, refs, poses), (t1, nextrefs, nextposes) in pairwise(trace):
        require(abs(t1 - t - h) <= TOL, "nonuniform wheel clock")
        if t in marks:
            state = marks[t]
        boxes = []
        for i, robot in enumerate(names):
            installed = t >= starts[robot]
            chart = charts["revised" if installed else "nominal", robot]
            ref, end, p, q = refs[i], nextrefs[i], poses[i], nextposes[i]
            on_path(chart, ref)
            on_path(chart, end)
            if t in native:
                require(
                    planar(ref, native[t][i]) < TOL,
                    "guide and physical reference disagree",
                )
            if t1 in native:
                require(
                    planar(end, native[t1][i]) < TOL,
                    "guide and physical reference disagree",
                )
            allowed = owned_indices(g, robot, state, installed)
            axis = chart[1]
            require(
                chart[0][min(allowed)][0][axis] - TOL <= ref[axis] <= end[axis] + TOL
                and end[axis] <= chart[0][max(allowed)][-1][axis] + TOL,
                "wheel reference outside the reserved path",
            )
            box, speed = step_bounds(p, q, h, VEHICLE, 1.9)
            boxes.append(box)
            # At any instant the nearer temporal endpoint is at most h/2 away.
            # Its reference lies on the currently owned subarc. This bounds
            # distance to that subarc, including curved wheel motion.
            bound = max(planar(ref, p), planar(end, q)) + speed * h / 2 + TOL
            require(bound <= allowance, "wheel centre left certified tracking tube")
            worst = max(worst, bound)
            goal = g["nominal"][robot][-1][-1]
            parked = q[3:] == [0, 0] and planar(q, goal) <= 0.005
            if t < starts[robot]:
                require(p == q == samples0[i], "denied vehicle moved while waiting")
            if robot in goals:
                require(parked, "vehicle moved after parking at its goal")
            elif t1 >= run["completion_s"][robot] - dt + h - TOL and parked:
                goals[robot] = t1
        lo = min(
            lo,
            *(box_gap(a, b) - 2 * radius - 2 * TOL for a, b in combinations(boxes, 2)),
        )
    require(lo > 0, "could not certify intersample wheel clearance")
    require(
        goals == run["physical_goal_s"] and set(goals) == set(names),
        "wrong physical parking clocks",
    )
    return {
        "physical_clearance_lower_mm": lower_mm(lo),
        "tube_radius_upper_mm": ceil(worst * 1e6) / 1000,
        "parked_s": goals,
    }


def model(report, setting):
    cfg = report["settings"][setting]
    patches, certificates = cfg["patches"], cfg["certificates"]
    radius = Fraction(report["body_radius_m"]) + Fraction(report["tracking_allowance_m"])
    for r in NAMES:
        cert, patch = certificates[r], patches[r]
        require(
            cert["nominal"] == report["nominal"]
            and cert["maneuver"] == patch["pieces"]
            and cert["reconnect"] == patch["reconnect"]
            and cert["foreign_guard_stages"] == []
            and cert["static_resources"]
            == {f"{bot}{idx}": [] for bot in NAMES for idx in range(len(report["nominal"][bot]))},
            "incorrect nominal, patch or foreign guard certificate",
        )
        before = report["nominal"][r]
        require(
            patch["smooth"] == list(range(len(patch["path"]) - 1))
            and abs(patch["old_end"] - (patch["pieces"][-1][-1][0] - before[0][0][0])) < TOL,
            "inconsistent rejoin or smooth joints",
        )
        require(
            cert["rounding_scale"] == 10**6
            and cert["rounded_radius_units"] == ceil(radius * 10**6)
            and cert["grid_pitch_m"] == 0.5
            and cert["subdivision_depth"] == 5,
            "unexpected grid or enclosure metadata",
        )
    return geometric_model(
        report["nominal"],
        {r: patches[r]["path"] for r in NAMES},
        {r: patches[r]["pieces"] for r in NAMES},
        {r: patches[r]["reconnect"] for r in NAMES},
        {r: patches[r]["first"] for r in NAMES},
        {r: certificates[r]["zone_cells"] for r in NAMES},
        Fraction(1, 2),
        radius,
        5,
        10**6,
    )


def audit_run(report, g, run):
    dt, h, order, trace = (
        run["native_dt_s"],
        run["physical_dt_s"],
        run["order"],
        run["trace"],
    )
    require(
        trace[0][0] == 0 and run["native_collisions"] == 0,
        "wrong initial clock or native collision",
    )
    native = dict(trace)
    physical = {t: (refs, poses) for t, refs, poses in run["physical_trace"]}
    marks, starts, finishes, _, orders = event_history(g, run["events"], order, native, physical)
    events = run["events"]
    offer = run["offer_s"]
    require(offer == starts[order[0]], "wrong common offer clock")
    for i, r in enumerate(NAMES):
        a = next(e["attempt"] for e in events if e["kind"] == "start_maneuver" and e["robot"] == r)
        require(
            a == run["attempts"][r] == round((starts[r] - offer) / dt) + 1,
            "retry count disagrees with permission clock",
        )
        require(orders[r], "no valid Banker order after admission")
        finish = next(
            t
            for t, poses in trace
            if planar(poses[i], g["nominal"][r][-1][-1]) < TOL and poses[i][4] == 0
        )
        require(finish == run["completion_s"][r], "wrong native completion clock")
        require(
            all(
                p[i][:2] == native[offer][i][:2] and p[i][4] == 0
                for t, p in trace
                if offer <= t <= starts[r]
            ),
            "denied guide moved while waiting",
        )
    out = {
        "setting": run["setting"],
        "order": "".join(order),
        "native_dt_s": dt,
        "physical_dt_s": h,
        "offer_s": offer,
        "grant_s": starts,
        "release_s": finishes,
        "completion_s": run["completion_s"],
    }
    radius = report["body_radius_m"]
    out["native_clearance_lower_mm"] = native_motion(g, trace, dt, starts, marks, radius)
    if h is None:
        require(not physical and run["physical_goal_s"] == {}, "unexpected wheel trace")
    else:
        out.update(
            physical_motion(
                g,
                run,
                marks,
                starts,
                radius,
                report["tracking_allowance_m"],
                report["initial_live_lateral_offset_m"],
            )
        )
    return out


def simultaneous_witness(ab, ba, radius):
    # Compare each vehicle's first-served trajectory at the same timestamps.
    # This is a geometric counterfactual, independent of the contact monitor.
    if ab["physical_dt_s"] is not None:
        a = {t: p[0] for t, _, p in ab["physical_trace"]}
        b = {t: p[1] for t, _, p in ba["physical_trace"]}
    else:
        a = {t: p[0] for t, p in ab["trace"]}
        b = {t: p[1] for t, p in ba["trace"]}
    end = min(
        next(e["t_s"] for e in run["events"] if e["kind"] == "finish_maneuver") for run in (ab, ba)
    )
    distance, t = min(
        (planar(a[t], b[t]), t) for t in a.keys() & b.keys() if ab["offer_s"] <= t <= end
    )
    penetration = lower_mm(2 * radius - distance - 2 * TOL)
    require(penetration > 0, "shared starting trajectories have no physical overlap witness")
    return {
        "native_dt_s": ab["native_dt_s"],
        "physical_dt_s": ab["physical_dt_s"],
        "t_s": t,
        "disc_penetration_lower_mm": penetration,
    }


def audit(report):
    require(
        report["names"] == list(NAMES)
        and report["body_radius_m"] == 0.17
        and report["tracking_allowance_m"] == 0.05
        and report["initial_live_lateral_offset_m"] == 0.025,
        "unexpected experiment dimensions",
    )
    require(set(report["settings"]) == {"shared", "disjoint"}, "wrong geometry comparisons")
    models = {k: model(report, k) for k in report["settings"]}
    shared, disjoint = models["shared"], models["disjoint"]
    common = shared["cells"]["A"] & shared["cells"]["B"]
    require(
        len(common) == 8 and not (disjoint["cells"]["A"] & disjoint["cells"]["B"]),
        "wrong overlap control",
    )
    overlap = shared["maneuvers"]["A"][2]
    require(
        overlap == shared["maneuvers"]["B"][2]
        and all(p[1] == overlap[0][1] for p in overlap)
        and overlap[-1][0] - overlap[0][0] == Fraction(1, 2),
        "missing common half-metre centreline",
    )
    require(
        shared["revised"]["A"] == disjoint["revised"]["A"],
        "A also changed in control geometry",
    )
    runs = report["runs"]
    by_key = {
        (r["setting"], "".join(r["order"]), r["native_dt_s"], r["physical_dt_s"]): r for r in runs
    }
    clocks = [(dt, h) for dt in (0.05, 0.025) for h in (None, dt / 5)]
    require(
        len(runs) == 16
        and set(by_key)
        == {(s, o, dt, h) for s in models for o in ("AB", "BA") for dt, h in clocks},
        "incomplete comparison matrix",
    )
    collisions = []
    for dt, h in clocks:
        peers = [by_key[s, o, dt, h] for s in models for o in ("AB", "BA")]
        anchor = peers[0]
        for r in peers[1:]:
            require(
                r["offer_s"] == anchor["offer_s"]
                and [s for s in r["trace"] if s[0] <= r["offer_s"]]
                == [s for s in anchor["trace"] if s[0] <= r["offer_s"]]
                and r["physical_trace"][:1] == anchor["physical_trace"][:1],
                "comparison changed the initial condition",
            )
        ab, ba = (by_key["disjoint", o, dt, h] for o in ("AB", "BA"))
        require(
            all(
                ab[key] == ba[key]
                for key in (
                    "trace",
                    "physical_trace",
                    "completion_s",
                    "physical_goal_s",
                )
            ),
            "request order changed the disjoint path or timing",
        )
        ab, ba = (by_key["shared", o, dt, h] for o in ("AB", "BA"))
        collisions.append(simultaneous_witness(ab, ba, report["body_radius_m"]))
    return {
        "common_cells": sorted(common),
        "shared_straight_length_m": 0.5,
        "simultaneous_first_served_counterfactual": collisions,
        "runs": [audit_run(report, models[r["setting"]], r) for r in runs],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=HERE / "dual_bypass.json.gz")
    parser.add_argument("--lean", type=Path, help="write the finite Banker certificate")
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as f:
        report = json.load(f)
    summary = audit(report)
    if args.lean:
        args.lean.write_text(encode_orders(report["runs"]))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
