"""Replay the three-request experiment independently using the saved curves, events and wheel poses."""

import argparse
import gzip
import json
from fractions import Fraction
from itertools import combinations, pairwise
from math import ceil, dist
from pathlib import Path

from verify import (
    box_gap_squared,
    curve,
    outward_boxes_m,
    require,
    separated,
    sweep_cells,
    valid_orders,
)
from verify_dual_bypass import (
    encode_orders,
    native_motion,
    outward_cells,
    physical_motion,
    safe_holders,
)
from verify_tracking import TOL, planar

HERE = Path(__file__).resolve().parent
NAMES = ("A", "B", "C")


def geometry(report, cfg):
    """Reconstruct reservations from geometry before inspecting any allocation snapshots."""
    nominal = {r: [curve(s) for s in report["nominal"][r]] for r in NAMES}
    patches, certificates = cfg["patches"], cfg["certificates"]
    radius = Fraction(report["body_radius_m"]) + Fraction(report["tracking_allowance_m"])
    scale, depth, pitch = 10**6, 5, Fraction(1, 2)
    rounded = Fraction(ceil(radius * scale), scale)
    revised, bypasses, first, rejoin = {}, {}, {}, {}
    guards, cells, covers = {}, {}, {}
    for a, b in combinations(NAMES, 2):
        require(
            all(separated(p, q, (2 * radius) ** 2) for p in nominal[a] for q in nominal[b]),
            "nominal routes must have independent private stages",
        )
    stage_boxes = {
        (r, i): outward_boxes_m([p], depth, scale) for r in NAMES for i, p in enumerate(nominal[r])
    }
    for robot in NAMES:
        p, cert = patches[robot], certificates[robot]
        revised[robot] = route = [curve(s) for s in p["path"]]
        bypasses[robot] = bypass = [curve(s) for s in p["pieces"]]
        first[robot], rejoin[robot] = i, j = p["first"], p["reconnect"]
        original = nominal[robot]
        require(i == j == 1 and len(original) == 3, "unexpected nominal stages")
        require(
            cert["nominal"] == report["nominal"]
            and cert["maneuver"] == p["pieces"]
            and cert["reconnect"] == j
            and cert["rounding_scale"] == scale
            and cert["subdivision_depth"] == depth
            and cert["grid_pitch_m"] == pitch
            and cert["rounded_radius_units"] == ceil(radius * scale),
            "wrong geometry certificate",
        )
        require(
            route[:i] == original[:i]
            and route[i : i + len(bypass)] == bypass
            and all(x[-1] == y[0] for x, y in pairwise(route)),
            "discontinuous route replacement",
        )
        suffix = route[i + len(bypass) :]
        land = suffix[0][0]
        u, v = original[j]
        dx, dy = v[0] - u[0], v[1] - u[1]
        require(
            (land[0] - u[0]) * dy == (land[1] - u[1]) * dx
            and all(min(x, y) <= z <= max(x, y) for x, y, z in zip(u, v, land))
            and suffix[0][-1] == v
            and suffix[1:] == original[j + 1 :]
            and abs(p["old_end"] - dist(original[0][0], land)) < TOL,
            "wrong reconnect or suffix",
        )
        require(
            cert["static_resources"] == {f"{r}{k}": [] for r, k in stage_boxes},
            "unexpected nominal conflict resources",
        )
        boxes = outward_boxes_m(bypass, depth, scale)
        guards[robot] = {
            f"{r}{k}"
            for (r, k), ss in stage_boxes.items()
            if r != robot
            and any(box_gap_squared(x, y) <= (2 * rounded) ** 2 for x in boxes for y in ss)
        }
        require(
            sorted(guards[robot]) == sorted(cert["foreign_guard_stages"]),
            "wrong foreign guards",
        )
        cells[robot] = outward_cells(bypass, pitch, radius, depth, scale)
        require(
            len(cells[robot]) == len(cert["zone_cells"])
            and cells[robot] == set(map(tuple, cert["zone_cells"])),
            "wrong floor-cell cover",
        )
        sweep_cells(bypass, pitch, radius, cells[robot])
        covers[robot] = (
            {f"zone:{x},{y}" for x, y in cells[robot]}
            | {f"guard:{s}" for s in guards[robot]}
            | {f"guard:{robot}{j}"}
        )
    common = set.intersection(*cells.values())
    require(common, "no floor cell is shared by all three")
    require(
        guards == {"A": set(), "B": set(), "C": {"B1"}},
        "unexpected nominal stage interference",
    )
    return {
        "nominal": nominal,
        "revised": revised,
        "maneuvers": bypasses,
        "first": first,
        "rejoin": rejoin,
        "guards": guards,
        "cells": cells,
        "covers": covers,
    }


def allocation(g, q, targets, moving):
    covers = {r: g["covers"][r] if moving[r] else {f"guard:{r}{q[r]}"} for r in NAMES}
    owners = safe_holders(covers)
    claims = {
        r: {f"guard:{r}{k}" for k in range((g["rejoin"][r] if moving[r] else q[r]) + 1, p + 1)}
        for r, p in targets.items()
        if p is not None
    }
    return owners, claims, valid_orders(owners, claims)


def check_stopped(g, native, physical, t, robot, at_end):
    i = NAMES.index(robot)
    path = g["maneuvers"][robot]
    endpoint = path[-1][-1] if at_end else path[0][0]
    p = native[t][i]
    require(
        p[4] == 0 and planar(p, endpoint) < TOL,
        "permission transfer away from stopped reference",
    )
    if physical:
        refs, poses = physical[t]
        require(
            poses[i][3:] == [0, 0] and planar(poses[i], refs[i]) <= 0.05 + TOL,
            "transfer before measured standstill or outside tracking allowance",
        )


def eligible(g, q, target, moving, pending, owners):
    """Compute each pending request's eligibility against the same pre-grant marking."""
    admissible = set()
    for r in pending:
        if moving[r] or target[r] != g["rejoin"][r]:
            continue
        if any(owners.get(token) not in (None, r) for token in g["covers"][r]):
            continue
        if allocation(g, q, target, dict(moving, **{r: True}))[2]:
            admissible.add(r)
    return admissible


def replay_events(g, run):
    native = dict(run["trace"])
    physical = {t: (refs, poses) for t, refs, poses in run["physical_trace"]}
    q = dict.fromkeys(NAMES, 0)
    target = dict.fromkeys(NAMES)
    moving = dict.fromkeys(NAMES, False)
    offers, starts, ends, marks, choices = {}, {}, {}, {}, {}
    pending = set()
    refusals = []
    owners, _, _ = allocation(g, q, target, moving)
    last_event_t = None
    for event in run["events"]:
        t, kind, r = event["t_s"], event["kind"], event["robot"]
        require(t in native and (not marks or max(marks) <= t), "event clock mismatch")
        if last_event_t is not None and t > last_event_t:
            require(
                not eligible(g, q, target, moving, pending, owners),
                "an eligible pending request missed the release tick",
            )
        last_event_t = t
        if kind == "initial":
            require(t == 0 and not marks, "unexpected initial event")
        elif kind == "commit_episode":
            require(
                target[r] is None and not moving[r] and q[r] + 1 < len(g["nominal"][r]),
                "invalid private episode",
            )
            target[r] = q[r] + 1
        elif kind == "offer":
            require(r not in offers and r not in starts, "duplicate offer")
            check_stopped(g, native, physical, t, r, False)
            pending.add(r)
            offers[r] = t
        elif kind == "denied":
            require(
                r in pending and event["reason"] == "occupied_token",
                "spurious request denial",
            )
            blocking = {
                tok: owners[tok] for tok in g["covers"][r] if owners.get(tok) not in (None, r)
            }
            require(
                blocking and blocking == event["blocking"],
                "wrong blocking tokens or owners",
            )
            check_stopped(g, native, physical, t, r, False)
            refusals.append((t, r, blocking))
        elif kind == "start_maneuver":
            allowed = eligible(g, q, target, moving, pending, owners)
            require(r in allowed, "ineligible grant")
            sign = 1 if run["policy"] == "fifo" else -1
            require(
                r == min(allowed, key=lambda x: (sign * offers[x], x)),
                "queue order violated",
            )
            choices[r] = sorted(allowed)
            check_stopped(g, native, physical, t, r, False)
            pending.remove(r)
            starts[r] = t
            moving[r] = True
        elif kind == "finish_maneuver":
            require(
                r in starts and r not in ends and moving[r] and target[r] == g["rejoin"][r],
                "unexpected release",
            )
            check_stopped(g, native, physical, t, r, True)
            q[r] = g["rejoin"][r]
            moving[r] = False
            target[r] = None
            ends[r] = t
        elif kind == "advance":
            require(not moving[r] and target[r] == q[r] + 1, "invalid nominal advance")
            q[r] += 1
            target[r] = None
        else:
            raise ValueError(f"unknown event {kind}")
        owners, claims, orders = allocation(g, q, target, moving)
        state = event["state"]
        require(
            state["owners"] == owners
            and state["q"] == q
            and state["maneuver_active"] == moving
            and state["episode_targets"] == target
            and sorted(state["active"]) == sorted(claims),
            "wrong reservation marking",
        )
        require(
            state["claims"] == {r: sorted(claims.get(r, set())) for r in NAMES}
            and tuple(state["order"]) in orders,
            "incorrect Banker witness or claim",
        )
        marks[t] = {r: (q[r], moving[r]) for r in NAMES}
    require(
        set(starts) == set(ends) == set(offers) == set(NAMES)
        and not pending
        and all(
            q[r] == len(g["nominal"][r]) - 1 and target[r] is None and not moving[r] for r in NAMES
        ),
        "lost request, incomplete maneuver or unsettled allocation",
    )
    require(
        offers == run["offer_s"] and offers["A"] == offers["B"] == starts["A"] < offers["C"],
        "incorrect first-offer clocks",
    )
    require(
        any(
            r == "B"
            and t == offers["B"]
            and any(tok.startswith("zone:") and owner == "A" for tok, owner in blocked.items())
            for t, r, blocked in refusals
        ),
        "B did not wait for A's cells",
    )
    if run["arrival"] == "during":
        require(offers["B"] < offers["C"] < ends["A"], "C did not arrive during B's wait")
        require(
            any(
                r == "C"
                and t == offers["C"]
                and any(tok.startswith("zone:") and owner == "A" for tok, owner in blocked.items())
                for t, r, blocked in refusals
            ),
            "C did not wait for A's cells",
        )
        first, second = ("B", "C") if run["policy"] == "fifo" else ("C", "B")
        require(
            choices[first] == ["B", "C"]
            and starts[first] == ends["A"]
            and starts[second] >= ends[first],
            "release did not present a genuine choice between waiting requests",
        )
    else:
        require(
            starts["B"] == ends["A"]
            and starts["B"] < offers["C"] < ends["B"]
            and starts["C"] >= ends["B"],
            "late control did not place C after B's admission",
        )
        require(
            any(
                r == "C" and t == offers["C"] and all(owner == "B" for owner in blocked.values())
                for t, r, blocked in refusals
            ),
            "late request did not wait for B",
        )
    if starts["B"] < starts["C"]:
        # Settle the precise cause of delay after B relinquishes the eight shared cells.
        between = [e for e in run["events"] if ends["B"] <= e["t_s"] < starts["C"]]
        for event in between:
            owners = event["state"]["owners"]
            require(
                {tok: owners[tok] for tok in g["covers"]["C"] if owners.get(tok) not in (None, "C")}
                == {"guard:B1": "B"},
                "B's retained guard did not solely block C after reconnection",
            )
        require(
            between
            and any(
                e["kind"] == "advance" and e["robot"] == "B" and e["t_s"] == starts["C"]
                for e in run["events"]
            ),
            "C did not acquire on release of the B1 guard",
        )
    else:
        require(starts["B"] == ends["C"], "B did not acquire on release of C's cells")
    return marks, offers, starts, ends, choices


def audit_run(report, g, run):
    native = dict(run["trace"])
    require(
        run["trace"][0][0] == 0 and run["native_collisions"] == 0,
        "collision or wrong initial clock",
    )
    marks, offers, starts, ends, choices = replay_events(g, run)
    dt, h = run["native_dt_s"], run["physical_dt_s"]
    for i, r in enumerate(NAMES):
        (admission,) = (
            e for e in run["events"] if e["kind"] == "start_maneuver" and e["robot"] == r
        )
        require(
            run["attempts"][r] == admission["attempt"] == 1 + round((starts[r] - offers[r]) / dt),
            "request was dropped or retry count differs from elapsed ticks",
        )
        require(
            all(
                p[i][:2] == native[offers[r]][i][:2] and p[i][4] == 0
                for t, p in run["trace"]
                if offers[r] <= t <= starts[r]
            ),
            "waiting guide moved",
        )
        parked = next(
            (
                t
                for t, poses in run["trace"]
                if planar(poses[i], g["nominal"][r][-1][-1]) < TOL and poses[i][4] == 0
            ),
            None,
        )
        require(
            parked is not None and run["completion_s"][r] == parked,
            "wrong native goal time",
        )
    native_gap = native_motion(g, run["trace"], dt, starts, marks, report["body_radius_m"])
    result = {
        "arrival": run["arrival"],
        "policy": run["policy"],
        "native_dt_s": dt,
        "physical_dt_s": h,
        "offers_s": offers,
        "grants_s": starts,
        "releases_s": ends,
        "admissible_at_grant": choices,
        "B_wait_s": round(starts["B"] - offers["B"], 9),
        "native_completion_s": run["completion_s"],
        "native_clearance_lower_mm": native_gap,
    }
    if h is None:
        require(
            run["physical_trace"] == [] and run["physical_goal_s"] == {},
            "unexpected wheel trace",
        )
        goals = run["completion_s"]
    else:
        result.update(
            physical_motion(
                g,
                dict(run, offer_s=offers["A"]),
                marks,
                starts,
                report["body_radius_m"],
                report["tracking_allowance_m"],
                report["initial_live_lateral_offset_m"],
            )
        )
        goals = result["parked_s"]
    result.update(B_goal_s=goals["B"], last_goal_s=max(goals.values()))
    return result


def before_choice(run, release):
    index = next(
        i
        for i, e in enumerate(run["events"])
        if e["kind"] == "start_maneuver" and e["t_s"] == release
    )
    return run["events"][:index]


def audit(report):
    require(
        report["names"] == list(NAMES)
        and report["body_radius_m"] == 0.17
        and report["tracking_allowance_m"] == 0.05
        and report["initial_live_lateral_offset_m"] == 0.025,
        "unexpected experiment geometry or vehicle profile",
    )
    g = geometry(report, report["geometry"])
    clocks = [(dt, h) for dt in (0.05, 0.025) for h in (None, dt / 5)]
    runs = report["runs"]
    by = {(r["arrival"], r["policy"], r["native_dt_s"], r["physical_dt_s"]): r for r in runs}
    expected = {
        (a, p, dt, h) for a in ("during", "after") for p in ("fifo", "newest") for dt, h in clocks
    }
    require(
        len(runs) == len(expected) and set(by) == expected,
        "missing or duplicated experimental setting",
    )
    results = [audit_run(report, g, r) for r in runs]
    summaries = {
        (r["arrival"], r["policy"], r["native_dt_s"], r["physical_dt_s"]): r for r in results
    }
    comparisons = []
    for dt, h in clocks:
        for arrival in ("during", "after"):
            fifo, newest = (by[arrival, p, dt, h] for p in ("fifo", "newest"))
            old, new = (summaries[arrival, p, dt, h] for p in ("fifo", "newest"))
            release = old["releases_s"]["A"]

            require(
                before_choice(fifo, release) == before_choice(newest, release),
                "policies started from different request or allocation histories",
            )
            for name in ("trace", "physical_trace"):
                require(
                    [line for line in fifo[name] if line[0] <= release]
                    == [line for line in newest[name] if line[0] <= release],
                    "unmatched pre-release trajectories",
                )
            require(
                fifo["offer_s"] == newest["offer_s"],
                "different arrivals across policies",
            )
            if arrival == "after":
                require(
                    all(
                        fifo[name] == newest[name]
                        for name in (
                            "trace",
                            "physical_trace",
                            "completion_s",
                            "physical_goal_s",
                        )
                    ),
                    "after-grant policies changed a trajectory",
                )
            comparisons.append(
                {
                    "arrival": arrival,
                    "native_dt_s": dt,
                    "physical_dt_s": h,
                    "B_extra_wait_s": round(new["B_wait_s"] - old["B_wait_s"], 9),
                    "B_extra_goal_time_s": round(new["B_goal_s"] - old["B_goal_s"], 9),
                }
            )
    return {
        "common_cells": sorted(set.intersection(*g["cells"].values())),
        "foreign_guards": {r: sorted(s) for r, s in g["guards"].items()},
        "runs": results,
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=HERE / "late_requests.json.gz")
    parser.add_argument("--lean", type=Path, help="write finite Banker order certificate")
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        report = json.load(source)
    result = audit(report)
    if args.lean:
        args.lean.write_text(
            encode_orders(
                report["runs"],
                "LateRequestOrders",
                "the third-request event logs by verify_late_requests.py",
            )
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
