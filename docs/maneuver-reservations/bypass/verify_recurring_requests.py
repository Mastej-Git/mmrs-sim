"""Independent replay of shared-floor grants, physical returns and vehicle motion."""

import argparse
import gzip
import json
from itertools import combinations, pairwise
from math import atan2, ceil, inf, sqrt
from pathlib import Path

from verify import box_gap_squared, curve, require, trajectory_box, valid_orders
from verify_dual_bypass import (
    VEHICLE,
    encode_orders,
    lower_mm,
    outward_cells,
    safe_holders,
)
from verify_tracking import TOL, angle, box_gap, control_eval, planar, step_bounds

HERE = Path(__file__).resolve().parent
NAMES = ("A", "B", "C")


def validate_ref(piece, t, p):
    require(
        0 <= t <= 1 and planar(control_eval(piece, t), p) <= TOL,
        "reference position inconsistent with recorded curve",
    )
    derivative = [(v[0] - u[0], v[1] - u[1]) for u, v in pairwise(piece)]
    dx, dy = control_eval(derivative, t)
    require(
        abs(angle(atan2(dy, dx) - p[2])) < TOL,
        "reference heading inconsistent with curve",
    )


def raw_clock(rows, step):
    require(
        rows and all(abs(t1 - t - step) < TOL for (t, *_), (t1, *_) in pairwise(rows)),
        "incomplete or duplicated motion sample",
    )


def intervals(trace, paths, radius):
    """Enclose all native motion between adjacent simulator updates by restricted Bézier hulls."""
    paths = {
        r: [tuple(map(tuple, piece)) for piece in route] for r, route in paths.items()
    }
    minimum = inf
    for (_, before), (_, after) in pairwise(trace):
        boxes = []
        for n, p, q in zip(NAMES, before, after, strict=True):
            path = paths[n]
            j, u = p[6:8]
            k, v = q[6:8]
            require(0 <= j <= k < len(path), "invalid or reversed native curve index")
            validate_ref(path[j], u, p)
            validate_ref(path[k], v, q)
            require(
                p[3] <= q[3] + TOL and p[3] <= p[5] + TOL and p[4] >= 0,
                "invalid route progress or horizon",
            )
            boxes.append(trajectory_box(path, (j, u), (k, v)))
        minimum = min(
            minimum,
            *(box_gap(a, b) - 2 * radius - 2 * TOL for a, b in combinations(boxes, 2)),
        )
    require(minimum > 0, "could not certify intersample guide clearance")
    return lower_mm(minimum)


def audit_wheel_steps(trace, h, radius, allowance):
    """Reconstruct every held-twist integration step and bound clearance over its entire duration."""
    raw_clock(trace, h)
    minimum, tube = inf, 0
    for (_, refs, poses), (_, refs1, poses1) in pairwise(trace):
        boxes = []
        for p, q, ref, ref1 in zip(poses, poses1, refs, refs1, strict=True):
            box, speed = step_bounds(p, q, h, VEHICLE, 1.9)
            boxes.append(box)
            # Every time in the interval is within h/2 of one temporal endpoint.
            tube = max(tube, max(planar(p, ref), planar(q, ref1)) + h * speed / 2 + TOL)
        minimum = min(
            minimum,
            *(box_gap(a, b) - 2 * radius - 2 * TOL for a, b in combinations(boxes, 2)),
        )
    require(minimum > 0, "could not certify intersample wheel clearance")
    require(tube <= allowance, "tracking tube exceeded")
    return lower_mm(minimum), ceil(tube * 1e6) / 1000


def projected_parameter(piece, p):
    """Invert a monotone coordinate of one oriented straight or quadratic piece."""
    if planar(p, piece[0]) <= TOL:
        return 0.0
    if planar(p, piece[-1]) <= TOL:
        return 1.0
    for axis in sorted(
        (0, 1), key=lambda k: abs(piece[-1][k] - piece[0][k]), reverse=True
    ):
        values = [pt[axis] for pt in piece]
        direction = 1 if values[-1] > values[0] else -1
        values = [direction * x for x in values]
        span = values[-1] - values[0]
        if span <= TOL or any(a > b for a, b in pairwise(values)):
            continue
        dy = direction * p[axis] - values[0]
        if not -TOL <= dy <= span + TOL:
            return None
        dy = min(span, max(0, dy))
        if len(values) == 2:
            return dy / span
        a, b = values[2] - 2 * values[1] + values[0], 2 * (values[1] - values[0])
        denominator = b + sqrt(max(0, b * b + 4 * a * dy))
        return 2 * dy / denominator if denominator else 0.0
    raise ValueError("native piece lacks a monotone coordinate")


def physical_refs(run, geom):
    """Locate every wheel reference inside the recorded native interval, also on the westbound pass."""
    trace = run["trace"]
    start_tick = round(run["physical_trace"][0][0] / run["native_dt_s"])
    ratio = round(run["native_dt_s"] / run["physical_dt_s"])
    for z, (time, refs, _) in enumerate(run["physical_trace"]):
        k, sub = divmod(z, ratio)
        row = trace[start_tick + k]
        if sub == 0:
            require(abs(row[0] - time) < TOL, "wheel and native clocks disagree")
            for ref, p in zip(refs, row[1], strict=True):
                require(
                    planar(ref, p) <= TOL and abs(angle(ref[2] - p[2])) <= TOL,
                    "wheel reference disagrees with native path",
                )
            continue
        nextrow = trace[start_tick + k + 1]
        for n, ref, p, q in zip(NAMES, refs, row[1], nextrow[1], strict=True):
            j, u = p[6:8]
            m, v = q[6:8]
            found = False
            for index in range(j, m + 1):
                piece = geom["actual"][n][index]
                t = projected_parameter(piece, ref)
                if (
                    t is not None
                    and (u if index == j else 0) - TOL
                    <= t
                    <= (v if index == m else 1) + TOL
                    and planar(control_eval(piece, t), ref) <= TOL
                ):
                    validate_ref(piece, t, ref)
                    found = True
                    break
            require(found, "wheel reference outside its native motion interval")


def footprint_geometry(cfg, radius, allowance, *, shared_cell_count=10):
    """Derive every cell and foreign guard from the native controls."""
    from fractions import Fraction
    from verify import outward_boxes_m, sweep_cells

    nominal = {r: [curve(p) for p in paths] for r, paths in cfg["nominal"].items()}
    require(tuple(nominal) == NAMES, "unexpected robots")
    radius = Fraction(radius) + Fraction(allowance)
    scale = 10**6
    threshold = (2 * Fraction(ceil(radius * scale), scale)) ** 2
    stage_boxes = {
        (n, i): outward_boxes_m([s], 5, scale)
        for n, stages in nominal.items()
        for i, s in enumerate(stages)
    }
    static = {(n, i): {f"guard:{n}{i}"} for n, i in stage_boxes}
    for left, right in combinations(NAMES, 2):
        for i in range(len(nominal[left])):
            for j in range(len(nominal[right])):
                if any(
                    box_gap_squared(a, b) <= threshold
                    for a in stage_boxes[left, i]
                    for b in stage_boxes[right, j]
                ):
                    rid = f"resource:{left}{i}:{right}{j}"
                    static[left, i].add(rid)
                    static[right, j].add(rid)
    require(
        cfg["grid_pitch_m"] == 0.5
        and cfg["subdivision_depth"] == 5
        and cfg["rounding_scale"] == scale
        and cfg["rounded_radius_units"] == ceil(radius * scale),
        "wrong geometric cover parameters",
    )
    require(
        all(resources == {f"guard:{n}{i}"} for (n, i), resources in static.items())
        and cfg["static_resources"] == {f"{n}{i}": [] for n, i in static},
        "private nominal stages required",
    )
    covers, cells = {}, {}
    for ticket, p in cfg["patches"].items():
        n, j = p["robot"], p["stage"]
        pieces = [curve(c) for c in p["pieces"]]
        boxes = outward_boxes_m(pieces, 5, scale)
        expected_guards = {
            f"{r}{i}"
            for (r, i), stage in stage_boxes.items()
            if r != n
            and any(box_gap_squared(a, b) <= threshold for a in boxes for b in stage)
        }
        require(
            expected_guards == set(p["foreign_guard_stages"]), "wrong foreign guards"
        )
        expected_cells = outward_cells(pieces, Fraction(1, 2), radius, 5, scale)
        require(
            len(expected_cells) == len(p["zone_cells"])
            and expected_cells == set(map(tuple, p["zone_cells"])),
            "wrong floor-cell cover",
        )
        sweep_cells(pieces, Fraction(1, 2), radius, expected_cells)
        cells[ticket] = expected_cells
        covers[ticket] = (
            static[n, j]
            | {f"guard:{z}" for z in expected_guards}
            | {f"zone:{x},{y}" for x, y in expected_cells}
        )
    shared = set.intersection(*cells.values())
    require(len(shared) == shared_cell_count, "unexpected common floor cells")
    for n, path in cfg["actual"].items():
        previous = -1
        require(len(cfg["stage_ranges"][n]) == len(nominal[n]), "stage count mismatch")
        for j, (start, end) in enumerate(cfg["stage_ranges"][n]):
            require(
                start == previous + 1 and start <= end < len(path),
                "invalid actual piece range",
            )
            previous = end
            matching = [
                p for p in cfg["patches"].values() if (p["robot"], p["stage"]) == (n, j)
            ]
            expected = matching[0]["pieces"] if matching else [cfg["nominal"][n][j]]
            require(
                path[start : end + 1] == expected,
                "actual maneuver or nominal stage was changed",
            )
        require(
            previous == len(path) - 1
            and all(planar(a[-1], b[0]) < TOL for a, b in pairwise(path)),
            "discontinuous drive path",
        )
        for a, b in pairwise(path):
            h1 = atan2(a[-1][1] - a[-2][1], a[-1][0] - a[-2][0])
            h2 = atan2(b[1][1] - b[0][1], b[1][0] - b[0][0])
            require(abs(angle(h1 - h2)) < TOL, "drive path has discontinuous heading")
    return static, covers, shared


def replay(cfg, run, static, covers, *, policy_at=None, dispatch=None):
    native = dict(run["trace"])
    physical = {t: poses for t, _, poses in run["physical_trace"]}
    patches = cfg["patches"]
    q = dict.fromkeys(NAMES, 0)
    targets = dict.fromkeys(NAMES)
    active, pending = {}, {}
    offers, grants, releases = {}, {}, {}
    decisions, marks = {}, {}
    last_t = -1
    selected = None

    def allocation(moving):
        held = {r: covers[moving[r]] if r in moving else static[r, q[r]] for r in NAMES}
        owners = safe_holders(held)
        claims = {}
        for r, target in targets.items():
            if target is not None:
                begin = patches[moving[r]]["stage"] if r in moving else q[r]
                claims[r] = set().union(
                    *(static[r, j] for j in range(begin + 1, target + 1))
                )
        return owners, claims, valid_orders(owners, claims)

    def choices(time):
        policy = run["policy"] if policy_at is None else policy_at(time)
        owners, _, _ = allocation(active)
        eligible = []
        for job, t in pending.items():
            r = patches[job]["robot"]
            if (
                all(owners.get(token) in (None, r) for token in covers[job])
                and allocation(active | {r: job})[2]
            ):
                eligible.append(job)
        if dispatch is not None:
            return dispatch(time, eligible, pending)
        return sorted(
            eligible,
            key=lambda job: (
                (1 if policy == "fifo" else -1) * pending[job],
                job,
            ),
        )

    def standstill(r, t, point):
        i = NAMES.index(r)
        a, b = native[t][i], physical[t][i]
        require(
            a[4] == 0
            and planar(a, point) < TOL
            and b[3:] == [0, 0]
            and planar(b, a) <= 0.05 + TOL,
            "transfer requires measured standstill at the route endpoint",
        )

    for e in run["events"]:
        t, r, job, kind = e["t_s"], e["robot"], e["ticket"], e["kind"]
        require(t in native and last_t <= t, "event chronology")
        if t != last_t and last_t >= 0:
            require(not choices(last_t), "eligible persistent request was skipped")
        if selected:
            require(
                (kind, job, t) == ("grant", selected, last_t),
                "choice lost before grant",
            )
        if kind == "initial":
            require(last_t < 0 and t == 0, "wrong initial marking")
        elif kind == "commit_episode":
            require(r not in active and targets[r] is None, "invalid new episode")
            standstill(r, t, cfg["nominal"][r][q[r]][-1])
            targets[r] = q[r] + 1
            require(targets[r] < len(cfg["nominal"][r]), "episode beyond final goal")
        elif kind == "advance":
            require(
                r not in active and targets[r] == q[r] + 1, "invalid nominal advance"
            )
            require(
                not any(
                    (p["robot"], p["stage"]) == (r, q[r] + 1) for p in patches.values()
                ),
                "required bypass skipped",
            )
            standstill(r, t, cfg["nominal"][r][q[r]][-1])
            q[r] += 1
            targets[r] = None
        elif kind == "offer":
            require(
                job in patches
                and patches[job]["robot"] == r
                and patches[job]["stage"] == q[r] + 1 == targets[r]
                and job not in offers
                and r not in active,
                "invalid or duplicated job at workstation",
            )
            standstill(r, t, patches[job]["pieces"][0][0])
            offers[job] = pending[job] = t
        elif kind == "choice":
            available = choices(t)
            require(
                available and available[0] == job and available == e["eligible"],
                "wrong selection or eligible set",
            )
            selected = job
            decisions[job] = available
        elif kind == "grant":
            require(
                selected == job and r == patches[job]["robot"] and r not in active,
                "grant lacks chosen ticket",
            )
            standstill(r, t, patches[job]["pieces"][0][0])
            del pending[job]
            active[r] = job
            grants[job] = t
            selected = None
        elif kind == "release":
            require(active.get(r) == job, "release without owning ticket")
            standstill(r, t, patches[job]["pieces"][-1][-1])
            del active[r]
            releases[job] = t
            q[r] = patches[job]["stage"]
            targets[r] = None
        else:
            raise ValueError(f"unknown event {kind}")
        require(
            e["pending"] == pending and e["active"] == active,
            "changed pending ages or current tickets",
        )
        owners, claims, orders = allocation(active)
        require(
            e["q"] == q and e["targets"] == targets and e["owners"] == owners,
            "incorrect ownership snapshot",
        )
        require(
            e["claims"] == {r: sorted(claims.get(r, ())) for r in NAMES}
            and tuple(e["order"]) in orders,
            "incorrect Banker order or remaining claims",
        )
        marks[t] = {
            r: patches[active[r]]["stage"] if r in active else q[r] for r in NAMES
        }
        last_t = t
    require(
        not pending
        and not active
        and not selected
        and set(offers) == set(releases) == set(patches)
        and all(
            q[r] == len(cfg["nominal"][r]) - 1 and targets[r] is None for r in NAMES
        ),
        "unfinished workload",
    )
    return offers, grants, releases, decisions, marks


def check_parking(cfg, run, offers, grants, releases):
    raw = run["physical_trace"]
    per_time = {t: p for t, _, p in raw}
    goals = {}
    for i, r in enumerate(NAMES):
        goal = cfg["actual"][r][-1][-1]
        reached = [
            t
            for t, _, poses in raw
            if planar(poses[i], goal) <= 0.005 and poses[i][3:] == [0, 0]
        ]
        require(
            reached
            and reached[-1] == raw[-1][0]
            and (len(reached) - 1) * run["physical_dt_s"]
            >= reached[-1] - reached[0] - TOL,
            "vehicle did not remain parked",
        )
        goals[r] = reached[0]
    require(
        goals == run["physical_goal_s"],
        "reported goal times disagree with actual wheel stops",
    )
    for ticket, t0 in offers.items():
        i = NAMES.index(cfg["patches"][ticket]["robot"])
        anchor = per_time[t0][i]
        require(
            all(
                poses[i][:2] == anchor[:2]
                and poses[i][3:] == [0, 0]
                and abs(angle(poses[i][2] - anchor[2])) <= TOL
                for t, _, poses in raw
                if t0 <= t <= grants[ticket]
            ),
            "waiting vehicle moved before grant",
        )
    turns = {}
    for r in (r for r in NAMES if r + "2" in offers):
        i = NAMES.index(r)
        start = releases[r + "1"]
        end = offers[r + "2"]
        require(start < end, "fresh ticket lacks completed private return")
        obs = [poses[i] for t, _, poses in raw if start <= t <= end]
        distance = sum(planar(p, q) for p, q in pairwise(obs))
        turn = sum(angle(q[2] - p[2]) for p, q in pairwise(obs))
        # A's turn is clockwise; C's is counterclockwise.
        require(
            (-1 if r == "A" else 1) * turn > 3
            and distance > 1
            and max(p[0] for p in obs)
            > cfg["nominal"][r][1][-1][0] + cfg["straight_m"] + 0.35,
            "new ticket missing its driven U-turn",
        )
        turns[r] = dict(
            return_s=round(end - start, 9),
            travel_m=round(distance, 6),
            heading_change_rad=round(turn, 6),
        )
    return goals, turns


def audit_run(report, cfg, run, static, covers, *, policy_at=None, return_receipt_delay=0,
              dispatch=None, offer_not_before=None):
    radius, allowance = report["body_radius_m"], report["tracking_allowance_m"]
    dt, h = run["native_dt_s"], run["physical_dt_s"]
    trace, phys = run["trace"], run["physical_trace"]
    require(
        trace[0][0] == phys[0][0] == 0
        and trace[-1][0] == phys[-1][0]
        and run["native_collisions"] == 0,
        "incomplete fleet trajectory or contact",
    )
    raw_clock(trace, dt)
    for i, r in enumerate(NAMES):
        ref, pose = phys[0][1][i], phys[0][2][i]
        x, y = cfg["actual"][r][0][0]
        require(
            planar(ref, (x, y)) <= TOL
            and abs(angle(ref[2])) <= TOL
            and planar(pose, (x, y + report["initial_live_lateral_offset_m"])) < TOL
            and abs(angle(pose[2] - ref[2])) < TOL
            and pose[3:] == [0, 0],
            "wrong initial wheel configuration",
        )
    offers, grants, releases, choices, marks = replay(
        cfg, run, static, covers, policy_at=policy_at, dispatch=dispatch
    )
    offer_not_before = offer_not_before or {}
    offer_delays = {"A1": 0.5, "B1": 0.5, "C1": 5.5, "A2": return_receipt_delay, "C2": 0}
    stopped_by_time = {t: s for t, _, s in phys}
    for job, t0 in offers.items():
        p = cfg["patches"][job]
        i = NAMES.index(p["robot"])
        point = p["pieces"][0][0]
        stopped_at = next(
            (
                t
                for t, rs in trace
                if planar(rs[i], point) < TOL
                and rs[i][4] == 0
                and stopped_by_time[t][i][3:] == [0, 0]
                and planar(stopped_by_time[t][i], point) <= allowance + TOL
            ),
            None,
        )
        delay = offer_delays[job]
        require(
            stopped_at is not None and abs(t0 - max(stopped_at + delay, offer_not_before.get(job, 0))) < TOL,
            "fresh job was not offered at the prescribed measured stop",
        )
    for (t, ps), (_, qs) in pairwise(trace):
        if t in marks:
            stages = marks[t]
        for r, p, q in zip(NAMES, ps, qs, strict=True):
            begin, end = cfg["stage_ranges"][r][stages[r]]
            require(
                begin - TOL <= p[6] + p[7] and q[6] + q[7] <= end + 1 + TOL,
                "trajectory outside its owned stage",
            )
            require(
                planar(p, q) <= VEHICLE["wheel_speed_limit_m_s"] * dt + TOL,
                "guide jumps between ticks",
            )
    goals, turns = check_parking(cfg, run, offers, grants, releases)
    native_gap = intervals(trace, cfg["actual"], radius)
    physical_refs(run, cfg)
    clearance, tube = audit_wheel_steps(phys, h, radius, allowance)
    overtakers = [
        job
        for job, t in grants.items()
        if offers["B1"] < offers[job] and t < grants["B1"]
    ]
    require(
        all("B1" in choices[j] for j in overtakers),
        "earlier grant did not pass over an independently eligible B",
    )
    return dict(
        setting=run["setting"],
        policy=run["policy"],
        native_dt_s=dt,
        physical_dt_s=h,
        offers_s=offers,
        grants_s=grants,
        releases_s=releases,
        eligible_at_grant=choices,
        later_tickets_before_B=overtakers,
        B_wait_s=round(grants["B1"] - offers["B1"], 9),
        parked_s=goals,
        B_goal_s=goals["B"],
        last_goal_s=max(goals.values()),
        physical_returns=turns,
        native_clearance_lower_mm=native_gap,
        physical_clearance_lower_mm=clearance,
        tracking_error_upper_mm=tube,
    )


def audit(report):
    require(
        report["names"] == list(NAMES)
        and report["body_radius_m"] == 0.17
        and report["tracking_allowance_m"] == 0.05
        and report["initial_live_lateral_offset_m"] == 0.025,
        "unexpected vehicle dimensions",
    )
    require(
        set(report["geometry"]) == {"short", "long"}, "missing return-length control"
    )
    geom = report["geometry"]
    for setting, cfg in geom.items():
        require(
            set(cfg["patches"]) == {"A1", "B1", "C1", "A2", "C2"}
            and cfg["straight_m"] == {"short": 0.15, "long": 3.3}[setting],
            "wrong returning workload",
        )
        for r, ys in {"A": (0.0, -0.9), "B": (1.8,), "C": (2.4, 3.3)}.items():
            for n, y in enumerate(ys):
                piece = cfg["patches"][r + str(n + 1)]
                require(
                    piece["robot"] == r
                    and piece["stage"] == (1 if n == 0 else 6)
                    and planar(piece["pieces"][0][0], ((0.0 if n == 0 else 4.8), y))
                    < TOL
                    and planar(piece["pieces"][-1][-1], ((4.8 if n == 0 else 0.0), y))
                    < TOL,
                    "unexpected workstation or reconnect geometry",
                )
    require(
        geom["short"]["patches"] == geom["long"]["patches"]
        and geom["short"]["actual"]["B"] == geom["long"]["actual"]["B"],
        "unmatched bypasses or B route",
    )
    for cfg in geom.values():
        extension = cfg["straight_m"]
        for r in ("A", "C"):
            stages = cfg["nominal"][r]
            require(
                abs(planar(*stages[2]) - extension) < TOL
                and abs(planar(*stages[5]) - extension) < TOL,
                "private straight differs from the stated length",
            )
    for r in ("A", "C"):
        short, long = (g["nominal"][r] for g in (geom["short"], geom["long"]))
        require(
            short[:2] == long[:2]
            and short[6:] == long[6:]
            and len(short) == len(long) == 8
            and all(
                abs(x2 - x1 - 3.15) < TOL and y1 == y2
                for i in (3, 4)
                for (x1, y1), (x2, y2) in zip(short[i], long[i], strict=True)
            ),
            "private turn control changed more than approach length",
        )
    model = {s: footprint_geometry(cfg, 0.17, 0.05) for s, cfg in geom.items()}
    keys = {
        (s, p, dt, h)
        for s in geom
        for p in ("fifo", "newest")
        for dt, h in ((0.05, 0.01), (0.025, 0.005))
    }
    by = {
        (r["setting"], r["policy"], r["native_dt_s"], r["physical_dt_s"]): r
        for r in report["runs"]
    }
    require(
        len(by) == len(report["runs"]) == 8 and set(by) == keys,
        "incomplete comparison matrix",
    )
    results = {}
    for key, r in by.items():
        s = key[0]
        results[key] = audit_run(report, geom[s], r, *model[s][:2])
    comparisons = []
    for s, dt, h in sorted({(s, dt, h) for s, _, dt, h in by}):
        f, n = (by[s, p, dt, h] for p in ("fifo", "newest"))
        fifo, newest = (results[s, p, dt, h] for p in ("fifo", "newest"))
        cut = fifo["releases_s"]["A1"]
        for field in ("trace", "physical_trace"):
            require(
                [v for v in f[field] if v[0] <= cut]
                == [v for v in n[field] if v[0] <= cut],
                "policies have different pre-choice positions",
            )

        def prefix(row):
            idx = next(
                i
                for i, e in enumerate(row["events"])
                if e["kind"] == "choice" and e["t_s"] == cut
            )
            return row["events"][:idx]

        require(
            prefix(f) == prefix(n)
            and not fifo["later_tickets_before_B"]
            and newest["later_tickets_before_B"]
            == (["C1", "A2", "C2"] if s == "short" else ["C1"]),
            "unmatched release or unexpected overtaking outcome",
        )
        comparisons.append(
            dict(
                setting=s,
                native_dt_s=dt,
                physical_dt_s=h,
                added_wait_s=round(newest["B_wait_s"] - fifo["B_wait_s"], 9),
                added_time_to_B_goal_s=round(newest["B_goal_s"] - fifo["B_goal_s"], 9),
            )
        )
    return dict(
        common_cells={s: sorted(model[s][2]) for s in geom},
        runs=list(results.values()),
        comparisons=comparisons,
    )


def certificate(runs, namespace="RecurringRequestOrders",
                provenance="the physical return experiment by verify_recurring_requests.py"):
    # The Banker predicate's active set is the open episodes, including a waiting robot.
    # A running maneuver alone would omit B during the overtakes.
    frames = []
    for run in runs:
        events = []
        for e in run["events"]:
            frame = {k: e[k] for k in ("owners", "claims", "order")}
            frame["active"] = [r for r in NAMES if e["targets"][r] is not None]
            events.append({"state": frame})
        frames.append({"events": events})
    return encode_orders(frames, namespace, provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", nargs="?", type=Path, default=HERE / "recurring_requests.json.gz"
    )
    parser.add_argument(
        "--lean", type=Path, help="write the finite Banker witness certificate"
    )
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        report = json.load(source)
    summary = audit(report)
    if args.lean:
        args.lean.write_text(certificate(report["runs"]))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
