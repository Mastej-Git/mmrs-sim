"""Independent checks of the finite stopped-bypass experiment (standard library)."""

from __future__ import annotations

import argparse
import gzip
import json
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, pairwise, permutations, product
from math import ceil, floor, hypot, inf, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ("A", "B")


def require(truth, msg):
    if not truth:
        raise ValueError(msg)


# Fractions retain the exact binary coordinates consumed by the simulator.
# For a restricted Bézier arc every point lies within its rectangle of control
# points. Refinement is adaptive and uses neither the planner nor its hit list.
def curve(control):
    return tuple(tuple(Fraction(v) for v in point) for point in control)


def split(controls, parameter):
    left, right = [], []
    level = controls
    while len(level) > 1:
        left.append(level[0])
        right.append(level[-1])
        level = tuple(
            tuple(a + (b - a) * parameter for a, b in zip(p, q)) for p, q in pairwise(level)
        )
    return tuple(left + [level[0]]), tuple([level[0]] + right[::-1])


def restrict(controls, lo, hi):
    require(0 <= lo <= hi <= 1, "reversed Bézier interval")
    if lo == hi == 1:
        return (controls[-1],)
    if lo:
        controls = split(controls, lo)[1]
        hi = (hi - lo) / (1 - lo)
    return controls if hi == 1 else split(controls, hi)[0]


def box(points):
    xs, ys = zip(*points)
    return (min(xs), min(ys), max(xs), max(ys))


def box_gap_squared(a, b):
    dx = max(0, b[0] - a[2], a[0] - b[2])
    dy = max(0, b[1] - a[3], a[1] - b[3])
    return dx * dx + dy * dy


def width(bounds):
    return max(bounds[2] - bounds[0], bounds[3] - bounds[1])


@lru_cache(maxsize=8192)
def bisect(controls):
    return split(controls, Fraction(1, 2))


@lru_cache(maxsize=8192)
def bounds(controls):
    return box(controls)


def separated(a, b, clearance2, depth=20):
    """A True return proves separation everywhere; failure means uncertified."""
    ba, bb = bounds(a), bounds(b)
    if box_gap_squared(ba, bb) > clearance2:
        return True
    if depth == 0:
        return False
    if width(ba) < width(bb):
        a, b = b, a
    return all(separated(part, b, clearance2, depth - 1) for part in bisect(a))


def excludes_cell(controls, cell, radius2, depth=12):
    if box_gap_squared(bounds(controls), cell) > radius2:
        return True
    return depth > 0 and all(
        excludes_cell(part, cell, radius2, depth - 1) for part in bisect(controls)
    )


def sweep_cells(controls, pitch, radius, included, origin=(0, 0)):
    for c in controls:
        x0, y0, x1, y1 = bounds(c)
        column = range(
            ceil((x0 - radius - origin[0]) / pitch) - 1,
            floor((x1 + radius - origin[0]) / pitch) + 1,
        )
        row = range(
            ceil((y0 - radius - origin[1]) / pitch) - 1,
            floor((y1 + radius - origin[1]) / pitch) + 1,
        )
        for i, j in product(column, row):
            if (i, j) in included:
                continue
            x, y = origin[0] + pitch * i, origin[1] + pitch * j
            require(
                excludes_cell(c, (x, y, x + pitch, y + pitch), radius**2),
                f"uncertified omitted cell {(i, j)}",
            )


def valid_orders(owners, claims):
    allowed = []
    for order in permutations(claims):
        earlier = set()
        for name in order:
            if any(owners.get(token) not in earlier | {None, name} for token in claims[name]):
                break
            earlier.add(name)
        else:
            allowed.append(order)
    return allowed


def stage_model(nominal, tokens, radius):
    """Check every foreign pair lacking a common token and both route endpoints."""
    checked = 0
    for a, b in combinations(nominal, 2):
        for i, p in enumerate(nominal[a]):
            for j, q in enumerate(nominal[b]):
                if tokens[a][i].isdisjoint(tokens[b][j]):
                    require(
                        separated(p, q, (2 * radius) ** 2),
                        f"nominal conflict missing {a}{i}, {b}{j}",
                    )
                    checked += 1
    for name in nominal:
        require(
            all(
                ts == {f"guard:{name}{j}"}
                for j, ts in enumerate(tokens[name])
                if j in (0, len(tokens[name]) - 1)
            ),
            f"{name} has a nonprivate endpoint",
        )
    return checked


def check_geometry(nominal, stage_tokens, maneuver, reconnect, reservation, pitch, radius):
    nchecked = stage_model(nominal, stage_tokens, radius)
    cells = {
        tuple(map(int, tok.split(":")[1].split(",")))
        for tok in reservation
        if tok.startswith("zone:")
    }
    sweep_cells(maneuver, pitch, radius, cells)
    required = stage_tokens["A"][reconnect]
    require(required <= reservation, "incomplete reconnect cover")
    for i, stage in enumerate(nominal["B"]):
        if f"guard:B{i}" not in reservation:
            require(
                all(separated(p, stage, (2 * radius) ** 2) for p in maneuver),
                f"foreign stage B{i} lacks guard",
            )
    return {"clear_nominal_pairs": nchecked, "reserved_cells": len(cells)}


def trajectory_box(path, first, last):
    i, lo = first
    j, hi = last
    require(i <= j and (i != j or lo <= hi), f"nonmonotone native parameter {first} to {last}")
    vertices = []
    for index in range(i, j + 1):
        vertices.extend(restrict(path[index], lo if index == i else 0, hi if index == j else 1))
    return bounds(tuple(vertices))


def check_centre(sample, path, i, u):
    require(0 <= i < len(path) and 0 <= u <= 1, "bad parameter")
    position = restrict(path[i], u, u)[0]
    error = hypot(*(float(p) - q for p, q in zip(position, sample)))
    require(error < 1e-8, f"trace centre misses native curve by {error:.12g} m")


def bounding_distance_tube(points, radius, pair_samples):
    # This additional subtraction includes the sample projection/rounding tolerance.
    a, b = points
    lower = sqrt(float(box_gap_squared(a, b))) - 2 * radius - 2e-8
    require(lower > 0, f"the two step enclosures may overlap at {pair_samples}")
    return lower


def micrometres_floor(squared_metres):
    from math import isqrt

    scaled = squared_metres * 10**12
    return isqrt(scaled.numerator // scaled.denominator)


def stage_distance_um(maneuver, stage):
    """Bracket the centre distance to an axis-aligned line segment to 2 µm.

    Boxes supply lower bounds and attained endpoints upper bounds. Coordinates
    and comparisons remain rational throughout. Splitting only the curve is
    sufficient because the axis-aligned segment fills its control box.
    """
    from heapq import heappop, heappush
    from itertools import count

    segment = bounds(stage)
    require(
        len(stage) == 2 and (segment[0] == segment[2] or segment[1] == segment[3]),
        "distance bracket expects an axis-aligned line stage",
    )
    best = None
    refinement = []
    serial = count()

    def enqueue(c):
        nonlocal best
        for x, y in (c[0], c[-1]):
            gap = box_gap_squared((x, y, x, y), segment)
            if best is None or gap < best:
                best = gap
        heappush(refinement, (box_gap_squared(bounds(c), segment), next(serial), c))

    for c in maneuver:
        enqueue(c)
    while True:
        lower, _, current = heappop(refinement)
        lo, hi = micrometres_floor(lower), micrometres_floor(best) + 1
        if hi - lo <= 2:
            return [lo, hi]
        for child in bisect(current):
            enqueue(child)


def outward_boxes_m(curves, depth, scale):
    out = []
    for c in curves:
        count = 2**depth if len(c) > 2 else 1
        for k in range(count):
            b = box(restrict(c, Fraction(k, count), Fraction(k + 1, count)))
            out.append(
                (
                    Fraction(floor(scale * b[0]), scale),
                    Fraction(floor(scale * b[1]), scale),
                    Fraction(ceil(scale * b[2]), scale),
                    Fraction(ceil(scale * b[3]), scale),
                )
            )
    return out


def audit_geometry(g, rbody, margin):
    nominal = {name: [curve(c) for c in pieces] for name, pieces in g["nominal"].items()}
    controls = list(map(curve, g["maneuver"]))
    stage_tokens = {
        name: [
            {f"guard:{name}{j}"}
            | {f"resource:{tok}" for tok in g["static_resources"][f"{name}{j}"]}
            for j in range(len(nominal[name]))
        ]
        for name in nominal
    }
    reconnect = g["reconnect"]
    cover = (
        stage_tokens["A"][reconnect]
        | {f"guard:{sid}" for sid in g["foreign_guard_stages"]}
        | {f"zone:{i},{j}" for i, j in g["zone_cells"]}
    )
    radius = Fraction(rbody) + Fraction(margin)
    result = check_geometry(
        nominal, stage_tokens, controls, reconnect, cover, Fraction(g["grid_pitch_m"]), radius
    )
    require(all(p[-1] == q[0] for p, q in pairwise(controls)), "disconnected bypass")
    for route in nominal.values():
        require(all(p[-1] == q[0] for p, q in pairwise(route)), "disconnected nominal route")
    result["foreign_stage_distance_um"] = {
        f"B{i}": stage_distance_um(controls, c) for i, c in enumerate(nominal["B"])
    }
    # Audit the conservative finite boxes separately. An unnecessary guard is
    # harmless; a change in the true intersection need not change this oracle.
    scale = g["rounding_scale"]
    outer = outward_boxes_m(controls, g["subdivision_depth"], scale)
    on_b1 = outward_boxes_m([nominal["B"][1]], g["subdivision_depth"], scale)
    coarse_distance2 = min(box_gap_squared(a, b) for a, b in product(outer, on_b1))
    coarse_lo = micrometres_floor(coarse_distance2)
    result["B1_outer_box_distance_um"] = [coarse_lo, coarse_lo + 1]
    result["B1_guard_in_oracle_at_margins_mm"] = {
        eps: coarse_distance2
        <= (2 * Fraction(ceil((Fraction(rbody) + Fraction(eps, 1000)) * scale), scale)) ** 2
        for eps in (0, 10, 15, 20, 25, 50)
    }
    result["reconnect_token_shared_with_B1"] = sorted(
        stage_tokens["A"][reconnect] & stage_tokens["B"][1]
    )
    return nominal, stage_tokens, cover, result


def audit_transitions(run, stage_tokens, reservation, reconnect, complete=True):
    q = {name: 0 for name in NAMES}
    target = dict.fromkeys(NAMES)
    maneuver = False
    snapshots = {}
    start_orders = None

    def holdings():
        owners = {}
        for i in NAMES:
            owned = reservation if i == "A" and maneuver else stage_tokens[i][q[i]]
            require(owned.isdisjoint(owners), "two owners for one token")
            owners.update(dict.fromkeys(owned, i))
        return owners

    for e in run["events"]:
        if "state" not in e:
            continue
        action, name = e["kind"], e["robot"]

        owners = holdings()
        if action == "initial":
            require(not snapshots, "duplicate initial marking")
        elif action == "denied":
            needed = (
                reservation if e["action"] == "start_maneuver" else stage_tokens[name][q[name] + 1]
            )
            blockers = {t: owners[t] for t in needed if t in owners and owners[t] != name}
            require(
                e["reason"] == "occupied_token" and blockers and blockers == e["blocking"],
                "incorrect refusal evidence",
            )
        elif action == "commit_episode":
            require(target[name] is None, "episode already open")
            target[name] = next(
                j
                for j in range(q[name] + 1, len(stage_tokens[name]))
                if len(stage_tokens[name][j]) == 1
            )
        elif action == "advance":
            require(
                q[name] < target[name] and (name != "A" or not maneuver), "illegal nominal advance"
            )
            q[name] += 1
            if q[name] == target[name]:
                target[name] = None
        elif action == "start_maneuver":
            require(
                name == "A" and not maneuver and q[name] < reconnect <= target[name],
                "invalid bypass episode",
            )
            maneuver = True
        elif action == "finish_maneuver":
            require(name == "A" and maneuver, "finish without start")
            maneuver = False
            q[name] = reconnect
            if q[name] == target[name]:
                target[name] = None
        else:
            raise ValueError(f"unknown transition {action}")
        after = holdings()
        active = {i for i in NAMES if target[i] is not None}
        claims = {}
        for i in active:
            start = reconnect if i == "A" and maneuver else q[i]
            claims[i] = set().union(*stage_tokens[i][start + 1 : target[i] + 1])
        order_list = valid_orders(after, claims)
        s = e["state"]
        require(
            s["q"] == q
            and s["episode_targets"] == target
            and s["maneuver_active"] == maneuver
            and set(s["active"]) == active
            and s["owners"] == after,
            "wrong event snapshot",
        )
        require(tuple(s["order"]) in order_list, "invalid Banker order")
        for i in NAMES:
            require(set(s["claims"][i]) == claims.get(i, set()), "inconsistent residual claim")
        if action == "start_maneuver":
            start_orders = order_list
        snapshots[e["t_s"]] = (dict(q), maneuver)
    if complete:
        require(
            q == {i: len(stage_tokens[i]) - 1 for i in NAMES}
            and not maneuver
            and all(t is None for t in target.values()),
            "not in final discrete marking",
        )
    return snapshots, start_orders


def audit_run(run, g, nominal, tokens, reservation):
    paths = [list(map(curve, p)) for p in run["paths"]]
    fixed = run["policy"].startswith("fixed")
    start_kind = "start_maneuver" if fixed else "native_commit"
    install = next((e["t_s"] for e in run["events"] if e["kind"] == start_kind), inf)
    paths_expected = [
        list(map(curve, g["revised_path_A"])) if install < inf else nominal["A"],
        nominal["B"],
    ]
    require(paths == paths_expected, "unexpected selected route")
    first = g["new_first_index"]
    pieces = len(g["maneuver"])
    if install < inf:
        require(
            paths[0][first : first + pieces] == list(map(curve, g["maneuver"]))
            and paths[0][:first] == nominal["A"][:first]
            and paths[0][first + pieces + 1 :] == nominal["A"][g["reconnect"] + 1 :],
            "not a local replacement",
        )
    snapshots, orders = (
        ({}, None) if not fixed else audit_transitions(run, tokens, reservation, g["reconnect"])
    )
    samples = {t: rows for t, rows in run["trace"]}
    require(len(samples) == len(run["trace"]) and next(iter(samples)) == 0, "bad sample times")
    for e in run["events"]:
        t = e["t_s"]
        require(t in samples, "event outside native trace")
        row = samples[t][0]
        if e["kind"] in {"offer", "start_maneuver", "stopped"}:
            require(
                row[4] == 0 and tuple(row[:2]) == tuple(g["maneuver"][0][0]),
                "proposal/start away from a stopped entry",
            )
        if e["kind"] == "offer":
            require(
                row[4] == e["a_speed"] and samples[t] == e["native_poses"],
                "offer does not match checkpoint",
            )
        if e["kind"] == "finish_maneuver":
            require(
                row[4] == 0 and tuple(row[:2]) == tuple(g["maneuver"][-1][-1]),
                "invalid physical reconnect",
            )
    for i, name in enumerate(NAMES):
        tdone = run["completion_s"][name]
        goal = paths[i][-1][-1]
        require(
            all(tuple(p[i][:2]) == goal for t, p in samples.items() if t >= tdone),
            "goal not retained",
        )
    minimum, upper = inf, inf
    radius = g["body_radius_m"]
    checked = 0
    for (t0, rows0), (t1, rows1) in pairwise(samples.items()):
        require(abs(t1 - t0 - run["dt_s"]) < 1e-8, "irregular simulation clock")
        if fixed and t0 in snapshots:
            q, active = snapshots[t0]
        boxes = []
        for i, name in enumerate(NAMES):
            p0, p1 = rows0[i], rows1[i]
            path = nominal[name] if i == 0 and t0 < install else paths[i]
            a, u = p0[6], Fraction(p0[7])
            b, v = p1[6], Fraction(p1[7])
            require(p0[3] <= p0[5] + 1e-8 and p1[3] <= p1[5] + 1e-8, "native horizon overrun")
            check_centre(p0[:2], path, a, u)
            check_centre(p1[:2], path, b, v)
            if fixed:
                # Path pieces of nonzero extent traversed in this step. A
                # shared joint may be encoded at either adjacent piece.
                allowed = {q[name]}
                if name == "A" and install <= t0:
                    allowed = (
                        set(range(first, first + pieces))
                        if active
                        else {first + pieces + q[name] - g["reconnect"]}
                    )
                traversed = {
                    j for j in range(a, b + 1) if (u if j == a else 0) < (v if j == b else 1)
                }
                require(traversed <= allowed, f"{name} moved outside owned piece at {t0}")
                if not traversed:
                    at = {a}
                    at.update({a - 1} if u == 0 else {a + 1} if u == 1 else set())
                    require(at & allowed, "stationary point outside advertised stage")
            boxes.append(trajectory_box(path, (a, u), (b, v)))
        minimum = min(minimum, bounding_distance_tube(boxes, radius, (t0, t1)))
        upper = min(upper, hypot(rows1[0][0] - rows1[1][0], rows1[0][1] - rows1[1][1]) - 2 * radius)
        checked += 1
    require(
        run["native_collisions"] == 0 and upper >= minimum,
        "unexpected contact or inconsistent bounds",
    )
    out = {
        "policy": run["policy"],
        "dt_s": run["dt_s"],
        "fleet_intervals": checked,
        "body_clearance_interval_m": [
            floor(minimum * 10000) / 10000,
            ceil((upper + 2e-8) * 10000) / 10000,
        ],
    }
    if orders is not None:
        out["post_admission_safe_orders"] = orders
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", nargs="?", type=Path, default=HERE / "trials.json.gz")
    args = p.parse_args()
    with gzip.open(args.trials, "rt") as f:
        j = json.load(f)
    g = j["geometry"]
    nominal, tokens, cover, geometry = audit_geometry(
        g, g["body_radius_m"], g["tracking_allowance_m"]
    )
    runs = j["runs"]
    require(
        {(r["policy"], r["dt_s"]) for r in runs}
        == set(
            product(
                [
                    "fixed",
                    "fixed_busy",
                    "native_offered",
                    "native_stock",
                    "fixed_nominal",
                    "native_matched_stops",
                ],
                [0.025, 0.05],
            )
        )
        and len(runs) == 12,
        "incomplete control set",
    )
    for dt in (0.025, 0.05):

        def prefix(r):
            offer = next(e for e in r["events"] if e["kind"] == "offer")
            return [[t, [x[:5] for x in states]] for t, states in r["trace"] if t <= offer["t_s"]]

        compared = [prefix(r) for r in runs if r["dt_s"] == dt and r["policy"] != "fixed_busy"]
        require(
            all(value == compared[0] for value in compared),
            "approaches did not match in time, pose or speed",
        )
    out = {"geometry": geometry, "runs": [audit_run(r, g, nominal, tokens, cover) for r in runs]}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
