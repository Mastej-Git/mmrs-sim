"""Validate corridor observations and emit proof trees for four permission combinations."""

import argparse
from fractions import Fraction as F
import itertools
import json
import math
from pathlib import Path
from functools import lru_cache

from corridor_trace import REVISION, enclosing_knot, fingerprint


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def validate(trace):
    phases = [
        "before_commit",
        "after_commit",
        "after_sync",
        "before_step_0",
        "after_step_0",
        "before_step_1",
        "after_step_1",
    ]
    captures = trace["captures"]
    require(
        trace["simulator"] == REVISION and trace["dt_s"] == 0.05 and trace["rewrite_tick"] == 121,
        "wrong fixture or time",
    )
    require(
        trace["native_contacts"] == 0
        and not trace["subsequent_grants"]
        and trace["finish_s"] == {"0": 24.2, "1": 16.85},
        "outcome differs from pinned corridor",
    )
    require(
        [c["phase"] for c in captures] == phases
        and [c["sim_time_s"] for c in captures] == [6.05] * 3 + [6.1] * 4
        and all(c["tick"] == 121 for c in captures),
        "unexpected scheduler order or time",
    )
    routes = trace["routes"]
    for key, route in routes.items():
        data = {k: v for k, v in route.items() if k != "path"}
        require(fingerprint([route["path"], data]) == key, "wrong route/coordinate identity")
        require(
            all(len(piece) == 3 and all(len(p) == 2 for p in piece) for piece in route["path"]),
            "quadratic paths required",
        )
    rows = [c["vehicles"] for c in captures]
    for vehicles in rows:
        require([v["robot"] for v in vehicles] == [0, 1], "incomplete vehicle snapshot")
        for v in vehicles:
            rt = routes[v["route_and_coordinate"]]
            require(
                v["radius_m"] == 0.25
                and v["safety_radius_m"] == 0.275
                and v["reference_tolerance_m"] == 0.015,
                "wrong radius or reference budget",
            )
            start = min(
                v["position"], enclosing_knot(rt, math.nextafter(v["s_m"], -math.inf), False)
            )
            require(v["enclosing_start"] == start, "wrong lower parameter cover")
            for h in (v["executor"], v["supervisor"]):
                end = (
                    [len(rt["path"]) - 1, 1.0]
                    if h["s_m"] is None
                    else enclosing_knot(rt, math.nextafter(h["s_m"], math.inf), True)
                )
                require(
                    h["enclosing_end"] == end and start <= v["position"] <= h["end"] <= end,
                    "horizon or interval cover mismatch",
                )
                if h["s_m"] is None:
                    require(h["end"] == end, "route-end horizon truncated")
    old, interim, new, first0, after0, first1, after1 = rows
    require(
        old[0]["speed_m_s"] == 1
        and old[0]["route_and_coordinate"] != new[0]["route_and_coordinate"]
        and old[1]["route_and_coordinate"] == new[1]["route_and_coordinate"],
        "expected one changed route at speed",
    )
    require(
        old[0]["executor"]["s_m"] is not None
        and interim[0]["executor"]["s_m"] == old[0]["executor"]["s_m"]
        and interim[0]["supervisor"]["s_m"] is None
        and old[1]["executor"]["s_m"] is None,
        "stale finite horizon was lost or route end misread",
    )
    for i in range(2):
        require(
            old[i]["executor"] == old[i]["supervisor"]
            and new[i]["executor"] == new[i]["supervisor"],
            "publication incomplete",
        )
        require(
            old[i]["xy_m"] == new[i]["xy_m"]
            and interim[i]["route_and_coordinate"] == new[i]["route_and_coordinate"]
            and interim[i]["enclosing_start"] == new[i]["enclosing_start"]
            and interim[i]["executor"]["enclosing_end"] <= new[i]["executor"]["enclosing_end"],
            "post-commit executor interval is outside incoming permission",
        )
    require(
        first0 == new and first1 == after0 and after0[1] == first0[1] and after1[0] == first1[0],
        "intervening movement or publication",
    )
    for i, step in enumerate((after0[0], after1[1])):
        ref = new[i]
        require(
            ref["route_and_coordinate"] == step["route_and_coordinate"]
            and ref["position"] < step["position"] <= ref["executor"]["enclosing_end"]
            and ref["executor"] == step["executor"],
            "first motion outside incoming permission",
        )
    return old, new


def segments(trace, row):
    path = trace["routes"][row["route_and_coordinate"]]["path"]
    a, lo = row["enclosing_start"]
    b, hi = row["executor"]["enclosing_end"]
    result = []
    for k in range(a, b + 1):
        controls = tuple(tuple(map(F, p)) for p in path[k])
        if result and result[-1][0][-1] != controls[0]:
            # Floating-point splicing can leave neighboring endpoints a few ulps apart.
            # Cover their entire straight join by a quadratic with exact midpoint.
            last, first = result[-1][0][-1], controls[0]
            midpoint = tuple((x + y) / 2 for x, y in zip(last, first))
            result.append(((last, midpoint, first), F(0), F(1)))
        result.append((controls, F(lo) if k == a else F(0), F(hi) if k == b else F(1)))
    return result


def rat(q):
    return str(q.numerator) if q.denominator == 1 else f"({q.numerator}/{q.denominator})"


def point(p):
    return f"⟨{rat(p[0])}, {rat(p[1])}⟩"


# Rational unit normals, with axis preferences making the common straight parts inexpensive.
axes = [
    (1, 0, 1),
    (0, 1, 1),
    (3, 4, 5),
    (4, 3, 5),
    (5, 12, 13),
    (12, 5, 13),
    (7, 24, 25),
    (24, 7, 25),
]
DIRECTIONS = list(
    dict.fromkeys(
        (F(s * x, n), F(t * y, n))
        for x, y, n in axes
        for s, t in itertools.product((1, -1), repeat=2)
    )
)


def lerp(a, b, t):
    return a + (b - a) * t


@lru_cache(maxsize=16384)
def bounds(seg, d):
    q, lo, hi = seg
    a, b, c = (x * d[0] + y * d[1] for x, y in q)

    def blossom(s, t):
        return lerp(lerp(a, b, s), lerp(b, c, s), t)

    pts = (blossom(lo, lo), blossom(lo, hi), blossom(hi, hi))
    return min(pts), max(pts)


def extent(seg):
    return max(upper - lower for lower, upper in (bounds(seg, d) for d in [(1, 0), (0, 1)]))


def tree(a, b, needed, depth=0):
    for d in DIRECTIONS:
        if bounds(b, d)[0] - bounds(a, d)[1] > needed:
            return f"(.axis {point(d)})"
    require(depth < 10, "inconclusive geometric enclosure at subdivision limit")
    split_a = extent(a) >= extent(b)
    q, lo, hi = a if split_a else b
    m = (lo + hi) / 2
    require(lo < m < hi, "inconclusive coincident point")
    first, second = (q, lo, m), (q, m, hi)
    if split_a:
        return f"(.splitA {tree(first, b, needed, depth + 1)} {tree(second, b, needed, depth + 1)})"
    return f"(.splitB {tree(a, first, needed, depth + 1)} {tree(a, second, needed, depth + 1)})"


MARGIN_MM = 100


def render(trace):
    old, new = validate(trace)
    src = [
        "-- Generated by scripts/export_corridor.py. The segments extend outward to inverse-table knots.",
        "import SubdividedPermits",
        "",
        "namespace CorridorHandover",
        "open PermitGeometry SubdividedPermits",
        "",
    ]
    controls, rows = {}, {}
    for epoch, frame in (("old", old), ("new", new)):
        for robot, v in enumerate(frame):
            name = f"{epoch}{robot}"
            pieces = segments(trace, v)
            rows[name] = pieces
            parts = []
            for q, lo, hi in pieces:
                if q not in controls:
                    controls[q] = f"q{len(controls)}"
                    src.append(
                        f"private def {controls[q]} : Quad Rat := ⟨{', '.join(map(point, q))}⟩"
                    )
                parts.append(f"⟨{controls[q]}, {rat(lo)}, {rat(hi)}⟩")
            src += [f"def {name} : List Segment := [{', '.join(parts)}]", ""]
    radius = F(old[0]["safety_radius_m"])
    src += [
        f"def radius : Rat := {rat(radius)}",
        f"def clearance : Rat := ({MARGIN_MM}:Rat)/1000",
        "",
        "open Lean.Grind Std",
        "variable {K : Type} [Field K] [LE K] [LT K]",
        "  [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]",
        "",
    ]
    # R1's old and new permissions coincide, so each data/proof tree can be shared.
    certificates = {}
    for left, right in itertools.product(("old0", "new0"), ("old1", "new1")):
        name = f"{left}_{right}"
        key = (tuple(rows[left]), tuple(rows[right]))
        if key not in certificates:
            cert = "cert_" + name
            certificates[key] = cert
            table = [
                f"[{', '.join(tree(a, b, 2 * radius + F(MARGIN_MM, 1000)) for b in rows[right])}]"
                for a in rows[left]
            ]
            src += [
                f"private def {cert} : List (List Certificate) := [",
                "  " + ",\n  ".join(table) + "]",
                "",
            ]
        cert = certificates[key]
        src += [
            f"private theorem checked_{name} :",
            f"    checkRows {right} (radius + clearance) radius {left} {cert} = true := by decide +kernel",
            "",
            f"theorem {name} (e : Embedding K) {{a b p}} (ha : a ∈ {left}) (hb : b ∈ {right}) :",
            "    ¬ (Sweeps e a (radius + clearance) p ∧ Sweeps e b radius p) :=",
            f"  rows_sound e checked_{name} ha hb",
            "",
        ]
    src += ["end CorridorHandover", ""]
    return "\n".join(src)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("lean", type=Path)
    args = parser.parse_args()
    args.lean.write_text(render(json.loads(args.trace.read_text())))


if __name__ == "__main__":
    main()
