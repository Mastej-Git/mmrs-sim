"""Export the synthetic three-circle rewrite and first subsequent grant.

The checker supports quadratic pieces only. Higher-degree runtime paths are
rejected explicitly; the profile's full safety radius is certified unchanged.
"""
import contextlib
import io
import itertools
import math
from fractions import Fraction
from unittest.mock import patch

from control.NetSupervisor import NetSupervisor
from regression_fixture import DT, build_regression_supervisor


def rational(value):
    return Fraction(value)  # Rejects NaN and infinity; floats decode to their exact bit value.


def snapshot(sup):
    rows = {}
    for robot in sup.agvs:
        if not (math.isfinite(robot.radius) and math.isfinite(robot.safety_radius)
                and 0 < robot.radius <= robot.safety_radius):
            raise ValueError(f"invalid safety radius for robot {robot.id}")
        if len(robot.coord.lengths) != len(robot.path) or any(
                not math.isfinite(length) or length < 0 for length in robot.coord.lengths):
            raise ValueError(f"invalid path lengths for robot {robot.id}")
        start = (robot.state.current_curve_idx, robot.state.current_t)
        stage = sup.net_supervisor.stages[robot.id]
        route = sup.mmrs_net.routes[robot.id]
        horizon = route.horizon(stage)
        if horizon == math.inf and stage.acquired == len(route.acquisitions):
            end = (len(robot.path) - 1, 1)
        elif math.isfinite(horizon):
            end = robot.coord.locate(horizon)
        else:
            raise ValueError(f"invalid horizon for robot {robot.id}")
        if not (0 <= start[0] <= end[0] < len(robot.path)):
            raise ValueError("invalid permit indices")
        pieces = []
        for i in range(start[0], end[0] + 1):
            lo = rational(start[1]) if i == start[0] else Fraction(0)
            hi = rational(end[1]) if i == end[0] else Fraction(1)
            q = tuple(tuple(map(rational, p)) for p in robot.path[i])
            if len(q) != 3:
                raise ValueError(f"robot {robot.id} curve {i}: Lean checker requires degree 2, got {len(q) - 1}")
            if not (0 <= lo <= hi <= 1 and all(len(p) == 2 for p in q)):
                raise ValueError("invalid quadratic permit interval or coordinates")
            pieces.append((q, lo, hi))
        rows[robot.id] = (rational(robot.safety_radius), pieces)
    return rows


def replay():
    sup = build_regression_supervisor()
    events = []
    commit = sup.bypass.commit
    update = NetSupervisor.update

    def observe_commit(candidate):
        if candidate.robot_id != 0 or events:
            raise ValueError("expected robot 0's first route rewrite")
        before = snapshot(sup)
        commit(candidate)
        events.append(("rewrite", tick, before, snapshot(sup)))

    def observe_update(net):
        if len(events) != 1:
            return update(net)
        before = snapshot(sup)
        acquired = net.stages[0].acquired
        update(net)
        if net.stages[0].acquired != acquired:
            if net.stages[0].acquired != acquired + 1:
                raise ValueError("expected one grant")
            events.append(("grant", tick, before, snapshot(sup)))

    with patch.object(sup.bypass, "commit", observe_commit), patch.object(NetSupervisor, "update", observe_update):
        for tick in range(12000):
            sup.step_all(DT)
            if len(events) == 2:
                break
    observed = [(name, tick) for name, tick, _, _ in events]
    if observed != [("rewrite", 71), ("grant", 79)]:
        raise ValueError(f"the observed transitions differ from the pinned fixture: {observed}")
    return events


def mix(t, a, b):
    return (1-t)*a + t*b


def projected_controls(piece, direction):
    q, lo, hi = piece
    x, y = direction
    a, b, c = [x*px + y*py for px, py in q]

    def blossom(s, t):
        return mix(t, mix(s, a, b), mix(s, b, c))

    return blossom(lo, lo), blossom(lo, hi), blossom(hi, hi)


def witness_directions(left, right, radius_sum):
    """Suggest a small list of separating normals. Lean rechecks every piece pair."""
    axes = [(1, 0, 1), (0, 1, 1), (3, 4, 5), (4, 3, 5), (5, 12, 13), (12, 5, 13), (7, 24, 25), (24, 7, 25)]
    remaining = set(itertools.product(left, right))
    result = []
    for dx, dy, n in axes:
        for sx, sy in itertools.product((1, -1), repeat=2):
            d = (Fraction(sx*dx, n), Fraction(sy*dy, n))
            passed = {(a, b) for a, b in remaining
                      if max(projected_controls(a, d)) + radius_sum < min(projected_controls(b, d))}
            if passed:
                result.append(d)
                remaining -= passed
            if not remaining:
                return result
    raise ValueError(f"no separation witness for {len(remaining)} curve pairs")


def validate_partition(piece, parts):
    """Require an ordered, gap-free cover with the same parent and endpoints."""
    parent, lo, hi = piece
    endpoint = lo
    if not parts:
        raise ValueError("empty interval partition")
    for q, start, stop in parts:
        if q != parent or start != endpoint or not start <= stop <= hi:
            raise ValueError("partition changes the parent or leaves a gap, overlap or extension")
        endpoint = stop
    if endpoint != hi:
        raise ValueError("partition omits part of the permitted interval")


def refine_permits(before, after):
    """Tighten conservative control hulls without removing any permitted point.

    An exact midpoint partitions [lo, hi] into [lo, mid] and [mid, hi] on the
    same parent quadratic. Refine both snapshots consistently when necessary;
    a missing certificate after four rounds is an explicit export failure.
    """
    for depth in range(5):
        split = set()
        for i, j in itertools.combinations(sorted(before), 2):
            left = dict.fromkeys(before[i][1] + after[i][1])
            right = dict.fromkeys(before[j][1] + after[j][1])
            radius_sum = before[i][0] + before[j][0]
            for a, b in itertools.product(left, right):
                try:
                    witness_directions([a], [b], radius_sum)
                except ValueError:
                    split.update((a, b))
        if not split:
            return before, after
        if depth == 4:
            raise ValueError("no geometric certificate after four exact interval refinements")

        def refined(rows):
            result = {}
            for robot, (radius, pieces) in rows.items():
                new_pieces = []
                for piece in pieces:
                    q, lo, hi = piece
                    if piece in split and lo < hi:
                        mid = (lo + hi) / 2
                        parts = [(q, lo, mid), (q, mid, hi)]
                        validate_partition(piece, parts)
                        new_pieces.extend(parts)
                    else:
                        new_pieces.append(piece)
                result[robot] = (radius, new_pieces)
            return result

        before, after = refined(before), refined(after)


def lean_rat(q):
    return str(q.numerator) if q.denominator == 1 else f"({q.numerator}/{q.denominator})"


def point(p):
    return f"⟨{lean_rat(p[0])}, {lean_rat(p[1])}⟩"


def render(events):
    # Reuse the current-runtime controls across robots, snapshots and segments.
    # Only exact midpoint subdivision adds endpoints to the captured intervals.
    curves = {}
    lines = ["-- Generated by scripts/export_permits.py from fixtures/three_circles_regression.yaml.",
             "-- Synthetic profile; radius is the current profile's full safety_radius.",
             "-- Exact rational subdivision preserves each complete closed permit interval.",
             "import PermitGeometry", "", "namespace ThreeCirclesPermits", "open PermitGeometry", ""]
    cases = []
    for name, tick, before, after in events:
        if set(before) != {0, 1, 2} or set(after) != set(before):
            raise ValueError("incomplete fleet")
        if any(after[i][0] != before[i][0] for i in before):
            raise ValueError("radius changed at handover")
        before, after = refine_permits(before, after)
        cases.append(f"-- Start of tick {tick}, dt = {DT} s.")
        for i, (radius, old) in before.items():
            new = after[i][1]

            def pieces(items):
                parts = []
                for q, lo, hi in items:
                    if q not in curves:
                        curves[q] = f"q{len(curves)}"
                        lines.append(f"private def {curves[q]} : Quad Rat := ⟨{', '.join(map(point, q))}⟩")
                    parts.append(f"⟨{curves[q]}, {lean_rat(lo)}, {lean_rat(hi)}⟩")
                return "[" + ", ".join(parts) + "]"

            cases.extend([f"def {name}{i} : Permit where", f"  before := {pieces(old)}",
                          f"  after := {pieces(new)}", f"  radius := {lean_rat(radius)}", ""])
        for i, j in itertools.combinations(sorted(before), 2):
            dirs = witness_directions(before[i][1] + after[i][1], before[j][1] + after[j][1],
                                      before[i][0] + before[j][0])
            cases.extend([f"theorem {name}{i}{j} : checkPermits [{', '.join(map(point, dirs))}]",
                          f"    {name}{i} {name}{j} = true := by decide +kernel", ""])
    cases.extend(["open Lean.Grind Std", "variable {K : Type} [Field K] [LE K] [LT K]",
                  "  [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]", ""])
    for name in ("rewrite", "grant"):
        cases.extend([f"theorem {name}_separated (e : Embedding K) :",
                      f"    ThreeSeparated e {name}0 {name}1 {name}2 :=",
                      f"  threeSeparated_of_checks e {name}01 {name}02 {name}12", ""])
    print("\n".join(lines + [""] + cases + ["end ThreeCirclesPermits"]))


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        data = replay()
    render(data)
