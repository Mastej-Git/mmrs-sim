"""Check two proposed route permissions on the recorded three-circle geometry.

Run with Python 3.10+ and the standard library. The earlier simulator stored
binaries for coordinates and used a piecewise-linear path coordinate in t.
Convert each exported binary float to its exact rational value. Each negative
intersection claim is certified by strict separation of control boxes on a
finite collection of restricted quadratic Bezier pieces.
"""
import json
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACE = HERE / "three-circles-route.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rational_curve(curve):
    return tuple(tuple(Fraction(v) for v in point) for point in curve)


def midpoint(a, b):
    return tuple((u + v) / 2 for u, v in zip(a, b))


def halves(curve):
    p, q, r = curve
    a, b = midpoint(p, q), midpoint(q, r)
    m = midpoint(a, b)
    return (p, a, m), (m, b, r)


def bounds(curve):
    return tuple((min(axis), max(axis)) for axis in zip(*curve))


def box_gap2(a, b):
    return sum(max(0, l - q, p - h) ** 2 for (l, h), (p, q) in zip(a, b))


def certify(a, b, depth=0):
    ba, bb = bounds(a), bounds(b)
    if box_gap2(ba, bb) > 1:
        return 1
    require(depth < 24, "no strict one-metre certificate")
    if max(h-l for l,h in ba) >= max(h-l for l,h in bb):
        return sum(certify(c, b, depth+1) for c in halves(a))
    return sum(certify(a, c, depth+1) for c in halves(b))


def main():
    record = json.loads(TRACE.read_text())
    paths = {i: [rational_curve(c) for c in p] for i, p in record["initial_paths"].items()}
    [commit] = record["commits"]
    a, b, c = commit["before"]
    require(commit["time"] == 3.5 and commit["robot"] == 0, "unexpected event")
    require(a["robot"] == 0 and b["robot"] == 1 and c["robot"] == 2, "unexpected robot order")
    require(commit["old_start_param"][0] == 0 and commit["old_end_param"][0] == 2,
            "nominal segment must contain all of piece 1 (zero-based)")
    require(c["curve"] < 4 and c["horizon"] == "route_end", "robot 2 witness unavailable")
    old_point = halves(paths["0"][1])[0][-1]
    allowed_point = halves(paths["2"][4])[0][-1]
    gap2 = sum((x-y)**2 for x, y in zip(old_point, allowed_point))
    require(gap2 < Fraction(351,1000)**2, "nominal witness failed")
    a_lengths = [Fraction(x) for x in record["initial_lengths"]["0"]]
    require(Fraction(a["horizon"]) < a_lengths[0] + a_lengths[1]/2,
            "nominal witness appears already permitted")

    # Robot 1's entire live permission lies on original pieces 1 and 2.
    # Testing both complete pieces is conservative. For robot 2 we use its
    # entire original route; this includes its remaining grant to the goal.
    b_lengths = [Fraction(x) for x in record["initial_lengths"]["1"]]
    require(b["curve"] == 1 and b_lengths[0] <= Fraction(b["s"]) <= Fraction(b["horizon"])
            < sum(b_lengths[:3]), "robot 1 permission exceeds its two-piece cover")
    require(all(i["horizon"] == j["horizon"] for i,j in zip(commit["before"][1:], commit["after"][1:])),
            "foreign horizon changed at reroute")
    detour = [rational_curve(piece) for piece in commit["curves"]]
    require(len(detour) == 6 and
            commit["new_path"][1:7] == commit["curves"], "unexpected replacement")
    covered = paths["1"][1:3] + paths["2"]
    leaves = sum(certify(p,q) for p in detour for q in covered)
    print("Nominal witness, midpoint of R0 piece 2 and R2 piece 5 (one-based)")
    print(tuple(map(float,old_point)), tuple(map(float,allowed_point)))
    print("Squared centre distance < (351 mm)^2; witness beyond outgoing R0 grant")
    print(f"All {len(detour)*len(covered)} detour/foreign piece pairs > 1 m ({leaves} box pairs)")


if __name__ == "__main__":
    main()
