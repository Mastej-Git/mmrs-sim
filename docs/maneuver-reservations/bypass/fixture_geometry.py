"""Conservative full-stage and grid covers for the two-vehicle workstation fixture."""

from fractions import Fraction
from itertools import combinations, product
from math import ceil, floor

ROUTES = {
    "A": [(-1.0, 0.0), (0.0, 0.0), (2.0, 0.0), (3.8, 0.0), (5.0, 0.0)],
    "B": [(2.0, -4.0), (2.0, -1.7), (2.0, 0.35), (2.0, 1.8), (2.0, 3.0)],
}
NOMINAL = {name: [[p, q] for p, q in zip(route, route[1:])] for name, route in ROUTES.items()}
RECONNECT = 2
PITCH = Fraction(1, 2)
SCALE = 1_000_000
# Enclose the binary as well as decimal representations of radius + tracking tolerance.
RADIUS = ceil((Fraction(0.17) + Fraction(0.05)) * SCALE)
DEPTH = 5


def midpoint(a, b):
    return tuple((x + y) / 2 for x, y in zip(a, b))


def boxes(curve, depth):
    if not depth or len(curve) == 2:
        yield tuple((floor(min(axis) * SCALE), ceil(max(axis) * SCALE)) for axis in zip(*curve))
        return
    a, b, c = curve
    ab, bc = midpoint(a, b), midpoint(b, c)
    m = midpoint(ab, bc)
    yield from boxes((a, ab, m), depth - 1)
    yield from boxes((m, bc, c), depth - 1)


def enclosure(pieces):
    return [
        box for curve in pieces for box in boxes([tuple(map(Fraction, p)) for p in curve], DEPTH)
    ]


def distance2(a, b):
    return sum(
        max(0, low1 - high2, low2 - high1) ** 2 for (low1, high1), (low2, high2) in zip(a, b)
    )


def meet(a, b):
    return any(distance2(p, q) <= (2 * RADIUS) ** 2 for p in a for q in b)


def build_certificate(pieces, paths=NOMINAL, reconnect=RECONNECT, *, robot="A"):
    nominal = {
        f"{name}{k}": enclosure([curve])
        for name, path in paths.items()
        for k, curve in enumerate(path)
    }
    tokens = {stage: [] for stage in nominal}
    for left, right in combinations(paths, 2):
        for i in range(len(paths[left])):
            for j in range(len(paths[right])):
                p, q = f"{left}{i}", f"{right}{j}"
                if meet(nominal[p], nominal[q]):
                    rid = f"{p}:{q}"
                    tokens[p].append(rid)
                    tokens[q].append(rid)
    detour = enclosure(pieces)
    foreign = [f"{owner}{i}" for owner, path in paths.items() if owner != robot for i in range(len(path))]
    guards = sorted(stage for stage in foreign if meet(detour, nominal[stage]))
    # Closed grid cells: include either neighbour of an exact grid-line contact.
    zones = set()
    pitch = int(PITCH * SCALE)
    for box in detour:
        ranges = [range((lo - RADIUS) // pitch - 1, (hi + RADIUS) // pitch + 1) for lo, hi in box]
        for x, y in product(*ranges):
            cell = ((x * pitch, (x + 1) * pitch), (y * pitch, (y + 1) * pitch))
            if distance2(box, cell) <= RADIUS**2:
                zones.add((x, y))
    universe = list(product(range(-5, 13), range(-10, 9)))
    if not zones.issubset(universe):
        raise ValueError("maneuver outside fixed workspace grid")
    return dict(
        nominal=paths,
        maneuver=pieces,
        reconnect=reconnect,
        static_resources=tokens,
        foreign_guard_stages=guards,
        grid_pitch_m=float(PITCH),
        zone_cells=sorted(zones),
        grid_index_ranges=[[-5, 12], [-10, 8]],
        rounding_scale=SCALE,
        rounded_radius_units=RADIUS,
        subdivision_depth=DEPTH,
    )


def make_kernel_model(k, geometry):
    routes = {
        name: tuple(
            k.Stage(f"{name}{i}", name, frozenset(geometry["static_resources"][f"{name}{i}"]))
            for i in range(len(path))
        )
        for name, path in geometry["nominal"].items()
    }
    xy_ranges = [range(lo, hi + 1) for lo, hi in geometry["grid_index_ranges"]]
    model = k.Model(routes, frozenset(f"{x},{y}" for x, y in product(*xy_ranges)))
    hits = frozenset(geometry["foreign_guard_stages"])
    reconnect = geometry["reconnect"]
    nominal = model.stage("A", reconnect).cover | {k.Token.guard(s) for s in hits}
    zones = frozenset(k.Token.zone(f"{x},{y}") for x, y in geometry["zone_cells"])
    return model, k.Maneuver("A", reconnect, nominal, zones, hits)
