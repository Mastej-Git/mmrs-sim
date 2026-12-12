"""Conservative guards and closed 1 m grid cells for the recorded local bypass.

Each original quadratic piece is one nominal stage in this worked discretisation.
A child curve is enclosed by an outward-rounded control box (micrometre units).
Any intersecting tubes have a candidate pair of boxes within the summed radii.
The script also searches for dyadic centre points witnessing actual guard hits.
"""
import json
from fractions import Fraction
from itertools import product
from math import ceil, floor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCALE = 1_000_000
DEPTH = 5


def midpoint(p, q):
    return tuple((a + b) / 2 for a, b in zip(p, q))


def children(p, q, r, depth):
    if depth == 0:
        yield (p, q, r)
        return
    a, b = midpoint(p, q), midpoint(q, r)
    c = midpoint(a, b)
    yield from children(p, a, c, depth - 1)
    yield from children(c, b, r, depth - 1)


def enclosures(polygons):
    boxes, samples = [], []
    for polygon in polygons:
        points = [tuple(Fraction(v) for v in p) for p in polygon]
        for child in children(*points, DEPTH):
            box = tuple((floor(min(axis) * SCALE), ceil(max(axis) * SCALE))
                        for axis in zip(*child))
            boxes.append(box)
            samples.append(child[0])
        samples.append(points[-1])
    return boxes, samples


def distance2(a, b):
    return sum(max(0, lo - hi2, lo2 - hi) ** 2 for (lo, hi), (lo2, hi2) in zip(a, b))


def nearby_cells(boxes, radius):
    cells = set()
    for box in boxes:
        spans = [range((lo-radius)//SCALE-1, (hi+radius)//SCALE+1) for lo, hi in box]
        for cell in product(*spans):
            tile = tuple((v*SCALE, (v+1)*SCALE) for v in cell)
            if distance2(box, tile) <= radius**2:
                cells.add(cell)
    return sorted(cells)


def classify(own, stages, radii, robot):
    boxes, points = own
    hits = []
    for (key, j), (other_boxes, other_points) in stages.items():
        separation = ceil(radii[robot] * SCALE) + ceil(radii[key] * SCALE)
        if all(distance2(b1, b2) > separation**2 for b1 in boxes for b2 in other_boxes):
            continue
        summed2 = (radii[robot] + radii[key])**2
        witness = next(((u, v) for u, p in enumerate(points) for v, q in enumerate(other_points)
                        if sum((a-b)**2 for a,b in zip(p,q)) <= summed2), None)
        hits.append({"foreign_robot":key, "piece_zero_based":j, "witness_sample_indices":witness})
    return hits


def main():
    source = json.loads((HERE / "three_circles.json").read_text())
    commit, = source["commits"]
    robot = str(commit["robot"])
    boxes, points = enclosures(commit["curves"])
    stages = {(key, j): enclosures([curve]) for key, path in source["initial_paths"].items()
              if key != robot for j, curve in enumerate(path)}
    reconnect = commit["old_end_param"][0]
    reconnect_enclosure = enclosures([source["initial_paths"][robot][reconnect]])
    results = []
    for margin_mm in (0, 8, 20, 40, 80):
        margin = Fraction(margin_mm,1000)
        radii = {key: Fraction(radius) + margin for key, radius in source["radii"].items()}
        reached = classify((boxes,points), stages, radii, robot)
        reconnect_conflicts = classify(reconnect_enclosure, stages, radii, robot)
        cells = nearby_cells(boxes,ceil(radii[robot]*SCALE))
        results.append({"margin_mm":margin_mm,"foreign_guards":reached,"reconnect_conflicts":reconnect_conflicts,"zone_cells":cells})
    # A geometric example may have non-private endpoint stages at this resolution.
    margin = Fraction(1, 50)
    radii = {key: Fraction(radius) + margin for key, radius in source["radii"].items()}
    endpoints = []
    for key, path in source["initial_paths"].items():
        foreign = {(other, j): enclosures([curve])
                   for other, curves in source["initial_paths"].items() if other != key
                   for j, curve in enumerate(curves)}
        for j in (0, len(path) - 1):
            hits = classify(enclosures([path[j]]), foreign, radii, key)
            endpoints.append({"robot":key, "piece_zero_based":j, "foreign_stages":hits})
    print(json.dumps({"endpoint_stage_conflicts_at_20mm":endpoints,"subdivision_depth":DEPTH,"grid_pitch_m":1,"source_time_s":commit["time"],
                      "reconnect_piece_zero_based":commit["old_end_param"][0],"cases":results},indent=2))


if __name__ == "__main__":
    main()
