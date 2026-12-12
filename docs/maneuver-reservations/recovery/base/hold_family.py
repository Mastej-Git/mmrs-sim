"""Enumerate every hold set in small instances of the horizontal/vertical construction.

    python3 suite/hold_family.py > hold-family.json

Coordinates are integers in metres. Each permit sweeps a closed radius-1/4 disc
along one segment, including both endpoints. A hold occupies the start disc.
The enumeration computes arcs from the geometry before testing any formulas.
"""

import json
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from itertools import combinations, permutations, product


@dataclass(frozen=True)
class Robot:
    start: tuple[int, int]
    old: tuple[int, int]
    new: tuple[int, int]


def build_family(k, q):
    """Return each robot's common start and its two permit endpoints."""
    if k < 1 or q < 3:
        raise ValueError('the construction requires k >= 1 and q >= 3')
    robots = {}
    for j in range(k + 1):
        z = 3 * j
        robots[f'A{j}'] = Robot((z, z), (z + 5, z), (z, z + 4))
        if j < k:
            p = z + 4
            robots[f'X{j}'] = Robot((p, p), (z, p), (p, z))
        for t in range(1, q):
            x, y = z + 4 + t, z - t
            right = x + 1 if t < q - 1 else x
            robots[f'B{j}_{t}'] = Robot((x, y), (right, y), (x, y + 1))
    return robots


def overlap(a, b, c, d):
    """Check two axis-aligned closed segments thickened by a quarter metre."""
    if (a[0] != b[0] and a[1] != b[1]) or (c[0] != d[0] and c[1] != d[1]):
        raise ValueError('non-axis-aligned permit')
    squared = 0
    for u, v, w, z in zip(a, b, c, d):
        gap = max(0, min(w, z) - max(u, v), min(u, v) - max(w, z))
        squared += gap * gap
    return 4 * squared <= 1


def arcs(robots):
    """Verify endpoint separation and return old-to-new intersections."""
    edges = set()
    for i, j in combinations(robots, 2):
        a, b = robots[i], robots[j]
        if (overlap(a.start, a.old, b.start, b.old) or
                overlap(a.start, a.new, b.start, b.new)):
            raise ValueError(f'overlapping endpoint fleet for {i}, {j}')
    # A start disc is a subset of both permits. Endpoint separation therefore
    # already excludes contact of a hold with either permit of another robot.
    for i, j in permutations(robots, 2):
        a, b = robots[i], robots[j]
        if overlap(a.start, a.old, b.start, b.new):
            edges.add((i, j))
    return edges


def schedule(robots, edges, holds):
    """Earliest one-based (leave, activate) rounds, or None for a cycle."""
    # A plain robot name stands for leaving the old permit. Only a held robot
    # needs a second vertex, strictly later, for its activation.
    activate = {i: (i, 'activate') if i in holds else i for i in robots}
    predecessors = {i: set() for i in robots}
    for i in holds:
        predecessors[activate[i]] = {i}
    for i, j in edges:
        predecessors[activate[j]].add(i)
    rounds = {}
    try:
        for v in TopologicalSorter(predecessors).static_order():
            rounds[v] = 1 + max((rounds[u] for u in predecessors[v]), default=0)
    except CycleError:
        return None
    return {i: (rounds[i], rounds[activate[i]]) for i in robots}


def expected_arcs(k, q):
    edges = set()
    for j in range(k + 1):
        arm = [f'A{j}'] + [f'B{j}_{t}' for t in range(1, q)]
        edges.update(zip(arm, arm[1:]))
        for i in range(max(0, j - 1), min(k, j + 1)):
            edges.add((f'X{i}', arm[0]))
            edges.add((arm[0], f'X{i}'))
    return edges


def enumerate_case(k, q):
    robots = build_family(k, q)
    edges = arcs(robots)
    minimum_breaks = []
    joint = []
    extending = []
    counts = []
    for size in range(len(robots) + 1):
        acyclic = feasible = 0
        for subset in combinations(robots, size):
            holds = frozenset(subset)
            assignment = schedule(robots, edges, holds)
            if assignment is None:
                continue
            acyclic += 1
            if not minimum_breaks or size == len(minimum_breaks[0]):
                minimum_breaks.append(holds)
            if max(end for _, end in assignment.values()) > q:
                continue
            feasible += 1
            if not joint or size == len(joint[0]):
                joint.append(holds)
            if (not extending or size == len(extending[0])) and any(b <= holds for b in minimum_breaks):
                extending.append(holds)
        counts.append([size, acyclic, feasible])

    # The formulas enter only after the exhaustive search.
    predicted = expected_arcs(k, q)
    if edges != predicted:
        raise ValueError(f'k={k}, q={q}, unexpected or missing arcs {edges ^ predicted}')
    if minimum_breaks != [frozenset(f'X{i}' for i in range(k))]:
        raise ValueError('unexpected minimum feedback set')
    if joint != [frozenset(f'A{j}' for j in range(k + 1))]:
        raise ValueError('unexpected joint optimum')
    if len(extending[0]) != 2 * k + 1:
        raise ValueError('unexpected minimum extension')

    def describe(choices):
        held = choices[0]
        assignment = schedule(robots, edges, held)
        return {'size': len(held), 'solutions': len(choices), 'example': sorted(held),
                'rounds': max(end for _, end in assignment.values())}

    return {'k': k, 'q': q, 'robots': len(robots), 'arcs': len(edges), 'subsets': 2**len(robots),
            'minimum_feedback_set': describe(minimum_breaks), 'joint_optimum': describe(joint),
            'best_extension_of_minimum_feedback_set': describe(extending), 'by_size': counts}


def check_smallest_case():
    """Cross-check the split graph against every round assignment for k=1, q=3."""
    robots = build_family(1, 3)
    edges = arcs(robots)
    labels = [(a, b) for a in range(1, 4) for b in range(a, 4)]
    valid = 0
    feasible = set()
    for row in product(labels, repeat=len(robots)):
        times = dict(zip(robots, row))
        if all(times[i][0] < times[j][1] for i, j in edges):
            valid += 1
            feasible.add(frozenset(i for i, (a, b) in times.items() if a < b))
    for size in range(len(robots) + 1):
        for subset in combinations(robots, size):
            plan = schedule(robots, edges, subset)
            fits = plan is not None and max(end for _, end in plan.values()) <= 3
            if fits != (frozenset(subset) in feasible):
                raise ValueError(f'round enumeration disagrees for {subset}')
    return {'k': 1, 'q': 3, 'assignments': len(labels)**len(robots),
            'valid_assignments': valid, 'feasible_hold_sets': len(feasible)}


def main():
    cases = [(1, 3), (2, 3), (3, 3), (1, 4), (2, 4), (1, 5)]
    results = [enumerate_case(k, q) for k, q in cases]
    for k in range(1, 11):
        for q in range(3, 11):
            robots = build_family(k, q)
            edges = arcs(robots)
            if edges != expected_arcs(k, q):
                raise ValueError(f'geometric edge mismatch for k={k}, q={q}')
            for name, robot in robots.items():
                neighbours = {j for i, j in edges if i == name} | {i for i, j in edges if j == name}
                if len(neighbours) > 3 or abs(robot.old[0] - robot.start[0]) > 5 or abs(robot.new[1] - robot.start[1]) > 5:
                    raise ValueError(f'failure of local bounds at {name}')
    print(json.dumps({'radius_m': '1/4', 'geometry_checked_inclusive': {'k': [1, 10], 'q': [3, 10]},
                      'direct_round_enumeration': check_smallest_case(),
                      'hold_subsets_tested': sum(row['subsets'] for row in results),
                      'by_size_columns': ['holds', 'acyclic', 'within_q_rounds'],
                      'cases': results}, indent=2))


if __name__ == '__main__':
    main()
