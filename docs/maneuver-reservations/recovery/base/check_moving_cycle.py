"""Independently replay the moving seven-robot experiment, using the standard library."""
import argparse
import gzip
import json
import math
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, permutations, product
from pathlib import Path


HERE = Path(__file__).resolve().parent
REVISION = "31d5c1541735beeec57b5bbb35cafcefd47428ab"
EPS = 1e-8  # metres, metres per second, or seconds, depending on the comparison
EXPECTED_EDGES = {
    ("A0", "X"), ("X", "A0"), ("A1", "X"), ("X", "A1"),
    ("A0", "C0"), ("C0", "D0"), ("A1", "C1"), ("C1", "D1"),
}
CHOICES = {frozenset(("A0", "A1"))}
CHOICES.update(frozenset(("X", left, right))
               for left, right in product(("A0", "C0"), ("A1", "C1")))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(a, b):
    return abs(a - b) <= EPS


def mix(a, b, t):
    return tuple(p + t * (q - p) for p, q in zip(a, b, strict=True))


def midpoint(a, b):
    return tuple((x + y) / 2 for x, y in zip(a, b, strict=True))


def cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def point_segment(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    denom = dx * dx + dy * dy
    if denom == 0:
        return math.dist(a, p)
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / denom
    t = max(0, min(1, t))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def segment_distance(a, b, c, d):
    # With a strict crossing all four endpoint distances can be positive.
    if cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0:
        return 0.0
    return min(point_segment(a, c, d), point_segment(b, c, d),
               point_segment(c, a, b), point_segment(d, a, b))


def chords(curve):
    """Approximate with chords, each carrying a bound valid at equal parameter."""
    if len(curve) == 2:
        yield curve[0], curve[-1], 0.0
        return
    degree = len(curve) - 1
    require(degree >= 2, "empty curve")
    start, end = curve[0], curve[-1]
    # Elevate the chord to the same degree. The difference curve stays in
    # the convex hull of all coefficient differences.
    error = max(math.dist(point, mix(start, end, j / degree)) for j, point in enumerate(curve))
    if error <= 1e-3:
        yield start, end, error
    else:
        levels = [curve]
        while len(levels[-1]) > 1:
            levels.append([midpoint(p, q) for p, q in zip(levels[-1], levels[-1][1:])])
        yield from chords([row[0] for row in levels])
        yield from chords([row[-1] for row in reversed(levels)])


def suffix_chords(curves, offer_s):
    # Each old and new route has a straight first leg. Its coordinate agrees
    # with physical distance up to and beyond the offer and the common hold.
    start, end = curves[0]
    length = math.dist(start, end)
    require(0 <= offer_s < length, "offer outside first straight leg")
    ratio = offer_s / length
    point = tuple(a + ratio * (b - a) for a, b in zip(start, end, strict=True))
    for before, after in zip(curves, curves[1:]):
        require(math.dist(before[-1], after[0]) < EPS, "disconnected route")
    yield point, end, 0.0
    for curve in curves[1:]:
        yield from chords(curve)


def relation(first, second, diameter):
    lower, upper = math.inf, math.inf
    for (a, b, e), (c, d, f) in product(first, second):
        distance = segment_distance(a, b, c, d)
        lower = min(lower, distance - e - f)
        upper = min(upper, distance + e + f)
    if upper < diameter - EPS:
        return True
    require(lower > diameter + EPS, "unresolved pair of swept paths")
    return False


def enumerate_schedules(names, edges):
    """Enumerate all six round pairs independently for every robot."""
    rounds = tuple(combinations_with_replacement(range(1, 4), 2))
    index = {name: i for i, name in enumerate(names)}
    indexed_edges = [(index[i], index[j]) for i, j in edges]
    feasible = {}
    for trial in product(rounds, repeat=len(names)):
        if all(trial[i][0] < trial[j][1] for i, j in indexed_edges):
            held = frozenset(names[i] for i, (leave, adopt) in enumerate(trial) if leave < adopt)
            feasible.setdefault(held, set()).add(trial)
    require(sum(map(len, feasible.values())) == 4160 and len(feasible) == 52,
            "unexpected number of feasible assignments")
    smallest = min(map(len, feasible))
    joint = {group for group in feasible if len(group) == smallest}
    require(joint == {frozenset(("A0", "A1"))}, "joint optimum")
    # Removing a single vertex meets both two-cycles exactly when it is X.
    mutual = {(i, j) for i, j in edges if (j, i) in edges}
    cycle_breakers = [name for name in names if all(name in pair for pair in mutual)]
    require(cycle_breakers == ["X"], "minimum feedback set")
    cycle_cost = min(len(group) for group in feasible if "X" in group)
    extending = {group for group in feasible if len(group) == cycle_cost and "X" in group}
    require(cycle_cost == 3 and joint | extending == CHOICES, "cycle-first optima")
    return feasible


def stopping_distance(speed, step, accel):
    distance = 0.0
    while speed > 0:
        next_speed = max(0, speed - accel * step)
        distance += step * (speed + next_speed) / 2
        speed = next_speed
    return distance


def trimmed_paths(layout, names, state, diameter):
    regions = {}
    basis = {}
    for name in names:
        robot = layout[name]
        old, new = robot["old"], robot["new"]
        (start, end), (new_start, new_end) = old[0], new[0]
        require(math.dist(start, new_start) < EPS, "mismatched route starts")
        direction = tuple((b - a) / math.dist(start, end) for a, b in zip(start, end, strict=True))
        offer_s = state[name][0]
        hold = robot["hold_horizon_m"]
        require(offer_s <= hold < min(math.dist(start, end), math.dist(start, new_end)) + EPS,
                "hold ends outside shared first leg")
        require(abs(direction[0]) < EPS and direction[1] * (new_end[1] - start[1]) > 0,
                "old and new approaches must align vertically")
        distances = [(point[1] - start[1]) * direction[1] for part in new for point in part]
        require(all(abs(point[0] - start[0]) < EPS for part in new for point in part)
                and distances == sorted(distances), "incoming route changes direction")
        floor = [start[0], start[1] + direction[1] * offer_s]
        halt = [start[0], start[1] + direction[1] * hold]
        regions[(name, "old")] = list(suffix_chords(old, offer_s))
        regions[(name, "new")] = list(suffix_chords(new, offer_s))
        regions[(name, "hold")] = [(floor, halt, 0.0)]
        basis[name] = (start, direction[1], math.dist(start, end), distances[-1], hold)
    intersects = {}
    for i, j in permutations(names, 2):
        for left, right in product(("old", "new", "hold"), repeat=2):
            intersects[(i, left, j, right)] = relation(regions[(i, left)], regions[(j, right)], diameter)
    edges = {(i, j) for i, j in permutations(names, 2) if intersects[i, "old", j, "new"]}
    require(edges == EXPECTED_EDGES, f"extra or absent mixed intersections {edges ^ EXPECTED_EDGES}")
    for i, j in combinations(names, 2):
        for left, right in product(("old", "new", "hold"), repeat=2):
            if (left, right) not in (("old", "new"), ("new", "old")):
                require(not intersects[i, left, j, right], "nonseparated endpoint or hold region")
    return basis, intersects


def check_round_mixtures(names, holds, rounds, intersects):
    current = {i: "old" for i in names}
    for r in range(1, 4):
        choices = {}
        for i in names:
            leave, adopt = rounds[i]
            target = "new" if adopt == r else "hold" if i in holds and leave == r else current[i]
            choices[i] = {current[i], target}
            current[i] = target
        # The two permissions can change independently within the round.
        for i, j in combinations(names, 2):
            for left, right in product(choices[i], choices[j]):
                require(not intersects[i, left, j, right], f"mixed intersection in round {r}: {i}, {j}")
    require(set(current.values()) == {"new"}, "incomplete schedule")


def bezier(curve, t):
    degree = len(curve) - 1
    weights = [math.comb(degree, j) * t**j * (1-t)**(degree-j) for j in range(degree+1)]
    return tuple(sum(w * point[i] for point, w in zip(curve, weights, strict=True)) for i in range(2))


def derivative(curve):
    n = len(curve) - 1
    return [tuple(n*(q[i]-p[i]) for i in range(2)) for p, q in zip(curve, curve[1:])]


def arc_increment(curve, low, high):
    velocity = derivative(curve)
    parts = 4
    values = [math.hypot(*bezier(velocity, low+(high-low)*j/parts)) for j in range(parts+1)]
    return (high-low) * (values[0]+values[-1]+4*(values[1]+values[3])+2*values[2]) / (3*parts)


def length_table(curve):
    if len(curve) == 2:
        return [0, math.dist(*curve)]
    steps = 128
    cumulative = [0.0]
    for j in range(steps):
        cumulative.append(cumulative[-1]+arc_increment(curve,j/steps,(j+1)/steps))
    return cumulative


def curve_length(curve):
    return length_table(curve)[-1]


def motion(run, names, layout, basis, physical_radius, vmax, accel):
    dt = run["dt_s"]
    starting_time, initial = run["trace"][0]
    require(starting_time == 0 and len(initial) == len(names), "initial record")
    for name, robot in zip(names, initial, strict=True):
        s, v, x, y, _, mode = robot
        require(near(s, 0) and near(v, 0) and mode == "old"
                and math.dist(basis[name][0], (x, y)) <= EPS, "initial state")
    previous = initial
    arrival = {}
    stopped = {}
    minimum_gap = math.inf
    peak = 0.0
    peak_speed = 0.0
    old_lengths = {name: sum(curve_length(c) for c in layout[name]["old"]) for name in names}
    for step, (t, fleet) in enumerate(run["trace"][1:], 1):
        require(near(t, step * dt), "missing or irregular step")
        ranges = []
        for name, old, row in zip(names, previous, fleet, strict=True):
            s, u, x, y, horizon, mode = row
            s0, v = old[:2]
            start, sign, first_end, new_length, hold = basis[name]
            require(mode in ("old", "new", "hold"), "unknown command")
            require(-EPS <= u <= vmax + EPS and abs(u - v) <= accel * dt + EPS,
                    f"{name} speed or acceleration at {t}")
            require(abs(s - s0 - (u + v) * dt / 2) <= EPS, f"{name} displacement at {t}")
            require(abs(x - start[0]) <= EPS and abs(y - start[1] - sign * s) <= EPS,
                    f"{name} pose disagrees with straight travel at {t}")
            if mode != "new":
                require(s <= first_end + EPS, f"{name} would enter an unmodelled curve before switching")
            if mode == "old":
                require(near(horizon, old_lengths[name]), "outgoing horizon")
            if mode == "new":
                require(near(horizon, new_length), "incoming horizon")
            if mode == "hold":
                require(horizon <= hold + EPS, "braking limit leaves common hold")
            require(s + stopping_distance(u, dt, accel) <= horizon + EPS, f"{name} cannot stop at its horizon")
            if mode == "new" and near(s, new_length) and u <= EPS:
                arrival.setdefault(name, t)
            if v > EPS and u <= EPS and name not in arrival:
                stopped.setdefault(name, []).append(t)
            peak = max(peak, abs(u - v) / dt)
            peak_speed = max(peak_speed, u)
            ranges.append((start[0], min(y, old[3]), max(y, old[3])))
        # Travel is monotone on straight vertical lines. Bounding independent
        # progress on each subsegment encloses every simultaneous motion.
        for (x1, lo1, hi1), (x2, lo2, hi2) in combinations(ranges, 2):
            distance = math.hypot(x1-x2, max(0, lo1-hi2, lo2-hi1))
            minimum_gap = min(minimum_gap, distance - 2 * physical_radius)
        previous = fleet
    require(minimum_gap > EPS, "possible overlap between samples")
    return {"minimum_gap_m": minimum_gap, "peak_accel_m_s2": peak, "peak_speed_m_s": peak_speed,
            "arrival_s": arrival, "stops": stopped}


def protocol(run, names, basis, delivery, reply, accel):
    dt = run["dt_s"]
    trace = run["trace"]
    send = round(run["offer_s"] / dt)
    events = [(send, 0, "offer", "")]
    modes = {name: [] for name in names}
    declined = None
    completed = None

    def state(tick, i):
        require(tick < len(trace), "missing command boundary")
        return trace[tick][1][i]

    for r in range(1, 4):
        events.append((send, r, "send", ""))
        arrival = send + round(delivery / dt)
        all_acks = []
        for i, name in enumerate(names):
            leave, adopt = run["rounds"][name]
            if r not in (leave, adopt):
                continue
            s, v = state(arrival, i)[:2]
            _, _, fork, _, common_end = basis[name]
            command = "hold" if leave == r < adopt else "new"
            braking_end = s + stopping_distance(v, dt, accel)
            if (command == "hold" and braking_end > common_end + EPS) or s >= fork - EPS:
                events.append((arrival, r, "decline", name))
                declined = name
                require(arrival == len(trace)-1, "refusal did not terminate this record")
                break
            modes[name].append((arrival, command, braking_end))
            events.append((arrival, r, command, name))
            retired = arrival
            if command == "hold":
                retired = next(tick for tick in range(arrival, len(trace))
                               if state(tick, i)[1] <= EPS)
                require(near(state(retired, i)[0], braking_end), "hold acknowledged away from braking limit")
                events.append((retired, r, "stop", name))
            ack = retired + round(reply / dt)
            events.append((ack, r, "ack", name))
            all_acks.append(ack)
        if declined:
            break
        require(all_acks, "unexpected empty round")
        send = max(all_acks)
    if not declined:
        completed = send * dt
        events.append((send, 3, "complete", ""))
    actual_events = []
    for e in run["events"]:
        tick = round(e["t_s"] / dt)
        require(near(tick * dt, e["t_s"]), "event away from step boundary")
        actual_events.append((tick, e["round"], e["kind"], e["name"] or ""))
    require(actual_events == sorted(actual_events, key=lambda e: e[0]), "unordered event log")
    require(sorted(actual_events) == sorted(events), "command, stop, acknowledgement or round sequence")
    require(run["result"] == ("declined" if declined else "completed"), "outcome")
    require(run["complete_s"] is None if declined else near(run["complete_s"], completed),
            "reported handover time")
    for step, (_, fleet) in enumerate(trace):
        for name, row in zip(names, fleet, strict=True):
            sent = [(mode, limit) for tick, mode, limit in modes[name] if tick < step]
            expected, bound = sent[-1] if sent else ("old", None)
            require(row[-1] == expected, "observed mode disagrees with command")
            if expected == "hold":
                require(near(row[-2], bound), "observed braking command changed before adoption")
    return declined


def distance_at_pose(curve, table, x, y):
    """Recover a parameter from monotone projection, then check the other coordinate."""
    start, end = curve[0], curve[-1]
    dx, dy = end[0] - start[0], end[1] - start[1]
    chord2 = dx*dx + dy*dy
    goal = (x-start[0])*dx + (y-start[1])*dy
    if len(curve) == 2:
        t = min(1.0, max(0.0, goal / chord2))
        point = mix(start, end, t)
        length = table[-1] * t
    else:
        low, high = 0.0, 1.0
        for _ in range(44):
            mid = (low+high)/2
            px, py = bezier(curve, mid)
            if (px-start[0])*dx + (py-start[1])*dy < goal:
                low = mid
            else:
                high = mid
        t = (low+high)/2
        point = bezier(curve, t)
        n = len(table)-1
        left = min(int(t*n), n-1)
        length = table[left] + arc_increment(curve, left/n, t)
    require(math.dist(point, (x, y)) <= EPS, "retained pose is off the curve")
    return length


def bernstein_product(first, second):
    m, n = len(first)-1, len(second)-1
    return [sum(first[i]*second[k-i]*Fraction(math.comb(m,i)*math.comb(n,k-i), math.comb(m+n,k))
                for i in range(max(0,k-n),min(m,k)+1)) for k in range(m+n+1)]


def positive_on_unit_interval(coefficients, depth=0):
    # The Bernstein hull of a positive polynomial can straddle zero. Bisect
    # until all coefficients prove positivity or until the check must fail.
    if min(coefficients) > 0:
        return True
    if max(coefficients) <= 0 or depth == 12:
        return False
    rows = [coefficients]
    while len(rows[-1]) > 1:
        rows.append([(a+b)/2 for a,b in zip(rows[-1], rows[-1][1:])])
    return (positive_on_unit_interval([row[0] for row in rows], depth+1)
            and positive_on_unit_interval([row[-1] for row in reversed(rows)], depth+1))


def verify_turn_bounds(layout, limits, vmax, acceleration):
    # Certify k^2 |p'|^6 - det(p',p'')^2 > 0 using rational Bernstein
    # coefficients and the published upper bound, rounded upwards by 1e-12.
    kappa = Fraction(str(limits["curvature_per_m"])) + Fraction(1,10**12)
    shapes = set()
    for robot in layout.values():
        old = robot["old"]
        for before, after in zip(old, old[1:]):
            u = derivative(before)[-1]
            v = derivative(after)[0]
            require(abs(u[0]*v[1]-u[1]*v[0]) < EPS and u[0]*v[0]+u[1]*v[1] > 0,
                    "heading jump in retained route")
        for curve in old:
            if len(curve) > 2:
                shapes.add(tuple(tuple(Fraction(str(v)) for v in point) for point in curve))
    for curve in shapes:
        v = derivative(curve)
        a = derivative(v)
        vx,vy = zip(*v, strict=True)
        ax,ay = zip(*a, strict=True)
        det = [x-y for x,y in zip(bernstein_product(vx,ay), bernstein_product(vy,ax), strict=True)]
        require(det[0] == det[-1] == 0, "nonzero endpoint curvature on retained turn")
        norm2 = [x+y for x,y in zip(bernstein_product(vx,vx), bernstein_product(vy,vy), strict=True)]
        norm6 = bernstein_product(bernstein_product(norm2,norm2),norm2)
        det2 = bernstein_product(det,det)
        elevated = bernstein_product(det2, [1]*(len(norm6)-len(det2)+1))
        require(positive_on_unit_interval(norm2)
                and positive_on_unit_interval([kappa*kappa*p-q for p,q in zip(norm6,elevated,strict=True)]),
                "retained curve has a singular tangent or exceeds the reported curvature")
    omega = float(kappa)*vmax
    wheel = vmax + 0.233/2*omega
    vector = math.hypot(acceleration, vmax*omega)
    require(near(limits["yaw_rate_rad_s"], omega) and omega < 1.9
            and near(limits["wheel_speed_m_s"], wheel) and wheel < 0.306
            and near(limits["vector_acceleration_m_s2"], vector) and vector < 0.675,
            "reported or configured motion bound")


def retained_motion(control, layout, names, radius, acceleration, speed_limit):
    dt = control["dt_s"]
    routes = {}
    for name in names:
        parts = []
        end = 0.0
        curves = layout[name]["old"]
        # The axis-aligned bounding boxes of two successive recorded centres
        # enclose the entire motion since each old route is monotone in x and y.
        points = [p for c in curves for p in c]
        for coordinate in zip(*points, strict=True):
            require(all(b >= a for a,b in zip(coordinate, coordinate[1:]))
                    or all(b <= a for a,b in zip(coordinate, coordinate[1:])),
                    "nonmonotone old route")
        for curve in curves:
            table = length_table(curve)
            parts.append((end, end+table[-1], curve, table))
            end += table[-1]
        routes[name] = parts
    minimum = math.inf
    finish = {}
    trace = control["trace"]
    require(trace[0][0] == 0, "retained start time")
    for step, (time, fleet) in enumerate(trace):
        require(near(time, step * dt), "retained time grid")
        boxes = []
        for i, (name, state) in enumerate(zip(names, fleet, strict=True)):
            s, u, x, y, h, mode = state
            route = routes[name]
            require(mode == "old" and near(h, route[-1][1]) and s <= h+EPS, "retained route or horizon")
            segment = next(part for part in route if s <= part[1]+EPS)
            start, _, curve, table = segment
            require(near(s, start+distance_at_pose(curve, table, x, y)), "retained path coordinate")
            if step == 0:
                require(s == u == 0, "retained initial state")
                continue
            prev = trace[step-1][1][i]
            require(-EPS <= u <= speed_limit + EPS and abs(u-prev[1]) <= acceleration*dt+EPS
                    and near(s-prev[0], (u+prev[1])*dt/2), "retained acceleration or step length")
            require(s + stopping_distance(u, dt, acceleration) <= h+EPS, "cannot stop under retained permission")
            if u <= EPS and near(s, h):
                finish.setdefault(name, time)
            boxes.append((min(x,prev[2]), max(x,prev[2]), min(y,prev[3]), max(y,prev[3])))
        for a,b in combinations(boxes,2):
            distance = math.hypot(max(0, a[0]-b[1], b[0]-a[1]), max(0, a[2]-b[3], b[2]-a[3]))
            minimum = min(minimum, distance - 2*radius)
    require(minimum > EPS and finish == control["finish_s"] and set(finish) == set(names),
            "retained mission contact or missing arrival")
    return minimum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=HERE / "moving-cycle.json.gz")
    args = parser.parse_args()
    with gzip.open(args.archive, "rt") as source:
        data = json.load(source)
    names = tuple(data["names"])
    require(data["revision"] == REVISION and data["profile"] == "turtlebot4", "simulator or profile")
    require(set(names) == {n for edge in EXPECTED_EDGES for n in edge} and len(names) == 7, "robot names")
    edges = {tuple(edge) for edge in data["edges"]}
    require(edges == EXPECTED_EDGES and len(data["edges"]) == len(edges), "edge list")
    radius, allowance = data["body_radius_m"], data["tracking_allowance_m"]
    accel = data["max_acceleration_m_s2"]
    require((radius, allowance, accel) == (0.17, 0.05, 0.65), "motion or footprint parameters")
    require(data["delivery_s"] == 0.1 and data["ack_return_s"] == 0.05, "message delays")
    require(data["state_columns"] == ["s_m","v_m_s","x_m","y_m","h_m","mode"], "state columns")
    feasible = enumerate_schedules(names, edges)
    schedules = set().union(*(feasible[holds] for holds in CHOICES))
    earliest = set()
    for held in CHOICES:
        available = feasible[held]
        minima = tuple(tuple(min(row[i][j] for row in available) for j in (0,1))
                       for i in range(len(names)))
        require(minima in available, "unattainable earliest assignment")
        earliest.add(minima)
    expected = {(0.05, 1.0, s) for s in schedules}
    expected |= {(step, when, s) for step, when in ((0.025, 1.0), (0.05, 3.25)) for s in earliest}
    require(len(data["controls"]) == 1, "retained control")
    control = data["controls"][0]
    require(control["id"] == "retain_old" and control["result"] == "retained"
            and control["dt_s"] == 0.05 and control["rounds"] is None
            and control["events"] == [{"t_s": 1.0, "round": 0, "kind": "offer", "name": None}],
            "unexpected retained control")
    verify_turn_bounds(data["layout"], control["curvature_bounds"], 0.2295, accel)
    retained_gap = retained_motion(control, data["layout"], names, radius, accel, 0.2295)
    seen, histories, geometry = set(), {}, {}
    total = successful = declined = 0
    worst_gap = math.inf
    for run in data["runs"]:
        step, when = run["dt_s"], run["offer_s"]
        rounds = tuple(tuple(run["rounds"][name]) for name in names)
        held = frozenset(run["holds"])
        key = (step, when, rounds)
        require(key in expected and key not in seen, "missing, duplicate or unplanned run")
        seen.add(key)
        require(held in CHOICES and rounds in feasible[held] and run["earliest"] == (rounds in earliest),
                "incorrect assignment")
        offer_tick = round(when / step)
        trace = run["trace"]
        require(trace[:offer_tick+1] == histories.setdefault((step, when),trace[:offer_tick+1]),
                "unequal approach before alternative schedules")
        state = dict(zip(names, trace[offer_tick][1], strict=True))
        require(all(val[1] > 0 and val[-1] == "old" for val in state.values()), "stationary on offer")
        if (step, when) not in geometry:
            geometry[step, when] = trimmed_paths(data["layout"], names, state, 2 * (radius + allowance))
        basis, intersects = geometry[step, when]
        if step == control["dt_s"]:
            require(trace[:offer_tick+1] == control["trace"][:offer_tick+1], "unmatched original control")
        check_round_mixtures(names, held, run["rounds"], intersects)
        metrics = motion(run, names, data["layout"], basis, radius, 0.2295, accel)
        refused = protocol(run, names, basis, data["delivery_s"], data["ack_return_s"], accel)
        require(run["max_displacement_error_m"] < EPS, "reported displacement error")
        if refused:
            require(when == 3.25 and not metrics["arrival_s"], "late-offer response")
            info = run["fallback"]
            require(info["control"] == control["id"] and info["finish_s"] == control["finish_s"]
                    and run["finish_s"] == control["finish_s"] and info["resume_at_index"] == len(trace)-1
                    and run["refused_index"] == len(trace)-1 and trace == control["trace"][:len(trace)],
                    "retained trajectory after first refusal")
            declined += 1
        else:
            require(when == 1 and set(metrics["arrival_s"]) == set(names)
                    and set(metrics["stops"]) == held and all(len(ts)==1 for ts in metrics["stops"].values()),
                    "missing arrival or unexpected intermediate stop")
            require(metrics["arrival_s"] == run["finish_s"], "reported arrivals disagree with trace")
            successful += 1
        total += len(trace)-1
        worst_gap = min(worst_gap, metrics["minimum_gap_m"])
    require(seen == expected, "incomplete experiment")
    print(f"Verified {len(seen)} runs, {successful} completed handovers, {declined} refusals, "
          f"{total:,} fleet intervals. Minimum body clearance bound {worst_gap:.6f} m.")
    print(f"Also verified the complete retained route ({len(control['trace'])-1} intervals, "
          f"{retained_gap:.6f} m clearance bound) and all five fallback references.")
    print("All 31 optimal three-round assignments and all eight geometric dependencies checked.")


if __name__ == "__main__":
    main()
