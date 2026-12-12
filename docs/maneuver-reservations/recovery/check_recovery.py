"""Check the partial-update experiment from its saved geometry and fleet traces.

Uses only the Python standard library. The geometric and path-length helpers
in base/check_moving_cycle.py were developed for the independent moving-fleet
replay and do not import the simulator or the experiment's supervisor.
"""

import argparse
import gzip
import json
import math
from functools import lru_cache
from itertools import combinations, pairwise, product
from pathlib import Path

from base import check_moving_cycle as geometry

HERE = Path(__file__).resolve().parent
EPS = geometry.EPS
require = geometry.require
near = geometry.near


def freeze_polygon(curve):
    return tuple(tuple(p) for p in curve)


@lru_cache(maxsize=64)
def route_parts(curves):
    parts = []
    end = 0.0
    points = [p for curve in curves for p in curve]
    for axis in zip(*points, strict=True):
        require(
            all(a <= b for a, b in pairwise(axis)) or all(a >= b for a, b in pairwise(axis)),
            "route is not coordinate-monotone",
        )
    for curve in curves:
        table = tuple(geometry.length_table(curve))
        parts.append((end, end + table[-1], curve, table))
        end += table[-1]
    return tuple(parts)


@lru_cache(maxsize=20000)
def along_part(curve, table, x, y):
    return geometry.distance_at_pose(curve, table, x, y)


def check_pose(parts, point):
    s, _, x, y = point[:4]
    segment = next(part for part in parts if s <= part[1] + EPS)
    start, _, curve, table = segment
    require(near(s, start + along_part(curve, table, x, y)), "position is off the assigned route")


def gap_between_boxes(a, b):
    return math.hypot(max(0, a[0] - b[1], b[0] - a[1]), max(0, a[2] - b[3], b[2] - a[3]))


def verify_motion(run, names, layout, routes, radius, acceleration, speed_limit):
    trace = run["trace"]
    dt = run["dt_s"]
    arrivals = {}
    states = {}
    minimum = math.inf
    min_stop_slack = math.inf
    for step, (t, fleet) in enumerate(trace):
        require(near(t, step * dt) and len(fleet) == len(names), "missing or irregular position")
        boxes = []
        for i, (name, state) in enumerate(zip(names, fleet, strict=True)):
            s, v, x, y, h, mode = state
            require(mode in ("old", "new", "hold"), f"unknown permission {mode}")
            parts = routes[name, "new" if mode == "new" else "old"]
            check_pose(parts, state)
            end = parts[-1][1]
            if mode == "hold":
                require(h <= layout[name]["hold_horizon_m"] + EPS, "hold exceeds common approach")
            else:
                require(near(h, end), f"{name}: unintended horizon {h} under {mode}")
            require(-EPS <= v <= speed_limit + EPS and -EPS <= s <= h + EPS, "speed or distance limit")
            slack = h - s - geometry.stopping_distance(v, dt, acceleration)
            require(slack >= -EPS, f"{name}: cannot brake for its active permission at {t}")
            min_stop_slack = min(min_stop_slack, slack)
            if step == 0:
                require(near(v, 0) and near(s, 0) and mode == "old", "invalid initial state")
                continue
            before = trace[step - 1][1][i]
            s0, u, x0, y0 = before[:4]
            require(
                abs(v - u) <= dt * acceleration + EPS and near(s - s0, dt * (u + v) / 2),
                f"{name}: acceleration or displacement at {t}",
            )
            if before[-1] != mode:
                # The command acts at the previous sample boundary. The same
                # physical point and global coordinate belong to both routes.
                check_pose(parts, before)
                shared_end = layout[name]["fork_m"]
                if name in ("D0", "D1"):
                    # For both terminal robots, both routes continue vertically
                    # after the nominal fork and coincide up to the old goal.
                    shared_end = min(routes[name, "new"][-1][1], routes[name, "old"][-1][1])
                    vertical = [p for shape in ("old", "new") for c in layout[name][shape] for p in c]
                    require(all(near(x0, p[0]) for p in vertical), "late direct change turns")
                require(s0 <= shared_end + EPS, "change after route divergence")
            if near(s, end) and v <= EPS and mode != "hold":
                arrivals.setdefault(name, t)
            # On coordinate-monotone Bézier pieces these boxes enclose every
            # intermediate centre, including an interval straddling a join.
            boxes.append((min(x0, x), max(x0, x), min(y0, y), max(y0, y)))
        for left, right in combinations(boxes, 2):
            minimum = min(minimum, gap_between_boxes(left, right) - 2 * radius)
        states[step] = dict(zip(names, fleet, strict=True))
    require(minimum > EPS, "possible collision between position samples")
    require(arrivals == run["finish_s"] and set(arrivals) == set(names), "arrival-time mismatch")
    return minimum, states


def verify_possible_allocations(possible, intersections, where):
    """Test all independent delivery outcomes by checking each pair of robots."""
    for i, j in combinations(possible, 2):
        for left, right in product(possible[i], possible[j]):
            require(
                not intersections[i, left, j, right],
                f"{where}: possible permissions intersect for {i}/{left} and {j}/{right}",
            )


def blind_rollback_witness(layout, states):
    # Under a blind rollback the old X goal and A0's already accepted
    # new goal coincide. Reauthorising C0's old route also meets the
    # delayed pending change to D0, with a second common final point.
    witnesses = [(("X", "old"), ("A0", "new"), (0.0, 4.0)), (("C0", "old"), ("D0", "new"), (6.0, -1.0))]
    for first, second, point in witnesses:
        for name, mode in (first, second):
            start_s = states[name][0]
            paths = tuple(map(freeze_polygon, layout[name][mode]))
            parts = route_parts(paths)
            found = False
            for offset, end, curve, table in parts:
                if len(curve) != 2 or geometry.point_segment(point, *curve) > EPS:
                    continue
                witness_s = offset + math.dist(curve[0], point)
                if start_s < witness_s - EPS <= end:
                    found = True
            require(found, f"{point} is not ahead on {name}'s {mode} route")
    require(
        layout["C1"]["old"][-1][-1] == layout["D1"]["new"][-1][-1] == [9, 2],
        "terminal obstruction missing",
    )
    return [point for _, _, point in witnesses]


def verify_joint_goals(run, layout, names):
    end = run["trace"][-1][1]
    result = {}
    for name, row in zip(names, end, strict=True):
        version = row[-1]
        require(version in ("old", "new"), f"{name}: temporary command survived mission")
        x, y = layout[name][version][-1][-1]
        require(near(row[2], x) and near(row[3], y) and near(row[1], 0), f"{name}: wrong final pose")
        result[name] = version
    return result


def state_before_command(states, name, tick):
    require(tick in states, "missing event boundary")
    return states[tick][name]


def geometry_for_offer(data, run, sample):
    names = data["names"]
    state = dict(zip(names, sample, strict=True))
    require(
        all(row[1] > 0 and row[-1] == "old" for row in state.values()),
        "fleet not moving on original routes at offer",
    )
    _, intersect = geometry.trimmed_paths(
        data["layout"], names, state, 2 * (data["body_radius_m"] + data["tracking_allowance_m"])
    )
    return intersect


def check_executed_history(trace, names, changes):
    """The input to each step is its permission after deliveries on that boundary."""
    current = {name: ("old", None) for name in names}
    for tick in range(len(trace) - 1):
        for name, mode, horizon in changes.get(tick, ()):
            current[name] = (mode, horizon)
        for name, entry in zip(names, trace[tick + 1][1], strict=True):
            mode, horizon = current[name]
            require(
                entry[-1] == mode, f"{name}: simulator did not apply permission {mode} at step {tick}"
            )
            if horizon is not None:
                require(near(entry[-2], horizon), f"{name}: applied horizon changed without a command")


def separated_endpoints(layout, names, radius):
    """Enumerate original/proposed goals conditional on preserving the three accepted new routes."""
    choices = []
    for versions in product(("old", "new"), repeat=len(names)):
        mode = dict(zip(names, versions, strict=True))
        if mode["C1"] != "old" or any(mode[name] != "new" for name in ("A0", "A1", "D0")):
            continue
        goals = [layout[n][mode[n]][-1][-1] for n in names]
        if all(math.dist(a, b) > 2 * radius + EPS for a, b in combinations(goals, 2)):
            choices.append(mode)
    expected = {n: "old" if n in ("C1", "D1") else "new" for n in names}
    require(choices == [expected], "unexpected alternative set of pairwise separated terminal discs")
    return expected


def verify_protocol(data, run, routes, states, intersections):
    names = data["names"]
    dt = run["dt_s"]
    log = run["events"]
    layout = data["layout"]
    delayed = run["policy"] == "recover"
    offer = round(run["offer_s"] / dt)
    events = [(round(event["t_s"] / dt), event) for event in log]
    require(all(near(tick * dt, event["t_s"]) for tick, event in events), "event off simulation clock")
    require(all(a[0] <= b[0] for a, b in pairwise(events)), "events out of order")
    require(events[0][0] == offer and events[0][1]["kind"] == "offer", "offer event")

    # Specify the published test inputs independently of the generator.
    batches = [
        ("proposal", 1, {"X": "hold", "C0": "hold"}),
        ("proposal", 2, {"A0": "new", "A1": "new", "C1": "hold", "D0": "new"}),
    ]
    if delayed:
        batches.append(("recovery", 1, {"X": "new", "C0": "new"}))
    else:
        batches.append(("proposal", 3, {"X": "new", "C0": "new", "C1": "new", "D1": "new"}))
    require(
        data["rounds"] == [batches[0][2], batches[1][2], dict.fromkeys(("X", "C0", "C1", "D1"), "new")],
        "initial proposal schedule",
    )
    expected = [(offer, "offer", None)]
    start = offer
    changes = {}
    seen_ids = set()
    for phase, number, commands in batches:
        expected.append((start, "open", None))
        opened = [
            (tick, e)
            for tick, e in events
            if e["kind"] == "open" and e["phase"] == phase and e["round"] == number
        ]
        require(
            len(opened) == 1 and opened[0][0] == start, "wrong round start or incomplete preceding round"
        )
        reports = []
        for name, mode in commands.items():
            transmitted = [
                (tick, e)
                for tick, e in events
                if e["kind"] == "send"
                and e["robot"] == name
                and e["phase"] == phase
                and e["round"] == number
            ]
            require(len(transmitted) == 1 and transmitted[0][0] == start, "unexpected send slot")
            _, sent = transmitted[0]
            cmd_id = sent["id"]
            require(cmd_id not in seen_ids and sent["command"] == mode, "reused ID or wrong command")
            seen_ids.add(cmd_id)
            transit = 0.1
            if phase == "proposal" and number == 2:
                if name == "D0":
                    transit = 0.55
                elif name == "C1" and delayed:
                    transit = 0.35
            require(near(sent["delay_s"], transit), "inconsistent channel latency")
            received = start + round(transit / dt)
            robot = state_before_command(states, name, received)
            s, v = robot[:2]
            response_tick = received
            expected.append((start, "send", cmd_id))
            brake = geometry.stopping_distance(v, dt, data["max_acceleration_m_s2"])
            room = layout[name]["hold_horizon_m"] - s
            refused = mode == "hold" and brake > room + EPS
            issued_kind = "refuse" if refused else "accept"
            decisions = [
                (t, e) for t, e in events if e.get("id") == cmd_id and e["kind"] in ("accept", "refuse")
            ]
            require(len(decisions) == 1, "missing or repeated delivery")
            delivery_tick, message = decisions[0]
            require(
                delivery_tick == received
                and message["kind"] == issued_kind
                and near(message["s_m"], s)
                and near(message["v_m_s"], v),
                "delivery time, pose or feasibility",
            )
            expected.append((received, issued_kind, cmd_id))
            if mode == "hold":
                require(
                    near(message["braking_m"], brake) and near(message["room_m"], room),
                    "inaccurate stopping-room measurement",
                )
            if not refused:
                if mode == "new":
                    check_pose(routes[name, "new"], robot)
                    horizon = routes[name, "new"][-1][1]
                else:
                    horizon = s + brake
                    response_tick = next(
                        t for t in range(received, len(states)) if states[t][name][1] <= EPS
                    )
                    require(
                        near(states[response_tick][name][0], horizon),
                        "acknowledging wrong stopping point",
                    )
                    expected.append((response_tick, "stop", cmd_id))
                changes.setdefault(received, []).append((name, mode, horizon))
            else:
                require(delayed and name == "C1", "unexpected refused command")
                blind_rollback_witness(layout, states[received])
            reply = response_tick + round(data["ack_return_s"] / dt)
            expected.append((reply, "nack" if refused else "ack", cmd_id))
            reports.append(reply)
        start = max(reports)
        if delayed and number == 2:
            expected.append((start, "drained", None))
            chosen = separated_endpoints(layout, names, data["body_radius_m"])
            selection = run["selection"]
            require(
                selection["feasible"] == [chosen] and selection["chosen"] == chosen,
                "incorrect alternative goal selection",
            )
            require(
                all(near(states[start][n][0], s) for n, s in selection["s_m"].items())
                and set(selection["s_m"]) == set(names),
                "recovery state",
            )
            require(
                states[start]["C1"][0] > layout["C1"]["fork_m"] + EPS,
                "C1 has not reached the old-route branch at recovery",
            )
            events_drained = [e for _, e in events if e["kind"] == "drained"]
            require(len(events_drained) == 1 and events_drained[0]["chosen"] == chosen, "drain result")
    expected.append((start, "complete", None))
    observed = [(tick, e["kind"], e.get("id")) for tick, e in events]
    require(sorted(observed) == sorted(expected), "unexpected, duplicate or omitted protocol event")
    check_executed_history(run["trace"], names, changes)
    check_envelopes(run, intersections)
    return start * dt


def check_envelopes(run, intersections):
    """Rebuild the sender's commitments until responses actually arrive.

    While an instruction is in flight or its response is returning, either
    the confirmed or the transmitted permission must remain protected.
    Membership of the actual local state is checked after every logged event.
    """
    names = tuple(run["destinations"])
    known = dict.fromkeys(names, "old")
    actual = known.copy()
    pending = {}
    signatures = []
    events = run["events"]
    for index, e in enumerate(events):
        name = e.get("robot")
        kind = e["kind"]
        cmd = e.get("command")
        if kind == "send":
            require(name not in pending, "concurrent commands for one robot")
            pending[name] = (e["id"], cmd)
        elif kind in ("accept", "refuse", "ack", "nack", "stop"):
            require(pending.get(name) == (e["id"], cmd), "mismatched command or response")
            if kind == "accept":
                actual[name] = cmd
            if kind == "ack":
                require(actual[name] == cmd, "acknowledgement before local acceptance")
                known[name] = cmd
                del pending[name]
            if kind == "nack":
                require(actual[name] == known[name], "refusal changed the applied permission")
                del pending[name]
                require(
                    set(pending) == {"D0"}
                    and known["A0"] == known["A1"] == "new"
                    and actual["D0"] == "old",
                    "missing accepted and in-flight commands at refusal report",
                )
        elif kind in ("open", "complete", "drained"):
            require(not pending, "new batch or completion with unresolved commands")
        possible = {n: {mode} for n, mode in known.items()}
        for n, (_, mode) in pending.items():
            possible[n].add(mode)
        require(all(actual[n] in modes for n, modes in possible.items()), "uncovered active permission")
        verify_possible_allocations(possible, intersections, f"{e['t_s']}s {kind}")
        if (kind == "send" and events[index + 1]["kind"] != "send") or kind in ("ack", "nack"):
            choices = {n: sorted(values) for n, values in possible.items()}
            if not signatures or choices != signatures[-1]["choices"]:
                signatures.append({"t_s": e["t_s"], "choices": choices})
    require(
        signatures == run["envelopes"] and known == actual == run["destinations"] and not pending,
        "reported protection envelopes or terminal confirmation",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=HERE / "results.json.gz")
    args = parser.parse_args()
    with gzip.open(args.archive, "rt") as source:
        data = json.load(source)
    names = tuple(data["names"])
    layout = data["layout"]
    require(
        data["revision"] == geometry.REVISION
        and tuple(names) == ("A0", "X", "C0", "D0", "A1", "C1", "D1")
        and set(layout) == set(names),
        "unknown revision or fleet",
    )
    require(
        data["profile"] == "turtlebot4"
        and (
            data["body_radius_m"],
            data["tracking_allowance_m"],
            data["max_acceleration_m_s2"],
            data["ack_return_s"],
            data["command_default_s"],
        )
        == (0.17, 0.05, 0.65, 0.05, 0.10),
        "profile or command limits",
    )
    require(data["state_columns"] == ["s_m", "v_m_s", "x_m", "y_m", "h_m", "mode"], "state columns")
    require(data["trace_columns"] == ["t_s", "states_in_name_order"], "trace columns")
    vmax = 0.2295
    kappa = 2.203
    # The helper certifies this rounded-up curvature limit directly from
    # the control polygons with rational Bernstein arithmetic.
    omega = vmax * kappa
    geometry.verify_turn_bounds(
        layout,
        {
            "curvature_per_m": kappa,
            "yaw_rate_rad_s": omega,
            "wheel_speed_m_s": vmax + 0.233 * omega / 2,
            "vector_acceleration_m_s2": math.hypot(0.65, vmax * omega),
        },
        vmax,
        0.65,
    )
    routes = {
        (name, mode): route_parts(tuple(map(freeze_polygon, layout[name][mode])))
        for name in names
        for mode in ("old", "new")
    }
    indexed = {}
    total = 0
    for run in data["runs"]:
        dt, policy = run["dt_s"], run["policy"]
        require(
            (dt, policy) not in indexed and near(run["offer_s"], 2.45), "duplicate or different trial"
        )
        indexed[dt, policy] = run
        gap, states = verify_motion(run, names, layout, routes, 0.17, 0.65, vmax)
        require(
            run["native_collisions"] == 0 and set(run["finish_s"]) == set(names), "incomplete mission"
        )
        offer_tick = round(run["offer_s"] / dt)
        intersects = geometry_for_offer(data, run, run["trace"][offer_tick][1])
        end = verify_protocol(data, run, routes, states, intersects)
        final = verify_joint_goals(run, layout, names)
        chosen = (
            separated_endpoints(layout, names, 0.17)
            if policy == "recover"
            else dict.fromkeys(names, "new")
        )
        require(final == chosen == run["destinations"], "terminal routes disagree")
        steps = len(states) - 1
        total += steps
        print(
            f"{dt * 1000:g} ms {policy}: {steps} fleet steps, final acknowledgement {end:.3f} s,"
            f" last arrival {max(run['finish_s'].values()):.3f} s, body-clearance lower bound {gap:.6f} m."
        )
    require(
        set(indexed) == set(product((0.05, 0.025), ("control", "recover"))), "missing or extra trial"
    )
    for dt in (0.05, 0.025):
        control = indexed[dt, "control"]
        recovery = indexed[dt, "recover"]
        boundary = next(
            e["t_s"]
            for e in control["events"]
            if e["kind"] == "accept" and e["robot"] == "C1" and e["command"] == "hold"
        )
        limit = round(boundary / dt) + 1
        require(
            control["trace"][:limit] == recovery["trace"][:limit],
            "control and recovery have different approaches",
        )
        require(
            not control["selection"] and len(recovery["selection"]["feasible"]) == 1, "recovery choice"
        )
    print(
        f"Verified {len(indexed)} trials, {total:,} fleet intervals, all in-flight permission mixtures,"
        " and the three shared-goal obstructions."
    )


if __name__ == "__main__":
    main()
