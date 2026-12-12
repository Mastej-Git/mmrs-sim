"""Independently verify the simulator records for the multi-layout bypass comparison."""

import argparse
import gzip
import json
from fractions import Fraction
from itertools import pairwise, product
from pathlib import Path

from verify import audit_run, check_geometry, curve, require
from verify_live import audit as audit_wheels

HERE = Path(__file__).resolve().parent
LAYOUTS = {
    "cross_reference",
    "cross_early",
    "cross_late",
    "cross_partition",
    "cross_right",
    "parallel_toward",
    "parallel_away",
    "parallel_far",
}
IDEAL = {
    "native_stock",
    "native_offered",
    "native_matched_stops",
    "fixed_nominal",
    "fixed",
}
LIVE = {"fixed", "native_matched_stops"}


def check_settings(g, settings):
    a, b = g["nominal"]["A"], g["nominal"]["B"]
    crossing = settings["neighbour_route"] == "crossing"
    fixed_axis = 0 if crossing else 1
    require(
        all(
            p[fixed_axis] == settings["neighbour_fixed_coordinate_m"]
            for piece in b
            for p in piece
        ),
        "wrong placement of the neighbouring aisle",
    )
    breaks = [piece[-1][0] for piece in a[:-1]]
    expected = (
        [0.0, 3.8]
        if settings["interior_partition_x_m"] is None
        else [0.0, settings["interior_partition_x_m"], 3.8]
    )
    require(breaks == expected, "wrong division of A into stages")
    side = settings["bypass_side"]
    offsets = [side * p[1] for c in g["maneuver"] for p in c]
    require(
        side in (-1, 1) and min(offsets) == 0 and max(offsets) > 0,
        "wrong side of aisle for proposed bypass",
    )


def read_geometry(g):
    nominal = {
        robot: list(map(curve, pieces)) for robot, pieces in g["nominal"].items()
    }
    maneuver = list(map(curve, g["maneuver"]))
    for chain in [maneuver, *nominal.values()]:
        require(all(p[-1] == q[0] for p, q in pairwise(chain)), "disconnected route")
    reconnect = g["reconnect"]
    stage = nominal["A"][reconnect]
    start, end = stage[0], stage[-1]
    require(len(stage) == 2 and start != end, "expected a straight reconnect stage")
    dx, dy = (b - a for a, b in zip(start, end))
    x, y = (b - a for a, b in zip(start, maneuver[-1][-1]))
    require(
        dx * y == dy * x and 0 <= dx * x + dy * y <= dx * dx + dy * dy,
        "bypass returns outside its nominal reconnect stage",
    )
    tokens = {
        name: [
            {f"guard:{name}{j}"}
            | {f"resource:{t}" for t in g["static_resources"][f"{name}{j}"]}
            for j in range(len(pieces))
        ]
        for name, pieces in nominal.items()
    }
    cells = {f"zone:{x},{y}" for x, y in g["zone_cells"]}
    guards = {f"guard:{stage}" for stage in g["foreign_guard_stages"]}
    reservation = tokens["A"][reconnect] | cells | guards
    require(
        len(cells) == len(g["zone_cells"])
        and len(guards) == len(g["foreign_guard_stages"]),
        "duplicate token in resource list",
    )
    require(
        guards <= {f"guard:B{i}" for i in range(len(nominal["B"]))},
        "unknown foreign guard",
    )
    radius = Fraction(g["body_radius_m"]) + Fraction(g["tracking_allowance_m"])
    counts = check_geometry(
        nominal,
        tokens,
        maneuver,
        reconnect,
        reservation,
        Fraction(g["grid_pitch_m"]),
        radius,
    )
    counts["foreign_guards"] = sorted(guards)
    counts["reconnect_tokens"] = sorted(tokens["A"][reconnect])
    return nominal, tokens, reservation, counts


def check_native_offer(event, offer, neighbour_stop_s):
    """Replay the proposed net and test the extra immediate-use condition on its original marking."""
    data = event["native_check"]
    witness = data["completion_firing_witness"]
    caps = witness["capacities"]
    require(all(v == 1 for v in caps.values()), "expected unit-capacity native places")
    marked = set(witness["initial_marking"])
    require(
        set(witness["initial_marking"].values()) == {1},
        "nonbinary native start marking",
    )
    resource_places = {p for p in caps if not p.startswith("agv")}
    holdings = [set(data["mapped_holdings"][str(i)]) for i in range(2)]
    require(
        holdings[0].isdisjoint(holdings[1])
        and holdings[0] | holdings[1] == resource_places - marked,
        "mapped resources disagree with initial free-place marking",
    )

    orders = data["mapped_safe_order"]
    require(sorted(orders) == [0, 1], "invalid mapped completion order")
    # Initial free releases by either robot precede the sequential portion.
    # After the first acquisition, acquisitions must respect the reported order.
    acquire_robots = []
    acquire_bundles_A = []
    for name in witness["sequence"]:
        tr = witness["transitions"][name]
        inputs, outputs = tr["inputs"], tr["outputs"]
        require(
            all(v == 1 for v in [*inputs.values(), *outputs.values()]),
            "non-unit native transition arc",
        )
        require(
            set(inputs) <= marked, "disabled transition in native completion witness"
        )
        marked.difference_update(inputs)
        require(
            marked.isdisjoint(outputs) and set(outputs) <= caps.keys(),
            "native transition exceeds place capacity",
        )
        marked.update(outputs)
        if name.endswith("_acq"):
            robot = int(name.split("_", 1)[0].removeprefix("agv"))
            acquire_robots.append(robot)
            if robot == 0:
                acquire_bundles_A.append(set(inputs) & resource_places)
    final = witness["final_marking"]
    require(
        all(n == 1 for n in final.values())
        and marked == set(final)
        and resource_places <= marked
        and len(marked - resource_places) == 2,
        "native witness does not reach both terminal stages with resources free",
    )
    require(
        acquire_robots == sorted(acquire_robots, key=orders.index),
        "firing sequence disagrees with proposed sequential order",
    )
    pending = data["remaining_acquisitions_A"]
    require(
        [set(e["resources"]) for e in pending] == acquire_bundles_A,
        "reported remaining A acquisitions differ from firing witness",
    )
    needed = {res for e in pending if e["s"] < data["end_s"] for res in e["resources"]}
    blockers = holdings[1] & needed
    require(
        {key: 1 for key in blockers}
        == data["resources_needed_before_rejoin_held_by_neighbour"],
        "incorrect immediate-use blocker set",
    )
    expected_verdict = "rejected_blocked" if blockers else "accepted"
    require(
        event["verdict"] == expected_verdict,
        "wrong native verdict for the tested offer",
    )
    # A's workstation stop and B's optional matched boundary stop clip the
    # motor horizons. The diagnostic records the underlying supervisor horizons.
    require(
        abs(
            min(data["old_native_horizons_capped_to_route_m"][1], neighbour_stop_s)
            - offer["native_poses"][1][5]
        )
        < 1e-8,
        "neighbour horizon does not match the recorded offer",
    )
    return {
        "native_mapped_order": orders,
        "native_firings_to_goals": len(witness["sequence"]),
        "native_blocking_resources": sorted(blockers),
    }


def audit_native(run, g, nominal, tokens, reservation):
    out = audit_run(run, g, nominal, tokens, reservation)
    if "post_admission_safe_orders" in out:
        out["post_admission_safe_orders"].sort()
    events = run["events"]
    offers = [e for e in events if e["kind"] == "offer"]
    require(len(offers) == 1, "expected one offer checkpoint")
    offer = offers[0]["t_s"]
    stops = [e["t_s"] for e in events if e["kind"] == "stopped"]
    require(
        len(stops) == 1 and abs(offer - stops[0] - 0.5) <= 1e-8,
        "missing half-second stationary service stop",
    )
    starts = [e for e in events if e["kind"] == "start_maneuver"]
    ends = [e for e in events if e["kind"] == "finish_maneuver"]
    if run["policy"] == "fixed":
        require(
            len(starts) == len(ends) == 1
            and offer <= starts[0]["t_s"] < ends[0]["t_s"],
            "fixed admission/reconnect missing or out of sequence",
        )
    if run["policy"] in {"native_offered", "native_matched_stops"}:
        evals = [e for e in events if e["kind"] == "native_evaluation"]
        commits = [e for e in events if e["kind"] == "native_commit"]
        require(
            len(evals) == 1
            and evals[0]["t_s"] == offer
            and evals[0]["verdict"] == run["offered_verdict"],
            "missing native evaluator result",
        )
        require(
            len(commits) == int(run["offered_verdict"] == "accepted")
            and len(commits) == run["stock_commits"],
            "incorrect native commit count",
        )
        neighbour_stop_s = float("inf")
        if run["policy"] == "native_matched_stops":
            first = nominal["B"][0]
            neighbour_stop_s = sum(abs(v - u) for u, v in zip(first[0], first[-1]))
        out.update(check_native_offer(evals[0], offers[0], neighbour_stop_s))
    clock = dict(run["trace"])
    for i, robot in enumerate(("A", "B")):
        t = run["completion_s"][robot]
        require(
            t in clock and tuple(clock[t][i][:2]) == tuple(run["paths"][i][-1][-1]),
            "goal missing at reported completion time",
        )
    out.update(offer_s=offer, last_arrival_s=max(run["completion_s"].values()))
    if starts:
        out["start_s"] = starts[0]["t_s"]
        out["reconnect_s"] = ends[0]["t_s"]
    if run["offered_verdict"] is not None:
        out["native_verdict"] = run["offered_verdict"]
    prefix = [[t, [p[:5] for p in pair]] for t, pair in run["trace"] if t <= offer]
    return out, prefix


def audit_layout(case, vehicle):
    g = case["geometry"]
    check_settings(g, case["settings"])
    require(
        g["body_radius_m"] == vehicle["radius_m"]
        and g["tracking_allowance_m"] == vehicle["tracking_allowance_m"],
        "inconsistent ideal and live vehicle envelopes",
    )
    nominal, tokens, cover, counts = read_geometry(g)
    prefixes = {}
    native = []
    verdicts = {}
    require(
        sorted((r["policy"], r["dt_s"]) for r in case["runs"])
        == sorted(product(IDEAL, (0.025, 0.05))),
        "incomplete native comparisons",
    )
    for run in case["runs"]:
        out, prefix = audit_native(run, g, nominal, tokens, cover)
        dt = run["dt_s"]
        require(
            prefix == prefixes.setdefault(dt, prefix),
            "unmatched native approach to offer",
        )
        native.append(out)
        verdicts[run["policy"], dt] = run["offered_verdict"]
    physical = []
    origin = {}
    require(
        sorted(
            (r["policy"], r["native_dt_s"], r["physical_dt_s"]) for r in case["live"]
        )
        == sorted((p, dt, dt / 5) for p, dt in product(LIVE, (0.025, 0.05))),
        "incomplete live comparisons",
    )
    # Schedules in this family give A an increasing x coordinate. The through
    # route of B is vertical in the crossing layouts and horizontal in the aisles.
    b = g["nominal"]["B"]
    b_axis = 0 if all(c[0][0] < c[-1][0] for c in b) else 1
    axes = (0, b_axis)
    for path, axis in zip((g["revised_path_A"], b), axes):
        require(
            all(
                c[0][axis] < c[-1][axis]
                and all(p[axis] <= q[axis] for p, q in pairwise(c))
                for c in path
            ),
            "nonmonotone path passed to coordinate inversion",
        )
    for run in case["live"]:
        require(
            not run["predictive"],
            "additional predictive arms require a matched command trace",
        )
        dt, h = run["native_dt_s"], run["physical_dt_s"]
        require(
            run["initial_A_lateral_offset_m"] == 0.025
            and run["yaw_limit_rad_s"] == 1.9,
            "unmatched vehicle disturbance or turn authority",
        )
        t, ref, robots = run["trace"][0]
        require(
            (t, ref, robots) == origin.setdefault((dt, h), (t, ref, robots)),
            "unmatched physical approach to offer",
        )
        prefix = prefixes[dt][-1]
        require(
            t == prefix[0]
            and all(
                abs(x - y) < 1e-8
                for p, q in zip(ref, prefix[1])
                for x, y in zip(p[:3], q[:3])
            ),
            "wrong physical offer reference",
        )
        require(
            all(
                abs(w - prefix[1][i][4]) < 1e-8
                for i, robot in enumerate(robots)
                for w in robot[3:5]
            ),
            "wrong initial wheel speed for the native approach",
        )
        refused = False
        if run["policy"] == "native_matched_stops":
            refused = verdicts[run["policy"], dt] != "accepted"
            outcomes = [
                e
                for e in run["events"]
                if e["kind"] in {"native_commit", "native_refused"}
            ]
            require(
                len(outcomes) == 1
                and outcomes[0]["t_s"] == t
                and outcomes[0]["kind"]
                == ("native_refused" if refused else "native_commit"),
                "live native evaluator result disagrees with matched offer",
            )
            if refused:
                require(
                    outcomes[0]["verdict"] == verdicts[run["policy"], dt],
                    "wrong live reason for refusal",
                )
        out = audit_wheels(
            run, g, tokens, cover, vehicle, {}, nominal_native=refused, axes=axes
        )
        out.update(
            physical_dt_s=h, status=run["status"], reconnect_s=run["reconnect_ack_s"]
        )
        if run["status"] == "completed":
            out["last_arrival_at_rest_s"] = max(
                run["goal_within_5mm_at_rest_s"].values()
            )
        physical.append(out)
    return {
        "name": case["name"],
        "geometry": counts,
        "native": native,
        "live": physical,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, nargs="?", default=HERE / "layouts.json.gz"
    )
    args = parser.parse_args()
    with gzip.open(args.source, "rt") as source:
        data = json.load(source)
    layouts = data["layouts"]
    require(
        len(layouts) == len(LAYOUTS) and {c["name"] for c in layouts} == LAYOUTS,
        "incomplete or duplicated layout cases",
    )
    keys = [
        json.dumps([c["geometry"]["nominal"], c["geometry"]["maneuver"]])
        for c in layouts
    ]
    require(len(set(keys)) == len(keys), "duplicate route geometry and stage partition")
    print(
        json.dumps(
            {"layouts": [audit_layout(c, data["vehicle"]) for c in layouts]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
