"""Replay the eight revised aisle trials from recorded wheel speeds and Bézier parameters."""

import argparse
import gzip
import json
import math
from hashlib import sha256
from pathlib import Path

from verify import audit_transitions, require
from verify_dual_bypass import encode_orders
from verify_layouts import check_settings, read_geometry
from verify_tracking import angle, control_eval, planar

HERE = Path(__file__).parent
NAMES = ("A", "B")
POLICIES = ("native_nominal", "native_offer", "fixed_nominal", "fixed_offer")
VEHICLE = dict(track=0.233, wheel=0.306, accel=0.9, yaw=1.9, radius=0.17, allowance=0.05)
TOL = 1e-8
LAYOUT_NAMES = (
    "cross_reference",
    "cross_early",
    "cross_late",
    "cross_partition",
    "cross_right",
    "parallel_toward",
    "parallel_away",
    "parallel_far",
)


def wheel_step(old, wheels, h):
    left, right = wheels
    speed = (left + right) / 2
    omega = (right - left) / VEHICLE["track"]
    require(
        max(abs(left), abs(right)) <= VEHICLE["wheel"] + TOL and abs(omega) <= VEHICLE["yaw"] + TOL,
        "wheel speed or yaw exceeds the physical limit",
    )
    require(
        max(abs(left - old[3]), abs(right - old[4])) <= h * VEHICLE["accel"] + TOL,
        "wheel acceleration outside the declared plant",
    )
    theta = old[2] + h * omega
    half = h * omega / 2
    distance = h * speed * (math.sin(half) / half if half else 1)
    return [
        old[0] + distance * math.cos(old[2] + half),
        old[1] + distance * math.sin(old[2] + half),
        angle(theta),
        left,
        right,
    ], abs(speed)


def verify_native(run, g):
    a = run["native_audit"]
    require(
        a["same_curve"] and sorted(a["banker_order"]) == [0, 1], "unexpected native curve or order"
    )
    w = a["witness"]
    require(
        set(w["capacities"].values()) == {1}
        and set(w["initial"].values()) == {1}
        and set(w["final"].values()) == {1},
        "non-unit native net",
    )
    marked = set(w["initial"])
    resources = {p for p in w["capacities"] if not p.startswith("agv")}
    holdings = [set(a["holdings"][str(i)]) for i in range(2)]
    require(
        holdings[0].isdisjoint(holdings[1]) and (holdings[0] | holdings[1]) == resources - marked,
        "native mapped owners disagree with marking",
    )
    order_seen = []
    for name in w["sequence"]:
        pre, post = w["arcs"][name]
        require(
            set(pre) <= marked and all(n == 1 for n in [*pre.values(), *post.values()]),
            "disabled native firing",
        )
        marked -= set(pre)
        require(
            marked.isdisjoint(post) and set(post) <= w["capacities"].keys(),
            "native capacity exceeded",
        )
        marked |= set(post)
        if name.endswith("_acq"):
            order_seen.append(int(name.split("_", 1)[0].removeprefix("agv")))
    require(
        marked == set(w["final"]) and order_seen == sorted(order_seen, key=a["banker_order"].index),
        "native Banker witness failed",
    )
    unavailable = set()
    for entry in a["remaining_acquisitions"]:
        if entry["s"] < a["end_s"]:
            unavailable.update(holdings[1].intersection(entry["resources"]))
    require(unavailable == set(a["blocked_resources"]), "wrong native immediate-use blocker set")
    require(abs(a["end_s"] - g["new_rejoin_s_m"]) < TOL, "wrong acquisition cutoff")
    require(
        (run["verdict"] == "rejected_blocked") == bool(a["blocked_resources"]),
        "blocked verdict disagrees",
    )


def reported_permissions(run, geometry):
    before = run["before"]
    for i, robot in enumerate(NAMES):
        path = geometry["nominal"][robot]
        lengths = [planar(piece[0], piece[-1]) for piece in path]
        limit = before["horizons_m"][robot]
        s = before["coordinates_m"][i]
        require(
            abs(s - planar(path[0][0], run["initial_guide_xy"][i])) < TOL,
            "wrong pre-offer coordinate",
        )
        if run["policy"].startswith("fixed"):
            stage = before["allocation"]["q"][robot]
            expected = sum(lengths[: stage + 1])
        else:
            count = before["acquired"][robot]
            requests = before["route_acquisitions_m"][robot]
            require(0 <= count <= len(requests), "invalid number of prior grants")
            expected = requests[count] if count < len(requests) else sum(lengths)
        require(abs(limit - expected) < TOL, "incorrect pre-offer horizon")
        require(
            abs(before["executor_horizons_m"][i] - min(limit, lengths[0])) < TOL,
            "executor did not respect matched service and stage stops",
        )


def check_motion(run, g, trace, allocations=None, *, initial_offset=0.010):
    h = run["h"]
    paths = [g["revised_path_A"] if run["accepted"] else g["nominal"]["A"], g["nominal"]["B"]]
    state = run["initial"]
    require(
        state[0][3:] == [0, 0] and abs(planar(state[0], run["initial_guide_xy"][0]) - initial_offset) < TOL,
        "wrong initial stopped pose",
    )
    require(
        abs(run["offer_s"] + h * len(trace) - run["end_s"]) < TOL, "incomplete wheel trajectory"
    )
    min_gap = math.inf
    tube = 0.0
    control_error = 0.0
    smooth_error = 0.0
    previous_nominal_error = [planar(p, q) for p, q in zip(state, run["initial_guide_xy"])]
    goals = {}
    rejoin = None
    last_u = [(-1, 0), (-1, 0)]
    if allocations:
        state_times = iter(sorted(allocations))
        next_change = next(state_times)
        stage = None
    for j, row in enumerate(trace, 1):
        if allocations:
            prior_tick = run["offer_s"] + (j - 1) // round(run["dt"] / h) * run["dt"]
            while next_change is not None and next_change <= prior_tick + TOL:
                stage, moving = allocations[next_change]
                next_change = next(state_times, None)
        now = round(run["offer_s"] + j * h, 9)
        old_gap = planar(*state) - 2 * VEHICLE["radius"]
        updated, speeds = [], []
        for i, (p, data, path, n) in enumerate(zip(state, row, paths, NAMES, strict=True)):
            left, right, k, u, rx, ry = data
            require(0 <= k < len(path) and 0 <= u <= 1, "invalid nominal path parameter")
            last_k, last_t = last_u[i]
            require(k > last_k or (k == last_k and u >= last_t - TOL), "reversed nominal progress")
            last_u[i] = (k, u)
            desired = control_eval(path[k], u)
            if allocations:
                if n == "A" and moving:
                    span = [g["maneuver"][0][0][0], g["maneuver"][-1][-1][0]]
                    require(
                        span[0] - TOL <= desired[0] <= span[1] + TOL,
                        "guide outside active maneuver",
                    )
                else:
                    segment = g["nominal"][n][stage[n]]
                    require(
                        abs(sum(planar(desired, pt) for pt in segment) - planar(*segment)) < TOL,
                        "guide outside the owned nominal stage",
                    )
            current, speed = wheel_step(p, [left, right], h)
            error = planar(current, desired)
            tube = max(tube, max(previous_nominal_error[i], error) + speed * h / 2 + TOL)
            previous_nominal_error[i] = error
            control_error = max(control_error, planar(current, (rx, ry)))
            smooth_error = max(smooth_error, planar(desired, (rx, ry)))
            updated.append(current)
            speeds.append(speed)
            if n == "A" and run["accepted"] and now == run["rejoin_ack_s"]:
                end = g["maneuver"][-1][-1]
                require(
                    planar(desired, end) < TOL
                    and left == right == 0
                    and planar(current, end) <= VEHICLE["allowance"],
                    "rejoin acknowledged outside the stopped transfer gate",
                )
                rejoin = dict(time_s=now, error_mm=round(1000 * planar(current, end), 6))
            at_goal = k == len(path) - 1 and u >= 1 - TOL
            if at_goal and left == right == 0 and planar(current, path[-1][-1]) <= 0.005:
                goals.setdefault(n, now)
        new_gap = planar(*updated) - 2 * VEHICLE["radius"]
        min_gap = min(min_gap, min(old_gap, new_gap) - sum(speeds) * h / 2 - 2 * TOL)
        state = updated
    require(
        all(max(abs(a - b) for a, b in zip(p, q)) < TOL for p, q in zip(state, run["final"])),
        "replayed terminal poses differ",
    )
    require(goals == run["goal_s"] and len(goals) == 2, "stopped goal times differ")
    require((rejoin is not None) == run["accepted"], "missing or spurious stopped rejoin")
    require(
        run["native_contacts"] == 0 and min_gap > 0 and tube <= VEHICLE["allowance"],
        "physical check failed",
    )
    return dict(
        goal_s=goals,
        fleet_s=max(goals.values()),
        rejoin=rejoin,
        clearance_lower_mm=math.floor(min_gap * 1e6) / 1000,
        nominal_deviation_upper_mm=math.ceil(tube * 1e6) / 1000,
        sampled_controller_error_mm=math.ceil(control_error * 1e6) / 1000,
        sampled_smoothing_error_mm=math.ceil(smooth_error * 1e6) / 1000,
    )


def verify(data):
    require(
        data["simulator"] == "3a345497fcec3e435fb3a0a84a4f02225c8d2054", "wrong simulator revision"
    )
    require([c["name"] for c in data["layouts"]] == list(LAYOUT_NAMES), "wrong layout matrix")
    traces = data["trajectories"]
    seen = {r["trajectory"] for c in data["layouts"] for r in c["runs"]}
    require(seen == set(traces), "unreferenced or missing trajectory")
    for key, rows in traces.items():
        raw = json.dumps(rows, allow_nan=False, separators=(",", ":")).encode()
        require(sha256(raw).hexdigest() == key, "wheel trajectory identifier differs")
    result = []
    for case in data["layouts"]:
        g = case["geometry"]
        check_settings(g, case["settings"])
        nominal, tokens, cover, geometry = read_geometry(g)
        require(
            g["old_entry_s_m"] == 1.0
            and abs(g["old_departure_s_m"] - 1.5) < TOL
            and len(g["maneuver"][0]) == 2
            and all(planar(a, b) < TOL for a, b in zip(g["maneuver"][0], [(0, 0), (0.5, 0)]))
            and g["admissible_reference"],
            "the lead or declared reference check is missing",
        )
        require(
            g["revised_path_A"][
                g["new_first_index"] : g["new_first_index"] + len(g["maneuver"]) - 1
            ]
            == g["maneuver"][1:],
            "cover and installed curves disagree",
        )
        require(len(case["runs"]) == 8, "incomplete comparison")
        clocks = []
        for dt, h in ((0.05, 0.01), (0.025, 0.005)):
            runs = [r for r in case["runs"] if r["dt"] == dt and r["h"] == h]
            require(
                len(runs) == 4 and {r["policy"] for r in runs} == set(POLICIES), "wrong policies"
            )
            origin = runs[0]
            policies = {}
            for r in runs:
                require(
                    all(r[k] == origin[k] for k in ("initial", "offer_s", "initial_guide_xy")),
                    "physical states at offer differ",
                )
                policy = r["policy"]
                allocations = None
                reported_permissions(r, g)
                if policy == "native_offer":
                    verify_native(r, g)
                if policy.startswith("fixed"):
                    allocations, _ = audit_transitions(
                        {"events": r["fixed_events"]}, tokens, cover, g["reconnect"]
                    )
                checked = check_motion(r, g, traces[r["trajectory"]], allocations)
                a = r["native_audit"]
                checked.update(
                    verdict=r["verdict"],
                    initial_horizon_m=r["before"]["horizons_m"],
                    banker_order=a.get("banker_order"),
                    blocked_resources=a.get("blocked_resources", []),
                )
                if policy == "fixed_offer" and r["accepted"]:
                    event = next(e for e in r["fixed_events"] if e["kind"] == "start_maneuver")
                    checked["banker_order"] = event["state"]["order"]
                policies[policy] = checked
            clocks.append(dict(dt=dt, h=h, policies=policies))
        result.append(dict(name=case["name"], geometry=geometry, clocks=clocks))
    return dict(
        layouts=result,
        wheel_runs=64,
        fixed_state_records=sum(len(r["fixed_events"]) for c in data["layouts"] for r in c["runs"]),
        wheel_intervals=sum(
            len(traces[r["trajectory"]]) for c in data["layouts"] for r in c["runs"]
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path, default=HERE / "revised_aisles.json.gz")
    parser.add_argument("--lean", type=Path)
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        data = json.load(source)
    checked = verify(data)
    if args.lean:
        runs = [
            {"events": r["fixed_events"]}
            for c in data["layouts"]
            for r in c["runs"]
            if r["fixed_events"]
        ]
        args.lean.write_text(
            encode_orders(runs, "RevisedAisleOrders", "revised stopped-aisle event records")
        )
    print(json.dumps(checked, indent=2))


if __name__ == "__main__":
    main()
