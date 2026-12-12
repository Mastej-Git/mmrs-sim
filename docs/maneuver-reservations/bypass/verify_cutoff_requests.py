"""Replay the three-shuttle release boundary using only recorded events and motion."""

import argparse
import gzip
import hashlib
import json
from itertools import product
from pathlib import Path

from verify import require
from verify_recurring_requests import (
    HERE,
    NAMES,
    TOL,
    audit_run,
    certificate,
    footprint_geometry,
    planar,
)

CLOCK_PAIRS = ((0.05, 0.01), (0.025, 0.005))
POLICIES = ("fifo", "newest")
PHASES = ("before_choice", "after_choice")
OFFSETS = (-1, 0, 1)
MARKING = ("q", "owners", "claims", "targets", "order", "active")


def check_matrix(runs):
    expected = set(product(CLOCK_PAIRS, POLICIES, PHASES, OFFSETS))
    keys = [
        (
            (r["native_dt_s"], r["physical_dt_s"]),
            r["focal_policy"],
            r["receipt_order"],
            r["offset_ticks"],
        )
        for r in runs
    ]
    require(
        len(keys) == len(expected) and set(keys) == expected,
        "incomplete cutoff comparisons",
    )


def event_index(events, kind, ticket):
    hits = [
        i for i, e in enumerate(events) if (e["kind"], e["ticket"]) == (kind, ticket)
    ]
    require(len(hits) == 1, f"need one {kind} of {ticket}")
    return hits[0]


def stop_marker(events, ticket):
    i = event_index(events, "ready", ticket)
    marker = events[i]
    require(
        i > 0
        and marker["robot"] == ticket[0]
        and all(marker[k] == events[i - 1][k] for k in (*MARKING, "pending"))
        and (ticket != "A2" or "A2" not in marker["pending"]),
        "physical stop changed the allocation or published A2 early",
    )
    require(
        events[i - 1]["t_s"] <= marker["t_s"] <= events[i + 1]["t_s"],
        "physical stop out of chronology",
    )
    return marker


def measured_stop(run, robot, point, from_time, marker, notification):
    index = NAMES.index(robot)
    physical = {t: poses[index] for t, _, poses in run["physical_trace"]}
    stopped_at = next(
        (
            t
            for t, poses in run["trace"]
            if t >= from_time
            and poses[index][4] == 0
            and planar(poses[index], point) < TOL
            and physical[t][3:] == [0, 0]
            and planar(physical[t], point) <= 0.05 + TOL
        ),
        None,
    )
    require(
        stopped_at is not None and marker["t_s"] == stopped_at <= notification,
        "reported readiness is not the first measured stop",
    )
    require(
        all(
            pose == physical[stopped_at]
            for t, pose in physical.items()
            if stopped_at <= t <= notification
        ),
        "wheel state changed during acknowledgement delivery",
    )
    # On the faster wheel clock find the first sample in this continuous
    # standstill, even if the native guide reached its endpoint on a later tick.
    wheel_stop = stopped_at
    for sample, pose in reversed(physical.items()):
        if sample > stopped_at:
            continue
        if sample < from_time or pose[3:] != [0, 0] or planar(pose, point) > 0.05 + TOL:
            break
        wheel_stop = sample
    return stopped_at, wheel_stop


def focal_evidence(run, geometry):
    """Distinguish when the wheels stop, when messages arrive and when dispatch sees them."""
    events = run["events"]
    ready_a, ready_c = (stop_marker(events, j) for j in ("A2", "C1"))
    offer_idx = event_index(events, "offer", "A2")
    release_idx = event_index(events, "release", "C1")
    require(
        event_index(events, "ready", "A2") < offer_idx
        and event_index(events, "ready", "C1") < release_idx,
        "request or release before acknowledgement",
    )
    offer, release = events[offer_idx], events[release_idx]
    dt = run["native_dt_s"]
    t = release["t_s"]
    received = offer["t_s"]
    require(
        abs(run["release_tick"] * dt - t) < TOL
        and abs(run["receipt_tick"] * dt - received) < TOL
        and run["receipt_tick"] - run["release_tick"] == run["offset_ticks"],
        "receipt tick does not match the measured release offset",
    )
    choices = [
        i for i, e in enumerate(events) if e["kind"] == "choice" and e["t_s"] == t
    ]
    require(
        len(choices) == 1 and choices[0] > release_idx,
        "focal grant was not decided at C's release",
    )
    chosen_at = choices[0]
    choice = events[chosen_at]
    require(
        (offer_idx < chosen_at)
        == (
            received < t or (received == t and run["receipt_order"] == "before_choice")
        ),
        "same-tick arrival on wrong side of dispatch",
    )
    if received == t and run["receipt_order"] == "after_choice":
        require(
            offer_idx > event_index(events, "grant", choice["ticket"]),
            "after-choice receipt interrupted the grant",
        )
    require(
        [e["ticket"] for e in events[:chosen_at] if e["kind"] == "grant"]
        == ["A1", "C1"]
        and choice["pending"]["B1"]
        == next(
            e["t_s"] for e in events if e["kind"] == "offer" and e["ticket"] == "B1"
        ),
        "common allocation prefix or B's pending age changed",
    )
    published = offer_idx < chosen_at
    require(
        set(choice["eligible"]) == ({"A2", "B1"} if published else {"B1"}),
        "focal eligible alternatives do not match reception",
    )
    expected = "A2" if published and run["focal_policy"] == "newest" else "B1"
    require(choice["ticket"] == expected, "release granted the wrong ticket")

    a_stop, a_wheels = measured_stop(
        run,
        "A",
        geometry["patches"]["A2"]["pieces"][0][0],
        events[event_index(events, "release", "A1")]["t_s"],
        ready_a,
        received,
    )
    c_stop, c_wheels = measured_stop(
        run,
        "C",
        geometry["patches"]["C1"]["pieces"][-1][-1],
        events[event_index(events, "grant", "C1")]["t_s"],
        ready_c,
        t,
    )
    require(
        a_stop == c_stop, "stop acknowledgements did not fall on one supervisor tick"
    )
    offset = run["offset_ticks"]
    require(
        abs(received - a_stop - max(offset, 0) * dt) < TOL
        and abs(t - c_stop - max(-offset, 0) * dt) < TOL,
        "wrong notification was delayed",
    )
    return a_stop, c_stop, a_wheels, c_wheels, received, t, choice


def shared_prefix(run, time):
    # Both robots have just stopped at this time. The differing notifications
    # occur at or after this tick; all earlier events and all motion up to it match.
    return (
        [e for e in run["events"] if e["t_s"] < time],
        [row for row in run["trace"] if row[0] <= time],
        [row for row in run["physical_trace"] if row[0] <= time],
    )


def audit(report):
    require(
        report["names"] == list(NAMES)
        and report["initial_live_lateral_offset_m"] == 0.025
        and report["body_radius_m"] == 0.17
        and report["tracking_allowance_m"] == 0.05,
        "unexpected vehicles or initial offsets",
    )
    require(set(report["geometry"]) == {"boundary"}, "different geometry across arms")
    cfg = report["geometry"]["boundary"]
    require(
        set(cfg["patches"]) == {"A1", "C1", "B1", "C2", "A2"},
        "unexpected five-job workload",
    )
    require(
        cfg["straight_m"] == 2.194
        and cfg["nominal"]["C"][1][0][1] == 2.405
        and all(
            abs(planar(*cfg["nominal"][robot][stage]) - cfg["straight_m"]) < TOL
            for robot in ("A", "C")
            for stage in (2, 5)
        ),
        "wrong return length or C aisle",
    )
    model = footprint_geometry(
        cfg, report["body_radius_m"], report["tracking_allowance_m"]
    )
    check_matrix(report["runs"])
    paths = report["trajectories"]
    require(
        set(paths) == {r["trajectory_id"] for r in report["runs"]},
        "missing or unused trajectories",
    )
    for key, trajectory in paths.items():
        require(
            set(trajectory) == {"trace", "physical_trace"},
            "unexpected trajectory fields",
        )
        payload = json.dumps(
            trajectory, separators=(",", ":"), allow_nan=False
        ).encode()
        require(
            hashlib.sha256(payload).hexdigest() == key,
            "trajectory content hash mismatch",
        )
    prefixes, branch_motion, results = {}, {}, []
    for r in report["runs"]:
        require(
            r["setting"] == "boundary" and r["policy"] == "newest",
            "wrong pre-release service discipline",
        )
        raw = dict(r, **paths[r["trajectory_id"]])
        ready, stopped_c, wheels_a, wheels_c, received, t, choice = focal_evidence(
            raw, cfg
        )
        prefix = (shared_prefix(raw, ready), {k: choice[k] for k in MARKING})
        dt = r["native_dt_s"]
        if dt in prefixes:
            require(
                prefix == prefixes[dt], "unmatched prefix before the focal decision"
            )
        else:
            prefixes[dt] = prefix

        def policy_at(time, release=t, discipline=r["focal_policy"]):
            return discipline if time == release else "newest"

        ordinary_events = [e for e in raw["events"] if e["kind"] != "ready"]
        require(
            len(raw["events"]) - len(ordinary_events) == 2,
            "unexpected physical stop marker",
        )
        run = dict(raw, events=ordinary_events)
        measures = audit_run(
            report,
            cfg,
            run,
            *model[:2],
            policy_at=policy_at,
            return_receipt_delay=received - ready,
        )
        # Compare whole missions across treatments that grant the same ticket on the same tick.
        signature = dt, t, choice["ticket"]
        trajectory = paths[r["trajectory_id"]]
        if signature in branch_motion:
            require(
                trajectory == branch_motion[signature],
                "motion differs for the same focal winner",
            )
        else:
            branch_motion[signature] = trajectory
        results.append(
            {
                "supervisor_ms": round(dt * 1000),
                "wheel_ms": round(r["physical_dt_s"] * 1000),
                "focal_policy": r["focal_policy"],
                "receipt_order": r["receipt_order"],
                "offset_ticks": r["offset_ticks"],
                "measured_A2_stop_s": ready,
                "A2_wheels_stopped_s": wheels_a,
                "C1_wheels_stopped_s": wheels_c,
                "A2_receipt_s": received,
                "receipt_latency_ticks": round((received - ready) / dt),
                "measured_C1_stop_s": stopped_c,
                "C1_release_latency_ticks": round((t - stopped_c) / dt),
                "C1_release_s": t,
                "eligible_at_release": choice["eligible"],
                "focal_grant": choice["ticket"],
                "grant_order": list(measures["grants_s"]),
                "B_grant_s": measures["grants_s"]["B1"],
                "B_parked_s": measures["B_goal_s"],
                "fleet_parked_s": measures["last_goal_s"],
                "min_clearance_lower_mm": measures["physical_clearance_lower_mm"],
                "max_tracking_error_upper_mm": measures["tracking_error_upper_mm"],
            }
        )
    return {
        "straight_leg_m": cfg["straight_m"],
        "common_cells": sorted(model[2]),
        "runs": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", nargs="?", type=Path, default=HERE / "cutoff_requests.json.gz"
    )
    parser.add_argument(
        "--lean", type=Path, help="export finite Banker certificates for every event"
    )
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        report = json.load(source)
    result = audit(report)
    if args.lean:
        args.lean.write_text(
            certificate(
                report["runs"],
                "CutoffRequestOrders",
                "the paired release experiment by verify_cutoff_requests.py",
            )
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
