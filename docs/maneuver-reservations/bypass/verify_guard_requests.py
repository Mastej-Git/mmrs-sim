"""Independent replay of reconnect-guard ownership, eligibility and return-shuttle motion."""

import argparse
import gzip
import hashlib
import json
from fractions import Fraction
from itertools import product
from pathlib import Path

from verify import curve, require, valid_orders
from verify_recurring_requests import (
    HERE,
    NAMES,
    audit_run,
    certificate,
    footprint_geometry,
)


def reconnect_witness(geometry):
    """Exhibit two centre-path points whose inflated discs overlap."""
    stage = geometry["patches"]["A2"]["stage"]
    start, end = curve(geometry["nominal"]["A"][stage])
    require(
        start[1] == end[1] and start[0] != end[0], "expected straight reconnect stage"
    )
    # For a collinear quadratic with controls ordered along the segment, the
    # whole interval between its endpoints belongs to both centre paths.
    for index, controls in enumerate(geometry["patches"]["C1"]["pieces"]):
        points = curve(controls)
        xs = [p[0] for p in points]
        if all(y == start[1] for _, y in points) and xs == sorted(xs):
            lo = max(min(start[0], end[0]), xs[0])
            hi = min(max(start[0], end[0]), xs[-1])
            if hi - lo > Fraction(64, 100):
                return {
                    "C1_piece": index,
                    "A_stage": stage,
                    "y_m": float(start[1]),
                    "x_limits_m": [float(lo), float(hi)],
                    "centre_distance_m": 0.0,
                }
    raise ValueError("no overlapping centre-path segment witness for reconnect guard")


def check_model(cfg, guard_present):
    require(set(cfg["patches"]) == {"A1", "A2", "B1", "C1"}, "unexpected workload")
    static, covers, _ = footprint_geometry(cfg, 0.17, 0.05, shared_cell_count=0)
    target = f"guard:A{cfg['patches']['A2']['stage']}"
    zones = {
        job: {v for v in cover if v.startswith("zone:")}
        for job, cover in covers.items()
    }
    require(
        zones["A2"]
        and zones["A2"].isdisjoint(zones["C1"])
        and zones["B1"].isdisjoint(zones["C1"])
        and zones["A2"] & zones["B1"],
        "invalid cell controls",
    )
    require(
        static["A", cfg["patches"]["A2"]["stage"]] == {target}
        and target in covers["A2"]
        and (target in covers["C1"]) == guard_present,
        "C's curve does not match the advertised reconnect conflict",
    )
    witness = reconnect_witness(cfg) if guard_present else None
    return static, covers, zones, target, witness


def foreign_blockers(covers, recording, job):
    return {
        token: recording["owners"][token]
        for token in sorted(covers[job])
        if recording["owners"].get(token) not in (None, job[0])
    }


def event(events, kind, ticket):
    hits = [e for e in events if e["kind"] == kind and e["ticket"] == ticket]
    require(len(hits) == 1, f"need one {kind} of {ticket}")
    return hits[0]


def check_trajectories(report):
    paths = report["trajectories"]
    require(
        set(paths) == {r["trajectory_id"] for r in report["runs"]},
        "missing or unused trajectory",
    )
    for identifier, arrays in paths.items():
        require(
            set(arrays) == {"trace", "physical_trace"}, "unexpected trajectory fields"
        )
        payload = json.dumps(arrays, separators=(",", ":"), allow_nan=False).encode()
        require(
            hashlib.sha256(payload).hexdigest() == identifier,
            "trajectory hash mismatch",
        )
    return paths


def check_reflection(guarded, clear):
    require(
        guarded["nominal"] == clear["nominal"]
        and guarded["stage_ranges"] == clear["stage_ranges"]
        and all(
            guarded["patches"][j] == clear["patches"][j] for j in ("A1", "A2", "B1")
        ),
        "control changed a nominal route or the competing shuttles",
    )
    g, c = (cfg["patches"]["C1"]["pieces"] for cfg in (guarded, clear))
    aisle = guarded["nominal"]["C"][1][0][1]
    require(
        len(g) == len(c)
        and all(
            len(p) == len(q)
            and all(
                x == u and abs(y + v - 2 * aisle) < 1e-12
                for (x, y), (u, v) in zip(p, q, strict=True)
            )
            for p, q in zip(g, c, strict=True)
        ),
        "C's control is not a reflected bypass",
    )


def check_scans(raw, covers, first, guard):
    """Check all published eligibility and denial records against the replayed allocation."""
    events = raw["events"]
    offers = {e["ticket"]: e["t_s"] for e in events if e["kind"] == "offer"}
    for i, e in enumerate(events):
        if e["kind"] != "scan":
            continue
        require(
            i > 0
            and all(
                e[field] == events[i - 1][field]
                for field in (
                    "q",
                    "owners",
                    "claims",
                    "targets",
                    "order",
                    "pending",
                    "active",
                )
            ),
            "scan changed an allocation or queue",
        )
        require(
            events[i - 1]["t_s"] <= e["t_s"] <= events[i + 1]["t_s"],
            "scan out of chronology",
        )
        occupied = {j: foreign_blockers(covers, e, j) for j in e["pending"]}
        # All private episodes have their very next stage as target. A bypass therefore
        # has no outstanding claim after taking its full cover.
        denied = {}
        for j, blockers in occupied.items():
            n = j[0]
            if blockers:
                denied[j] = {"reason": "occupied_token", "occupied": blockers}
            else:
                proposed = {
                    k: v for k, v in e["owners"].items() if v != n
                } | dict.fromkeys(covers[j], n)
                claims = {
                    r: set(e["claims"][r]) if r != n else set()
                    for r in NAMES
                    if e["targets"][r] is not None
                }
                if not valid_orders(proposed, claims):
                    denied[j] = {"reason": "unsafe_allocation", "occupied": {}}
        available = set(e["pending"]) - denied.keys()
        priority = offers if raw["policy"] == "receipt" else first
        require(
            e["eligible"]
            == sorted(available, key=lambda j: (priority[j], offers[j], j))
            and e["unavailable"] == denied,
            "incorrect scan eligibility or blockers",
        )
        require(
            e["first_eligible"]
            == {j: first[j] for j in e["pending"] if first[j] <= e["t_s"]},
            "incorrect first-eligibility timestamp",
        )
        require(
            e["batch_closed"]
            == (raw["dispatch"] == "release_batch" and e["active"].get("C") == "C1"),
            "incorrect dispatch hold",
        )
    arrival = event(events, "offer", "A2")
    require(
        arrival["active"].get("C") == "C1", "C is not executing at the return request"
    )
    blockers = foreign_blockers(covers, arrival, "A2")
    target = next(t for t in covers["A2"] if t.startswith("guard:A"))
    require(
        blockers == ({target: "C"} if guard else {}),
        "return offer has the wrong occupied resources",
    )
    scan = next(
        (e for e in events if e["kind"] == "scan" and e["t_s"] == arrival["t_s"]), None
    )
    require(
        scan is not None
        and "A2" in scan["pending"]
        and (("A2" in scan["eligible"]) != guard),
        "missing or incorrect scan at the return offer",
    )
    if guard:
        c_grant = events.index(event(events, "grant", "C1"))
        c_release = events.index(event(events, "release", "C1"))
        require(
            all(e["owners"].get(target) == "C" for e in events[c_grant:c_release])
            and target not in events[c_release]["owners"],
            "C dropped the guard before reconnection",
        )
        b_grant = events.index(event(events, "grant", "B1"))
        stop = min(c_release, b_grant)
        require(
            all(
                foreign_blockers(covers, e, "A2") == {target: "C"}
                for e in events[events.index(arrival) : stop]
            ),
            "cells were not free throughout the guard-only interval",
        )
    return blockers


def audit_case(report, cfg, model, raw):
    static, covers, *_ = model
    c_start = event(raw["events"], "grant", "C1")["t_s"]
    c_stop = event(raw["events"], "release", "C1")["t_s"]
    first = {}

    def dispatch(t, available, pending):
        for job in available:
            first.setdefault(job, t)
        gate = raw["dispatch"] == "release_batch" and c_start <= t < c_stop
        ready = [j for j in available if not (gate and j in ("A2", "B1"))]
        clock = pending if raw["policy"] == "receipt" else first
        return sorted(ready, key=lambda j: (clock[j], pending[j], j))

    measured = audit_run(
        report,
        cfg,
        dict(raw, events=[e for e in raw["events"] if e["kind"] != "scan"]),
        static,
        covers,
        dispatch=dispatch,
        offer_not_before=report["offer_not_before_s"],
    )
    guard = raw["setting"] == "guarded"
    blockers = check_scans(raw, covers, first, guard)
    offer = measured["offers_s"]["A2"]
    require(
        offer < measured["offers_s"]["B1"] < c_stop,
        "offer order does not exercise guard interval",
    )
    require(
        first["A2"] >= c_stop if guard else first["A2"] == offer,
        "wrong first admissibility of A2",
    )
    if raw["dispatch"] == "immediate":
        require(
            first == measured["grants_s"],
            "single newly admissible job waited under immediate dispatch",
        )
    else:
        expected = "B1" if guard and raw["policy"] == "first_eligible" else "A2"
        require(
            first["B1"] == measured["offers_s"]["B1"]
            and first["A2"] == (c_stop if guard else offer)
            and measured["grants_s"][expected] == c_stop,
            "batched release failed to distinguish the two priorities",
        )
    return {
        "setting": raw["setting"],
        "dispatch": raw["dispatch"],
        "policy": raw["policy"],
        "supervisor_ms": round(1000 * raw["native_dt_s"]),
        "wheel_ms": round(1000 * raw["physical_dt_s"]),
        "A2_receipt_s": offer,
        "A2_blockers_at_receipt": blockers,
        "A2_first_eligible_s": first["A2"],
        "A2_grant_s": measured["grants_s"]["A2"],
        "B1_receipt_s": measured["offers_s"]["B1"],
        "B1_first_eligible_s": first["B1"],
        "B1_grant_s": measured["grants_s"]["B1"],
        "C1_release_s": c_stop,
        "grant_order": list(measured["grants_s"]),
        "parked_s": measured["parked_s"],
        "fleet_parked_s": measured["last_goal_s"],
        "min_clearance_lower_mm": measured["physical_clearance_lower_mm"],
        "max_tracking_error_upper_mm": measured["tracking_error_upper_mm"],
    }


def audit(report):
    lower = {"A1": 0.0, "C1": 30.0, "B1": 52.0, "A2": 0.0}
    require(
        report["simulator"] == "3a345497fcec3e435fb3a0a84a4f02225c8d2054"
        and report["names"] == list(NAMES)
        and report["body_radius_m"] == 0.17
        and report["tracking_allowance_m"] == 0.05
        and report["initial_live_lateral_offset_m"] == 0.025
        and report["offer_not_before_s"] == lower,
        "wrong simulator, vehicle or arrival schedule",
    )
    require(
        set(report["geometry"]) == {"guarded", "clear"}, "guard-control pair missing"
    )
    check_reflection(report["geometry"]["guarded"], report["geometry"]["clear"])
    models = {
        s: check_model(cfg, s == "guarded") for s, cfg in report["geometry"].items()
    }
    keys = [
        (
            r["setting"],
            r["dispatch"],
            r["policy"],
            (r["native_dt_s"], r["physical_dt_s"]),
        )
        for r in report["runs"]
    ]
    require(
        len(keys) == 16
        and set(keys)
        == set(
            product(
                ("guarded", "clear"),
                ("immediate", "release_batch"),
                ("receipt", "first_eligible"),
                ((0.05, 0.01), (0.025, 0.005)),
            )
        ),
        "incomplete guard comparison matrix",
    )
    paths = check_trajectories(report)
    results, matched = [], {}
    for r in report["runs"]:
        raw = dict(r, **paths[r["trajectory_id"]])
        row = audit_case(
            report, report["geometry"][r["setting"]], models[r["setting"]], raw
        )
        results.append(row)
        key = r["native_dt_s"], r["setting"], r["dispatch"]
        # The policies share both their physical prefix and all pre-choice
        # ownership. Only the batched guarded pair can select different jobs.
        if key[1:] == ("guarded", "release_batch"):
            cut = row["C1_release_s"]
            signature = (
                [v for v in raw["trace"] if v[0] <= cut],
                [v for v in raw["physical_trace"] if v[0] <= cut],
                [
                    (e["kind"], e["ticket"], e["t_s"], e["owners"])
                    for e in raw["events"]
                    if e["t_s"] < cut
                ],
            )
        else:
            signature = r["trajectory_id"]
        require(
            key not in matched or matched[key] == signature,
            "unmatched policies on a common prefix",
        )
        matched[key] = signature
    zones = models["guarded"][2]
    return {
        "guard": models["guarded"][3],
        "C1_witness_on_A_reconnect": models["guarded"][4],
        "A2_cell_count": len(zones["A2"]),
        "A2_B1_shared_cells": len(zones["A2"] & zones["B1"]),
        "A2_C1_shared_cells": len(zones["A2"] & zones["C1"]),
        "runs": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", nargs="?", type=Path, default=HERE / "guard_requests.json.gz"
    )
    parser.add_argument("--lean", type=Path, help="export all recorded Banker orders")
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        report = json.load(source)
    result = audit(report)
    if args.lean:
        args.lean.write_text(
            certificate(
                report["runs"],
                "GuardRequestOrders",
                "the reconnect-guard experiment by verify_guard_requests.py",
            )
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
