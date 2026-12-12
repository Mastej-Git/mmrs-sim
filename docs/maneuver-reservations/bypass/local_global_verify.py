"""Independently replay the two-robot locking comparison using the standard library."""
import argparse
import gzip
from hashlib import sha256
from itertools import pairwise, product
import json
from pathlib import Path

from verify import require
from verify_dual_bypass import NAMES, audit_run, encode_orders, model

HERE = Path(__file__).resolve().parent
SIMULATOR = "3a345497fcec3e435fb3a0a84a4f02225c8d2054"
TOKEN = "zone:fleet-maneuver"


def check_pair_geometry(geometries):
    shared, disjoint = (geometries[key] for key in ("shared", "disjoint"))
    common = shared["cells"]["A"] & shared["cells"]["B"]
    require(len(common) == 8 and disjoint["cells"]["A"].isdisjoint(disjoint["cells"]["B"]),
            "wrong shared or disjoint cell covers")
    require(shared["revised"]["A"] == disjoint["revised"]["A"], "A also changed when B was reflected")
    pairs = zip(shared["maneuvers"]["B"], disjoint["maneuvers"]["B"], strict=True)
    for a, b in pairs:
        for (x1, y1), (x2, y2) in zip(a, b, strict=True):
            require(x1 == x2 and abs(y1 + y2 - 2*shared["nominal"]["B"][0][0][1]) < 1e-14,
                    "B's two offers are not a reflection in its nominal aisle")
    straight = shared["maneuvers"]["A"][2]
    require(straight == shared["maneuvers"]["B"][2] and
            all(p[1] == straight[0][1] for p in straight) and straight[-1][0] - straight[0][0] == 0.5,
            "shared pair does not coincide along the half-metre subarc")
    return {"shared_cells": sorted(common), "shared_straight_length_m": 0.5, "disjoint_common_cells": 0}


def cover_for_policy(geometry, policy):
    require(policy in ("local", "global"), "unknown locking rule")
    covers = {r: v | ({TOKEN} if policy == "global" else set()) for r, v in geometry["covers"].items()}
    return dict(geometry, covers=covers)


def moving_together(run, grants, releases):
    """The endpoint wheel speeds are applied on the whole preceding substep."""
    h = run["physical_dt_s"]
    lower, upper = max(grants.values()), min(releases.values())
    ticks = 0
    for (t, _, _), (tn, _, poses) in pairwise(run["physical_trace"]):
        if lower <= t and tn <= upper and all(p[3] + p[4] != 0.0 for p in poses):
            ticks += 1
    overlap = max(0.0, upper-lower)
    seconds = round(ticks*h, 9)
    require(seconds <= overlap+1e-8, "wheel overlap exceeds reservation overlap")
    return round(overlap, 9), seconds


def check_paired_outcomes(outcomes):
    for order, dt in product(("AB", "BA"), (.05, .025)):
        shared = [outcomes["shared", order, dt, p] for p in ("local", "global")]
        disjoint = [outcomes["disjoint", order, dt, p] for p in ("local", "global")]
        require(shared[0]["trajectory_id"] == shared[1]["trajectory_id"],
                "the extra lock altered an already-serialized trajectory")
        local, locked = disjoint
        require(local["grant_s"] == dict.fromkeys(NAMES, local["offer_s"])
                and local["both_moving_on_bypasses_s"] > 0, "disjoint local case lost concurrency")
        for r in [*shared, locked]:
            require(r["reservation_overlap_s"] == r["both_moving_on_bypasses_s"] == 0,
                    "serialized reservations unexpectedly overlap")
        opposite = outcomes["disjoint", order[::-1], dt, "local"]
        require(local["trajectory_id"] == opposite["trajectory_id"],
                "service order changed a disjoint local trajectory")


def audit(report):
    require(report["simulator"] == SIMULATOR and report["model"].startswith("paper-reservation-reference@sha256:")
            and report["global_token"] == "fleet-maneuver" and report["names"] == list(NAMES)
            and report["body_radius_m"] == .17 and report["tracking_allowance_m"] == .05
            and report["initial_live_lateral_offset_m"] == .010, "wrong study dimensions or provenance")
    geometries = {k: model(report, k) for k in ("shared", "disjoint")}
    geometry_result = check_pair_geometry(geometries)
    for key, trajectories in report["trajectories"].items():
        encoded = json.dumps(trajectories, separators=(",", ":"), allow_nan=False).encode()
        require(sha256(encoded).hexdigest() == key, "trajectory checksum mismatch")
    results = {}
    anchors = {}
    for rec in report["runs"]:
        run = dict(rec, **report["trajectories"][rec["trajectory_id"]])
        order = "".join(run["order"])
        key = (run["setting"], order, run["native_dt_s"], run["policy"])
        require(key not in results and run["physical_dt_s"]*5 == run["native_dt_s"], "duplicate or invalid clock")
        g = cover_for_policy(geometries[run["setting"]], run["policy"])
        out = audit_run(report, g, run)
        t0 = run["offer_s"]
        anchor = (t0, [s for s in run["trace"] if s[0] <= t0], run["physical_trace"][0])
        require(anchors.setdefault(run["native_dt_s"], anchor) == anchor, "different offer state")
        starts, finishes = out["grant_s"], out["release_s"]
        overlap, moving = moving_together(run, starts, finishes)
        out.update(policy=run["policy"], trajectory_id=run["trajectory_id"], wait_s={r: round(t-t0, 9)
                   for r, t in starts.items()}, reservation_overlap_s=overlap, both_moving_on_bypasses_s=moving,
                   fleet_parked_s=max(out["parked_s"].values()))
        results[key] = out
    require(set(results) == set(product(geometries, ("AB", "BA"), (.05, .025), ("local", "global"))),
            "incomplete comparison matrix")
    require(set(report["trajectories"]) == {r["trajectory_id"] for r in results.values()}, "unused trajectory")
    check_paired_outcomes(results)
    return dict(geometry=geometry_result, runs=list(results.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=HERE / "local_global.json.gz")
    parser.add_argument("--lean", type=Path, help="write the finite Banker proof")
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        report = json.load(source)
    result = audit(report)
    if args.lean:
        args.lean.write_text(encode_orders(report["runs"], "LocalGlobalOrders", "the locking experiment"))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
