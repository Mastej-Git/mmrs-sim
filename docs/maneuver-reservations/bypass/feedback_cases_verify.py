"""Audit the two wheel laws, the stopped transfers, and continuous clearance from the release traces."""

import argparse
import gzip
import json
import math
from hashlib import sha256
from itertools import pairwise, product
from pathlib import Path

from revised_aisles_verify import check_motion, reported_permissions, wheel_step
from verify import audit_transitions, require
from verify_guard_requests import audit_case, check_model, check_reflection
from verify_layouts import read_geometry
from verify_tracking import angle, control_eval, planar

HERE = Path(__file__).parent
SIMULATOR = "3a345497fcec3e435fb3a0a84a4f02225c8d2054"
TOL = 1e-8


def command_wheels(law, pose, start, end, ds, h, yaw=1.9):
    """Independently reconstruct the commanded wheels after rate and magnitude limiting."""
    x, y, theta, left, right = pose
    speed = ds / h
    if law not in ("kanayama", "samson"):
        raise ValueError(f"unknown law {law}")
    if speed < 1e-10:
        v = omega = 0.0
    else:
        dx, dy = start[0] - x, start[1] - y
        err_x = dx * math.cos(theta) + dy * math.sin(theta)
        err_y = dy * math.cos(theta) - dx * math.sin(theta)
        err_th = angle(start[2] - theta)
        v = speed * math.cos(err_th) + 3.0 * err_x
        yaw_ff = angle(end[2] - start[2]) / h
        if law == "samson":
            sinc = math.sin(err_th) / err_th if err_th else 1.0
            omega = yaw_ff + speed * (40.0 * err_y * sinc + 10.0 * err_th)
        else:
            omega = yaw_ff + speed * (40.0 * err_y + 10.0 * math.sin(err_th))
    omega = max(-yaw, min(yaw, omega))
    a, b = v - 0.233 / 2 * omega, v + 0.233 / 2 * omega
    scale = max(1.0, abs(a) / 0.306, abs(b) / 0.306)
    a, b = a / scale, b / scale
    ratio = max(abs(a - left), abs(b - right)) / (0.9 * h)
    if ratio <= 1.0:
        return a, b
    return left + (a - left) / ratio, right + (b - right) / ratio


def reference_heading(piece, u):
    derivative = [(v[0] - p[0], v[1] - p[1]) for p, v in pairwise(piece)]
    dx, dy = control_eval(derivative, u)
    return math.atan2(dy, dx)


def upper_mm(meters):
    return math.ceil(1.0e6 * meters) / 1000


def replay_tracking(run, paths, names):
    """Use a nearest temporal endpoint for set-distance bounds; synchronous errors stay sampled."""
    poses = run["initial"]
    refs = run["initial_reference"]
    goals = run["goal_s"]
    h = run["h"]
    initial_guides = run.get("initial_guide", run.get("initial_guide_xy"))
    t0 = run.get("offer_s", 0.0)
    observed = [[t0, initial_guides, poses]] if len(names) == 3 else None
    require(
        all(
            abs(planar(p, q) - run["initial_offset_m"]) < TOL
            for p, q in zip(poses[:1] if len(names) == 2 else poses, initial_guides)
        ),
        "wrong offset",
    )
    jumps = {}
    if "switches" in run:
        for e in run["events"]:
            if e["kind"] == "grant":
                jumps[e["t_s"], names.index(e["robot"])] = run["switches"][e["ticket"]]
    require(
        set(goals) == set(names) and run["native_contacts"] == 0,
        "unfinished or contact",
    )
    ctl = max(planar(p, q) for p, q in zip(poses, refs))
    smoothing = max(planar(q, g) for q, g in zip(refs, initial_guides))
    nom_bound = max(planar(p, q) for p, q in zip(poses, initial_guides)) + TOL
    ref_bound = ctl + TOL
    squared, count = 0.0, 0
    prev_guides = initial_guides
    # Compare timed inputs across feedback laws without storing them a second time.
    reference_input = sha256()
    reference_input.update(json.dumps(refs, separators=(",", ":")).encode())
    reference_input.update(
        json.dumps(
            run.get("switches", {}), separators=(",", ":"), sort_keys=True
        ).encode()
    )
    for j, row in enumerate(run["trace"]):
        now = round(t0 + j * h, 9)
        updated, next_refs, guides = [], [], []
        require(len(row) == len(names), "missing wheel trace column")
        for i, (p, values, n) in enumerate(zip(poses, row, names)):
            left, right, k, u, x, y, theta, ds = values
            require(
                0 <= k < len(paths[n]) and 0 <= u <= 1 and ds >= -1.0e-10,
                "bad reference coordinate",
            )
            piece = paths[n][k]
            start = refs[i]
            if (now, i) in jumps:
                old, new = jumps[now, i]
                require(
                    planar(start, old) < TOL and abs(angle(start[2] - old[2])) < TOL,
                    "switch source differs",
                )
                start = new
            end = [x, y, theta]
            require(
                all(math.isfinite(z) for z in (*end, ds, left, right)),
                "nonfinite reference",
            )
            expected = command_wheels(run["feedback"], p, start, end, ds, h)
            require(
                max(abs(l - r) for l, r in zip(expected, (left, right))) < 1.0e-8,
                f"wheel command disagrees with feedback at {now} for {n}",
            )
            q, speed = wheel_step(p, (left, right), h)
            guide = control_eval(piece, u)
            e0, e1 = planar(p, start), planar(q, end)
            ctl = max(ctl, e0, e1)
            smoothing = max(
                smoothing, planar(start, prev_guides[i]), planar(end, guide)
            )
            ref_bound = max(ref_bound, max(e0, e1) + speed * h / 2 + TOL)
            nom_bound = max(
                nom_bound,
                max(planar(p, prev_guides[i]), planar(q, guide)) + speed * h / 2 + TOL,
            )
            if ds > 1.0e-10:
                squared += e1 * e1
                count += 1
            if observed is not None:
                guide = (*guide, reference_heading(piece, u))
            updated.append(q)
            next_refs.append(end)
            guides.append(guide)
        reference_input.update(
            json.dumps([v[2:] for v in row], separators=(",", ":")).encode()
        )
        poses, refs, prev_guides = updated, next_refs, guides
        if observed is not None:
            observed.append([round(now + h, 9), guides, poses])
    require(
        all(
            max(abs(a - b) for a, b in zip(p, q)) < TOL
            for p, q in zip(poses, run["final"])
        ),
        "wrong final poses",
    )
    require(
        abs(t0 + h * len(run["trace"]) - run["end_s"]) < TOL and count > 0,
        "truncated wheel trace",
    )
    rms_mm = 1000 * math.sqrt(squared / count)
    return {
        "sampled_controller_max_mm": upper_mm(ctl),
        "sampled_smoothing_max_mm": upper_mm(smoothing),
        "continuous_distance_to_guide_upper_mm": upper_mm(nom_bound),
        "continuous_distance_to_reference_upper_mm": upper_mm(ref_bound),
        "moving_sample_controller_rms_mm": round(rms_mm, 6),
        "moving_samples": count,
        "wheel_intervals": len(run["trace"]),
        "input_signature": reference_input.hexdigest(),
        "goal_error_mm": {
            n: upper_mm(planar(p, paths[n][-1][-1])) for n, p in zip(names, poses)
        },
    }, observed


def inspect_run(run, geometry, model=None):
    if run["setting"] == "cross_reference":
        names = ["A", "B"]
        paths = {"A": geometry["revised_path_A"], "B": geometry["nominal"]["B"]}
        summary, _ = replay_tracking(run, paths, names)
        _, tokens, cover, _ = read_geometry(geometry)
        allocations, _ = audit_transitions(
            {"events": run["fixed_events"]}, tokens, cover, geometry["reconnect"]
        )
        reported_permissions(run, geometry)
        slim = [[r[:6] for r in tick] for tick in run["trace"]]
        checked = check_motion(
            run, geometry, slim, allocations, initial_offset=run["initial_offset_m"]
        )
        require(run["accepted"] and run["verdict"] == "accepted", "offer not admitted")
        summary.update(
            clearance_lower_mm=checked["clearance_lower_mm"],
            grants_s={"A": run["offer_s"]},
            rejoins_s={"A": checked["rejoin"]["time_s"]},
            rejoin_error_mm={"A": checked["rejoin"]["error_mm"]},
        )
    else:
        names = ["A", "B", "C"]
        paths = geometry["actual"]
        summary, observed = replay_tracking(run, paths, names)
        raw = {
            "setting": run["setting"],
            "policy": "receipt",
            "dispatch": "immediate",
            "events": run["events"],
            "physical_goal_s": run["goal_s"],
            "native_dt_s": run["dt"],
            "physical_dt_s": run["h"],
            "native_collisions": run["native_contacts"],
            "trace": run["native_trace"],
            "physical_trace": observed,
        }
        report = {
            "offer_not_before_s": {"A1": 0.0, "C1": 30.0, "B1": 52.0, "A2": 0.0},
            "initial_live_lateral_offset_m": run["initial_offset_m"],
            "body_radius_m": 0.17,
            "tracking_allowance_m": 0.05,
        }
        checked = audit_case(report, geometry, model, raw)
        grants, rejoins, errors = {}, {}, {}
        indexed = {t: poses for t, _, poses in observed}
        for e in raw["events"]:
            if e["kind"] == "grant":
                grants[e["ticket"]] = e["t_s"]
            elif e["kind"] == "release":
                job, t = e["ticket"], e["t_s"]
                p = indexed[t][names.index(e["robot"])]
                require(p[3:] == [0, 0], "release with moving wheels")
                rejoins[job] = t
                errors[job] = upper_mm(
                    planar(p, geometry["patches"][job]["pieces"][-1][-1])
                )
        summary.update(
            clearance_lower_mm=checked["min_clearance_lower_mm"],
            grants_s=grants,
            rejoins_s=rejoins,
            rejoin_error_mm=errors,
            guard_wait_s=round(checked["A2_grant_s"] - checked["A2_receipt_s"], 9),
            blocked_at_receipt=checked["A2_blockers_at_receipt"],
        )
    return dict(
        setting=run["setting"],
        feedback=run["feedback"],
        offset_mm=round(1000 * run["initial_offset_m"]),
        dt_ms=round(1000 * run["dt"]),
        wheel_ms=round(1000 * run["h"]),
        goals_s=run["goal_s"],
        fleet_s=max(run["goal_s"].values()),
        **summary,
    )


def verify(archive):
    results, matched = [], {}
    with gzip.open(archive, "rt") as source:
        header = json.loads(next(source))
        require(
            header["simulator"] == SIMULATOR
            and set(header["geometry"]) == {"cross_reference", "guarded", "clear"},
            "unexpected revision or fixtures",
        )
        g = header["geometry"]
        check_reflection(g["guarded"], g["clear"])
        models = {n: check_model(g[n], n == "guarded") for n in ("guarded", "clear")}
        for line in source:
            run = json.loads(line)
            row = inspect_run(run, g[run["setting"]], models.get(run["setting"]))
            key = row["setting"], row["dt_ms"], row["offset_mm"]
            identity = (run["initial"], run["references"], row["input_signature"])
            require(
                key not in matched or identity == matched[key],
                "unmatched initial states, guides or timed reference inputs",
            )
            matched[key] = identity
            results.append(row)
    keys = [
        (r["setting"], r["feedback"], r["offset_mm"], (r["dt_ms"], r["wheel_ms"]))
        for r in results
    ]
    require(
        len(keys) == 24
        and set(keys)
        == set(product(g, ("samson", "kanayama"), (10, 25), ((50, 10), (25, 5)))),
        "incomplete trial matrix",
    )
    return {
        "simulator": SIMULATOR,
        "wheel_intervals": sum(r["wheel_intervals"] for r in results),
        "runs": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, nargs="?", default=HERE / "feedback_cases.jsonl.gz"
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.archive), indent=2))
