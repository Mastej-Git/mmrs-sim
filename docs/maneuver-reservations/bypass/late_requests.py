"""Three service requests for shared bypass cells, executed by the pinned MMRS simulator.

Run as python late_requests.py <simulator-checkout> paper --output late_requests.json.gz.
"""

import argparse
import gzip
import json
from itertools import pairwise
from pathlib import Path

from dual_bypass import (
    CLOCKS,
    LATERAL_OFFSET,
    ROUTES as TWO_ROUTES,
    DualSupervisor,
    WheelIntegration,
    propose,
)
from experiment import (
    DWELL,
    ENTRY,
    SIMULATOR,
    TOL,
    load_dependencies,
    model_id,
    native_state,
    new_fleet,
)
from fixture_geometry import build_certificate

ROUTES = {**TWO_ROUTES, "C": [(-1.0, 2.4), (0.0, 2.4), (4.8, 2.4), (6.0, 2.4)]}
PATHS = {
    n: [list(pair) for pair in pairwise(waypoints)] for n, waypoints in ROUTES.items()
}
BENDS = {"A": (1, 0.9), "B": (-1, 0.9), "C": (-1, 1.5)}
DELAY_S = {"during": 5.0, "after": 21.0}


def proposals(fleet):
    patches = {}
    certificates = {}
    for i, (n, (side, offset)) in enumerate(BENDS.items()):
        p = propose(fleet, i, side, offset)
        g = build_certificate(p["pieces"], PATHS, p["reconnect"], robot=n)
        g["grid_index_ranges"][0][1] = 15
        patches[n], certificates[n] = p, g
    return {"patches": patches, "certificates": certificates}


def run(kernel, scenario, policy, dt, h):
    from control.StageTransitionControl import ControlMethod

    fleet = new_fleet(PATHS, names=ROUTES)
    geometry = proposals(fleet)
    sup = DualSupervisor(
        kernel, fleet, geometry["patches"], geometry["certificates"], ()
    )
    fleet.set_control_method(ControlMethod.DEFAULT)
    fleet.net_supervisor = sup
    native = [[0.0, [native_state(r) for r in fleet.agvs]]]
    parked = None
    offers = {}
    wheels = None
    for tick in range(round(125 / dt)):
        now = round(tick * dt, 9)
        if parked is None and all(sup.transfer_ready(n, ENTRY) for n in ROUTES):
            parked = tick
        if parked is not None and (tick - parked) * dt >= DWELL - TOL:
            if not offers and h is not None:
                wheels = WheelIntegration(fleet, sup, dt, h, ROUTES)
            for n in ROUTES:
                if n in offers or (
                    n == "C" and now < offers["A"] + DELAY_S[scenario] - TOL
                ):
                    continue
                offers[n] = now
                sup.pending.add(n)
                sup.emit("offer", n)
        direction = 1 if policy == "fifo" else -1
        # The original arrival time survives every refusal. The robot name resolves simultaneous offers.
        sup.order = sorted(sup.pending, key=lambda n: (direction * offers[n], n))
        fleet.step_all(dt)
        native.append(
            [round((tick + 1) * dt, 9), [native_state(r) for r in fleet.agvs]]
        )
        if fleet.all_finished() and (
            wheels is None or len(wheels.goals) == len(ROUTES)
        ):
            break
    else:
        raise RuntimeError(
            f"Unfinished at {now}s ({scenario}, {policy}): {sup.events[-1]}"
        )
    if any(
        sup.state.maneuver[n] is not None or sup.state.episode[n].target is not None
        for n in ROUTES
    ):
        raise AssertionError("Open episode or maneuver at goal")
    return geometry, dict(
        arrival=scenario,
        policy=policy,
        native_dt_s=dt,
        physical_dt_s=h,
        offer_s=offers,
        events=sup.events,
        attempts=dict(sup.attempts),
        trace=native,
        completion_s={
            list(ROUTES)[i]: round(t, 9) for i, t in fleet.finish_times.items()
        },
        physical_trace=wheels.trace if wheels else [],
        physical_goal_s=wheels.goals if wheels else {},
        native_collisions=fleet.collision_count,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    kernel = load_dependencies(args.simulator, args.model)
    data = dict(
        simulator=SIMULATOR,
        model=model_id(args.model),
        names=list(ROUTES),
        nominal=PATHS,
        body_radius_m=0.17,
        tracking_allowance_m=0.05,
        initial_live_lateral_offset_m=LATERAL_OFFSET,
        third_arrival_delay_s=DELAY_S,
        native_columns=[
            "x_m",
            "y_m",
            "heading_rad",
            "s_m",
            "v_m_s",
            "horizon_m",
            "curve_idx",
            "curve_t",
        ],
        physical_columns=["x_m", "y_m", "heading_rad", "left_m_s", "right_m_s"],
        runs=[],
    )
    for arrival in DELAY_S:
        for policy in ("fifo", "newest"):
            for dt, h1 in CLOCKS:
                for h in (None, h1):
                    geometry, r = run(kernel, arrival, policy, dt, h)
                    if data.setdefault("geometry", geometry) != geometry:
                        raise ValueError("Geometry changed between runs")
                    data["runs"].append(r)
                    print(
                        arrival,
                        policy,
                        dt,
                        h,
                        [
                            (e["robot"], e["t_s"])
                            for e in r["events"]
                            if e["kind"] == "start_maneuver"
                        ],
                        r["physical_goal_s"] or r["completion_s"],
                        flush=True,
                    )
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(payload, compresslevel=8, mtime=0))


if __name__ == "__main__":
    main()
