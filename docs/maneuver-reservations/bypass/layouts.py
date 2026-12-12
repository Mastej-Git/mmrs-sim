"""Run paired fixed-plant and native supervisors on crossing and adjacent-aisle layouts."""

import argparse
import gzip
import json
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

from experiment import SIMULATOR, load_dependencies, model_id, run
from live_tracking import live_run
from tracking import GOAL_TOLERANCE

IDEAL = ("native_stock", "native_offered", "native_matched_stops", "fixed_nominal", "fixed")
LIVE = ("native_matched_stops", "fixed")
CLOCKS = ((0.05, 0.01), (0.025, 0.005))
OFFSET_M = 0.025

# name, kind of neighbouring route, its fixed coordinate, interior break on
# the nominal eastbound route (None joins the two middle stages), bypass side.
SETTINGS = (
    ("cross_reference", "crossing", 2.00, 2.00, 1),
    ("cross_early", "crossing", 0.80, 2.00, 1),
    ("cross_late", "crossing", 2.40, 2.00, 1),
    ("cross_partition", "crossing", 2.00, 2.85, 1),
    ("cross_right", "crossing", 2.00, 2.00, -1),
    ("parallel_toward", "parallel", 1.20, None, 1),
    ("parallel_away", "parallel", 1.20, None, -1),
    ("parallel_far", "parallel", 1.55, None, 1),
)


def nominal_paths(kind, coordinate, partition):
    eastward = [-1.0, 0.0, 3.8, 5.0]
    if partition is not None:
        eastward.insert(2, partition)
    a = [(x, 0.0) for x in eastward]
    if kind == "crossing":
        b = [(coordinate, y) for y in (-4.0, -1.7, 0.35, 1.8, 3.0)]
    else:
        b = [(x, coordinate) for x in (-4.0, -1.7, -0.1, 2.1, 4.0, 6.0)]
    return {name: [list(pair) for pair in pairwise(points)] for name, points in (("A", a), ("B", b))}


def observe_offer(fleet, evaluation):
    """Record the native horizons and mapped resources inspected by RouteBypass.check."""
    observer = {}
    check = fleet.bypass.check
    old_horizons = [
        min(robot.coord.total, fleet.net_supervisor.horizon(robot.id)) for robot in fleet.agvs
    ]

    def inspect(mmrs, stages, robot_id, end_s):
        robot_stage = stages[robot_id]
        owners = {resource: i for i, stage in stages.items() for resource in stage.resources}
        ahead = mmrs.routes[robot_id].acquisitions[robot_stage.acquired:]
        blocked = {
            str(resource): owners[resource]
            for action in ahead if action.ref_s < end_s
            for resource in sorted(action.resources) if owners.get(resource, robot_id) != robot_id
        }
        marking = mmrs.marking_of(stages)
        order = mmrs.sequential_order(marking)
        sequence = mmrs.order_sequence(order, marking) if order is not None else []
        transitions = {name: mmrs.net.transitions[name] for name in sequence}
        observer.update(
            old_native_horizons_capped_to_route_m=old_horizons,
            mapped_safe_order=order,
            mapped_holdings={i: sorted(stage.resources) for i, stage in stages.items()},
            remaining_acquisitions_A=[
                {"s": action.ref_s, "resources": sorted(action.resources)} for action in ahead
            ],
            end_s=end_s,
            resources_needed_before_rejoin_held_by_neighbour=blocked,
            completion_firing_witness={
                "initial_marking": dict(marking),
                "final_marking": dict(mmrs.final_marking),
                "sequence": sequence,
                "transitions": {
                    n: {"inputs": t.inputs, "outputs": t.outputs} for n, t in transitions.items()
                },
                "capacities": {n: p.capacity for n, p in mmrs.net.places.items()},
            },
        )
        return check(mmrs, stages, robot_id, end_s)

    with patch.object(fleet.bypass, "check", new=inspect):
        verdict, candidate = fleet.bypass.evaluate(*evaluation)
    return verdict, candidate, {"native_check": observer}


def layout_trials(kernel, profile, name, kind, coordinate, partition, side):
    paths = nominal_paths(kind, coordinate, partition)
    layout = {
        "name": name,
        "settings": {
            "neighbour_route": kind,
            "neighbour_fixed_coordinate_m": coordinate,
            "interior_partition_x_m": partition,
            "bypass_side": side,
        },
        "runs": [],
        "live": [],
    }
    for dt, h in CLOCKS:
        for policy in IDEAL:
            geometry, result = run(
                kernel, dt, policy, nominal=paths, side=side, observe_check=observe_offer
            )
            if geometry != layout.setdefault("geometry", geometry):
                raise ValueError(f"{name}: policy-specific offered geometry")
            layout["runs"].append(result)
        for policy in LIVE:
            result = live_run(
                kernel, policy, dt, h, OFFSET_M, profile.max_angular_speed, nominal=paths, side=side
            )
            layout["live"].append(result)
    return layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("model", type=Path, help="paper for the bundled controller, or a pinned model checkout")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    kernel = load_dependencies(args.simulator, args.model)
    from control.RobotProfile import load_profile

    profile = load_profile("turtlebot4")
    result = {
        "simulator": SIMULATOR,
        "model": model_id(args.model),
        "vehicle": {
            "wheel_track_m": profile.wheel_separation,
            "wheel_speed_limit_m_s": profile.max_wheel_speed,
            "yaw_limit_rad_s": profile.max_angular_speed,
            "wheel_rate_limit_m_s2": profile.max_acceleration,
            "radius_m": profile.radius,
            "tracking_allowance_m": profile.tracking_tolerance,
            "goal_tolerance_m": GOAL_TOLERANCE,
        },
        "layouts": [],
    }
    for setting in SETTINGS:
        layout = layout_trials(kernel, profile, *setting)
        result["layouts"].append(layout)
        print(layout["name"], len(layout["runs"]), len(layout["live"]), flush=True)
    payload = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(payload, compresslevel=8, mtime=0))


if __name__ == "__main__":
    main()
