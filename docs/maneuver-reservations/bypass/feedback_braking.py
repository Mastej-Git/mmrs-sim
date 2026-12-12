"""Live stopped-bypass trials with a prospective brake on the revised smoothed guide."""

import argparse
import gzip
import json
import math
from dataclasses import replace
from pathlib import Path

from experiment import NAMES, load_dependencies, model_id, new_fleet
from layouts import CLOCKS, SETTINGS, nominal_paths
from live_tracking import reference as guide_pose
from live_tracking import stopped
from revised_aisles import (
    SIMULATOR,
    RevisedFixed,
    approach,
    proposal,
    reference_samples,
)
from tracking import Plant, braking_enclosure, next_stop_enclosure, xy_gap

OFFSETS = (0.010, 0.025)
YAW_CAPS = (1.90, 0.30, 0.15)
LAWS = ("kanayama", "samson")


def waypoints(robot, coordinates):
    """Parameter witnesses on the nominal path paired with the timed spline reference."""
    arc, poses = reference_samples(robot, coordinates)
    return [
        [*robot.coord.locate(float(s)), float(length), *map(float, pose)]
        for s, length, pose in zip(coordinates, arc, poses, strict=True)
    ]


def run_trial(kernel, geometry, patch, law, offset, yaw, dt, h):
    import numpy as np
    from control import Bezier
    from control.StageTransitionControl import ControlMethod

    fleet = new_fleet(geometry["nominal"])
    fleet.set_control_method(ControlMethod.DEFAULT)
    events = []
    fixed = RevisedFixed(kernel, fleet, geometry, patch, events)
    fleet.net_supervisor = fixed
    offer = approach(fleet, fixed, dt)
    coords = [r.get_s() for r in fleet.agvs]
    starts = [guide_pose(r, s) for r, s in zip(fleet.agvs, coords)]
    plants = [
        Plant(
            *p,
            r.motion_controller.current_velocity,
            r.motion_controller.current_velocity,
        )
        for p, r in zip(starts, fleet.agvs)
    ]
    plants[0].x -= offset * math.sin(plants[0].theta)
    plants[0].y += offset * math.cos(plants[0].theta)
    initial = [p.record() for p in plants]
    # The reference generator keeps its original TurtleBot profile. Only the
    # wheel actuators lose yaw authority, identically in the two treatments.
    profile = replace(fleet.agvs[0].profile, max_angular_speed=yaw)
    for r, p in zip(fleet.agvs, plants):
        r.get_render_pos = lambda p=p: np.asarray([p.x, p.y])

    def gate(kind, name):
        i = NAMES.index(name)
        r, p = fleet.agvs[i], plants[i]
        return (
            stopped(p)
            and xy_gap(p.record(), guide_pose(r, r.get_s()))
            <= profile.tracking_tolerance
        )

    fixed.physical_gate = gate
    fixed.active_offer = True
    fixed.update()
    fixed.active_offer = False
    if not (geometry["admissible_reference"] and fixed.installed):
        raise ValueError("the matched crossing must admit the offered maneuver")

    def guide(i, q):
        k, u = q[:2]
        return Bezier.point(fleet.agvs[i].path[k], u)

    sample = [waypoints(r, [s])[0] for r, s in zip(fleet.agvs, coords)]
    first_sample = sample
    trace = []
    alarm = None
    gap_limit = profile.tracking_tolerance
    if any(
        braking_enclosure(p, guide(i, sample[i]), h, profile) > gap_limit
        for i, p in enumerate(plants)
    ):
        raise ValueError("initial wheels cannot stop inside their active covers")
    steps = round(dt / h)
    contact = fleet._check_physical_collisions

    def apply(targets):
        row = []
        for p, target in zip(plants, targets):
            p.advance(target, h, profile)
            row.append([float(p.left), float(p.right)])
        trace.append({"ref": sample, "wheels": row})

    def advance():
        nonlocal sample, alarm
        ends = [r.get_s() for r in fleet.agvs]
        schedules = [
            waypoints(r, np.linspace(start, end, steps + 1))
            for r, start, end in zip(fleet.agvs, coords, ends)
        ]
        for j in range(1, steps + 1):
            nxt = [s[j] for s in schedules]
            cmds = [
                p.follow(q[3:], n[3:], n[2] - q[2], h, feedback=law)
                for p, q, n in zip(plants, sample, nxt)
            ]
            predicted = [
                next_stop_enclosure(
                    p, cmd, guide(i, sample[i]), guide(i, nxt[i]), h, profile
                )
                for i, (p, cmd) in enumerate(zip(plants, cmds))
            ]
            if max(predicted) > gap_limit:
                current = [
                    braking_enclosure(p, guide(i, sample[i]), h, profile)
                    for i, p in enumerate(plants)
                ]
                if max(current) > gap_limit:
                    raise ValueError(
                        "the previous accepted step did not preserve the fallback stop"
                    )
                denied = [replace(p) for p in plants]
                for p, target in zip(denied, cmds):
                    p.advance(target, h, profile)
                alarm = {
                    "step": len(trace),
                    "current_bounds_m": current,
                    "candidate_bounds_m": predicted,
                    "proposed_ref": nxt,
                    "proposed_wheels": [[p.left, p.right] for p in denied],
                    "allocation": fixed.snapshot(),
                }
                break
            sample = nxt
            apply(cmds)
        coords[:] = ends
        contact()

    fleet._check_physical_collisions = advance
    for _ in range(round(110 / dt)):
        fleet.step_all(dt)
        if alarm:
            # Discard the unused part of the native tick. No supervisor tick,
            # reference advance, new grant or release is permitted during braking.
            while any(not stopped(p) for p in plants):
                apply([(0.0, 0.0)] * len(plants))
            break
        if fleet.all_finished() and all(map(stopped, plants)):
            break
    else:
        raise RuntimeError("mission neither parked nor braked to rest")
    if alarm and alarm["allocation"] != fixed.snapshot():
        raise ValueError("allocation changed while braking")
    return {
        "law": law,
        "offset_m": offset,
        "yaw_rad_s": yaw,
        "dt_s": dt,
        "h_s": h,
        "offer_s": offer,
        "initial": initial,
        "initial_ref": first_sample,
        "events": events,
        "alarm": alarm,
        "trace": trace,
        "final_allocation": fixed.snapshot(),
        "final": [p.record() for p in plants],
        "rejoined": fixed.rejoined,
        "native_finished": fleet.all_finished(),
        "native_contacts": fleet.collision_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("--model", default=Path("paper"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    kernel = load_dependencies(args.simulator, args.model, simulator_revision=SIMULATOR)
    name, kind, coord, split, side = SETTINGS[0]
    nominal = nominal_paths(kind, coord, split)
    prototype = new_fleet(nominal)
    geometry, patch = proposal(prototype, nominal, side)
    # Retain the native polynomial coefficients so an independent reader can
    # check every sampled spline position and tangent without scipy.
    splines = []
    for ref in (patch["reference"], prototype.agvs[1].reference):
        splines.append(
            [
                {
                    "offset": offset,
                    "knots": spline.x.tolist(),
                    "coefficients": spline.c.tolist(),
                }
                for offset, spline in zip(ref.offsets, ref.splines)
            ]
        )
    output = {
        "simulator": SIMULATOR,
        "model": model_id(args.model),
        "layout": name,
        "geometry": geometry,
        "splines": splines,
        "runs": [],
    }
    for dt, h in CLOCKS:
        for yaw in YAW_CAPS:
            for offset in OFFSETS:
                for law in LAWS:
                    r = run_trial(kernel, geometry, patch, law, offset, yaw, dt, h)
                    output["runs"].append(r)
                    print(
                        law,
                        offset,
                        yaw,
                        dt,
                        "braked" if r["alarm"] else "finished",
                        flush=True,
                    )
    with (
        args.output.open("wb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as zipped,
    ):
        zipped.write(
            json.dumps(
                output, allow_nan=False, sort_keys=True, separators=(",", ":")
            ).encode()
        )


if __name__ == "__main__":
    main()
