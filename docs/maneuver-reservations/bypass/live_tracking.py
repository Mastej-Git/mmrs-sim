"""Online measured-pose and stopped-wheel acknowledgements during a native fleet run.

Run from the paper companion with the same two immutable checkouts as experiment.py.
"""

import argparse
from dataclasses import replace
import gzip
import json
import math
from pathlib import Path

from experiment import (
    DWELL,
    ENTRY,
    NAMES,
    OFFSET,
    SIDE,
    SIMULATOR,
    TOL,
    ZONE_END,
    ZONE_START,
    FixedSupervisor,
    candidate,
    load_dependencies,
    model_id,
    new_fleet,
    stop_at_boundaries,
)
from fixture_geometry import NOMINAL, build_certificate
from tracking import Plant, braking_enclosure, next_stop_enclosure, xy_gap


def reference(robot, s):
    from control import Bezier

    i, t = robot.coord.locate(s)
    curve = robot.path[i]
    x, y = Bezier.point(curve, t)
    dx, dy = Bezier.unit_tangent(curve, t)
    return float(x), float(y), math.atan2(dy, dx)


def stopped(plant):
    return plant.left == 0.0 and plant.right == 0.0


def live_run(
    kernel, policy, native_dt, physical_dt, offset, yaw_limit, predictive=False, *,
    nominal=NOMINAL, side=SIDE,
):
    import numpy as np
    from control.StageTransitionControl import ControlMethod

    f = new_fleet(nominal)
    patch = candidate(f, side)
    reconnect, _ = f.agvs[0].coord.locate(patch["old_end"])
    geometry = build_certificate(patch["pieces"], nominal, reconnect)
    events = []
    fixed = None
    a, b = f.agvs
    if policy == "fixed":
        fixed = FixedSupervisor(kernel, f, geometry, patch, events)
        f.set_control_method(ControlMethod.DEFAULT)
        f.net_supervisor = fixed
    elif policy == "native_matched_stops":
        stop_at_boundaries(b, [*b.coord.offsets[1:], b.coord.total])
    open_service = False
    move = a.step

    def service_step(dt):
        if not open_service:
            a.horizon_s = min(a.horizon_s, ENTRY)
        move(dt)

    a.step = service_step
    stop_at = None
    for tick in range(round(15 / native_dt)):
        if abs(a.get_s() - ENTRY) < TOL and a.motion_controller.current_velocity == 0.0:
            stop_at = tick if stop_at is None else stop_at
            if (tick - stop_at) * native_dt >= DWELL - TOL:
                break
        f.step_all(native_dt)
    else:
        raise RuntimeError("workstation stop was not reached")
    offer = round(tick * native_dt, 9)
    open_service = True
    profile = replace(a.profile, max_angular_speed=yaw_limit)
    refs = [reference(r, r.get_s()) for r in f.agvs]
    physical = [
        Plant(*p, r.motion_controller.current_velocity, r.motion_controller.current_velocity)
        for p, r in zip(refs, f.agvs)
    ]
    physical[0].x -= offset * math.sin(physical[0].theta)
    physical[0].y += offset * math.cos(physical[0].theta)
    # The native contact monitor now sees physical centres during the fleet's ordinary step.
    for robot, plant in zip(f.agvs, physical):
        robot.get_render_pos = lambda plant=plant: np.array([plant.x, plant.y])
    trace = []
    measured = []
    braking = False
    brake_anchor = None
    if predictive:
        for robot, ref in zip(physical, refs):
            if braking_enclosure(robot, ref, physical_dt, profile) > profile.tracking_tolerance:
                raise ValueError("initial state lacks an immediately executable protected stop")
    blocked = set()
    pending_rejoin = None
    settled_rejoin = None
    maximum_error = [0.0, 0.0]
    maximum_tube = [0.0, 0.0]
    minimum_gap = math.inf
    goal_time = {}
    end_s = [r.get_s() for r in f.agvs]
    substeps = round(native_dt / physical_dt)
    assert abs(native_dt - substeps * physical_dt) < 1e-10
    check_collision = f._check_physical_collisions

    def snapshot(now, stage, positions=None, **extra):
        state = fixed.snapshot() if fixed is not None else None
        measured.append(
            dict(
                t_s=round(now, 9),
                kind=stage,
                reference=positions
                if positions is not None
                else [reference(r, r.get_s()) for r in f.agvs],
                actual=[v.record() for v in physical],
                state=state,
                **extra,
            )
        )

    def stop_run(now, why, positions=None, **details):
        nonlocal braking
        if not braking:
            snapshot(now, "protective_brake", positions=positions, reason=why, **details)
            braking = True

    def gate(kind, name):
        nonlocal pending_rejoin, settled_rejoin
        i = NAMES.index(name)
        r = f.agvs[i]
        p = physical[i]
        now = round(f.sim_time, 9)
        err = xy_gap(p.record(), reference(r, r.get_s()))
        if kind == "finish_maneuver" and pending_rejoin is None:
            pending_rejoin = now
        if err > profile.tracking_tolerance:
            stop_run(now, f"{name} outside the allowed tracking margin at {kind}")
            return False
        # The reference coordinate alone cannot acknowledge a physical stop.
        if not stopped(p):
            tag = (kind, name, fixed.state.q[name])
            if tag not in blocked:
                snapshot(now, "await_wheels", candidate_action=kind, robot=name, error_m=err)
                blocked.add(tag)
            return False
        if kind in ("start_maneuver", "finish_maneuver"):
            snapshot(now, "measured_ack", candidate_action=kind, robot=name, error_m=err)
        if kind == "finish_maneuver":
            settled_rejoin = now
        return True

    if fixed is not None:
        fixed.active_offer = True
        fixed.physical_gate = gate
    else:
        verdict, c = f.bypass.evaluate(a, ENTRY, ZONE_START, ZONE_END, OFFSET, side)
        if c is None:
            events.append(dict(t_s=offer, kind="native_refused", robot="A", verdict=verdict))
        else:
            assert c.curves == patch["pieces"]
            f.bypass.commit(c)
            events.append(dict(t_s=offer, kind="native_commit", robot="A"))
            if policy == "native_matched_stops":
                rejoin = a.coord.offsets[patch["first"] + len(patch["pieces"])]
                next_end = rejoin + nominal["A"][reconnect][-1][0] - (patch["old_end"] - ENTRY)
                stop_at_boundaries(a, [rejoin, next_end, a.coord.total])

    def record(now, positions):
        trace.append([round(now, 9), positions, [r.record() for r in physical]])

    record(offer, refs)

    def advance_bodies():
        nonlocal end_s, minimum_gap, brake_anchor
        target_s = [r.get_s() for r in f.agvs]
        start = f.sim_time - native_dt
        for j in range(substeps):
            now = start + (j + 1) * physical_dt
            old = [p.record() for p in physical]
            ref_before = []
            ref_after = []
            distances = []
            for i, r in enumerate(f.agvs):
                ds = target_s[i] - end_s[i]
                lo = reference(r, end_s[i] + j * ds / substeps)
                hi = reference(r, end_s[i] + (j + 1) * ds / substeps)
                ref_before.append(lo)
                ref_after.append(hi)
                distances.append(ds / substeps)
            targets = [
                p.follow(ref_before[i], ref_after[i], distances[i], physical_dt)
                for i, p in enumerate(physical)
            ]
            if predictive and not braking:
                forecast = [
                    next_stop_enclosure(p, target, lo, hi, physical_dt, profile)
                    for p, target, lo, hi in zip(physical, targets, ref_before, ref_after)
                ]
                if max(forecast) > profile.tracking_tolerance:
                    available = [
                        braking_enclosure(p, q, physical_dt, profile)
                        for p, q in zip(physical, ref_before)
                    ]
                    if max(available) > profile.tracking_tolerance:
                        raise AssertionError("an earlier step lost its certified stop")
                    proposed = [replace(p) for p in physical]
                    for plant, target in zip(proposed, targets):
                        plant.advance(target, physical_dt, profile)
                    brake_anchor = ref_before
                    stop_run(
                        now - physical_dt,
                        "next step would forfeit the certified stop",
                        brake_anchor,
                        current_brake_bounds_m=available,
                        next_step_and_brake_bounds_m=forecast,
                        proposed_end_poses=[p.record() for p in proposed],
                        proposed_reference=ref_after,
                        proposed_target_twists=targets,
                    )
            if brake_anchor is not None:
                ref_before = ref_after = brake_anchor
            velocities = [
                p.advance((0.0, 0.0) if braking else target, physical_dt, profile)
                for p, target in zip(physical, targets)
            ]
            new = [p.record() for p in physical]
            gap = (
                min(xy_gap(*old), xy_gap(*new))
                - 2 * profile.radius
                - sum(velocities) * physical_dt / 2
            )
            minimum_gap = min(minimum_gap, gap)
            for i, p in enumerate(physical):
                end_error = xy_gap(new[i], ref_after[i])
                maximum_error[i] = max(maximum_error[i], end_error)
                maximum_tube[i] = max(
                    maximum_tube[i],
                    max(xy_gap(old[i], ref_before[i]), end_error) + velocities[i] * physical_dt / 2,
                )
                if fixed and not braking and end_error > profile.tracking_tolerance:
                    stop_run(now, f"{NAMES[i]} measured tracking error exceeds margin", ref_after)
                goal = nominal[NAMES[i]][-1][-1]
                if (
                    f.agvs[i].state.status == "finished"
                    and stopped(p)
                    and xy_gap(p.record(), goal) <= 0.005
                    and NAMES[i] not in goal_time
                ):
                    goal_time[NAMES[i]] = round(now, 9)
            record(now, ref_after)
        end_s = target_s
        check_collision()

    f._check_physical_collisions = advance_bodies
    snapshot(offer, "offer")
    for tick in range(round(100 / native_dt)):
        if braking:
            # Keep the last advertised covers and issue no further grants.
            # The plants continue their wheel-limited braking under the held allocation.
            f.sim_time += native_dt
            advance_bodies()
        else:
            f.step_all(native_dt)
        if (braking or f.all_finished()) and all(stopped(p) for p in physical):
            break
    else:
        raise RuntimeError(f"physical run did not finish {policy} {offset} {yaw_limit} {goal_time}")
    snapshot(f.sim_time, "stopped", positions=brake_anchor)
    brake_rest = None
    if braking:
        alarm = next(e["t_s"] for e in measured if e["kind"] == "protective_brake")
        brake_rest = next(
            t for t, _, poses in trace if t >= alarm and all(p[3] == p[4] == 0.0 for p in poses)
        )

    for name, p in zip(NAMES, physical):
        assert stopped(p)
    return dict(
        policy=policy,
        native_dt_s=native_dt,
        physical_dt_s=physical_dt,
        initial_A_lateral_offset_m=offset,
        yaw_limit_rad_s=yaw_limit,
        predictive=predictive,
        offer_s=offer,
        reconnect_reference_ready_s=pending_rejoin,
        reconnect_ack_s=settled_rejoin,
        braked_to_rest_s=brake_rest,
        goal_within_5mm_at_rest_s=goal_time,
        status="protective_brake"
        if braking
        else ("completed" if len(goal_time) == 2 else "missed_goal"),
        final_goal_error_m=[
            xy_gap(p.record(), nominal[name][-1][-1]) for name, p in zip(NAMES, physical)
        ],
        end_s=round(f.sim_time, 9),
        minimum_body_gap_lower_m=minimum_gap,
        tracking_error_max_m=maximum_error,
        tube_distance_upper_m=maximum_tube,
        reference_goal_time_s={NAMES[i]: round(t, 9) for i, t in f.finish_times.items()},
        native_body_overlaps=f.collision_count,
        measured_events=measured,
        events=events,
        trace=trace,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("model", type=Path, help="paper for the bundled controller, or a pinned model checkout")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    kernel = load_dependencies(args.simulator, args.model)
    out = {
        "simulator": SIMULATOR,
        "model": model_id(args.model),
        "trace_columns": ["t_s", "reference_x_y_heading", "physical_x_y_heading_left_right"],
        "runs": [],
    }
    for dt, h in ((0.05, 0.01), (0.025, 0.005)):
        for policy, offset, yaw in (
            ("fixed", 0.025, 1.9),
            ("native_matched_stops", 0.025, 1.9),
            ("native_offered", 0.025, 1.9),
            ("fixed", 0.075, 1.9),
            ("fixed", 0.025, 0.20),
            ("fixed", 0.025, 0.30),
            ("native_offered", 0.025, 0.30),
            ("fixed", 0.025, 0.35),
            ("native_offered", 0.025, 0.35),
        ):
            out["runs"].append(live_run(kernel, policy, dt, h, offset, yaw))
    for dt, h in ((0.05, 0.01), (0.025, 0.005)):
        for yaw in (0.30, 1.9):
            out["runs"].append(live_run(kernel, "fixed", dt, h, 0.025, yaw, predictive=True))
    blob = json.dumps(out, allow_nan=False, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(blob, compresslevel=8, mtime=0))


if __name__ == "__main__":
    main()
