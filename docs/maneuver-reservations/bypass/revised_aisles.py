"""Matched stopped-bypass and nominal-route controls on the reference-smoothing simulator."""

import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from unittest.mock import patch

from experiment import DWELL, ENTRY, NAMES, OFFSET, TOL, ZONE_END, ZONE_START
from experiment import FixedSupervisor, load_dependencies, model_id, new_fleet, stop_at_boundaries
from fixture_geometry import build_certificate
from layouts import CLOCKS, SETTINGS, nominal_paths
from live_tracking import reference as guide_pose, stopped
from tracking import Plant, xy_gap

SIMULATOR = "3a345497fcec3e435fb3a0a84a4f02225c8d2054"
POLICIES = ("fixed_offer", "native_offer", "fixed_nominal", "native_nominal")
INITIAL_OFFSET = 0.010


def compact(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


def proposal(fleet, nominal, side):
    """Build the revised planner's numerical proposal once; keep the approach in the cover."""
    from control.RouteBypass import (
        bypass_polygon,
        quadratic_bspline,
        replace_fragment,
        marked_state_positions,
    )
    from control.PathCoordinate import PathCoordinate

    a = fleet.agvs[0]
    marks = marked_state_positions(a.path, a.coord, a.marked_states)
    if any(ZONE_START <= s <= ZONE_END for s in marks):
        raise ValueError("the predefined offer crosses a marked waypoint")
    departure = max(ENTRY + fleet.bypass.lead(a), *(s for s in marks if s < ZONE_START), ENTRY)
    poly, rejoin = bypass_polygon(
        a.path,
        a.coord,
        s0=departure,
        s_l=ZONE_START,
        s_u=ZONE_END,
        offset=OFFSET,
        side=side,
        max_turn=fleet.bypass.MAX_TURN,
        max_points=fleet.bypass.MAX_OFFSET_POINTS,
        rejoin_by=min((s for s in marks if s > ZONE_END), default=math.inf),
    )
    if poly is None:
        raise ValueError("predefined offer has no geometric candidate")
    curves = quadratic_bspline(poly)
    serial = iter(range(100))
    path, _, smooth, first = replace_fragment(
        a.path,
        fleet.curve_labels[0],
        a.smooth_joints,
        a.coord,
        departure,
        rejoin,
        curves,
        lambda: f"proposal{next(serial)}",
    )
    coord = PathCoordinate(path)
    new_end = coord.s(first + len(curves) - 1, 1.0)
    ref = a.reference.rerouted(path, coord, departure, rejoin, new_end)
    floor = 2 * a.profile.controller_tolerance
    blend = a.reference.BLEND_LENGTH
    min_radius = ref.min_radius(departure - blend, new_end + blend) if ref is not None else None
    # In all declared layouts the 0.5 m pre-detour motion lies on one straight nominal sector.
    index, _ = a.coord.locate((ENTRY + departure) / 2)
    if not (
        a.coord.offsets[index] - TOL
        <= ENTRY
        < departure
        <= a.coord.offsets[index] + a.coord.lengths[index] + TOL
        and len(a.path[index]) == 2
    ):
        raise ValueError("approach must be covered piece by piece")
    prefix = [tuple(guide_pose(a, ENTRY)[:2]), curves[0][0]]
    stage, _ = a.coord.locate(rejoin)
    geometry = build_certificate([prefix, *curves], nominal, stage)
    geometry.update(
        old_entry_s_m=ENTRY,
        old_departure_s_m=departure,
        old_rejoin_s_m=rejoin,
        new_rejoin_s_m=new_end,
        new_first_index=first,
        revised_path_A=path,
        body_radius_m=a.profile.radius,
        tracking_allowance_m=a.profile.tracking_tolerance,
        reference_allowance_m=a.profile.reference_tolerance,
        controller_allowance_m=a.profile.controller_tolerance,
        marked_states=a.marked_states,
        minimum_sampled_reference_radius_m=min_radius,
        required_reference_radius_m=floor,
        admissible_reference=bool(ref is not None and min_radius >= floor),
    )
    return geometry, dict(
        path=path,
        smooth=smooth,
        pieces=curves,
        first=first,
        old_end=rejoin,
        coord=coord,
        reference=ref,
    )


class RevisedFixed(FixedSupervisor):
    def install_route(self):
        a = self.fleet.agvs[0]
        if abs(a.get_s() - ENTRY) > TOL or a.motion_controller.current_velocity != 0:
            raise ValueError("expected stopped workstation")
        p = self.patch
        a.reroute(p["path"], p["smooth"], p["coord"], p["reference"])
        if abs(a.get_s() - ENTRY) > TOL:
            raise ValueError("route handover moved the stopped robot")
        self.installed = True


def assess_native(fleet, side, offer):
    """Observe the native allocation test. Its own implementation returns the verdict."""
    from control import RouteBypass as module

    check = fleet.bypass.check
    spline = module.quadratic_bspline
    audit = {}

    def record_curve(points):
        curves = spline(points)
        if curves != offer["pieces"]:
            raise ValueError("native and supplied curves differ")
        audit["same_curve"] = True
        return curves

    def record_check(mmrs, stages, robot_id, end_s):
        marking = mmrs.marking_of(stages)
        order = mmrs.sequential_order(marking)
        others = {r for i, stage in stages.items() if i != robot_id for r in stage.resources}
        stage = stages[robot_id]
        blocked = {
            r
            for ev in mmrs.routes[robot_id].acquisitions[stage.acquired :]
            if ev.ref_s < end_s
            for r in others.intersection(ev.resources)
        }
        audit.update(
            banker_order=order,
            end_s=end_s,
            blocked_resources=sorted(blocked),
            remaining_acquisitions=[
                dict(s=ev.ref_s, resources=sorted(ev.resources))
                for ev in mmrs.routes[robot_id].acquisitions[stage.acquired :]
            ],
            holdings={i: sorted(st.resources) for i, st in stages.items()},
        )
        if order is not None:
            seq = mmrs.order_sequence(order, marking)
            audit["witness"] = dict(
                initial=dict(marking),
                final=dict(mmrs.final_marking),
                capacities={n: p.capacity for n, p in mmrs.net.places.items()},
                sequence=seq,
                arcs={
                    n: [mmrs.net.transitions[n].inputs, mmrs.net.transitions[n].outputs]
                    for n in seq
                },
            )
        return check(mmrs, stages, robot_id, end_s)

    with (
        patch.object(fleet.bypass, "check", new=record_check),
        patch.object(module, "quadratic_bspline", new=record_curve),
    ):
        verdict, result = fleet.bypass.evaluate(
            fleet.agvs[0], s_l=ZONE_START, s_u=ZONE_END, offset=OFFSET, side=side
        )
    if result is not None and (
        result.curves != offer["pieces"] or result.robots[0].path != offer["path"]
    ):
        raise ValueError("committed geometry differs from common offer")
    return verdict, result, audit


def approach(fleet, fixed, dt):
    a, b = fleet.agvs
    original = a.step

    def to_service(h):
        a.horizon_s = min(a.horizon_s, ENTRY)
        original(h)

    a.step = to_service
    original_b = b.step
    if fixed is None:
        stop_at_boundaries(b, [*b.coord.offsets[1:], b.coord.total])
    arrived = None
    for tick in range(round(15 / dt)):
        if abs(a.get_s() - ENTRY) < TOL and a.motion_controller.current_velocity == 0:
            arrived = tick if arrived is None else arrived
            if (tick - arrived) * dt >= DWELL - TOL:
                a.step, b.step = original, original_b
                return round(tick * dt, 9)
        fleet.step_all(dt)
    raise ValueError("failed to reach workstation")


def native_gates(robot, plant, stops, record, tolerance):
    original = robot.step
    stops = sorted({s for s in stops if s > robot.get_s() + TOL})

    def step(dt):
        if (
            stops
            and abs(robot.get_s() - stops[0]) < TOL
            and robot.motion_controller.current_velocity == 0
        ):
            if (
                stopped(plant)
                and xy_gap(plant.record(), guide_pose(robot, robot.get_s())) <= tolerance
            ):
                record(stops.pop(0))
        if stops:
            robot.horizon_s = min(robot.horizon_s, stops[0])
        original(dt)

    robot.step = step


def offered_horizons(fleet, fixed):
    if fixed is not None:
        return dict(
            horizons_m={n: fixed.end_of_stage(n) for n in NAMES}, allocation=fixed.snapshot()
        )
    ns = fleet.net_supervisor
    return dict(
        horizons_m={n: min(r.coord.total, ns.horizon(r.id)) for n, r in zip(NAMES, fleet.agvs)},
        stage_holdings={n: sorted(ns.stages[r.id].resources) for n, r in zip(NAMES, fleet.agvs)},
        stage_places={n: ns.stages[r.id].place for n, r in zip(NAMES, fleet.agvs)},
        route_acquisitions_m={
            n: [ev.ref_s for ev in ns.mmrs.routes[r.id].acquisitions]
            for n, r in zip(NAMES, fleet.agvs)
        },
        acquired={n: ns.stages[r.id].acquired for n, r in zip(NAMES, fleet.agvs)},
    )


def reference_samples(robot, coordinates):
    import numpy as np

    ref = robot.reference
    arc = ref.reference_s(coordinates)
    points, tangents = ref.point(arc), ref.tangent(arc)
    heading = np.arctan2(tangents[:, 1], tangents[:, 0])
    return arc, np.column_stack((points, heading))


def trial(kernel, policy, dt, h, geometry, offer, side, *, feedback="kanayama",
          initial_offset=INITIAL_OFFSET, capture_commands=False):
    import numpy as np
    from control.StageTransitionControl import ControlMethod

    nominal = geometry["nominal"]
    fleet = new_fleet(nominal)
    fleet.set_control_method(
        ControlMethod.DEFAULT
    )  # route selection is the separately measured stock control
    a, b = fleet.agvs
    fixed = None
    events = []
    if policy.startswith("fixed"):
        fixed = RevisedFixed(kernel, fleet, geometry, offer, events)
        fleet.net_supervisor = fixed
    t0 = approach(fleet, fixed, dt)
    profile = a.profile
    before = offered_horizons(fleet, fixed)
    start = [guide_pose(r, r.get_s()) for r in fleet.agvs]
    plants = [
        Plant(*q, r.motion_controller.current_velocity, r.motion_controller.current_velocity)
        for q, r in zip(start, fleet.agvs)
    ]
    plants[0].x -= initial_offset * math.sin(plants[0].theta)
    plants[0].y += initial_offset * math.cos(plants[0].theta)
    initial = [p.record() for p in plants]
    before["coordinates_m"] = [r.get_s() for r in fleet.agvs]
    before["executor_horizons_m"] = [min(r.coord.total, r.horizon_s) for r in fleet.agvs]
    for r, p in zip(fleet.agvs, plants):
        r.get_render_pos = lambda p=p: np.asarray([p.x, p.y])
    accepted = False
    rejoin_ack = None
    audit = {}
    verdict = "no_offer"
    if fixed:

        def gate(kind, name):
            nonlocal rejoin_ack
            i = NAMES.index(name)
            ready = (
                stopped(plants[i])
                and xy_gap(plants[i].record(), guide_pose(fleet.agvs[i], fleet.agvs[i].get_s()))
                <= profile.tracking_tolerance
            )
            if kind == "finish_maneuver" and ready:
                rejoin_ack = round(fleet.sim_time, 9)
            return ready

        fixed.physical_gate = gate
        if policy.endswith("offer") and geometry["admissible_reference"]:
            fixed.active_offer = True
            fixed.update()
            accepted = fixed.installed
            verdict = (
                "accepted"
                if accepted
                else next(e["reason"] for e in reversed(events) if e["kind"] == "denied")
            )
        elif policy.endswith("offer"):
            verdict = "rejected_reference"
        fixed.active_offer = False
        fixed.continue_nominal = not accepted
    else:
        if policy.endswith("offer"):
            verdict, c, audit = assess_native(fleet, side, offer)
            accepted = c is not None
            if accepted:
                fleet.bypass.commit(c)
                if not np.array_equal(a.reference.points, offer["reference"].points):
                    raise ValueError("different tracking references")

        def acknowledge_A(s):
            nonlocal rejoin_ack
            if accepted and abs(s - geometry["new_rejoin_s_m"]) < TOL:
                rejoin_ack = round(fleet.sim_time - dt, 9)

        if accepted:
            shift = geometry["new_rejoin_s_m"] - offer["old_end"]
            ends = [
                geometry["new_rejoin_s_m"],
                *(row[-1][0] + ENTRY + shift for row in nominal["A"][geometry["reconnect"] :]),
            ]
        else:
            ends = [*a.coord.offsets[1:], a.coord.total]
        native_gates(a, plants[0], ends, acknowledge_A, profile.tracking_tolerance)
        native_gates(
            b,
            plants[1],
            [*b.coord.offsets[1:], b.coord.total],
            lambda s: None,
            profile.tracking_tolerance,
        )
    if accepted and not geometry["admissible_reference"]:
        raise ValueError("controller admitted an invalid smoothed reference")

    initial_reference_pose = [reference_samples(r, [r.get_s()])[1][0].tolist() for r in fleet.agvs]
    initial_reference = [q[:2] for q in initial_reference_pose]
    substeps = round(dt / h)
    contact = fleet._check_physical_collisions
    last_s = [r.get_s() for r in fleet.agvs]
    goals = {}
    trace = []

    def advance():
        end_s = [r.get_s() for r in fleet.agvs]
        references, arc_lengths, parameters = [], [], []
        for r, lo, hi in zip(fleet.agvs, last_s, end_s):
            coords = np.linspace(lo, hi, substeps + 1)
            arc, ref = reference_samples(r, coords)
            references.append(ref)
            arc_lengths.append(arc)
            parameters.append([r.coord.locate(float(s)) for s in coords])
        for j in range(1, substeps + 1):
            step = []
            for i, (r, p, n) in enumerate(zip(fleet.agvs, plants, NAMES)):
                ref = references[i]
                target = p.follow(
                    ref[j - 1], ref[j], arc_lengths[i][j] - arc_lengths[i][j - 1], h, feedback=feedback
                )
                p.advance(target, h, profile)
                step.append(
                    [
                        float(p.left),
                        float(p.right),
                        int(parameters[i][j][0]),
                        float(parameters[i][j][1]),
                        *map(float, ref[j, :2]),
                    ]
                )
                if capture_commands:
                    step[-1].extend([float(ref[j, 2]), float(arc_lengths[i][j] - arc_lengths[i][j - 1])])
                now = round(fleet.sim_time - dt + j * h, 9)
                if (
                    r.state.status == "finished"
                    and stopped(p)
                    and xy_gap(p.record(), nominal[n][-1][-1]) <= 0.005
                ):
                    goals.setdefault(n, now)
            trace.append(step)
        last_s[:] = end_s
        contact()

    fleet._check_physical_collisions = advance
    for _ in range(round(110 / dt)):
        fleet.step_all(dt)
        if fleet.all_finished() and all(map(stopped, plants)):
            break
    return dict(
        policy=policy,
        dt=dt,
        h=h,
        offer_s=t0,
        initial=initial,
        initial_guide_xy=[q[:2] for q in start],
        initial_reference_xy=initial_reference,
        before=before,
        verdict=verdict,
        native_audit=audit,
        fixed_events=events,
        accepted=accepted,
        rejoin_ack_s=rejoin_ack,
        goal_s=goals,
        end_s=round(fleet.sim_time, 9),
        final=[p.record() for p in plants],
        native_contacts=fleet.collision_count,
        trace=trace,
        **({"initial_reference": initial_reference_pose} if capture_commands else {}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("--model", type=Path, default=Path("paper"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    kernel = load_dependencies(args.simulator, args.model, simulator_revision=SIMULATOR)
    result = dict(
        simulator=SIMULATOR,
        model=model_id(args.model),
        offset_m=INITIAL_OFFSET,
        trace_fields=[
            "left_m_s",
            "right_m_s",
            "guide_piece",
            "guide_parameter",
            "reference_x_m",
            "reference_y_m",
        ],
        layouts=[],
        trajectories={},
    )
    for name, kind, coord, partition, side in SETTINGS:
        nominal = nominal_paths(kind, coord, partition)
        geometry, offer = proposal(new_fleet(nominal), nominal, side)
        case = dict(
            name=name,
            geometry=geometry,
            settings=dict(
                neighbour_route=kind,
                neighbour_fixed_coordinate_m=coord,
                interior_partition_x_m=partition,
                bypass_side=side,
            ),
            runs=[],
        )
        for dt, h in CLOCKS:
            for policy in POLICIES:
                run = trial(kernel, policy, dt, h, geometry, offer, side)
                trace = run.pop("trace")
                digest = hashlib.sha256(compact(trace)).hexdigest()
                result["trajectories"].setdefault(digest, trace)
                run["trajectory"] = digest
                case["runs"].append(run)
            print(name, dt, [(x["verdict"], x["goal_s"]) for x in case["runs"][-4:]], flush=True)
        result["layouts"].append(case)
    # Stream serialization to bound peak memory for the complete wheel sample archive.
    with (
        args.output.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6) as out,
    ):
        with io.TextIOWrapper(out, encoding="utf-8") as text:
            json.dump(result, text, allow_nan=False, separators=(",", ":"), sort_keys=True)


if __name__ == "__main__":
    main()
