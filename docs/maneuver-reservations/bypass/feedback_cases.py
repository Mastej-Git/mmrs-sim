"""Run matched wheel-feedback trials on a crossing and two guarded-return layouts."""

import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from experiment import load_dependencies, model_id, native_state, new_fleet
from guard_requests import ARRIVALS, GuardSupervisor
from guard_requests import geometry as guard_geometry
from layouts import CLOCKS, SETTINGS, nominal_paths
from live_tracking import reference as guide_pose
from live_tracking import stopped
from recurring_requests import NAMES
from revised_aisles import SIMULATOR, compact, proposal, reference_samples, trial
from tracking import GOAL_TOLERANCE, Plant, xy_gap

OFFSETS = (0.010, 0.025)
LAWS = ("kanayama", "samson")


def reference_key(reference):
    # The sample arrays determine the coordinate map and the interpolating spline and its cuts.
    return hashlib.sha256(
        compact(
            [
                reference.sample_path_s.tolist(),
                reference.points.tolist(),
                list(map(int, reference._stop_samples)),
            ]
        )
    ).hexdigest()


class SmoothedGuard(GuardSupervisor):
    """Use the native local reroute smoother at the four stopped route changes."""

    def __init__(self, kernel, fleet, geom):
        super().__init__(kernel, fleet, geom, "receipt", dispatch="immediate")
        self.references = {n: reference_key(r.reference) for n, r in self.agvs.items()}
        self.switches = {}

    def start(self, job, proposed):
        patch = self.g["patches"][job]
        r = self.agvs[patch["robot"]]
        old = r.reference
        start = r.get_s()
        first = self.g["stage_ranges"][patch["robot"]][patch["stage"]][0]
        old_end = r.coord.offsets[first] + r.coord.lengths[first]
        old_pose = reference_samples(r, [start])[1][0].tolist()
        super().start(job, proposed)
        last = first + len(patch["pieces"]) - 1
        new_end = r.coord.offsets[last] + r.coord.lengths[last]
        new = old.rerouted(r.path, r.coord, start, old_end, new_end)
        if new is None:
            raise ValueError(f"{job} crosses a protected reference stop")
        r.reroute(r.path, r.smooth_joints, r.coord, new)
        self.references[job] = reference_key(new)
        self.switches[job] = [old_pose, reference_samples(r, [start])[1][0].tolist()]


def run_guard(kernel, geometry, dt, h, offset, law):
    from control.StageTransitionControl import ControlMethod

    fleet = new_fleet(geometry["nominal"], names=NAMES)
    fleet.set_control_method(ControlMethod.DEFAULT)
    sup = SmoothedGuard(kernel, fleet, geometry)
    fleet.net_supervisor = sup
    robots = fleet.agvs
    last = [r.get_s() for r in robots]
    initial_guide = [guide_pose(r, s) for r, s in zip(robots, last)]
    initial_ref = [
        reference_samples(r, [s])[1][0].tolist() for r, s in zip(robots, last)
    ]
    plants = [
        Plant(x - offset * math.sin(th), y + offset * math.cos(th), th, 0.0, 0.0)
        for x, y, th in initial_guide
    ]
    sup.physical = dict(zip(NAMES, plants))
    initial = [p.record() for p in plants]
    native = [[0.0, [native_state(r) for r in robots]]]
    trace, goals = [], {}
    steps = round(dt / h)
    contact = fleet._check_physical_collisions

    def advance():
        end = [r.get_s() for r in robots]
        samples = []
        for r, lo, hi in zip(robots, last, end):
            coords = np.linspace(lo, hi, steps + 1)
            arc, refs = reference_samples(r, coords)
            samples.append((arc, refs, [r.coord.locate(float(s)) for s in coords]))
        for j in range(1, steps + 1):
            row = []
            now = round(fleet.sim_time - dt + j * h, 9)
            for n, p, r, (arc, refs, params) in zip(NAMES, plants, robots, samples):
                p.advance(
                    p.follow(
                        refs[j - 1], refs[j], arc[j] - arc[j - 1], h, feedback=law
                    ),
                    h,
                    r.profile,
                )
                k, u = params[j]
                row.append(
                    [
                        float(p.left),
                        float(p.right),
                        int(k),
                        float(u),
                        *map(float, refs[j]),
                        float(arc[j] - arc[j - 1]),
                    ]
                )
                if (
                    r.state.status == "finished"
                    and stopped(p)
                    and xy_gap(p.record(), geometry["actual"][n][-1][-1])
                    <= GOAL_TOLERANCE
                ):
                    goals.setdefault(n, now)
            trace.append(row)
        last[:] = end
        for r, p in zip(robots, plants):
            r.get_render_pos = lambda p=p: np.asarray([p.x, p.y])
        try:
            contact()
        finally:
            for r in robots:
                del r.get_render_pos

    fleet._check_physical_collisions = advance
    for i in range(round(160 / dt)):
        fleet.step_all(dt)
        native.append([round((i + 1) * dt, 9), [native_state(r) for r in robots]])
        if fleet.all_finished() and len(goals) == len(NAMES):
            break
    return {
        "dt": dt,
        "h": h,
        "feedback": law,
        "initial_offset_m": offset,
        "initial": initial,
        "initial_guide": initial_guide,
        "initial_reference": initial_ref,
        "events": sup.events,
        "native_trace": native,
        "trace": trace,
        "final": [p.record() for p in plants],
        "goal_s": goals,
        "end_s": round(fleet.sim_time, 9),
        "native_contacts": fleet.collision_count,
        "references": sup.references,
        "switches": sup.switches,
    }


def write(simulator, output):
    model = Path("paper")
    kernel = load_dependencies(simulator, model, simulator_revision=SIMULATOR)
    _, kind, coord, partition, side = SETTINGS[0]
    nominal = nominal_paths(kind, coord, partition)
    crossing, offer = proposal(new_fleet(nominal), nominal, side)
    cases = {
        "cross_reference": crossing,
        "guarded": guard_geometry("guarded"),
        "clear": guard_geometry("clear"),
    }
    header = {
        "simulator": SIMULATOR,
        "model": model_id(model),
        "offer_not_before_s": ARRIVALS,
        "geometry": cases,
        "trace_fields": [
            "left_m_s",
            "right_m_s",
            "guide_piece",
            "guide_parameter",
            "reference_x_m",
            "reference_y_m",
            "reference_heading_rad",
            "reference_coordinate_increment_m",
        ],
    }
    with (
        output.open("wb") as raw,
        gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6
        ) as gz,
        io.TextIOWrapper(gz, encoding="utf-8") as text,
    ):

        def record(data):
            json.dump(
                data, text, allow_nan=False, separators=(",", ":"), sort_keys=True
            )
            text.write("\n")

        record(header)
        for setting, geom in cases.items():
            for dt, h in CLOCKS:
                for offset in OFFSETS:
                    for law in LAWS:
                        if setting == "cross_reference":
                            run = trial(
                                kernel,
                                "fixed_offer",
                                dt,
                                h,
                                geom,
                                offer,
                                side,
                                feedback=law,
                                initial_offset=offset,
                                capture_commands=True,
                            )
                            run.update(
                                feedback=law,
                                initial_offset_m=offset,
                                references={"A": reference_key(offer["reference"])},
                            )
                        else:
                            run = run_guard(kernel, geom, dt, h, offset, law)
                        record(dict(setting=setting, **run))
                        print(setting, dt, offset, law, run["goal_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.simulator, args.output)
