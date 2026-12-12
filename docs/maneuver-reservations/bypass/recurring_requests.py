"""Repeat local bypass jobs after measured travel around a private turn in the pinned simulator."""

import argparse
import gzip
import json
from pathlib import Path

from dual_bypass import CLOCKS, LATERAL_OFFSET, WheelIntegration
from experiment import (
    DWELL,
    SIMULATOR,
    TOL,
    load_dependencies,
    model_id,
    native_state,
    new_fleet,
    token_id,
)
from fixture_geometry import build_certificate, make_kernel_model
from live_tracking import reference, stopped
from tracking import xy_gap

NAMES = ("A", "B", "C")
LANES = {"A": 0.0, "B": 1.8, "C": 2.4}
LENGTH, SHARED_Y, RADIUS = 4.8, 0.9, 0.45
STRAIGHTS = {"short": 0.15, "long": 3.30}
LATER_OFFER = 5.0


def geometry(setting):
    return shuttle_geometry(STRAIGHTS[setting])


def shuttle_geometry(extension, *, lanes=LANES, returns=("A", "C"), outbound_controls=None):
    from control.RouteBypass import quadratic_bspline

    u = LENGTH + extension
    paths, patches = {}, {}
    expanded, ranges = {}, {}
    for n, y in lanes.items():
        path = [[(-1.0, y), (0.0, y)], [(0.0, y), (LENGTH, y)]]
        signs = [(1, y)]
        if n not in returns:
            path.append([(LENGTH, y), (LENGTH + 1.5, y)])
        else:
            offset = -RADIUS if n == "A" else RADIUS
            y2 = y + 2 * offset
            path.extend(
                [
                    [(LENGTH, y), (u, y)],
                    [(u, y), (u + RADIUS, y), (u + RADIUS, y + offset)],
                    [(u + RADIUS, y + offset), (u + RADIUS, y2), (u, y2)],
                    [(u, y2), (LENGTH, y2)],
                    [(LENGTH, y2), (0.0, y2)],
                    [(0.0, y2), (-1.0, y2)],
                ]
            )
            signs.append((6, y2))
        paths[n] = path
        for j, (stage, lane) in enumerate(signs, 1):
            # The candidate is a clamped quadratic spline with the same tangents
            # as the replaced straight. Its central controls coincide for all lanes.
            controls = [
                (0.0, lane),
                (0.65, lane),
                (1.45, SHARED_Y),
                (2.4, SHARED_Y),
                (3.35, SHARED_Y),
                (4.15, lane),
                (LENGTH, lane),
            ]
            if j == 1 and outbound_controls is not None and n in outbound_controls:
                controls = outbound_controls[n]
            if j == 2:
                controls.reverse()
            patches[f"{n}{j}"] = {"robot": n, "stage": stage, "pieces": quadratic_bspline(controls)}
    for patch in patches.values():
        n, stage = patch["robot"], patch["stage"]
        cert = build_certificate(patch["pieces"], paths, stage, robot=n)
        patch.update(
            zone_cells=cert["zone_cells"], foreign_guard_stages=cert["foreign_guard_stages"]
        )
    static = cert["static_resources"]
    if any(static.values()):
        raise ValueError("This controlled experiment requires pairwise private nominal stages")
    for n, path in paths.items():
        expanded[n], ranges[n] = [], []
        for i, curve in enumerate(path):
            segment = next(
                (p["pieces"] for p in patches.values() if p["robot"] == n and p["stage"] == i),
                [curve],
            )
            begin = len(expanded[n])
            expanded[n].extend(segment)
            ranges[n].append([begin, len(expanded[n]) - 1])
    return {
        "nominal": paths,
        "patches": patches,
        "actual": expanded,
        "stage_ranges": ranges,
        "static_resources": static,
        "grid_pitch_m": cert["grid_pitch_m"],
        "subdivision_depth": cert["subdivision_depth"],
        "rounded_radius_units": cert["rounded_radius_units"],
        "rounding_scale": cert["rounding_scale"],
        "grid_index_ranges": [[-5, 18], [-5, 10]],
        "straight_m": extension,
    }


class Supervisor:
    def __init__(self, k, fleet, geom, policy):
        self.k, self.fleet, self.g, self.policy = k, fleet, geom, policy
        self.agvs = dict(zip(NAMES, fleet.agvs, strict=True))
        self.model, _ = make_kernel_model(k, dict(geom, **geom["patches"]["A1"], reconnect=1))
        self.moves = {}
        self.jobs_at = {}
        for job, p in geom["patches"].items():
            n, q = p["robot"], p["stage"]
            hits = frozenset(p["foreign_guard_stages"])
            zones = frozenset(k.Token.zone(f"{x},{y}") for x, y in p["zone_cells"])
            cover = self.model.stage(n, q).cover | {k.Token.guard(s) for s in hits}
            self.moves[job] = k.Maneuver(n, q, cover, zones, hits)
            self.jobs_at[n, q] = job
        self.state = k.initial_state(self.model)
        self.physical = {}
        self.pending, self.offers, self.active = {}, {}, {}
        self.installed, self.events = set(), []
        self.ready_since = {}
        self.emit("initial")

    def emit(self, kind, n=None, job=None, **extra):
        state = self.state
        witness = self.k.find_safe_order(self.model, state)
        if witness is None or not self.k.check_safe_order(self.model, state, witness):
            raise AssertionError("Banker order missing")
        self.events.append(
            dict(
                kind=kind,
                robot=n,
                ticket=job,
                t_s=round(self.fleet.sim_time, 9),
                q=state.q.copy(),
                owners={token_id(t): v for t, v in sorted(state.owner.items())},
                claims={
                    r: sorted(token_id(t) for t in self.k.claim(self.model, state, r))
                    for r in NAMES
                },
                targets={r: state.episode[r].target for r in NAMES},
                order=list(witness),
                pending=dict(self.pending),
                active=dict(self.active),
                **extra,
            )
        )

    def stage_end(self, n, stage):
        r = self.agvs[n]
        end_idx = stage + sum(
            len(self.g["patches"][j]["pieces"]) - 1
            for j in self.installed
            if self.moves[j].robot == n and self.moves[j].reconnect <= stage
        )
        return r.coord.offsets[end_idx] + r.coord.lengths[end_idx]

    def ready(self, n, s):
        r = self.agvs[n]
        return (
            abs(r.get_s() - s) <= TOL
            and r.motion_controller.current_velocity == 0
            and (
                n not in self.physical
                or (
                    stopped(self.physical[n])
                    and xy_gap(self.physical[n].record(), reference(r, s))
                    <= r.profile.tracking_tolerance
                )
            )
        )

    def submit_or_advance(self, n, now):
        q = self.state.q[n]
        if q + 1 == len(self.g["nominal"][n]) or not self.ready(n, self.stage_end(n, q)):
            return
        if self.state.episode[n].target is None:
            self.state = self.k.commit_episode(self.model, self.state, n)
            self.emit("commit_episode", n)
        job = self.jobs_at.get((n, q + 1))
        if job is None:
            self.state = self.k.advance(self.model, self.state, n)
            self.emit("advance", n)
        elif job not in self.offers:
            ready = self.ready_since.setdefault(job, now)
            if job.endswith("1") and now < ready + DWELL + (LATER_OFFER if n == "C" else 0) - TOL:
                return
            self.submit_offer(n, job, now)

    def submit_offer(self, n, job, now):
        self.offers[job] = self.pending[job] = now
        self.emit("offer", n, job)

    def start(self, job, proposed):
        p = self.g["patches"][job]
        n, q = p["robot"], p["stage"]
        r = self.agvs[n]
        # Replace only the future span; the incoming pose and previously driven prefix survive.
        first = self.g["stage_ranges"][n][q][0]
        s = r.get_s()
        before = native_state(r)
        r.path = r.path[:first] + p["pieces"] + r.path[first + 1 :]
        r.smooth_joints = set(range(len(r.path) - 1))
        r.init_path_lengths()
        r.update_position(0.0, first)
        if abs(r.get_s() - s) > TOL or xy_gap(before, native_state(r)) > TOL:
            raise RuntimeError("route splice moved vehicle")
        self.installed.add(job)
        self.state = proposed
        self.active[n] = job
        del self.pending[job]
        self.emit("grant", n, job)

    def ready_to_release(self, n, job, now):
        return self.ready(n, self.stage_end(n, self.moves[job].reconnect))

    def update(self):
        now = round(self.fleet.sim_time, 9)
        for n in NAMES:
            job = self.active.get(n)
            if job:
                if not self.ready_to_release(n, job, now):
                    continue
                self.state = self.k.finish_maneuver(self.model, self.state, n)
                del self.active[n]
                self.emit("release", n, job)
            self.submit_or_advance(n, now)
        self.serve_pending(self.policy)
        for n, r in self.agvs.items():
            q = self.moves[self.active[n]].reconnect if n in self.active else self.state.q[n]
            r.horizon_s = self.stage_end(n, q)

    def serve_pending(self, policy):
        # Re-evaluate the oldest timestamp or newest timestamp among all genuinely admissible jobs.
        sign = 1 if policy == "fifo" else -1
        ordered = sorted(self.pending, key=lambda j: (sign * self.pending[j], j))
        candidates = {}
        for job in ordered:
            try:
                candidates[job] = self.k.start_maneuver(self.model, self.state, self.moves[job])
            except self.k.AdmissionError as exc:
                if str(exc) not in {"occupied_token", "unsafe_allocation"}:
                    raise
        if candidates:
            first = next(iter(candidates))
            self.emit("choice", self.moves[first].robot, first, eligible=list(candidates))
            self.start(first, candidates[first])


def run(kernel, geom, policy, dt, h, supervisor_factory=Supervisor):
    from control.StageTransitionControl import ControlMethod

    fleet = new_fleet(geom["nominal"], names=NAMES)
    sup = supervisor_factory(kernel, fleet, geom, policy)
    fleet.set_control_method(ControlMethod.DEFAULT)
    fleet.net_supervisor = sup
    goals = {n: [g[0][0], g[-1][-1]] for n, g in geom["nominal"].items()}
    wheels = WheelIntegration(fleet, sup, dt, h, goals)
    trace = [[0.0, [native_state(r) for r in fleet.agvs]]]
    for i in range(round(240 / dt)):
        fleet.step_all(dt)
        trace.append([round((i + 1) * dt, 9), [native_state(r) for r in fleet.agvs]])
        if fleet.all_finished() and len(wheels.goals) == len(NAMES):
            break
    else:
        raise RuntimeError(f"unfinished {sup.events[-2:]} {trace[-1]} {wheels.goals}")
    if (
        sup.installed != set(geom["patches"])
        or sup.pending
        or sup.active
        or any(sup.state.episode[n].target is not None for n in NAMES)
    ):
        raise RuntimeError("workload incomplete")
    return {
        "policy": policy,
        "native_dt_s": dt,
        "physical_dt_s": h,
        "events": sup.events,
        "trace": trace,
        "physical_trace": wheels.trace,
        "physical_goal_s": wheels.goals,
        "native_collisions": fleet.collision_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    kernel = load_dependencies(args.simulator, args.model)
    data = {
        "simulator": SIMULATOR,
        "model": model_id(args.model),
        "names": NAMES,
        "body_radius_m": 0.17,
        "tracking_allowance_m": 0.05,
        "initial_live_lateral_offset_m": LATERAL_OFFSET,
        "initial_stop_dwell_s": DWELL,
        "later_C_offer_delay_s": LATER_OFFER,
        "native_columns": [
            "x_m",
            "y_m",
            "heading_rad",
            "s_m",
            "v_m_s",
            "horizon_m",
            "curve_idx",
            "curve_t",
        ],
        "physical_columns": ["x_m", "y_m", "heading_rad", "left_m_s", "right_m_s"],
        "geometry": {},
        "runs": [],
    }
    for setting in STRAIGHTS:
        geom = geometry(setting)
        data["geometry"][setting] = geom
        for dt, h in CLOCKS:
            for policy in ("fifo", "newest"):
                record = run(kernel, geom, policy, dt, h)
                record["setting"] = setting
                data["runs"].append(record)
                print(
                    setting,
                    policy,
                    dt,
                    [
                        (e["kind"], e["ticket"], e["t_s"])
                        for e in record["events"]
                        if e["kind"] in {"offer", "grant", "release"}
                    ],
                    record["physical_goal_s"],
                    flush=True,
                )
    args.output.write_bytes(
        gzip.compress(
            json.dumps(data, allow_nan=False, separators=(",", ":")).encode(),
            compresslevel=8,
            mtime=0,
        )
    )


if __name__ == "__main__":
    main()
