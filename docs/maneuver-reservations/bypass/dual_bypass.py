"""Simultaneous bypass requests on parallel routes in the pinned native simulator.

python dual_bypass.py <simulator-checkout> paper --output dual_bypass.json.gz
"""

import argparse
import gzip
import json
import math
from collections import Counter
from itertools import count, pairwise
from pathlib import Path

from experiment import (
    DWELL,
    ENTRY,
    NAMES,
    OFFSET,
    SIMULATOR,
    TOL,
    ZONE_END,
    ZONE_START,
    load_dependencies,
    model_id,
    native_state,
    new_fleet,
    token_id,
)
from fixture_geometry import build_certificate, make_kernel_model
from live_tracking import reference, stopped
from tracking import GOAL_TOLERANCE, Plant, xy_gap

ROUTES = {
    "A": [(-1.0, 0.0), (0.0, 0.0), (3.8, 0.0), (5.0, 0.0)],
    "B": [(-1.0, 1.8), (0.0, 1.8), (3.8, 1.8), (7.0, 1.8)],
}
PATHS = {name: [list(pair) for pair in pairwise(waypoints)] for name, waypoints in ROUTES.items()}
SETTINGS = {"shared": {"A": 1, "B": -1}, "disjoint": {"A": 1, "B": 1}}
CLOCKS = ((0.05, 0.01), (0.025, 0.005))
LATERAL_OFFSET = 0.025


def propose(fleet, i, side, offset=OFFSET):
    from control.RouteBypass import bypass_polygon, quadratic_bspline, replace_fragment

    robot = fleet.agvs[i]
    points, rejoin = bypass_polygon(
        robot.path,
        robot.coord,
        ENTRY,
        ZONE_START,
        ZONE_END,
        offset,
        side,
        fleet.bypass.MAX_TURN,
        fleet.bypass.MAX_OFFSET_POINTS,
    )
    if points is None:
        raise ValueError(f"No native bypass polygon for robot {i}")
    pieces = quadratic_bspline(points)
    labels = count()
    path, _, smooth, first = replace_fragment(
        robot.path,
        fleet.curve_labels[i],
        robot.smooth_joints,
        robot.coord,
        ENTRY,
        rejoin,
        pieces,
        lambda: f"bypass{i}_{next(labels)}",
    )
    index, _ = robot.coord.locate(rejoin)
    return {
        "pieces": pieces,
        "path": path,
        "smooth": sorted(smooth),
        "first": first,
        "old_end": rejoin,
        "reconnect": index,
    }


def proposals(fleet, setting):
    patches = {}
    geometry = {}
    for i, name in enumerate(NAMES):
        patch = propose(fleet, i, SETTINGS[setting][name])
        cert = build_certificate(patch["pieces"], PATHS, patch["reconnect"], robot=name)
        # Include the extended nominal tail of B in the common workspace.
        cert["grid_index_ranges"][0][1] = 15
        geometry[name] = cert
        patches[name] = patch
    return patches, geometry


class DualSupervisor:
    """Finish eligible handovers before processing the persistent requests on each tick."""

    def __init__(self, kernel, fleet, patches, geometry, order):
        self.k, self.fleet, self.patches, self.order = kernel, fleet, patches, order
        self.agvs = dict(zip(geometry, fleet.agvs, strict=True))
        self.old = {n: r.coord for n, r in self.agvs.items()}
        self.model, maneuver_a = make_kernel_model(kernel, geometry["A"])
        self.moves = {"A": maneuver_a}
        for name, cert in geometry.items():
            if name == "A":
                continue
            hits = frozenset(cert["foreign_guard_stages"])
            zones = frozenset(kernel.Token.zone(f"{x},{y}") for x, y in cert["zone_cells"])
            nominal = self.model.stage(name, cert["reconnect"]).cover | {
                kernel.Token.guard(s) for s in hits
            }
            self.moves[name] = kernel.Maneuver(name, cert["reconnect"], nominal, zones, hits)
        self.state = kernel.initial_state(self.model)
        self.events = []
        self.pending = set()
        self.installed = set()
        self.attempts = Counter()
        self.physical = {}
        self.emit("initial")
        for n in self.agvs:
            self.open_episode(n)

    def emit(self, kind, robot=None, **details):
        k, s, m = self.k, self.state, self.model
        order = k.find_safe_order(m, s)
        if order is None or not k.check_safe_order(m, s, order):
            raise AssertionError("state has no valid recorded Banker witness")
        snapshot = {
            "q": s.q.copy(),
            "active": sorted(k.active_robots(s)),
            "episode_targets": {n: s.episode[n].target for n in self.agvs},
            "owners": {token_id(t): n for t, n in sorted(s.owner.items())},
            "claims": {n: sorted(token_id(t) for t in k.claim(m, s, n)) for n in self.agvs},
            "order": list(order),
            "maneuver_active": {n: s.maneuver[n] is not None for n in self.agvs},
        }
        self.events.append(
            dict(
                t_s=round(self.fleet.sim_time, 9), kind=kind, robot=robot, state=snapshot, **details
            )
        )

    def open_episode(self, n):
        self.state = self.k.commit_episode(self.model, self.state, n)
        self.emit("commit_episode", n)

    def transfer_ready(self, n, s):
        r = self.agvs[n]
        if abs(r.get_s() - s) > TOL or r.motion_controller.current_velocity != 0:
            return False
        if n not in self.physical:
            return True
        p = self.physical[n]
        return stopped(p) and xy_gap(p.record(), reference(r, s)) <= r.profile.tracking_tolerance

    def mapped_s(self, n, s):
        if n not in self.installed:
            return s
        p = self.patches[n]
        return self.agvs[n].coord.offsets[p["first"] + len(p["pieces"])] + s - p["old_end"]

    def horizon(self, n):
        if self.state.maneuver[n] is not None:
            return self.mapped_s(n, self.patches[n]["old_end"])
        q = self.state.q[n]
        if q == len(self.old[n].lengths) - 1:
            return self.agvs[n].coord.total
        return self.mapped_s(n, self.old[n].offsets[q] + self.old[n].lengths[q])

    def start(self, n):
        if not self.transfer_ready(n, ENTRY):
            raise RuntimeError("departure requires a measured stop inside the entry tube")
        self.attempts[n] += 1
        move = self.moves[n]
        try:
            self.state = self.k.start_maneuver(self.model, self.state, move)
        except self.k.AdmissionError as exc:
            if str(exc) != "occupied_token":
                raise
            if self.attempts[n] == 1:
                blockers = {
                    token_id(t): self.state.owner[t]
                    for t in sorted(move.cover)
                    if self.state.owner.get(t) not in (None, n)
                }
                self.emit("denied", n, reason=str(exc), blocking=blockers)
            return
        r = self.agvs[n]
        before = native_state(r)
        patch = self.patches[n]
        r.path = patch["path"]
        r.smooth_joints = set(patch["smooth"])
        r.init_path_lengths()
        r.update_position(0.0, patch["first"])
        if xy_gap(before, native_state(r)) > TOL or abs(r.get_s() - ENTRY) > TOL:
            raise RuntimeError("discontinuous route replacement")
        self.installed.add(n)
        self.pending.remove(n)
        self.emit("start_maneuver", n, attempt=self.attempts[n])

    def update(self):
        for n in self.agvs:
            if self.state.maneuver[n] is not None and self.transfer_ready(n, self.horizon(n)):
                self.state = self.k.finish_maneuver(self.model, self.state, n)
                self.emit("finish_maneuver", n)
            if n not in self.installed or self.state.maneuver[n] is not None:
                continue
            q = self.state.q[n]
            if q < len(self.old[n].lengths) - 1:
                if self.state.episode[n].target is None:
                    self.open_episode(n)
                if self.transfer_ready(n, self.horizon(n)):
                    self.state = self.k.advance(self.model, self.state, n)
                    self.emit("advance", n)
        for n in self.order:
            if n in self.pending:
                self.start(n)
        for n in self.agvs:
            self.agvs[n].horizon_s = self.horizon(n) if n in self.installed else ENTRY


class WheelIntegration:
    """Run the same two-wheeled tracking plants inside the native fleet's contact hook."""

    def __init__(self, fleet, supervisor, dt, h, routes=ROUTES, *, lateral_offset=LATERAL_OFFSET):
        self.routes = routes
        self.fleet, self.dt, self.h = fleet, dt, h
        self.profile = fleet.agvs[0].profile
        self.last = [r.get_s() for r in fleet.agvs]
        self.goals = {}
        self.plants = []
        refs = [reference(r, s) for r, s in zip(fleet.agvs, self.last)]
        for n, (x, y, theta) in zip(self.routes, refs):
            p = Plant(
                x - lateral_offset * math.sin(theta),
                y + lateral_offset * math.cos(theta),
                theta,
                0.0,
                0.0,
            )
            self.plants.append(p)
            supervisor.physical[n] = p
        self.trace = [[round(fleet.sim_time, 9), refs, [p.record() for p in self.plants]]]
        self.contact_check = fleet._check_physical_collisions
        fleet._check_physical_collisions = self.advance

    def advance(self):
        import numpy as np

        steps = round(self.dt / self.h)
        end = [r.get_s() for r in self.fleet.agvs]
        for j in range(steps):
            now = round(self.fleet.sim_time - self.dt + (j + 1) * self.h, 9)
            refs = []
            for i, (n, r, p) in enumerate(zip(self.routes, self.fleet.agvs, self.plants)):
                ds = (end[i] - self.last[i]) / steps
                a = reference(r, self.last[i] + j * ds)
                b = reference(r, self.last[i] + (j + 1) * ds)
                p.advance(p.follow(a, b, ds, self.h), self.h, self.profile)
                if xy_gap(p.record(), b) > self.profile.tracking_tolerance:
                    raise RuntimeError("tracked centre exceeded its allowed error")
                if (
                    r.state.status == "finished"
                    and stopped(p)
                    and xy_gap(p.record(), self.routes[n][-1]) <= GOAL_TOLERANCE
                ):
                    self.goals.setdefault(n, now)
                refs.append(b)
            self.trace.append([now, refs, [p.record() for p in self.plants]])
        self.last = end
        # The native pose trace records the guide curve; its contact monitor
        # observes measured wheel poses during this live collision check.
        for r, p in zip(self.fleet.agvs, self.plants):
            r.get_render_pos = lambda p=p: np.array([p.x, p.y])
        try:
            self.contact_check()
        finally:
            for r in self.fleet.agvs:
                del r.get_render_pos


def run(kernel, setting, order, dt, h, *, supervisor_factory=DualSupervisor, lateral_offset=LATERAL_OFFSET):
    from control.StageTransitionControl import ControlMethod

    fleet = new_fleet(PATHS)
    patches, geometry = proposals(fleet, setting)
    f = supervisor_factory(kernel, fleet, patches, geometry, order)
    fleet.set_control_method(ControlMethod.DEFAULT)
    fleet.net_supervisor = f
    trace = [[0.0, [native_state(r) for r in fleet.agvs]]]
    parked = None
    offer = None
    wheels = None
    for tick in range(round(110 / dt)):
        now = round(tick * dt, 9)
        if offer is None and all(f.transfer_ready(n, ENTRY) for n in NAMES):
            if parked is None:
                parked = tick
            if (tick - parked) * dt >= DWELL - TOL:
                offer = now
                if h is not None:
                    wheels = WheelIntegration(fleet, f, dt, h, lateral_offset=lateral_offset)
                f.pending.update(order)
                f.emit(
                    "offer", order=list(order), native_poses=[native_state(r) for r in fleet.agvs]
                )
        fleet.step_all(dt)
        trace.append([round((tick + 1) * dt, 9), [native_state(r) for r in fleet.agvs]])
        if fleet.all_finished() and (wheels is None or len(wheels.goals) == len(NAMES)):
            break
    else:
        raise RuntimeError(f"unfinished {setting} {order} {dt} {h} {f.events[-2:]} {trace[-1]}")
    if any(f.state.maneuver[n] is not None or f.state.episode[n].target is not None for n in NAMES):
        raise AssertionError("an open maneuver or episode remains at the goals")
    return {"patches": patches, "certificates": geometry}, {
        "setting": setting,
        "order": order,
        "native_dt_s": dt,
        "physical_dt_s": h,
        "offer_s": offer,
        "events": f.events,
        "attempts": dict(f.attempts),
        "trace": trace,
        "completion_s": {NAMES[i]: round(t, 9) for i, t in fleet.finish_times.items()},
        "physical_trace": wheels.trace if wheels else [],
        "physical_goal_s": wheels.goals if wheels else {},
        "native_collisions": fleet.collision_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    kernel = load_dependencies(args.simulator, args.model)
    out = {
        "simulator": SIMULATOR,
        "model": model_id(args.model),
        "names": NAMES,
        "nominal": PATHS,
        "body_radius_m": 0.17,
        "tracking_allowance_m": 0.05,
        "initial_live_lateral_offset_m": LATERAL_OFFSET,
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
        "settings": {},
        "runs": [],
    }
    for setting in SETTINGS:
        for order in (NAMES, tuple(reversed(NAMES))):
            for dt, h in CLOCKS:
                for physical_dt in (None, h):
                    geom, outcome = run(kernel, setting, order, dt, physical_dt)
                    if setting in out["settings"] and out["settings"][setting] != geom:
                        raise AssertionError("inputs changed within paired runs")
                    out["settings"][setting] = geom
                    out["runs"].append(outcome)
                    print(
                        setting,
                        order,
                        dt,
                        physical_dt,
                        outcome["completion_s"],
                        outcome["physical_goal_s"],
                        flush=True,
                    )
    payload = json.dumps(out, allow_nan=False, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(payload, compresslevel=8, mtime=0))


if __name__ == "__main__":
    main()
