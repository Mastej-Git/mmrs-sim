"""Run a stopped local bypass using the native simulator and the fixed-plant reference kernel.

python experiment.py <simulator-checkout> <publication-checkout> --output trials.json.gz
"""

import argparse
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys

from fixture_geometry import NOMINAL, build_certificate, make_kernel_model

SIMULATOR = "31d5c1541735beeec57b5bbb35cafcefd47428ab"
MODEL = "71ded634904e5ddcea87e9eb88cf037d886869df"
NAMES = ("A", "B")
ENTRY = 1.0
ZONE_START, ZONE_END, OFFSET, SIDE = 2.0, 3.0, 0.90, 1
DWELL = 0.50
TOL = 1e-8


def model_id(model):
    if model == Path("paper"):
        from hashlib import sha256

        source = Path(__file__).with_name("paper_controller.py")
        return "paper-reservation-reference@sha256:" + sha256(source.read_bytes()).hexdigest()
    return MODEL


def load_dependencies(simulator, model, *, simulator_revision=SIMULATOR):
    checkouts = [(simulator, simulator_revision)]
    if model != Path("paper"):
        checkouts.append((model, MODEL))
    for path, revision in checkouts:
        observed = subprocess.check_output(
            ["git", "-C", path, "rev-parse", "HEAD"], text=True
        ).strip()
        if observed != revision:
            raise ValueError(f"{path}: expected {revision}, found {observed}")
    sys.path.insert(0, str(simulator.resolve()))
    if model == Path("paper"):
        import paper_controller

        return paper_controller
    sys.path.insert(0, str(model.resolve() / "reference/python"))
    from mmrs_v09 import controller

    return controller


def new_fleet(nominal=NOMINAL, *, names=NAMES):
    from control.AGV import AGV
    from control.RobotProfile import load_profile
    from control.StageTransitionControl import ControlMethod, StageTransitionControl

    fleet = StageTransitionControl()
    fleet.set_control_method(ControlMethod.DYNAMIC)
    for i, name in enumerate(names):
        path = nominal[name]
        x, y = path[0][0]
        u, v = path[0][1]
        length = math.hypot(u - x, v - y)
        heading = ((u - x) / length, (v - y) / length)
        agv = AGV(
            i, [path[0][0], path[-1][-1]], heading, load_profile("turtlebot4"), "navy", "navy"
        )
        agv.path = path
        agv.smooth_joints = set(range(len(path) - 1))
        agv.init_path_lengths()
        fleet.agvs.append(agv)
    fleet.prepare_simulation()
    if not fleet.feasibility.feasible:
        raise ValueError(fleet.feasibility.reason)
    return fleet


def candidate(fleet, side=SIDE):
    from control.RouteBypass import bypass_polygon, quadratic_bspline, replace_fragment

    a = fleet.agvs[0]
    polygon, end = bypass_polygon(
        a.path,
        a.coord,
        ENTRY,
        ZONE_START,
        ZONE_END,
        OFFSET,
        side,
        fleet.bypass.MAX_TURN,
        fleet.bypass.MAX_OFFSET_POINTS,
    )
    if polygon is None:
        raise ValueError("native planner rejected geometry")
    pieces = quadratic_bspline(polygon)
    iterator = iter(range(100))
    path, _, smooth, first = replace_fragment(
        a.path,
        fleet.curve_labels[0],
        a.smooth_joints,
        a.coord,
        ENTRY,
        end,
        pieces,
        lambda: f"candidate{next(iterator)}",
    )
    return dict(pieces=pieces, path=path, smooth=smooth, first=first, old_end=end)


def native_state(agv):
    from control import Bezier

    i, t = agv.state.current_curve_idx, agv.state.current_t
    x, y = agv.get_render_pos()
    dx, dy = Bezier.unit_tangent(agv.path[i], t)
    return [
        float(x),
        float(y),
        math.atan2(dy, dx),
        float(agv.get_s()),
        float(agv.motion_controller.current_velocity),
        float(min(agv.horizon_s, agv.coord.total)),
        int(i),
        float(t),
    ]


def token_id(token):
    return f"{token.kind}:{token.value}"


class FixedSupervisor:
    def __init__(self, kernel, fleet, geometry, patch, events):
        self.k = kernel
        self.fleet = fleet
        self.model, self.maneuver = make_kernel_model(kernel, geometry)
        self.state = kernel.initial_state(self.model)
        self.patch = patch
        self.events = events
        self.rejoined = False
        self.active_offer = False
        self.continue_nominal = False
        self.matched_denials = set()
        self.physical_gate = None
        self.staging = {name: agv.coord for name, agv in zip(NAMES, fleet.agvs)}
        self.installed = False
        self.emit("initial", None)

    def snapshot(self):
        order = self.k.find_safe_order(self.model, self.state)
        assert order is not None and self.k.check_safe_order(self.model, self.state, order)
        return dict(
            q=self.state.q.copy(),
            active=sorted(self.k.active_robots(self.state)),
            episode_targets={n: e.target for n, e in self.state.episode.items()},
            owners={token_id(t): n for t, n in sorted(self.state.owner.items())},
            claims={
                n: sorted(token_id(t) for t in self.k.claim(self.model, self.state, n))
                for n in NAMES
            },
            order=order,
            maneuver_active=self.state.maneuver["A"] is not None,
        )

    def emit(self, kind, name, **extra):
        self.events.append(
            dict(
                t_s=round(self.fleet.sim_time, 9),
                kind=kind,
                robot=name,
                state=self.snapshot(),
                **extra,
            )
        )

    def try_transition(self, kind, name, op, needed=None):
        try:
            self.state = op()
        except self.k.AdmissionError as err:
            reason = str(err)
            blocking = {
                token_id(t): self.state.owner[t]
                for t in (needed or ())
                if self.state.owner.get(t) not in (None, name)
            }
            tag = (kind, name, reason, tuple(sorted(blocking.items())))
            if tag not in self.matched_denials:
                self.emit("denied", name, action=kind, reason=reason, blocking=blocking)
                self.matched_denials.add(tag)
            return False
        self.emit(kind, name)
        return True

    def can_transfer(self, kind, name):
        return self.physical_gate is None or self.physical_gate(kind, name)

    def install_route(self):
        a = self.fleet.agvs[0]
        before = native_state(a)
        assert abs(before[3] - ENTRY) < TOL and before[4] == 0
        a.path = self.patch["path"]
        a.smooth_joints = self.patch["smooth"]
        a.init_path_lengths()
        a.update_position(0.0, self.patch["first"])
        assert math.dist(a.get_render_pos(), before[:2]) < TOL
        self.installed = True

    def coordinate(self, name, old_s):
        if name != "A" or not self.installed:
            return old_s
        first = self.patch["first"]
        end = self.fleet.agvs[0].coord.offsets[first + len(self.patch["pieces"])]
        return old_s - self.patch["old_end"] + end

    def end_of_stage(self, name):
        k = self.state.q[name]
        old = self.staging[name]
        return self.coordinate(name, old.offsets[k] + old.lengths[k])

    def update(self):
        for name, agv in zip(NAMES, self.fleet.agvs):
            if agv.state.status == "finished":
                continue
            if (
                self.state.episode[name].target is None
                and self.state.q[name] < len(self.model.routes[name]) - 1
            ):
                self.try_transition(
                    "commit_episode",
                    name,
                    lambda: self.k.commit_episode(self.model, self.state, name),
                )
            if name == "A" and self.state.maneuver[name] is not None:
                end = self.coordinate(name, self.patch["old_end"])
                if abs(agv.get_s() - end) < TOL:
                    if not self.can_transfer("finish_maneuver", name):
                        agv.horizon_s = end
                        continue
                    assert agv.motion_controller.current_velocity == 0.0
                    self.state = self.k.finish_maneuver(self.model, self.state, name)
                    self.rejoined = True
                    self.emit("finish_maneuver", name)
                else:
                    agv.horizon_s = end
                    continue
            if (
                name == "A"
                and not self.continue_nominal
                and self.state.q[name] == 0
                and abs(agv.get_s() - ENTRY) < TOL
            ):
                # The service stop remains closed until the driver posts the offer.
                if self.active_offer and self.can_transfer("start_maneuver", name):
                    ok = self.try_transition(
                        "start_maneuver",
                        name,
                        lambda: self.k.start_maneuver(self.model, self.state, self.maneuver),
                        self.maneuver.cover,
                    )
                    if ok:
                        self.install_route()
                        agv.horizon_s = self.coordinate(name, self.patch["old_end"])
                        continue
                agv.horizon_s = ENTRY
                continue
            end = self.end_of_stage(name)
            if (
                abs(agv.get_s() - end) < TOL
                and self.state.episode[name].target is not None
                and self.can_transfer("advance", name)
            ):
                target = self.model.stage(name, self.state.q[name] + 1)
                self.try_transition(
                    "advance",
                    name,
                    lambda: self.k.advance(self.model, self.state, name),
                    target.cover,
                )
            agv.horizon_s = self.end_of_stage(name)


def stop_at_boundaries(agv, stops):
    """Diagnostic: retain native control and insert the same physical stop points."""
    original_step = agv.step
    remaining = list(stops)

    def gated_step(dt):
        if (
            remaining
            and abs(agv.get_s() - remaining[0]) < TOL
            and agv.motion_controller.current_velocity == 0.0
        ):
            remaining.pop(0)
        if remaining:
            agv.horizon_s = min(agv.horizon_s, remaining[0])
        original_step(dt)

    agv.step = gated_step


def run(kernel, dt, policy, *, nominal=NOMINAL, side=SIDE, observe_check=None):
    from control.StageTransitionControl import ControlMethod

    f = new_fleet(nominal)
    patch = candidate(f, side)
    reconnect, _ = f.agvs[0].coord.locate(patch["old_end"])
    geometry = build_certificate(patch["pieces"], nominal, reconnect)
    geometry.update(
        old_entry_s_m=ENTRY,
        old_rejoin_s_m=patch["old_end"],
        new_first_index=patch["first"],
        revised_path_A=patch["path"],
        body_radius_m=0.17,
        tracking_allowance_m=0.05,
    )
    events = []
    fixed = None
    if policy in ("fixed", "fixed_busy", "fixed_nominal"):
        fixed = FixedSupervisor(kernel, f, geometry, patch, events)
        f.set_control_method(ControlMethod.DEFAULT)
        f.net_supervisor = fixed
    a, b = f.agvs
    original_step = a.step
    offered = False

    def service_step(h):
        if not offered:
            a.horizon_s = min(a.horizon_s, ENTRY)
        original_step(h)

    a.step = service_step
    if policy == "native_matched_stops":
        stop_at_boundaries(b, [*b.coord.offsets[1:], b.coord.total])
    stop_tick = None
    observe_rejoin = False
    trace = [[0.0, [native_state(r) for r in f.agvs]]]
    verdict = None
    for tick in range(round(110 / dt)):
        now = round(tick * dt, 9)
        if (
            stop_tick is None
            and abs(a.get_s() - ENTRY) < TOL
            and a.motion_controller.current_velocity == 0.0
        ):
            stop_tick = tick
            events.append(dict(t_s=now, kind="stopped", robot="A"))
        dwell_done = stop_tick is not None and tick >= stop_tick + round(DWELL / dt)
        if policy == "fixed_busy" and not offered:
            dwell_done = dwell_done and fixed.state.q["B"] == 1
        if dwell_done and not offered:
            offered = True
            events.append(
                dict(
                    t_s=now,
                    kind="offer",
                    robot="A",
                    a_speed=a.motion_controller.current_velocity,
                    native_poses=[native_state(r) for r in f.agvs],
                )
            )
            assert a.motion_controller.current_velocity == 0.0
            if fixed:
                fixed.active_offer = policy != "fixed_nominal"
                fixed.continue_nominal = policy == "fixed_nominal"
            elif policy in ("native_offered", "native_matched_stops"):
                evaluation = (a, ENTRY, ZONE_START, ZONE_END, OFFSET, side)
                extra = {}
                if observe_check is None:
                    verdict, c = f.bypass.evaluate(*evaluation)
                else:
                    verdict, c, extra = observe_check(f, evaluation)
                events.append(
                    dict(
                        t_s=now,
                        kind="native_evaluation",
                        robot="A",
                        verdict=verdict,
                        **extra,
                        native_stages_before={
                            str(i): s.place for i, s in f.net_supervisor.stages.items()
                        },
                    )
                )
                if c is not None:
                    assert c.curves == patch["pieces"] and c.robots[0].path == patch["path"]
                    assert c.mmrs.sequential_order(c.mmrs.marking_of(c.stages)) is not None
                    f.bypass.commit(c)
                    if policy == "native_matched_stops":
                        rejoin = a.coord.offsets[patch["first"] + len(patch["pieces"])]
                        next_stage_end = (
                            rejoin + nominal["A"][reconnect][-1][0] - (patch["old_end"] - ENTRY)
                        )
                        stop_at_boundaries(a, [rejoin, next_stage_end, a.coord.total])
                    observe_rejoin = True
                    events.append(dict(t_s=now, kind="native_commit", robot="A"))
        f.step_all(dt)
        t1 = round((tick + 1) * dt, 9)
        if observe_rejoin and a.state.current_curve_idx >= patch["first"] + len(patch["pieces"]):
            events.append(dict(t_s=t1, kind="native_rejoin_sample", robot="A"))
            observe_rejoin = False
        trace.append([t1, [native_state(r) for r in f.agvs]])
        if all(r.state.status == "finished" for r in f.agvs):
            break
    if not all(r.state.status == "finished" for r in f.agvs):
        raise RuntimeError(f"unfinished {policy}: {trace[-1]}, {events[-3:]}")
    if fixed:
        assert fixed.rejoined == (policy != "fixed_nominal")
        assert all(fixed.state.episode[n].target is None for n in NAMES)
    return geometry, dict(
        policy=policy,
        dt_s=dt,
        events=events,
        trace=trace,
        paths=[r.path for r in f.agvs],
        completion_s={NAMES[i]: round(t, 9) for i, t in f.finish_times.items()},
        stock_commits=f.dynamic_reconfig_count,
        native_collisions=f.collision_count,
        bypass_stats=dict(f.bypass.stats),
        offered_verdict=verdict,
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
        "names": NAMES,
        "state_columns": [
            "x_m",
            "y_m",
            "heading_rad",
            "s_m",
            "v_m_s",
            "horizon_m",
            "curve_idx",
            "curve_t",
        ],
        "dwell_s": DWELL,
        "runs": [],
    }
    for policies in [
        ("native_stock", "native_offered", "fixed", "fixed_busy"),
        ("fixed_nominal", "native_matched_stops"),
    ]:
        for dt, policy in ((dt, p) for dt in (0.05, 0.025) for p in policies):
            geometry, result = run(kernel, dt, policy)
            if "geometry" in out:
                assert out["geometry"] == geometry
            out["geometry"] = geometry
            out["runs"].append(result)
    data = json.dumps(out, allow_nan=False, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))


if __name__ == "__main__":
    main()
