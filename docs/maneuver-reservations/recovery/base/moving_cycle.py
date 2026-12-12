"""Run the moving seven-robot handover in the pinned MMRS simulator.

    python suite/moving_cycle.py /path/to/checkout --output moving-cycle.json.gz

The two endpoint configurations use the native Petri-net supervisor. The added
batch supervisor delivers the selected intermediate limits and route changes.
Times are integer simulation ticks internally. Recorded poses are simulator
outputs. A row's mode and horizon apply to the step ending at its timestamp.
"""
import argparse
import copy
import gzip
import json
import math
import subprocess
import sys
from itertools import combinations, permutations, product
from pathlib import Path

from crossing import ACCEL, EPS, REVISION, SpeedReference, braking_distance, require
from hold_family import build_family, schedule

NAMES = ("A0", "X", "C0", "D0", "A1", "C1", "D1")
GRID_NAMES = ("A0", "X0", "B0_1", "B0_2", "A1", "B1_1", "B1_2")
FORK = 0.75
STEM = 1.25
FILLET = STEM - FORK
DELIVERY = 0.10
RETURN = 0.05
PRIMARY_DT = 0.05
FINE_DT = 0.025
OFFER = 1.0
LATE_OFFER = 3.25
THREE_ROUNDS = 3


def rounded(value):
    return round(float(value), 12)


def layout():
    grid = build_family(1, 3)
    result = {}
    for name, grid_name in zip(NAMES, GRID_NAMES):
        robot = grid[grid_name]
        x, y = robot.start
        heading = 1 if robot.new[1] > y else -1
        start = (x, y - heading * STEM)
        fork = (x, y - heading * FILLET)
        if robot.old == robot.start:
            old_tail = [[fork, robot.start]]
        else:
            side = 1 if robot.old[0] > x else -1
            elbow = (x + side * FILLET, y)
            # Two successive vertical (horizontal) control edges at the start
            # (end) yield zero end curvature and continuous yaw rate at the joins.
            corner = [fork, (x, y - .85 * heading * FILLET), (x, y - .40 * heading * FILLET),
                      (x + .40 * side * FILLET, y), (x + .85 * side * FILLET, y), elbow]
            old_tail = [corner, [elbow, robot.old]]
        result[name] = dict(old=[[start, fork], *old_tail],
                            new=[[start, fork], [fork, robot.new]],
                            fork_m=FORK, hold_horizon_m=FORK, direction=heading)
    return result


def make_fleet(geometry, version):
    from control.AGV import AGV
    from control.RobotProfile import load_profile
    from control.StageTransitionControl import StageTransitionControl

    fleet = StageTransitionControl()
    for i, name in enumerate(NAMES):
        item = geometry[name]
        path = item[version]
        robot = AGV(i, [path[0][0], path[-1][-1]], (0, item["direction"]),
                    load_profile("turtlebot4"), "navy", "navy")
        robot.path = path
        robot.smooth_joints = set(range(len(path) - 1))
        robot.init_path_lengths()
        fleet.agvs.append(robot)
    fleet.prepare_simulation()
    require(fleet.feasibility.feasible and not fleet.mmrs_net.resources,
            "each endpoint must have a feasible, conflict-free Petri net")
    return fleet


def bounds(curve):
    return tuple((min(axis), max(axis)) for axis in zip(*curve))


def box_distance(first, second):
    return math.hypot(*(max(0.0, left[0] - right[1], right[0] - left[1])
                        for left, right in zip(bounds(first), bounds(second))))


def classify(first, second, diameter):
    """Certify separation by control boxes, or intersection by straight pieces."""
    if all(box_distance(a, b) > diameter for a in first for b in second):
        return False
    # For axis-aligned line segments the boxes are the segments themselves.
    def axis_segment(curve):
        return len(curve) == 2 and any(a == b for a, b in zip(*curve))
    if any(axis_segment(a) and axis_segment(b) and box_distance(a, b) <= diameter
           for a in first for b in second):
        return True
    raise ValueError("the bounding boxes leave a comparison open")


def offer_graph(geometry, fleet):
    paths = {}
    diameter = 2 * fleet.agvs[0].safety_radius
    for name, robot in zip(NAMES, fleet.agvs):
        require(0 < robot.get_s() < FORK and robot.stage_pass.speed > 0,
                "every robot must be moving on its shared approach")
        position = tuple(robot.get_render_pos())
        paths[name] = {}
        for key in ("old", "new"):
            first, *tail = geometry[name][key]
            paths[name][key] = [[position, first[1]], *tail]
    for i, j in combinations(NAMES, 2):
        require(all(not classify(paths[i][key], paths[j][key], diameter)
                    for key in ("old", "new")), "overlapping endpoint permissions")
    edges = {(i, j) for i, j in permutations(NAMES, 2)
             if classify(paths[i]["old"], paths[j]["new"], diameter)}
    expected = {("A0", "X"), ("X", "A0"), ("A1", "X"), ("X", "A1"),
                ("A0", "C0"), ("C0", "D0"), ("A1", "C1"), ("C1", "D1")}
    require(edges == expected, "changed handover graph")
    return edges


def assignments(edges):
    """Enumerate all valid round assignments for the jointly and conditionally optimal sets."""
    # Also check every hold subset, so no additional equally small set is silently omitted.
    feasible = []
    for k in range(len(NAMES) + 1):
        for chosen in combinations(NAMES, k):
            times = schedule(NAMES, edges, set(chosen))
            if times and max(end for _, end in times.values()) <= THREE_ROUNDS:
                feasible.append(chosen)
    require(min(map(len, feasible)) == 2 and min(len(h) for h in feasible if "X" in h) == 3,
            "unexpected optimum")
    chosen_sets = [h for h in feasible if len(h) == 2 or (len(h) == 3 and "X" in h)]
    require(len(chosen_sets) == 5, "unexpected tie count")
    result = []
    for held in chosen_sets:
        earliest = schedule(NAMES, edges, set(held))
        labels = [[(i, j) for i in range(1, 4) for j in range(i, 4) if (i < j) == (n in held)]
                  for n in NAMES]
        for row in product(*labels):
            times = dict(zip(NAMES, row))
            if all(times[i][0] < times[j][1] for i, j in edges):
                result.append((held, times, times == earliest))
    require(len(result) == 31, "unexpected number of three-round assignments")
    return result


class Refusal(Exception):
    """Delivered instruction would leave the common executable approach."""


class BatchSupervisor:
    def __init__(self, fleet, target, dt, rounds, modes, events):
        from control.NetSupervisor import NetSupervisor
        self.fleet = fleet
        self.original = fleet.net_supervisor
        self.target = target
        self.receiver = NetSupervisor(target.mmrs_net, fleet.agvs)
        self.receiver.take_over(fleet.net_supervisor, self.receiver.stages)
        self.dt = dt
        self.rounds = rounds
        self.modes = modes
        self.events = events
        self.round = 1
        self.sent = None
        self.pending = {}
        self.stopping = set()

    def event(self, kind, name=None):
        self.events.append(dict(t_s=rounded(self.fleet.sim_time), round=self.round, kind=kind, name=name))

    def issue(self, tick):
        self.event("send")
        self.sent = tick
        self.pending = {}
        self.stopping = set()
        for name in NAMES:
            leave, adopt = self.rounds[name]
            if leave == self.round or adopt == self.round:
                self.pending[name] = None
        require(bool(self.pending), "empty round")

    def deliver(self, tick):
        for name in self.pending:
            index = NAMES.index(name)
            robot = self.fleet.agvs[index]
            stop = robot.get_s() + braking_distance(robot.stage_pass.speed, self.dt)
            leave, adopt = self.rounds[name]
            if leave == self.round and leave < adopt:
                if stop > FORK + EPS:
                    self.event("decline", name)
                    raise Refusal
                self.modes[index] = "hold"
                robot.horizon_s = min(FORK, stop)
                self.stopping.add(name)
                self.event("hold", name)
            else:
                position = robot.get_render_pos()
                # Both path representations use precisely the same first curve and parameter.
                if robot.state.current_curve_idx != 0:
                    self.event("decline", name)
                    raise Refusal
                target = self.target.agvs[index]
                robot.path, robot.coord = target.path, target.coord
                robot.marked_states = target.marked_states
                robot.smooth_joints = target.smooth_joints
                require(math.dist(position, robot.get_render_pos()) < 1e-12, "moved on route change")
                self.receiver._apply(index, robot)
                self.modes[index] = "new"
                self.pending[name] = tick + round(RETURN / self.dt)
                self.event("new", name)

    def update(self):
        tick = round(self.fleet.sim_time / self.dt)
        if self.sent is None:
            self.issue(tick)
        if tick == self.sent + round(DELIVERY / self.dt):
            self.deliver(tick)
        for name in NAMES:
            if name in self.stopping:
                robot = self.fleet.agvs[NAMES.index(name)]
                if robot.stage_pass.speed == 0:
                    require(abs(robot.get_s() - robot.horizon_s) < EPS, "stopped short of commanded limit")
                    self.stopping.remove(name)
                    self.pending[name] = tick + round(RETURN / self.dt)
                    self.event("stop", name)
            if name in self.pending and self.pending[name] == tick:
                self.event("ack", name)
                del self.pending[name]
        if self.pending:
            return
        if self.round < THREE_ROUNDS:
            self.round += 1
            self.issue(tick)
        else:
            self.event("complete")
            self.fleet.mmrs_net = self.receiver.mmrs
            self.fleet.net_supervisor = self.receiver
            self.receiver.update()


def trace_row(fleet, modes):
    states = []
    for robot, mode in zip(fleet.agvs, modes):
        x, y = robot.get_render_pos()
        states.append([rounded(robot.get_s()), rounded(robot.stage_pass.speed), rounded(x), rounded(y),
                       rounded(min(robot.horizon_s, robot.coord.total)), mode])
    return [rounded(fleet.sim_time), states]


def initial(old, dt):
    fleet = copy.deepcopy(old)
    for robot in fleet.agvs:
        robot.stage_pass = SpeedReference(robot, dt)
    return fleet


def run(old, new, geometry, dt, offer, held, rounds, earliest):
    fleet = initial(old, dt)
    target = copy.deepcopy(new)
    events = []
    modes = ["old"] * len(NAMES)
    trace = [trace_row(fleet, modes)]
    displacement_error = 0.0
    received = "retained" if rounds is None else "completed"
    refused_at = None
    for tick in range(round(50 / dt)):
        if tick == round(offer / dt):
            edges = offer_graph(geometry, fleet)
            events.append(dict(t_s=rounded(fleet.sim_time), round=0, kind="offer", name=None))
            if rounds is not None:
                require(all(rounds[i][0] < rounds[j][1] for i, j in edges), "invalid schedule")
                fleet.net_supervisor = BatchSupervisor(fleet, target, dt, rounds, modes, events)
        previous = [r.get_s() for r in fleet.agvs]
        try:
            fleet.step_all(dt)
        except Refusal:
            # For these five late offers refusal precedes every local change.
            # Resume the same native old allocation and check its entire suffix.
            require(all(mode == "old" for mode in modes), "rollback would need another schedule")
            require(all(e["kind"] not in ("new", "hold") for e in events), "instruction already live")
            received = "declined"
            refused_at = len(trace) - 1
            fleet.net_supervisor = fleet.net_supervisor.original
            fleet.step_all(dt)
        for before, robot in zip(previous, fleet.agvs):
            at_goal = before >= robot.coord.total - 1e-12 and robot.state.status == "finished"
            expected = 0 if at_goal else robot.stage_pass.mean * dt
            displacement_error = max(displacement_error, abs(robot.get_s() - before - expected))
            require(robot.get_s() <= robot.horizon_s + EPS, "passed a live horizon")
        trace.append(trace_row(fleet, modes))
        require(not fleet.collision_count, "native simulator recorded collision")
        if fleet.all_finished():
            require(fleet.mmrs_net.net.marking == fleet.mmrs_net.final_marking, "invalid terminal marking")
            break
    else:
        raise RuntimeError("mission did not finish")
    require(displacement_error < EPS, "simulator clipped displacement")
    end = next((e["t_s"] for e in events if e["kind"] == "complete"), None)
    if received == "completed":
        require(modes == ["new"] * 7 and end is not None, "handover incomplete")
    return dict(dt_s=dt, offer_s=offer, holds=sorted(held), rounds=rounds, earliest=earliest,
                result=received, events=events, complete_s=end, refused_index=refused_at,
                finish_s={NAMES[i]: rounded(t) for i, t in fleet.finish_times.items()},
                max_displacement_error_m=displacement_error, trace=trace)


def curvature_bound(vertices, depth=8):
    """Bound |v x a| / |v|^3 on the whole curve by subdividing derivative hulls."""
    from control import Bezier

    def upper(velocity, acceleration, remaining):
        if remaining:
            left_v, right_v = Bezier.split(velocity, .5)
            left_a, right_a = Bezier.split(acceleration, .5)
            return max(upper(left_v, left_a, remaining - 1),
                       upper(right_v, right_a, remaining - 1))
        v_box, a_box = bounds(velocity), bounds(acceleration)
        speed_lower = math.hypot(*(max(lo, -hi, 0) for lo, hi in v_box))
        require(speed_lower > 0, "stationary tangent in old turn")
        xy = [vx * ay for vx in v_box[0] for ay in a_box[1]]
        yx = [vy * ax for vy in v_box[1] for ax in a_box[0]]
        cross = max(abs(min(xy) - max(yx)), abs(max(xy) - min(yx)))
        return cross / speed_lower ** 3

    if len(vertices) == 2:
        return 0.0
    velocity = Bezier.hodograph(vertices)
    return upper(velocity, Bezier.hodograph(velocity), depth)


def check_profile(geometry, fleet, control):
    profile = fleet.agvs[0].profile
    kappa = max(curvature_bound(piece) for item in geometry.values() for piece in item["old"])
    speed = max(v[1] for _, states in control["trace"] for v in states)
    omega = kappa * speed
    wheel = speed + .5 * profile.wheel_separation * omega
    acceleration = math.hypot(ACCEL, speed * omega)
    require(omega < profile.max_angular_speed and wheel < profile.max_wheel_speed and
            acceleration < profile.reference_acceleration, "old routes exceed motion limits")
    return dict(curvature_per_m=kappa, yaw_rate_rad_s=omega, wheel_speed_m_s=wheel,
                vector_acceleration_m_s2=acceleration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.checkout.resolve()
    rev = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    require(rev == REVISION, "wrong simulator revision")
    subprocess.run(["git", "-C", root, "diff", "--quiet", "HEAD", "--", "control", "robot_profiles"],
                   check=True)
    sys.path.insert(0, str(root))
    geometry = layout()
    old, new = (make_fleet(geometry, version) for version in ("old", "new"))
    fleet = initial(old, PRIMARY_DT)
    for _ in range(round(OFFER / PRIMARY_DT)):
        fleet.step_all(PRIMARY_DT)
    edges = offer_graph(geometry, fleet)
    choices = assignments(edges)
    control = run(old, new, geometry, PRIMARY_DT, OFFER, (), None, False)
    control["id"] = "retain_old"
    control["curvature_bounds"] = check_profile(geometry, old, control)
    runs = []
    for held, rounds, early in choices:
        trial = run(old, new, geometry, PRIMARY_DT, OFFER, held, rounds, early)
        approach = round((OFFER + DELIVERY) / PRIMARY_DT) + 1
        require(trial["trace"][:approach] == control["trace"][:approach], "unequal approach")
        runs.append(trial)
        if early:
            runs.append(run(old, new, geometry, FINE_DT, OFFER, held, rounds, early))
            late = run(old, new, geometry, PRIMARY_DT, LATE_OFFER, held, rounds, early)
            require(late["result"] == "declined" and late["trace"] == control["trace"],
                    "decline must reproduce the moving old-allocation control")
            late["fallback"] = dict(control=control["id"], finish_s=late["finish_s"],
                                    resume_at_index=late["refused_index"])
            late["trace"] = late["trace"][:late["refused_index"] + 1]
            runs.append(late)
    profile = old.agvs[0].profile
    result = dict(revision=rev, names=NAMES, layout=geometry, edges=sorted(edges),
                  profile=profile.name, body_radius_m=profile.radius, tracking_allowance_m=profile.tracking_tolerance,
                  max_acceleration_m_s2=ACCEL, delivery_s=DELIVERY, ack_return_s=RETURN,
                  trace_columns=["t_s", "states_in_name_order"],
                  state_columns=["s_m", "v_m_s", "x_m", "y_m", "h_m", "mode"],
                  runs=runs, controls=[control])
    data = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))


if __name__ == "__main__":
    main()
