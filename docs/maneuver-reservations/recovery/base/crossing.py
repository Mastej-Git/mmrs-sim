"""Replay a priority transfer with delayed commands in the MMRS simulator.

Run python suite/crossing.py /path/to/73-repo-clean-up from the artifact root.
The fixture is a single crossing. The delivery policy and the interval-mean
speed reference below are experimental additions to the pinned simulator.
"""
import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

from hold_family import schedule

REVISION = "31d5c1541735beeec57b5bbb35cafcefd47428ab"
LAYOUT = Path(__file__).with_name("crossing.yaml")
B, A = 0, 1
NAMES = ("B", "A")
ACCEL = 0.65
LOOKAHEAD = 0.080
OFFER_TIME = 6.60
EPS = 1e-9


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def braking_distance(speed, dt):
    """Shortest stop using constant acceleration on each complete step."""
    decrement = ACCEL * dt
    full = math.floor(speed / decrement)
    residual = speed - full * decrement
    return dt * (full * (speed + residual) + residual) / 2


class SpeedReference:
    """Command a feasible mean speed and retain the associated endpoint speeds."""

    def __init__(self, robot, dt):
        self.robot = robot
        self.dt = dt
        self.speed = 0.0
        self.original = robot.stage_pass
        self.mean = 0.0
        self.peak_acceleration = 0.0

    def get_setpoint(self):
        target = self.original.get_setpoint()
        dt = self.dt
        v = self.speed
        room = min(self.robot.horizon_s, self.robot.coord.total) - self.robot.get_s()
        require(room + EPS >= braking_distance(v, dt), "stop is out of reach")
        lower = max(0.0, v - ACCEL * dt)
        upper = min(target, v + ACCEL * dt)
        require(lower <= upper + EPS, "unreachable speed target")

        def needed(u):
            return (v + u) * dt / 2 + braking_distance(u, dt)

        if needed(upper) <= room:
            u = upper
        else:
            for _ in range(50):
                mid = (lower + upper) / 2
                if needed(mid) <= room:
                    lower = mid
                else:
                    upper = mid
            u = lower
        if u < 1e-10:
            u = 0.0
        self.peak_acceleration = max(self.peak_acceleration, abs(u - v) / dt)
        require(self.peak_acceleration <= ACCEL + EPS, "acceleration exceeded")
        require(0 <= u <= self.robot.profile.reference_speed + EPS, "speed exceeded")
        self.speed = u
        self.mean = (v + u) / 2
        return self.mean


def prepare(dt, lookahead):
    import benchmark
    from control.MMRSNet import MMRSNet
    from control.NetSupervisor import NetSupervisor
    from control.StageTransitionControl import ControlMethod

    fleet = benchmark.build_supervisor(str(LAYOUT), ControlMethod.DEFAULT)
    net = MMRSNet.from_agvs(fleet.agvs, acquire_lookahead=lookahead)
    require(net.check_feasibility().feasible and len(net.resources) == 1, "expected one crossing")
    fleet.mmrs_net = net
    fleet.net_supervisor = NetSupervisor(net, fleet.agvs)
    lanes = [[(2, 0), (2, 4)], [(0, 2), (4, 2)]]
    require(len(fleet.agvs) == 2, "expected two vehicles")
    for i, robot in enumerate(fleet.agvs):
        require(robot.id == i and robot.path == [lanes[i]], "unexpected crossing geometry")
        require(robot.state.max_a >= ACCEL and robot.profile.name == "turtlebot4", "wrong profile")
        robot.stage_pass = SpeedReference(robot, dt)
    return fleet


def candidate(fleet):
    """Compute a different allocation without changing the live marking."""
    from control.NetSupervisor import NetSupervisor

    source = fleet.net_supervisor
    model = copy.deepcopy(fleet.mmrs_net)
    start = model.net.reverse_fire(model.routes[B].stages[0].acquire)
    require(start == source.initial_marking, "B must be the sole owner")
    target = model.net.fire(model.routes[A].stages[0].acquire, start)
    for marking in (source.net.marking, start, target):
        require(not model.invariant_violations(marking), "invalid marking")
        require(model.sequential_order(marking) is not None, "no completion order")
    receiver = NetSupervisor(model, fleet.agvs)
    receiver.take_over(source, {i: model.stage(i, target) for i in (B, A)}, dropped=A)
    require(receiver.net.marking == target, "different takeover marking")
    return receiver


def interval(robot, supervisor):
    return robot.get_s(), min(robot.coord.total, supervisor.horizon(robot.id))


def gap(first, second, diameter):
    """Exact centreline minimum for the two perpendicular lanes, up to float rounding."""
    def offset(bounds):
        lo, hi = bounds
        require(lo <= hi + EPS, "permission behind vehicle")
        return max(0.0, lo - 2, 2 - hi)

    return math.hypot(offset(first), offset(second)) - diameter


def inspect_offer(fleet, proposed):
    old = [interval(r, fleet.net_supervisor) for r in fleet.agvs]
    new = [interval(r, proposed) for r in fleet.agvs]
    diameter = sum(r.safety_radius for r in fleet.agvs)
    endpoints = [gap(*regions, diameter) for regions in (old, new)]
    require(min(endpoints) > 0, "endpoint overlap")
    edges = [(i, j) for i, j in ((B, A), (A, B)) if gap(old[i], new[j], diameter) <= 0]
    rounds = schedule(range(2), edges, set())
    require(rounds is not None, "transfer needs a hold")
    return {"old_m": old, "new_m": new, "endpoint_gaps_m": endpoints,
            "expanded_diameter_m": diameter,
            "edges": [[NAMES[i], NAMES[j]] for i, j in edges],
            "rounds": {NAMES[i]: pair[0] for i, pair in rounds.items()}}


class UnresolvedDelivery(Exception):
    """The eager extension is already live and the recipient declined to shorten."""


class Delivery:
    """Two commands in flight. Once settled, resume the ordinary net supervisor."""

    def __init__(self, fleet, proposed, policy, delay, dt, offer, events):
        self.fleet = fleet
        self.old = fleet.net_supervisor
        self.proposed = proposed
        self.dt = dt
        self.due = delay
        self.age = 0
        self.issued = False
        self.shorten = False
        self.events = events
        self.margin = None
        self.outcome = "pending"
        self.wait = policy == "ordered" and offer["rounds"]["A"] > offer["rounds"]["B"]

    def log(self, event):
        self.events.append([round(self.fleet.sim_time, 8), event])

    def install(self):
        self.fleet.mmrs_net = self.proposed.mmrs
        self.fleet.net_supervisor = self.proposed
        self.proposed.update()
        self.outcome = "transferred"

    def update(self):
        b, a = self.fleet.agvs
        self.old.update()
        require(self.old.stages[B].resources and A in self.old.requests, "offer expired")
        if not self.wait:
            self.proposed._apply(A, a)
            if not self.issued:
                self.log("extend_A")
                self.issued = True
        if self.age == self.due:
            self.margin = (self.proposed.horizon(B) - b.get_s()
                           - braking_distance(b.stage_pass.speed, self.dt))
            if self.margin < 0:
                self.log("B_declines")
                self.outcome = "stale_extension" if self.issued else "kept_B"
                self.fleet.net_supervisor = self.old
                if self.issued:
                    raise UnresolvedDelivery
                return
            self.log("shorten_B")
            self.shorten = True
        if self.shorten:
            self.proposed._apply(B, b)
            if b.stage_pass.speed == 0:
                require(b.get_s() <= b.horizon_s + EPS, "late stop")
                self.log("B_stopped_ack")
                if not self.issued:
                    self.log("extend_A")
                self.install()
        self.age += 1


def run(policy, delay, dt=0.05, lookahead=LOOKAHEAD, earliest_offer=OFFER_TIME):
    fleet = prepare(dt, lookahead)
    b, a = fleet.agvs
    events, history = [], []
    transaction = offer = None
    minimum = float("inf")
    discrepancy = 0.0
    diameter = b.radius + a.radius
    for step in range(round(60 / dt)):
        if offer is None and step * dt >= earliest_offer and fleet.net_supervisor.stages[B].resources:
            require(A in fleet.net_supervisor.requests, "missing simultaneous contender")
            proposed = candidate(fleet)
            offer = inspect_offer(fleet, proposed)
            offer["speed_m_s"] = [r.stage_pass.speed for r in fleet.agvs]
            events.append([round(fleet.sim_time, 8), "offer"])
            if policy != "retain":
                transaction = Delivery(fleet, proposed, policy, delay, dt, offer, events)
                fleet.net_supervisor = transaction

        before = [r.get_s() for r in fleet.agvs]
        try:
            fleet.step_all(dt)
        except UnresolvedDelivery:
            break
        after = [r.get_s() for r in fleet.agvs]
        for i, robot in enumerate(fleet.agvs):
            if robot.state.status == "finished":
                require(robot.stage_pass.speed < EPS, "moving at goal")
            expected = robot.stage_pass.mean * dt
            if before[i] == robot.coord.total:
                expected = 0.0
            discrepancy = max(discrepancy, abs(after[i] - before[i] - expected))
            require(after[i] <= robot.horizon_s + EPS, "passed a live horizon")
        minimum = min(minimum, gap((before[B], after[B]), (before[A], after[A]), diameter))
        history.append([round(fleet.sim_time, 8)] + [
            round(float(value), 12) for r in fleet.agvs
            for value in (r.get_s(), r.stage_pass.speed, min(r.horizon_s, r.coord.total))])
        if fleet.collision_count:
            events.append([round(fleet.sim_time, 8), "overlap"])
            break
        if fleet.all_finished():
            require(fleet.mmrs_net.net.marking == fleet.mmrs_net.final_marking, "resource leak")
            break
    else:
        raise RuntimeError("mission timed out")

    require(discrepancy < EPS, "speed reference clipped by simulator")
    require(offer["edges"] == [["B", "A"]] and offer["rounds"] == {"B": 1, "A": 2},
            "expected one transfer edge")
    outcome = transaction.outcome if transaction else "retained"
    if fleet.collision_count:
        outcome = "overlap"
    if outcome in ("kept_B", "transferred", "retained"):
        require(fleet.all_finished() and minimum > EPS, "unsafe or unfinished run")
    result = {"policy": policy, "dt_s": dt, "lookahead_m": lookahead, "earliest_offer_s": earliest_offer,
              "delay_s": round(dt * delay, 8), "events": events,
              "decision": outcome,
              "arrival_margin_m": transaction.margin if transaction else None,
              "collisions": fleet.collision_count, "body_gap_lower_m": minimum,
              "max_step_error_m": discrepancy,
              "peak_acceleration_m_s2": max(r.stage_pass.peak_acceleration for r in fleet.agvs),
              "finish_s": {NAMES[i]: round(t, 8) for i, t in fleet.finish_times.items()}}
    result.update(offer=offer, trace=history)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    root = parser.parse_args().checkout.resolve()
    rev = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    require(rev == REVISION, "wrong simulator revision")
    subprocess.run(["git", "-C", root, "diff", "--quiet", "HEAD", "--", "control",
                    "utils", "robot_profiles", "benchmark.py"], check=True)
    sys.path.insert(0, str(root))
    runs = []
    for dt in (0.05, 0.025, 0.01):
        baseline = run("retain", 0, dt)
        runs.append(baseline)
        for delay_s in (0, 0.05, 0.10, 1.50):
            for policy in ("ordered", "eager"):
                result = run(policy, round(delay_s / dt), dt)
                require(result["offer"] == baseline["offer"], "unequal proposed allocations")
                prefix = round(OFFER_TIME / dt)
                require(result["trace"][:prefix] == baseline["trace"][:prefix], "unequal approach")
                runs.append(result)
    runs.append(run("ordered", 0, lookahead=None))
    # At 50 ms the first boundary after the original grant already falls at
    # 6.60 s. Only the finer resolutions add distinct earlier opportunities.
    for dt in (0.025, 0.01):
        runs.append(run("ordered", round(0.10 / dt), dt, earliest_offer=0))
    data = {"revision": rev, "layout_sha256": hashlib.sha256(LAYOUT.read_bytes()).hexdigest(),
            "trace_columns": ["t_s", "s_B", "v_B", "h_B", "s_A", "v_A", "h_A"], "runs": runs}
    print(json.dumps(data, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
