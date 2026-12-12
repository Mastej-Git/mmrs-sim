"""Replay a refused stop after partial route adoption in the seven-robot fleet.

Run with Python 3.13 and the simulator dependencies:
    python partial_recovery.py /path/to/simulator --output results.json.gz
"""
import argparse
import gzip
import json
import math
import subprocess
import sys
from itertools import combinations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "base"))
from crossing import ACCEL, EPS, REVISION, braking_distance, require
from moving_cycle import (FORK, NAMES, classify, initial, layout, make_fleet,
                          offer_graph, rounded, trace_row)

OFFER = 2.45
NORMAL = 0.10
REPLY = 0.05
ROUNDS = ({"X": "hold", "C0": "hold"},
          {"A0": "new", "A1": "new", "C1": "hold", "D0": "new"},
          {"X": "new", "C0": "new", "C1": "new", "D1": "new"})


def regions_at_offer(geometry, fleet):
    regions = {}
    for name, robot in zip(NAMES, fleet.agvs):
        pos = tuple(robot.get_render_pos())
        common = [pos, geometry[name]["old"][0][-1]]
        regions[name, "hold"] = [common]
        for mode in ("old", "new"):
            regions[name, mode] = [common, *geometry[name][mode][1:]]
    return regions


def conflicts(regions, diameter):
    return {(a, x, b, y) for a, b in combinations(NAMES, 2)
            for x, y in product(("old", "hold", "new"), repeat=2)
            if classify(regions[a, x], regions[b, y], diameter)}


def first_conflict(pairs, choices):
    return next((entry for entry in sorted(pairs) if entry[1] in choices[entry[0]]
                 and entry[3] in choices[entry[2]]), None)


class Transfer:
    """One outstanding command per vehicle. Drain all replies on a refusal."""

    def __init__(self, fleet, geometry, target, dt, delayed):
        from control.NetSupervisor import NetSupervisor
        self.fleet = fleet
        self.original = fleet.net_supervisor
        self.geometry = geometry
        self.target = target
        self.dt = dt
        self.delayed = delayed
        self.pairs = conflicts(regions_at_offer(geometry, fleet), 2 * fleet.agvs[0].safety_radius)
        self.confirmed = dict.fromkeys(NAMES, "old")
        self.actual = dict.fromkeys(NAMES, "old")
        self.pending = {}
        self.events = []
        self.envelopes = []
        self.selection = None
        self.phase = "proposal"
        self.round = 1
        self.next_id = 1
        self.final = dict.fromkeys(NAMES, "new")
        self.receiver = NetSupervisor(target.mmrs_net, fleet.agvs)
        self.receiver.take_over(self.original, self.receiver.stages)

    def ticks(self, seconds):
        count = round(seconds / self.dt)
        require(abs(count * self.dt - seconds) < EPS, "delay falls between simulation ticks")
        return count

    def event(self, kind, cmd=None, **extra):
        item = {"t_s": rounded(self.fleet.sim_time), "phase": self.phase, "kind": kind,
                "round": self.round}
        if cmd is not None:
            item.update(id=cmd["id"], robot=cmd["robot"], command=cmd["command"])
        self.events.append(dict(item, **extra))

    def envelope(self):
        choices = {n: {self.confirmed[n]} for n in NAMES}
        for cmd in self.pending.values():
            choices[cmd["robot"]].add(cmd["command"])
        require(first_conflict(self.pairs, choices) is None, "unsafe asynchronous permission envelope")
        return {n: sorted(values) for n, values in choices.items()}

    def record_envelope(self):
        choices = self.envelope()
        if not self.envelopes or self.envelopes[-1]["choices"] != choices:
            self.envelopes.append({"t_s": rounded(self.fleet.sim_time), "choices": choices})

    def issue(self, tick, commands):
        require(not self.pending, "a previous command has no reply")
        self.event("open")
        for name, mode in commands.items():
            delay = NORMAL
            if self.phase == "proposal" and self.round == 2:
                if name == "C1" and self.delayed:
                    delay = 0.35
                if name == "D0":
                    delay = 0.55
            cmd = dict(id=self.next_id, robot=name, command=mode, arrival=tick+self.ticks(delay),
                       reply=None, response=None)
            self.next_id += 1
            self.pending[name] = cmd
            self.event("send", cmd, delay_s=delay)
        self.record_envelope()

    def can_change(self, name):
        robot = self.fleet.agvs[NAMES.index(name)]
        if robot.get_s() < FORK - EPS:
            return True
        # Both routes of these two vehicles follow the very same straight line
        # past the first segment. Only the two endpoints differ.
        if name in ("D0", "D1"):
            old_end = self.geometry[name]["old"][-1][-1]
            return robot.get_s() <= math.dist(self.geometry[name]["old"][0][0], old_end) + EPS
        return False

    def adopt(self, name, mode):
        i = NAMES.index(name)
        robot = self.fleet.agvs[i]
        if mode == "new":
            require(self.can_change(name), "route switch after the physical branch")
            s = robot.get_s()
            pos = robot.get_render_pos()
            target = self.target.agvs[i]
            robot.path = target.path
            robot.coord = target.coord
            robot.marked_states = target.marked_states
            robot.smooth_joints = target.smooth_joints
            piece, parameter = robot.coord.locate(s)
            robot.update_position(parameter, piece)
            require(math.dist(pos, robot.get_render_pos()) < 1e-10, "position jumped")
            self.receiver._apply(i, robot)
        else:
            require(mode == "old" and self.actual[name] == "hold", "unavailable old path")
            self.original._apply(i, robot)
        self.actual[name] = mode

    def deliver(self, tick, cmd):
        name, mode = cmd["robot"], cmd["command"]
        robot = self.fleet.agvs[NAMES.index(name)]
        s, v = robot.get_s(), robot.stage_pass.speed
        if mode == "hold":
            distance = braking_distance(v, self.dt)
            available = FORK - s
            numbers = dict(s_m=rounded(s), v_m_s=rounded(v), braking_m=rounded(distance),
                           room_m=rounded(available))
            if distance > available + EPS:
                self.event("refuse", cmd, **numbers)
                cmd["response"] = "nack"
                cmd["reply"] = tick + self.ticks(REPLY)
                return
            robot.horizon_s = min(s + distance, FORK)
            self.actual[name] = "hold"
            self.event("accept", cmd, **numbers)
        else:
            self.adopt(name, mode)
            self.event("accept", cmd, s_m=rounded(s), v_m_s=rounded(v))
            cmd["response"] = "ack"
            cmd["reply"] = tick + self.ticks(REPLY)

    def select(self):
        # A confirmed new route is a commitment. Unchanged old routes remain
        # executable. For a held robot the old path is still installed.
        feasible = []
        for values in product(("old", "new"), repeat=len(NAMES)):
            final = dict(zip(NAMES, values))
            if any(self.actual[n] == "new" and final[n] != "new" for n in NAMES):
                continue
            if any(final[n] == "new" and self.actual[n] != "new" and not self.can_change(n)
                   for n in NAMES):
                continue
            windows = {n: {self.actual[n], final[n]} for n in NAMES}
            if first_conflict(self.pairs, windows) is None:
                feasible.append(final)
        require(feasible, "no safe single-batch continuation")
        self.final = max(feasible, key=lambda a: sum(v == "new" for v in a.values()))
        self.selection = {"feasible": feasible, "chosen": self.final,
                          "s_m": {n: rounded(r.get_s()) for n, r in zip(NAMES, self.fleet.agvs)}}
        require(all(self.final[n] == ("old" if n in ("C1","D1") else "new") for n in NAMES),
                "different optimal endpoints")
        return {n: version for n, version in self.final.items() if self.actual[n] != version}

    def install(self):
        from control.NetSupervisor import NetSupervisor
        if self.phase == "proposal":
            receiver = self.receiver
        else:
            # Build the native net for the mixed assignment and retain the live
            # AGV objects and states. No capacity resource exists within it.
            specification = {n: dict(self.geometry[n], final=self.geometry[n][self.final[n]])
                             for n in NAMES}
            endpoint = make_fleet(specification, "final")
            receiver = NetSupervisor(endpoint.mmrs_net, self.fleet.agvs)
            receiver.take_over(self.original, receiver.stages)
        require(self.actual == self.final and self.confirmed == self.final, "unconfirmed final allocation")
        self.event("complete")
        self.fleet.mmrs_net = receiver.mmrs
        self.fleet.net_supervisor = receiver
        receiver.update()

    def update(self):
        tick = self.ticks(self.fleet.sim_time)
        if not self.events:
            self.event("offer")
            self.issue(tick, ROUNDS[0])
        for cmd in self.pending.values():
            if cmd["arrival"] == tick:
                self.deliver(tick, cmd)
            if cmd["command"] == "hold" and cmd["arrival"] <= tick and not cmd["response"]:
                robot = self.fleet.agvs[NAMES.index(cmd["robot"])]
                if robot.stage_pass.speed == 0:
                    require(abs(robot.get_s()-robot.horizon_s) < EPS, "did not reach stop")
                    self.event("stop", cmd)
                    cmd["response"], cmd["reply"] = "ack", tick+self.ticks(REPLY)
        for name, cmd in list(self.pending.items()):
            if cmd["reply"] != tick:
                continue
            response = cmd["response"]
            self.event(response, cmd)
            if response == "nack":
                self.phase = "drain"
            else:
                self.confirmed[name] = cmd["command"]
            del self.pending[name]
            self.record_envelope()
        if self.pending:
            return
        if self.phase == "drain":
            self.phase = "recovery"
            self.round = 1
            commands = self.select()
            self.event("drained", chosen=self.final)
            self.issue(tick, commands)
        elif self.phase == "proposal" and self.round < 3:
            self.round += 1
            self.issue(tick, ROUNDS[self.round - 1])
        else:
            self.install()


def run(geometry, old, target, step, delayed):
    fleet = initial(old, step)
    current = None
    trace = [trace_row(fleet, ["old"]*len(NAMES))]
    for tick in range(round(50/step)):
        if tick == round(OFFER/step):
            edges = offer_graph(geometry, fleet)
            leaves = {n: next(i for i,row in enumerate(ROUNDS,1) if n in row) for n in NAMES}
            adopts = {n: next(i for i,row in enumerate(ROUNDS,1) if row.get(n) == "new") for n in NAMES}
            require(all(leaves[a]<adopts[b] for a,b in edges), "invalid proposed schedule")
            current = Transfer(fleet, geometry, target, step, delayed)
            fleet.net_supervisor = current
        before = [r.get_s() for r in fleet.agvs]
        fleet.step_all(step)
        modes = list(current.actual[n] for n in NAMES) if current else ["old"]*len(NAMES)
        trace.append(trace_row(fleet, modes))
        require(not fleet.collision_count, "body overlap in native simulator")
        for s, r in zip(before, fleet.agvs):
            done = s >= r.coord.total - 1e-12 and r.state.status == "finished"
            wanted = 0 if done else r.stage_pass.mean*step
            require(abs(r.get_s()-s-wanted) < EPS and r.get_s()<=r.horizon_s+EPS, "clipped step")
        if fleet.all_finished():
            require(fleet.mmrs_net.net.marking == fleet.mmrs_net.final_marking, "nonterminal marking")
            break
    else:
        raise RuntimeError("fleet did not finish")
    return dict(dt_s=step, policy="recover" if delayed else "control", offer_s=OFFER,
                events=current.events, envelopes=current.envelopes, selection=current.selection,
                destinations=current.final, finish_s={NAMES[i]:rounded(t) for i,t in fleet.finish_times.items()},
                native_collisions=fleet.collision_count, trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rev = subprocess.check_output(["git","-C",args.checkout,"rev-parse","HEAD"],text=True).strip()
    require(rev == REVISION, "wrong simulator revision")
    subprocess.run(["git","-C",args.checkout,"diff","--quiet","HEAD","--","control","robot_profiles"],check=True)
    sys.path.insert(0, str(args.checkout.resolve()))
    geometry = layout()
    old = make_fleet(geometry, "old")
    new = make_fleet(geometry, "new")
    runs = [run(geometry, old, new, dt, delayed) for dt,delayed in product((.05,.025),(False,True))]
    witnesses = []
    for first, second in [(("X", "old"), ("A0", "new")),
                          (("C0", "old"), ("D0", "new")),
                          (("C1", "old"), ("D1", "new"))]:
        point = geometry[first[0]][first[1]][-1][-1]
        require(point == geometry[second[0]][second[1]][-1][-1], "expected shared endpoint")
        witnesses.append(dict(first=first, second=second, point_m=point))
    for control, recovery in zip(runs[::2], runs[1::2]):
        delivery = next(e["t_s"] for e in control["events"]
                        if e["kind"] == "accept" and e.get("robot") == "C1")
        prefix = round(delivery/control["dt_s"]) + 1
        require(control["trace"][:prefix] == recovery["trace"][:prefix], "unmatched approach")
        require(len(control["trace"]) == len(recovery["trace"]), "different last arrivals")
        unchanged = [name for i, name in enumerate(NAMES)
                     if all(a[1][i] == b[1][i] for a,b in zip(control["trace"], recovery["trace"]))]
        require(unchanged == [n for n in NAMES if recovery["destinations"][n] == "new"],
                "the selected five routes should agree throughout")
    result = dict(revision=rev, names=NAMES, layout=geometry, profile="turtlebot4",
                  body_radius_m=.17, tracking_allowance_m=.05, max_acceleration_m_s2=ACCEL,
                  rounds=ROUNDS, shared_endpoints=witnesses, ack_return_s=REPLY, command_default_s=NORMAL,
                  trace_columns=["t_s","states_in_name_order"],
                  state_columns=["s_m","v_m_s","x_m","y_m","h_m","mode"], runs=runs)
    data = json.dumps(result,allow_nan=False,separators=(",",":")).encode()
    args.output.write_bytes(gzip.compress(data,compresslevel=9,mtime=0))


if __name__ == "__main__":
    main()
