"""Run a returning bypass with free cells and a geometrically guarded reconnect stage."""
import argparse
import gzip
from functools import partial
from hashlib import sha256
from pathlib import Path

from cutoff_requests import json_bytes
from dual_bypass import CLOCKS, LATERAL_OFFSET
from experiment import load_dependencies, model_id, token_id
from recurring_requests import NAMES, Supervisor, run, shuttle_geometry

SIMULATOR = "3a345497fcec3e435fb3a0a84a4f02225c8d2054"
ARRIVALS = {"A1": 0.0, "C1": 30.0, "B1": 52.0, "A2": 0.0}
LANES = {"A": 0.0, "B": 1.8, "C": -2.5}


def geometry(setting):
    # Reflect the entire C spline across its unmodified nominal centreline.
    peak = -0.9 if setting == "guarded" else 2 * LANES["C"] + 0.9
    c = [(0.0, -2.5), (1.05, -2.5), (1.75, peak), (2.4, peak),
         (3.05, peak), (3.75, -2.5), (4.8, -2.5)]
    geom = shuttle_geometry(0.15, lanes=LANES, returns=("A",), outbound_controls={"C": c})
    patches = geom["patches"]
    cells = {key: set(map(tuple, patch["zone_cells"])) for key, patch in patches.items()}
    if cells["C1"] & (cells["A2"] | cells["B1"]):
        raise ValueError("holder shares floor cells with a pending bypass")
    if patches["C1"]["foreign_guard_stages"] != (["A6"] if setting == "guarded" else []):
        raise ValueError("unexpected nominal guard cover")
    geom["grid_index_ranges"] = [[-5, 18], [-10, 10]]
    return geom


class GuardSupervisor(Supervisor):
    def __init__(self, kernel, fleet, geom, policy, *, dispatch):
        super().__init__(kernel, fleet, geom, policy)
        self.dispatch = dispatch
        self.first_eligible = {}
        self.last_scan = None

    def submit_offer(self, n, job, now):
        if now >= ARRIVALS[job]:
            super().submit_offer(n, job, now)

    def serve_pending(self, policy):
        now = round(self.fleet.sim_time, 9)
        candidates, unavailable = {}, {}
        for job in self.pending:
            move = self.moves[job]
            try:
                candidates[job] = self.k.start_maneuver(self.model, self.state, move)
                self.first_eligible.setdefault(job, now)
            except self.k.AdmissionError as exc:
                if str(exc) not in {"occupied_token", "unsafe_allocation"}:
                    raise
                occupied = {token_id(t): self.state.owner[t] for t in sorted(move.cover)
                            if self.state.owner.get(t) not in (move.robot, None)}
                unavailable[job] = {"reason": str(exc), "occupied": occupied}
        # In release-batched mode these two tickets are considered at C's
        # reconnection. Eligibility is evaluated even while dispatch waits.
        gate = self.dispatch == "release_batch" and self.active.get("C") == "C1"
        clocks = self.offers if policy == "receipt" else self.first_eligible
        ordered = sorted(candidates, key=lambda j: (clocks[j], self.offers[j], j))
        allowed = [j for j in ordered if not (gate and j in {"A2", "B1"})]
        snapshot = (dict(self.pending), ordered, unavailable, gate)
        if self.pending and snapshot != self.last_scan:
            self.emit("scan", eligible=ordered, unavailable=unavailable,
                      first_eligible={j: self.first_eligible[j] for j in self.pending if j in self.first_eligible},
                      batch_closed=gate)
        self.last_scan = snapshot
        if allowed:
            job = allowed[0]
            self.emit("choice", self.moves[job].robot, job, eligible=ordered)
            self.start(job, candidates[job])


def generate(simulator, model):
    kernel = load_dependencies(simulator, model, simulator_revision=SIMULATOR)
    data = {"simulator": SIMULATOR, "model": model_id(model), "names": NAMES, "body_radius_m": 0.17,
            "tracking_allowance_m": 0.05, "initial_live_lateral_offset_m": LATERAL_OFFSET,
            "offer_not_before_s": ARRIVALS, "geometry": {}, "trajectories": {}, "runs": []}
    for setting in ("guarded", "clear"):
        geom = geometry(setting)
        data["geometry"][setting] = geom
        for dt, h in CLOCKS:
            for dispatch in ("immediate", "release_batch"):
                for policy in ("receipt", "first_eligible"):
                    rec = run(kernel, geom, policy, dt, h,
                              supervisor_factory=partial(GuardSupervisor, dispatch=dispatch))
                    motion = {key: rec.pop(key) for key in ("trace", "physical_trace")}
                    identifier = sha256(json_bytes(motion)).hexdigest()
                    data["trajectories"].setdefault(identifier, motion)
                    rec.update(trajectory_id=identifier, setting=setting, dispatch=dispatch)
                    data["runs"].append(rec)
                    print(setting, dt, dispatch, policy, [(e["ticket"], e["t_s"]) for e in rec["events"]
                          if e["kind"] == "grant"], rec["physical_goal_s"], flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(gzip.compress(json_bytes(generate(args.simulator, args.model)),
                                          compresslevel=8, mtime=0))


if __name__ == "__main__":
    main()
