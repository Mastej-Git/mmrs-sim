"""Compare receipt and grant order when two shuttle stop acknowledgements coincide."""

import argparse
import gzip
import json
from functools import partial
from hashlib import sha256
from pathlib import Path

from dual_bypass import CLOCKS, LATERAL_OFFSET
from experiment import DWELL, SIMULATOR, load_dependencies, model_id
from recurring_requests import LANES, LATER_OFFER, NAMES, Supervisor, run, shuttle_geometry

RETURN_STRAIGHT_M = 2.194
BOUNDARY_LANES = dict(LANES, C=2.405)


class CutoffSupervisor(Supervisor):
    def __init__(self, kernel, fleet, geom, policy, *, dt, offset, receipt_order, focal_policy):
        super().__init__(kernel, fleet, geom, policy)
        self.dt = dt
        self.offset = offset
        self.receipt_order = receipt_order
        self.focal_policy = focal_policy
        self.ready_ticks = {}
        self.focal_tick = None

    def measured_stop(self, n, job, now):
        tick = round(now / self.dt)
        if job not in self.ready_ticks:
            self.ready_ticks[job] = tick
            self.emit("ready", n, job)
        return self.ready_ticks[job]

    def submit_offer(self, n, job, now):
        if job == "A2":
            # Remember the physical acknowledgement. Its receipt has a separate event.
            self.measured_stop(n, job, now)
        else:
            super().submit_offer(n, job, now)

    def ready_to_release(self, n, job, now):
        if not super().ready_to_release(n, job, now):
            return False
        if job == "C1":
            stop_tick = self.measured_stop(n, job, now)
            if round(now / self.dt) < stop_tick + max(0, -self.offset):
                return False
            self.focal_tick = round(now / self.dt)
        return True

    def serve_pending(self, policy):
        now = round(self.fleet.sim_time, 9)
        tick = round(now / self.dt)
        deliver = (
            "A2" in self.ready_ticks
            and "A2" not in self.offers
            and tick == self.ready_ticks["A2"] + max(0, self.offset)
        )
        if deliver and self.receipt_order == "before_choice":
            super().submit_offer("A", "A2", now)
        # All comparisons share the same prefix and revert to newest-first after this tick.
        super().serve_pending(self.focal_policy if tick == self.focal_tick else policy)
        if deliver and self.receipt_order == "after_choice":
            super().submit_offer("A", "A2", now)


def json_bytes(record):
    return json.dumps(record, separators=(",", ":"), allow_nan=False).encode()


def generate(simulator, model):
    kernel = load_dependencies(simulator, model)
    geom = shuttle_geometry(RETURN_STRAIGHT_M, lanes=BOUNDARY_LANES)
    data = {
        "simulator": SIMULATOR,
        "model": model_id(model),
        "names": NAMES,
        "body_radius_m": 0.17,
        "tracking_allowance_m": 0.05,
        "initial_live_lateral_offset_m": LATERAL_OFFSET,
        "initial_stop_dwell_s": DWELL,
        "later_C_offer_delay_s": LATER_OFFER,
        "native_columns": [
            "x_m", "y_m", "heading_rad", "s_m", "v_m_s", "horizon_m", "curve_idx", "curve_t"
        ],
        "physical_columns": ["x_m", "y_m", "heading_rad", "left_m_s", "right_m_s"],
        "geometry": {"boundary": geom},
        "trajectories": {},
        "runs": [],
    }
    for dt, h in CLOCKS:
        for offset in (-1, 0, 1):
            for receipt_order in ("before_choice", "after_choice"):
                for focal_policy in ("fifo", "newest"):
                    factory = partial(
                        CutoffSupervisor, dt=dt, offset=offset,
                        receipt_order=receipt_order, focal_policy=focal_policy,
                    )
                    rec = run(kernel, geom, "newest", dt, h, supervisor_factory=factory)
                    times = {
                        (e["kind"], e["ticket"]): round(e["t_s"] / dt)
                        for e in rec["events"] if e["ticket"]
                    }
                    release = times["release", "C1"]
                    receipt = times["offer", "A2"]
                    if times["ready", "C1"] != times["ready", "A2"] or receipt - release != offset:
                        raise ValueError("the measured stops or acknowledgement ordering missed the cutoff")
                    arrays = {key: rec.pop(key) for key in ("trace", "physical_trace")}
                    identifier = sha256(json_bytes(arrays)).hexdigest()
                    data["trajectories"].setdefault(identifier, arrays)
                    rec.update(
                        trajectory_id=identifier, setting="boundary",
                        focal_policy=focal_policy, receipt_order=receipt_order,
                        offset_ticks=offset, receipt_tick=receipt, release_tick=release,
                    )
                    data["runs"].append(rec)
                    print(dt, offset, receipt_order, focal_policy,
                          [e["ticket"] for e in rec["events"] if e["kind"] == "grant"],
                          rec["physical_goal_s"], flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = generate(args.simulator, args.model)
    args.output.write_bytes(gzip.compress(json_bytes(data), compresslevel=8, mtime=0))


if __name__ == "__main__":
    main()
