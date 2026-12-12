"""Compare local maneuver reservations with one additional fleet-wide token."""
import argparse
from dataclasses import replace
import gzip
from hashlib import sha256
from pathlib import Path

from cutoff_requests import json_bytes
from dual_bypass import CLOCKS, NAMES, PATHS, SETTINGS, DualSupervisor, run
from experiment import load_dependencies, model_id
from guard_requests import SIMULATOR

# Ordinary grid cells have integer-pair names. This distinct capacity-one
# token is needed only during a maneuver and is released on measured rejoin.
GLOBAL_TOKEN = "fleet-maneuver"
OFFSET_M = 0.010


class GlobalSupervisor(DualSupervisor):
    def __init__(self, kernel, fleet, patches, geometry, order):
        super().__init__(kernel, fleet, patches, geometry, order)
        self.model = replace(self.model, zones=self.model.zones | {GLOBAL_TOKEN})
        lock = kernel.Token.zone(GLOBAL_TOKEN)
        self.moves = {
            robot: replace(move, zones=move.zones | {lock})
            for robot, move in self.moves.items()
        }


def generate(simulator):
    model = Path("paper")
    kernel = load_dependencies(simulator, model, simulator_revision=SIMULATOR)
    data = {"simulator": SIMULATOR, "model": model_id(model), "names": NAMES, "nominal": PATHS,
            "body_radius_m": 0.17, "tracking_allowance_m": 0.05, "global_token": GLOBAL_TOKEN,
            "initial_live_lateral_offset_m": OFFSET_M, "settings": {}, "trajectories": {}, "runs": []}
    for setting in SETTINGS:
        for order in (NAMES, tuple(reversed(NAMES))):
            for dt, h in CLOCKS:
                for policy, supervisor in (("local", DualSupervisor), ("global", GlobalSupervisor)):
                    geom, outcome = run(kernel, setting, order, dt, h, supervisor_factory=supervisor,
                                        lateral_offset=OFFSET_M)
                    if geom != data["settings"].setdefault(setting, geom):
                        raise ValueError("paired arms changed the offered paths or reservation geometry")
                    motion = {key: outcome.pop(key) for key in ("trace", "physical_trace")}
                    identifier = sha256(json_bytes(motion)).hexdigest()
                    data["trajectories"].setdefault(identifier, motion)
                    outcome.update(policy=policy, trajectory_id=identifier)
                    data["runs"].append(outcome)
                    print(setting, "".join(order), dt, policy, outcome["physical_goal_s"], flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(gzip.compress(json_bytes(generate(args.simulator)), compresslevel=8, mtime=0))


if __name__ == "__main__":
    main()
