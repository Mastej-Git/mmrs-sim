"""Compare wheel-driven centres at the same physical time under the two control laws."""

import argparse
import gzip
import json
import math
from pathlib import Path

from revised_aisles_verify import VEHICLE, wheel_step

HERE = Path(__file__).parent


def centres(left, right, h):
    """Report maximum sampled distance and an upper bound between samples."""
    if left["initial"] != right["initial"]:
        raise ValueError("the two wheel plants start in different states")
    states = [left["initial"], right["initial"]]
    peaks = [0.0, 0.0]
    common = min(len(run["trace"]) for run in (left, right))
    if not common:
        raise ValueError("no aligned wheel intervals")
    for j in range(common):
        advances = []
        accelerations = []
        for run, fleet in zip((left, right), states):
            row = run["trace"][j]
            wheels = row["wheels"] if isinstance(row, dict) else [robot[:2] for robot in row]
            new, bounds = [], []
            for old, pair in zip(fleet, wheels, strict=True):
                pose, speed = wheel_step(old, pair, h)
                new.append(pose)
                yaw = (pair[1] - pair[0]) / VEHICLE["track"]
                bounds.append(speed * abs(yaw))
            advances.append(new)
            accelerations.append(bounds)
        for i in range(len(states[0])):
            before = math.dist(states[0][i][:2], states[1][i][:2])
            after = math.dist(advances[0][i][:2], advances[1][i][:2])
            peaks[0] = max(peaks[0], after)
            # On a constant-wheel interval the position acceleration is |v ω|.
            # A twice differentiable vector curve differs from its linear
            # interpolant by at most sup|a| h²/8. Apply this to the difference.
            allowance = (accelerations[0][i] + accelerations[1][i]) * h*h / 8
            peaks[1] = max(peaks[1], max(before, after) + allowance)
        states = advances
    return dict(common_wheel_intervals=common,
                extra_wheel_intervals=[len(run["trace"]) - common for run in (left, right)],
                sampled_peak_mm=round(peaks[0] * 1000, 6),
                interval_upper_mm=math.ceil((peaks[1] + 1e-8) * 1e6) / 1000)


def matched(rows, braking=False):
    pending, done = {}, set()
    for row in rows:
        law = row["law"] if braking else row["feedback"]
        if braking:
            key = ("stop_guard", row["yaw_rad_s"], row["offset_m"], row["dt_s"], row["h_s"])
        else:
            key = (row["setting"], VEHICLE["yaw"], row["initial_offset_m"], row["dt"], row["h"])
        if key in done or law in pending.setdefault(key, {}):
            raise ValueError(f"duplicate recording for {key} with {law}")
        pair = pending[key]
        pair[law] = row
        if len(pair) == 2:
            k, s = pair["kanayama"], pair["samson"]
            for field in ("offer_s", "initial_ref", "initial_reference", "references"):
                if k.get(field) != s.get(field):
                    raise ValueError(f"mismatched {field} in {key}")
            yield dict(fixture=key[0], yaw_limit_rad_s=key[1], offset_mm=round(1000*key[2]),
                       supervisor_ms=round(1000*key[3]), wheel_ms=round(1000*key[4]),
                       **centres(k, s, key[4]))
            done.add(key)
            del pending[key]
    if pending:
        raise ValueError(f"incomplete controller pairs {list(pending)}")


def compare(cases, braking):
    with gzip.open(cases, "rt") as source:
        header = json.loads(next(source))
        mission_pairs = list(matched(map(json.loads, source)))
    with gzip.open(braking, "rt") as source:
        brake_data = json.load(source)
    if header["simulator"] != brake_data["simulator"]:
        raise ValueError("the runs use different simulator revisions")
    return dict(simulator=header["simulator"], mission_pairs=mission_pairs,
                brake_guard_pairs=list(matched(brake_data["runs"], braking=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=HERE / "feedback_cases.jsonl.gz")
    parser.add_argument("--braking", type=Path, default=HERE / "feedback_braking.json.gz")
    args = parser.parse_args()
    print(json.dumps(compare(args.cases, args.braking), indent=2))
