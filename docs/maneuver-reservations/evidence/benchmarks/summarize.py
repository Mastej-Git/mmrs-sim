"""Recompute the paired new-controller comparison from the stock benchmark JSON."""
import argparse
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    data = json.loads(args.file.read_text(), parse_float=Decimal)
    scores = {"DEFAULT": {}, "DYNAMIC": {}}
    for run in data["runs"]:
        mode, name = run["mode"], run["scenario"]
        if name in scores[mode]:
            raise ValueError(f"duplicate {mode} run for {name}")
        scores[mode][name] = run
    baseline, dynamic = scores.values()
    if baseline.keys() != dynamic.keys():
        raise ValueError("the two controllers have different scenario sets")
    paired = [name for name in sorted(baseline)
              if baseline[name]["outcome"] == dynamic[name]["outcome"] == "finished"]
    print(f"{len(paired)} mutually completed / {len(baseline)} configured scenarios")
    for mode, runs in scores.items():
        statuses = Counter((r.get("net_feasibility"), r["outcome"]) for r in runs.values())
        print(mode, dict(statuses))
        for name, run in sorted(runs.items()):
            if run["outcome"] != "finished":
                print(" ", name, run.get("net_reason", run.get("error", run["outcome"])))
    for metric in ("makespan", "flowtime", "wait_time"):
        old = sum(baseline[name][metric] for name in paired)
        new = sum(dynamic[name][metric] for name in paired)
        print(f"{metric}: {old:.2f} -> {new:.2f} ({100 * (new - old) / old:+.2f}%)")
    for mode, runs in scores.items():
        print(mode, "sampled contacts", sum(run["collisions"] for run in runs.values()
                                            if "collisions" in run))
    counters = Counter()
    for name, run in sorted(dynamic.items()):
        counters.update(run.get("bypass_stats") or {})
        if run.get("dynamic_reconfigs"):
            print(name, "commits", run["dynamic_reconfigs"])
    print("candidate counters", dict(sorted(counters.items())))


if __name__ == "__main__":
    main()
