"""Vary only the acquisition lookahead in the current dynamic benchmark.

Call from the manuscript root with PYTHONHASHSEED=0. Jobs have separate
processes. The override reaches both initial and candidate net construction.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

REVISION = "31d5c1541735beeec57b5bbb35cafcefd47428ab"
LOOKAHEAD = 0.34


def paired_run(path):
    import benchmark
    from control.MMRSNet import MMRSNet

    factory = MMRSNet.from_agvs

    def earlier(agvs, **options):
        return factory(agvs, acquire_lookahead=LOOKAHEAD, **options)

    def simulate():
        result = benchmark.run_one(str(path), "DYNAMIC", 600, 60, {})
        if result["outcome"] == "error":
            raise RuntimeError(f"{path.name}: {result['error']}")
        return {key: result[key] for key in ("net_feasibility", "outcome", "steps",
                "makespan", "dynamic_reconfigs", "bypass_stats", "collisions")}

    stock = simulate()
    with patch.object(MMRSNet, "from_agvs", staticmethod(earlier)):
        intervention = simulate()
    return {"scenario": path.name, "default": stock, "one_diameter": intervention}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    root = args.checkout.resolve()
    rev = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if rev != REVISION or os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError(f"expected revision {REVISION} and PYTHONHASHSEED=0")
    subprocess.run(["git", "-C", root, "diff", "--quiet", "HEAD", "--", "agvs_desc",
                    "robot_profiles", "control", "utils", "benchmark.py"], check=True)
    sys.path.insert(0, str(root))
    scenarios = sorted((root / "agvs_desc").glob("*.yaml"))
    if len(scenarios) != 28:
        raise ValueError("unexpected set of benchmark scenarios")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(paired_run, scenarios))
    print(json.dumps({"revision": rev, "acquire_lookahead_m": LOOKAHEAD, "runs": rows},
                     indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
