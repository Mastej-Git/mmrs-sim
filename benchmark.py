import argparse
import contextlib
import glob
import io
import json
import os
import subprocess
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import yaml

from control.StageTransitionControl import ControlMethod, StageTransitionControl
from utils.YamlAGVLoader import YamlAGVLoader

ROOT = os.path.dirname(os.path.abspath(__file__))
SCENARIOS = os.path.join(ROOT, "scenarios")
DT = 0.05
HASH_SEED = "0"
PROGRESS_EPS = 1e-6
MAKESPAN_TOLERANCE = 0.01
# Speed below which a robot counts as standing
REST_SPEED = 1e-3
MODE_ALIASES = {"ONLY_ONLINE": "DYNAMIC"}


def build_supervisor(scenario_path: str, mode: ControlMethod, **options) -> StageTransitionControl:
    """options set supervisor attributes before the layout is prepared, e.g. gradual_release=False."""
    sup = StageTransitionControl()
    sup.set_control_method(mode)
    for name, value in options.items():
        setattr(sup, name, value)
    sup.load_agvs(YamlAGVLoader().load_agvs_yaml(scenario_path))
    sup.trigger_path_creation()
    sup.prepare_simulation()
    return sup


def _has_double_held_resource(sup: StageTransitionControl) -> bool:
    seen = set()
    for agv in sup.agvs:
        for res_id in agv.state.PH:
            if res_id in seen:
                return True
            seen.add(res_id)
    return False


def _parking_resources(agv) -> set:
    """Resources of the conflict sectors that contain the robot's final position."""
    last = len(agv.path) - 1
    return {
        res_id
        for sector in agv.path_sectors.get(last, [])
        if not sector.is_private and sector.t_u[0] >= 1.0 - 1e-9
        for res_id in sector.resource_ids
    }


def _simulate(sup: StageTransitionControl, mode: ControlMethod, max_time: float, stall_time: float) -> dict:
    max_steps = int(round(max_time / DT))
    stall_steps = int(round(stall_time / DT))
    check_exclusion = mode != ControlMethod.NO_COLLISION
    agv_by_id = {agv.id: agv for agv in sup.agvs}
    collision_events = []

    best_pos = {agv.id: 0.0 for agv in sup.agvs}
    finish_step = {}
    wait_steps = 0
    double_held_steps = 0
    horizon_overshoot = 0.0
    last_progress = 0
    outcome = "timeout"
    step = 0
    radii = np.array([agv.radius for agv in sup.agvs])
    contact = radii[:, None] + radii[None, :]
    pairs = np.triu(np.ones((len(radii), len(radii)), dtype=bool), 1)
    clearance = np.inf
    squared_error, samples = 0.0, 0
    moved = {agv.id: False for agv in sup.agvs}
    resting = {agv.id: False for agv in sup.agvs}
    restarts = 0
    step_time = 0.0

    while step < max_steps:
        colliding_before = set(sup._colliding_pairs)
        started = time.perf_counter()
        sup.step_all(DT)
        step_time += time.perf_counter() - started
        step += 1

        if len(radii) > 1:
            positions = np.array([agv.get_render_pos() for agv in sup.agvs])
            running = np.array([agv.state.status != "finished" for agv in sup.agvs])
            gaps = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1) - contact
            watched = pairs & (running[:, None] | running[None, :])
            if watched.any():
                clearance = min(clearance, float(gaps[watched].min()))

        for a, b in sorted(sup._colliding_pairs - colliding_before):
            agv_a, agv_b = agv_by_id[a], agv_by_id[b]
            collision_events.append({
                "time": round(step * DT, 2),
                "pair": f"{a}-{b}",
                "status": [agv_a.state.status, agv_b.state.status],
            })

        for agv in sup.agvs:
            if agv.state.status == "finished":
                if agv.id not in finish_step:
                    finish_step[agv.id] = step
                    last_progress = step
                continue
            squared_error += agv.state.true_path_error ** 2
            samples += 1
            at_rest = abs(agv.plant.v) <= REST_SPEED
            restarts += moved[agv.id] and resting[agv.id] and not at_rest
            moved[agv.id] |= not at_rest
            resting[agv.id] = at_rest
            if agv.state.status == "iddling":
                wait_steps += 1
            horizon_overshoot = max(horizon_overshoot, agv.get_s() - agv.horizon_s)
            pos = agv.state.current_curve_idx + agv.state.current_t
            if pos > best_pos[agv.id] + PROGRESS_EPS:
                best_pos[agv.id] = pos
                last_progress = step

        if check_exclusion and _has_double_held_resource(sup):
            double_held_steps += 1

        if sup.all_finished():
            outcome = "finished"
            break
        if step - last_progress >= stall_steps:
            outcome = "stalled"
            break

    finish_times = {str(agv_id): round(s * DT, 2) for agv_id, s in sorted(finish_step.items())}
    finished = outcome == "finished"
    leaked_by, parked_by = {}, {}
    for agv in sup.agvs:
        if agv.state.status != "finished" or not agv.state.PH:
            continue
        parking = _parking_resources(agv)
        leaked = sorted(r for r in agv.state.PH if r not in parking)
        parked = sorted(r for r in agv.state.PH if r in parking)
        if leaked:
            leaked_by[str(agv.id)] = leaked
        if parked:
            parked_by[str(agv.id)] = parked

    return {
        "outcome": outcome,
        "steps": step,
        "makespan": round(step * DT, 2) if finished else None,
        "flowtime": round(sum(finish_times.values()), 2) if finished else None,
        "finished_robots": len(finish_step),
        "robots": len(sup.agvs),
        "wait_time": round(wait_steps * DT, 2),
        "collisions": sup.collision_count,
        "collisions_with_parked": sum("finished" in e["status"] for e in collision_events),
        "collision_events": collision_events,
        "dynamic_reconfigs": sup.dynamic_reconfig_count,
        "safety_denials": sup.net_supervisor.safety_denials if getattr(sup, "net_supervisor", None) else None,
        "bypass_stats": dict(sup.bypass.stats) if mode == ControlMethod.DYNAMIC and hasattr(sup, "bypass") else None,
        "leaked_resources": sum(len(v) for v in leaked_by.values()) if check_exclusion else None,
        "leaked_by": leaked_by if check_exclusion else {},
        "parked_resources": sum(len(v) for v in parked_by.values()) if check_exclusion else None,
        "parked_by": parked_by if check_exclusion else {},
        "double_held_steps": double_held_steps if check_exclusion else None,
        "horizon_overshoot": horizon_overshoot if check_exclusion else None,
        "max_reference_error": max(agv.state.max_reference_error for agv in sup.agvs),
        "max_path_error": max(agv.state.max_path_error for agv in sup.agvs),
        "rms_path_error": float(np.sqrt(squared_error / samples)) if samples else 0.0,
        "min_clearance": clearance if np.isfinite(clearance) else None,
        "restarts": restarts,
        "tube_exits": sup.tube_monitor.exits,
        "step_time_us": round(step_time / max(step * len(radii), 1) * 1e6, 1),
        "finish_times": finish_times,
        "unfinished": [
            {
                "id": agv.id,
                "curve": agv.state.current_curve_idx,
                "t": round(agv.state.current_t, 4),
                "status": agv.state.status,
                "held": sorted(agv.state.PH) if check_exclusion else [],
                "requested": sorted(agv.state.R) if check_exclusion else [],
            }
            for agv in sup.agvs
            if agv.state.status != "finished"
        ],
    }


def scenario_name(path: str) -> str:
    """Path of a scenario relative to scenarios/, or to the repository when outside it."""
    path = os.path.abspath(path)
    for root in (SCENARIOS, ROOT):
        if path.startswith(root + os.sep):
            return os.path.relpath(path, root)
    return os.path.basename(path)


def unmet_expectations(result: dict, expect: dict) -> list[str]:
    """Expectations of the scenario for every method and for the one of the run that the run misses;
    an expectation is a value or a range [low, high], None leaving a side open."""
    unmet = []
    for key, wanted in {**expect.get("all", {}), **expect.get(result["mode"], {})}.items():
        value = result.get(key)
        if isinstance(wanted, list):
            low, high = wanted
            met = value is not None and (low is None or value >= low) and (high is None or value <= high)
            wanted = f"in [{_fmt(low)}, {_fmt(high)}]"
        else:
            met = value == wanted
        if not met:
            unmet.append(f"{key} {_fmt(value)}, expected {wanted}")
    return unmet


def run_one(scenario_path: str, mode_name: str, max_time: float, stall_time: float, options: dict) -> dict:
    result = {"scenario": scenario_name(scenario_path), "mode": mode_name}
    wall_start = time.perf_counter()
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore", RuntimeWarning)
            mode = ControlMethod[mode_name]
            sup = build_supervisor(scenario_path, mode, **options)
            # Missing in code older than the MMRS net, e.g. when rebuilding the baseline
            feasibility = getattr(sup, "feasibility", None)
            if feasibility is not None:
                result.update(net_feasibility=feasibility.verdict, net_reason=feasibility.reason)
            result.update(_simulate(sup, mode, max_time, stall_time))
    except Exception as e:
        result.update(outcome="error", error=f"{type(e).__name__}: {e}")
    result["wall_time"] = round(time.perf_counter() - wall_start, 2)
    return result


def load_meta(scenario_path: str) -> dict:
    with open(scenario_path) as f:
        return yaml.safe_load(f).get("meta") or {}


def add_ratios(runs: list[dict]) -> None:
    """Makespan and flowtime of the finished runs relative to those of the robots driving alone, which
    are the finish times without coordination (NO_COLLISION)."""
    alone = {r["scenario"]: r["finish_times"] for r in runs
             if r["mode"] == "NO_COLLISION" and r["outcome"] == "finished"}
    for r in runs:
        times = alone.get(r["scenario"])
        known = bool(times) and r.get("makespan") is not None
        r["makespan_ratio"] = round(r["makespan"] / max(times.values()), 4) if known else None
        r["flowtime_ratio"] = round(r["flowtime"] / sum(times.values()), 4) if known else None


def _git_info() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.rstrip()
    return {
        "commit": git("rev-parse", "--short", "HEAD"),
        "describe": git("describe", "--tags", "--always"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "modified": git("status", "--porcelain", "--untracked-files=no").splitlines(),
    }


def _fmt(value, spec="") -> str:
    if value is None:
        return "-"
    return format(value, spec)


def print_table(runs: list[dict], mode_order: list[str]) -> None:
    header = (f"{'scenario':36} {'mode':16} {'outcome':9} {'done':>6} {'makespan':>9} {'flowtime':>9} "
              f"{'wait':>8} {'coll':>5} {'c-pk':>5} {'byp':>4} {'leak':>5} {'park':>5} {'dbl':>5} {'net':>10}")
    print(header)
    print("-" * len(header))
    for r in sorted(runs, key=lambda r: (r["scenario"], mode_order.index(r["mode"]))):
        if r["outcome"] == "error":
            print(f"{r['scenario']:36} {r['mode']:16} error     {r['error']}")
            continue
        print(f"{r['scenario']:36} {r['mode']:16} {r['outcome']:9} "
              f"{r['finished_robots']:>2}/{r['robots']:<3} "
              f"{_fmt(r['makespan'], '.2f'):>9} {_fmt(r['flowtime'], '.2f'):>9} {r['wait_time']:>8.2f} "
              f"{r['collisions']:>5} {r['collisions_with_parked']:>5} {r['dynamic_reconfigs']:>4} "
              f"{_fmt(r['leaked_resources']):>5} {_fmt(r.get('parked_resources')):>5} "
              f"{_fmt(r['double_held_steps']):>5} {_fmt(r.get('net_feasibility')):>10}")


def print_summary(runs: list[dict], mode_order: list[str]) -> None:
    print()
    print(f"{'mode':16} {'finished':>9} {'stalled':>8} {'timeout':>8} {'error':>6} "
          f"{'collisions':>11} {'runs w/ leak':>13} {'runs w/ dbl':>12} {'unmet':>6}")
    for mode in mode_order:
        rs = [r for r in runs if r["mode"] == mode]
        if not rs:
            continue
        outcomes = Counter(r["outcome"] for r in rs)
        ok = [r for r in rs if r["outcome"] != "error"]
        print(f"{mode:16} {outcomes['finished']:>5}/{len(rs):<3} {outcomes['stalled']:>8} "
              f"{outcomes['timeout']:>8} {outcomes['error']:>6} {sum(r['collisions'] for r in ok):>11} "
              f"{sum(bool(r['leaked_resources']) for r in ok):>13} "
              f"{sum(bool(r['double_held_steps']) for r in ok):>12} "
              f"{sum(bool(r.get('unmet')) for r in rs):>6}")
    print()
    print(f"{'mode':16} {'max distance from reference':>28} {'from path':>10} {'past horizon':>13}")
    for mode in mode_order:
        ok = [r for r in runs if r["mode"] == mode and r["outcome"] != "error"]
        if not ok:
            continue
        overshoot = [r["horizon_overshoot"] for r in ok if r.get("horizon_overshoot") is not None]
        print(f"{mode:16} {max(r.get('max_reference_error', 0.0) for r in ok):>28.2e} "
              f"{max(r.get('max_path_error', 0.0) for r in ok):>10.4f} "
              f"{_fmt(max(overshoot) if overshoot else None, '.2e'):>13}")
    print_families(runs, mode_order)
    unmet = [r for r in runs if r.get("unmet")]
    if unmet:
        print("\nUnmet expectations:")
        for r in sorted(unmet, key=lambda r: (r["scenario"], mode_order.index(r["mode"]))):
            print(f"  {r['scenario']:36} {r['mode']:16} " + "; ".join(r["unmet"]))


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def print_families(runs: list[dict], mode_order: list[str]) -> None:
    """Per family and method: makespan and flowtime relative to driving alone (means), waiting,
    restarts and tube exits (sums), the smallest clearance between robots, the largest RMS distance from the path and
    the mean computing time of a robot step."""
    families = sorted({r.get("family", "-") for r in runs})
    print()
    print(f"{'family':10} {'mode':16} {'finished':>9} {'unmet':>6} {'makespan x':>11} {'flowtime x':>11} "
          f"{'wait':>8} {'restarts':>9} {'exits':>6} {'clearance':>10} {'rms error':>10} {'us/step':>8}")
    for family in families:
        for mode in mode_order:
            rs = [r for r in runs if r["mode"] == mode and r.get("family", "-") == family]
            ok = [r for r in rs if r["outcome"] != "error"]
            if not rs:
                continue
            clearance = [r["min_clearance"] for r in ok if r.get("min_clearance") is not None]
            print(f"{family:10} {mode:16} {sum(r['outcome'] == 'finished' for r in rs):>5}/{len(rs):<3} "
                  f"{sum(bool(r.get('unmet')) for r in rs):>6} "
                  f"{_fmt(_mean(r.get('makespan_ratio') for r in ok), '.3f'):>11} "
                  f"{_fmt(_mean(r.get('flowtime_ratio') for r in ok), '.3f'):>11} "
                  f"{sum(r['wait_time'] for r in ok):>8.1f} {sum(r.get('restarts', 0) for r in ok):>9} "
                  f"{sum(r.get('tube_exits', 0) for r in ok):>6} "
                  f"{_fmt(min(clearance) if clearance else None, '.3f'):>10} "
                  f"{_fmt(max((r.get('rms_path_error', 0.0) for r in ok), default=None), '.4f'):>10} "
                  f"{_fmt(_mean(r.get('step_time_us') for r in ok), '.0f'):>8}")


def _verdict(old: dict, new: dict) -> tuple[list[str], int, int]:
    changes, better, worse = [], 0, 0

    def note(label, a, b, lower_is_better=True):
        nonlocal better, worse
        if a == b:
            return
        changes.append(f"{label} {_fmt(a)} -> {_fmt(b)}")
        if a is None or b is None:
            return
        if (b < a) == lower_is_better:
            better += 1
        else:
            worse += 1

    if old["outcome"] != new["outcome"]:
        changes.append(f"outcome {old['outcome']} -> {new['outcome']}")
        if new["outcome"] == "finished":
            better += 1
        elif old["outcome"] == "finished":
            worse += 1
    if old["outcome"] == "error" or new["outcome"] == "error":
        return changes, better, worse

    note("collisions", old["collisions"], new["collisions"])
    note("leaked", old["leaked_resources"], new["leaked_resources"])
    note("double_held", old["double_held_steps"], new["double_held_steps"])
    a, b = old.get("min_clearance"), new.get("min_clearance")
    if a is not None and b is not None and abs(a - b) > 1e-3:
        note("clearance", round(a, 3), round(b, 3), lower_is_better=False)
    if old["makespan"] is not None and new["makespan"] is not None:
        rel = (new["makespan"] - old["makespan"]) / old["makespan"]
        if abs(rel) > MAKESPAN_TOLERANCE:
            changes.append(f"makespan {old['makespan']:.2f} -> {new['makespan']:.2f} ({rel:+.1%})")
            better, worse = (better + 1, worse) if rel < 0 else (better, worse + 1)
    if old["wait_time"] != new["wait_time"]:
        changes.append(f"wait {old['wait_time']:.2f} -> {new['wait_time']:.2f}")
    if old["dynamic_reconfigs"] != new["dynamic_reconfigs"]:
        changes.append(f"bypasses {old['dynamic_reconfigs']} -> {new['dynamic_reconfigs']}")
    return changes, better, worse


def print_comparison(old_data: dict, new_runs: list[dict]) -> None:
    old_runs = {(r["scenario"], MODE_ALIASES.get(r["mode"], r["mode"])): r for r in old_data["runs"]}
    new_by_key = {(r["scenario"], r["mode"]): r for r in new_runs}
    meta = old_data.get("meta", {})
    print()
    print(f"Comparison with {meta.get('describe', meta.get('commit', '?'))}"
          f"{' (with local changes)' if meta.get('modified') else ''} from {meta.get('created', '?')}:")

    tally = {"better": 0, "worse": 0, "mixed": 0, "changed": 0, "same": 0}
    for key in sorted(set(old_runs) & set(new_by_key)):
        changes, better, worse = _verdict(old_runs[key], new_by_key[key])
        if not changes:
            tally["same"] += 1
            continue
        label = ("mixed" if better and worse else "better" if better
                 else "worse" if worse else "changed")
        tally[label] += 1
        print(f"  [{label:7}] {key[0]:36} {key[1]:16} " + "; ".join(changes))

    only_old = sorted(set(old_runs) - set(new_by_key))
    only_new = sorted(set(new_by_key) - set(old_runs))
    print("  " + ", ".join(f"{k}: {v}" for k, v in tally.items())
          + f", only in old: {len(only_old)}, only in new: {len(only_new)}")


def main() -> None:
    mode_names = [m.name for m in ControlMethod]
    parser = argparse.ArgumentParser(
        description="Run every scenario under every control method without the GUI and report the outcome.")
    parser.add_argument("scenarios", nargs="*", help="scenario YAML files (default: scenarios/*/*.yaml)")
    parser.add_argument("--modes", nargs="+", choices=mode_names, default=mode_names)
    parser.add_argument("--max-time", type=float, default=600.0,
                        help="simulated seconds after which a run is cut off (default: 600)")
    parser.add_argument("--stall-time", type=float, default=60.0,
                        help="simulated seconds without any robot progressing before a run counts as stalled "
                             "(default: 60)")
    parser.add_argument("--block-release", action="store_true",
                        help="keep the resources of a merged block until its exit instead of releasing them gradually")
    parser.add_argument("--block-acquisition", action="store_true",
                        help="enter whole merged blocks instead of groups of touching original sectors")
    parser.add_argument("--no-convoy", action="store_true",
                        help="enter the clusters robots drive the same way whole instead of cell by cell")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--out", default=os.path.join(ROOT, "benchmark_results", "latest.json"))
    parser.add_argument("--compare", metavar="JSON", help="earlier results file to compare against")
    args = parser.parse_args()

    scenarios = args.scenarios or sorted(glob.glob(os.path.join(SCENARIOS, "*", "*.yaml")))
    tasks = [(s, m) for s in scenarios for m in args.modes]
    tasks.sort(key=lambda task: os.path.getsize(task[0]), reverse=True)

    options = {"gradual_release": not args.block_release, "group_acquisition": not args.block_acquisition,
               "convoy": not args.no_convoy}
    git_info = _git_info()
    runs = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, s, m, args.max_time, args.stall_time, options) for s, m in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            runs.append(r)
            print(f"[{i:3}/{len(tasks)}] {r['scenario']:36} {r['mode']:16} {r['outcome']:9} "
                  f"({r['wall_time']:.1f} s)", file=sys.stderr)

    meta = {
        **git_info,
        "created": datetime.now().isoformat(timespec="seconds"),
        "dt": DT,
        "max_time": args.max_time,
        "stall_time": args.stall_time,
        **options,
        "hash_seed": os.environ.get("PYTHONHASHSEED"),
        "wall_time": round(time.perf_counter() - started, 1),
    }
    runs.sort(key=lambda r: (r["scenario"], mode_names.index(r["mode"])))
    add_ratios(runs)
    metas = {scenario_name(s): load_meta(s) for s in scenarios}
    for r in runs:
        r["family"] = metas[r["scenario"]].get("family", "-")
        r["unmet"] = unmet_expectations(r, metas[r["scenario"]].get("expect", {}))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "runs": runs}, f, indent=1)

    print_table(runs, mode_names)
    print_summary(runs, mode_names)
    if args.compare:
        with open(args.compare) as f:
            print_comparison(json.load(f), runs)
    print(f"\nResults saved to {args.out} ({meta['wall_time']} s)")
    if any(r["unmet"] for r in runs):
        sys.exit(1)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": HASH_SEED})
    main()
