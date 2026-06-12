#!/usr/bin/env python3
"""
Generate random MMRS scenario YAML files.

The hard guarantee enforced here: after the paths are constructed and collision
sectors are detected (using the same code the simulator uses), no robot's start
position (t=0 on its first curve) or end position (t=1 on its last curve) falls
inside a detected collision sector.

Run from the mmrs-sim root:
    python generate_scenario.py agvs_desc/random_3agvs.yaml --robots 3 --seed 42
    python generate_scenario.py agvs_desc/batch --robots 5 --count 20 --seed 0
"""
import argparse
import math
import random
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless — no display needed
import numpy as np
import yaml

from control.AGV import AGV
from control.PathCreationAlgorithm import PathCreationAlgorithm
from control.CollisionSectorAlgorithm import CollisionSectorAlgorithm


# ── colour palette (cycles for > 10 robots) ──────────────────────────────────
_COLOURS = [
    ("#12700EFF", "#17D220"),
    ("#330DCEFF", "#2F75CB"),
    ("#E36F10",   "#CF8040"),
    ("#28a745",   "#71c687"),
    ("#dc3545",   "#e57373"),
    ("#6f42c1",   "#9a7fd4"),
    ("#17a2b8",   "#5bc0de"),
    ("#ffc107",   "#ffda6a"),
    ("#e83e8c",   "#f48fb1"),
    ("#20c997",   "#6eddb3"),
]


# ── geometry helpers ──────────────────────────────────────────────────────────

def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _normalise(vx, vy):
    n = math.hypot(vx, vy)
    return (vx / n, vy / n) if n > 1e-9 else (1.0, 0.0)


def _sample_point(lo, hi, rng):
    return (round(rng.uniform(lo, hi), 2), round(rng.uniform(lo, hi), 2))


def _sample_waypoints(start, end, n_intermediate, lo, hi, rng):
    """
    Build the full marked_states list: [start, *intermediate, end].
    Intermediate points are jittered perpendicularly off the straight chord
    so the resulting path is varied but still roughly A-to-B.
    """
    waypoints = [list(start)]
    length = _dist(start, end)
    dx, dy = end[0] - start[0], end[1] - start[1]
    n = math.hypot(dx, dy)
    perp = (-dy / n, dx / n) if n > 1e-9 else (0.0, 1.0)

    for i in range(1, n_intermediate + 1):
        alpha = i / (n_intermediate + 1)
        mx = (1 - alpha) * start[0] + alpha * end[0]
        my = (1 - alpha) * start[1] + alpha * end[1]
        jitter = rng.uniform(-length * 0.3, length * 0.3)
        wx = max(lo, min(hi, round(mx + jitter * perp[0], 2)))
        wy = max(lo, min(hi, round(my + jitter * perp[1], 2)))
        waypoints.append([wx, wy])

    waypoints.append(list(end))
    return waypoints


# ── simulation-accurate validation ───────────────────────────────────────────

def _build_agvs(configs, path_creator):
    agvs = []
    for cfg in configs:
        agv = AGV(
            agv_id=cfg["_id_int"],
            marked_states=[tuple(p) for p in cfg["marked_states"]],
            orientation=tuple(cfg["orientation"]),
            radius=cfg["radius"],
            max_v=cfg["max_v"],
            max_a=cfg["max_a"],
            color=cfg["color"],
            path_color=cfg["path_color"],
        )
        # PathCreationAlgorithm mutates its input list — always pass a copy
        ms_copy = [tuple(p) for p in cfg["marked_states"]]
        agv.path = path_creator.create_path(ms_copy, tuple(cfg["orientation"]), cfg["radius"])
        agv.init_path_lengths()
        agvs.append(agv)
    return agvs


def _detect_sectors(agvs, col_det_alg):
    for agv in agvs:
        agv.path_sectors = {}

    for agv1, agv2 in combinations(agvs, 2):
        for i, verts1 in enumerate(agv1.path):
            for j, verts2 in enumerate(agv2.path):
                s1_list, s2_list = col_det_alg.process_curve_pair_multi(
                    agv1.id, i, verts1,
                    agv2.id, j, verts2,
                    agv1.radius, agv2.radius,
                )
                for s in s1_list:
                    agv1.add_sector_to_curve(i, s)
                for s in s2_list:
                    agv2.add_sector_to_curve(j, s)

    # merge adjacent sectors as the simulation does after detection
    for agv in agvs:
        for curve_idx in list(agv.path_sectors.keys()):
            agv.path_sectors[curve_idx] = col_det_alg.merge_sectors(
                agv.path_sectors[curve_idx]
            )


def _endpoint_in_sector(agv, eps=0.02):
    """
    Return True if any collision sector touches the very start (t < eps on
    curve 0) or the very end (t > 1-eps on the last curve).
    """
    last_idx = len(agv.path) - 1

    for sector in agv.path_sectors.get(0, []):
        if not sector.is_private and sector.t_l[0] < eps:
            return True

    for sector in agv.path_sectors.get(last_idx, []):
        if not sector.is_private and sector.t_u[0] > 1.0 - eps:
            return True

    return False


def _candidate_valid(configs, path_creator, col_det_alg):
    """
    Build paths and run collision detection; return True only when no robot
    has its start or end position inside a collision sector.
    """
    agvs = _build_agvs(configs, path_creator)
    _detect_sectors(agvs, col_det_alg)
    return not any(_endpoint_in_sector(agv) for agv in agvs)


# ── main generator ────────────────────────────────────────────────────────────

def generate_scenario(
    num_robots: int,
    workspace_size: float,
    radius: float,
    max_v: float,
    max_a: float,
    n_intermediate: int,
    seed: int | None,
    max_attempts: int = 50_000,
    endpoint_sep_factor: float = 3.0,
):
    rng = random.Random(seed)
    path_creator = PathCreationAlgorithm()
    col_det_alg = CollisionSectorAlgorithm()

    margin = max(radius * 4, 2.0)
    lo, hi = margin, workspace_size - margin
    if lo >= hi:
        raise ValueError(
            f"workspace_size={workspace_size} is too small for radius={radius}. "
            f"Need workspace_size > {2 * margin:.1f}."
        )

    # Cheap pre-filter: all start/end points from different robots must be at
    # least this far apart before we bother running path + sector detection.
    min_sep = 2 * radius * 1.1 * endpoint_sep_factor

    endpoint_pool = []   # all accepted start/end points across placed robots
    configs = []

    for robot_idx in range(num_robots):
        placed = False

        for attempt in range(max_attempts):
            start = _sample_point(lo, hi, rng)
            end   = _sample_point(lo, hi, rng)

            # 1. fast geometric pre-filter
            if _dist(start, end) < min_sep:
                continue
            if any(
                _dist(start, p) < min_sep or _dist(end, p) < min_sep
                for p in endpoint_pool
            ):
                continue

            # 2. build marked_states and orientation
            marked_states = _sample_waypoints(start, end, n_intermediate, lo, hi, rng)
            p_next = marked_states[1]
            ox, oy = _normalise(p_next[0] - start[0], p_next[1] - start[1])
            color, path_color = _COLOURS[robot_idx % len(_COLOURS)]

            cfg = {
                "_id_int": robot_idx,
                "id": f"agv{robot_idx}",
                "marked_states": marked_states,
                "orientation": [round(ox, 3), round(oy, 3)],
                "radius": radius,
                "max_v": float(max_v),
                "max_a": float(max_a),
                "color": color,
                "path_color": path_color,
            }

            # 3. full simulation-accurate check
            if _candidate_valid(configs + [cfg], path_creator, col_det_alg):
                configs.append(cfg)
                endpoint_pool.extend([start, end])
                placed = True
                break

        if not placed:
            raise RuntimeError(
                f"Could not place robot {robot_idx} after {max_attempts} attempts. "
                "Suggestions: larger --workspace, fewer --robots, smaller --radius, "
                "or increase --attempts."
            )

    # strip internal keys before serialising
    yaml_agvs = [{k: v for k, v in cfg.items() if not k.startswith("_")}
                 for cfg in configs]
    return {"agvs": yaml_agvs}


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate random MMRS scenario YAML files.\n"
            "Guarantees no robot starts or ends inside a collision sector."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "output", type=Path,
        help="Output path. With --count > 1, used as a directory.",
    )
    parser.add_argument("--robots",    type=int,   default=3,     help="Number of robots (default: 3)")
    parser.add_argument("--workspace", type=float, default=25.0,  help="Square workspace side length (default: 25)")
    parser.add_argument("--radius",    type=float, default=0.5,   help="Robot radius (default: 0.5)")
    parser.add_argument("--max-v",     type=float, default=2.0,   help="Max velocity (default: 2.0)")
    parser.add_argument("--max-a",     type=float, default=1.0,   help="Max acceleration (default: 1.0)")
    parser.add_argument(
        "--waypoints", type=int, default=0,
        help="Intermediate waypoints per robot (0 = straight A→B, default: 0)",
    )
    parser.add_argument("--seed",      type=int,   default=None,  help="Base random seed")
    parser.add_argument("--attempts",  type=int,   default=50000, help="Max placement attempts per robot (default: 50000)")
    parser.add_argument(
        "--count", type=int, default=1,
        help="How many scenario files to generate (default: 1). "
             "With --count > 1, output is treated as a directory.",
    )
    args = parser.parse_args()

    errors = 0
    for i in range(args.count):
        seed = (args.seed + i) if args.seed is not None else None

        if args.count > 1:
            args.output.mkdir(parents=True, exist_ok=True)
            out = args.output / f"scenario_{i:04d}.yaml"
        else:
            out = args.output

        try:
            scenario = generate_scenario(
                num_robots=args.robots,
                workspace_size=args.workspace,
                radius=args.radius,
                max_v=args.max_v,
                max_a=args.max_a,
                n_intermediate=args.waypoints,
                seed=seed,
                max_attempts=args.attempts,
            )
        except (RuntimeError, ValueError) as exc:
            print(f"[{i:04d}] ERROR: {exc}", file=sys.stderr)
            errors += 1
            continue

        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            yaml.dump(scenario, f, default_flow_style=None, sort_keys=False, allow_unicode=True)

        print(f"[{i:04d}] Written: {out}  (robots={args.robots}, seed={seed})")

    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
