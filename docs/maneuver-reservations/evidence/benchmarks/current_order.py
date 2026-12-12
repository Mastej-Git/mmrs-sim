"""Replay the stock DYNAMIC layouts and record the actual route-change guard.

    PYTHONHASHSEED=0 python suite/current_order.py /path/to/31d5c15 > current-order.json

This audit is specific to the pinned fixed-route runs. A longer permitted
parameter interval guarantees set inclusion even on a self-retracing curve.
No geometric disjointness or command-delivery assumption enters the counts.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch


REVISION = '31d5c1541735beeec57b5bbb35cafcefd47428ab'
OPTIONS = {'gradual_release': True, 'group_acquisition': True}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def endpoint(robot, horizon):
    if horizon == math.inf:
        return len(robot.path) - 1, 1.0
    if not math.isfinite(horizon):
        raise ValueError('invalid horizon')
    return robot.coord.locate(horizon)


def replay(path):
    sys.path.insert(0, str(path.parent.parent))
    import benchmark
    from control.MMRSNet import braking_distance
    from control.NetSupervisor import NetSupervisor
    from control.RouteBypass import RouteBypass

    counts = Counter(grants=0, releases=0, extended=0, unchanged=0, guard_calls=0,
                     below_radius=0, already_holding=0, holding_none=0, evaluated_candidates=0)
    ticks = defaultdict(list)
    remaining_by_holding = {True: [], False: []}
    profiles = set()
    tick = -1
    simulate = benchmark._simulate
    fire = NetSupervisor._fire
    attempt = RouteBypass.try_bypass
    evaluate = RouteBypass.evaluate

    def observe(supervisor, mode, max_time, stall_time):
        for robot in supervisor.agvs:
            profiles.add((robot.profile.name, robot.radius, robot.profile.tracking_tolerance,
                          robot.state.max_v, robot.state.max_a, braking_distance(robot)))
        if supervisor.net_supervisor is None:
            return simulate(supervisor, mode, max_time, stall_time)
        net = supervisor.net_supervisor
        initial_version = net.version
        step = supervisor.step_all

        def observe_step(dt):
            nonlocal tick
            tick += 1
            return step(dt)

        def observe_fire(active, robot_id, transition):
            if active is not net:
                raise ValueError('unexpected change of supervisor')
            robot = net.agvs[robot_id]
            start = (robot.state.current_curve_idx, robot.state.current_t)
            before = endpoint(robot, net.horizon(robot_id))
            other_stages = net.stages.copy()
            old = other_stages.pop(robot_id)
            result = fire(active, robot_id, transition)
            if any(net.stages[i] != stage for i, stage in other_stages.items()):
                raise ValueError('multiple robots changed stage during one firing')
            after = endpoint(robot, net.horizon(robot_id))
            if not start <= before <= after:
                raise ValueError(f'non-nested path intervals at {tick}, robot {robot_id}')
            delta = result.acquired - old.acquired, result.released - old.released
            if delta == (1, 0):
                counts['grants'] += 1
            elif delta == (0, 1) and before == after:
                counts['releases'] += 1
            else:
                raise ValueError('unexpected transition or release changing a horizon')
            counts['extended' if before < after else 'unchanged'] += 1
            ticks[tick].append(robot_id if before < after else None)
            return result

        def observe_attempt(bypass, robot_id):
            stage = net.stages[robot_id]
            event = net.mmrs.routes[robot_id].acquisitions[stage.acquired]
            robot = net.agvs[robot_id]
            remaining = event.ref_s - robot.get_s()
            counts['guard_calls'] += 1
            counts['below_radius'] += int(remaining < robot.radius)
            counts['already_holding' if stage.resources else 'holding_none'] += 1
            remaining_by_holding[bool(stage.resources)].append(remaining)
            return attempt(bypass, robot_id)

        def observe_evaluate(bypass, *args, **kwargs):
            counts['evaluated_candidates'] += 1
            return evaluate(bypass, *args, **kwargs)

        with (patch.object(supervisor, 'step_all', observe_step),
              patch.object(NetSupervisor, '_fire', observe_fire),
              patch.object(RouteBypass, 'try_bypass', observe_attempt),
              patch.object(RouteBypass, 'evaluate', observe_evaluate)):
            result = simulate(supervisor, mode, max_time, stall_time)
        if net is not supervisor.net_supervisor or result['dynamic_reconfigs']:
            raise ValueError('a rewrite requires a new geometry audit')
        if net.version - initial_version != counts['grants'] + counts['releases']:
            raise ValueError('unobserved marking change')
        return result

    with patch.object(benchmark, '_simulate', observe):
        row = benchmark.run_one(str(path), 'DYNAMIC', 600.0, 60.0, OPTIONS)
    if row['outcome'] == 'error':
        raise ValueError(f"{path.name}: {row['error']}")
    if len(profiles) != 1:
        raise ValueError('the benchmark profile is no longer homogeneous')
    histogram = Counter(len(set(changes) - {None}) for changes in ticks.values())
    counts['decision_ticks'] = len(ticks)
    counts['multi_event_ticks'] = sum(len(changes) > 1 for changes in ticks.values())
    fields = ('scenario', 'robots', 'net_feasibility', 'net_reason', 'outcome', 'steps',
              'makespan', 'dynamic_reconfigs', 'collisions', 'bypass_stats')
    return {'fixture_sha256': digest(path), **{key: row[key] for key in fields},
            'counts': counts, 'ticks_by_robots_extended': dict(sorted(histogram.items())),
            'largest_remaining_m_at_guard': max(remaining_by_holding[True] + remaining_by_holding[False],
                                                 default=None),
            'largest_remaining_m_holding_none': max(remaining_by_holding[False], default=None),
            'largest_remaining_m_already_holding': max(remaining_by_holding[True], default=None)}, profiles.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('simulator', type=Path)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    root = args.simulator.resolve()
    rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    if rev != REVISION or os.environ.get('PYTHONHASHSEED') != '0':
        raise ValueError(f'expected PYTHONHASHSEED=0 and checkout {REVISION}')
    relevant = ['agvs_desc', 'robot_profiles', 'benchmark.py', 'control', 'utils']
    if subprocess.check_output(['git', 'status', '--porcelain', '--', *relevant], cwd=root):
        raise ValueError('simulator source or fixture changes present')
    paths = sorted((root / 'agvs_desc').glob('*.yaml'))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(replay, paths))
    runs = [row for row, _ in results]
    profile, = {values for _, values in results}
    fields = ('name', 'radius_m', 'tracking_tolerance_m', 'reference_speed_m_s',
              'reference_acceleration_m_s2', 'lookahead_m')
    counts, histogram = Counter(), Counter()
    for row in runs:
        counts.update(row['counts'])
        histogram.update(row['ticks_by_robots_extended'])
    maxima = {}
    for key in ('largest_remaining_m_at_guard', 'largest_remaining_m_holding_none',
                'largest_remaining_m_already_holding'):
        maxima[key] = max((row[key] for row in runs if row[key] is not None), default=None)
    report = {'simulator_revision': rev, 'mode': 'DYNAMIC', 'options': OPTIONS,
              'max_time_s': 600, 'stall_time_s': 60, 'dt_s': 0.05, 'hash_seed': 0,
              'profile': dict(zip(fields, profile)), 'layouts': len(runs),
              'outcomes': Counter(row['outcome'] for row in runs),
              'net_feasibility': Counter(row['net_feasibility'] for row in runs),
              'commits': sum(row['dynamic_reconfigs'] for row in runs),
              'counts': counts, 'ticks_by_robots_extended': dict(sorted(histogram.items())),
              **maxima, 'runs': runs}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
