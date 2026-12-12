# Reproduce the 28-map comparisons

Run from the publication companion directory with the environment and simulator pin prepared in the [workstation instructions](../../bypass/README.md). Define `py="$work/env/bin/python"` and set `PYTHONHASHSEED=0`. These scripts import the public simulator. The two suite revisions use different vehicle and path models, so compare policies within each revision.

## Current simulator

~~~bash
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
"$py" evidence/benchmarks/current_order.py "$work/simulator" > "$work/current-order.json"
cmp "$work/current-order.json" evidence/current-order.json
"$py" evidence/benchmarks/lookahead_control.py "$work/simulator" > "$work/lookahead.json"
cmp "$work/lookahead.json" evidence/lookahead-control.json
~~~

Both scripts use commit `31d5c1541735beeec57b5bbb35cafcefd47428ab`. The current-order audit records every requested route change and the remaining distance at the native guard. The lookahead intervention repeats the benchmark with the acquisition request distance fixed to 0.34 m.

## Historical paired benchmark

~~~bash
git -C "$work/simulator" worktree add --detach "$work/earlier" 7a5b4d7bc3cf8bac141187b547ffa6458ffb48ad
"$py" "$work/earlier/benchmark.py" --modes DEFAULT DYNAMIC --jobs 4 --out "$work/earlier-layouts.json"
"$py" evidence/benchmarks/summarize.py "$work/earlier-layouts.json" > "$work/earlier-summary.txt"
"$py" evidence/benchmarks/summarize.py evidence/earlier-layouts.json > "$work/published-summary.txt"
cmp "$work/earlier-summary.txt" "$work/published-summary.txt"
~~~

The historical benchmark writes the local creation time and elapsed wall time into the report header. Compare the paired results and summary. The saved per-map observations include both modes on all 28 layouts.

## Removing the third robot

~~~bash
git -C "$work/simulator" fetch origin refs/pull/74/head
git -C "$work/simulator" worktree add --detach "$work/ablation" 94e9907e12b0b9c5a4058cc66896646edbf89d57
"$py" evidence/benchmarks/third_robot.py "$work/ablation" > "$work/ablation.json"
cmp "$work/ablation.json" evidence/third-robot.json
~~~

This repeats the native controller trials on a historical commit in the pull-request history. The same geometry and controllers are exercised with two and three robots.
