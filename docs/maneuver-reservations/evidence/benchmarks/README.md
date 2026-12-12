# Reproduce the native benchmarks

Run from the publication companion directory with the environment and simulator pin prepared in the [workstation instructions](../../bypass/README.md). Define `py="$work/env/bin/python"` and set `PYTHONHASHSEED=0`. These scripts import the public simulator. The two suite revisions use different vehicle and path models, so compare policies within each revision.

## Reference smoothing and native bypass selection

The revised simulator at commit 3a345497 has 27 stock layouts. Both native policies completed the same 26. The remaining layout failed the private-endpoint condition. Every completed robot had the same arrival time in the two modes. Across all layouts the dynamic policy made 77 attempts and committed zero rewrites. The separately supplied corridor fixture does commit a moving rewrite at 6.05 s. The three-circle records include both stock inputs and the unscaled regression with two explicit reference allowances. [All 54 native runs](../reference-layouts.json) · [Cross-revision controls](../reference-circles.json)

From the companion root, use the two clean checkouts and the pinned Python environment from the review guide. The command below obtains the unchanged synthetic fixture from PR history if running outside the PR checkout. Compare simulated observables, as the stock benchmark also records wall time and date.

~~~bash
old="$work/simulator"
new="$work/reference-simulator"
git -C "$old" fetch origin refs/pull/74/head
if [ ! -d "$new" ]; then
  git -C "$old" worktree add --detach "$new" 3a345497fcec3e435fb3a0a84a4f02225c8d2054
fi
git -C "$old" show 368bc7b08c86b1db1f8caaecd082beb8ffb74fed:verification/lean/fixtures/three_circles_regression.yaml > "$work/synthetic.yaml"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
"$py" "$new/benchmark.py" --modes DEFAULT DYNAMIC --jobs 3 --out "$work/reference-layouts.json"
"$py" evidence/benchmarks/summarize.py "$work/reference-layouts.json" > "$work/native-summary.txt"
"$py" evidence/benchmarks/summarize.py evidence/reference-layouts.json > "$work/recorded-summary.txt"
cmp "$work/native-summary.txt" "$work/recorded-summary.txt"
"$py" evidence/benchmarks/reference_circles.py "$work/synthetic.yaml" "$old" "$new" > "$work/reference-circles.json"
cmp "$work/reference-circles.json" evidence/reference-circles.json
~~~

## Pre-smoothing simulator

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
