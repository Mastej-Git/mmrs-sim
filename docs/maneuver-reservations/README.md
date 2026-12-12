# Dynamic Maneuver Reservations for Safe Online Path Reconfiguration in Multiple Mobile Robot Systems

[Read the manuscript](paper/dynamic-maneuver-reservations.pdf) · [LaTeX source](paper/main.tex) · [All eight aisle settings](bypass/layouts.md)

The paper asks what a stopped robot must reserve before taking a local bypass. The opening three-robot figure distinguishes a neighbour that already holds a permission from one that could request a conflicting stage later. Section 2 illustrates the approach to a blocked sector and the linked Bézier arcs of a bypass. Section 3 compares eight single-offer layouts, two robots competing for the same cells and the effect of later requests on a waiting robot. In the shuttle study the same vehicles physically turn back and request a second passage. Changing the return length reduces the number of eligible overtakes under newest-first service from three to one. An intermediate route brings the return and the release into the same supervisor tick. Figure 5 shows which robot receives the cells when the controller processes the returning request before or after selection. [Two-request control](bypass/dual-bypass.md) · [Single later request](bypass/late-requests.md) · [Eight shuttle runs](bypass/recurring-requests.md) · [Same-tick comparison, 24 runs](bypass/cutoff-requests.md)

The revised simulator is the base of the guard experiment. In 16 runs we isolate a rejoin-stage guard that can block an otherwise free bypass. The native benchmark and three-circle replays distinguish the two earlier certified handovers from the moving corridor rewrite that actually occurs on the revised base. [Guard comparison](bypass/guard-requests.md) · [Native replay instructions](evidence/benchmarks/README.md) · [Next experiments and proofs](research-plan.md)

## Reproduce the results

Run from the root of this PR checkout. The first command only needs Python's standard library. It restores the compressed observations, verifies the trace digests and runs independent checks. It is also the first step before regenerating figures.

~~~bash
python3 docs/maneuver-reservations/bypass/review.py
~~~

To execute the simulator comparisons again, pass a checkout of the exact simulator base. The review program uses the public executable version of the paper's allocation rules. It compares with the recorded reference-controller runs at every event and physical sample, allowing for the explicit change of controller provenance. The two robot controllers for path tracking are a different layer: the reported wheel integrations use Kanayama feedback. The simulator now constructs a smoothed reference. Comparing the connected Samson wheel controller on that reference is a planned experiment.

~~~bash
work=$(mktemp -d)
git worktree add --detach "$work/simulator" 31d5c1541735beeec57b5bbb35cafcefd47428ab
git worktree add --detach "$work/reference-simulator" 3a345497fcec3e435fb3a0a84a4f02225c8d2054
uv run --frozen python docs/maneuver-reservations/bypass/review.py --regenerate "$work/simulator" --guard-simulator "$work/reference-simulator"
~~~

The seven-robot recovery uses the same pinned simulator. Its independent checker reads the saved time series and requires only the standard library. [Recovery experiment](recovery/partial_recovery.py) · [Tracking model, wheel limits and assumptions](bypass/tracking.md)

## Recheck the proofs

The PR's primary Lean project checks the archived 40 mm allowance regression. The companion retains the historical exports for the 20 mm allowance case in the opening figure. Their coordinates, times and margin certificates belong to their respective fixtures. The finite Banker certificates share a standard-library checker. The queue proof also covers timed returns. Fresh requests can keep a continuously eligible robot waiting only if the returning contenders keep meeting their release deadlines in the alternating schedule.

~~~bash
(cd verification/lean && lake build && lake env lean Axioms.lean)
cert=$(mktemp -d)
(cd docs/maneuver-reservations/bypass && lean +leanprover/lean4:v4.28.0 -o "$cert/PublicBankerOrders.olean" PublicBankerOrders.lean && LEAN_PATH="$cert" lean +leanprover/lean4:v4.28.0 DualBypassOrders.lean && LEAN_PATH="$cert" lean +leanprover/lean4:v4.28.0 LateRequestOrders.lean && LEAN_PATH="$cert" lean +leanprover/lean4:v4.28.0 RecurringRequestOrders.lean && LEAN_PATH="$cert" lean +leanprover/lean4:v4.28.0 CutoffRequestOrders.lean && LEAN_PATH="$cert" lean +leanprover/lean4:v4.28.0 GuardRequestOrders.lean)
lean +leanprover/lean4:v4.28.0 docs/maneuver-reservations/bypass/BypassQueue.lean
lean +leanprover/lean4:v4.28.0 docs/maneuver-reservations/bypass/EligibleService.lean
(cd docs/maneuver-reservations/evidence/lean && lake build && lake env lean ../PermitClearances.lean)
uv run --frozen python verification/lean/scripts/check_exports.py --kernel-replay
~~~

The exporter has a separate strict byte-identity mode. On the tested ARM64 host, two three-circle exports differed in binary64 values from the stored files. The fresh inputs from the pre-smoothing simulator reproduced both event ticks and proved all six pairwise separation checks and all six clearance bounds for that fixture. The historical bounds use their own stored fixture. The [Lean guide](../../verification/lean/README.md) describes the two validation modes. General preservation by arbitrary grants and route changes, including every instruction still executable by a moving vehicle, remains open. [Executor-contract issue](https://github.com/Mastej-Git/mmrs-sim/issues/75)

## Rebuild the paper

The checked-in vector figures allow a TeX-only rebuild. From the companion's `paper` directory run the following command.

~~~bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -jobname=dynamic-maneuver-reservations main.tex
~~~

To regenerate the six manuscript figures and the eight-row layout table, run the following from the PR root after the trace checks. Each plot reads archived measurements or verified geometric constructions.

~~~bash
for figure in local-detour sector-and-bypass reservation-cover layout-comparison reservation-decisions waiting-request return-opportunity reconnect-guard; do
  uv run --frozen python "docs/maneuver-reservations/paper/figures/$figure.py"
done
~~~
