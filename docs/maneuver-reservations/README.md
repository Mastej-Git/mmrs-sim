# Dynamic Maneuver Reservations for Safe Online Path Reconfiguration in Multiple Mobile Robot Systems

[Manuscript](paper/dynamic-maneuver-reservations.pdf) · [Supplement](paper/supplement.pdf) · [LaTeX source](paper/main.tex)

A stopped robot requests one reservation for its rejoin stage, foreign stages crossed by its detour and the swept floor. Figure 3 shows all three components on one measured bypass. Figure 4 isolates a blocked rejoin with all 36 cells free. Figure 5 compares the local rule with an additional fleet-wide lock. The 64 single-offer trials include a nominal-route control for each supervisor; the locking study has 16 matched runs. [Revised aisle results](bypass/revised_aisles.md) · [Local versus global locking](bypass/local_global.md) · [Guard geometry](bypass/guard-requests.md)

Lean checks the recorded Banker orders and the archived three-circle permissions. In the native corridor the executor receives the revised horizon before motion. Its mixed-permission certificate gives 100 mm clearance beyond the two protected radii. Proofs for arbitrary grants, rewrites and delayed retirement remain open. [Corridor observation and proof](evidence/corridor-executor.md) · [Next experiments](research-plan.md)

In 24 matched pairs on the smoothed paths, switching between the two wheel feedback laws left the supervisory outcomes unchanged. At reduced steering authority the fleet halted with the bypass reservation still held. [Feedback comparison, scope and reproduction](bypass/feedback.md)

## Reproduce the results

Run from the root of this PR checkout. The first command only needs Python's standard library. It restores the compressed observations, verifies the trace digests and runs independent checks. It is also the first step before regenerating figures.

~~~bash
python3 docs/maneuver-reservations/bypass/review.py
~~~

To execute the simulator comparisons again, pass a checkout of the exact simulator base. The review program uses the public executable version of the paper's allocation rules. It compares with the recorded reference-controller runs at every event and physical sample, allowing for the explicit change of controller provenance. The original wheel integrations use Kanayama feedback. The newer comparison also executes a Samson-family trajectory tracker in the experimental wheel plant. The revised single-offer and paired feedback trials track the smoothed reference, while the locking trials track the supplied Bézier guide. [Matched feedback study](bypass/feedback.md)

~~~bash
work=$(mktemp -d)
git worktree add --detach "$work/simulator" 31d5c1541735beeec57b5bbb35cafcefd47428ab
git worktree add --detach "$work/reference-simulator" 3a345497fcec3e435fb3a0a84a4f02225c8d2054
uv run --frozen python docs/maneuver-reservations/bypass/review.py --regenerate "$work/simulator" --reference-simulator "$work/reference-simulator"
~~~

The seven-robot recovery uses the same pinned simulator. Its independent checker reads the saved time series and requires only the standard library. [Recovery experiment](recovery/partial_recovery.py) · [Tracking model, wheel limits and assumptions](bypass/tracking.md)

## Recheck the proofs

The PR's primary Lean project checks the archived 40 mm allowance regression. The companion retains the historical exports for the 20 mm allowance case in the opening figure. Their coordinates, times and margin certificates belong to their respective fixtures. The finite Banker certificates share a standard-library checker. The queue proof also covers timed returns. Fresh requests can keep a continuously eligible robot waiting only if the returning contenders keep meeting their release deadlines in the alternating schedule.

~~~bash
(cd verification/lean && lake build && lake env lean Axioms.lean)
cert=$(mktemp -d)
(cd docs/maneuver-reservations/bypass && lean +leanprover/lean4:v4.28.0 -o "$cert/PublicBankerOrders.olean" PublicBankerOrders.lean && LEAN_PATH="$cert" lean +leanprover/lean4:v4.28.0 DualBypassOrders.lean && LEAN_PATH="$cert" lean +leanprover/lean4:v4.28.0 LateRequestOrders.lean && LEAN_PATH="$cert" lean +leanprover/lean4:v4.28.0 RecurringRequestOrders.lean && LEAN_PATH="$cert" lean +leanprover/lean4:v4.28.0 CutoffRequestOrders.lean && LEAN_PATH="$cert" lean +leanprover/lean4:v4.28.0 GuardRequestOrders.lean && LEAN_PATH="$cert" lean +leanprover/lean4:v4.28.0 local_global_orders.lean && LEAN_PATH="$cert" lean +leanprover/lean4:v4.28.0 RevisedAisleOrders.lean)
lean +leanprover/lean4:v4.28.0 docs/maneuver-reservations/bypass/BypassQueue.lean
lean +leanprover/lean4:v4.28.0 docs/maneuver-reservations/bypass/EligibleService.lean
(cd docs/maneuver-reservations/evidence/lean && lake build && lake env lean ../PermitClearances.lean)
uv run --frozen python verification/lean/scripts/check_exports.py --kernel-replay
~~~

The exporter has a separate strict byte-identity mode. On the tested ARM64 host, two three-circle exports differed in binary64 values from the stored files. The fresh inputs from the pre-smoothing simulator reproduced both event ticks and proved all six pairwise separation checks and all six clearance bounds for that fixture. The historical bounds use their own stored fixture. The [Lean guide](../../verification/lean/README.md) describes the two validation modes. General preservation by arbitrary grants and route changes, including every instruction still executable by a moving vehicle, remains open. [Executor-contract issue](https://github.com/Mastej-Git/mmrs-sim/issues/75)

The additional queue theory covers conditional waiting bounds and resource-level counterexamples. [Queue development](liveness/README.md)

## Rebuild the paper

The checked-in vector figures allow a TeX-only rebuild. From the companion's `paper` directory run the following command.

~~~bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -jobname=dynamic-maneuver-reservations main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex
~~~

To regenerate the five manuscript figures, the comparison table and the supplementary figures, run the following from the PR root after the trace checks. Each plot reads archived measurements or verified geometric constructions.

~~~bash
for figure in local-detour sector-and-bypass reservation-cover guard-reflection local-global revised-aisles layout-comparison reservation-decisions waiting-request return-opportunity reconnect-guard; do
  uv run --frozen python "docs/maneuver-reservations/paper/figures/$figure.py"
done
~~~
