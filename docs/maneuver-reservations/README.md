# Dynamic Maneuver Reservations for Safe Online Path Reconfiguration in Multiple Mobile Robot Systems

[Read the nine-page manuscript](paper/dynamic-maneuver-reservations.pdf) · [LaTeX source](paper/main.tex) · [All eight aisle settings](bypass/layouts.md)

The paper asks what a stopped robot must reserve before taking a local bypass. The opening three-robot figure distinguishes a neighbour that already holds a permission from one that could request a conflicting stage later. Section 2 gives the reservation and its assumptions. Section 3 compares it with incremental control. Table 1 covers the experimental designs, Table 2 reports all eight aisle settings and Table 3 gives the Lean-checked margins for two different three-circle fixtures.

## Reproduce the results

Run from the root of this PR checkout. The first command only needs Python's standard library. It restores the compressed observations, verifies the trace digests and runs independent checks. It is also the first step before regenerating figures.

~~~bash
python3 docs/maneuver-reservations/bypass/review.py
~~~

To execute the simulator comparisons again, pass a checkout of the exact simulator base. The review program uses the public executable version of the paper's allocation rules. It compares with the recorded reference-controller runs at every event and physical sample, allowing for the explicit change of controller provenance. The two robot controllers for path tracking are a different layer: the reported wheel integrations use Kanayama feedback. The forthcoming Samson implementation can be evaluated on the same initial conditions.

~~~bash
work=$(mktemp -d)
git worktree add --detach "$work/simulator" 31d5c1541735beeec57b5bbb35cafcefd47428ab
uv run --frozen python docs/maneuver-reservations/bypass/review.py --regenerate "$work/simulator"
~~~

The seven-robot recovery uses the same pinned simulator. Its independent checker reads the saved time series and requires only the standard library. [Recovery experiment](recovery/partial_recovery.py) · [Tracking model, wheel limits and assumptions](bypass/tracking.md)

## Recheck the proofs

The PR's primary Lean project checks the current 40 mm allowance regression. The companion retains the historical exports for the 20 mm allowance case in the opening figure. Their coordinates, times and margin certificates belong to their respective fixtures. The finite Banker certificate can be checked with Lean's standard library.

~~~bash
(cd verification/lean && lake build && lake env lean Axioms.lean && lake env lean ../../docs/maneuver-reservations/bypass/PublicBankerOrders.lean)
(cd docs/maneuver-reservations/evidence/lean && lake build && lake env lean ../PermitClearances.lean)
uv run --frozen python verification/lean/scripts/check_exports.py --kernel-replay
~~~

The exporter has a separate strict byte-identity mode. On the tested ARM64 host, two three-circle exports differed in binary64 values from the stored files. The fresh current inputs reproduced both event ticks and proved all six pairwise separation checks and all six current clearance bounds. The historical bounds use their own stored fixture. The [Lean guide](../../verification/lean/README.md) describes the two validation modes. General preservation by arbitrary grants and route changes, including every instruction still executable by a moving vehicle, remains open. [Executor-contract issue](https://github.com/Mastej-Git/mmrs-sim/issues/75)

## Rebuild the paper

The checked-in vector figures allow a TeX-only rebuild. From the companion's `paper` directory run the following command.

~~~bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -jobname=dynamic-maneuver-reservations main.tex
~~~

To regenerate the four figures and the eight-row results table, run the following from the PR root after the trace checks. Each plot reads archived measurements or verified geometric constructions.

~~~bash
for figure in local-detour reservation-cover layout-comparison reservation-comparison; do
  uv run --frozen python "docs/maneuver-reservations/paper/figures/$figure.py"
done
~~~
