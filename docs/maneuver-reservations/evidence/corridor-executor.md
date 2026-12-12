# Which permission reaches the moving robot in the corridor?

In the native two-robot corridor, robot 0 changes its path at 6.05 s while travelling at 1.00 m/s. Its neighbour continues on its original path. Both robots finish at 24.20 s or earlier, compared with 28.45 s under the nominal policy. The dynamic run has one rewrite and no subsequent fleet acquisition. At the rewrite, Lean certifies **100 mm of additional separation** between the two inflated permitted sweeps for every choice of outgoing and incoming commands. This is a conservative lower bound. The 2.552 m minimum sampled body gap in the native run measures where the robots actually travelled. [Paired native runs](reference-circles.json) · [Captured permits and motion boundaries](corridor-executor.json)

## The publication boundary

The corridor uses the upstream regression profile, with 250 mm body radius, 25 mm tracking allowance and 15 mm assigned to reference smoothing. The native motion loop advances a scalar coordinate on the nominal path. Its hard horizon limits travel. The certificate uses the full configured safety radius for each robot (the exact binary64 value representing 275 mm). To establish the extra margin, it enlarges the first robot’s radius by a further exact 100 mm and proves the resulting closed sweeps disjoint.

| Observation | Robot 0’s route | Supervisor limit | Executor limit |
|---|---|---|---|
| Before commit, tick 121 | Original | 7.386607 m | 7.386607 m |
| After commit, before synchronisation | Replacement | Route end | 7.386607 m on the replacement |
| After the second supervisor update | Replacement | Route end | Route end |
| Before the first call advancing either robot | Replacement | Route end | Route end |

Both robot centres stay fixed through synchronisation. During the next plant loop, the simulated clock already reads 6.10 s before robot 0 advances. Robot 1 reads its command after robot 0’s step. Its route and permission through its route end agree on both sides of the rewrite. The outgoing scalar happens to select a prefix of robot 0’s new permission on the intermediate route. The observed scheduler publishes the new limit before either vehicle moves. The trace records each vehicle before and after each of those two individual calls.

## What Lean checks

The observer records the actual piece index and parameter, scalar position, both horizons, and the original path controls. The paths are identified with their coordinate tables. The observer rebuilds each table from the corresponding path and compares its offsets, lengths, inverse-table knots and slopes. On this fixture all pieces are quadratic.

At a finite limit the observer records both the parameter returned by the simulator and the upper knot of the entire inverse-table bin, querying the latter at the next representable distance upwards. The start enclosure includes the stored position and the lower knot for the next representable distance downwards. An unbounded horizon extends to the last endpoint. For example, the finite outgoing limit ends at parameter 0.1386606921 on curve 1 of robot 0, and the certificate extends to 9/64 = 0.140625. Its starting curve extends backwards to 59/64. All intervening pieces are included. Tiny gaps between consecutive binary64 endpoints in the replacement are covered by straight joins with exact rational midpoints.

The four conclusions cover both robots' outgoing and incoming permits in every combination. For each pair of parent intervals the checker verifies strict separation along a rational unit direction. Where a single projection is insufficient, it bisects a parameter interval. A Lean induction proves that the two closed children cover the parent, including the midpoint. The certificate therefore quantifies over each original exported interval. Its assumptions include the extraction of the measured paths and numerical coordinate bounds from this simulator fixture. Physical wheel tracking, continuous deviation of the smoothed reference, delayed delivery and preservation under arbitrary future grants and rewrites remain open. [Corridor theorems](../../../verification/lean/CorridorHandover.lean) · [Subdivision soundness](../../../verification/lean/SubdividedPermits.lean) · [Executor-contract issue](https://github.com/Mastej-Git/mmrs-sim/issues/75)

## Reproduction

From the repository root, prepare the simulator environment using the companion guide. In the following commands `py` is the absolute path to its Python executable and `sim` is a clean checkout of commit `3a345497fcec3e435fb3a0a84a4f02225c8d2054`. Replay comparison uses the same pinned numerical environment as the native runs.

~~~bash
work=$(mktemp -d)
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl"
"$py" verification/lean/scripts/corridor_trace.py "$sim" "$work/corridor.json"
cmp "$work/corridor.json" docs/maneuver-reservations/evidence/corridor-executor.json
python3 verification/lean/scripts/test_corridor.py
python3 verification/lean/scripts/export_corridor.py "$work/corridor.json" "$work/CorridorHandover.lean"
cmp "$work/CorridorHandover.lean" verification/lean/CorridorHandover.lean
(cd verification/lean && lake build MMRS && lake env lean "$work/CorridorHandover.lean" && lake env lean Axioms.lean)
~~~

The trace identity comparison is deliberately exact. If platform-dependent binary64 coordinates differ, inspect the differences, regenerate the Lean file on those local observations, and check its four theorems. The standard-library mutation tests also check the stored record for an omitted horizon, wrong route association, uncovered endpoint interval, reordered publication and insufficient radius. [Trace observer](../../../verification/lean/scripts/corridor_trace.py) · [Proof exporter](../../../verification/lean/scripts/export_corridor.py)
