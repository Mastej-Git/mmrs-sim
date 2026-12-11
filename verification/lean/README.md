# Lean checks for the Petri-net supervisor

This package models the firing rules in `MMRSNet` and the foreign-horizon loop in `RouteBypass.map_stages`. It also checks the swept space that the supervisor permits immediately before and after two actual control events in a synthetic three-circle regression scene. The current exports target simulator revision [31d5c15](https://github.com/Mastej-Git/mmrs-sim/tree/31d5c1541735beeec57b5bbb35cafcefd47428ab), including robot profiles and arc-length coordinates.

## Reproduce

The package pins Lean 4.28.0 and uses its standard library. From the repository root:

```bash
uv sync --frozen
(cd verification/lean && lake build && lake env lean Axioms.lean)
uv run --frozen python verification/lean/scripts/check_exports.py
uv run --frozen python -m unittest discover -s tests -t .
```

`check_exports.py` runs the focused exporter-boundary tests, starts the current headless supervisor and compares all three regenerated Lean files byte for byte. It fixes the hash seed and BLAS thread count for replay. Use the checked-in dependency lock for reproducible binary64 inputs.

## From Python to theorems

| Simulator operation | Lean result | What to inspect |
|---|---|---|
| `MMRSNet._add_route` emits grouped acquisition and release arcs. A stage is indexed by robot and acquisition/release counts. | Each firing preserves the robot's stage-token count. With distinct bundle members and consistent holding labels, free tokens plus held tokens for each resource are conserved. From a marked source, an outgoing plant release is enabled under the unit invariants. | [Firing semantics and proofs](FixedNet.lean), [route construction](../../control/MMRSNet.py) |
| The current eight-robot crossroads produces 64 stage places, 28 resource places and 56 transitions. | `Crossroads8.units` covers every marking reachable in this exported net. `Crossroads8.completion` verifies one 56-firing sequence from its initial marking to the exact final marking. The exporter also audits the 50-robot net and replays its 2,500-step witness in Python. | [8R certificate](Crossroads8.lean), [export and arc checks](scripts/audit_net.py) |
| During rebuild, `map_stages` restores each affected foreign robot's horizon by granting groups while the new horizon is short. | `restore_meets` proves that acceptance reaches the computed cutoff. A previous infinite horizon requires exhaustion of the new acquisition suffix. The finite cutoff includes the stock rounding of `old_horizon - POSITION_EPS`. The regression case exercises a finite cutoff for robot 1 and route end for robot 2. | [Scalar transport](HorizonTransport.lean), [foreign-robot export](CirclesExport.lean), [Python mapper](../../control/RouteBypass.py) |
| A robot can still exercise an earlier permit when a route is replaced or a grant extends its horizon. | `checkPermits_sound` proves disjointness of closed swept discs across **all** old/new combinations for two exported permits when the geometric certificate passes. | [Geometry checker and soundness theorem](PermitGeometry.lean), [failure cases including tangency and a crossing of the outgoing path](GeometryCases.lean) |

## Why there is a separate regression scene

The upstream changes rescale `agvs_desc/three_circles.yaml` and use the TurtleBot 4 profile. At the pinned revision that stock scene completes without a route rewrite, so it cannot reproduce the original handover certificates. The old event times must not be attributed to that new scene.

[fixtures/three_circles_regression.yaml](fixtures/three_circles_regression.yaml) preserves the original unscaled three-circle geometry from PR revision `94e9907`. It explicitly records a **synthetic** profile: radius 0.4 m, tracking allowance 0.04 m, reference speed 2 m/s and reference acceleration 1 m/s². [The fixture loader](scripts/regression_fixture.py) constructs current `RobotProfile` and `AGV` objects and runs the current `DYNAMIC` controller without changing its decisions or motion implementation. This is a regression case for the controller, not a TurtleBot 4 experiment or a hardware tracking validation.

The fixed-net exports still use the current production `thesis_experiment_5.yaml` and `thesis_experiment_4.yaml` scenarios, with their current profiles.

## What the three-circle certificate checks

The replay uses a 0.05 s step. Each robot contributes the portion of its quadratic path from the current curve/parameter up to the supervisor's horizon. An infinite horizon includes the remaining path through its end. At both events below the exporter captures the inputs on each side before any intervening plant motion.

| Start of tick | Event | Kernel-checked result |
|---|---|---|
| 3.55 s (tick 71) | Robot 0 commits its route rewrite, while two foreign robots retain motion permissions. | `ThreeCirclesPermits.rewrite_separated` checks all three unordered robot pairs. |
| 3.95 s (tick 79) | A later supervisor update grants robot 0 its first new group after commit. | `ThreeCirclesPermits.grant_separated` checks all three pairs using the updated horizons. |

Each check uses the exact binary64 value of the current profile's **full `safety_radius`**, approximately 0.44 m: physical radius plus the configured 0.04 m tracking allowance. The older certificate used radius plus an illustrative 0.02 m. No allowance is reduced to obtain a certificate. A configured tracking allowance remains an assumption until a separate execution model or measurement justifies it.

For a fixed pair the conclusion covers every point on either robot's old or incoming permitted path, including space granted ahead of its current position and the endpoints. [Actual controls, interval bounds and the two fleet theorems](ThreeCirclesPermits.lean)

## Geometric extraction and supported degrees

The Python observer exports finite binary64 control coordinates, radii and interval endpoints as exact rationals. It reads lengths from the current `PathCoordinate` object and uses its arc-length-table-based `locate` implementation. It suggests rational unit directions. Lean restricts each quadratic to the supplied parameter interval and checks a strict projection gap for every pair of pieces. De Casteljau interpolation keeps each projected curve within the range of its three projected controls. The proof bounds a disc's projection by its radius. Together these results establish swept-disc disjointness for every curve parameter in a linearly ordered field with an order-preserving rational embedding, including the usual mathematical interpretation over the reals.

A whole quadratic control hull can be too conservative even when the swept discs are separated. The exporter therefore bisects only problematic parameter intervals at **exact rational midpoints**, retaining the same parent curve and both closed endpoints. An explicit coverage validator checks that the refined intervals cover each original interval completely, in order, without gaps, overlap of interiors, extension or changed parents. Refinement is bounded to four rounds and fails explicitly if no certificate is found. The Lean checker still verifies every pair of emitted pieces; the Python partition validator remains part of the extraction boundary. This refinement changes the geometric bounds used for checking, not the permitted trajectory or radius.

The runtime accepts Bézier curves of arbitrary degree. **This Lean geometric checker supports degree 2 only.** The exporter rejects other degrees explicitly; it does not truncate, sample or approximate them into an uncertified quadratic. An insufficient direction set, unresolved hull bound or tangency gives no certificate. [Extraction and direction search](scripts/export_permits.py), [boundary tests](scripts/test_exports.py)

## Scope of review

The Python-to-Lean boundary is the projection from controller state to the exported finite net, path pieces and permit endpoints. In particular, the latter use `PathCoordinate.locate` and the supervisor's stage-derived horizon. Exact rational checks on the exported values do not prove the correctness or error bounds of the floating-point arc-length tables and inverse map.

`RouteBypass.commit()` still installs the new path/coordinate and supervisor state before publishing the new executor horizon. The stock sequential `step_all()` runs another `NetSupervisor.update()` before any `AGV.step()`, which synchronizes that state. `AGV.step()` also hard-clamps displacement at its executor horizon. The geometric snapshots after `commit()` describe supervisor permissions, not an already proved atomic executor publication. The remaining contract is that every still-executable occupied region is contained in the union of certified old/new permissions, with the correct path identity and numerical assumptions.

This synchronization update does not implement that executor contract. Equivalence to every command an executor could still follow, including physical braking or delayed delivery, is a separate obligation. The geometric checker runs offline. The two event proofs establish this regression example's swept separation under its supplied profile allowance. General preservation by every Python grant, release and rewrite, measured tracking error, scheduler fairness and physical completion remain open.

The [detailed executor-contract follow-up](../../docs/review/pr74-executor-contract-issue.md) contains a reproduction on the current upstream corridor test, implementation tasks and acceptance criteria. Publication to the upstream issue tracker is pending authenticated access. A [current PR description](../../docs/review/pr74-description.md) is also prepared for publication.
