# Lean checks for the Petri-net supervisor

This package models the firing rules in `MMRSNet` and the foreign-horizon loop in `RouteBypass.map_stages`. It also checks the swept space that the supervisor permits immediately before and after two actual control events on `three_circles.yaml`. The inputs were captured from simulator revision [7a5b4d7](https://github.com/Mastej-Git/mmrs-sim/tree/7a5b4d7bc3cf8bac141187b547ffa6458ffb48ad).

From the repository root, use Lean 4 via elan. The package pins Lean 4.28.0 and uses its standard library.

```bash
cd verification/lean
lake build
lake env lean Axioms.lean
```

To compare all three checked-in exports against the current Python controller, run this from the repository root using the simulator's Python environment. The script starts the existing headless supervisor, observes its firings and compares the regenerated Lean files byte for byte.

```bash
uv run python verification/lean/scripts/check_exports.py
```

## From Python to theorems

| Simulator operation | Lean result | What to inspect |
|---|---|---|
| `MMRSNet._add_route` emits grouped acquisition and release arcs. A stage is indexed by robot and acquisition/release counts. | Each firing preserves the robot's stage-token count. With distinct bundle members and consistent holding labels, free tokens plus held tokens for each resource are conserved. From a marked source, an outgoing plant release is enabled under the unit invariants. | [Firing semantics and proofs](FixedNet.lean), [route construction](../../control/MMRSNet.py) |
| The original eight-robot crossroads produces 62 stage places, 28 resource places and 54 transitions. | `Crossroads8.units` covers every marking reachable in this exported net. `Crossroads8.completion` verifies one 54-firing sequence from its initial marking to the exact final marking. The exporter also audits the 50-robot net and replays its 2,500-step witness in Python. | [8R certificate](Crossroads8.lean), [export and arc checks](scripts/audit_net.py) |
| During rebuild, `map_stages` restores each affected foreign robot's horizon by granting groups while the new horizon is short. | `restore_meets` proves that acceptance reaches the computed cutoff. A previous infinite horizon requires exhaustion of the new acquisition suffix. The finite cutoff includes the stock rounding of `old_horizon - POSITION_EPS`. | [Scalar transport](HorizonTransport.lean), [two foreign robots from the accepted commit](CirclesExport.lean), [Python mapper](../../control/RouteBypass.py) |
| A robot can still exercise an earlier permit when a route is replaced or a grant extends its horizon. | `checkPermits_sound` proves disjointness of closed swept discs across **all** old/new combinations for two exported permits when the geometric certificate passes. | [Geometry checker and soundness theorem](PermitGeometry.lean), [failure cases including tangency and a crossing of the outgoing path](GeometryCases.lean) |

## What the three-circle example checks

The replay uses the stock `DYNAMIC` controller with a 0.05 s step. Each robot contributes the portion of its quadratic path from the current curve/parameter up to the supervisor's horizon. An infinite horizon includes the remaining path through its end. At both events below the exporter captures the inputs on each side before any intervening plant motion.

| Start of tick | Event | Kernel-checked result |
|---|---|---|
| 3.50 s (tick 70) | Robot 0 commits its route rewrite, while two foreign robots retain motion permissions. | `ThreeCirclesPermits.rewrite_separated` checks all three unordered robot pairs. |
| 3.80 s (tick 76) | The next supervisor update grants robot 0 its first new group after commit. | `ThreeCirclesPermits.grant_separated` checks all three pairs using the updated horizons. |

The radius in each check is the recorded robot radius plus an **illustrative 0.02 m allowance per robot**. For a fixed pair the conclusion covers any point on either robot's old or incoming permitted path, including space granted ahead of its current position. It includes the endpoints. [Actual controls, interval bounds and the two fleet theorems](ThreeCirclesPermits.lean)

The Python observer exports the finite binary64 control coordinates, radii and interval endpoints as exact rationals. It suggests rational unit directions. Lean restricts each quadratic to the supplied parameter interval and checks a strict projection gap for every pair of pieces. De Casteljau interpolation keeps each projected curve within the range of its three projected controls. The proof bounds a disc's projection by its radius. Together these results establish swept-disc disjointness for every curve parameter in a linearly ordered field with an order-preserving rational embedding, including the usual mathematical interpretation over the reals. An insufficient direction set or a tangency gives no certificate. [Python extraction and direction search](scripts/export_permits.py)

## Scope of review

The Python-to-Lean boundary is the projection from controller state to the exported finite net, path pieces and permit endpoints. In particular, the latter use the return value of `PathCoordinate.locate` and the supervisor's stage-derived horizon. Equivalence to every command the executor could still follow, including braking or delayed delivery, is a separate obligation. The geometric checker runs offline. The two event proofs establish this example's swept separation under the supplied allowance. General preservation by every Python grant, release and rewrite, measured tracking error, scheduler fairness and physical completion remain open.
