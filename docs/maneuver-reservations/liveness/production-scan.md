# Restarting production arbitration after each grant

This follow-up starts from PR #74 revision
`18e4ff3652caeef88ef00e32553e3ba62afc6bb3`. That revision preserves the
`NetSupervisor` arbitration used in the original `749a1fa` companion. The
previously documented snapshot-scan caveat has a concrete reachable example.
The subsequent `735026c7c61fd66800cc28fc46dcbb44c71d79f7` controller-comparison
commit is incorporated before publication; it changes neither the production
arbiter nor this regression and formalization.

## Counterexample from the initial state

The regression builds the real `MMRSNet` with `MMRSNet.from_agvs`, including
`path_blocks`, `route_events`, and `_add_route`. Three synthetic 10-unit paths
have these resource intervals, with acquisition lookahead 1.0, grouped
acquisition, and gradual release:

| Robot | Resource intervals |
|---|---|
| B (0), oldest pending request | x on [2,3], then x,y on [3.5,4.5] |
| H (1), current holder | y on [2,3], then y,z on [3.5,4.5], then x on [7,8] |
| C (2), younger request | x on [2,3] |

The lookahead retains B's x and H's y across their respective adjacent resource
uses. All paths start and end privately. From the initial marking:

1. Publish initial horizons.
2. Move H to coordinate 1. Its first acquisition grants y.
3. Move B to coordinate 1. Its request for free x is refused by Banker; preserve
   this same `Request` object and queue position across the refusal.
4. Move H to 2.5 and C to 1, each within its previously published horizon.
5. The pending order is B,H,C. H and C are grantable; B is not.

The old scan grants H its z. At that intermediate marking B is now grantable.
Nevertheless, the scan proceeds to C, grants x to C, and leaves B waiting.

| Point | B grantable | Old scan | Restarted scan |
|---|---|---|---|
| Initial B,H,C arbitration | false | H receives z | H receives z |
| Immediately after H's grant | true | C receives x | B receives x |
| End of the arbitration call | depends on selected branch | B remains pending | C remains pending |

No actual release occurs in this prefix: the observed transitions are H's y
acquisition, H's z acquisition, and the final x acquisition. Every actual
transition is enabled, resource/stage-token invariants hold, the current
marking retains a Banker completion order, and all coordinate changes respect
published horizons. This is a reachable production resource/arbitration
example, not a geometric layout or wheel-dynamics run. It shows a scheduling
order violation, not a collision or an infinite starvation execution.

## Why a pure acquisition can change the answer

`MMRSNet.sequential_order` first computes a hypothetical `release_closure` for
every robot. After H acquires z, that closure can pass H's future releases of y
and z before its later x acquisition. Consequently, the tentative B grant has
a safe completion order although it did not before H's grant. An argument that
previous refusals cannot improve during an acquisition-only pass is therefore
invalid for this controller.

## Correction and regression

`NetSupervisor._grant_requests` now breaks out of its current `for` loop after
each successful `_fire` and immediate `_advance`. The enclosing `while` starts
a new scan from the oldest request in the resulting state. Cached refusals at
the unchanged current version can still be skipped; a firing increments the
version and makes older stamps stale.

For fixed finite routes, termination of this arbitration call is bounded by
the remaining acquisitions across all robots. Each successful grant consumes
one acquisition, even if `_advance` immediately appends a fresh request for the
same robot. Deletion and reinsertion place that successor behind the requests
already waiting. Queue length alone would not be a valid termination measure.

The regression in `tests/test_net_supervisor.py` observes a grant immediately
before deletion of the selected pending request. It records the current
ordered requests and their object identities, state version, full `grantable`
results, and selected identity. The conformance assertion checks that the
selected request is the first currently grantable entry. The observer uses
the production admission predicate and does not replace the scheduling loop.

The same fixture supplies a negative check on the former implementation and
a positive check on the corrected one: H,C becomes H,B. Request identity,
same-version refusal reuse, distinct later requests, token invariants and
horizon-respecting motion are checked where relevant. These are deterministic
functional checks, not throughput or physical waiting-time measurements.

From the repository root:

```bash
uv run --frozen python -m unittest tests.test_net_supervisor
uv run --frozen python -m unittest tests.test_route_bypass.NetHelpersTest.test_take_over_keeps_the_request_order_except_the_rerouted_robot
```

Validation on 12 December 2026: the new regression fails on the former scan
with the observed grant order H,C and passes after the correction with H,B.
All 14 supervisor tests and the request-order handover test pass. The liveness
Lean package builds all nine jobs; the audit covers 50 named results, with
only standard Lean axioms. Scoped Ruff checks pass for the runtime and test
files. No archived geometry, wheel-controller or timing campaign is rerun.

## Lean cache contract

`lean/SupervisorScan.lean` models cached refusals as optional version stamps.
Its contract states that a ticket stamped at the current version is actually
inadmissible. Stored versions must not lie in the future. The executable
cached selector returns both its choice/remainder and the updated refusal
cache; its projection agrees with `dispatch` under that contract.

Recording a real refusal preserves soundness at an unchanged version. A
strictly newer version than all stored stamps invalidates the old cache even
when admissibility changes arbitrarily. Each production grant is a separate
decision; its immediate `_advance` can perform further state changes before
the next decision starts.

Python's `checked_version = -1` corresponds to an initially absent cache stamp.
The correspondence is at scan-entry and stable remaining-queue boundaries.
Python stamps a request before testing it, so an eligible selected request can
temporarily have `checked_version == version` just before deletion. That is
not a cached refusal and must not be subjected to `CacheSound`; after deletion
it is absent from the pending-cache extraction. The pre-deletion observer
checks selection order, rather than asserting cache soundness at that transient
point.

The proof concerns the semantic selector/cache model. It does not mechanically
verify the Python interpreter, dictionary ordering, request-generation IDs,
or that every future code path updates `version` whenever any input to
`grantable` changes. The regression and code inspection connect the present
implementation to those explicit conditions. The existing liveness theorems
still require persistent tickets and observed admissibility recurrence.

The fair-selection connection can use production `grantable` directly: the
generic queue theorem accepts an arbitrary changing admission predicate.
Equivalence of the paper kernel's Banker implementation and the production
checker is a separate safety/refinement question.

## Scope

This change corrects request arbitration and documents its formal interface.
It preserves the new Codex geometry, stopped-offer, local/global-locking and
corridor work. It does not implement the executor-publication contract of
issue #75 or derive an admissibility-gap bound from Banker safety.
