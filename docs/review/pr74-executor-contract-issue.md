# Synchronize route and horizon publication and verify executor containment in certified permits

> Prepared issue for Mastej-Git/mmrs-sim. Publication is pending authenticated access to the upstream tracker; this document is not a created issue.

## Problem and scope

PR #74 certifies separation of exported old/new motion permissions. The exporter derives permission endpoints from the supervisor's stage, while motion consumes the AGV's mutable path, coordinate mapping and `horizon_s`. During a route rewrite these representations can temporarily describe different states.

The current sequential `step_all()` synchronizes them before motion. **This issue reports a publication/API consistency gap and a missing execution-to-certificate contract, not a demonstrated collision in the stock simulator.** We should make the publication boundary explicit, prevent motion through an unpublished combination, and connect certified geometry to the permits actually available to the executor.

Related: #74, #72 and #10.

## Current baseline and evidence

Rechecked against upstream [`31d5c15`](https://github.com/Mastej-Git/mmrs-sim/commit/31d5c1541735beeec57b5bbb35cafcefd47428ab), including the TurtleBot4 profiles, arbitrary-degree Bézier support and arc-length-coordinate changes:

- [`RouteBypass.commit()`](https://github.com/Mastej-Git/mmrs-sim/blob/31d5c1541735beeec57b5bbb35cafcefd47428ab/control/RouteBypass.py) replaces the bypassing robot's path and coordinate mapping, installs the new net and calls `take_over()`. It does not publish the new executor horizon.
- [`NetSupervisor._apply()`](https://github.com/Mastej-Git/mmrs-sim/blob/31d5c1541735beeec57b5bbb35cafcefd47428ab/control/NetSupervisor.py) publishes `horizon_s`, status and resource fields.
- [`StageTransitionControl.step_all()`](https://github.com/Mastej-Git/mmrs-sim/blob/31d5c1541735beeec57b5bbb35cafcefd47428ab/control/StageTransitionControl.py) calls another supervisor `update()` after successful bypasses, before any `AGV.step()`.
- [`AGV.step()`](https://github.com/Mastej-Git/mmrs-sim/blob/31d5c1541735beeec57b5bbb35cafcefd47428ab/control/AGV.py) hard-clamps displacement to `max(0, horizon_s - s)` and advances through `coord.locate(s + distance)`.

The existing [corridor regression fixture](https://github.com/Mastej-Git/mmrs-sim/blob/31d5c1541735beeec57b5bbb35cafcefd47428ab/tests/test_route_bypass.py) reproduces the boundary on the latest code. With the locked dependencies and a 0.05 s step, robot 0 rewrites at tick 158 (7.90 s):

| Observation | Supervisor horizon | Executor `horizon_s` |
|---|---:|---:|
| Before `commit()` | 7.386606920587503 | 7.386606920587503 |
| Immediately after `commit()` | infinity | 7.386606920587503 |
| Before the next plant step | infinity | infinity |

The intermediate executor contains a new path/coordinate and an old horizon scalar. The ordinary orchestrator repairs it before motion. This fixture uses an explicit synthetic test profile, not a hardware validation run.

The original PR revision `94e9907` showed the same ordering in the old three-circle scene: the horizon changed from 6.825140638005641 to 7.262172595545677 inside `commit()`, with publication deferred until the next `update()`. Those old event times and geometry must not be attributed to the newly scaled TurtleBot4 scene. In current upstream, the stock `three_circles.yaml` completes without a rewrite; use a documented rewrite regression fixture for this issue.

## Minimal reproduction on the current baseline

Run from the repository root:

```bash
uv run --frozen python - <<'PY'
from unittest.mock import patch

from control.AGV import AGV
from control.StageTransitionControl import ControlMethod
from tests.test_route_bypass import corridor

sup = corridor(ControlMethod.DYNAMIC)
original_commit = sup.bypass.commit
original_step = AGV.step
events = []
mismatches = []
pending = False

def snapshot(phase):
    print({
        "tick": tick,
        "phase": phase,
        "robots": [
            (r.id, sup.net_supervisor.horizon(r.id), r.horizon_s)
            for r in sup.agvs
        ],
    })

def observe_commit(candidate):
    global pending
    snapshot("before_commit")
    original_commit(candidate)
    snapshot("after_commit")
    events.append((tick, candidate.robot_id))
    pending = True

def observe_step(robot, dt):
    global pending
    if pending:
        snapshot("before_first_plant_step")
        pending = False
    expected = sup.net_supervisor.horizon(robot.id)
    if robot.horizon_s != expected:
        mismatches.append((tick, robot.id, robot.horizon_s, expected))
    return original_step(robot, dt)

with patch.object(sup.bypass, "commit", observe_commit), \
     patch.object(AGV, "step", observe_step):
    for tick in range(4000):
        sup.step_all(0.05)
        if events:
            break

print({"rewrites": events, "pre_motion_mismatches": mismatches})
assert events, "The regression fixture did not exercise a rewrite."
assert not mismatches, "Motion consumed a stale executor horizon."
PY
```

This diagnostic discovers the actual event and verifies the current orchestration. It is not a proof of geometric containment; equality of scalar horizons alone is insufficient.

## Required contract

Let `Certified_i` be the union of old and incoming swept-disc permissions checked for robot `i`. The current checker establishes pairwise disjointness for its exported event configurations. The missing execution obligation is:

```text
for every time covered by the active certificate:
    OccupiedActual_i(time) is a subset of Certified_i
```

A coherent permit must associate:

- route identity/revision and curve geometry;
- the corresponding coordinate mapping and endpoint, including route end;
- the execution state from which it applies;
- physical footprint and the explicitly stated allowance.

Two equal horizon scalars can refer to different curves after a rewrite. A smaller executor permit may be safe without being equal to the certified one; the fundamental requirement is containment.

## Proposed implementation

1. **Introduce a publication-only operation.** Publish a coherent path/coordinate/horizon and related executor state. Either `commit()` returns with that state coherent, or the unpublished transaction is explicit and motion through it is rejected. Under the current sequential execution model, document the zero-motion transaction boundary.

   Keep publication separate from firing grants and releases. Calling the entire `update()` inside `commit()` just to synchronize fields would also change scheduling and the event observed by the certificate exporter.

2. **Make active permit identity inspectable.** Use a small immutable permit record or an equivalent route-revision invariant. Coordinated execution should reject an unpublished or mismatched route/permit combination. Preserve explicit standalone and `NO_COLLISION` behavior.

3. **Export the effective handover.** Capture the outgoing and incoming effective permits at the documented publication boundary, and validate their relation to the supervisor state. Preserve all old/old, old/new, new/old and new/new geometric checks. Do not retain earlier permissions beyond a proved cancellation boundary, or omit permissions that remain executable.

4. **Connect movement to those intervals.** State and verify the precondition that the robot starts inside its permission. Show that the bounded `AGV.step()` remains in it, including finite horizons, route end and crossing curve boundaries. A zero remaining distance cannot repair a robot already beyond a newly shortened horizon.

5. **Use the latest geometry and profile semantics.** `PathCoordinate` now uses `ArcLength` tables and their inverse; the old linear-in-parameter description is obsolete. State numerical/table/inversion assumptions and error bounds separately from exact rational certificate checks. Distinguish `radius`, `safety_radius` and any certificate allowance. The current Lean geometric checker is quadratic: unsupported degrees must fail explicitly until a proved extension is available.

## Validation and acceptance criteria

- [ ] Every published coordinated permit consistently identifies its path, coordinate mapping and motion bound.
- [ ] Direct execution cannot consume a half-published route/permit combination.
- [ ] Normal `step_all()` scheduling is preserved; publication alone does not fire extra resource transitions.
- [ ] Regression coverage includes rewrite publication, grants, finite/infinite horizons, curve boundaries, reset and multiple changes within a control phase.
- [ ] A deliberate stale route/permit injection is rejected or conservatively handled before motion.
- [ ] Checks cover effective permit identity and geometric containment, not only scalar equality.
- [ ] Exported before/after permissions correspond to the documented publication events.
- [ ] Fixtures reproduce on the synchronized runtime; scenario/profile provenance, event times and radius conventions are explicit.
- [ ] Existing Lean separation results remain valid, with unsupported geometries rejected rather than approximated without a proof.
- [ ] A Lean execution/abstraction contract records the synchronization and containment obligations and distinguishes proved results from Python extraction and numerical assumptions.
- [ ] Documentation distinguishes certificates for particular event configurations from a general preservation theorem for all controller executions.

## Boundaries of this issue

Synchronizing #74 and migrating its regression fixtures does **not** close the executor contract above.

The simulator's hard displacement clamp is part of its execution semantics. A physical executor needs a separate model of command delivery, still-live commands, stopping distance and tracking error. A configured profile tolerance or an illustrative certificate allowance is not, by itself, a measured guarantee. Old/new unions cover delayed switching only when all still-executable motion remains within their certified union.
