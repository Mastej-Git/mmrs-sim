# Can returning shuttles pass the same waiting robot twice?

Three vehicles start on separate eastbound aisles. A and C each have two transport jobs, one on the outward journey and one on the way back. B has one job. All five proposed bypasses traverse the same 0.95 m straight section and need ten common half-metre cells. A and B make their first requests together. A receives the first grant by the fixed tie rule. C requests the cells while B is waiting. The question is whether A and C can physically return in time to make *fresh* requests that also pass B. [Earlier single-arrival experiment](late-requests.md)

## Two return routes, two service rules

The workstations lie at the ends of a 4.8 m straight. After rejoining at the far end, A and C each drive along a private straight, through two tangent-continuous quadratic arcs describing a U-turn, and back along a parallel private straight. Each vehicle turns into a lane 0.9 m farther from the common strip. The return workstation faces west. The two straights of each U-turn are 0.15 m each in the short layout and 3.30 m each in the long layout. Extending them adds 6.30 m to the private return. The shared curves, initial poses, first-job arrivals, wheels, staging stops and five-job workload are identical. Each proposed bypass has its own complete cell and guard cover. Both of C's bypasses also require the guard on B's nominal outbound stage.

The native fleet executes one continuous mission per robot. The wheel plants start with a 25 mm lateral offset and continue from their measured poses through every turn and stop. A granted ticket replaces one prospective straight with a quadratic B-spline, using the simulator's native spline builder, parameterization and motion update. The fixed-plant controller admits the replacement, retains its reservation through measured standstill at reconnection, and issues nominal stage grants for the private return. The robot stops at each stage boundary. There is no prescribed delay on the private turn. At the second workstation, a fresh ticket is issued only when the guide and both wheels are stopped and the measured centre is within the tracking allowance. The same vehicle then traverses the strip in the opposite direction.

The queue retains the submission time of each pending ticket. On each tick it processes releases and eligible nominal advances, registers new requests and tries all pending transfers against the same ownership and Banker state. It then admits the oldest or the newest individually admissible request. The only possible simultaneous initials, A and B, use the same A-before-B tie break under both rules. The common reservation permits at most one bypass grant per tick. The experiment supplies the workload and dispatch policy. The native fleet loop, robot profiles and wheel-feedback model are the same in all cases. [Wheel model](tracking.md)

## Measured outcomes

Times are seconds since the start of the fleet. “Return” is the interval from a shuttle's first release to its second request, identical for A and C within each run. “Passes” counts requests submitted strictly after B that received a grant before it. The initial tied grant to A is excluded. B's wait starts with its ticket at 5.20 s. Fleet completion requires all three robots to park with both wheels stopped within 5 mm of their destinations.

| Turn | Rule | Supervisor/wheel step (ms) | Return (s) | Passes | B grant (s) | B parked (s) | Fleet parked (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Short | Oldest | 50/10 | 9.100 | 0 | 28.800 | 59.240 | 145.680 |
| Short | Newest | 50/10 | 9.100 | 3 | 117.400 | 147.840 | 147.840 |
| Long | Oldest | 50/10 | 36.500 | 0 | 28.800 | 59.240 | 153.380 |
| Long | Newest | 50/10 | 36.500 | 1 | 55.700 | 86.140 | 145.680 |
| Short | Oldest | 25/5 | 9.000 | 0 | 28.800 | 59.285 | 145.630 |
| Short | Newest | 25/5 | 9.000 | 3 | 117.350 | 147.835 | 147.835 |
| Long | Oldest | 25/5 | 36.450 | 0 | 28.800 | 59.285 | 153.305 |
| Long | Newest | 25/5 | 36.450 | 1 | 55.675 | 86.160 | 145.630 |

At 50/10 ms, C's first bypass occupies the bundle for 26.90 s. The short turn takes A 9.10 s, so its second ticket is already pending when C releases. C in turn completes its own short turn before A's second release. Under newest-first B is passed by C's first ticket, A's second ticket, and C's second ticket. With the long turn A needs 36.50 s. At C's first release B is the only pending ticket and is served immediately. In all eight runs every job finishes. These finite missions test physical return and service opportunities. An infinite sequence of new jobs is an additional workload assumption. If an eligible shuttle submits on the release tick, the experimental controller registers it before selecting a ticket. In this order, equality of return and holding times is enough for the newest request to pass B. If selection occurs first, the shuttle must arrive strictly earlier. Lean checks both cases. [Queue proof](BypassQueue.lean)

A separate experiment tests equality at release and the two adjacent ticks on one fixed route. [Same-tick outcomes and matched controls](cutoff-requests.md)

## Replay

Run from the companion root with the documented pinned simulator and Python environment. The generator outputs full native and wheel trajectories, ticket timestamps, ownership, individually eligible choices, Banker witnesses and measured terminal stops. The geometry includes controls of every executed curve and the correspondence with the nominal stages. [Environment setup](README.md) · [Raw observations](recurring_requests.json.gz)

~~~bash
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl"
python bypass/recurring_requests.py "$work/simulator" paper --output "$work/recurring_requests.json.gz"
cmp "$work/recurring_requests.json.gz" bypass/recurring_requests.json.gz
~~~

The original fixed-plant implementation at revision 71ded634904e5ddcea87e9eb88cf037d886869df produced identical uncompressed observations apart from its top-level controller identifier. [Generator](recurring_requests.py) · [Independent replay](verify_recurring_requests.py)

The independent replay reconstructs the physical motion, the set of individually admissible tickets and the order chosen at every grant. Across all eight missions the minimum verified clearance between robot bodies was 257.704 mm. The generated Lean file checks the Banker orders at 384 event snapshots with 88 distinct allocation inputs. [Replay results](verified-recurring-requests.json) · [Lean certificates](RecurringRequestOrders.lean)

~~~bash
python3 -B bypass/verify_recurring_requests.py --lean "$work/RecurringRequestOrders.lean" > "$work/verified-recurring-requests.json"
cmp "$work/RecurringRequestOrders.lean" bypass/RecurringRequestOrders.lean
cmp "$work/verified-recurring-requests.json" bypass/verified-recurring-requests.json
~~~
