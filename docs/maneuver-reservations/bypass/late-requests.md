# Can a later bypass request overtake a waiting robot?

Robots A and B make the same competing requests as in the paired-bypass experiment. Robot C asks for their shared floor while A is traversing it and B is waiting. The comparison varies only the order in which the pending requests are reconsidered. All three robots reach their goals with either rule. At 50/10 ms, giving C priority adds 24.10 s to B's wait and to its arrival time. When C asks after B has obtained the reservation, both priority rules produce the same motions. [Two-robot reference](dual-bypass.md)

## Floor layout and offers

A and B use the existing eastbound aisles at y = 0 and 1.8 m. C travels east along a third aisle at y = 2.4 m. All three approach their service stops at x = 0 m from x = −1 m. C's proposed detour bends 1.5 m toward the shared floor, returns to its own aisle at x = 4.25 m and continues to its goal at x = 6 m. A's and B's detours, nominal routes and goals are unchanged. The three centre paths meet at (1.5, 0.9) m to floating-point precision. Each reservation includes all eight half-metre cells common to A's and B's bypasses, indexed by {1, 2, 3, 4} × {1, 2}. C also requires B's nominal reconnect-stage guard because it must cross B's aisle. There are no nominal stage conflicts among the three parallel routes.

A and B submit their stopped requests at 5.15 s after a 0.50 s service dwell. With C's request at 10.15 s, both B and C initially find shared cells owned by A. Once A releases them, either request passes the availability and Banker checks. The oldest-first rule processes pending requests in order of original submission. The newest-first rule reverses that order. Both use the same fixed A-before-B tie break for the simultaneous submissions. Refused requests keep their original timestamps and are tried once per supervisor tick. Each grant remains effective until the robot has rejoined. In the timing control C asks at 26.15 s, when B already holds the cells.

This experiment runs the paper's reservation supervisor inside the simulator's native fleet update. The harness supplies the candidate detours and selects their retry order. It retains the two-robot experiment's ideal approach, native path generator, motion profiles and vehicle dimensions. In wheel-feedback runs, a 25 mm lateral offset is introduced at the A/B offer for each robot. The wheel-limited tracker thereafter supplies measured poses and stopping confirmations to the supervisor. A wheel arrival requires standstill within 5 mm of the destination. [Tracking assumptions](tracking.md)

## All 16 runs

Times are seconds from the start of the fleet. B's wait runs from its first request until it obtains the cells. The fleet finishes when the last robot arrives in an ideal run or parks in a wheel run. Clock values give supervisor and, where applicable, wheel-integration steps in milliseconds. “During” and “after” refer to C asking while B is queued or after B has been served.

| C asks | Order | Motion | Step (ms) | B grant | B wait | B goal | C grant | Last goal |
|---|---|---|---:|---:|---:|---:|---:|---:|
| During | Oldest | Ideal | 50 | 22.750 | 17.600 | 56.800 | 42.600 | 74.750 |
| During | Oldest | Wheels | 50/10 | 22.800 | 17.650 | 57.000 | 42.750 | 75.140 |
| During | Oldest | Ideal | 25 | 22.775 | 17.625 | 56.950 | 42.700 | 74.975 |
| During | Oldest | Wheels | 25/5 | 22.800 | 17.650 | 57.040 | 42.775 | 75.125 |
| During | Newest | Ideal | 50 | 46.750 | 41.600 | 80.800 | 22.750 | 80.800 |
| During | Newest | Wheels | 50/10 | 46.900 | 41.750 | 81.100 | 22.800 | 81.100 |
| During | Newest | Ideal | 25 | 46.825 | 41.675 | 81.000 | 22.775 | 81.000 |
| During | Newest | Wheels | 25/5 | 46.875 | 41.725 | 81.115 | 22.800 | 81.115 |
| After | Oldest | Ideal | 50 | 22.750 | 17.600 | 56.800 | 42.600 | 74.750 |
| After | Oldest | Wheels | 50/10 | 22.800 | 17.650 | 57.000 | 42.750 | 75.140 |
| After | Oldest | Ideal | 25 | 22.775 | 17.625 | 56.950 | 42.700 | 74.975 |
| After | Oldest | Wheels | 25/5 | 22.800 | 17.650 | 57.040 | 42.775 | 75.125 |
| After | Newest | Ideal | 50 | 22.750 | 17.600 | 56.800 | 42.600 | 74.750 |
| After | Newest | Wheels | 50/10 | 22.800 | 17.650 | 57.000 | 42.750 | 75.140 |
| After | Newest | Ideal | 25 | 22.775 | 17.625 | 56.950 | 42.700 | 74.975 |
| After | Newest | Wheels | 25/5 | 22.800 | 17.650 | 57.040 | 42.775 | 75.125 |

When C overtakes B in the 50/10 ms run, B waits 41.75 s. Under oldest-first it waits 17.65 s. In the latter case C remains at the workstation after B releases the maneuver cells at 40.45 s. C can depart at 42.75 s, when B also releases the guard on its reconnect stage. Processing the frees and the next grants on the same tick avoids introducing an extra sample of delay.

There were zero simulator contacts. Across the wheel-feedback runs, independent replay gives at least 165.067 mm between the bodies, including between updates. Each centre stayed within 29.196 mm of its permitted guide throughout the wheel integration (50 mm tracking allowance). The recorded data cover one later arriving request per run. Indefinite postponement would require an unending supply of admissible later requests and a policy that continues to select them at release.

The stock simulator scans ordinary stage requests in their insertion order and can skip a request whose resources or Banker check prevent a grant. Here the two priority rules arbitrate complete bypasses supplied by the experiment. At A's release, the independent checker reconstructs the common allocation and tests both possible transfers from that same state. Lean checks the recorded Banker orders in all 336 allocation snapshots. Its separate queue proof covers one-shot jobs, a finite number of overtakes and recurring jobs from alternating requesters. Applying that last case to a physical robot requires a new job that brings it back to the shared floor before the next release. [Pinned nominal supervisor](https://github.com/Mastej-Git/mmrs-sim/blob/31d5c1541735beeec57b5bbb35cafcefd47428ab/control/NetSupervisor.py#L66-L99) · [Queue proof](BypassQueue.lean)

## Reproduce the comparison

Use the pinned simulator at `31d5c1541735beeec57b5bbb35cafcefd47428ab` and the Python environment described in the companion. From the companion root, with the environment active and `$work/simulator` pointing to that checkout, run the following. [Environment setup](README.md)

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl"
python -B bypass/late_requests.py "$work/simulator" paper --output "$work/late_requests.json.gz"
python -B bypass/verify_late_requests.py "$work/late_requests.json.gz" --lean "$work/LateRequestOrders.lean" > "$work/verified-late-requests.json"
cmp "$work/verified-late-requests.json" bypass/verified-late-requests.json
cmp "$work/LateRequestOrders.lean" bypass/LateRequestOrders.lean
~~~

A clean public rerun reproduced the compressed observations byte-for-byte. The original paper controller produced identical JSON after substituting its single provenance identifier. Each record contains offers, grants, releases, first-refusal blockers, retry counts, native references, allocation witnesses and, where applicable, both wheel speeds and measured poses of each vehicle. [Recorded runs](late_requests.json.gz) · [Independent results](verified-late-requests.json) · [Finite Banker certificate](LateRequestOrders.lean)
