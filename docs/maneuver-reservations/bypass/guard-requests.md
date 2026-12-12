# When all bypass cells are free but reconnection is blocked

A has returned to its workstation. Its next bypass needs 36 floor cells, all free. A must also reserve the nominal stage on which it will rejoin its route. C owns that stage’s guard because C's bypass runs along 0.650 m of the nominal stage. This experiment asks when A can depart and whether B, which requests later, can be served first.

## Geometry and control

A and B use the outward and return shuttle geometry from the earlier comparison. A has two jobs and drives a U-turn between them. B and C each have one job. All four offers are generated with the simulator's quadratic B-spline routine. A's second bypass and B's bypass share 11 cells. C's bypass needs 33 cells, disjoint from both. The straight middle piece of C's curve runs from x = 2.075 to 2.725 m at y = −0.900 m, directly on A's nominal return stage. The reservation therefore includes that stage’s guard. In the control, C’s bypass is reflected about its nominal centreline y = −2.500 m. Its length stays the same and it clears the guarded stage. [Offers and workstation routes](guard_requests.py)

All vehicles start with a 25 mm lateral displacement. The driver runs the native fleet loop in simulator revision 3a345497fcec3e435fb3a0a84a4f02225c8d2054. The paper's controller admits the supplied curves and requires measured standstill at stage transfers. Wheel commands come from Kanayama pose feedback on the linked Bézier centre path. This trial uses the same wheel plant as the earlier shuttle study. The paired feedback study repeats immediate dispatch on the native smoothed reference with both laws. [Matched wheel trials](feedback.md) [Wheel model](tracking.md)

During dispatch the controller checks each pending request against full ownership and the Banker test. Two priority rules consider only requests passing both checks. One serves the earliest original receipt. The other serves the ticket that first passed both checks while pending, using receipt time to break ties. At each supervisor tick we measure that first eligibility independently of whether a grant is issued.

Immediate dispatch serves the highest-ranked eligible request on every tick. A separate batching treatment defers decisions on A’s return and B’s request while C's bypass is active, then compares them when C releases. The workload releases C at its workstation at 30.000 s and B at 52.000 s. A requests on its measured return stop. These prescribed release times give B an eligible opportunity before C releases the stage guard. The batch is deliberate. Comparing the rules at a common decision requires keeping B in the queue until A becomes eligible too.

## Results

Times below are seconds since fleet start. Paired values refer to 50/10 ms and 25/5 ms supervisor/wheel steps. **Both** groups two separately executed priority rules that produced the same results. Each row represents a pair of clock resolutions for each rule shown.

| C's bypass | Dispatch | Priority | First of A's return and B (grant time) | B parked | Fleet parked |
|---|---|---|---|---|---|
| Guards A’s return | Immediate | Both | B, 52.000 / 52.000 | 82.440 / 82.485 | 109.080 / 109.055 |
| Guards A’s return | At C’s release | Receipt | A, 57.650 / 57.675 | 116.890 / 116.935 | 116.890 / 116.935 |
| Guards A’s return | At C’s release | First eligibility | B, 57.650 / 57.675 | 88.090 / 88.160 | 114.730 / 114.730 |
| Clears A’s return | Immediate | Both | A, 37.900 / 37.800 | 97.140 / 97.060 | 97.140 / 97.060 |
| Clears A’s return | At C’s release | Both | A, 57.650 / 57.675 | 116.890 / 116.935 | 116.890 / 116.935 |

At the 50 ms supervisor step, A’s request arrived at 37.900 s. Only C’s ownership of A’s stage guard prevented admission. Under immediate dispatch B entered at 52.000 s. Its own reservation then kept A waiting past C's release until B released at 75.600 s. Under batched dispatch B had acquired nothing when C released. A first passed admission at 57.650 s and B had already passed at 52.000 s. Ranking by receipt then gave A the cells. Ranking by first eligibility gave B the cells and moved B’s arrival forward by 28.800 s. Immediate dispatch had already served B under either ranking.

All four jobs finished in each of the 16 trials. The independent replay gave a minimum lower bound of 1,259.877 mm on clearance between robot bodies throughout the wheel integrations, and an upper bound of 25.768 mm on centre deviation from the authorised guide curve. Lean checked Banker witnesses for 664 event snapshots with 46 distinct allocation inputs. [Checked measurements](verified-guard-requests.json) · [Lean witnesses](GuardRequestOrders.lean)

## Reproduction

From the companion root, use the Python environment described in the review guide. The guard experiment uses the simulator revision below. The earlier experiments retain their respective pins. The archive stores every event and wheel sample and shares identical complete trajectories among runs. The public controller and original fixed-plant implementation reproduced the same 68,699,100 uncompressed bytes after normalizing the recorded controller identifier. [Recorded trials](guard_requests.json.gz) · [Independent replay](verify_guard_requests.py)

~~~bash
work=$(mktemp -d)
git clone https://github.com/Mastej-Git/mmrs-sim.git "$work/simulator"
git -C "$work/simulator" checkout --detach 3a345497fcec3e435fb3a0a84a4f02225c8d2054
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl"
python bypass/guard_requests.py "$work/simulator" paper --output "$work/guard_requests.json.gz"
cmp "$work/guard_requests.json.gz" bypass/guard_requests.json.gz
python3 -B bypass/verify_guard_requests.py --lean "$work/GuardRequestOrders.lean" > "$work/verified-guard-requests.json"
cmp "$work/GuardRequestOrders.lean" bypass/GuardRequestOrders.lean
cmp "$work/verified-guard-requests.json" bypass/verified-guard-requests.json
~~~
