# Who gets the floor when a request and a release arrive together?

B is waiting for ten cells held by C. A has driven a return trip and stopped at a workstation from which it needs the same cells. At the supervisor's next poll, C can release its reservation and A can request a second passage. Does B finish sooner if the supervisor chooses the next robot before reading A's request?

## Matched shuttle missions

The experiment retains the [five-job shuttle workload](recurring-requests.md). A and C make a second passage after turning back on their own aisles. B has one job. Each private turn has two 2.194 m straight legs. The outbound aisle centrelines are at 0, 1.800 and 2.405 m. All five candidate bypasses share a 0.95 m centreline segment. Vehicles start with a 25 mm lateral displacement and use Kanayama pose feedback with wheel limits throughout.

At 55.700 s the supervisor first observed **both** A at its return workstation and C at its reconnect point with the guide and both wheels stopped. The wheel samples resolve the two stops. A first had zero wheel speeds at 55.680 s in the 50/10 ms run and 55.685 s in the 25/5 ms run. C reached zero at 55.700 s under both clocks. The coincidence is at the supervisor's polling resolution.

All runs use newest-first service until C obtains its first grant, so B is still waiting at the same decision in every run. Only at C's first release does the experiment select either the oldest or the newest individually admissible request. Subsequent choices use newest-first in every arm. Granting either B or A requires the complete cell and guard cover and a valid Banker order. The runner retains B's original submission time across retries.

Three relative timings use identical paths and physical initial conditions. For the same-tick case the controller processes both measured stops immediately. For the early-request control the controller retains C's entire reservation for one extra supervisor tick after its measured stop. For the late-request control it delays delivery of A's request by one tick after A stops. At each timing, A's message enters the queue either before or after selection on the tick of its receipt. [Simulator adapter](cutoff_requests.py) · [Queue model and timing proofs](BypassQueue.lean)

## Results

Each “Either” entry covers both tested alternatives. All 24 combinations finished all five jobs. Times are seconds from fleet start. The step pairs give the supervisor and wheel update periods in milliseconds.

| A's receipt relative to C's release | Receipt on its tick | Rule at release | Next grant | B parked, 50/10 | B parked, 25/5 | Fleet parked, 50/10 | Fleet parked, 25/5 |
|---|---|---|---|---:|---:|---:|---:|
| One tick early | Either | Oldest | B | 86.190 | 86.210 | 145.780 | 145.730 |
| One tick early | Either | Newest | A | 147.940 | 147.935 | 147.940 | 147.935 |
| Same tick | Before choice | Newest | A | 147.890 | 147.910 | 147.890 | 147.910 |
| Same tick | After choice | Newest | B | 86.140 | 86.185 | 145.730 | 145.705 |
| Same tick | Either | Oldest | B | 86.140 | 86.185 | 145.730 | 145.705 |
| One tick late | Either | Either | B | 86.140 | 86.185 | 145.730 | 145.705 |

At equality, registering A before the decision made both A and B available. Newest-first granted A, and C's second job then also passed B. At 50/10 ms B obtained its grant at 117.450 s. Processing A's request after the decision left B as the only received candidate. B obtained its grant immediately at 55.700 s. That choice let B park 61.750 s earlier and the entire fleet park 2.160 s earlier. At 25/5 ms the respective improvements were 61.725 and 2.205 s. One tick to either side of equality, changing the order within the receipt tick left the grant unchanged.

## Independent replay

The archive stores the allocation, pending requests and Banker witnesses at every event, together with all native poses, wheel states and goal times. Eight distinct complete trajectory pairs account for the 24 trials. Runs with identical movement reference the same arrays by their SHA-256 digest. Independent reconstruction of the wheel trajectories gave a lower bound of 262.704 mm on clearance between the robot bodies, including between wheel updates. The tracking error stayed within 25.768 mm. Lean checked the Banker witnesses for 1,200 events with 56 distinct allocation inputs. [Replay results](verified-cutoff-requests.json) · [Lean certificates](CutoffRequestOrders.lean)

The simulator replay with the original fixed-plant controller reproduced every uncompressed byte after substitution of its controller identifier. [Recorded trials](cutoff_requests.json.gz) · [Independent replay](verify_cutoff_requests.py)

Run from the companion root with the documented pinned simulator and Python environment. The first command repeats the trials in the simulator. The independent replay reads the recorded trajectories with the Python standard library. [Environment and wheel model](README.md)

~~~bash
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl"
python bypass/cutoff_requests.py "$work/simulator" paper --output "$work/cutoff_requests.json.gz"
cmp "$work/cutoff_requests.json.gz" bypass/cutoff_requests.json.gz
python3 -B bypass/verify_cutoff_requests.py --lean "$work/CutoffRequestOrders.lean" > "$work/verified-cutoff-requests.json"
cmp "$work/CutoffRequestOrders.lean" bypass/CutoffRequestOrders.lean
cmp "$work/verified-cutoff-requests.json" bypass/verified-cutoff-requests.json
~~~
