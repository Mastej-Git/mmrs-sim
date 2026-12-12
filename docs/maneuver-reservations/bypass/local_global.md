# Two local bypasses or one fleet-wide lock

Two stopped shuttles receive simultaneous bypass offers. A always turns north. B turns towards A in one layout and away from A in the other. The reflection preserves B’s endpoints, path length and goals. When B turns towards A the two centre paths coincide for 0.50 m and their reservations share eight floor cells. When B turns away the whole reservations are disjoint. The same two supplied curves, stop rule, wheel plant, service order and Banker check are used in each pair of policy runs. [Geometry and driver](local_global.py) · [Plan views and measured timelines](../paper/figures/local-global.pdf)

The **local** policy requests its normal cover. The **global** policy requests that same cover plus one capacity-one token common to all maneuvers. Both obtain their tokens and check the post-grant Banker order in a single transfer. The fleet-wide token is released at the measured stopped rejoin. It never enters a nominal stage or a future nominal claim. These fixtures have private nominal stages. Each bypass reserves its own rejoin guard, and the geometric check finds no foreign nominal stage intersected by either bypass.

## Results

Times are seconds since fleet start. The pairs in the table give results at 50/10 ms and 25/5 ms supervisor/wheel steps. Both robots requested at 5.15 s. Each reported goal requires standstill within 5 mm of the endpoint. The last column measures physical centre translation while **both maneuver permissions are active**. The integrating wheel speeds are constant throughout each wheel substep, so a moving centre is exactly one whose mean wheel speed is nonzero during that substep.

| Floor cells | Policy | Order | A parked (s) | B parked (s) | Fleet parked (s) | Concurrent bypass translation (s) |
|---|---|---|---:|---:|---:|---:|
| Eight shared | Local or global | A first | 30.640 / 30.675 | 57.000 / 57.040 | 57.000 / 57.040 | 0 / 0 |
| Eight shared | Local or global | B first | 48.290 / 48.325 | 39.350 / 39.390 | 48.290 / 48.325 | 0 / 0 |
| Disjoint | Local | Either | 30.640 / 30.675 | 39.350 / 39.390 | 39.350 / 39.390 | 17.640 / 17.645 |
| Disjoint | Global | A first | 30.640 / 30.675 | 57.000 / 57.040 | 57.000 / 57.040 | 0 / 0 |
| Disjoint | Global | B first | 48.290 / 48.325 | 39.350 / 39.390 | 48.290 / 48.325 | 0 / 0 |

With disjoint reservations the local policy granted both at 5.15 s. Both released at 22.80 s, giving 17.650 s of simultaneous permission at either resolution. The fleet-wide lock made the second robot wait 17.650 s. B’s goal lies two metres beyond A’s, so the resulting change in fleet completion depends on which robot moves first. On shared floor, adding the global token produced exactly the same physical and guide trajectories in each paired run. [Full per-robot measurements](local_global_verified.json)

The independent replay bounded body clearance below by 1.056285 m and centre deviation from the authorised guide above by 11.509 mm across all wheel integrations. Wheel integration starts at the offer. Each wheel pair is at rest and each physical centre is initialised 10 mm laterally from its stopped guide. The approach to the workstation uses the native simulator. A Kanayama controller follows the two supplied linked Bézier guides after the offer, with no slip and ideal rate-limited wheel actuation. This is the paper’s stopped-entry admission experiment on the revised simulator. The native moving-rewrite routine selects and smooths its own candidates in the separate corridor comparison. [Physical motion assumptions](tracking.md)

## Reproduction

From the publication companion root, use the Python environment described in the [workstation instructions](README.md) and a clean checkout of simulator commit `3a345497fcec3e435fb3a0a84a4f02225c8d2054`. Set `sim` to that checkout and `py` to the environment’s Python interpreter.

~~~bash
work=$(mktemp -d)
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl"
"$py" -B bypass/local_global.py "$sim" --output "$work/local_global.json.gz"
cmp "$work/local_global.json.gz" bypass/local_global.json.gz
python3 -B bypass/local_global_verify.py "$work/local_global.json.gz" --lean "$work/local_global_orders.lean" > "$work/verified.json"
cmp "$work/verified.json" bypass/local_global_verified.json
cmp "$work/local_global_orders.lean" bypass/local_global_orders.lean
python3 -B -m unittest discover -s bypass -p 'test_local_global.py'
lean +leanprover/lean4:v4.28.0 -o "$work/PublicBankerOrders.olean" bypass/PublicBankerOrders.lean
LEAN_PATH="$work" lean +leanprover/lean4:v4.28.0 "$work/local_global_orders.lean"
"$py" paper/figures/local-global.py --data "$work/local_global.json.gz" --summary "$work/verified.json" --output "$work/local-global.pdf"
cmp "$work/local-global.pdf" paper/figures/local-global.pdf
~~~

The standard-library replay reconstructs the resource covers, actual owners, claims, times of grant and measured release, trajectories and terminal states. The Lean kernel checks the Banker witnesses in 204 recorded events comprising 33 distinct allocation inputs. [Replay](local_global_verify.py) · [Lean certificate](local_global_orders.lean) · [Fault-injection tests](test_local_global.py)
