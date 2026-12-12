# Two bypass requests for the same floor space

Two robots can each reach a local detour from a service stop. Can the supervisor keep both requests alive when the detours use the same floor cells? In this fixture, the first request obtained all eight shared cells. The other robot stayed at its stop until the first rejoined its route. Both then finished. Reversing the request order reversed which robot waited. Giving priority to the robot with the longer route after rejoining shortened the last arrival by 8.71 s in the 50/10 ms wheel-feedback run.

## Physical setting

Robots A and B travel east on parallel aisles at y = 0 and y = 1.8 m. Both start at x = −1 m, stop at a workstation at x = 0 m and dwell for 0.50 s. Each proposed detour starts there, rejoins its original aisle at x = 3.35 m and leaves the rest of the route intact. Both routes have a stage boundary at x = 3.8 m. A's goal lies at x = 5 m and B's at x = 7 m. The different remaining distances make it possible to measure the cost of making either robot wait.

The simulator constructs each detour from five linked quadratic Bézier pieces with a 0.90 m lateral offset. A always bends north. In the shared-cell setting, B bends south. The centre paths coincide for a full half metre, from (1.25, 0.90) to (1.75, 0.90) m. In the control, B bends north. This reflection about B's nominal aisle preserves its bypass length, departure, reconnect and goal. Both robots can then take physically separate detours.

The model covers each swept path with closed 0.5 m square cells, allowing a body radius of 0.17 m and a centre tracking error of 0.05 m. Five rounds of exact rational Bézier subdivision enclose the curve. Box coordinates and the inflated radius are rounded outwards to micrometres. A cell with index (i, j) has lower-left corner (0.5i, 0.5j) m. A's cover contains 24 cells. B's contains 21 when it turns towards A and 20 when it turns away. The eight common indices in the first case are all pairs in {1, 2, 3, 4} × {1, 2}. The control has no common indices. The two reconnect stages have distinct guards. Neither bypass intersects the other robot's nominal stages, so a shared cell is the only resource that can block the second request.

## Scheduling and motion

The driver supplies both proposals on the same supervisor tick at 5.15 s. It fixes their geometry before the run so either order receives identical paths. Within the tick, the supervisor evaluates one complete reservation followed by the other. Each accepted transfer must pass the fixed plant's Banker test for a sequential completion order. If a needed cell already has another owner, admission fails before this test. The denied robot keeps its previous permission and resubmits the same complete request every tick. On later ticks the driver processes a stopped reconnect and releases the maneuver cells before considering pending requests. Once admitted, the robot follows its installed detour to its own reconnect.

The simulator supplies the route builder, path coordinates, motion profile, vehicle steps and contact monitor. The paper's executable supervisor controls the motion horizons and reservations inside the simulator loop. This fixture supplies the candidates and retry policy. It tests admission and execution under the paper supervisor. The simulator's autonomous bypass selector and stock Petri-net admission policy are separate from this comparison.

The ideal runs follow the native path coordinate. In the wheel-feedback runs, both simulated robots reach their workstations on the native reference. At the offer, two separate differential drives start at rest 25 mm to the left of their own entry tangents. From then on they track the live references with the Kanayama-type feedback law and the TurtleBot 4 wheel, acceleration and yaw limits. The reference must reach the reconnect at zero speed. Releasing the cells also requires both measured wheels to be stopped and the measured centre to be within 50 mm of the reconnect. Subsequent stage transfers have the same acknowledgement. A wheel-feedback arrival requires stopped wheels within 5 mm of the original goal. The contact monitor reads the simulated wheel-driven centres at each native tick. Wheel states are additionally recorded at every physical substep. The controller used here is the companion's tracking surrogate. Samson tracking is a separate experiment. [Tracking model and vehicle limits](tracking.md)

## All sixteen runs

Times are seconds from the common start. In the order column, AB means A's request is processed first. The clock column gives the native update period and, for the wheel runs, the physical substep in milliseconds. “Second grant” is the time the later request in that order was admitted. Goal times are native arrivals for ideal runs and measured stops for wheel runs.

| Cells | Order | Motion | Clock (ms) | Second grant (s) | A at goal (s) | B at goal (s) |
|---|---|---|---:|---:|---:|---:|
| Shared | AB | Ideal | 50 | 22.750 | 30.500 | 56.800 |
| Shared | BA | Ideal | 50 | 22.750 | 48.100 | 39.200 |
| Shared | AB | Wheels | 50/10 | 22.800 | 30.640 | 57.000 |
| Shared | BA | Wheels | 50/10 | 22.800 | 48.290 | 39.350 |
| Shared | AB | Ideal | 25 | 22.775 | 30.600 | 56.950 |
| Shared | BA | Ideal | 25 | 22.775 | 48.225 | 39.325 |
| Shared | AB | Wheels | 25/5 | 22.800 | 30.675 | 57.040 |
| Shared | BA | Wheels | 25/5 | 22.800 | 48.325 | 39.390 |
| Disjoint | AB | Ideal | 50 | 5.150 | 30.500 | 39.200 |
| Disjoint | BA | Ideal | 50 | 5.150 | 30.500 | 39.200 |
| Disjoint | AB | Wheels | 50/10 | 5.150 | 30.640 | 39.350 |
| Disjoint | BA | Wheels | 50/10 | 5.150 | 30.640 | 39.350 |
| Disjoint | AB | Ideal | 25 | 5.150 | 30.600 | 39.325 |
| Disjoint | BA | Ideal | 25 | 5.150 | 30.600 | 39.325 |
| Disjoint | AB | Wheels | 25/5 | 5.150 | 30.675 | 39.390 |
| Disjoint | BA | Wheels | 25/5 | 5.150 | 30.675 | 39.390 |

Both wheel-feedback resolutions gave the same 17.65 s admission delay when the cells were shared. Turning B away removed the delay in both orders. All 16 runs reached both goals with zero contacts in the native monitor. Each row represents one deterministic run. These outcomes depend on a persistent second request, release upon measured reconnection, and eventual service in this two-robot fixture. More robots, new intervening requests or tracking errors beyond the reserved tube raise separate progress and safety questions.

The independent wheel replay bounds body clearance throughout each physical substep. At 50/10 ms its lower bounds are 1.082 m with A first, 1.045 m with B first, and 1.457 m for the disjoint control. At 25/5 ms they are 1.083, 1.045 and 1.458 m respectively. The maximum tracking-error bound across these runs is 26.283 mm. A further diagnostic overlays A's first-served trajectory from one shared-cell run with B's first-served trajectory from the other, aligned at the common offer. At 12.26 s the two 170 mm radius discs would overlap by at least 339.990 mm. This constructed simultaneous traversal shows why the waiting reservation matters. Every executed shared-cell run used the supervisor's serial grants.

## Replay and inspect the evidence

Use the simulator checkout at `31d5c1541735beeec57b5bbb35cafcefd47428ab` and the Python environment specified in the workstation instructions. Run from the companion root with that environment active. The argument `paper` selects the bundled fixed-plant implementation. [Environment setup](README.md)

~~~bash
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl"
python bypass/dual_bypass.py "$work/simulator" paper --output "$work/dual_bypass.json.gz"
cmp "$work/dual_bypass.json.gz" bypass/dual_bypass.json.gz
python3 -B bypass/verify_dual_bypass.py "$work/dual_bypass.json.gz" \
    --lean "$work/DualBypassOrders.lean" > "$work/verified-dual-bypass.json"
cmp "$work/verified-dual-bypass.json" bypass/verified-dual-bypass.json
cmp "$work/DualBypassOrders.lean" bypass/DualBypassOrders.lean
python3 -B -m unittest discover -s bypass -p 'test_dual_bypass.py'
~~~

The archive records the simulator revision, controller source hash, nominal stages, revised paths, both complete requests and their geometric certificates. Each event gives the owner of every held token, the claims and an explicit Banker witness for its recorded state. The first refusal lists its blocking cells. Repeated denials are counted, and the successful grant records its attempt number. The native trace contains the reference pose, path coordinate, speed, horizon and Bézier parameter. The physical trace pairs the generated reference with both measured poses and wheel speeds at each substep. Rerunning the same 16 configurations with the original fixed-plant implementation at `71ded634904e5ddcea87e9eb88cf037d886869df` reproduced every field except the controller identifier. [Recorded runs](dual_bypass.json.gz) · [Independent replay checker](verify_dual_bypass.py)
