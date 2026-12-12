# Physical tracking in the stopped-bypass experiment

The sensitivity study starts a separate physical experiment at the workstation offer, 5.15 s into each ideal run. A is at rest with its centre displaced by 0, 25 or 75 mm to the left of its initial tangent. B starts at the simulator's reported position, aligned with the straight path, with both wheel speeds equal to its current forward speed. These are initial placements. No discontinuous location change is applied to an ongoing experiment.

Michał's simulator at `31d5c1541735beeec57b5bbb35cafcefd47428ab` supplies the route, stage limits, reference progress and candidate bypass. Its stock vehicle advances directly along the Bézier path. The differential-drive plant used here was written for this experiment. It can later be replaced by Michał's Samson implementation for the same trials. The installed model uses the pose-error feedback in equation (8) of Kanayama et al. [Original paper, IEEE/RSJ IROS 1991](https://doi.org/10.1109/IROS.1991.174669) · [Authors' manuscript](https://hdl.handle.net/10945/40159)

## Model and clock

At each physical substep the reference lies on the actual simulator curve. The reference arc coordinate varies linearly between successive native samples. The native arc-length map supplies its position and direction. In the vehicle's frame, the target displacement is `(ex, ey)` and the wrapped target-heading error is `etheta`. Given the step's reference speed and yaw rate, the commanded twist is

~~~text
v = v_ref cos(etheta) + 3 ex
w = w_ref + v_ref (40 ey + 10 sin(etheta))
~~~

At a stationary reference the adapter commands braking. Wheel separation, body radius, wheel speed and default yaw bounds come from the TurtleBot 4 profile. It caps yaw, scales both wheel commands together to the 0.306 m/s wheel-speed limit and uses the profile's 0.9 m/s² acceleration value as a per-wheel rate limit. Both wheel commands change by the same fraction towards the targets to satisfy this limit. Between updates the applied wheel commands are constant. The exact circular arc for that constant twist advances the physical pose. Ideal wheel actuation at those commands, exact state observation, a flat floor and a disc body are assumptions of this model. The two lower yaw limits are controlled sensitivity settings.

Four traces supply high-level commands. The stock controller keeps the nominal paths; the same-candidate comparisons each offer the constructed bypass. They include the stock candidate evaluator, its matched-stop control and the fixed-plant reservation. In the physical sensitivity study these commands use recorded native reference progress. The adapter can freeze the reference clock and withhold the remaining commands. The separate live controller/plant experiment tests how feedback into the native simulation changes future decisions.

The physical admission check compares the measured centre to the timed entry pose with a 50 mm allowance. During motion the same comparison is a sufficient proximity check, and can reject a pose that is within 50 mm of another point of the path. On a stopped reconnect the fixed and matched-stop policies hold their active permissions and brake until A's wheels have reached zero. The measured pose must still pass the transfer check. Reference time for the fleet stays at that boundary throughout the wait. In the ordinary native offer A is permitted to traverse the reconnect continuously. Its first sample past that point is recorded as a passage. Monitoring disabled is a control with no additional physical pause. Terminal success records both vehicles physically at rest and each centre within 5 mm of its assigned destination.

On a failed check the physical experiment retains the active commands and executes a bounded brake to rest, with no later native grant or resource release. The sampled-error gate can trip too late to preserve the tracking allowance during braking. A separate prospective treatment checks, for each vehicle, the next commanded step followed by a feasible brake to rest. The stop after that step uses its end reference point as a stationary witness on the active path. At the first step whose resulting bound exceeds the allowance, the physical system executes its already-checked current stop. A rejected numerical upper bound describes the loss of this certificate, with no claim that every possible stop would fail. Each arm uses the same physical brake dynamics.

## Reading the evidence

At each substep, the maximum distance a centre can travel from its nearer-in-time endpoint is half the step duration times its absolute forward speed. Subtracting both centre travel bounds from the smaller of the two measured endpoint clearances gives a lower bound for body clearance throughout the interval. For active motion, adding one centre travel bound to the larger of its two endpoint errors gives a continuous upper bound on distance to the authorised arc, since both reference endpoints lie on that arc. The same calculation with a fixed reference witness covers each subinterval of a prospective brake. After a reactive refusal, `tube_distance_upper_m` describes motion through the trigger. `arc_distance_A_after_braking` records separately what happened during the stop. Exact dyadic subdivision, control-point boxes and curve-point witnesses bound the distance of selected physical points to the underlying Bézier geometry in integer micrometres.

The 120 runs comprise the four command traces, three pairs of native/physical periods (50/10, 50/5 and 25/5 ms) and ten disturbance/control configurations per trace. Ninety finish their reference and stop within 5 mm of both goals. Thirty stop on a physical guard. The smallest continuous lower bound for physical body clearance across this deterministic suite exceeds 0.198 m. These counts describe the selected cases and provide no estimate of a service failure rate.

| Fixed-plant tracking comparison | 50/10 ms | 25/5 ms |
|---|---:|---:|
| Full authority, measured reconnect after wheel stop | 22.800 s | 22.800 s |
| Full authority, last physical stop | 46.390 s | 46.500 s |
| 0.30 rad/s, reactive trigger / stop | 12.920 / 13.230 s | 12.945 / 13.255 s |
| Reactive stop, true centre distance to bypass | 51.249–51.254 mm | 51.121–51.125 mm |
| 0.30 rad/s, prospective trigger / stop | 12.560 / 12.860 s | 12.565 / 12.865 s |
| Prospective stop, true centre distance to bypass | 44.000–44.005 mm | 43.675–43.677 mm |

All rows use a 25 mm initial offset. A at the full-profile coarse-clock reconnect was 5.13 mm from the specified reconnect point when stationary. At the reactive coarse-clock trigger A was still 49.450–49.452 mm from the bypass. The prospective stop kept A within 49.910 mm of the authorised centreline throughout. With yaw authority of 0.35 rad/s both guarded treatments completed, as did the stock straight route at 0.30 rad/s. With a 75 mm entry offset the pose check declined to restart. In the 50/10 ms trial B then used 28.125 mm to brake out of 1.1515 m remaining under its current permission.

## Reproduction

From the publication companion root, with the simulator environment described in the main README:

~~~bash
"$py" bypass/tracking.py "$work/simulator" --output "$work/tracking.json.gz"
cmp "$work/tracking.json.gz" bypass/tracking.json.gz
~~~

The source defaults to `bypass/trials.json.gz`. The output contains `references` indexed by policy and the two step sizes. Each physical `trace` row records physical time, the respective physical state of A and B, and the native reference time. The physical state contains x, y, heading, left wheel linear speed and right wheel linear speed, all in SI units. The wheel speeds in a row apply to the interval ending at the row timestamp. The `guards` record includes the applicable physical and native clocks, measured poses and geometric witnesses. Numerical wheel dynamics use binary floating point. Selected path-distance witnesses operate on the exact rationals corresponding to those stored values.
