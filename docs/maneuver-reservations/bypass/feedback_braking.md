# Can a steering-limited robot brake inside its maneuver reservation?

Both feedback laws finished the workstation crossing with the normal TurtleBot yaw limit. Reducing the limit caused the same protective stop under both laws. The active reservation covered the wheel motion through rest. The vehicles still had work to do when they stopped.

## Experiment

The revised simulator supplies the route, its smoothed cubic reference, the nominal motion schedule and the crossing geometry at commit 3a345497. At simulation time 5.15 s the robot at the workstation receives its bypass offer after a half-second scheduled dwell. At that instant the physical trial starts with A at rest, displaced 10 or 25 mm to the left of the nominal guide. B starts on its straight guide at its measured forward speed. The fixed-plant supervisor admits the offer in every run. Its measured rejoin gate requires a stopped robot inside the 50 mm nominal cover.

The feedback laws track the same timed spline reference. For each pair the experiment holds the guide, initial states, wheel separation, speed and acceleration limits, yaw cap, allocation and intervention rule fixed. The native/physical periods are 50/10 and 25/5 ms. The nominal yaw cap is 1.90 rad/s. Two reduced caps of 0.30 and 0.15 rad/s affect only the wheel commands. The reference generator retains its original speed and acceleration profile. The 25 mm offset exceeds the separate 20 mm wheel-tracking budget at entry and serves as a stress case.

Before applying a proposed wheel step, the guard checks whether that step and a subsequent rate-limited brake can stay in the 50 mm cover around the authorised nominal guide. For the proposed stop it uses the next nominal guide point as a stationary witness. On refusal it executes the already-available brake with the current nominal point as witness. Both robots retain their last allocation and receive zero target wheel speeds until their actual wheels stop. A refusal by this sufficient test establishes the loss of that certificate at the proposed step. It does not establish that every physical continuation would be unsafe. [Live driver](feedback_braking.py)

## Outcomes

Each row aggregates both feedback laws, offsets and clocks. Clearance is an independent lower bound on edge-to-edge body separation after the offer, including all intersample wheel motion. The distance to the nominal guide likewise bounds continuous motion, including braking.

| Wheel yaw cap (rad/s) | Stopped rejoins / trials | Fleets parked | Minimum body clearance (mm) | Largest bound on centre distance to nominal guide (mm) | Largest sampled distance to timed spline point (mm) |
|---:|---:|---:|---:|---:|---:|
| 1.90 | 8/8 | 8/8 | 1678.679 | 25.739 | 25.027 |
| 0.30 | 0/8 | 0/8 | 2184.204 | 49.946 | 53.089 |
| 0.15 | 0/8 | 0/8 | 2207.931 | 49.968 | 57.524 |

At full authority A rejoined at 23.450 and 23.425 s at the two resolutions. Both robots parked by 47.190 and 47.225 s respectively, with either feedback law and either offset. At reduced authority neither robot reached its goal before the fleet halted. The larger clearances in the reduced-authority runs include only the path portions the robots actually traversed. The timed spline point stays fixed during braking. Its distance from the centre can exceed the wheel-tracking budget and even 50 mm while the centre remains within the nominal guide cover.

| Initial offset (mm) | Yaw cap (rad/s) | First rejected step / fleet at rest, 50/10 ms (s) | First rejected step / fleet at rest, 25/5 ms (s) |
|---:|---:|---:|---:|
| 10 | 0.30 | 8.350 / 8.630 | 8.360 / 8.635 |
| 25 | 0.30 | 8.320 / 8.600 | 8.330 / 8.605 |
| 10 | 0.15 | 8.130 / 8.390 | 8.145 / 8.405 |
| 25 | 0.15 | 8.100 / 8.360 | 8.120 / 8.380 |

Both laws selected the same stop tick within each pair. The small differences in final pose are measurable. For example, with 25 mm offset, 0.30 rad/s and the coarse clock, A finished 49.652–49.657 mm from the bypass under Kanayama feedback and 49.642–49.647 mm under the Samson-family feedback. These intervals enclose the shortest distance to the nominal maneuver using rational subdivision of its Bézier pieces. [All 24 rows](feedback_braking_verified.json)

## Replay

From the publication companion root, use the same Python environment as for the revised aisles and a checkout of the simulator at 3a345497fcec3e435fb3a0a84a4f02225c8d2054.

~~~bash
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
  "$py" -B bypass/feedback_braking.py "$simulator" --output "$work/feedback_braking.json.gz"
cmp "$work/feedback_braking.json.gz" bypass/feedback_braking.json.gz
"$py" -B bypass/feedback_braking_verify.py "$work/feedback_braking.json.gz" > "$work/braking-summary.json"
cmp "$work/braking-summary.json" bypass/feedback_braking_verified.json
"$py" -B -m unittest discover -s bypass -p 'test_feedback_braking.py'
~~~

The archive includes native spline coefficients, nominal Bézier parameters, timed reference samples, applied wheel speeds, transition states and the first rejected step in each brake run. The independent replay reconstructs the feedback commands, wheel trajectories, braking decisions, resource assignments and final poses. It checks every accepted physical interval and the first refused candidate. The check of distance to the timed reference is sampled. The continuous bound on distance to the nominal guide uses an endpoint on that guide and the maximum centre travel to the nearer-in-time endpoint. For a held wheel twist this travel is at most half the step duration times the absolute forward speed. A parallel calculation bounds distance to the spline as a geometric set. [Raw traces](feedback_braking.json.gz) · [Independent replay](feedback_braking_verify.py) · [Fault-injection tests](test_feedback_braking.py)
