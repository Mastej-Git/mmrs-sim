# Which wheel controller changes a reservation decision?

On three stopped workstation missions, Kanayama and Samson-family feedback gave the same grant, rejoin and parking times. On the crossing, a brake test gave both controllers permission to finish at the standard 1.90 rad/s yaw limit. At 0.30 and 0.15 rad/s it stopped both fleets while the bypass was still held. [Mission results](feedback_cases.md) · [Steering-limited crossing](feedback_braking.md) · [Measured braking path](../paper/figures/feedback-stop.pdf)

The comparison runs on Michał’s simulator at `3a345497fcec3e435fb3a0a84a4f02225c8d2054`. Its native code supplies the path and the smoothed reference. The companion implements both moving-reference wheel controllers. The no-slip plant integrates independently measured poses, with the same wheel speed, acceleration and yaw limits for each matched pair. The starting headings follow the nominal guide. Each law uses the same gains to first order in the tracking error. A stationary reference commands the same limited brake. The Samson-family choice follows the body-frame equations in §5.3 of De Luca, Oriolo and Vendittelli. This publicly reproducible experiment can serve as a baseline for Michał’s own wheel implementation. [Feedback implementation](tracking.py) · [Published formulation](https://www.diag.uniroma1.it/~labrob/pub/papers/Ramsete01.pdf#page=15)

All 48 runs form 24 matched pairs. We compared the two physical centres for each robot at the same simulated times. On the three workstation missions the largest sampled separation was 0.013101 mm. Including the lower-authority braking cases raised it to 0.021472 mm. For these simulated wheel intervals the corresponding upper bounds throughout motion were 0.015 and 0.022 mm. The small differences are consistent with the gain matching and the aligned starts. The 25 mm starting displacement is a stress case for a tracker with a 20 mm allowance. [All paired measurements](feedback_pairs_verified.json) · [Continuous bound and replay](feedback_pairs.py)

## Reproduction

Use the Python environment and simulator pin from the [review guide](../README.md). From the companion root, with `sim` pointing to the pinned checkout and `work` to an existing output directory, run the following. Both generators use deterministic wheel steps. The first file stores one JSON object per line, beginning with the common geometry. The second stores the braking traces and reference spline coefficients.

~~~bash
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -B bypass/feedback_cases.py "$sim" --output "$work/feedback_cases.jsonl.gz"
python -B bypass/feedback_braking.py "$sim" --output "$work/feedback_braking.json.gz"
python -B bypass/feedback_cases_verify.py "$work/feedback_cases.jsonl.gz" > "$work/cases.json"
python -B bypass/feedback_braking_verify.py "$work/feedback_braking.json.gz" > "$work/brakes.json"
python -B bypass/feedback_pairs.py --cases "$work/feedback_cases.jsonl.gz" --braking "$work/feedback_braking.json.gz" > "$work/pairs.json"
cmp "$work/cases.json" bypass/feedback_cases_verified.json
cmp "$work/brakes.json" bypass/feedback_braking_verified.json
cmp "$work/pairs.json" bypass/feedback_pairs_verified.json
~~~

Both replay programs reconstruct the physical poses from wheel speeds. They check the executed commands, continuous clearance, transfers at rest and terminal outcomes. The braking replay also checks the rejected continuation separately from the fallback that the plant actually executed. These observations concern the stated model with exact pose observation. Slip, actuator delay, different tuning and initial heading errors are further experimental conditions.
