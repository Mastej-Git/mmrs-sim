# Wheel feedback at stopped bypasses

Does changing the feedback law alter a measured rejoin or a subsequent grant? We supplied the same route to a Kanayama tracker and a Samson-family trajectory tracker with the same linearized gains. Both produced the same grant, rejoin and parking times in all twelve paired comparisons. Their measured trajectories did differ. For example, on the crossing at 50/10 ms with a 25 mm starting offset, the moving-sample RMS tracking error was 3.332950 mm for Kanayama and 3.333632 mm for Samson.

## Fixtures

The crossing uses the fixed supervisor, native candidate generator, smoothed reference, and measured-stop gate of the published workstation comparison. The wheel experiment starts at the stopped offer, with only A offset. The returning-shuttle experiments begin at time zero with all three robots offset to the left of their own initial heading. A first takes an outbound bypass, turns around, and later requests a return bypass. With C's bypass directed towards A's return, C holds A's rejoin guard while their reserved cells are disjoint. Reflecting C's curve removes that guard. The two settings retain the same nominal routes and the same immediate, oldest-received eligible dispatch rule. [Workstation geometry](revised_aisles.md) · [Guard geometry and allocation rules](guard-requests.md)

Both trackers received the same timed simulator spline poses and coordinate increments within each pair, including the native local blend after each guarded route splice. The largest change in the smoothed reference at the stopped splice was 0.470 mm in position and 2.303 degrees in heading. The wheels retained their measured pose. The 10 mm offset is within the TurtleBot controller's 20 mm allowance. The 25 mm offset is a stress case. Every trial used the same TurtleBot wheel separation of 0.233 m, maximum wheel speed of 0.306 m/s, maximum angular speed of 1.9 rad/s and maximum wheel acceleration of 0.9 m/s². [Feedback equations](tracking.py) · [Experiment driver](feedback_cases.py)

## Outcomes

Each row aggregates both laws and both offsets. The two times in each cell are for supervisor/wheel steps of 50/10 ms and 25/5 ms. The clearance column is the smallest verified lower bound across the eight runs in that fixture.

| Fixture | Last parked, s | A's return request to grant, s | Body clearance throughout, at least mm |
|---|---:|---:|---:|
| Workstation crossing | 47.190 / 47.225 | — | 1,678.679 |
| Guarded return | 109.080 / 109.055 | 37.750 / 37.750 | 1,257.517 |
| Reflected return | 97.090 / 97.110 | 0.000 / 0.000 | 1,352.486 |

At the coarser clock A's return request arrived at 37.85 s. In the guarded geometry C held A's rejoin guard until 57.65 s. B had taken the shared floor cells at 52.00 s and released them at 75.60 s, when A obtained its grant. In the reflected geometry A could take the return as soon as it asked. All 72 admitted maneuvers across the 24 runs rejoined with both wheels stopped, within 4.340 mm of the endpoint. Every robot parked within 4.165 mm of its goal. The 10 mm coarse-clock Kanayama crossing reproduces all resource events and the wheel trace from the earlier workstation study. [Full per-run results](feedback_cases_verified.json)

| Quantity over all settings and both feedback laws | 10 mm offset | 25 mm offset |
|---|---:|---:|
| Peak sampled centre-to-commanded-reference error, mm, at most | 10.127 | 25.027 |
| Peak sampled reference-to-corresponding-guide displacement, mm, at most | 15.134 | 15.134 |
| Continuous distance from body centre to active smoothed path, mm, at most | 11.190 | 25.795 |
| Continuous distance from body centre to active nominal guide, mm, at most | 16.560 | 25.768 |

The synchronous tracking errors compare the plant with the commanded point at a wheel sample, including both sides of each reference splice. For the continuous geometric bounds, either temporal endpoint provides a point on the active path. At any intermediate time the centre can have travelled at most half a time step from the nearer temporal endpoint, at the measured speed on that interval. This bounds distance to the path as a set. A continuous synchronous tracking bound would additionally need to enclose the motion of the commanded reference point. Body clearance uses both centres' measured wheel motion throughout each interval. [Independent wheel and transfer replay](feedback_cases_verify.py)

## Reproduction

Use the manuscript's simulation environment and a checkout of `Mastej-Git/mmrs-sim` at `3a345497fcec3e435fb3a0a84a4f02225c8d2054`. From the companion directory, set `sim` to that checkout and run:

```sh
work=$(mktemp -d)
env PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl" \
    python -B bypass/feedback_cases.py "$sim" --output "$work/feedback_cases.jsonl.gz"
cmp "$work/feedback_cases.jsonl.gz" bypass/feedback_cases.jsonl.gz
python -B bypass/feedback_cases_verify.py "$work/feedback_cases.jsonl.gz" > "$work/verified.json"
cmp "$work/verified.json" bypass/feedback_cases_verified.json
python -B -m unittest discover -s bypass -p 'test_feedback_cases.py'
```

The archive is gzip-compressed JSON Lines. Its first record gives the geometry and field order. Each following record contains one full wheel and allocation trace. The standard-library verifier recomputes 843,280 individual wheel commands and checks 297,920 fleet intervals, the Banker witnesses, stopped transfers, goal errors and within-pair identity of all timed reference inputs. SHA-256 of the compressed archive is `ff97709a7336c2922b105cabd222cf1d0c644aba56fddac3f933a112c3465aac`. [Raw traces](feedback_cases.jsonl.gz) · [Regression tests](test_feedback_cases.py)
