# A stopped bypass on the revised simulator

Eight constructed layouts place a stopped robot beside a crossing or another aisle. On the revised simulator, the fixed-plant supervisor admitted all eight offers and the incremental supervisor admitted six. All vehicles reached their goals. At the coarser clock, six fleets finished later under the fixed-plant offer and two tied. The two additional admissions illustrate how outstanding permissions affect a decision. Each supervisor's nominal-route control gives the cost or benefit of its own decision. [Verified results at both clocks](revised_aisles_verified.json)

| Setting | Fixed, nominal (s) | Fixed, offered (s) | Incremental, nominal (s) | Incremental, offered (s) | Incremental decision |
|---|---:|---:|---:|---:|---|
| Reference crossing | 43.79 | 47.19 | 32.49 | 31.79 | Admit |
| Early crossing | 35.64 | 44.89 | 31.79 | 31.79 | Admit |
| Late crossing | 43.79 | 47.19 | 34.24 | 35.59 | Admit |
| Moved stage boundary | 39.34 | 44.89 | 32.19 | 31.79 | Admit |
| Opposite-side crossing | 43.79 | 47.19 | 32.49 | 32.49 | Refuse |
| Near aisle, towards B | 45.18 | 50.98 | 45.18 | 45.18 | Refuse |
| Near aisle, away from B | 45.18 | 45.18 | 45.18 | 45.18 | Admit |
| Farther aisle, towards B | 45.18 | 45.18 | 45.18 | 45.18 | Admit |

Times are measured from mission start until both wheel-driven vehicles have reached their destinations within 5 mm and stopped. The table uses 50 ms supervisor ticks and 10 ms wheel steps. Repeating every arm at 25/5 ms gave the same decisions. The policy that chooses its own proposals is evaluated separately in the [27-layout benchmark](../evidence/reference-layouts.json).

## Shared geometry and physical conditions

The settings, order and workstation dwell (0.50 s) are those of the [earlier eight-layout study](layouts.md). A's workstation is an externally scheduled stop. The route endpoints are the marked states. All four policies in each layout and clock start the physical comparison from the same measured pose and wheel speeds. A is at rest with a 10 mm lateral displacement and B is already moving. Both use the same TurtleBot 4 profile and the same measured-stop rule for nominal stage boundaries and for an accepted rejoin. A rejected single offer leaves the original route active.

The revised generator places departure 0.50 m beyond the workstation to leave room for smoothing. The fixed-plant cover includes that straight approach, the linked quadratic pieces, and the resources of the actual rejoin stage. The native evaluator regenerates the same numerical curve under observation. For accepted native offers the driver also checks the installed path and smoothed reference against the shared proposal. Both comparison arms use the native reference and curvature feasibility threshold. Nominal controls follow the original route.

Stopping locations agree across policies, but the neighbour's underlying travel permission differs. At the opposite-side crossing B already held permission to nominal coordinate 3.529 m under incremental control and 2.300 m under the fixed plant. In the near parallel aisle the limits were 10.000 m and 2.300 m. The incremental marking had a completion order in both cases. Its additional immediate-use check refused the proposed path because B held two resources before the rejoin in the crossing and four in the parallel aisle. Both supervisors respected the same externally applied 2.300 m stop cap on B at the offer. [Native markings and recorded permissions](revised_aisles.json.gz)

## What the replay checks

The experiment runs the simulator's normal fleet update. After the workstation dwell, a wheel-limited unicycle integrates the Kanayama command for each robot along the native smoothed reference. It starts independently at the offer and supplies measured poses to the contact monitor. The record contains every pair of wheel speeds, nominal Bézier parameters and evaluated reference points after the offer. The physical clock is deterministic and assumes exact pose observation, ideal wheel actuation at the limited speeds and a flat floor without slip. This comparison checks the experimental feedback adapter. The paired feedback study retains this crossing as its Kanayama control. [Matched wheel trials](feedback.md)

Independent replay reconstructs all 344,580 post-offer wheel intervals from the archived speeds. It checks speed and acceleration limits, stopped arrivals, stationary rejoin, tracking, continuous clearance, reservations and the two native refusal witnesses. The 28 accepted trials rejoined at rest, 3.422 mm from the specified point at 50/10 ms and 1.093 mm at 25/5 ms. The smallest certified intersample clearance between physical discs was 117.298 mm. Deviation from the active nominal guide was bounded above by 16.559 mm over every wheel interval. Sampled centre-to-reference and reference-to-nominal discrepancies reached at most 10.127 mm and 15.134 mm, respectively. A separate continuous enclosure is required for the smoothing component. The Lean certificate checks Banker orders in all 384 recorded fixed-plant states, representing 56 distinct allocation inputs. [Independent wheel and allocation checker](revised_aisles_verify.py) · [Lean certificate](RevisedAisleOrders.lean)

## Reproduction

Run in the companion's `bypass` directory. Use the pinned Python dependencies in the [review guide](README.md) and a clean checkout of simulator revision `3a345497fcec3e435fb3a0a84a4f02225c8d2054` at `$sim`. Define `$py` as the environment's Python executable and `$work` as a temporary output directory.

~~~bash
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
"$py" revised_aisles.py "$sim" --output "$work/revised_aisles.json.gz"
cmp "$work/revised_aisles.json.gz" revised_aisles.json.gz
python3 revised_aisles_verify.py --lean "$work/RevisedAisleOrders.lean" > "$work/aisles.json"
cmp "$work/aisles.json" revised_aisles_verified.json
cmp "$work/RevisedAisleOrders.lean" RevisedAisleOrders.lean
python3 -m unittest test_revised_aisles
lean +leanprover/lean4:v4.28.0 -o "$work/PublicBankerOrders.olean" PublicBankerOrders.lean
LEAN_PATH="$work" lean +leanprover/lean4:v4.28.0 RevisedAisleOrders.lean
~~~
