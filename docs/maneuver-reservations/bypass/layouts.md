# A stopped bypass at a crossing or beside another aisle

A leaves its route at a workstation, drives a five-piece quadratic bypass, and rejoins before its destination. B either crosses the main route from the south or travels east in a neighbouring aisle. A crossing tests which conflicts survive the return to the nominal route. The parallel aisle tests a different situation: the nominal paths are disjoint, but one side of the bypass can require space in B's aisle.

These eight configurations are designed comparisons. They include the original workstation as a reference. Their acceptance counts describe these configurations and do not estimate acceptance frequencies in a warehouse.

| Setting | B's path | A's interior nominal cut (x, m) | Bypass side |
|---|---|---:|---|
| Reference crossing | North at x = 2.00 m | 2.00 | North |
| Early crossing | North at x = 0.80 m | 2.00 | North |
| Late crossing | North at x = 2.40 m | 2.00 | North |
| Moved stage boundary | North at x = 2.00 m | 2.85 | North |
| Opposite-side crossing | North at x = 2.00 m | 2.00 | South |
| Near aisle, towards B | East at y = 1.20 m | None | North |
| Near aisle, away from B | East at y = 1.20 m | None | South |
| Farther aisle, towards B | East at y = 1.55 m | None | North |

A's route runs east from x = −1 to 5 m at y = 0, with common boundaries at the departure (x = 0) and at x = 3.80 m. The crossing neighbour has stage boundaries at y = −4, −1.70, 0.35, 1.80 and 3 m. The parallel neighbour has boundaries at x = −4, −1.70, −0.10, 2.10, 4 and 6 m. A rejoins at x = 3.35 m. Moving the interior nominal cut changes where a stage starts, with the physical route, offered spline and reconnect point held fixed. The parallel cases use one uninterrupted nominal stage between departure and x = 3.80 m. All geometry is in metres.

Each setting has five ideal-motion policies. The ordinary current controller chooses its own route. Two versions receive the same explicit spline, once with ordinary stops and once with the fixed plant's boundary stops. The fixed plant follows the nominal route or receives the same explicit offer. A declined candidate leaves the old route in place. In this case the matched-stop control still stops B at its stage boundaries. A has no bypass or reconnect stop to execute. The eight settings are each repeated with 50 and 25 ms simulator updates, giving 80 ideal-motion trials.

A wheel-limited differential drive is then coupled to the native simulation. The fixed plant and current controller with matched stops both receive the explicit offer. A starts 25 mm to the left of the entry tangent at rest. B is already moving on its reference. The live trials use the 1.9 rad/s yaw cap with 50/10 or 25/5 ms native/physical updates, giving 32 trials. Goal completion requires both wheels stopped and position within 5 mm of the goal. The [tracking model](tracking.md) specifies the feedback law and wheel limits. The comparison uses the same deterministic initial condition per layout and resolution.

On both clocks the fixed plant reserved all eight proposed bypasses and the current controller accepted six. For the two refusals, the mapped native marking retained a sequential completion order. B already held resources that A would need before the rejoin, two in the opposite-side crossing and four in the near aisle towards B. Both the native Petri-net marking and the fixed-plant allocation can be safe while differing in which part of B's route has been promised. Matching physical stop locations does not retract a native grant. In the parallel layout, B's native grant covered its full 10 m route when A requested the bypass. The fixed plant had granted its first 2.30 m stage.

Recomputing the full cover after moving the interior cut to x = 2.85 m removes the nominal crossing resources from the reconnect stage. At 50 ms the crossing robot can enter its next stage as soon as the detour ends. This saves 2.25 s for the fleet under ideal motion and 2.30 s with measured wheel stops. Turning away from the adjacent aisle removes both foreign-stage guards. There the two supervisors produce equal last arrivals with ideal motion and matched stops.

## Reproduce

The [workstation instructions](README.md) restore the original records and set up the public simulator. To run just the matrix from the companion root with that environment active:

~~~bash
python bypass/layouts.py "$work/simulator" paper --output "$work/layouts.json.gz"
python3 bypass/verify_layouts.py
python3 bypass/export_banker.py "$work/layouts.json.gz" "$work/LayoutOrders.lean"
cmp "$work/LayoutOrders.lean" bypass/LayoutOrders.lean
~~~

To run the Lean checker, build the original fixed-plant package with its pinned Lean toolchain and pass the generated file to its `lake env lean`. The finite theorem checks 56 distinct Banker inputs exported from 580 fixed-plant state records across ideal and wheel-driven runs. It checks the recorded active robots, owners, claims and safe orders. The simulator-to-model correspondence and continuous trajectory bounds have separate replay checks.

Each layout contains its exact controls, resource map, ordered native events, both vehicle trajectories and physical substeps. The snapshots before the offer distinguish a vehicle's current capped motion horizon from the underlying supervisor's grant. At each supplied native offer, the recorded `native_check` includes the mapped stages' holdings, future acquisition events, the native firing witness and its transition arcs. The diagnostic observes the original evaluator and delegates to its own acceptance check. Its output changes no trajectory or admission decision.
