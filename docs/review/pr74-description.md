# Published description for PR #74

> Published upstream as the description of [Mastej-Git/mmrs-sim#74](https://github.com/Mastej-Git/mmrs-sim/pull/74).

This adds a standalone Lean 4.28 verification package for the supervisor on `73-repo-clean-up`, synchronized with upstream `31d5c1541735beeec57b5bbb35cafcefd47428ab`. The package uses the Lean standard library.

### Synchronization with the current simulator

The merge incorporates the three upstream commits for TurtleBot 4 profiles, arbitrary-degree Bézier support and arc-length-based motion. The production simulator files match that upstream revision. The verification exporters and fixtures have been migrated to the current APIs.

The current production `three_circles.yaml` completes without a rewrite, so it no longer exercises the original handover example. A clearly named [synthetic regression fixture](https://github.com/ljaniec/mmrs-sim-mastej/blob/0c2b35d7258ef9c43c4f0e45e9cdf22a308af299/verification/lean/fixtures/three_circles_regression.yaml) preserves the original unscaled geometry and explicit test profile while running the current controller unchanged. This is not a TurtleBot 4 hardware validation.

### Results

- The fixed-net model conserves each robot's stage token and each resource's free-plus-held token count under explicit conditions on the generated arcs. The current eight-robot crossroads has 64 stage places, 28 resource places and 56 transitions; Lean verifies a 56-firing path to the exact final marking.
- The horizon model proves that successful foreign-robot remapping reaches the tolerance-adjusted cutoff. The regression rewrite exercises both a finite foreign horizon and route end.
- The geometric certificate checks closed swept discs along restricted quadratic Bézier pieces. It proves separation for all three robot pairs at the regression rewrite at **3.55 s (tick 71)** and the following grant at **3.95 s (tick 79)**. Every check includes the old and new permissions on **both** robots.
- Certificates now use the synthetic profile's full `safety_radius`, approximately **0.44 m** (0.4 m body radius plus configured 0.04 m tracking allowance). This replaces the earlier illustrative 0.02 m allowance. The configured tolerance remains an assumption, not a measured hardware error bound.
- Exact rational interval subdivision resolves conservative control-hull bounds while retaining all permitted points, parent curves and radii. Coverage is validated explicitly. Export fails if a certificate remains unavailable or if a runtime curve has a degree other than two.

### Remaining executor contract

The follow-up implementation is tracked in #75: **Synchronize route and horizon publication and verify executor containment in certified permits**. It includes a reproducer on the current baseline, the proposed publication boundary, and acceptance criteria.

The exporter still uses the supervisor's stage-derived horizon and `PathCoordinate.locate`. `RouteBypass.commit()` temporarily installs a new route before publishing the executor horizon; stock `step_all()` synchronizes it with another `update()` before motion. The execution-to-certificate obligation is that every still-executable occupied region is contained in the union of certified old/new permissions, with the correct route identity and numerical assumptions.

This synchronization does not implement that runtime contract or prove general preservation by every Python grant, release and rewrite. The geometric results apply to the exported permissions at the two recorded events.

The [verification guide](https://github.com/ljaniec/mmrs-sim-mastej/blob/0c2b35d7258ef9c43c4f0e45e9cdf22a308af299/verification/lean/README.md) maps Python methods to theorems and documents the scenario provenance, radius conventions, supported degree and extraction boundary.

### Reproduce

From the repository root:

```bash
uv sync --frozen
(cd verification/lean && lake build && lake env lean Axioms.lean)
uv run --frozen python verification/lean/scripts/check_exports.py
uv run --frozen python -m unittest discover -s tests -t .
```

### Validation on the synchronized tree

- Lean 4.28 build: passed.
- Axiom audit: only standard Lean axioms.
- All three generated exports: reproduced byte-for-byte.
- Six exporter-boundary tests: passed, covering full profile radius, unsupported degree, exact interval coverage and failure on overlapping permissions.
- Simulator suite: 123 tests, successful with **one existing expected failure** for the upstream TurtleBot bypass timing case.
