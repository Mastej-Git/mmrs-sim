# FIFO with state-dependent admissibility

Research companion prepared on 12 December 2026. The opportunity-proof
extension uses PR #74 revision `e0c031ecf151ce6fca002571a0c6f605748db874`;
the production arbitration follow-up starts from
`18e4ff3652caeef88ef00e32553e3ba62afc6bb3` and incorporates the subsequent
`735026c7c61fd66800cc28fc46dcbb44c71d79f7` before publication.

## Freshness and existing work

The supplied revision was `368bc7b08c86b1db1f8caaecd082beb8ffb74fed`. During
this work Codex added `../bypass/EligibleService.lean`, which already proves
the finite predecessor/opportunity invariant and service by opportunity `m+1`.
The current manuscript also contains that generalized service proposition.
This companion **reuses that result** through a checked full-history refinement. Its
additional results concern overtaking counts, recurrence while pending, time
bounds, explicit counterexamples and separate resource-level evidence.

Codex also added a 16-run reconnect-guard experiment and a comparison of
original receipt priority with first-eligibility priority. Those are not
repeated here. Its case fails full-cover availability because a stage guard is
occupied; our free-cover case passes availability for the entire cover and
fails only the post-state Banker test. Our retry-age case refreshes a still
unserved ticket after a failed retry, which is a different priority mutation.
The public resource controller and the original `BypassQueue.lean` are
byte-identical across the two revisions. The recorded resource traces retain
their truthful initial source pin and are revalidated on the latest base.

The subsequent Codex revision `18e4ff3` adds separate stopped-offer and corridor
results and moves the paper's queue discussion to `paper/supplement.tex`.
Neither that revision nor the subsequent `735026c` Samson/Kanayama comparison
changes the production arbiter or this resource companion. The
[production scan follow-up](production-scan.md) reproduces and fixes the
previously open mismatch between that arbiter and atomic oldest-admissible
selection. Its regression uses the real supervisor with synthetic path-sector
intervals; it is separate from the geometric campaigns.

## Result

A persistent ticket with `m` outstanding predecessors is served by its
`(m + 1)`-st **fully admissible arbitration decision** under oldest-admissible
selection. Full admissibility includes every requested token, other guards and
the Banker test on the tentative post-state. Refused tickets keep their original
total order; fresh jobs append new tickets. Recompute admissibility before each
elementary grant.

Before service, let `I` count actual grants at decisions where the tag is
inadmissible. The proved bounds are `younger_grants <= I` and
`all_other_grants <= m + I`. Younger overtakes while the tag is admissible are
zero. This is **not** an unconditional bound on total overtakes or seconds.

If admissibility recurs at sampled decisions while the ticket is pending,
service follows. If every `B` decision slots provide one admissible opportunity
and the first/subsequent arbitration delays are at most `Delta`, waiting until
grant is at most `(m + 1) * B * Delta`. The Lean clock is integer-valued; physical
unit conversion and any hardware timing contract are separate assumptions.

## Files and reproduction

- `lean/`: Std-only Lean 4.28 package, including executable selector, generic
  liveness proofs, admission interface, symbolic counterexamples, and a
  versioned-refusal-cache model in `SupervisorScan.lean`.
- `experiment.py`: deterministic resource-level experiments using the existing
  `../bypass/paper_controller.py` unchanged.
- `verify_experiment.py`: independent stage/claim/transfer replay, exhaustive
  safe-order enumeration, ticket-order checks and metric recomputation. It does
  not import the generator or the paper controller.
- `outputs/resource_liveness.json`: complete traces, candidates, refusal reasons,
  original keys, scheduling keys, proposed allocations and safe orders.
- `outputs/summary.csv`: compact numerical results.
- `outputs/verification.json`: independent replay results and input hash.
- `manuscript-fragment.tex`: English insertion for the current manuscript,
  after the queue-service discussion in `paper/supplement.tex`.
- `production-scan.md`: reachable production-arbitration counterexample,
  rescan fix, per-grant conformance regression, and remaining formal interface.

From this directory, with Lean 4.28.0 and Python 3 available:

```bash
python3 experiment.py
python3 verify_experiment.py
cd lean
lake build
lake env lean Axioms.lean
```

The existing controller file and `../bypass/EligibleService.lean` must remain
at their relative paths. No simulator
dependencies, geometry packages, hardware or random seeds are required. The
Python experiment uses nominal `advance`/episode transitions in the shared
resource kernel; it is not a new bypass trajectory or physical robot experiment.

The separate production regression uses the project's normal Python dependencies.
From the repository root, run:

```bash
uv run --frozen python -m unittest tests.test_net_supervisor
```

## Deterministic results

All times below are abstract integer ticks, not calibrated seconds. Resource
runs stop at the tagged grant, except the strict head-of-line stalling control.
They do not measure completion of the tagged robot's entire route.

| Workload / policy | Later jobs | Tag grant | Younger grants before tag | Other grants while tag admissible |
|---|---:|---:|---:|---:|
| Alternating x/y holders, persistent oldest-admissible | 8 | 10 | 8 | 0 |
| Same | 32 | 34 | 32 | 0 |
| Same | 128 | 130 | 128 | 0 |
| Alternating holders, strict head-of-line control | 8 planned | 2 | 0 | 0 |
| Shared bundle, preserve original key | 8 planned | 2 | 0 | 0 |
| Shared bundle, refresh key on retry | 8 | 18 | 8 | 8 |
| Shared bundle, preserve original key | 32 planned | 2 | 0 | 0 |
| Shared bundle, refresh key on retry | 32 | 66 | 32 | 32 |

In the preserve-key controls, execution stops at tick 2 before most later jobs
arrive; the same planned arrival prefix is used up to that stopping point. This
is a tagged waiting-time comparison, not a whole-workload makespan comparison.

The alternating example uses three fixed robots and two unit-capacity resources.
Every background resource holding lasts exactly two ticks. The old tagged ticket
needs both resources; overlapping holdings prevent joint availability. Finite
streams drain and the tag is granted. The symbolic infinite job/episode model
in Lean proves starvation with an unbounded stream; its identifiers are tickets,
not an already proved quotient to three physical robot identities.

Additional controls:

1. **Free cover but unsafe post-state.** B requests free x but will need y, held
   by H which still needs x. B is refused by Banker; C can safely use x first.
   H's continuation at tick 3 and completion at tick 4 are explicitly scheduled
   environmental progress. There is one younger *arbitrated* grant C; the
   separate assumed H continuation is not included in that queue count.
2. **Head-of-line stalling.** With B first and H's safe continuation second,
   strict FIFO idles in an unchanged state; oldest-admissible grants H and then
   B at tick 1. Strict FIFO is not a general starvation/deadlock remedy.
3. **Tight opportunity bound.** An explicitly abstract mask trace with two older
   tickets and one tagged opportunity every three slots grants the tag in slot
   9. Two older grants occur while the tag is eligible; six younger grants occur
   while it is ineligible. This mask trace is not a robot/controller run.

## Formal theorem map

| Claim | Main theorem(s) |
|---|---|
| Complete finite-history correspondence to upstream | `grantFirst_dispatch`, `release_refines_dispatch`, `pending_refinement`, `observed_opportunities` |
| Cached-rescan selector and complete queue/grant trace correspondence | `SupervisorScan.cached_dispatch_correct`, `SupervisorScan.cached_trace_refines` |
| Sound refusal recording and version invalidation | `SupervisorScan.record_refusal_sound`, `SupervisorScan.advancing_version_preserves_cache_contract` |
| Selector only grants a present admissible ticket | `selected_mem`, `selected_eligible` |
| Eligible tag cannot be passed by a younger ticket | `eligible_selected_in_prefix`, `no_younger_at_eligible_decision` |
| Refused tag persists and predecessor set shrinks | `persistent_step_with_subset` |
| Remaining rank + observed opportunities <= initial rank | `pending_rank_bound` |
| Service by opportunity m+1 | `served_of_enough_eligible` |
| Recurrent observed admissibility while pending | `recurrent_while_pending_served` |
| Eventually permanent admissibility | `continuous_suffix_service` |
| Bounded admissibility gaps | `bounded_gaps_while_pending_service` |
| Explicit integer-clock bound | `bounded_wait_while_pending` |
| Clock envelope from first and successive delay bounds | `clock_envelope_of_step_bound`, `bounded_wait_from_step_delays` |
| Total-grant / younger-grant budgets | `total_grants_before_service`, `younger_grants_before_service` |
| Availability + guards + post-state Banker | `admission_iff`, `banker_admission_service` |
| Semantic safety conditional on checker soundness | `selected_poststate_safe` |
| Free requested token, but no safe post-state order | `ResourceExamples.requested_x_is_free`, `target_grant_unsafe` |
| Safe alternating resource/queue infinite trace | `ResourceExamples.alternating_resource_queue_certificate` |
| Bounded duration of each alternating holder | `ResourceExamples.fresh_held_until_next_epoch`, `every_holder_releases_within_two` |
| Retry-age reset can starve an eligible logical job | `ResourceExamples.reset_age_starves` |
| No uniform wait bound even with zero overtakes | `Counterexamples.no_uniform_wait_bound` |

All names except the qualified examples are in namespace `DynamicEligibility`.
The proofs use no `sorry`, `admit`, `native_decide` or custom axioms. The axiom
audit covers 50 named results, including the two imported upstream results,
four upstream-refinement results and eight cached-scan results. It reports only standard Lean axioms (`propext`,
`Classical.choice`, `Quot.sound`); see `lean/axiom-audit.txt`.

## Interface obligations

The generic theorem permits arbitrary time-dependent admission predicates.
It does not prove that the Banker test makes eligibility recur. The concrete
resource examples use the free/self/earlier-owner completion rule, and the
independent Python verifier checks the existing paper-controller traces.

Distinct tickets and monotone insertion order must be respected at extraction.
The polymorphic Lean queue remains meaningful with equal values, but then
`some tag` identifies a value rather than a unique logical request occurrence.
The experiment checks unique ticket identities and separate original/effective
order keys. Failed retries preserve their original key; new successfully served
jobs receive fresh keys. Preserving an old job key across infinitely many grants
would require an additional finite older-service budget.

Sampling matters: continuous-time eligibility pulses missed by every decision
do not meet recurrent-observed-admissibility. Multi-grant batches need a new
eligibility evaluation at each grant, or a separately proved equivalent scan.

The former `control/NetSupervisor.py::_grant_requests` continued a pending-list
scan after a grant. A reachable resource-model regression now shows that this
can skip an earlier request whose Banker result became positive: the old order
is H,C although B is grantable after H. The corrected loop restarts after each
successful grant and its immediate `_advance`, giving H,B on the same fixture.
The test observes every elementary grant before the selected request is removed
and checks it against the current ordered set of grantable requests.

`SupervisorScan.lean` connects a versioned-refusal-cache selector to `dispatch`.
The cache may skip a ticket only when its refusal is valid at the current
version; recording a real refusal preserves that condition, and advancing beyond
all stored versions invalidates the old cache. These are formal model results,
not an automatic verification of the Python interpreter, dictionary ordering,
request lifecycle, or coverage of every admission-relevant state change.
See [the production regression and contract](production-scan.md).

## Provenance and overlap audit

- PR: <https://github.com/Mastej-Git/mmrs-sim/pull/74>
- Requested discussion: <https://github.com/Mastej-Git/mmrs-sim/pull/74#issuecomment-7649340601>
- Supplied baseline: <https://github.com/ljaniec/mmrs-sim-mastej/commit/368bc7b08c86b1db1f8caaecd082beb8ffb74fed>
- Opportunity-proof base: <https://github.com/ljaniec/mmrs-sim-mastej/commit/e0c031ecf151ce6fca002571a0c6f605748db874>
- Production-follow-up base: <https://github.com/ljaniec/mmrs-sim-mastej/commit/18e4ff3652caeef88ef00e32553e3ba62afc6bb3>
- Incorporated before publication: <https://github.com/ljaniec/mmrs-sim-mastej/commit/735026c7c61fd66800cc28fc46dcbb44c71d79f7>
- Latest discussion: <https://github.com/Mastej-Git/mmrs-sim/pull/74#issuecomment-7653920792>
- Reused opportunity proof: `../bypass/EligibleService.lean`.
- Existing all-admissible proof: `../bypass/BypassQueue.lean`.
- Excluded runtime work: <https://github.com/Mastej-Git/mmrs-sim/issues/75>.

The latest cutoff experiment has 24 completed finite trials. Its 61.750-second
contrast is B's grant/parking delay at the 50/10 ms clock; the corresponding
fleet-completion contrast is 2.160 seconds. At 25/5 ms these are 61.725 and
2.205 seconds. At the focal release (55.700 seconds), oldest-first chooses B
regardless of receipt order. The cutoff matrix uses newest-first before this
focal choice and later reverts to newest-first; it is not globally FIFO.

Existing stopped-workstation, dual-bypass, late-request, recurring-request,
cutoff, reconnect-guard, layout, tracking, braking and handover experiments are
not rerun here. New smoothed-reference, Samson and moving-corridor work in
`../research-plan.md` is also excluded.
This companion adds resource/admissibility liveness evidence and the production
arbitration rescan correction. Issue #75's
route/horizon publication and executor containment obligations are unchanged.

## What remains open

- A machine-checked extraction of production ticket identities, cache versions
  and all admission-relevant state changes into the verified rescan model.
- A resource-progress contract establishing a finite admissibility-gap bound
  for the intended MMRS workload, rather than assuming it.
- If desired, a proved admission restriction that drains existing safe episodes
  before admitting new interfering work. It must not block necessary holder
  continuations merely because the oldest request is currently unsafe.
- Physical execution/sampling bounds needed to instantiate a time guarantee.

These are distinct follow-up claims. The current contribution is the verified
conditional scheduling theorem, counterexamples and exact resource-level
evidence; it does not claim a new general Banker safety algorithm.
