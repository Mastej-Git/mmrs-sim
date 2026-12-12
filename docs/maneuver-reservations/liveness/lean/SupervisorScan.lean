import Liveness

/-!
# Cached refusals and restarting the oldest-admissible scan

This module verifies a semantic slice of the production scheduling policy. A
refusal cached at the current state version may skip admission evaluation only
when it is still a true refusal. The executable selector records new refusals,
stops immediately after its first successful grant, and returns both the winner
and the remaining queue. A subsequent grant decision starts at the head again.

A strictly newer version invalidates all bounded older cache entries, even if
the new state's admission predicate is completely different. Mapping Python
requests to distinct logical tickets, mapping its checked-version sentinel to
`none`, and proving that every admission-changing mutation advances the version
remain implementation obligations. This is not a full Python refinement proof.
-/

namespace DynamicEligibility.SupervisorScan

variable {α : Type}

abbrev RefusalCache (α : Type) := α → Option Nat

/-- Only hits at the current version assert a refusal in the current state. -/
def CacheSound (cache : RefusalCache α) (version : Nat) (eligible : α → Bool) : Prop :=
  ∀ ticket, cache ticket = some version → eligible ticket = false

/-- A cache may contain old entries, but no stamp from a future state version. -/
def CacheBounded (cache : RefusalCache α) (version : Nat) : Prop :=
  ∀ ticket stamp, cache ticket = some stamp → stamp ≤ version

section Record

variable [DecidableEq α]

def recordRefusal (cache : RefusalCache α) (ticket : α) (version : Nat) : RefusalCache α :=
  fun query => if query = ticket then some version else cache query

theorem record_refusal_sound (cache : RefusalCache α) (version : Nat)
    (eligible : α → Bool) (ticket : α)
    (sound : CacheSound cache version eligible) (refused : eligible ticket = false) :
    CacheSound (recordRefusal cache ticket version) version eligible := by
  intro query hit
  by_cases same : query = ticket
  · simpa [same] using refused
  · apply sound query
    simpa [recordRefusal, same] using hit

theorem record_refusal_bounded (cache : RefusalCache α) (version : Nat) (ticket : α)
    (bounded : CacheBounded cache version) :
    CacheBounded (recordRefusal cache ticket version) version := by
  intro query stamp stored
  by_cases same : query = ticket
  · have eq : version = stamp := by simpa [recordRefusal, same] using stored
    omega
  · exact bounded query stamp (by simpa [recordRefusal, same] using stored)

end Record

/-- Strict version advance removes every possible current-version hit. The
bounded-cache premise is essential: a fabricated future stamp would survive. -/
theorem advancing_version_invalidates (cache : RefusalCache α) (oldVersion newVersion : Nat)
    (bounded : CacheBounded cache oldVersion) (advanced : oldVersion < newVersion) :
    ∀ ticket, cache ticket ≠ some newVersion := by
  intro ticket hit
  have h := bounded ticket newVersion hit
  omega

/-- After invalidation the old cache is sound for an arbitrary new predicate;
its stored stamps remain bounded by the new current version. -/
theorem advancing_version_preserves_cache_contract (cache : RefusalCache α)
    (oldVersion newVersion : Nat) (newEligible : α → Bool)
    (bounded : CacheBounded cache oldVersion) (advanced : oldVersion < newVersion) :
    CacheSound cache newVersion newEligible ∧ CacheBounded cache newVersion := by
  constructor
  · intro ticket hit
    exact False.elim (advancing_version_invalidates cache oldVersion newVersion bounded advanced ticket hit)
  · intro ticket stamp stored
    exact Nat.le_trans (bounded ticket stamp stored) (Nat.le_of_lt advanced)

variable [DecidableEq α]

structure ScanResult (α : Type) where
  choice : Option α × List α
  cache : RefusalCache α

/-- Scan the queue in its immutable order. A current-version refusal bypasses
the call to `eligible`; a newly evaluated refusal is cached before continuing.
The first successful admission terminates this scan immediately. -/
def cachedDispatch (version : Nat) (cache : RefusalCache α) (eligible : α → Bool) :
    List α → ScanResult α
  | [] => ⟨(none, []), cache⟩
  | ticket :: rest =>
      if cache ticket = some version then
        let next := cachedDispatch version cache eligible rest
        ⟨(next.choice.1, ticket :: next.choice.2), next.cache⟩
      else if eligible ticket then
        ⟨(some ticket, rest), cache⟩
      else
        let next := cachedDispatch version (recordRefusal cache ticket version) eligible rest
        ⟨(next.choice.1, ticket :: next.choice.2), next.cache⟩

/-- Current-version cached refusals preserve the exact winner and remaining
queue of the existing first-admissible selector. The output cache is still
sound for this same state; a subsequent state-changing grant needs a new
version before that cache is reused with the new admission predicate. -/
theorem cached_dispatch_correct (version : Nat) (cache : RefusalCache α)
    (eligible : α → Bool) (queue : List α) (sound : CacheSound cache version eligible) :
    (cachedDispatch version cache eligible queue).choice = dispatch eligible queue ∧
      CacheSound (cachedDispatch version cache eligible queue).cache version eligible := by
  induction queue generalizing cache with
  | nil => exact ⟨rfl, sound⟩
  | cons ticket rest ih =>
    by_cases hit : cache ticket = some version
    · have refused := sound ticket hit
      obtain ⟨same, stillSound⟩ := ih cache sound
      constructor
      · simp [cachedDispatch, hit, dispatch, refused, same]
      · simpa [cachedDispatch, hit] using stillSound
    · by_cases eligibleNow : eligible ticket = true
      · constructor
        · simp [cachedDispatch, hit, dispatch, eligibleNow]
        · simpa [cachedDispatch, hit, eligibleNow] using sound
      · have refused : eligible ticket = false := by
          cases h : eligible ticket <;> simp_all
        obtain ⟨same, stillSound⟩ := ih (recordRefusal cache ticket version)
          (record_refusal_sound cache version eligible ticket sound refused)
        constructor
        · simp [cachedDispatch, hit, dispatch, eligibleNow, same]
        · simpa [cachedDispatch, hit, eligibleNow] using stillSound

theorem cached_choice_eq_dispatch (version : Nat) (cache : RefusalCache α)
    (eligible : α → Bool) (queue : List α) (sound : CacheSound cache version eligible) :
    (cachedDispatch version cache eligible queue).choice = dispatch eligible queue :=
  (cached_dispatch_correct version cache eligible queue sound).1

theorem cached_dispatch_bounded (version : Nat) (cache : RefusalCache α)
    (eligible : α → Bool) (queue : List α) (bounded : CacheBounded cache version) :
    CacheBounded (cachedDispatch version cache eligible queue).cache version := by
  induction queue generalizing cache with
  | nil => exact bounded
  | cons ticket rest ih =>
    by_cases hit : cache ticket = some version
    · simpa [cachedDispatch, hit] using ih cache bounded
    · by_cases eligibleNow : eligible ticket = true
      · simpa [cachedDispatch, hit, eligibleNow] using bounded
      · simpa [cachedDispatch, hit, eligibleNow] using
          ih (recordRefusal cache ticket version) (record_refusal_bounded cache version ticket bounded)

/-- Restart each elementary decision from the full remaining queue. Version,
cache and eligibility traces are inputs; their correspondence to an actual
state-transition system is deliberately separate from this scheduling model. -/
def cachedQueueAt (initial : List α) (arrivals : Nat → List α)
    (eligible : Nat → α → Bool) (versions : Nat → Nat) (caches : Nat → RefusalCache α) :
    Nat → List α
  | 0 => initial ++ arrivals 0
  | n + 1 =>
      (cachedDispatch (versions n) (caches n) (eligible n)
        (cachedQueueAt initial arrivals eligible versions caches n)).choice.2 ++ arrivals (n + 1)

def cachedGrantAt (initial : List α) (arrivals : Nat → List α)
    (eligible : Nat → α → Bool) (versions : Nat → Nat) (caches : Nat → RefusalCache α)
    (n : Nat) : Option α :=
  (cachedDispatch (versions n) (caches n) (eligible n)
    (cachedQueueAt initial arrivals eligible versions caches n)).choice.1

/-- A sound cached rescan refines the entire uncached queue trace, so the
existing upstream-derived opportunity/overtaking/time results can be reused.
This theorem does not re-prove the finite predecessor invariant. -/
theorem cached_trace_refines (initial : List α) (arrivals : Nat → List α)
    (eligible : Nat → α → Bool) (versions : Nat → Nat) (caches : Nat → RefusalCache α)
    (sound : ∀ n, CacheSound (caches n) (versions n) (eligible n)) (n : Nat) :
    cachedQueueAt initial arrivals eligible versions caches n = queueAt initial arrivals eligible n ∧
      cachedGrantAt initial arrivals eligible versions caches n = grantAt initial arrivals eligible n := by
  have queues : ∀ k, cachedQueueAt initial arrivals eligible versions caches k =
      queueAt initial arrivals eligible k := by
    intro k
    induction k with
    | zero => rfl
    | succ k ih =>
      simp [cachedQueueAt, queueAt, ih,
        cached_choice_eq_dispatch (versions k) (caches k) (eligible k) _ (sound k)]
  refine ⟨queues n, ?_⟩
  simp [cachedGrantAt, grantAt, queues n,
    cached_choice_eq_dispatch (versions n) (caches n) (eligible n) _ (sound n)]

end DynamicEligibility.SupervisorScan
