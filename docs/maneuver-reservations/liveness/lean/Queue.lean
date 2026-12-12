import EligibleService

/-!
# Oldest admissible requests

The list order is the immutable total order of *request tickets*, including a
fixed tie-breaker. Later tickets are appended, including new jobs of a returning
robot. A refusal does not remove or move its ticket. Each elementary decision
re-evaluates admissibility and removes at most one, the first admissible ticket.

Admissibility is intentionally arbitrary here: it can depend on all resources,
the tentative post-state Banker test, and other guards. The temporal file makes
the additional liveness hypotheses explicit. The rank/opportunity kernel is
imported from the current upstream `EligibleService.lean`; this module supplies
a winner-aware selector and proves its correspondence to that kernel.
-/

namespace DynamicEligibility

variable {α : Type}

/-- Choose the first admissible ticket, retaining all refused tickets in order. -/
def dispatch (eligible : α → Bool) : List α → Option α × List α
  | [] => (none, [])
  | x :: xs =>
      if eligible x then (some x, xs)
      else
        let next := dispatch eligible xs
        (next.1, x :: next.2)

theorem selected_mem (eligible : α → Bool) (queue : List α) (winner : α)
    (selected : (dispatch eligible queue).1 = some winner) : winner ∈ queue := by
  induction queue with
  | nil => simp [dispatch] at selected
  | cons x xs ih =>
    by_cases hx : eligible x = true
    · have h : x = winner := by simpa [dispatch, hx] using selected
      simp [h]
    · have h : (dispatch eligible xs).1 = some winner := by
        simpa [dispatch, hx] using selected
      exact List.mem_cons_of_mem _ (ih h)

theorem selected_eligible (eligible : α → Bool) (queue : List α) (winner : α)
    (selected : (dispatch eligible queue).1 = some winner) : eligible winner = true := by
  induction queue with
  | nil => simp [dispatch] at selected
  | cons x xs ih =>
    by_cases hx : eligible x = true
    · have h : x = winner := by simpa [dispatch, hx] using selected
      simpa [h] using hx
    · apply ih
      simpa [dispatch, hx] using selected

theorem remaining_mem (eligible : α → Bool) (queue : List α) (ticket : α)
    (present : ticket ∈ (dispatch eligible queue).2) : ticket ∈ queue := by
  induction queue with
  | nil => simp [dispatch] at present
  | cons x xs ih =>
    by_cases hx : eligible x = true
    · have h : ticket ∈ xs := by simpa [dispatch, hx] using present
      exact List.mem_cons_of_mem _ h
    · have h : ticket = x ∨ ticket ∈ (dispatch eligible xs).2 := by
        simpa [dispatch, hx] using present
      rcases h with h | h
      · simp [h]
      · exact List.mem_cons_of_mem _ (ih h)

theorem dispatch_append (eligible : α → Bool) (front suffix : List α) :
    dispatch eligible (front ++ suffix) =
      if (dispatch eligible front).1 = none then
        ((dispatch eligible suffix).1, front ++ (dispatch eligible suffix).2)
      else
        ((dispatch eligible front).1, (dispatch eligible front).2 ++ suffix) := by
  induction front with
  | nil => simp [dispatch]
  | cons x xs ih =>
    by_cases hx : eligible x = true
    · simp [dispatch, hx]
    · by_cases hp : (dispatch eligible xs).1 = none
      · simp [dispatch, hx, ih, hp]
      · simp [dispatch, hx, ih, hp]

/-- No ticket behind the tag can pass it at a decision where the tag is
admissible. The prefix contains exactly its outstanding predecessors. -/
theorem eligible_selected_in_prefix (eligible : α → Bool)
    (older : List α) (tag : α) (younger : List α) (winner : α)
    (tagEligible : eligible tag = true)
    (selected : (dispatch eligible (older ++ tag :: younger)).1 = some winner) :
    winner ∈ older ∨ winner = tag := by
  by_cases hp : (dispatch eligible older).1 = none
  · right
    have h : tag = winner := by
      simpa [dispatch_append, hp, dispatch, tagEligible] using selected
    exact h.symm
  · left
    apply selected_mem eligible older winner
    simpa [dispatch_append, hp] using selected

/-- The winner-aware selector projects exactly to the upstream selector. -/
theorem grantFirst_dispatch (eligible : α → Bool) (queue : List α) :
    EligibleService.grantFirst eligible queue =
      if (dispatch eligible queue).1 = none then none else some (dispatch eligible queue).2 := by
  induction queue with
  | nil => simp [EligibleService.grantFirst, dispatch]
  | cons x xs ih =>
    by_cases hx : eligible x = true
    · simp [EligibleService.grantFirst, dispatch, hx]
    · by_cases hp : (dispatch eligible xs).1 = none
      · simp [EligibleService.grantFirst, dispatch, hx, ih, hp]
      · simp [EligibleService.grantFirst, dispatch, hx, ih, hp]

theorem no_selection_keeps_queue (eligible : α → Bool) (queue : List α)
    (noneSelected : (dispatch eligible queue).1 = none) :
    (dispatch eligible queue).2 = queue := by
  induction queue with
  | nil => rfl
  | cons x xs ih =>
    by_cases hx : eligible x = true
    · simp [dispatch, hx] at noneSelected
    · have htail : (dispatch eligible xs).1 = none := by
        simpa [dispatch, hx] using noneSelected
      simp [dispatch, hx, ih htail]

theorem grantFirst_getD_dispatch (eligible : α → Bool) (queue : List α) :
    (EligibleService.grantFirst eligible queue).getD queue = (dispatch eligible queue).2 := by
  rw [grantFirst_dispatch]
  by_cases hp : (dispatch eligible queue).1 = none
  · simp [hp, no_selection_keeps_queue eligible queue hp]
  · simp [hp]

/-- One complete upstream release is refined by the winner-aware dispatch.
This statement records identity/subset information; its proof does not repeat
upstream's rank argument. -/
theorem release_refines_dispatch (q : EligibleService.Queue α)
    (arrivals : List α) (eligible : α → Bool) (tag : α)
    (notSelected : (dispatch eligible (q.older ++ tag :: (q.younger ++ arrivals))).1 ≠ some tag) :
    ∃ remaining : EligibleService.Queue α,
      EligibleService.release q ⟨arrivals, eligible, eligible tag⟩ = some remaining ∧
      (dispatch eligible (q.older ++ tag :: (q.younger ++ arrivals))).2 =
        remaining.older ++ tag :: remaining.younger ∧
      (∀ ticket, ticket ∈ remaining.older → ticket ∈ q.older) := by
  by_cases hp : (dispatch eligible q.older).1 = none
  · have ht : eligible tag ≠ true := by
      intro he
      exact notSelected (by simp [dispatch_append, hp, dispatch, he])
    refine ⟨⟨q.older, (dispatch eligible (q.younger ++ arrivals)).2⟩, ?_, ?_, ?_⟩
    · have hfirst : EligibleService.grantFirst eligible q.older = none := by
        simp [grantFirst_dispatch, hp]
      simp [EligibleService.release, hfirst, ht, grantFirst_getD_dispatch]
    · simp [dispatch_append, hp, dispatch, ht]
    · intro ticket h
      exact h
  · refine ⟨⟨(dispatch eligible q.older).2, q.younger ++ arrivals⟩, ?_, ?_, ?_⟩
    · simp [EligibleService.release, grantFirst_dispatch, hp]
    · simp [dispatch_append, hp]
    · exact remaining_mem eligible q.older

/-- One-step rank is a corollary of the existing upstream opportunity theorem.
The predecessor subset is supplied by the refinement, for younger-winner counts. -/
theorem persistent_step_with_subset (eligible : α → Bool)
    (older : List α) (tag : α) (younger : List α)
    (notSelected : (dispatch eligible (older ++ tag :: younger)).1 ≠ some tag) :
    ∃ older' younger',
      (dispatch eligible (older ++ tag :: younger)).2 = older' ++ tag :: younger' ∧
      (∀ ticket, ticket ∈ older' → ticket ∈ older) ∧
      older'.length + (if eligible tag then 1 else 0) ≤ older.length := by
  obtain ⟨remaining, hrelease, hqueue, hsubset⟩ :=
    release_refines_dispatch ⟨older, younger⟩ [] eligible tag (by simpa using notSelected)
  have hhistory : EligibleService.waitingAfter ⟨older, younger⟩
      [⟨[], eligible, eligible tag⟩] = some remaining := by
    simp [EligibleService.waitingAfter, hrelease]
  have hrank := EligibleService.missed_eligible_opportunities hhistory
  refine ⟨remaining.older, remaining.younger, ?_, hsubset, ?_⟩
  · simpa using hqueue
  · simpa [EligibleService.opportunities] using hrank

/-- Convenience projection of the upstream-derived local invariant. -/
theorem persistent_step (eligible : α → Bool)
    (older : List α) (tag : α) (younger : List α)
    (notSelected : (dispatch eligible (older ++ tag :: younger)).1 ≠ some tag) :
    ∃ older' younger',
      (dispatch eligible (older ++ tag :: younger)).2 = older' ++ tag :: younger' ∧
      older'.length + (if eligible tag then 1 else 0) ≤ older.length := by
  obtain ⟨front, back, hqueue, _, hrank⟩ :=
    persistent_step_with_subset eligible older tag younger notSelected
  exact ⟨front, back, hqueue, hrank⟩

/-- The pending list immediately before the zero-based decision. New arrivals
are read before that decision. Same-tick ordering therefore belongs in the
arrival and admissibility inputs, not in an implicit continuity assumption. -/
def queueAt (initial : List α) (arrivals : Nat → List α)
    (eligible : Nat → α → Bool) : Nat → List α
  | 0 => initial ++ arrivals 0
  | n + 1 => (dispatch (eligible n) (queueAt initial arrivals eligible n)).2 ++ arrivals (n + 1)

def grantAt (initial : List α) (arrivals : Nat → List α)
    (eligible : Nat → α → Bool) (n : Nat) : Option α :=
  (dispatch (eligible n) (queueAt initial arrivals eligible n)).1

/-- Chronological upstream rounds corresponding to the first `n` decisions. -/
def observedRounds (arrivals : Nat → List α) (eligible : Nat → α → Bool)
    (tag : α) : Nat → List (EligibleService.Round α)
  | 0 => []
  | n + 1 => observedRounds arrivals eligible tag n ++
      [⟨arrivals n, eligible n, eligible n tag⟩]

theorem waitingAfter_append (q : EligibleService.Queue α)
    (front tail : List (EligibleService.Round α)) :
    EligibleService.waitingAfter q (front ++ tail) =
      (EligibleService.waitingAfter q front).bind (fun remaining =>
        EligibleService.waitingAfter remaining tail) := by
  induction front generalizing q with
  | nil => simp [EligibleService.waitingAfter]
  | cons r rs ih =>
    cases hrelease : EligibleService.release q r with
    | none => simp [EligibleService.waitingAfter, hrelease]
    | some remaining => simp [EligibleService.waitingAfter, hrelease, ih]

theorem opportunities_append (front tail : List (EligibleService.Round α)) :
    EligibleService.opportunities (front ++ tail) =
      EligibleService.opportunities front + EligibleService.opportunities tail := by
  induction front with
  | nil => simp [EligibleService.opportunities]
  | cons r rs ih => simp [EligibleService.opportunities, ih, Nat.add_assoc]

/-- Full finite-history refinement to the current upstream `waitingAfter`.
The upstream remaining queue is after decision `n-1`; `queueAt n` additionally
contains arrivals read immediately before decision `n`. The relation also tracks
the identities of remaining predecessors, which the upstream rank theorem does
not expose. No rank or opportunity inequality is reproved here. -/
theorem pending_refinement (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool) (n : Nat)
    (notYet : ∀ k, k < n → grantAt (older ++ tag :: younger) arrivals eligible k ≠ some tag) :
    ∃ remaining : EligibleService.Queue α,
      EligibleService.waitingAfter ⟨older, younger⟩ (observedRounds arrivals eligible tag n) =
        some remaining ∧
      queueAt (older ++ tag :: younger) arrivals eligible n =
        remaining.older ++ tag :: (remaining.younger ++ arrivals n) ∧
      (∀ ticket, ticket ∈ remaining.older → ticket ∈ older) := by
  induction n with
  | zero =>
    refine ⟨⟨older, younger⟩, ?_, ?_, ?_⟩
    · simp [observedRounds, EligibleService.waitingAfter]
    · simp [queueAt, List.append_assoc]
    · intro ticket h
      exact h
  | succ n ih =>
    obtain ⟨remaining, hhistory, hqueue, hsubset⟩ :=
      ih (fun k hk => notYet k (by omega))
    have hnot : (dispatch (eligible n)
        (remaining.older ++ tag :: (remaining.younger ++ arrivals n))).1 ≠ some tag := by
      simpa [grantAt, hqueue] using notYet n (Nat.lt_succ_self n)
    obtain ⟨next, hrelease, hrest, hsub'⟩ :=
      release_refines_dispatch remaining (arrivals n) (eligible n) tag hnot
    refine ⟨next, ?_, ?_, ?_⟩
    · simp [observedRounds, waitingAfter_append, hhistory,
        EligibleService.waitingAfter, hrelease]
    · simp [queueAt, hqueue, hrest, List.append_assoc]
    · intro ticket h
      exact hsubset ticket (hsub' ticket h)

end DynamicEligibility
