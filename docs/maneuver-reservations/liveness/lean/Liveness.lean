import Queue

/-! Quantitative liveness for the concrete queue in `Queue.lean`.

Theorems count elementary *decision instants*. Eligibility between sampled
decisions is not enough. No recurrence, timing, or resource release property is
deduced from a Banker-safe state alone. The finite rank and opportunity results
are wrappers around the current upstream `EligibleService` theorems, transported
through the full history refinement in `Queue.lean`.
-/

namespace DynamicEligibility

variable {α : Type}

/-- Number of true observations at indices strictly below `n`. -/
def countTrue (test : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => countTrue test n + (if test n then 1 else 0)

theorem countTrue_mono (test : Nat → Bool) {a b : Nat} (h : a ≤ b) :
    countTrue test a ≤ countTrue test b := by
  induction b with
  | zero =>
    have ha : a = 0 := by omega
    subst a
    exact Nat.le_refl _
  | succ b ih =>
    by_cases hab : a ≤ b
    · have hh := ih hab
      simp only [countTrue]
      split <;> omega
    · have ha : a = b + 1 := by omega
      subst a
      exact Nat.le_refl _

theorem countTrue_pointwise (p q : Nat → Bool) (n : Nat)
    (implies : ∀ k, k < n → p k = true → q k = true) :
    countTrue p n ≤ countTrue q n := by
  induction n with
  | zero => simp [countTrue]
  | succ n ih =>
    have previous := ih (fun k hk => implies k (by omega))
    have current := implies n (Nat.lt_succ_self n)
    simp only [countTrue]
    cases hp : p n <;> cases hq : q n <;> simp_all <;> omega

/-- The upstream opportunity count equals this module's sampled count. -/
theorem observed_opportunities (arrivals : Nat → List α) (eligible : Nat → α → Bool)
    (tag : α) (n : Nat) :
    EligibleService.opportunities (observedRounds arrivals eligible tag n) =
      countTrue (fun k => eligible k tag) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp [observedRounds, opportunities_append, EligibleService.opportunities, countTrue, ih]

/-- Transport the upstream rank invariant to the winner-aware trace. The
predecessor-subset statement comes from the full finite-history refinement;
the rank inequality is supplied directly by `missed_eligible_opportunities`.
-/
theorem pending_rank_bound (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool) (n : Nat)
    (notYet : ∀ k, k < n → grantAt (older ++ tag :: younger) arrivals eligible k ≠ some tag) :
    ∃ older' younger',
      queueAt (older ++ tag :: younger) arrivals eligible n = older' ++ tag :: younger' ∧
      (∀ ticket, ticket ∈ older' → ticket ∈ older) ∧
      older'.length + countTrue (fun k => eligible k tag) n ≤ older.length := by
  obtain ⟨remaining, hhistory, hqueue, hsubset⟩ :=
    pending_refinement older tag younger arrivals eligible n notYet
  have hrank := EligibleService.missed_eligible_opportunities hhistory
  refine ⟨remaining.older, remaining.younger ++ arrivals n, hqueue, hsubset, ?_⟩
  simpa [observed_opportunities] using hrank

/-- Winner-aware version of the existing upstream opportunity theorem.
No separate opportunity-bound proof is maintained in this companion. -/
theorem served_of_enough_eligible (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool) (n : Nat)
    (enough : older.length < countTrue (fun k => eligible k tag) n) :
    ∃ k, k < n ∧ grantAt (older ++ tag :: younger) arrivals eligible k = some tag := by
  apply Classical.byContradiction
  intro never
  have notYet : ∀ k, k < n → grantAt (older ++ tag :: younger) arrivals eligible k ≠ some tag := by
    intro k hk hgrant
    exact never ⟨k, hk, hgrant⟩
  obtain ⟨remaining, hhistory, _, _⟩ :=
    pending_refinement older tag younger arrivals eligible n notYet
  have finished := EligibleService.served_by_eligible_opportunity ⟨older, younger⟩
    (observedRounds arrivals eligible tag n) (by simpa [observed_opportunities] using enough)
  simp [hhistory] at finished

def RecurrentlyObserved (test : Nat → Bool) : Prop :=
  ∀ start, ∃ k, start ≤ k ∧ test k = true

theorem recurrent_count_unbounded (test : Nat → Bool)
    (recurrent : RecurrentlyObserved test) (m : Nat) :
    ∃ n, m < countTrue test n := by
  induction m with
  | zero =>
    obtain ⟨k, _, hk⟩ := recurrent 0
    refine ⟨k + 1, ?_⟩
    simp [countTrue, hk]
  | succ m ih =>
    obtain ⟨n, hn⟩ := ih
    obtain ⟨k, hnk, hk⟩ := recurrent n
    have hmono := countTrue_mono test hnk
    refine ⟨k + 1, ?_⟩
    simp only [countTrue, hk, ↓reduceIte]
    omega

/-- Strongly recurrent *sampled* admissibility is sufficient even when it is
not persistent. Later arrivals do not change the finite predecessor budget. -/
theorem recurrent_eventually_served (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool)
    (recurrent : RecurrentlyObserved (fun k => eligible k tag)) :
    ∃ k, grantAt (older ++ tag :: younger) arrivals eligible k = some tag := by
  obtain ⟨n, hn⟩ := recurrent_count_unbounded _ recurrent older.length
  obtain ⟨k, _, hk⟩ := served_of_enough_eligible older tag younger arrivals eligible n hn
  exact ⟨k, hk⟩

/-- A continuously admissible suffix supplies one opportunity per decision. -/
theorem continuous_suffix_count (test : Nat → Bool) (start : Nat)
    (continuous : ∀ k, start ≤ k → test k = true) (count : Nat) :
    count ≤ countTrue test (start + count) := by
  induction count with
  | zero => simp
  | succ count ih =>
    have he := continuous (start + count) (by omega)
    change count + 1 ≤ countTrue test (start + count) + (if test (start + count) then 1 else 0)
    simp only [he, ↓reduceIte]
    omega

theorem continuous_suffix_service (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool) (start : Nat)
    (continuous : ∀ k, start ≤ k → eligible k tag = true) :
    ∃ k, k ≤ start + older.length ∧
      grantAt (older ++ tag :: younger) arrivals eligible k = some tag := by
  have enough := continuous_suffix_count (fun k => eligible k tag) start continuous (older.length + 1)
  obtain ⟨k, hk, hgrant⟩ := served_of_enough_eligible older tag younger arrivals eligible
    (start + (older.length + 1)) (by omega)
  exact ⟨k, by omega, hgrant⟩

/-- Every window of `width` sampled decisions contains an admissible one.
The first window starts at the tagged request's admission to the pending list. -/
def BoundedGaps (test : Nat → Bool) (width : Nat) : Prop :=
  ∀ start, ∃ k, start ≤ k ∧ k < start + width ∧ test k = true

theorem windows_supply_count (test : Nat → Bool) (width : Nat)
    (gaps : BoundedGaps test width) (windows : Nat) :
    windows ≤ countTrue test (windows * width) := by
  induction windows with
  | zero => simp [countTrue]
  | succ windows ih =>
    obtain ⟨k, hstart, hend, hk⟩ := gaps (windows * width)
    have hbefore := countTrue_mono test hstart
    have bound : k + 1 ≤ (windows + 1) * width := by
      rw [Nat.add_mul]
      omega
    have hafter := countTrue_mono test bound
    simp only [countTrue, hk, ↓reduceIte] at hafter
    omega

theorem bounded_gaps_service (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool) (width : Nat)
    (gaps : BoundedGaps (fun k => eligible k tag) width) :
    ∃ k, k < (older.length + 1) * width ∧
      grantAt (older ++ tag :: younger) arrivals eligible k = some tag := by
  apply served_of_enough_eligible
  have h := windows_supply_count _ width gaps (older.length + 1)
  omega

/-- Integer-clock waiting bound. If the first decision is at most `delta` after
`start` and subsequent decisions obey the displayed clock envelope, the grant
occurs by `start + (m+1)*width*delta`. This is a grant-time bound, not a physical
maneuver-completion guarantee. -/
theorem bounded_wait (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool) (width delta start : Nat)
    (clock : Nat → Nat)
    (gaps : BoundedGaps (fun k => eligible k tag) width)
    (clockBound : ∀ k, clock k ≤ start + (k + 1) * delta) :
    ∃ k, grantAt (older ++ tag :: younger) arrivals eligible k = some tag ∧
      clock k ≤ start + ((older.length + 1) * width) * delta := by
  obtain ⟨k, hk, hgrant⟩ := bounded_gaps_service older tag younger arrivals eligible width gaps
  refine ⟨k, hgrant, ?_⟩
  have hindex : k + 1 ≤ (older.length + 1) * width := by omega
  exact Nat.le_trans (clockBound k)
    (Nat.add_le_add_left (Nat.mul_le_mul_right delta hindex) start)

/-- A recurrence contract is required only while the original ticket remains
unserved. After its grant, it imposes no conditions on the input predicate. -/
def RecurrentWhilePending (test : Nat → Bool) (grants : Nat → Option α) (tag : α) : Prop :=
  ∀ start, (∀ k, k < start → grants k ≠ some tag) →
    ∃ k, start ≤ k ∧ test k = true

theorem recurrent_while_pending_served (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool)
    (recurrence : RecurrentWhilePending (fun k => eligible k tag)
      (grantAt (older ++ tag :: younger) arrivals eligible) tag) :
    ∃ k, grantAt (older ++ tag :: younger) arrivals eligible k = some tag := by
  apply Classical.byContradiction
  intro never
  have hnever : ∀ k, grantAt (older ++ tag :: younger) arrivals eligible k ≠ some tag := by
    intro k hk
    exact never ⟨k, hk⟩
  have recur : RecurrentlyObserved (fun k => eligible k tag) := by
    intro start
    exact recurrence start (fun k _ => hnever k)
  exact never (recurrent_eventually_served older tag younger arrivals eligible recur)

def BoundedGapsWhilePending (test : Nat → Bool) (grants : Nat → Option α)
    (tag : α) (width : Nat) : Prop :=
  ∀ start, (∀ k, k < start → grants k ≠ some tag) →
    ∃ k, start ≤ k ∧ k < start + width ∧ test k = true

/-- Finite version of the window lemma: no property after `limit` is used. -/
theorem windows_supply_count_below (test : Nat → Bool) (width limit : Nat)
    (gaps : ∀ start, start + width ≤ limit →
      ∃ k, start ≤ k ∧ k < start + width ∧ test k = true)
    (windows : Nat) (within : windows * width ≤ limit) :
    windows ≤ countTrue test (windows * width) := by
  induction windows with
  | zero => simp [countTrue]
  | succ windows ih =>
    have hwindow : windows * width + width ≤ limit := by
      simpa [Nat.add_mul] using within
    have hprevious := ih (by omega)
    obtain ⟨k, hstart, hend, hk⟩ := gaps (windows * width) hwindow
    have hbefore := countTrue_mono test hstart
    have bound : k + 1 ≤ (windows + 1) * width := by
      rw [Nat.add_mul]
      omega
    have hafter := countTrue_mono test bound
    simp only [countTrue, hk, ↓reduceIte] at hafter
    omega

theorem bounded_gaps_while_pending_service (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool) (width : Nat)
    (gaps : BoundedGapsWhilePending (fun k => eligible k tag)
      (grantAt (older ++ tag :: younger) arrivals eligible) tag width) :
    ∃ k, k < (older.length + 1) * width ∧
      grantAt (older ++ tag :: younger) arrivals eligible k = some tag := by
  apply Classical.byContradiction
  intro never
  have notYet : ∀ k, k < (older.length + 1) * width →
      grantAt (older ++ tag :: younger) arrivals eligible k ≠ some tag := by
    intro k hk hgrant
    exact never ⟨k, hk, hgrant⟩
  have finiteGaps : ∀ start, start + width ≤ (older.length + 1) * width →
      ∃ k, start ≤ k ∧ k < start + width ∧ eligible k tag = true := by
    intro start hstart
    exact gaps start (fun k hk => notYet k (by omega))
  have enough := windows_supply_count_below (fun k => eligible k tag) width
    ((older.length + 1) * width) finiteGaps (older.length + 1) (Nat.le_refl _)
  obtain ⟨_, _, _, _, hrank⟩ := pending_rank_bound older tag younger arrivals eligible
    ((older.length + 1) * width) notYet
  omega

theorem bounded_wait_while_pending (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool) (width delta start : Nat)
    (clock : Nat → Nat)
    (gaps : BoundedGapsWhilePending (fun k => eligible k tag)
      (grantAt (older ++ tag :: younger) arrivals eligible) tag width)
    (clockBound : ∀ k, clock k ≤ start + (k + 1) * delta) :
    ∃ k, grantAt (older ++ tag :: younger) arrivals eligible k = some tag ∧
      clock k ≤ start + ((older.length + 1) * width) * delta := by
  obtain ⟨k, hk, hgrant⟩ :=
    bounded_gaps_while_pending_service older tag younger arrivals eligible width gaps
  refine ⟨k, hgrant, ?_⟩
  have hindex : k + 1 ≤ (older.length + 1) * width := by omega
  exact Nat.le_trans (clockBound k)
    (Nat.add_le_add_left (Nat.mul_le_mul_right delta hindex) start)

/-- Accumulate a first-decision delay and per-decision delay bounds into the
clock envelope used above. Integer units may be ticks, microseconds, or another
fixed common unit; assigning those units to physical execution is external. -/
theorem clock_envelope_of_step_bound (clock : Nat → Nat) (start delta : Nat)
    (first : clock 0 ≤ start + delta)
    (step : ∀ n, clock (n + 1) ≤ clock n + delta) :
    ∀ k, clock k ≤ start + (k + 1) * delta := by
  intro k
  induction k with
  | zero => simpa using first
  | succ k ih =>
    have hstep := step k
    have hmul : (k + 1 + 1) * delta = (k + 1) * delta + delta := by
      simp [Nat.add_mul]
    omega

/-- Direct first-delay/inter-decision-delay version of the grant-time bound. -/
theorem bounded_wait_from_step_delays (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool) (width delta start : Nat)
    (clock : Nat → Nat)
    (gaps : BoundedGapsWhilePending (fun k => eligible k tag)
      (grantAt (older ++ tag :: younger) arrivals eligible) tag width)
    (first : clock 0 ≤ start + delta)
    (step : ∀ n, clock (n + 1) ≤ clock n + delta) :
    ∃ k, grantAt (older ++ tag :: younger) arrivals eligible k = some tag ∧
      clock k ≤ start + ((older.length + 1) * width) * delta := by
  exact bounded_wait_while_pending older tag younger arrivals eligible width delta start clock gaps
    (clock_envelope_of_step_bound clock start delta first step)

def grantCount (grants : Nat → Option α) : Nat → Nat :=
  countTrue (fun k => (grants k).isSome)

def blockedGrantCount (test : Nat → Bool) (grants : Nat → Option α) : Nat → Nat :=
  countTrue (fun k => !test k && (grants k).isSome)

theorem grant_count_partition_bound (test : Nat → Bool)
    (grants : Nat → Option α) (n : Nat) :
    grantCount grants n ≤ countTrue test n + blockedGrantCount test grants n := by
  induction n with
  | zero => simp [grantCount, blockedGrantCount, countTrue]
  | succ n ih =>
    simp only [grantCount, blockedGrantCount, countTrue] at *
    by_cases he : test n = true <;>
      by_cases hg : (grants n).isSome = true <;> simp_all <;> omega

/-- With an external budget `I` for grants during tagged inadmissibility,
at most `m+I` other grants can occur before tagged service. Without that budget,
the bound is deliberately trace-dependent. -/
theorem total_grants_before_service (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool) (n : Nat)
    (notYet : ∀ k, k < n → grantAt (older ++ tag :: younger) arrivals eligible k ≠ some tag) :
    grantCount (grantAt (older ++ tag :: younger) arrivals eligible) n ≤ older.length +
      blockedGrantCount (fun k => eligible k tag)
        (grantAt (older ++ tag :: younger) arrivals eligible) n := by
  obtain ⟨_, _, _, _, hrank⟩ := pending_rank_bound older tag younger arrivals eligible n notYet
  have hpartition := grant_count_partition_bound (fun k => eligible k tag)
    (grantAt (older ++ tag :: younger) arrivals eligible) n
  omega

/-- Static younger-ticket labels are false on the tag and all its initial
predecessors. When the tag is eligible, no such labelled ticket is selected. -/
theorem no_younger_at_eligible_decision (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool)
    (isYounger : α → Bool) (tagLabel : isYounger tag = false)
    (olderLabels : ∀ ticket, ticket ∈ older → isYounger ticket = false) (n : Nat)
    (notYet : ∀ k, k < n → grantAt (older ++ tag :: younger) arrivals eligible k ≠ some tag)
    (tagEligible : eligible n tag = true) (winner : α)
    (selected : grantAt (older ++ tag :: younger) arrivals eligible n = some winner) :
    isYounger winner = false := by
  obtain ⟨front, back, hqueue, hsubset, _⟩ :=
    pending_rank_bound older tag younger arrivals eligible n notYet
  have hselected : (dispatch (eligible n) (front ++ tag :: back)).1 = some winner := by
    simpa [grantAt, hqueue] using selected
  rcases eligible_selected_in_prefix (eligible n) front tag back winner tagEligible hselected with h | h
  · exact olderLabels winner (hsubset winner h)
  · simpa [h] using tagLabel

def youngerGrantCount (isYounger : α → Bool) (grants : Nat → Option α) : Nat → Nat :=
  countTrue (fun k => match grants k with | none => false | some ticket => isYounger ticket)

/-- Total younger overtakes are bounded by grants made while the tagged request
was inadmissible. In particular, eligible younger overtakes are exactly zero. -/
theorem younger_grants_before_service (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) (eligible : Nat → α → Bool)
    (isYounger : α → Bool) (tagLabel : isYounger tag = false)
    (olderLabels : ∀ ticket, ticket ∈ older → isYounger ticket = false) (n : Nat)
    (notYet : ∀ k, k < n → grantAt (older ++ tag :: younger) arrivals eligible k ≠ some tag) :
    youngerGrantCount isYounger (grantAt (older ++ tag :: younger) arrivals eligible) n ≤
      blockedGrantCount (fun k => eligible k tag)
        (grantAt (older ++ tag :: younger) arrivals eligible) n := by
  apply countTrue_pointwise
  intro k hk hyoung
  cases hg : grantAt (older ++ tag :: younger) arrivals eligible k with
  | none => simp [hg] at hyoung
  | some winner =>
    have hwinner : isYounger winner = true := by simpa [hg] using hyoung
    have hnotEligible : eligible k tag ≠ true := by
      intro he
      have hlabel := no_younger_at_eligible_decision older tag younger arrivals eligible
        isYounger tagLabel olderLabels k (fun j hj => notYet j (by omega)) he winner hg
      simp [hlabel] at hwinner
    simp [hnotEligible]

end DynamicEligibility
