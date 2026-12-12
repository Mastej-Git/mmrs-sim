import Liveness

/-! An arbitrary finite wait is possible without even one intervening grant.
This separates starvation freedom and grant-count bounds from a uniform bound
in decisions or elapsed time. The resource-specific infinite counterexamples
are in `ResourceExamples.lean`.
-/

namespace DynamicEligibility.Counterexamples

/-- The sole tagged request becomes permanently admissible at decision `delay`.
It can model a single externally held resource whose release is finite but has
no uniform upper bound. -/
def delayed (delay : Nat) (n : Nat) (_ticket : Unit) : Bool := decide (delay ≤ n)

theorem delayed_pending (delay n : Nat) (hn : n ≤ delay) :
    queueAt [()] (fun _ => []) (delayed delay) n = [()] := by
  induction n with
  | zero => simp [queueAt]
  | succ n ih =>
    have hprevious := ih (by omega)
    have hnot : ¬delay ≤ n := by omega
    simp [queueAt, hprevious, dispatch, delayed, hnot]

theorem no_grant_before_delay (delay n : Nat) (hn : n < delay) :
    grantAt [()] (fun _ => []) (delayed delay) n = none := by
  have hnot : ¬delay ≤ n := by omega
  simp [grantAt, delayed_pending delay n (by omega), dispatch, delayed, hnot]

theorem grant_at_delay (delay : Nat) :
    grantAt [()] (fun _ => []) (delayed delay) delay = some () := by
  simp [grantAt, delayed_pending, dispatch, delayed]

theorem delayed_eventually_continuous (delay : Nat) :
    ∀ n, delay ≤ n → delayed delay n () = true := by
  intro n hn
  simp [delayed, hn]

theorem zero_intervening_grants (delay : Nat) :
    grantCount (grantAt [()] (fun _ => []) (delayed delay)) delay = 0 := by
  suffices general : ∀ n, n ≤ delay →
      grantCount (grantAt [()] (fun _ => []) (delayed delay)) n = 0 by
    exact general delay (Nat.le_refl _)
  intro n hn
  induction n with
  | zero => rfl
  | succ n ih =>
    have before := ih (by omega)
    have hg := no_grant_before_delay delay n (by omega)
    simp only [grantCount, countTrue] at *
    simp [hg, before]

/-- For every proposed decision deadline, an eventually continuously admissible
tag with no predecessors and no competitors can miss that deadline. -/
theorem no_uniform_wait_bound (deadline : Nat) :
    ∃ delay,
      (∀ n, n ≤ deadline → grantAt [()] (fun _ => []) (delayed delay) n = none) ∧
      grantAt [()] (fun _ => []) (delayed delay) delay = some () ∧
      grantCount (grantAt [()] (fun _ => []) (delayed delay)) delay = 0 ∧
      (∀ n, delay ≤ n → delayed delay n () = true) := by
  refine ⟨deadline + 1, ?_, grant_at_delay _, zero_intervening_grants _, delayed_eventually_continuous _⟩
  intro n hn
  exact no_grant_before_delay _ n (by omega)

end DynamicEligibility.Counterexamples
