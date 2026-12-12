import PermitGeometry

/-! A certificate tree keeps the original parameter interval in the theorem.
Each internal node bisects a specified segment at its exact rational midpoint. -/
namespace SubdividedPermits
open Lean.Grind Std PermitGeometry

def firstHalf (s : Segment) : Segment := {s with hi := (s.lo + s.hi) * (1/2)}
def secondHalf (s : Segment) : Segment := {s with lo := (s.lo + s.hi) * (1/2)}

inductive Certificate
  | axis (direction : Point Rat)
  | splitA (left right : Certificate)
  | splitB (left right : Certificate)
  deriving Repr

def Certificate.check (a b : Segment) (ra rb : Rat) : Certificate → Bool
  | .axis d => checkPair d a b ra rb
  | .splitA l r => l.check (firstHalf a) b ra rb && r.check (secondHalf a) b ra rb
  | .splitB l r => l.check a (firstHalf b) ra rb && r.check a (secondHalf b) ra rb

variable {K : Type} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

theorem sweeps_half (e : Embedding K) {s : Segment} {r : Rat} {p : Point K}
    (h : Sweeps e s r p) :
    Sweeps e (firstHalf s) r p ∨ Sweeps e (secondHalf s) r p := by
  obtain ⟨t, h0, h1, ht⟩ := h
  have two : e.lift (1/2) + e.lift (1/2) = 1 := by
    rw [← e.add, show (1/2 : Rat) + 1/2 = 1 by decide +kernel, e.one]
  have double_half (x : K) : (x+x) * e.lift (1/2) = x := by
    calc (x+x) * e.lift (1/2) = x * (e.lift (1/2) + e.lift (1/2)) := by grind
         _ = x := by rw [two]; grind
  by_cases low : t+t ≤ 1
  · left
    refine ⟨t+t, by grind, low, ?_⟩
    have eq : mix (t+t) (e.lift s.lo) (e.lift ((s.lo + s.hi) * (1/2))) =
        mix t (e.lift s.lo) (e.lift s.hi) := by
      rw [e.mul, e.add]
      have := double_half t
      simp only [mix]
      grind
    simpa only [firstHalf, eq] using ht
  · right
    refine ⟨t+t-1, by grind, by grind, ?_⟩
    have eq : mix (t+t-1) (e.lift ((s.lo + s.hi) * (1/2))) (e.lift s.hi) =
        mix t (e.lift s.lo) (e.lift s.hi) := by
      rw [e.mul, e.add]
      have := double_half t
      simp only [mix]
      grind
    simpa only [secondHalf, eq] using ht

theorem Certificate.sound (e : Embedding K) (c : Certificate) {a b : Segment} {ra rb : Rat}
    (ok : c.check a b ra rb = true) (p : Point K) :
    ¬ (Sweeps e a ra p ∧ Sweeps e b rb p) := by
  induction c generalizing a b with
  | axis d => exact checkPair_sound e ok p
  | splitA l r il ir =>
    obtain ⟨left, right⟩ := Bool.and_eq_true_iff.mp ok
    rintro ⟨ha,hb⟩
    rcases sweeps_half e ha with h | h
    · exact il left ⟨h,hb⟩
    · exact ir right ⟨h,hb⟩
  | splitB l r il ir =>
    obtain ⟨left, right⟩ := Bool.and_eq_true_iff.mp ok
    rintro ⟨ha,hb⟩
    rcases sweeps_half e hb with h | h
    · exact il left ⟨ha,h⟩
    · exact ir right ⟨ha,h⟩

/-- Each row supplies a certificate for every segment of the second permit. -/
def checkRow (a : Segment) (ra rb : Rat) : List Segment → List Certificate → Bool
  | [], [] => true
  | b::bs, c::cs => c.check a b ra rb && checkRow a ra rb bs cs
  | _, _ => false

def checkRows (bs : List Segment) (ra rb : Rat) : List Segment → List (List Certificate) → Bool
  | [], [] => true
  | a::as, row::rest => checkRow a ra rb bs row && checkRows bs ra rb as rest
  | _, _ => false

private theorem row_sound (e : Embedding K) {a b ra rb p} {bs cs}
    (h : checkRow a ra rb bs cs = true) (hb : b ∈ bs) :
    ¬ (Sweeps e a ra p ∧ Sweeps e b rb p) := by
  induction bs generalizing cs with
  | nil => simp at hb
  | cons y ys ih =>
    cases cs with
    | nil => simp [checkRow] at h
    | cons c tail =>
      obtain ⟨ok, rest⟩ := Bool.and_eq_true_iff.mp h
      rcases List.mem_cons.mp hb with rfl | hin
      · exact Certificate.sound e c ok p
      · exact ih rest hin

theorem rows_sound (e : Embedding K) {as bs certs ra rb}
    (h : checkRows bs ra rb as certs = true) {a b p} (ha : a ∈ as) (hb : b ∈ bs) :
    ¬ (Sweeps e a ra p ∧ Sweeps e b rb p) := by
  induction as generalizing certs with
  | nil => simp at ha
  | cons x xs ih =>
    cases certs with
    | nil => simp [checkRows] at h
    | cons row rest =>
      obtain ⟨ok, tail⟩ := Bool.and_eq_true_iff.mp h
      rcases List.mem_cons.mp ha with rfl | hin
      · exact row_sound e ok hb
      · exact ih tail hin

end SubdividedPermits
