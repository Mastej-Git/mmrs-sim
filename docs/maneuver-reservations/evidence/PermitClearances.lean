import ThreeCirclesPermits

/-!
Extra clearance beyond the two recorded inflated radii, in millimetres.
Run `lake env lean /path/to/PermitClearances.lean` in the verification package.
Each check enlarges the first envelope by the stated margin before testing every
old/new pair of curve pieces. Disjointness leaves that margin between the
original inflated envelopes.
-/

open PermitGeometry ThreeCirclesPermits

namespace PermitClearances

private def withMargin (p : Permit) (mm : Nat) : Permit :=
  {p with radius := p.radius + (mm : Rat) / 1000}

theorem rewrite01_mm : checkPermits [⟨1, 0⟩, ⟨0, 1⟩]
    (withMargin rewrite0 1092) rewrite1 = true := by decide +kernel

theorem rewrite02_mm : checkPermits [⟨-1, 0⟩, ⟨0, 1⟩, ⟨(-3/5), (4/5)⟩, ⟨(-4/5), (3/5)⟩]
    (withMargin rewrite0 27) rewrite2 = true := by decide +kernel

theorem rewrite12_mm : checkPermits [⟨-1, 0⟩]
    (withMargin rewrite1 76) rewrite2 = true := by decide +kernel

theorem grant01_mm : checkPermits [⟨1, 0⟩, ⟨0, 1⟩]
    (withMargin grant0 2001) grant1 = true := by decide +kernel

theorem grant02_mm : checkPermits [⟨1, 0⟩, ⟨-1, 0⟩, ⟨0, 1⟩, ⟨(3/5), (4/5)⟩, ⟨(7/25), (24/25)⟩]
    (withMargin grant0 29) grant2 = true := by decide +kernel

theorem grant12_mm : checkPermits [⟨-1, 0⟩]
    (withMargin grant1 76) grant2 = true := by decide +kernel

/-- Offsetting the two centres by +r_a d and -r_b d produces two rational
points. Test membership in the inflated discs *and* in the incoming parameter
intervals, then compare the distance of these points with the proposed gap. -/
private def withinGap (a b : Permit) (ia ib : Nat) (ta tb : Rat)
    (d : Point Rat) (gap : Rat) : Bool :=
  match a.after[ia]?, b.after[ib]? with
  | some sa, some sb =>
    let ca := eval sa.parent ta
    let cb := eval sb.parent tb
    let x : Point Rat := ⟨ca.x + a.radius*d.x, ca.y + a.radius*d.y⟩
    let y : Point Rat := ⟨cb.x - b.radius*d.x, cb.y - b.radius*d.y⟩
    letI : Decidable (inDisc x ca a.radius) := by unfold inDisc; infer_instance
    letI : Decidable (inDisc y cb b.radius) := by unfold inDisc; infer_instance
    decide (sa.lo ≤ ta ∧ ta ≤ sa.hi ∧ sb.lo ≤ tb ∧ tb ≤ sb.hi ∧
      inDisc x ca a.radius ∧ inDisc y cb b.radius ∧ 0 < gap ∧
      (x.x-y.x)^2 + (x.y-y.y)^2 < gap^2)
  | _, _ => false

theorem grant02_within_182mm :
    withinGap grant0 grant2 3 1 (1/16) (11/16) ⟨60/229, 221/229⟩ (182/1000) = true :=
  by decide +kernel

end PermitClearances
