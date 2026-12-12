import ThreeCirclesPermits

/-! Conservative extra clearance in millimetres beyond both inflated permits
of the 40 mm allowance regression fixture. Each theorem adds the indicated
margin to one radius before checking every outgoing/incoming subarc pair. -/

namespace CurrentPermitClearances
open PermitGeometry ThreeCirclesPermits

private def withMargin (p : Permit) (mm : Nat) : Permit :=
  {p with radius := p.radius + (mm : Rat) / 1000}

theorem rewrite01_mm : checkPermits [⟨1, 0⟩, ⟨0, 1⟩]
    (withMargin rewrite0 1084) rewrite1 = true := by decide +kernel

theorem rewrite02_mm : checkPermits [⟨-1, 0⟩, ⟨0, 1⟩, ⟨(-3/5), (4/5)⟩]
    (withMargin rewrite0 11) rewrite2 = true := by decide +kernel

theorem rewrite12_mm : checkPermits [⟨-1, 0⟩]
    (withMargin rewrite1 36) rewrite2 = true := by decide +kernel

theorem grant01_mm : checkPermits [⟨1, 0⟩, ⟨0, 1⟩]
    (withMargin grant0 2001) grant1 = true := by decide +kernel

theorem grant02_mm : checkPermits [⟨1, 0⟩, ⟨-1, 0⟩, ⟨0, 1⟩, ⟨(3/5), (4/5)⟩, ⟨(5/13), (12/13)⟩]
    (withMargin grant0 59) grant2 = true := by decide +kernel

theorem grant12_mm : checkPermits [⟨-1, 0⟩]
    (withMargin grant1 36) grant2 = true := by decide +kernel

end CurrentPermitClearances
