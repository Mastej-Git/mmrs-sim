import PermitGeometry

namespace PermitGeometry.Tests

private def line (x0 y0 x1 y1 : Rat) : Segment :=
  ⟨⟨⟨x0, y0⟩, ⟨(x0+x1)/2, (y0+y1)/2⟩, ⟨x1, y1⟩⟩, 0, 1⟩
private def stationary (x y : Rat) := line x y x y
private def disk (s : Segment) : Permit := ⟨[s], [s], 1/2⟩
private def right : Point Rat := ⟨1, 0⟩

-- A strict gap succeeds. Closed tangency, a non-unit normal and an empty
-- old permit each fail even when the remaining data look separated.
example : checkPermits [right] (disk (stationary 0 0)) (disk (stationary 2 0)) = true := by decide +kernel
example : checkPermits [right] (disk (stationary 0 0)) (disk (stationary 1 0)) = false := by decide +kernel
example : checkPermits [⟨2,0⟩] (disk (stationary 0 0)) (disk (stationary 1 0)) = false := by decide +kernel
example : checkPermits [right] ⟨[], [stationary 0 0], 0⟩ (disk (stationary 2 0)) = false := by decide +kernel

-- Only the outgoing permit crosses the other robot's live path, in the
-- interior. Checking only the incoming replacement would miss this case.
example : checkPermits [right, ⟨0,1⟩]
    ⟨[line (-2) 0 2 0], [stationary (-3) 0], 0⟩
    ⟨[line 0 (-2) 0 2], [line 0 (-2) 0 2], 0⟩ = false := by decide +kernel

-- A valid local interval of a longer parent curve can be clear even when
-- its parent crosses the obstacle. Reversing the interval is invalid.
private def parent := line 0 0 10 0
example : checkPair right {parent with hi := 1/4} (stationary 5 0) 0 0 = true := by decide +kernel
example : checkPair right {parent with lo := 1/2, hi := 1/4} (stationary 20 0) 0 0 = false := by decide +kernel

-- The extension hypotheses of the general theorem are inhabited.
example : Embedding Rat where
  lift := id
  zero := rfl
  one := rfl
  add _ _ := rfl
  sub _ _ := rfl
  mul _ _ := rfl
  lt h := h

end PermitGeometry.Tests
