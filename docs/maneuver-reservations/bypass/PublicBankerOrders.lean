import Std

/-! Generated from the stopped-workstation and multi-layout simulator logs.
Check with Lean 4.28.0. Only its standard library is needed. The index lists
contain one entry per fixed-plant event snapshot in source order. Equal
allocations share a frame; the two experiments retain separate index lists. -/

namespace PublicBankerOrders

structure Frame where
  active : List String
  owners : List (String × String)
  claims : List (String × List String)
  order : List String

/-- Each active robot occurs exactly once in the proposed order. Owner keys
(token IDs) and claim keys (robot IDs) are unique. Each active robot has a
claim. For each token in its claim, any existing owner is the robot itself
or a robot earlier in the order. A token without an owner is free. Robots
with closed episodes can still own tokens and are absent from the order. -/
def Frame.ValidOrder (f : Frame) : Prop :=
  f.active.Nodup ∧ f.order.Perm f.active ∧
  (f.owners.map Prod.fst).Nodup ∧ (f.claims.map Prod.fst).Nodup ∧
  ∀ r ∈ f.order, ∃ claim ∈ f.claims, claim.1 = r ∧
    ∀ token ∈ claim.2, ∀ owner ∈ f.owners, owner.1 = token →
      owner.2 = r ∨ owner.2 ∈ f.order.takeWhile (· != r)

instance (f : Frame) : Decidable f.ValidOrder := by
  unfold Frame.ValidOrder
  infer_instance

/-- The suffix of A's episode requires a token still held by B. -/
private def testFrame : Frame :=
  ⟨["A", "B"], [("crossing", "B")], [("A", ["crossing"]), ("B", [])], ["B", "A"]⟩

example : testFrame.ValidOrder := by decide +kernel
example : ¬ ({ testFrame with order := ["A", "B"] } : Frame).ValidOrder := by decide +kernel
example : ¬ ({ testFrame with order := ["B", "B"] } : Frame).ValidOrder := by decide +kernel
example : ¬ ({ testFrame with owners := [("crossing", "B"), ("crossing", "A")] } : Frame).ValidOrder := by decide +kernel
example : ¬ ({ testFrame with claims := [("A", []), ("A", ["crossing"]), ("B", [])] } : Frame).ValidOrder := by decide +kernel

def frames : List Frame := [
  ⟨[], [("guard:A0", "A"), ("guard:B0", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("guard:B2", "A"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A1:B2", "resource:A2:B2"])], ["B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B"), ("resource:A2:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  ⟨[], [("guard:A3", "A"), ("guard:B3", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B2", "guard:B3", "resource:A1:B2", "resource:A2:B2"])], ["B", "A"]⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B"), ("resource:A2:B2", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B3"])], ["B", "A"]⟩,
  ⟨["A"], [("guard:A0", "A"), ("guard:B3", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  ⟨["A"], [("guard:A2", "A"), ("guard:B1", "A"), ("guard:B2", "A"), ("guard:B3", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", [])], ["A"]⟩,
  ⟨["A"], [("guard:A2", "A"), ("guard:B3", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("resource:A1:B1", "A"), ("resource:A1:B2", "A")], [("A", ["guard:A2", "guard:A3", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "resource:A1:B1", "resource:A1:B2"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "resource:A1:B1", "resource:A1:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("resource:A1:B1", "A"), ("resource:A1:B2", "A")], [("A", ["guard:A2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A2", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2"])], ["B"]⟩,
  ⟨["B"], [("guard:A2", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A1:B2"])], ["B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B")], [("A", ["guard:A3"]), ("B", ["guard:B2", "guard:B3", "resource:A1:B2"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A1:B2"])], ["B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("guard:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("resource:A1:B1", "A")], [("A", ["guard:A2", "guard:A3", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A2:B2"])], ["B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B2", "B"), ("resource:A2:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("guard:B2", "A"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,-2", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1"]), ("B", ["guard:B1"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A1", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1"])], ["B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B")], [("A", ["guard:A2"]), ("B", ["guard:B1"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B1", "B")], [("A", ["guard:A2"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B")], [("A", ["guard:A2"]), ("B", ["guard:B2"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B2", "B")], [("A", ["guard:A2"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B2", "B")], [("A", ["guard:A2"]), ("B", ["guard:B3"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A2", "A"), ("guard:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  ⟨[], [("guard:A2", "A"), ("guard:B3", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["B"], [("guard:A2", "A"), ("guard:B3", "B")], [("A", []), ("B", ["guard:B4"])], ["B"]⟩,
  ⟨[], [("guard:A2", "A"), ("guard:B4", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("guard:B2", "A"), ("guard:B3", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B1", "B"), ("guard:B2", "A"), ("guard:B3", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B"), ("guard:B2", "A"), ("guard:B3", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B2"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A1", "A"), ("guard:B1", "B")], [("A", []), ("B", ["guard:B2"])], ["B"]⟩,
  ⟨[], [("guard:A1", "A"), ("guard:B2", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,-2", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,-2", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,-2", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B2"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B2", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,-2", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B2", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,-2", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B3"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A1", "A"), ("guard:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B2"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B2", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B2", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B3"])], ["A", "B"]⟩
]

def workstation : List Nat := [
  0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 0, 1, 2, 9, 9, 10, 10, 11, 12, 13, 8, 0, 1, 2, 3, 3, 4, 4, 5,
  6, 7, 8, 0, 1, 2, 9, 9, 10, 10, 11, 12, 13, 8, 0, 1, 2, 14, 14, 4, 4, 5, 6, 7, 8, 0, 1, 2, 14,
  14, 4, 4, 5, 6, 7, 8
]

def layouts : List Nat := [
  0, 1, 2, 14, 14, 4, 4, 5, 6, 7, 8, 0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 0, 1, 2, 14, 14, 4, 4, 5,
  6, 7, 8, 0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 0, 1, 2, 3, 3, 4, 4,
  5, 6, 7, 8, 0, 15, 16, 17, 17, 18, 19, 20, 21, 22, 8, 0, 15, 16, 23, 23, 18, 19, 20, 21, 22, 8,
  0, 15, 16, 17, 17, 18, 19, 20, 21, 22, 8, 0, 15, 16, 23, 23, 18, 19, 20, 21, 22, 8, 0, 15, 16,
  23, 23, 18, 19, 20, 21, 22, 8, 0, 15, 16, 23, 23, 18, 19, 20, 21, 22, 8, 0, 24, 25, 26, 26, 27,
  27, 28, 29, 30, 8, 0, 24, 25, 31, 31, 27, 27, 28, 29, 30, 8, 0, 24, 25, 26, 26, 27, 27, 28, 29,
  30, 8, 0, 24, 25, 31, 31, 27, 27, 28, 29, 30, 8, 0, 24, 25, 31, 31, 27, 27, 28, 29, 30, 8, 0,
  24, 25, 31, 31, 27, 27, 28, 29, 30, 8, 0, 15, 16, 17, 17, 18, 19, 20, 21, 22, 8, 0, 15, 16, 23,
  23, 18, 19, 20, 21, 22, 8, 0, 15, 16, 17, 17, 18, 19, 20, 21, 22, 8, 0, 15, 16, 23, 23, 18, 19,
  20, 21, 22, 8, 0, 15, 16, 23, 23, 18, 19, 20, 21, 22, 8, 0, 15, 16, 23, 23, 18, 19, 20, 21, 22,
  8, 0, 1, 2, 14, 14, 4, 4, 5, 6, 7, 8, 0, 1, 2, 32, 32, 4, 4, 5, 6, 7, 8, 0, 1, 2, 14, 14, 4, 4,
  5, 6, 7, 8, 0, 1, 2, 32, 32, 4, 4, 5, 6, 7, 8, 0, 1, 2, 32, 32, 4, 4, 5, 6, 7, 8, 0, 1, 2, 32,
  32, 4, 4, 5, 6, 7, 8, 0, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 0, 33, 34, 45, 46, 47,
  47, 48, 49, 39, 40, 41, 42, 43, 44, 0, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 0, 33,
  34, 45, 46, 47, 47, 48, 49, 39, 40, 41, 42, 43, 44, 0, 33, 34, 45, 46, 47, 47, 48, 49, 39, 40,
  41, 42, 43, 44, 0, 33, 34, 45, 46, 47, 47, 48, 49, 39, 40, 41, 42, 43, 44, 0, 33, 34, 35, 36,
  37, 38, 39, 40, 41, 42, 43, 44, 0, 33, 34, 50, 51, 52, 53, 54, 55, 40, 41, 42, 43, 44, 0, 33,
  34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 0, 33, 34, 50, 51, 52, 53, 54, 55, 40, 41, 42, 43,
  44, 0, 33, 34, 50, 51, 52, 53, 54, 55, 40, 41, 42, 43, 44, 0, 33, 34, 50, 51, 52, 53, 54, 55,
  40, 41, 42, 43, 44, 0, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 0, 33, 34, 56, 57, 58,
  59, 60, 55, 40, 41, 42, 43, 44, 0, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 0, 33, 34,
  56, 57, 58, 59, 60, 55, 40, 41, 42, 43, 44, 0, 33, 34, 56, 57, 58, 59, 60, 55, 40, 41, 42, 43,
  44, 0, 33, 34, 56, 57, 58, 59, 60, 55, 40, 41, 42, 43, 44
]

theorem record_counts :
    workstation.length = 66 ∧ layouts.length = 580 := by decide +kernel

theorem allocation_orders : frames.all (fun f => decide f.ValidOrder) = true := by decide +kernel

theorem valid_indices :
    (workstation ++ layouts).all (fun i => decide (i < frames.length)) = true := by decide +kernel

/-- Every recorded occurrence resolves to a frame with a valid order for the
current episode claims. This is a finite decision certificate on the logged
states; geometry and correspondence with the simulator have separate checks. -/
theorem every_record {i : Nat} (hi : i ∈ workstation ∨ i ∈ layouts) :
    ∃ f, frames[i]? = some f ∧ f.ValidOrder := by
  have within : i < frames.length := of_decide_eq_true
    ((List.all_eq_true.mp valid_indices) i (List.mem_append.mpr hi))
  exact ⟨frames[i], List.getElem?_eq_getElem within,
    of_decide_eq_true ((List.all_eq_true.mp allocation_orders) _ (List.getElem_mem within))⟩

end PublicBankerOrders
