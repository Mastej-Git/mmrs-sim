import PublicBankerOrders

/-! Generated from the two-bypass event logs by verify_dual_bypass.py.
Each index is one recorded event. Equal ownership, claim and order records
share one frame. The imported predicate checks the Banker release order. -/
namespace DualBypassOrders
open PublicBankerOrders

def frames : List Frame := [
  ⟨[], [("guard:A0", "A"), ("guard:B0", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1"]), ("B", ["guard:B1"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A1", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1"])], ["B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B")], [("A", ["guard:A2"]), ("B", ["guard:B1"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,3", "B"), ("zone:-1,4", "B"), ("zone:0,2", "B"), ("zone:0,3", "B"), ("zone:0,4", "B"), ("zone:1,1", "B"), ("zone:1,2", "B"), ("zone:1,3", "B"), ("zone:2,1", "B"), ("zone:2,2", "B"), ("zone:3,1", "B"), ("zone:3,2", "B"), ("zone:4,1", "B"), ("zone:4,2", "B"), ("zone:4,3", "B"), ("zone:5,2", "B"), ("zone:5,3", "B"), ("zone:6,2", "B"), ("zone:6,3", "B"), ("zone:6,4", "B"), ("zone:7,3", "B")], [("A", ["guard:A2"]), ("B", [])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A2", "A"), ("guard:B1", "B"), ("zone:-1,3", "B"), ("zone:-1,4", "B"), ("zone:0,2", "B"), ("zone:0,3", "B"), ("zone:0,4", "B"), ("zone:1,1", "B"), ("zone:1,2", "B"), ("zone:1,3", "B"), ("zone:2,1", "B"), ("zone:2,2", "B"), ("zone:3,1", "B"), ("zone:3,2", "B"), ("zone:4,1", "B"), ("zone:4,2", "B"), ("zone:4,3", "B"), ("zone:5,2", "B"), ("zone:5,3", "B"), ("zone:6,2", "B"), ("zone:6,3", "B"), ("zone:6,4", "B"), ("zone:7,3", "B")], [("A", []), ("B", [])], ["B"]⟩,
  ⟨[], [("guard:A2", "A"), ("guard:B1", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["B"], [("guard:A2", "A"), ("guard:B1", "B")], [("A", []), ("B", ["guard:B2"])], ["B"]⟩,
  ⟨[], [("guard:A2", "A"), ("guard:B2", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B1", "B"), ("zone:-1,3", "B"), ("zone:-1,4", "B"), ("zone:0,2", "B"), ("zone:0,3", "B"), ("zone:0,4", "B"), ("zone:1,1", "B"), ("zone:1,2", "B"), ("zone:1,3", "B"), ("zone:2,1", "B"), ("zone:2,2", "B"), ("zone:3,1", "B"), ("zone:3,2", "B"), ("zone:4,1", "B"), ("zone:4,2", "B"), ("zone:4,3", "B"), ("zone:5,2", "B"), ("zone:5,3", "B"), ("zone:6,2", "B"), ("zone:6,3", "B"), ("zone:6,4", "B"), ("zone:7,3", "B")], [("A", ["guard:A1"]), ("B", [])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A0", "A"), ("guard:B1", "B")], [("A", ["guard:A1"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B1", "B")], [("A", ["guard:A1"]), ("B", ["guard:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B2"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B2", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  ⟨[], [("guard:A1", "A"), ("guard:B2", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B2", "B")], [("A", ["guard:A2"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:-1,3", "B"), ("zone:-1,4", "B"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:0,3", "B"), ("zone:0,4", "B"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:1,3", "B"), ("zone:1,4", "B"), ("zone:1,5", "B"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:2,4", "B"), ("zone:2,5", "B"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:3,4", "B"), ("zone:3,5", "B"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:4,3", "B"), ("zone:4,4", "B"), ("zone:4,5", "B"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:5,3", "B"), ("zone:5,4", "B"), ("zone:5,5", "B"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:6,3", "B"), ("zone:6,4", "B"), ("zone:7,-1", "A"), ("zone:7,0", "A"), ("zone:7,3", "B")], [("A", []), ("B", [])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,3", "B"), ("zone:-1,4", "B"), ("zone:0,3", "B"), ("zone:0,4", "B"), ("zone:1,3", "B"), ("zone:1,4", "B"), ("zone:1,5", "B"), ("zone:2,4", "B"), ("zone:2,5", "B"), ("zone:3,4", "B"), ("zone:3,5", "B"), ("zone:4,3", "B"), ("zone:4,4", "B"), ("zone:4,5", "B"), ("zone:5,3", "B"), ("zone:5,4", "B"), ("zone:5,5", "B"), ("zone:6,3", "B"), ("zone:6,4", "B"), ("zone:7,3", "B")], [("A", []), ("B", [])], ["B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,3", "B"), ("zone:-1,4", "B"), ("zone:0,3", "B"), ("zone:0,4", "B"), ("zone:1,3", "B"), ("zone:1,4", "B"), ("zone:1,5", "B"), ("zone:2,4", "B"), ("zone:2,5", "B"), ("zone:3,4", "B"), ("zone:3,5", "B"), ("zone:4,3", "B"), ("zone:4,4", "B"), ("zone:4,5", "B"), ("zone:5,3", "B"), ("zone:5,4", "B"), ("zone:5,5", "B"), ("zone:6,3", "B"), ("zone:6,4", "B"), ("zone:7,3", "B")], [("A", ["guard:A2"]), ("B", [])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B1", "B")], [("A", ["guard:A2"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B")], [("A", ["guard:A2"]), ("B", ["guard:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B1", "B"), ("zone:-1,3", "B"), ("zone:-1,4", "B"), ("zone:0,3", "B"), ("zone:0,4", "B"), ("zone:1,3", "B"), ("zone:1,4", "B"), ("zone:1,5", "B"), ("zone:2,4", "B"), ("zone:2,5", "B"), ("zone:3,4", "B"), ("zone:3,5", "B"), ("zone:4,3", "B"), ("zone:4,4", "B"), ("zone:4,5", "B"), ("zone:5,3", "B"), ("zone:5,4", "B"), ("zone:5,5", "B"), ("zone:6,3", "B"), ("zone:6,4", "B"), ("zone:7,3", "B")], [("A", ["guard:A1"]), ("B", [])], ["A", "B"]⟩
]

def records : List Nat := [
  0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 2, 3,
  3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 2, 11, 11, 12, 13,
  14, 15, 16, 17, 10, 0, 1, 2, 2, 11, 11, 12, 13, 14, 15, 16, 17, 10, 0, 1, 2, 2, 11, 11, 12, 13,
  14, 15, 16, 17, 10, 0, 1, 2, 2, 11, 11, 12, 13, 14, 15, 16, 17, 10, 0, 1, 2, 2, 3, 18, 19, 20,
  21, 22, 9, 10, 0, 1, 2, 2, 3, 18, 19, 20, 21, 22, 9, 10, 0, 1, 2, 2, 3, 18, 19, 20, 21, 22, 9,
  10, 0, 1, 2, 2, 3, 18, 19, 20, 21, 22, 9, 10, 0, 1, 2, 2, 23, 18, 19, 20, 21, 22, 9, 10, 0, 1,
  2, 2, 23, 18, 19, 20, 21, 22, 9, 10, 0, 1, 2, 2, 23, 18, 19, 20, 21, 22, 9, 10, 0, 1, 2, 2, 23,
  18, 19, 20, 21, 22, 9, 10
]

theorem counts : frames.length = 24 ∧ records.length = 200 := by decide +kernel
theorem valid_orders : frames.all (fun f => decide f.ValidOrder) = true := by decide +kernel
theorem valid_indices : records.all (fun i => decide (i < frames.length)) = true := by decide +kernel

theorem every_event {i : Nat} (hi : i ∈ records) :
    ∃ f, frames[i]? = some f ∧ f.ValidOrder := by
  have within : i < frames.length := of_decide_eq_true ((List.all_eq_true.mp valid_indices) i hi)
  exact ⟨frames[i], List.getElem?_eq_getElem within,
    of_decide_eq_true ((List.all_eq_true.mp valid_orders) _ (List.getElem_mem within))⟩

end DualBypassOrders
