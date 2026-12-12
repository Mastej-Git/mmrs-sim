import PublicBankerOrders

/-! Generated from the third-request event logs by verify_late_requests.py.
Each index is one recorded event. Equal ownership, claim and order records
share one frame. The imported predicate checks the Banker release order. -/
namespace LateRequestOrders
open PublicBankerOrders

def frames : List Frame := [
  ⟨[], [("guard:A0", "A"), ("guard:B0", "B"), ("guard:C0", "C")], [("A", []), ("B", []), ("C", [])], []⟩,
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B"), ("guard:C0", "C")], [("A", ["guard:A1"]), ("B", []), ("C", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B"), ("guard:C0", "C")], [("A", ["guard:A1"]), ("B", ["guard:B1"]), ("C", [])], ["A", "B"]⟩,
  ⟨["A", "B", "C"], [("guard:A0", "A"), ("guard:B0", "B"), ("guard:C0", "C")], [("A", ["guard:A1"]), ("B", ["guard:B1"]), ("C", ["guard:C1"])], ["A", "B", "C"]⟩,
  ⟨["A", "B", "C"], [("guard:A1", "A"), ("guard:B0", "B"), ("guard:C0", "C"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1"]), ("C", ["guard:C1"])], ["A", "B", "C"]⟩,
  ⟨["B", "C"], [("guard:A1", "A"), ("guard:B0", "B"), ("guard:C0", "C")], [("A", []), ("B", ["guard:B1"]), ("C", ["guard:C1"])], ["B", "C"]⟩,
  ⟨["A", "B", "C"], [("guard:A1", "A"), ("guard:B0", "B"), ("guard:C0", "C")], [("A", ["guard:A2"]), ("B", ["guard:B1"]), ("C", ["guard:C1"])], ["A", "B", "C"]⟩,
  ⟨["A", "B", "C"], [("guard:A1", "A"), ("guard:B1", "B"), ("guard:C0", "C"), ("zone:-1,3", "B"), ("zone:-1,4", "B"), ("zone:0,2", "B"), ("zone:0,3", "B"), ("zone:0,4", "B"), ("zone:1,1", "B"), ("zone:1,2", "B"), ("zone:1,3", "B"), ("zone:2,1", "B"), ("zone:2,2", "B"), ("zone:3,1", "B"), ("zone:3,2", "B"), ("zone:4,1", "B"), ("zone:4,2", "B"), ("zone:4,3", "B"), ("zone:5,2", "B"), ("zone:5,3", "B"), ("zone:6,2", "B"), ("zone:6,3", "B"), ("zone:6,4", "B"), ("zone:7,3", "B")], [("A", ["guard:A2"]), ("B", []), ("C", ["guard:C1"])], ["A", "B", "C"]⟩,
  ⟨["B", "C"], [("guard:A2", "A"), ("guard:B1", "B"), ("guard:C0", "C"), ("zone:-1,3", "B"), ("zone:-1,4", "B"), ("zone:0,2", "B"), ("zone:0,3", "B"), ("zone:0,4", "B"), ("zone:1,1", "B"), ("zone:1,2", "B"), ("zone:1,3", "B"), ("zone:2,1", "B"), ("zone:2,2", "B"), ("zone:3,1", "B"), ("zone:3,2", "B"), ("zone:4,1", "B"), ("zone:4,2", "B"), ("zone:4,3", "B"), ("zone:5,2", "B"), ("zone:5,3", "B"), ("zone:6,2", "B"), ("zone:6,3", "B"), ("zone:6,4", "B"), ("zone:7,3", "B")], [("A", []), ("B", []), ("C", ["guard:C1"])], ["B", "C"]⟩,
  ⟨["C"], [("guard:A2", "A"), ("guard:B1", "B"), ("guard:C0", "C")], [("A", []), ("B", []), ("C", ["guard:C1"])], ["C"]⟩,
  ⟨["B", "C"], [("guard:A2", "A"), ("guard:B1", "B"), ("guard:C0", "C")], [("A", []), ("B", ["guard:B2"]), ("C", ["guard:C1"])], ["B", "C"]⟩,
  ⟨["C"], [("guard:A2", "A"), ("guard:B2", "B"), ("guard:C0", "C")], [("A", []), ("B", []), ("C", ["guard:C1"])], ["C"]⟩,
  ⟨["C"], [("guard:A2", "A"), ("guard:B1", "C"), ("guard:B2", "B"), ("guard:C1", "C"), ("zone:-1,4", "C"), ("zone:-1,5", "C"), ("zone:0,2", "C"), ("zone:0,3", "C"), ("zone:0,4", "C"), ("zone:0,5", "C"), ("zone:1,1", "C"), ("zone:1,2", "C"), ("zone:1,3", "C"), ("zone:1,4", "C"), ("zone:2,1", "C"), ("zone:2,2", "C"), ("zone:2,3", "C"), ("zone:3,1", "C"), ("zone:3,2", "C"), ("zone:4,1", "C"), ("zone:4,2", "C"), ("zone:4,3", "C"), ("zone:5,2", "C"), ("zone:5,3", "C"), ("zone:5,4", "C"), ("zone:6,3", "C"), ("zone:6,4", "C"), ("zone:7,3", "C"), ("zone:7,4", "C"), ("zone:7,5", "C"), ("zone:8,4", "C"), ("zone:8,5", "C")], [("A", []), ("B", []), ("C", [])], ["C"]⟩,
  ⟨[], [("guard:A2", "A"), ("guard:B2", "B"), ("guard:C1", "C")], [("A", []), ("B", []), ("C", [])], []⟩,
  ⟨["C"], [("guard:A2", "A"), ("guard:B2", "B"), ("guard:C1", "C")], [("A", []), ("B", []), ("C", ["guard:C2"])], ["C"]⟩,
  ⟨[], [("guard:A2", "A"), ("guard:B2", "B"), ("guard:C2", "C")], [("A", []), ("B", []), ("C", [])], []⟩,
  ⟨["A", "B", "C"], [("guard:A1", "A"), ("guard:B0", "B"), ("guard:B1", "C"), ("guard:C1", "C"), ("zone:-1,4", "C"), ("zone:-1,5", "C"), ("zone:0,2", "C"), ("zone:0,3", "C"), ("zone:0,4", "C"), ("zone:0,5", "C"), ("zone:1,1", "C"), ("zone:1,2", "C"), ("zone:1,3", "C"), ("zone:1,4", "C"), ("zone:2,1", "C"), ("zone:2,2", "C"), ("zone:2,3", "C"), ("zone:3,1", "C"), ("zone:3,2", "C"), ("zone:4,1", "C"), ("zone:4,2", "C"), ("zone:4,3", "C"), ("zone:5,2", "C"), ("zone:5,3", "C"), ("zone:5,4", "C"), ("zone:6,3", "C"), ("zone:6,4", "C"), ("zone:7,3", "C"), ("zone:7,4", "C"), ("zone:7,5", "C"), ("zone:8,4", "C"), ("zone:8,5", "C")], [("A", ["guard:A2"]), ("B", ["guard:B1"]), ("C", [])], ["A", "C", "B"]⟩,
  ⟨["B", "C"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "C"), ("guard:C1", "C"), ("zone:-1,4", "C"), ("zone:-1,5", "C"), ("zone:0,2", "C"), ("zone:0,3", "C"), ("zone:0,4", "C"), ("zone:0,5", "C"), ("zone:1,1", "C"), ("zone:1,2", "C"), ("zone:1,3", "C"), ("zone:1,4", "C"), ("zone:2,1", "C"), ("zone:2,2", "C"), ("zone:2,3", "C"), ("zone:3,1", "C"), ("zone:3,2", "C"), ("zone:4,1", "C"), ("zone:4,2", "C"), ("zone:4,3", "C"), ("zone:5,2", "C"), ("zone:5,3", "C"), ("zone:5,4", "C"), ("zone:6,3", "C"), ("zone:6,4", "C"), ("zone:7,3", "C"), ("zone:7,4", "C"), ("zone:7,5", "C"), ("zone:8,4", "C"), ("zone:8,5", "C")], [("A", []), ("B", ["guard:B1"]), ("C", [])], ["C", "B"]⟩,
  ⟨["B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:C1", "C")], [("A", []), ("B", ["guard:B1"]), ("C", [])], ["B"]⟩,
  ⟨["B", "C"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:C1", "C")], [("A", []), ("B", ["guard:B1"]), ("C", ["guard:C2"])], ["B", "C"]⟩,
  ⟨["B", "C"], [("guard:A2", "A"), ("guard:B1", "B"), ("guard:C1", "C"), ("zone:-1,3", "B"), ("zone:-1,4", "B"), ("zone:0,2", "B"), ("zone:0,3", "B"), ("zone:0,4", "B"), ("zone:1,1", "B"), ("zone:1,2", "B"), ("zone:1,3", "B"), ("zone:2,1", "B"), ("zone:2,2", "B"), ("zone:3,1", "B"), ("zone:3,2", "B"), ("zone:4,1", "B"), ("zone:4,2", "B"), ("zone:4,3", "B"), ("zone:5,2", "B"), ("zone:5,3", "B"), ("zone:6,2", "B"), ("zone:6,3", "B"), ("zone:6,4", "B"), ("zone:7,3", "B")], [("A", []), ("B", []), ("C", ["guard:C2"])], ["B", "C"]⟩,
  ⟨["B"], [("guard:A2", "A"), ("guard:B1", "B"), ("guard:C2", "C"), ("zone:-1,3", "B"), ("zone:-1,4", "B"), ("zone:0,2", "B"), ("zone:0,3", "B"), ("zone:0,4", "B"), ("zone:1,1", "B"), ("zone:1,2", "B"), ("zone:1,3", "B"), ("zone:2,1", "B"), ("zone:2,2", "B"), ("zone:3,1", "B"), ("zone:3,2", "B"), ("zone:4,1", "B"), ("zone:4,2", "B"), ("zone:4,3", "B"), ("zone:5,2", "B"), ("zone:5,3", "B"), ("zone:6,2", "B"), ("zone:6,3", "B"), ("zone:6,4", "B"), ("zone:7,3", "B")], [("A", []), ("B", []), ("C", [])], ["B"]⟩,
  ⟨[], [("guard:A2", "A"), ("guard:B1", "B"), ("guard:C2", "C")], [("A", []), ("B", []), ("C", [])], []⟩,
  ⟨["B"], [("guard:A2", "A"), ("guard:B1", "B"), ("guard:C2", "C")], [("A", []), ("B", ["guard:B2"]), ("C", [])], ["B"]⟩
]

def records : List Nat := [
  0, 1, 2, 3, 3, 3, 4, 4, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 3, 3, 4, 4, 4,
  4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 3, 3, 4, 4, 4, 4, 5, 6, 7, 8, 9, 10, 11,
  12, 13, 14, 15, 0, 1, 2, 3, 3, 3, 4, 4, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2,
  3, 3, 3, 4, 4, 4, 4, 5, 6, 16, 17, 18, 19, 20, 21, 22, 23, 15, 0, 1, 2, 3, 3, 3, 4, 4, 4, 4, 5,
  6, 16, 17, 18, 19, 20, 21, 22, 23, 15, 0, 1, 2, 3, 3, 3, 4, 4, 4, 4, 5, 6, 16, 17, 18, 19, 20,
  21, 22, 23, 15, 0, 1, 2, 3, 3, 3, 4, 4, 4, 4, 5, 6, 16, 17, 18, 19, 20, 21, 22, 23, 15, 0, 1,
  2, 3, 3, 3, 4, 4, 5, 6, 7, 8, 8, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 3, 3, 4, 4, 5, 6, 7,
  8, 8, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 3, 3, 4, 4, 5, 6, 7, 8, 8, 8, 9, 10, 11, 12,
  13, 14, 15, 0, 1, 2, 3, 3, 3, 4, 4, 5, 6, 7, 8, 8, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 3,
  3, 4, 4, 5, 6, 7, 8, 8, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 3, 3, 4, 4, 5, 6, 7, 8, 8, 8,
  9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 3, 3, 4, 4, 5, 6, 7, 8, 8, 8, 9, 10, 11, 12, 13, 14, 15,
  0, 1, 2, 3, 3, 3, 4, 4, 5, 6, 7, 8, 8, 8, 9, 10, 11, 12, 13, 14, 15
]

theorem counts : frames.length = 24 ∧ records.length = 336 := by decide +kernel
theorem valid_orders : frames.all (fun f => decide f.ValidOrder) = true := by decide +kernel
theorem valid_indices : records.all (fun i => decide (i < frames.length)) = true := by decide +kernel

theorem every_event {i : Nat} (hi : i ∈ records) :
    ∃ f, frames[i]? = some f ∧ f.ValidOrder := by
  have within : i < frames.length := of_decide_eq_true ((List.all_eq_true.mp valid_indices) i hi)
  exact ⟨frames[i], List.getElem?_eq_getElem within,
    of_decide_eq_true ((List.all_eq_true.mp valid_orders) _ (List.getElem_mem within))⟩

end LateRequestOrders
