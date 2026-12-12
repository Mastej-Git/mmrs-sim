import PublicBankerOrders

/-! Generated from revised stopped-aisle event records.
Each index is one recorded event. Equal ownership, claim and order records
share one frame. The imported predicate checks the Banker release order. -/
namespace RevisedAisleOrders
open PublicBankerOrders

def frames : List Frame := [
  ⟨[], [("guard:A0", "A"), ("guard:B0", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("guard:B2", "A"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A1:B2", "resource:A2:B2"])], ["B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B"), ("resource:A2:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  ⟨[], [("guard:A3", "A"), ("guard:B3", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("resource:A1:B1", "A"), ("resource:A1:B2", "A")], [("A", ["guard:A2", "guard:A3", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "resource:A1:B1", "resource:A1:B2"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "resource:A1:B1", "resource:A1:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("guard:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A2", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2"])], ["B"]⟩,
  ⟨["B"], [("guard:A2", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A1:B2"])], ["B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B")], [("A", ["guard:A3"]), ("B", ["guard:B2", "guard:B3", "resource:A1:B2"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A1:B2"])], ["B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("resource:A1:B1", "A"), ("resource:A1:B2", "A")], [("A", ["guard:A2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("guard:B2", "A"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A2:B2"])], ["B"]⟩,
  ⟨["B"], [("guard:A3", "A"), ("guard:B2", "B"), ("resource:A2:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("resource:A1:B1", "A")], [("A", ["guard:A2", "guard:A3", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1"]), ("B", ["guard:B1"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("guard:B2", "A"), ("guard:B3", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B1", "B"), ("guard:B2", "A"), ("guard:B3", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B"), ("guard:B2", "A"), ("guard:B3", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B2"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A1", "A"), ("guard:B1", "B")], [("A", []), ("B", ["guard:B2"])], ["B"]⟩,
  ⟨[], [("guard:A1", "A"), ("guard:B2", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B2", "B")], [("A", ["guard:A2"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B2", "B")], [("A", ["guard:A2"]), ("B", ["guard:B3"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A2", "A"), ("guard:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  ⟨[], [("guard:A2", "A"), ("guard:B3", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["B"], [("guard:A2", "A"), ("guard:B3", "B")], [("A", []), ("B", ["guard:B4"])], ["B"]⟩,
  ⟨[], [("guard:A2", "A"), ("guard:B4", "B")], [("A", []), ("B", [])], []⟩,
  ⟨["B"], [("guard:A1", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1"])], ["B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B")], [("A", ["guard:A2"]), ("B", ["guard:B1"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B1", "B")], [("A", ["guard:A2"]), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B")], [("A", ["guard:A2"]), ("B", ["guard:B2"])], ["A", "B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B2"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B2", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B2", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B3"])], ["A", "B"]⟩,
  ⟨["B"], [("guard:A1", "A"), ("guard:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B2"])], ["A", "B"]⟩,
  ⟨["A"], [("guard:A1", "A"), ("guard:B2", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B2", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B3"])], ["A", "B"]⟩
]

def records : List Nat := [
  0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 0, 1, 2, 9, 9, 4, 4, 5, 6, 7, 8, 0, 1, 2, 3, 3, 4, 4, 5, 6, 7,
  8, 0, 1, 2, 9, 9, 4, 4, 5, 6, 7, 8, 0, 10, 11, 12, 12, 13, 14, 15, 16, 17, 8, 0, 10, 11, 18,
  18, 13, 14, 15, 16, 17, 8, 0, 10, 11, 12, 12, 13, 14, 15, 16, 17, 8, 0, 10, 11, 18, 18, 13, 14,
  15, 16, 17, 8, 0, 19, 20, 21, 21, 22, 22, 23, 24, 25, 8, 0, 19, 20, 26, 26, 22, 22, 23, 24, 25,
  8, 0, 19, 20, 21, 21, 22, 22, 23, 24, 25, 8, 0, 19, 20, 26, 26, 22, 22, 23, 24, 25, 8, 0, 10,
  11, 12, 12, 13, 14, 15, 16, 17, 8, 0, 10, 11, 18, 18, 13, 14, 15, 16, 17, 8, 0, 10, 11, 12, 12,
  13, 14, 15, 16, 17, 8, 0, 10, 11, 18, 18, 13, 14, 15, 16, 17, 8, 0, 1, 2, 27, 27, 4, 4, 5, 6,
  7, 8, 0, 1, 2, 9, 9, 4, 4, 5, 6, 7, 8, 0, 1, 2, 27, 27, 4, 4, 5, 6, 7, 8, 0, 1, 2, 9, 9, 4, 4,
  5, 6, 7, 8, 0, 28, 29, 30, 31, 32, 32, 33, 34, 35, 36, 37, 38, 39, 40, 0, 28, 29, 41, 42, 43,
  44, 35, 36, 37, 38, 39, 40, 0, 28, 29, 30, 31, 32, 32, 33, 34, 35, 36, 37, 38, 39, 40, 0, 28,
  29, 41, 42, 43, 44, 35, 36, 37, 38, 39, 40, 0, 28, 29, 45, 46, 47, 48, 49, 50, 36, 37, 38, 39,
  40, 0, 28, 29, 41, 42, 43, 44, 35, 36, 37, 38, 39, 40, 0, 28, 29, 45, 46, 47, 48, 49, 50, 36,
  37, 38, 39, 40, 0, 28, 29, 41, 42, 43, 44, 35, 36, 37, 38, 39, 40, 0, 28, 29, 51, 52, 53, 54,
  55, 50, 36, 37, 38, 39, 40, 0, 28, 29, 41, 42, 43, 44, 35, 36, 37, 38, 39, 40, 0, 28, 29, 51,
  52, 53, 54, 55, 50, 36, 37, 38, 39, 40, 0, 28, 29, 41, 42, 43, 44, 35, 36, 37, 38, 39, 40
]

theorem counts : frames.length = 56 ∧ records.length = 384 := by decide +kernel
theorem valid_orders : frames.all (fun f => decide f.ValidOrder) = true := by decide +kernel
theorem valid_indices : records.all (fun i => decide (i < frames.length)) = true := by decide +kernel

theorem every_event {i : Nat} (hi : i ∈ records) :
    ∃ f, frames[i]? = some f ∧ f.ValidOrder := by
  have within : i < frames.length := of_decide_eq_true ((List.all_eq_true.mp valid_indices) i hi)
  exact ⟨frames[i], List.getElem?_eq_getElem within,
    of_decide_eq_true ((List.all_eq_true.mp valid_orders) _ (List.getElem_mem within))⟩

end RevisedAisleOrders
