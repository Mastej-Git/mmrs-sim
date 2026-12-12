import MMRS.V09.Checkers

/-! Generated from the reported fixed-plant events. Each frame uses the active
robots, token owners, episode claims and safe order recorded after an event.
A refusal records the surviving state. The geometry is checked separately. -/

namespace StoppedLayoutOrders
open MMRS.Banker

structure Frame where
  active : List String
  owners : List (String × String)
  claims : List (String × List String)
  order : List String

def Frame.banker (f : Frame) : State String String where
  active := f.active.toFinset
  owner k := f.owners.lookup k
  claim r := (f.claims.lookup r).getD [] |>.toFinset

def Frame.passes (f : Frame) := f.banker.checkSafeOrder f.order

def frames : List Frame := [
  -- cross_reference, runs, fixed_nominal, initial (48 matching event records)
  ⟨[], [("guard:A0", "A"), ("guard:B0", "B")], [("A", []), ("B", [])], []⟩,
  -- cross_reference, runs, fixed_nominal, commit_episode (12 matching event records)
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  -- cross_reference, runs, fixed_nominal, commit_episode (12 matching event records)
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- cross_reference, runs, fixed_nominal, advance (8 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("resource:A1:B1", "A"), ("resource:A1:B2", "A")], [("A", ["guard:A2", "guard:A3", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- cross_reference, runs, fixed_nominal, advance (24 matching event records)
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- cross_reference, runs, fixed_nominal, advance (12 matching event records)
  ⟨["B"], [("guard:A3", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["B"]⟩,
  -- cross_reference, runs, fixed_nominal, advance (12 matching event records)
  ⟨["B"], [("guard:A3", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A1:B2", "resource:A2:B2"])], ["B"]⟩,
  -- cross_reference, runs, fixed_nominal, advance (12 matching event records)
  ⟨["B"], [("guard:A3", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B"), ("resource:A2:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  -- cross_reference, runs, fixed_nominal, advance (30 matching event records)
  ⟨[], [("guard:A3", "A"), ("guard:B3", "B")], [("A", []), ("B", [])], []⟩,
  -- cross_reference, runs, fixed, start_maneuver (8 matching event records)
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("guard:B2", "A"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- cross_early, runs, fixed_nominal, commit_episode (12 matching event records)
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "resource:A1:B1", "resource:A1:B2"]), ("B", [])], ["A"]⟩,
  -- cross_early, runs, fixed_nominal, commit_episode (12 matching event records)
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "resource:A1:B1", "resource:A1:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2"])], ["A", "B"]⟩,
  -- cross_early, runs, fixed_nominal, advance (8 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("resource:A1:B1", "A"), ("resource:A1:B2", "A")], [("A", ["guard:A2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2"])], ["A", "B"]⟩,
  -- cross_early, runs, fixed_nominal, advance (12 matching event records)
  ⟨["B"], [("guard:A2", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2"])], ["B"]⟩,
  -- cross_early, runs, fixed_nominal, advance (12 matching event records)
  ⟨["B"], [("guard:A2", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A1:B2"])], ["B"]⟩,
  -- cross_early, runs, fixed_nominal, commit_episode (12 matching event records)
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B")], [("A", ["guard:A3"]), ("B", ["guard:B2", "guard:B3", "resource:A1:B2"])], ["A", "B"]⟩,
  -- cross_early, runs, fixed_nominal, advance (12 matching event records)
  ⟨["B"], [("guard:A3", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A1:B2"])], ["B"]⟩,
  -- cross_early, runs, fixed_nominal, advance (12 matching event records)
  ⟨["B"], [("guard:A3", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  -- cross_early, runs, fixed, start_maneuver (16 matching event records)
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("guard:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2"])], ["A", "B"]⟩,
  -- cross_late, runs, fixed_nominal, commit_episode (6 matching event records)
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  -- cross_late, runs, fixed_nominal, commit_episode (6 matching event records)
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- cross_late, runs, fixed_nominal, advance (4 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("resource:A1:B1", "A")], [("A", ["guard:A2", "guard:A3", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- cross_late, runs, fixed_nominal, advance (12 matching event records)
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- cross_late, runs, fixed_nominal, advance (6 matching event records)
  ⟨["B"], [("guard:A3", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["B"]⟩,
  -- cross_late, runs, fixed_nominal, advance (6 matching event records)
  ⟨["B"], [("guard:A3", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A2:B2"])], ["B"]⟩,
  -- cross_late, runs, fixed_nominal, advance (6 matching event records)
  ⟨["B"], [("guard:A3", "A"), ("guard:B2", "B"), ("resource:A2:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  -- cross_late, runs, fixed, start_maneuver (8 matching event records)
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("guard:B2", "A"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- cross_right, runs, fixed, start_maneuver (8 matching event records)
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,-2", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- parallel_toward, runs, fixed_nominal, commit_episode (18 matching event records)
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1"]), ("B", [])], ["A"]⟩,
  -- parallel_toward, runs, fixed_nominal, commit_episode (18 matching event records)
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1"]), ("B", ["guard:B1"])], ["A", "B"]⟩,
  -- parallel_toward, runs, fixed_nominal, advance (6 matching event records)
  ⟨["B"], [("guard:A1", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1"])], ["B"]⟩,
  -- parallel_toward, runs, fixed_nominal, commit_episode (6 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B")], [("A", ["guard:A2"]), ("B", ["guard:B1"])], ["A", "B"]⟩,
  -- parallel_toward, runs, fixed_nominal, advance (6 matching event records)
  ⟨["A"], [("guard:A1", "A"), ("guard:B1", "B")], [("A", ["guard:A2"]), ("B", [])], ["A"]⟩,
  -- parallel_toward, runs, fixed_nominal, commit_episode (6 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B")], [("A", ["guard:A2"]), ("B", ["guard:B2"])], ["A", "B"]⟩,
  -- parallel_toward, runs, fixed_nominal, advance (10 matching event records)
  ⟨["A"], [("guard:A1", "A"), ("guard:B2", "B")], [("A", ["guard:A2"]), ("B", [])], ["A"]⟩,
  -- parallel_toward, runs, fixed_nominal, commit_episode (18 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B2", "B")], [("A", ["guard:A2"]), ("B", ["guard:B3"])], ["A", "B"]⟩,
  -- parallel_toward, runs, fixed_nominal, advance (18 matching event records)
  ⟨["B"], [("guard:A2", "A"), ("guard:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  -- parallel_toward, runs, fixed_nominal, advance (18 matching event records)
  ⟨[], [("guard:A2", "A"), ("guard:B3", "B")], [("A", []), ("B", [])], []⟩,
  -- parallel_toward, runs, fixed_nominal, commit_episode (18 matching event records)
  ⟨["B"], [("guard:A2", "A"), ("guard:B3", "B")], [("A", []), ("B", ["guard:B4"])], ["B"]⟩,
  -- parallel_toward, runs, fixed_nominal, advance (18 matching event records)
  ⟨[], [("guard:A2", "A"), ("guard:B4", "B")], [("A", []), ("B", [])], []⟩,
  -- parallel_toward, runs, fixed, start_maneuver (4 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("guard:B2", "A"), ("guard:B3", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1"])], ["A", "B"]⟩,
  -- parallel_toward, runs, fixed, advance (4 matching event records)
  ⟨["A"], [("guard:A1", "A"), ("guard:B1", "B"), ("guard:B2", "A"), ("guard:B3", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  -- parallel_toward, runs, fixed, commit_episode (8 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B"), ("guard:B2", "A"), ("guard:B3", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B2"])], ["A", "B"]⟩,
  -- parallel_toward, runs, fixed, finish_maneuver (4 matching event records)
  ⟨["B"], [("guard:A1", "A"), ("guard:B1", "B")], [("A", []), ("B", ["guard:B2"])], ["B"]⟩,
  -- parallel_toward, runs, fixed, advance (4 matching event records)
  ⟨[], [("guard:A1", "A"), ("guard:B2", "B")], [("A", []), ("B", [])], []⟩,
  -- parallel_away, runs, fixed, start_maneuver (4 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,-2", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1"])], ["A", "B"]⟩,
  -- parallel_away, runs, fixed, advance (4 matching event records)
  ⟨["A"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,-2", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  -- parallel_away, runs, fixed, commit_episode (4 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,-2", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B2"])], ["A", "B"]⟩,
  -- parallel_away, runs, fixed, advance (4 matching event records)
  ⟨["A"], [("guard:A1", "A"), ("guard:B2", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,-2", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  -- parallel_away, runs, fixed, commit_episode (4 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B2", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,-2", "A"), ("zone:0,0", "A"), ("zone:1,-1", "A"), ("zone:1,-2", "A"), ("zone:1,-3", "A"), ("zone:1,0", "A"), ("zone:2,-1", "A"), ("zone:2,-2", "A"), ("zone:2,-3", "A"), ("zone:3,-2", "A"), ("zone:3,-3", "A"), ("zone:4,-1", "A"), ("zone:4,-2", "A"), ("zone:4,-3", "A"), ("zone:5,-1", "A"), ("zone:5,-2", "A"), ("zone:5,0", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B3"])], ["A", "B"]⟩,
  -- parallel_away, runs, fixed, finish_maneuver (8 matching event records)
  ⟨["B"], [("guard:A1", "A"), ("guard:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  -- parallel_far, runs, fixed, start_maneuver (4 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B1"])], ["A", "B"]⟩,
  -- parallel_far, runs, fixed, advance (4 matching event records)
  ⟨["A"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  -- parallel_far, runs, fixed, commit_episode (4 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B1", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B2"])], ["A", "B"]⟩,
  -- parallel_far, runs, fixed, advance (4 matching event records)
  ⟨["A"], [("guard:A1", "A"), ("guard:B2", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", [])], ["A"]⟩,
  -- parallel_far, runs, fixed, commit_episode (4 matching event records)
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B2", "B"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", []), ("B", ["guard:B3"])], ["A", "B"]⟩
]

theorem recorded_orders : frames.all Frame.passes = true := by decide +kernel

theorem recorded_states_safe {f : Frame} (hf : f ∈ frames) : f.banker.Safe :=
  State.checkSafeOrder_sound _ _ ((List.all_eq_true.mp recorded_orders) f hf)

end StoppedLayoutOrders
