import MMRS.V09.Checkers

/-! Generated from the reported fixed-plant events. Each frame uses the active
robots, token owners, episode claims and safe order recorded after an event.
A refusal records the surviving state. The geometry is checked separately. -/

namespace StoppedBypass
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
  -- fixed, dt=0.05 s, 0.0 s, initial
  ⟨[], [("guard:A0", "A"), ("guard:B0", "B")], [("A", []), ("B", [])], []⟩,
  -- fixed, dt=0.05 s, 0.0 s, commit_episode
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  -- fixed, dt=0.05 s, 0.0 s, commit_episode
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed, dt=0.05 s, 5.15 s, start_maneuver
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("guard:B2", "A"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed, dt=0.05 s, 10.3 s, denied
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("guard:B2", "A"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed, dt=0.05 s, 22.75 s, finish_maneuver
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed, dt=0.05 s, 22.75 s, denied
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed, dt=0.05 s, 25.0 s, advance
  ⟨["B"], [("guard:A3", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["B"]⟩,
  -- fixed, dt=0.05 s, 25.0 s, advance
  ⟨["B"], [("guard:A3", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A1:B2", "resource:A2:B2"])], ["B"]⟩,
  -- fixed, dt=0.05 s, 34.2 s, advance
  ⟨["B"], [("guard:A3", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B"), ("resource:A2:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  -- fixed, dt=0.05 s, 40.8 s, advance
  ⟨[], [("guard:A3", "A"), ("guard:B3", "B")], [("A", []), ("B", [])], []⟩,
  -- fixed_busy, dt=0.05 s, 0.0 s, initial
  ⟨[], [("guard:A0", "A"), ("guard:B0", "B")], [("A", []), ("B", [])], []⟩,
  -- fixed_busy, dt=0.05 s, 0.0 s, commit_episode
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  -- fixed_busy, dt=0.05 s, 0.0 s, commit_episode
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed_busy, dt=0.05 s, 10.3 s, advance
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B2", "guard:B3", "resource:A1:B2", "resource:A2:B2"])], ["B", "A"]⟩,
  -- fixed_busy, dt=0.05 s, 10.35 s, denied
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B2", "guard:B3", "resource:A1:B2", "resource:A2:B2"])], ["B", "A"]⟩,
  -- fixed_busy, dt=0.05 s, 19.5 s, advance
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B"), ("resource:A2:B2", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B3"])], ["B", "A"]⟩,
  -- fixed_busy, dt=0.05 s, 19.55 s, denied
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B"), ("resource:A2:B2", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B3"])], ["B", "A"]⟩,
  -- fixed_busy, dt=0.05 s, 26.1 s, advance
  ⟨["A"], [("guard:A0", "A"), ("guard:B3", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  -- fixed_busy, dt=0.05 s, 26.15 s, start_maneuver
  ⟨["A"], [("guard:A2", "A"), ("guard:B1", "A"), ("guard:B2", "A"), ("guard:B3", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", [])], ["A"]⟩,
  -- fixed_busy, dt=0.05 s, 43.75 s, finish_maneuver
  ⟨["A"], [("guard:A2", "A"), ("guard:B3", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", [])], ["A"]⟩,
  -- fixed_busy, dt=0.05 s, 46.0 s, advance
  ⟨[], [("guard:A3", "A"), ("guard:B3", "B")], [("A", []), ("B", [])], []⟩,
  -- fixed, dt=0.025 s, 0.0 s, initial
  ⟨[], [("guard:A0", "A"), ("guard:B0", "B")], [("A", []), ("B", [])], []⟩,
  -- fixed, dt=0.025 s, 0.0 s, commit_episode
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  -- fixed, dt=0.025 s, 0.0 s, commit_episode
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed, dt=0.025 s, 5.15 s, start_maneuver
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("guard:B2", "A"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed, dt=0.025 s, 10.325 s, denied
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("guard:B1", "A"), ("guard:B2", "A"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed, dt=0.025 s, 22.775 s, finish_maneuver
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed, dt=0.025 s, 22.775 s, denied
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed, dt=0.025 s, 25.075 s, advance
  ⟨["B"], [("guard:A3", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["B"]⟩,
  -- fixed, dt=0.025 s, 25.075 s, advance
  ⟨["B"], [("guard:A3", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A1:B2", "resource:A2:B2"])], ["B"]⟩,
  -- fixed, dt=0.025 s, 34.3 s, advance
  ⟨["B"], [("guard:A3", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B"), ("resource:A2:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  -- fixed, dt=0.025 s, 40.925 s, advance
  ⟨[], [("guard:A3", "A"), ("guard:B3", "B")], [("A", []), ("B", [])], []⟩,
  -- fixed_busy, dt=0.025 s, 0.0 s, initial
  ⟨[], [("guard:A0", "A"), ("guard:B0", "B")], [("A", []), ("B", [])], []⟩,
  -- fixed_busy, dt=0.025 s, 0.0 s, commit_episode
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  -- fixed_busy, dt=0.025 s, 0.0 s, commit_episode
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed_busy, dt=0.025 s, 10.325 s, advance
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B2", "guard:B3", "resource:A1:B2", "resource:A2:B2"])], ["B", "A"]⟩,
  -- fixed_busy, dt=0.025 s, 10.35 s, denied
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B2", "guard:B3", "resource:A1:B2", "resource:A2:B2"])], ["B", "A"]⟩,
  -- fixed_busy, dt=0.025 s, 19.55 s, advance
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B"), ("resource:A2:B2", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B3"])], ["B", "A"]⟩,
  -- fixed_busy, dt=0.025 s, 19.575 s, denied
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B"), ("resource:A2:B2", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B3"])], ["B", "A"]⟩,
  -- fixed_busy, dt=0.025 s, 26.175 s, advance
  ⟨["A"], [("guard:A0", "A"), ("guard:B3", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  -- fixed_busy, dt=0.025 s, 26.2 s, start_maneuver
  ⟨["A"], [("guard:A2", "A"), ("guard:B1", "A"), ("guard:B2", "A"), ("guard:B3", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A"), ("zone:-1,-1", "A"), ("zone:-1,0", "A"), ("zone:0,-1", "A"), ("zone:0,0", "A"), ("zone:0,1", "A"), ("zone:1,-1", "A"), ("zone:1,0", "A"), ("zone:1,1", "A"), ("zone:1,2", "A"), ("zone:2,0", "A"), ("zone:2,1", "A"), ("zone:2,2", "A"), ("zone:3,1", "A"), ("zone:3,2", "A"), ("zone:4,0", "A"), ("zone:4,1", "A"), ("zone:4,2", "A"), ("zone:5,-1", "A"), ("zone:5,0", "A"), ("zone:5,1", "A"), ("zone:6,-1", "A"), ("zone:6,0", "A"), ("zone:7,-1", "A"), ("zone:7,0", "A")], [("A", ["guard:A3"]), ("B", [])], ["A"]⟩,
  -- fixed_busy, dt=0.025 s, 43.825 s, finish_maneuver
  ⟨["A"], [("guard:A2", "A"), ("guard:B3", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", [])], ["A"]⟩,
  -- fixed_busy, dt=0.025 s, 46.125 s, advance
  ⟨[], [("guard:A3", "A"), ("guard:B3", "B")], [("A", []), ("B", [])], []⟩,
  -- fixed_nominal, dt=0.05 s, 0.0 s, initial
  ⟨[], [("guard:A0", "A"), ("guard:B0", "B")], [("A", []), ("B", [])], []⟩,
  -- fixed_nominal, dt=0.05 s, 0.0 s, commit_episode
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  -- fixed_nominal, dt=0.05 s, 0.0 s, commit_episode
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed_nominal, dt=0.05 s, 5.15 s, advance
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("resource:A1:B1", "A"), ("resource:A1:B2", "A")], [("A", ["guard:A2", "guard:A3", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed_nominal, dt=0.05 s, 10.3 s, denied
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("resource:A1:B1", "A"), ("resource:A1:B2", "A")], [("A", ["guard:A2", "guard:A3", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed_nominal, dt=0.05 s, 14.15 s, advance
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed_nominal, dt=0.05 s, 14.15 s, denied
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed_nominal, dt=0.05 s, 22.25 s, advance
  ⟨["B"], [("guard:A3", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["B"]⟩,
  -- fixed_nominal, dt=0.05 s, 22.25 s, advance
  ⟨["B"], [("guard:A3", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A1:B2", "resource:A2:B2"])], ["B"]⟩,
  -- fixed_nominal, dt=0.05 s, 31.45 s, advance
  ⟨["B"], [("guard:A3", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B"), ("resource:A2:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  -- fixed_nominal, dt=0.05 s, 38.05 s, advance
  ⟨[], [("guard:A3", "A"), ("guard:B3", "B")], [("A", []), ("B", [])], []⟩,
  -- fixed_nominal, dt=0.025 s, 0.0 s, initial
  ⟨[], [("guard:A0", "A"), ("guard:B0", "B")], [("A", []), ("B", [])], []⟩,
  -- fixed_nominal, dt=0.025 s, 0.0 s, commit_episode
  ⟨["A"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", [])], ["A"]⟩,
  -- fixed_nominal, dt=0.025 s, 0.0 s, commit_episode
  ⟨["A", "B"], [("guard:A0", "A"), ("guard:B0", "B")], [("A", ["guard:A1", "guard:A2", "guard:A3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed_nominal, dt=0.025 s, 5.15 s, advance
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("resource:A1:B1", "A"), ("resource:A1:B2", "A")], [("A", ["guard:A2", "guard:A3", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed_nominal, dt=0.025 s, 10.325 s, denied
  ⟨["A", "B"], [("guard:A1", "A"), ("guard:B0", "B"), ("resource:A1:B1", "A"), ("resource:A1:B2", "A")], [("A", ["guard:A2", "guard:A3", "resource:A2:B1", "resource:A2:B2"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed_nominal, dt=0.025 s, 14.175 s, advance
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed_nominal, dt=0.025 s, 14.175 s, denied
  ⟨["A", "B"], [("guard:A2", "A"), ("guard:B0", "B"), ("resource:A2:B1", "A"), ("resource:A2:B2", "A")], [("A", ["guard:A3"]), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["A", "B"]⟩,
  -- fixed_nominal, dt=0.025 s, 22.325 s, advance
  ⟨["B"], [("guard:A3", "A"), ("guard:B0", "B")], [("A", []), ("B", ["guard:B1", "guard:B2", "guard:B3", "resource:A1:B1", "resource:A1:B2", "resource:A2:B1", "resource:A2:B2"])], ["B"]⟩,
  -- fixed_nominal, dt=0.025 s, 22.325 s, advance
  ⟨["B"], [("guard:A3", "A"), ("guard:B1", "B"), ("resource:A1:B1", "B"), ("resource:A2:B1", "B")], [("A", []), ("B", ["guard:B2", "guard:B3", "resource:A1:B2", "resource:A2:B2"])], ["B"]⟩,
  -- fixed_nominal, dt=0.025 s, 31.55 s, advance
  ⟨["B"], [("guard:A3", "A"), ("guard:B2", "B"), ("resource:A1:B2", "B"), ("resource:A2:B2", "B")], [("A", []), ("B", ["guard:B3"])], ["B"]⟩,
  -- fixed_nominal, dt=0.025 s, 38.175 s, advance
  ⟨[], [("guard:A3", "A"), ("guard:B3", "B")], [("A", []), ("B", [])], []⟩
]

theorem recorded_orders : frames.all Frame.passes = true := by decide +kernel

theorem recorded_states_safe {f : Frame} (hf : f ∈ frames) : f.banker.Safe :=
  State.checkSafeOrder_sound _ _ ((List.all_eq_true.mp recorded_orders) f hf)

end StoppedBypass
