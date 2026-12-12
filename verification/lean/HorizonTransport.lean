import Std

/-! Acquisition suffix of a single affected foreign robot in RouteBypass.map_stages.
    The release count and other robots' held sets stay fixed during this inner loop. -/
namespace HorizonTransport

inductive Horizon where
  | finite (s : Rat)
  | routeEnd
  deriving DecidableEq, Repr

structure Acquisition where
  entry : Rat
  resources : List String
  /-- A transition from (a,r) to (a+1,r) exists in the candidate route. -/
  hasTarget : Bool
  deriving DecidableEq, Repr

/-- All numeric inputs are finite rationals decoded from finite path coordinates.
    The explicit constructor routeEnd represents the unbounded horizon sentinel. -/
def horizon : List Acquisition → Horizon
  | [] => .routeEnd
  | e :: _ => .finite e.entry

def meets (now lower : Horizon) : Bool :=
  match now, lower with
  | .routeEnd, _ => true
  | .finite _, .routeEnd => false
  | .finite s, .finite t => decide (t ≤ s)

/-- `lower` is the old horizon after the stock subtraction of POSITION_EPS.
    Each successful advance removes the head acquisition. A missing target or a
    conflicting acquisition blocks only when the present horizon is insufficient. -/
def restore (lower : Horizon) (taken : List String) : List Acquisition → Option (List Acquisition)
  | [] => some []
  | next :: rest =>
    if meets (.finite next.entry) lower then some (next :: rest)
    else if next.hasTarget && !(next.resources.any (fun r => taken.contains r)) then
      restore lower taken rest
    else none

/-- Every accepting path through the executable loop restores the scalar threshold. -/
theorem restore_meets (lower : Horizon) (taken : List String) (start result : List Acquisition)
    (accepted : restore lower taken start = some result) : meets (horizon result) lower = true := by
  induction start with
  | nil =>
    simp [restore] at accepted
    subst result
    rfl
  | cons next rest ih =>
    simp only [restore] at accepted
    split at accepted
    · rename_i h
      cases accepted
      exact h
    · split at accepted
      · exact ih accepted
      · contradiction

/-- A previously unbounded foreign horizon must still have no ungranted acquisition. -/
theorem restore_routeEnd (taken : List String) (start result : List Acquisition)
    (accepted : restore .routeEnd taken start = some result) : result = [] := by
  have reached := restore_meets .routeEnd taken start result accepted
  cases result with
  | nil => rfl
  | cons h t => contradiction

/-- A finite result reaches at least the supplied finite cutoff (strict stock while guard). -/
theorem restore_finite (cutoff : Rat) (taken : List String) (start result : List Acquisition)
    (s : Rat) (accepted : restore (.finite cutoff) taken start = some result)
    (isFinite : horizon result = .finite s) : cutoff ≤ s := by
  have reached := restore_meets (.finite cutoff) taken start result accepted
  simpa [isFinite, meets] using reached

/-- Access by acquisition index on an unchanged route, including the end sentinel. -/
def horizonAt (entries : List Rat) (a : Nat) : Horizon :=
  match entries[a]? with
  | none => .routeEnd
  | some s => .finite s

theorem horizonAt_preserved (oldEntries newEntries : List Rat) (oldA newA : Nat)
    (coordinates : newEntries = oldEntries) (acquired : newA = oldA) :
    horizonAt newEntries newA = horizonAt oldEntries oldA := by
  rw [coordinates, acquired]

end HorizonTransport
