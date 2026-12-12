import Std

/-! Arbitration of persistent requests for one common reservation.

An opportunity occurs when the previous holder has released the reservation.
Every contender considered here could be granted it at that instant, including
the other guards and the Banker test. The scheduler serves one request when
the queue is nonempty. The selected request leaves the queue permanently. An
infinite sequence of opportunities assumes releases continue. A round counts
grants, not simulator ticks or seconds.
-/

namespace BypassQueue

inductive Discipline where
  | fifo
  | newestFirst

/-- Lists are ordered with the first request to be served at the head.
Arrivals within a batch have a fixed tie order. -/
def Discipline.insert (policy : Discipline) (waiting arrivals : List α) : List α :=
  match policy with
  | .fifo => waiting ++ arrivals
  | .newestFirst => arrivals ++ waiting

/-- Candidates immediately before the grant at the zero-based opportunity
`n`. The tail is the queue left by the preceding grant. -/
def contenders (policy : Discipline) (waiting : List α) (arrivals : Nat → List α)
    (n : Nat) : List α :=
  match n with
  | 0 => policy.insert waiting (arrivals 0)
  | k + 1 => contenders policy (policy.insert waiting (arrivals 0)).tail
      (fun t => arrivals (t + 1)) k

/-- A request with `older.length` predecessors takes precisely that many
intervening grants under FIFO, regardless of subsequent arrivals. Request
identifiers are understood as distinct tickets, even for repeat customers. -/
theorem fifo_serves (older : List α) (tag : α) (younger : List α)
    (arrivals : Nat → List α) :
    (contenders .fifo (older ++ tag :: younger) arrivals older.length).head? = some tag := by
  induction older generalizing younger arrivals with
  | nil => rfl
  | cons first older ih =>
    simpa [contenders, Discipline.insert, List.append_assoc] using
      ih (younger ++ arrivals 0) (fun t => arrivals (t + 1))

/-- Once arrivals cease, either discipline drains each remaining predecessor
in one round. The list is already in grant order. -/
theorem drain (policy : Discipline) (older : List α) (tag : α) (younger : List α) :
    (contenders policy (older ++ tag :: younger) (fun _ => []) older.length).head? =
      some tag := by
  induction older with
  | nil => cases policy <;> simp [contenders, Discipline.insert]
  | cons first older ih =>
    cases policy <;> simpa [contenders, Discipline.insert] using ih

/-- If one new ticket arrived in each earlier round, newest-first served it
and retained the original waiting ticket. -/
private theorem newest_retains (tag : α) (arrivals : Nat → List α) (n : Nat)
    (one : ∀ t, t < n → (arrivals t).length = 1) :
    contenders .newestFirst [tag] arrivals n = arrivals n ++ [tag] := by
  induction n generalizing arrivals with
  | zero => rfl
  | succ n ih =>
    have h := one 0 (Nat.zero_lt_succ n)
    obtain ⟨x, hx⟩ : ∃ x, arrivals 0 = [x] := List.length_eq_one_iff.mp h
    simp only [contenders, Discipline.insert, hx, List.cons_append, List.nil_append,
      List.tail_cons]
    exact ih (fun t => arrivals (t + 1)) (fun t ht => one (t + 1) (by omega))

inductive Ticket where
  | waiting
  | later (round : Nat)
  deriving DecidableEq

/-- An open arrival stream with a distinct ticket in every round. The front
ticket is served; the older ticket is present at every opportunity. Each
selected ticket holds the common reservation for one round, then releases it. -/
theorem newest_starves (n : Nat) :
    contenders .newestFirst [.waiting] (fun t => [Ticket.later t]) n =
      [.later n, .waiting] :=
  newest_retains Ticket.waiting (fun t => [Ticket.later t]) n (by simp)

/-- The open stream also admits a three-robot interpretation with repeat
jobs. A holds the reservation initially. C makes the first late request;
A and C then alternate. This abstracts away the path back to a position from
which the same robot could request again. -/
inductive Robot where
  | a | b | c
  deriving DecidableEq

def lateRobot : Nat → Robot
  | 0 => .c
  | n + 1 => if lateRobot n = .c then .a else .c

theorem alternating_robots (n : Nat) :
    contenders .newestFirst [.b] (fun t => [lateRobot t]) n = [lateRobot n, .b] ∧
    lateRobot n ≠ .b ∧ lateRobot (n + 1) ≠ lateRobot n := by
  refine ⟨newest_retains Robot.b (fun t => [lateRobot t]) n (by simp), ?_⟩
  have other : ∀ i, lateRobot i ≠ .b := by
    intro i
    cases i with
    | zero => decide
    | succ k => simp only [lateRobot]; split <;> decide
  refine ⟨other n, ?_⟩
  rw [lateRobot]
  split
  · rename_i h
    simp [h]
  · rename_i h
    exact Ne.symm h

def finiteStream (count t : Nat) : List Ticket :=
  if t < count then [.later t] else []

/-- Exactly `count` late tickets can pass before the tagged request. After
the final one releases, the tagged request wins the next opportunity. -/
theorem finite_overtakes (count : Nat) :
    (∀ n, n < count →
      contenders .newestFirst [.waiting] (finiteStream count) n = [.later n, .waiting]) ∧
    contenders .newestFirst [.waiting] (finiteStream count) count = [.waiting] := by
  have hstream (n : Nat) (hn : n ≤ count) :=
    newest_retains Ticket.waiting (finiteStream count) n (fun t ht => by
      simp [finiteStream, show t < count from Nat.lt_of_lt_of_le ht hn])
  constructor
  · intro n hn
    simpa [finiteStream, hn] using hstream n (Nat.le_of_lt hn)
  · simpa [finiteStream] using hstream count (Nat.le_refl count)

end BypassQueue
