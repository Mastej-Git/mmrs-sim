import Queue

/-!
Resource-level counterexamples. These unit-capacity token states are a projection
to contested tokens; private, nonconflicting guards are omitted. `completion`
uses the same free/self/previously-completed owner condition as the public paper
controller. No geometric or Python refinement is asserted by these examples.
-/

namespace DynamicEligibility.ResourceExamples

inductive Resource where
  | x | y
  deriving DecidableEq, BEq

structure Allocation where
  active : List Nat
  owner : Resource → Option Nat
  need : Nat → List Resource

def available (s : Allocation) (p : Nat) (requested : List Resource) : Bool :=
  requested.all fun r => match s.owner r with
    | none => true
    | some q => q == p

def canFinish (s : Allocation) (done : List Nat) (p : Nat) : Bool :=
  (s.need p).all fun r => match s.owner r with
    | none => true
    | some q => q == p || done.contains q

def completion (s : Allocation) : List Nat → List Nat → Bool
  | _, [] => true
  | done, p :: rest => canFinish s done p && completion s (done ++ [p]) rest

def ValidOrder (s : Allocation) (order : List Nat) : Prop :=
  order.Nodup ∧ (∀ p, p ∈ order ↔ p ∈ s.active) ∧ completion s [] order = true

def Safe (s : Allocation) : Prop := ∃ order, ValidOrder s order

/-- B=0 is waiting for x and later y. H=1 holds y and will need x. -/
def beforeVeto : Allocation where
  active := [0, 1]
  owner r := match r with | .x => none | .y => some 1
  need p := if p = 0 then [.x, .y] else [.x]

def afterB : Allocation where
  active := [0, 1]
  owner r := match r with | .x => some 0 | .y => some 1
  need p := if p = 0 then [.y] else [.x]

/-- H's request for the same free x can drain its episode. -/
def afterH : Allocation where
  active := [0, 1]
  owner r := match r with | .x => some 1 | .y => none
  need p := if p = 0 then [.x, .y] else []

theorem requested_x_is_free : available beforeVeto 0 [.x] = true := by decide

theorem beforeVeto_safe : Safe beforeVeto := by
  refine ⟨[1, 0], ?_, ?_, ?_⟩
  · decide
  · intro p; simp [beforeVeto, or_comm]
  · decide

theorem holder_grant_safe : Safe afterH := by
  refine ⟨[1, 0], ?_, ?_, ?_⟩
  · decide
  · intro p; simp [afterH, or_comm]
  · decide

/-- This is a genuine Banker veto: the requested token is free, but neither
participant can begin a completion order in the proposed post-state. -/
theorem target_grant_unsafe : ¬ Safe afterB := by
  rintro ⟨order, hn, hm, hc⟩
  cases order with
  | nil => have := (hm 0).mpr (by simp [afterB]); simp at this
  | cons p rest =>
    have hp : p = 0 ∨ p = 1 := by
      simpa [afterB] using (hm p).mp (by simp)
    rcases hp with rfl | rfl <;> simp [completion, canFinish, afterB] at hc

/-- At decision n exactly the resource opposite `freshResource n` is held.
A new job takes the free resource; after one interval the previous holder
releases. Every new job is therefore gone two intervals after its grant. -/
def freshResource (n : Nat) : Resource := if n % 2 = 0 then .x else .y

def beforeAlternating (n : Nat) : Allocation where
  active := [0, n + 1, n + 2]
  owner r := if r = freshResource n then none else some (n + 1)
  need p := if p = 0 then [.x, .y]
    else if p = n + 2 then [freshResource n] else []

def afterAlternating (n : Nat) : Allocation where
  active := [0, n + 1, n + 2]
  owner r := if r = freshResource n then some (n + 2) else some (n + 1)
  need p := if p = 0 then [.x, .y] else []

def releaseOld (n : Nat) (r : Resource) : Option Nat :=
  let q := (afterAlternating n).owner r
  if q = some (n + 1) then none else q

theorem target_always_resource_blocked (n : Nat) :
    available (beforeAlternating n) 0 [.x, .y] = false := by
  by_cases h : n % 2 = 0 <;> simp [available, beforeAlternating, freshResource, h]

theorem fresh_request_available (n : Nat) :
    available (beforeAlternating n) (n + 2) [freshResource n] = true := by
  simp [available, beforeAlternating]

theorem alternating_safe_order (n : Nat) :
    ValidOrder (afterAlternating n) [n + 1, n + 2, 0] := by
  refine ⟨?_, ?_, ?_⟩
  · simp
  · intro p; simp [afterAlternating, or_comm, or_left_comm]
  · by_cases h : n % 2 = 0 <;>
      simp [completion, canFinish, afterAlternating, freshResource, h]

theorem before_alternating_safe_order (n : Nat) :
    ValidOrder (beforeAlternating n) [n + 1, n + 2, 0] := by
  refine ⟨?_, ?_, ?_⟩
  · simp
  · intro p; simp [beforeAlternating, or_comm, or_left_comm]
  · by_cases h : n % 2 = 0 <;>
      simp [completion, canFinish, beforeAlternating, freshResource, h]

/-- Availability and the post-state Banker condition are both established
for the younger request selected in every epoch. -/
theorem fresh_request_admissible (n : Nat) :
    available (beforeAlternating n) (n + 2) [freshResource n] = true ∧
    Safe (afterAlternating n) :=
  ⟨fresh_request_available n, ⟨[n + 1, n + 2, 0], alternating_safe_order n⟩⟩

theorem release_matches_next_epoch (n : Nat) :
    releaseOld n = (beforeAlternating (n + 1)).owner := by
  funext r
  by_cases h : n % 2 = 0
  · have hn : (n + 1) % 2 ≠ 0 := by omega
    cases r <;> simp [releaseOld, afterAlternating, beforeAlternating, freshResource, h, hn]
  · have hn : (n + 1) % 2 = 0 := by omega
    cases r <;> simp [releaseOld, afterAlternating, beforeAlternating, freshResource, h, hn]

theorem every_holder_releases_within_two (n : Nat) (r : Resource) :
    (beforeAlternating (n + 2)).owner r ≠ some (n + 2) := by
  simp only [beforeAlternating]
  split <;> simp

theorem fresh_held_until_next_epoch (n : Nat) :
    (beforeAlternating (n + 1)).owner (freshResource n) = some (n + 2) := by
  by_cases h : n % 2 = 0
  · have hn : (n + 1) % 2 ≠ 0 := by omega
    simp [beforeAlternating, freshResource, h, hn]
  · have hn : (n + 1) % 2 = 0 := by omega
    simp [beforeAlternating, freshResource, h, hn]

inductive Ticket where
  | tag
  | later (n : Nat)
  deriving DecidableEq

def alternatingEligibility (n : Nat) : Ticket → Bool
  | .tag => available (beforeAlternating n) 0 [.x, .y]
  | .later _ => true

/-- A symbolic infinite queue trace, not an extrapolation from a finite run. -/
theorem alternating_queue (n : Nat) :
    queueAt [Ticket.tag] (fun k => [.later k]) alternatingEligibility n =
      [.tag, .later n] := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp [queueAt, ih, dispatch, alternatingEligibility, target_always_resource_blocked]

theorem alternating_starves (n : Nat) :
    grantAt [Ticket.tag] (fun k => [.later k]) alternatingEligibility n =
      some (.later n) := by
  simp [grantAt, alternating_queue, dispatch, alternatingEligibility,
    target_always_resource_blocked]

/-- Bridge the symbolic queue's only current younger candidate to the
concrete resource state: the tag is blocked, the selected fresh job can own
its requested token, and the proposed allocation has a complete safe order.
The next owner state is obtained by releasing the preceding holder. -/
theorem alternating_resource_queue_certificate (n : Nat) :
    grantAt [Ticket.tag] (fun k => [.later k]) alternatingEligibility n = some (.later n) ∧
    available (beforeAlternating n) 0 [.x, .y] = false ∧
    available (beforeAlternating n) (n + 2) [freshResource n] = true ∧
    Safe (beforeAlternating n) ∧ Safe (afterAlternating n) ∧
    releaseOld n = (beforeAlternating (n + 1)).owner := by
  exact ⟨alternating_starves n, target_always_resource_blocked n,
    fresh_request_available n,
    ⟨[n + 1, n + 2, 0], before_alternating_safe_order n⟩,
    (fresh_request_admissible n).2, release_matches_next_epoch n⟩

/-- At a release the logical job B is admissible. Keeping its original key
puts it first; recreating it behind the newly arrived ticket loses the grant.
The reset policy is outside the append-only persistence model. -/
theorem reset_key_changes_winner (n : Nat) :
    (dispatch (fun _ : Ticket => true) [.tag, .later n]).1 = some .tag ∧
    (dispatch (fun _ : Ticket => true) [.later n, .tag]).1 = some (.later n) := by
  constructor <;> rfl

/-- Recreating the still-unserved tag gives it the newest key. Other tickets
retain their relative order. In an implementation this is a failed retry that
overwrites first-submission time after the new job has arrived. -/
def rekeyTag (queue : List Ticket) : List Ticket :=
  queue.filter (fun t => decide (t ≠ .tag)) ++ [.tag]

/-- Only open decision epochs are indexed here. Between them the resource
gate may close, a newcomer is received, and the same logical tag is retried.
This operation is deliberately outside `queueAt`'s immutable-order contract. -/
def rekeyedQueue : Nat → List Ticket
  | 0 => rekeyTag [.tag, .later 0]
  | n + 1 => rekeyTag ((dispatch (fun _ => true) (rekeyedQueue n)).2 ++ [.later (n + 1)])

theorem rekeyed_queue_shape (n : Nat) : rekeyedQueue n = [.later n, .tag] := by
  induction n with
  | zero => rfl
  | succ n ih => simp [rekeyedQueue, ih, dispatch, rekeyTag]

/-- Despite admissibility at every open opportunity, a reset-on-retry policy
serves a fresh logical job and retains the original tag in every cycle. -/
theorem reset_age_starves (n : Nat) :
    dispatch (fun _ => true) (rekeyedQueue n) = (some (.later n), [.tag]) := by
  simp [rekeyed_queue_shape, dispatch]

end DynamicEligibility.ResourceExamples
