import Std

/-! Oldest-received service when a queued request can temporarily lose eligibility.
The persistent ticket is the distinguished position between `older` and `younger`.
Both lists use receipt order with a fixed tie rule. Each new job receives its own
ticket. New arrivals in these rounds come after the distinguished position.
Eligibility at a choice includes availability of the entire cover and a successful
Banker check; the predicate may change arbitrarily from one choice to the next. -/

namespace EligibleService

structure Queue (α : Type) where
  older : List α
  younger : List α

structure Round (α : Type) where
  arrivals : List α
  eligible : α → Bool
  taggedEligible : Bool

/-- Serve the first eligible ordinary ticket, keeping all skipped tickets in
receipt order. `none` means there was no eligible ticket in this list. -/
def grantFirst (eligible : α → Bool) : List α → Option (List α)
  | [] => none
  | t :: ts =>
    if eligible t then some ts else (grantFirst eligible ts).map (t :: ·)

private theorem grantFirst_length {eligible : α → Bool} {ts left : List α}
    (h : grantFirst eligible ts = some left) : left.length + 1 = ts.length := by
  induction ts generalizing left with
  | nil => simp [grantFirst] at h
  | cons t ts ih =>
    simp only [grantFirst] at h
    split at h
    · cases h; rfl
    · cases e : grantFirst eligible ts with
      | none => simp [e] at h
      | some rest =>
        simp only [e, Option.map_some, Option.some.injEq] at h
        subst left
        simp [ih e]

/-- At one release try the older tickets, the distinguished ticket, then the
younger tickets (including this round's arrivals). `none` means that the
distinguished ticket was served. -/
def release (q : Queue α) (r : Round α) : Option (Queue α) :=
  let younger := q.younger ++ r.arrivals
  match grantFirst r.eligible q.older with
  | some left => some ⟨left, younger⟩
  | none =>
    if r.taggedEligible then none
    else some ⟨q.older, (grantFirst r.eligible younger).getD younger⟩

def waitingAfter (q : Queue α) : List (Round α) → Option (Queue α)
  | [] => some q
  | r :: rs => (release q r).bind (fun pending => waitingAfter pending rs)

def opportunities : List (Round α) → Nat
  | [] => 0
  | r :: rs => (if r.taggedEligible then 1 else 0) + opportunities rs

private theorem skipped_release {q left : Queue α} {r : Round α}
    (h : release q r = some left) :
    left.older.length + (if r.taggedEligible then 1 else 0) ≤ q.older.length := by
  cases e : grantFirst r.eligible q.older with
  | some rest =>
    simp only [release, e, Option.some.injEq] at h
    subst left
    have := grantFirst_length e
    cases r.taggedEligible <;> simp <;> omega
  | none =>
    cases tag : r.taggedEligible <;> simp [release, e, tag] at h
    subst left
    simp

/-- For every finite history in which the distinguished request is still
pending, each missed opportunity at which it was eligible accounts for a
different removed predecessor. Rounds in which it was ineligible are unrestricted. -/
theorem missed_eligible_opportunities {q remaining : Queue α} {rounds : List (Round α)}
    (h : waitingAfter q rounds = some remaining) :
    remaining.older.length + opportunities rounds ≤ q.older.length := by
  induction rounds generalizing q with
  | nil =>
    simp only [waitingAfter, Option.some.injEq] at h
    subst remaining
    simp [opportunities]
  | cons r rs ih =>
    cases e : release q r with
    | none => simp [waitingAfter, e] at h
    | some left =>
      simp only [waitingAfter, e, Option.bind_some] at h
      have step := skipped_release e
      have tail := ih h
      simp only [opportunities]
      omega

/-- By the (k+1)st opportunity at which this request is eligible it has
received service, where k is the initial number of older queued tickets. -/
theorem served_by_eligible_opportunity (q : Queue α) (rounds : List (Round α))
    (enough : q.older.length < opportunities rounds) : waitingAfter q rounds = none := by
  cases h : waitingAfter q rounds with
  | none => rfl
  | some rem =>
    have := missed_eligible_opportunities h
    omega

end EligibleService
