import Liveness

/-! Instantiation interface for atomic multi-resource and Banker admission.

The queue proof is not a new verification of a particular Banker algorithm.
`banker` is the supplied Boolean post-state checker; the optional soundness
hypothesis below connects its true answer to a semantic state-safety predicate.
`ResourceExamples.lean` instantiates a concrete finite unit-token Banker model.
-/

namespace DynamicEligibility

/-- The exact resources and all remaining guards are evaluated for this ticket
in the current state. `canOwn` includes free resources and resources already
held by the requesting robot, according to the host controller's semantics. -/
structure AdmissionInterface (State Ticket Resource : Type) where
  cover : State → Ticket → List Resource
  canOwn : State → Ticket → Resource → Bool
  guards : State → Ticket → Bool
  propose : State → Ticket → State
  banker : State → Bool

def AdmissionInterface.admissible (api : AdmissionInterface State Ticket Resource)
    (state : State) (ticket : Ticket) : Bool :=
  (api.cover state ticket).all (api.canOwn state ticket) &&
    api.guards state ticket && api.banker (api.propose state ticket)

theorem admission_iff (api : AdmissionInterface State Ticket Resource)
    (state : State) (ticket : Ticket) :
    api.admissible state ticket = true ↔
      (∀ resource, resource ∈ api.cover state ticket → api.canOwn state ticket resource = true) ∧
      api.guards state ticket = true ∧ api.banker (api.propose state ticket) = true := by
  simp [AdmissionInterface.admissible, List.all_eq_true, and_assoc]

/-- A granted request satisfies every resource guard and the post-state test. -/
theorem selected_admission_conditions (api : AdmissionInterface State Ticket Resource)
    (state : State) (queue : List Ticket) (ticket : Ticket)
    (selected : (dispatch (api.admissible state) queue).1 = some ticket) :
    (∀ resource, resource ∈ api.cover state ticket → api.canOwn state ticket resource = true) ∧
      api.guards state ticket = true ∧ api.banker (api.propose state ticket) = true := by
  exact (admission_iff api state ticket).mp
    (selected_eligible (api.admissible state) queue ticket selected)

/-- Semantic safety needs the soundness of the provided Banker checker. -/
theorem selected_poststate_safe (api : AdmissionInterface State Ticket Resource)
    (Safe : State → Prop) (sound : ∀ state, api.banker state = true → Safe state)
    (state : State) (queue : List Ticket) (ticket : Ticket)
    (selected : (dispatch (api.admissible state) queue).1 = some ticket) :
    Safe (api.propose state ticket) := by
  exact sound _ (selected_admission_conditions api state queue ticket selected).2.2

/-- The FIFO opportunity bound applies to the full conjunction of resource
availability, remaining guards and Banker-safe tentative post-state. The state
trace may change arbitrarily; sufficient observed admissibility is required. -/
theorem banker_admission_service (api : AdmissionInterface State Ticket Resource)
    (states : Nat → State) (older : List Ticket) (tag : Ticket) (younger : List Ticket)
    (arrivals : Nat → List Ticket) (n : Nat)
    (enough : older.length < countTrue (fun k => api.admissible (states k) tag) n) :
    ∃ k, k < n ∧
      grantAt (older ++ tag :: younger) arrivals (fun k => api.admissible (states k)) k = some tag := by
  exact served_of_enough_eligible older tag younger arrivals
    (fun k => api.admissible (states k)) n enough

end DynamicEligibility
