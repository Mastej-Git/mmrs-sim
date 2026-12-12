import Std

/-! Unit-arc semantics of a fixed MMRSNet. Markings enumerate tokens and their ordering
has no operational significance. The firing checker tests every input and output.
Geometry, plant event timing, queue order and the Banker heuristic are external. -/
namespace FixedNet

structure Stage where
  robot : Nat
  acquired : Nat
  released : Nat
  deriving DecidableEq, Repr

inductive Place where
  | stage (key : Stage)
  | resource (id : Nat)
  deriving DecidableEq, Repr

inductive Kind where
  | grant
  | release
  deriving DecidableEq, Repr

structure Edge where
  src : Stage
  kind : Kind
  resources : List Nat
  deriving Repr

def Edge.dst (e : Edge) : Stage :=
  match e.kind with
  | .grant => {e.src with acquired := e.src.acquired + 1}
  | .release => {e.src with released := e.src.released + 1}

def Edge.inputs (e : Edge) : List Place :=
  .stage e.src :: (match e.kind with
    | .grant => e.resources.map .resource
    | .release => [])

def Edge.outputs (e : Edge) : List Place :=
  .stage e.dst :: (match e.kind with
    | .grant => []
    | .release => e.resources.map .resource)

abbrev Marking := List Place
abbrev Holds := Stage → Nat → Bool

/-- Subtract one token at each input, or fail before the firing is visible. -/
def consume : List Place → Marking → Option Marking
  | [], m => some m
  | p :: ps, m =>
    if p ∈ m then consume ps (m.erase p) else none

/-- All places have capacity one. Output duplicates would violate that capacity. -/
def Edge.fire (e : Edge) (m : Marking) : Option Marking := do
  let rest ← consume e.inputs m
  if e.outputs.Nodup ∧ e.outputs.all (fun p => !(rest.contains p)) then
    some (e.outputs ++ rest)
  else
    none

def robotWeight (robot : Nat) : Place → Bool
  | .stage s => s.robot == robot
  | .resource _ => false

def resourceWeight (held : Holds) (r : Nat) : Place → Bool
  | .stage s => held s r
  | .resource k => k == r

/-- In a generated net, the held-set label changes exactly on the bundled resources. -/
def Edge.LabelsAt (e : Edge) (held : Holds) (r : Nat) : Prop :=
  if r ∈ e.resources then
    match e.kind with
    | .grant => held e.src r = false ∧ held e.dst r = true
    | .release => held e.src r = true ∧ held e.dst r = false
  else held e.src r = held e.dst r

theorem consume_count {ins : List Place} {m rest : Marking} (w : Place → Bool)
    (h : consume ins m = some rest) :
    m.countP w = ins.countP w + rest.countP w := by
  induction ins generalizing m with
  | nil => simp [consume] at h; simp [h]
  | cons p ps ih =>
    simp only [consume] at h
    split at h
    · rename_i hp
      have hperm := (List.perm_cons_erase hp).countP_eq w
      have hrest := ih h
      simp only [List.countP_cons] at hperm ⊢
      omega
    · contradiction

theorem fire_preserves_weight {e : Edge} {m m' : Marking} (w : Place → Bool)
    (hbal : e.inputs.countP w = e.outputs.countP w) (h : e.fire m = some m') :
    m'.countP w = m.countP w := by
  unfold Edge.fire at h
  cases hrest : consume e.inputs m with
  | none => simp [hrest] at h
  | some rest =>
    simp only [hrest, bind, Option.bind] at h
    split at h
    · cases h
      simp only [List.countP_append]
      rw [← hbal, ← consume_count w hrest]
    · contradiction

private theorem robot_arcs (e : Edge) (robot : Nat) :
    e.inputs.countP (robotWeight robot) = e.outputs.countP (robotWeight robot) := by
  cases e with
  | mk src kind resources =>
    cases kind <;> simp [Edge.inputs, Edge.outputs, Edge.dst, robotWeight, List.countP_cons,
      Function.comp_def]

private theorem resource_arcs (e : Edge) (held : Holds) (r : Nat)
    (hn : e.resources.Nodup) (hl : e.LabelsAt held r) :
    e.inputs.countP (resourceWeight held r) = e.outputs.countP (resourceWeight held r) := by
  have hc : (e.resources.map Place.resource).countP (resourceWeight held r) =
      (if r ∈ e.resources then 1 else 0) := by
    rw [List.countP_map]
    exact hn.count
  cases k : e.kind <;> by_cases hm : r ∈ e.resources
  all_goals simp only [Edge.LabelsAt, hm, k, ↓reduceIte] at hl
  all_goals simp only [Edge.inputs, Edge.outputs, k, List.countP_cons, resourceWeight,
    hc, List.countP_nil, hm, ↓reduceIte]
  all_goals first | simp [hl.1, hl.2] | simp [hl]

theorem fire_preserves_stage {e : Edge} {m m' : Marking} (h : e.fire m = some m') (i : Nat) :
    m'.countP (robotWeight i) = m.countP (robotWeight i) :=
  fire_preserves_weight _ (robot_arcs e i) h

theorem fire_preserves_resource {e : Edge} {m m' : Marking} (held : Holds) (r : Nat)
    (hn : e.resources.Nodup) (hl : e.LabelsAt held r) (h : e.fire m = some m') :
    m'.countP (resourceWeight held r) = m.countP (resourceWeight held r) :=
  fire_preserves_weight _ (resource_arcs e held r hn hl) h

/-- A source token of a unit-consistent marking enables any outgoing release.
Pending requests and the Banker order play no role in this enabling condition. -/
theorem release_enabled {e : Edge} {m : Marking} (held : Holds)
    (hk : e.kind = .release) (hs : Place.stage e.src ∈ m)
    (hn : e.resources.Nodup) (hr : m.countP (robotWeight e.src.robot) = 1)
    (hu : ∀ r ∈ e.resources, e.LabelsAt held r ∧ m.countP (resourceWeight held r) = 1) :
    ∃ next, e.fire m = some next := by
  let rest := m.erase (.stage e.src)
  have hc : consume e.inputs m = some rest := by simp [Edge.inputs, hk, consume, hs, rest]
  have destRobot : e.dst.robot = e.src.robot := by simp [Edge.dst, hk]
  have absent (w : Place → Bool) (hsw : w (.stage e.src)) (hunit : m.countP w = 1) :
      ∀ p ∈ rest, ¬w p := by
    have splitCount := consume_count w hc
    simp [Edge.inputs, hk, hsw] at splitCount
    have hz : rest.countP w = 0 := by omega
    exact List.countP_eq_zero.mp hz
  have hn' : (e.resources.map Place.resource).Nodup :=
    hn.map _ (by intro a b hab he; cases he; exact hab rfl)
  have hno : e.outputs.Nodup := by simp [Edge.outputs, hk, hn']
  have hfree : e.outputs.all (fun p => !(rest.contains p)) = true := by
    apply List.all_eq_true.mpr
    intro p hp
    simp only [Edge.outputs, hk, List.mem_cons, List.mem_map] at hp
    have noMem : p ∉ rest := by
      intro hin
      rcases hp with heq | ⟨r, hm, heq⟩
      · subst p
        exact absent _ (by simp [robotWeight]) hr _ hin (by simp [robotWeight, destRobot])
      · subst p
        obtain ⟨hl, hh⟩ := hu r hm
        have hsrc : held e.src r = true := by
          simp [Edge.LabelsAt, hm, hk] at hl
          exact hl.1
        exact absent _ hsrc hh _ hin (by simp [resourceWeight])
    simpa using noMem
  exact ⟨e.outputs ++ rest, by simp only [Edge.fire, hc, bind, Option.bind, if_pos (And.intro hno hfree)]⟩

/-- Sequence entries are indices in one fixed transition table. -/
def replay (net : Array Edge) : List Nat → Marking → Option Marking
  | [], m => some m
  | id :: tail, m => do
    let e ← net[id]?
    let m' ← e.fire m
    replay net tail m'

inductive Reachable (net : Array Edge) (start : Marking) : Marking → Prop where
  | init : Reachable net start start
  | step {m m' : Marking} {i : Nat} {e : Edge} : Reachable net start m →
    net[i]? = some e → e.fire m = some m' → Reachable net start m'

theorem replay_reachable {net : Array Edge} {ids : List Nat} {m last : Marking}
    (h : replay net ids m = some last) : Reachable net m last := by
  suffices lift : ∀ start, Reachable net start m → Reachable net start last from
    lift m .init
  induction ids generalizing m with
  | nil =>
    intro start h0
    simp [replay] at h
    exact h ▸ h0
  | cons i ids ih =>
    intro start h0
    cases he : net[i]? with
    | none => simp [replay, he] at h
    | some e =>
      cases hf : e.fire m with
      | none => simp [replay, he, hf] at h
      | some mid =>
        simp only [replay, he, hf, bind, Option.bind] at h
        exact ih h start (.step h0 he hf)

/-- Unit values established on the initial marking propagate along all finite firings. -/
theorem reachable_unit {net : Array Edge} {start m : Marking}
    (hr : Reachable net start m) (held : Holds) (i r : Nat)
    (hl : ∀ (j : Nat) (e : Edge), net[j]? = some e → e.resources.Nodup ∧ e.LabelsAt held r)
    (hs : start.countP (robotWeight i) = 1)
    (hf : start.countP (resourceWeight held r) = 1) :
    m.countP (robotWeight i) = 1 ∧ m.countP (resourceWeight held r) = 1 := by
  induction hr with
  | init => exact ⟨hs, hf⟩
  | step _ he hfire ih =>
    obtain ⟨hn, hw⟩ := hl _ _ he
    exact ⟨(fire_preserves_stage hfire i).trans ih.1,
      (fire_preserves_resource held r hn hw hfire).trans ih.2⟩


/-- A successful witness reaches the exact target multiset, up to list ordering. -/
def certifies (net : Array Edge) (start goal : Marking) (witness : List Nat) : Bool :=
  match replay net witness start with
  | none => false
  | some last => decide (last.Perm goal)

theorem certifies_sound {net : Array Edge} {start goal : Marking} {witness : List Nat}
    (h : certifies net start goal witness) :
    ∃ last, Reachable net start last ∧ last.Perm goal := by
  cases hrun : replay net witness start with
  | none => simp [certifies, hrun] at h
  | some last =>
    exact ⟨last, replay_reachable hrun, by simpa [certifies, hrun] using h⟩

def Edge.labelsAgree (e : Edge) (held : Holds) (r : Nat) : Bool :=
  if r ∈ e.resources then
    match e.kind with
    | .grant => !(held e.src r) && held e.dst r
    | .release => held e.src r && !(held e.dst r)
  else held e.src r == held e.dst r

theorem labelsAgree_iff (e : Edge) (held : Holds) (r : Nat) :
    e.labelsAgree held r = true ↔ e.LabelsAt held r := by
  by_cases hm : r ∈ e.resources <;> cases hk : e.kind <;>
    simp [Edge.labelsAgree, Edge.LabelsAt, hm, hk]

/-- Finite hypotheses of reachable_unit on all declared robot and resource IDs. -/
def checkUnits (net : Array Edge) (held : Holds) (start : Marking)
    (robots resources : List Nat) : Bool :=
  robots.all (fun i => start.countP (robotWeight i) == 1) &&
  resources.all (fun r => start.countP (resourceWeight held r) == 1 &&
    net.all (fun e => decide e.resources.Nodup && e.labelsAgree held r))

theorem checkUnits_sound {net : Array Edge} {held : Holds} {start m : Marking}
    {robots resources : List Nat} (checked : checkUnits net held start robots resources)
    (hr : Reachable net start m) {i r : Nat} (hi : i ∈ robots) (hh : r ∈ resources) :
    m.countP (robotWeight i) = 1 ∧ m.countP (resourceWeight held r) = 1 := by
  simp only [checkUnits, Bool.and_eq_true, List.all_eq_true, beq_iff_eq,
    Array.all_eq_true_iff_forall_mem, decide_eq_true_eq, labelsAgree_iff] at checked
  obtain ⟨hs, hc⟩ := checked
  obtain ⟨hf, hl⟩ := hc r hh
  exact reachable_unit hr held i r (fun _ _ he => hl _ (Array.mem_of_getElem? he)) (hs i hi) hf

end FixedNet
