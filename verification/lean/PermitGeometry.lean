import Std

/-! Swept-permit certificates for the simulator's quadratic Bézier pieces.
The executable checks use exact rationals. The soundness argument allows a
parameter in any linearly ordered field containing those rationals. -/
namespace PermitGeometry
open Lean.Grind Std

@[ext] structure Point (K : Type) where
  x : K
  y : K
  deriving Repr, DecidableEq

structure Quad (K : Type) where
  a : Point K
  b : Point K
  c : Point K
  deriving Repr, DecidableEq

def mix {K} [Ring K] (t a b : K) := (1-t)*a + t*b

def blend {K} [Ring K] (t : K) (a b : Point K) : Point K :=
  ⟨mix t a.x b.x, mix t a.y b.y⟩

def blossom {K} [Ring K] (q : Quad K) (s t : K) : Point K :=
  blend t (blend s q.a q.b) (blend s q.b q.c)

def eval {K} [Ring K] (q : Quad K) (t : K) := blossom q t t

/-- Under affine local parameter t, these three controls describe the parent
curve from parameter lo to hi. Equal bounds represent a parked point. -/
def restrict {K} [Ring K] (q : Quad K) (lo hi : K) : Quad K :=
  ⟨eval q lo, blossom q lo hi, eval q hi⟩

theorem eval_restrict {K} [CommRing K] (q : Quad K) (lo hi t : K) :
    eval (restrict q lo hi) t = eval q (mix t lo hi) := by
  apply Point.ext <;> simp only [restrict, eval, blossom, blend, mix] <;> grind

def dot {K} [Ring K] (d p : Point K) := d.x*p.x + d.y*p.y

/-- Projection of a quadratic is itself a scalar quadratic. -/
theorem dot_eval {K} [CommRing K] (d : Point K) (q : Quad K) (t : K) :
    dot d (eval q t) =
      mix t (mix t (dot d q.a) (dot d q.b)) (mix t (dot d q.b) (dot d q.c)) := by
  simp only [eval, blossom, dot, blend, mix]
  grind

/-- A proof may use the ordinary inclusion of rationals into the reals.
The concrete certificates reduce using exact rational arithmetic. -/
structure Embedding (K : Type) [Ring K] [LT K] where
  lift : Rat → K
  zero : lift 0 = 0
  one : lift 1 = 1
  add (a b) : lift (a+b) = lift a + lift b
  sub (a b) : lift (a-b) = lift a - lift b
  mul (a b) : lift (a*b) = lift a * lift b
  lt {a b} : a < b → lift a < lift b

def Point.map {K S} (p : Point K) (f : K → S) : Point S := ⟨f p.x, f p.y⟩
def Quad.map {K S} (q : Quad K) (f : K → S) : Quad S := ⟨q.a.map f, q.b.map f, q.c.map f⟩


structure Segment where
  parent : Quad Rat
  lo : Rat
  hi : Rat
  deriving Repr

def Segment.controls (s : Segment) := restrict s.parent s.lo s.hi

def Segment.valid (s : Segment) : Bool := decide (0 ≤ s.lo ∧ s.lo ≤ s.hi ∧ s.hi ≤ 1)

def upper (d : Point Rat) (q : Quad Rat) := max (dot d q.a) (max (dot d q.b) (dot d q.c))
def lower (d : Point Rat) (q : Quad Rat) := min (dot d q.a) (min (dot d q.b) (dot d q.c))

/-- The gap is strict: closed discs at tangency are never certified separate. -/
def checkPair (d : Point Rat) (a b : Segment) (ra rb : Rat) : Bool :=
  a.valid && b.valid && decide (0 ≤ ra ∧ 0 ≤ rb ∧ dot d d = 1 ∧
    upper d a.controls + ra + rb < lower d b.controls)

section Soundness
variable {K : Type} [Field K] [LT K]

theorem Embedding.le [LE K] [LawfulOrderLT K] [IsLinearOrder K] (e : Embedding K) {a b : Rat} (h : a ≤ b) : e.lift a ≤ e.lift b := by
  by_cases he : a = b
  · subst b; exact Std.le_refl _
  · exact Std.le_of_lt (e.lt (by grind))

private theorem map_dot (e : Embedding K) (d p : Point Rat) :
    dot (d.map e.lift) (p.map e.lift) = e.lift (dot d p) := by
  simp [dot, Point.map, e.add, e.mul]

private theorem map_restrict (e : Embedding K) (s : Segment) :
    s.controls.map e.lift = restrict (s.parent.map e.lift) (e.lift s.lo) (e.lift s.hi) := by
  simp only [Segment.controls, restrict, eval, blossom, blend, mix, Quad.map,
    Point.map, e.add, e.mul, e.sub, e.one]

variable [LE K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

private theorem mix_le {t a b k : K} (h0 : 0 ≤ t) (h1 : t ≤ 1) (ha : a ≤ k) (hb : b ≤ k) :
    mix t a b ≤ k := by
  have h := OrderedRing.mul_le_mul_of_nonneg_left ha (show 0 ≤ 1-t by grind)
  have h' := OrderedRing.mul_le_mul_of_nonneg_left hb h0
  unfold mix
  grind

private theorem le_mix {t a b k : K} (h0 : 0 ≤ t) (h1 : t ≤ 1) (ha : k ≤ a) (hb : k ≤ b) :
    k ≤ mix t a b := by
  have h := OrderedRing.mul_le_mul_of_nonneg_left ha (show 0 ≤ 1-t by grind)
  have h' := OrderedRing.mul_le_mul_of_nonneg_left hb h0
  unfold mix
  grind

private theorem eval_upper (e : Embedding K) (d : Point Rat) (q : Quad Rat)
    {t : K} (h0 : 0 ≤ t) (h1 : t ≤ 1) :
    dot (d.map e.lift) (eval (q.map e.lift) t) ≤ e.lift (upper d q) := by
  rw [dot_eval]
  simp only [Quad.map, map_dot]
  apply mix_le h0 h1 <;> apply mix_le h0 h1 <;> apply e.le <;> unfold upper <;> grind

private theorem eval_lower (e : Embedding K) (d : Point Rat) (q : Quad Rat)
    {t : K} (h0 : 0 ≤ t) (h1 : t ≤ 1) :
    e.lift (lower d q) ≤ dot (d.map e.lift) (eval (q.map e.lift) t) := by
  rw [dot_eval]
  simp only [Quad.map, map_dot]
  apply le_mix h0 h1 <;> apply le_mix h0 h1 <;> apply e.le <;> unfold lower <;> grind

def inDisc (p c : Point K) (r : K) : Prop :=
  0 ≤ r ∧ (p.x-c.x)*(p.x-c.x) + (p.y-c.y)*(p.y-c.y) ≤ r*r

private theorem projection_bounds (d p c : Point K) (r : K)
    (direction : dot d d = 1) (inside : inDisc p c r) :
    dot d c - r ≤ dot d p ∧ dot d p ≤ dot d c + r := by
  let x := p.x - c.x
  let y := p.y - c.y
  let v := d.x*x + d.y*y
  let w := d.x*y - d.y*x
  obtain ⟨hr, hdist⟩ := inside
  change x*x + y*y ≤ r*r at hdist
  have identity : v*v + w*w = (dot d d)*(x*x + y*y) := by
    dsimp [v, w, dot]; grind
  rw [direction] at identity
  have hw : 0 ≤ w^2 := OrderedRing.sq_nonneg
  have hsq : v*v ≤ r*r := by grind
  have lo : -r ≤ v := by
    apply Classical.byContradiction
    intro h
    have := OrderedRing.mul_pos (show 0 < -r-v by grind) (show 0 < r-v by grind)
    grind
  have hi : v ≤ r := by
    apply Classical.byContradiction
    intro h
    have := OrderedRing.mul_pos (show 0 < v-r by grind) (show 0 < v+r by grind)
    grind
  have vd : v = dot d p - dot d c := by dsimp [v,x,y,dot]; grind
  grind

/-- All points visited by closed discs along the parent curve on its restricted interval. -/
def Sweeps (e : Embedding K) (s : Segment) (radius : Rat) (p : Point K) : Prop :=
  ∃ t : K, 0 ≤ t ∧ t ≤ 1 ∧
    inDisc p (eval (s.parent.map e.lift) (mix t (e.lift s.lo) (e.lift s.hi))) (e.lift radius)

theorem checkPair_sound (e : Embedding K) {d a b ra rb} (ok : checkPair d a b ra rb = true)
    (p : Point K) : ¬ (Sweeps e a ra p ∧ Sweeps e b rb p) := by
  simp only [checkPair, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨_, _, unit, gap⟩ := ok.2
  have direction : dot (d.map e.lift) (d.map e.lift) = 1 := by rw [map_dot, unit, e.one]
  rintro ⟨⟨t, ht0, ht1, ha⟩, ⟨u, hu0, hu1, hb⟩⟩
  rw [← eval_restrict, ← map_restrict] at ha hb
  have ap := (projection_bounds _ _ _ _ direction ha).2
  have bp := (projection_bounds _ _ _ _ direction hb).1
  have au := eval_upper e d a.controls ht0 ht1
  have bl := eval_lower e d b.controls hu0 hu1
  have separated := e.lt gap
  simp only [e.add] at separated
  grind

end Soundness

/-- Old and new permits both stay in scope for the zero-motion handover. -/
structure Permit where
  before : List Segment
  after : List Segment
  radius : Rat

def Permit.pieces (a : Permit) := a.before ++ a.after

def Permit.valid (a : Permit) : Bool :=
  !a.before.isEmpty && !a.after.isEmpty && a.pieces.all Segment.valid && decide (0 ≤ a.radius)

/-- The exporter suggests directions. Lean chooses a passing projection for
each pair of restricted pieces in the full Cartesian product. -/
def checkPermits (directions : List (Point Rat)) (a b : Permit) : Bool :=
  a.valid && b.valid && a.pieces.all (fun s => b.pieces.all (fun t =>
    directions.any (fun d => checkPair d s t a.radius b.radius)))

section
variable {K : Type} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

def Occupied (e : Embedding K) (a : Permit) (p : Point K) : Prop :=
  ∃ s ∈ a.before ++ a.after, Sweeps e s a.radius p

theorem checkPermits_sound (e : Embedding K) (a b : Permit) (ds : List (Point Rat))
    (ok : checkPermits ds a b = true) (p : Point K) :
    ¬ (Occupied e a p ∧ Occupied e b p) := by
  rintro ⟨⟨s, hs, ha⟩, ⟨t, ht, hb⟩⟩
  simp only [checkPermits, Bool.and_eq_true, List.all_eq_true, List.any_eq_true] at ok
  obtain ⟨d, _, hd⟩ := ok.2 s hs t ht
  exact checkPair_sound e hd p ⟨ha, hb⟩

/-- All three unordered robot pairs, at one control-phase boundary. -/
def ThreeSeparated (e : Embedding K) (a b c : Permit) : Prop :=
  ∀ p : Point K, ¬ (Occupied e a p ∧ Occupied e b p) ∧
    ¬ (Occupied e a p ∧ Occupied e c p) ∧ ¬ (Occupied e b p ∧ Occupied e c p)

theorem threeSeparated_of_checks (e : Embedding K) {a b c : Permit}
    {ab ac bc : List (Point Rat)} (hab : checkPermits ab a b = true)
    (hac : checkPermits ac a c = true) (hbc : checkPermits bc b c = true) :
    ThreeSeparated e a b c := fun p =>
  ⟨checkPermits_sound e _ _ _ hab p, checkPermits_sound e _ _ _ hac p,
    checkPermits_sound e _ _ _ hbc p⟩

end
end PermitGeometry
