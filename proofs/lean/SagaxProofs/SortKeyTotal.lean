import SagaxProofs.SortKeyOrder

/-!
# Sort Key Comparator Is a Strict Total Order

Continues `SortKeyOrder`: the bounded key comparator (`keyCmp`, `entryOrd`) is a strict total
order with no hypothesis on the encoder (`keyCmp_total`), and sorting by (key, arrival address)
is the stable sort by key (`sort_by_key_addr_eq_stable`).
-/

namespace SagaxProofs.SortKeyOrder

section Model

variable {V : Type}

/-! ## The comparator is a strict total order -/

/-- `f` is a total preorder on the elements satisfying `P`, given as `Ordering`: antisymmetric
in its two arguments and transitive for `<=`. -/
def IsOrd {α : Type} (P : α → Prop) (f : α → α → Ordering) : Prop :=
  (∀ a b, P a → P b → f a b = swapOrd (f b a)) ∧
  (∀ a b c, P a → P b → P c → f a b ≠ .gt → f b c ≠ .gt → f a c ≠ .gt)

theorem isOrd_lexCmp : IsOrd (fun _ => True) lexCmp :=
  ⟨fun a b _ _ => lexCmp_swap a b, fun a b c _ _ _ => lexCmp_trans a b c⟩

theorem isOrd_cmpNat : IsOrd (fun _ => True) cmpNat :=
  ⟨fun a b _ _ => cmpNat_swap a b, fun a b c _ _ _ => cmpNat_trans a b c⟩

theorem isOrd_comap {α β : Type} {P : α → Prop} (f : α → α → Ordering) (g : β → α)
    (hf : IsOrd P f) : IsOrd (fun x => P (g x)) (fun a b => f (g a) (g b)) :=
  ⟨fun _ _ ha hb => hf.1 _ _ ha hb, fun _ _ _ ha hb hc => hf.2 _ _ _ ha hb hc⟩

theorem swapOrd_swapOrd (o : Ordering) : swapOrd (swapOrd o) = o := by
  cases o <;> rfl

theorem swapOrd_ne_gt (o : Ordering) : swapOrd o ≠ .gt ↔ o ≠ .lt := by
  cases o <;> simp [swapOrd]

theorem swapOrd_thenOrd (f g : Ordering) :
    swapOrd (thenOrd f g) = thenOrd (swapOrd f) (swapOrd g) := by
  cases f <;> simp [thenOrd, swapOrd]

/-- Strictness through a chain: `a < b <= c` gives `a < c`. -/
theorem IsOrd.lt_of_lt_le {α : Type} {P : α → Prop} {f : α → α → Ordering} (hf : IsOrd P f)
    {a b c : α} (pa : P a) (pb : P b) (pc : P c)
    (h1 : f a b = .lt) (h2 : f b c ≠ .gt) : f a c = .lt := by
  have hac : f a c ≠ .gt := hf.2 a b c pa pb pc (by simp [h1]) h2
  have hba : f b a = .gt := by rw [hf.1 b a pb pa, h1]; rfl
  by_cases hlt : f a c = .lt
  · exact hlt
  · have heq : f a c = .eq := by
      revert hac hlt; cases f a c <;> simp
    have hca : f c a = .eq := by rw [hf.1 c a pc pa, heq]; rfl
    have := hf.2 b c a pb pc pa h2 (by simp [hca])
    exact absurd hba this

/-- Strictness through a chain: `a <= b < c` gives `a < c`. -/
theorem IsOrd.lt_of_le_lt {α : Type} {P : α → Prop} {f : α → α → Ordering} (hf : IsOrd P f)
    {a b c : α} (pa : P a) (pb : P b) (pc : P c)
    (h1 : f a b ≠ .gt) (h2 : f b c = .lt) : f a c = .lt := by
  have hcb : f c b = .gt := by rw [hf.1 c b pc pb, h2]; rfl
  have hac : f a c ≠ .gt := hf.2 a b c pa pb pc h1 (by simp [h2])
  by_cases hlt : f a c = .lt
  · exact hlt
  · have heq : f a c = .eq := by
      revert hac hlt; cases f a c <;> simp
    have hca : f c a = .eq := by rw [hf.1 c a pc pa, heq]; rfl
    have := hf.2 c a b pc pa pb (by simp [hca]) h1
    exact absurd hcb this

/-- A lexicographic pair of orders: the second only needs to be transitive where the first
cannot tell its arguments apart. -/
theorem isOrd_then {α : Type} {P : α → Prop} (f g : α → α → Ordering) (hf : IsOrd P f)
    (hgs : ∀ a b, P a → P b → f a b = .eq → g a b = swapOrd (g b a))
    (hgt : ∀ a b c, P a → P b → P c → f a b = .eq → f b c = .eq →
      g a b ≠ .gt → g b c ≠ .gt → g a c ≠ .gt) :
    IsOrd P (fun a b => thenOrd (f a b) (g a b)) := by
  constructor
  · intro a b pa pb
    show thenOrd (f a b) (g a b) = swapOrd (thenOrd (f b a) (g b a))
    rw [swapOrd_thenOrd, hf.1 a b pa pb]
    cases hfa : f b a with
    | lt => simp [thenOrd, swapOrd]
    | gt => simp [thenOrd, swapOrd]
    | eq =>
      simp only [thenOrd, show swapOrd Ordering.eq = Ordering.eq from rfl]
      exact hgs a b pa pb (by rw [hf.1 a b pa pb, hfa]; rfl)
  · intro a b c pa pb pc h1 h2
    cases hab : f a b with
    | gt => simp [hab, thenOrd] at h1
    | lt =>
      have hbc : f b c ≠ .gt := by
        intro e; simp [e, thenOrd] at h2
      have := hf.lt_of_lt_le pa pb pc hab hbc
      simp [this, thenOrd]
    | eq =>
      cases hbc : f b c with
      | gt => simp [hbc, thenOrd] at h2
      | lt =>
        have := hf.lt_of_le_lt pa pb pc (by simp [hab]) hbc
        simp [this, thenOrd]
      | eq =>
        have hac : f a c = .eq := by
          have t1 := hf.2 a b c pa pb pc (by simp [hab]) (by simp [hbc])
          have t2 := hf.2 c b a pc pb pa (by rw [hf.1 c b pc pb, hbc]; simp [swapOrd])
            (by rw [hf.1 b a pb pa, hab]; simp [swapOrd])
          rw [hf.1 c a pc pa] at t2
          revert t1 t2; cases f a c <;> simp [swapOrd]
        simp only [hab, hbc, thenOrd] at h1 h2
        show thenOrd (f a c) (g a c) ≠ .gt
        simp only [hac, thenOrd]
        exact hgt a b c pa pb pc hab hbc h1 h2

variable {cmpV : V → V → Ordering} {enc : V → List UInt8}

/-- The column compare is a total preorder when the value compare is. -/
theorem colCmp_isOrd (hc : ∀ a b : V, cmpV a b = swapOrd (cmpV b a))
    (ht : ∀ a b c : V, cmpV a b ≠ .gt → cmpV b c ≠ .gt → cmpV a c ≠ .gt) (s : Spec) :
    IsOrd (fun _ => True) (colCmp cmpV s) := by
  have ne_lt : ∀ x y, cmpV x y ≠ .lt ↔ cmpV y x ≠ .gt := by
    intro x y; rw [hc x y]; cases cmpV y x <;> simp [swapOrd]
  constructor
  · intro a b _ _
    cases a with
    | none =>
      cases b with
      | none => simp [colCmp, swapOrd]
      | some y => by_cases hn : s.nullsFirst <;> simp [colCmp, hn, swapOrd]
    | some x =>
      cases b with
      | none => by_cases hn : s.nullsFirst <;> simp [colCmp, hn, swapOrd]
      | some y =>
        by_cases hd : s.desc
        · simp only [colCmp, hd, ↓reduceIte]
          rw [hc x y]
        · have hd' : s.desc = false := by simpa using hd
          simp only [colCmp, hd', Bool.false_eq_true, ↓reduceIte]
          exact hc x y
  · intro a b c _ _ _
    cases a with
    | none => cases b <;> cases c <;> by_cases hn : s.nullsFirst <;> simp [colCmp, hn]
    | some x =>
      cases b with
      | none => cases c <;> by_cases hn : s.nullsFirst <;> simp [colCmp, hn]
      | some y =>
        cases c with
        | none => by_cases hn : s.nullsFirst <;> simp [colCmp, hn]
        | some z =>
          intro h1 h2
          by_cases hd : s.desc
          · simp only [colCmp, hd, ↓reduceIte] at h1 h2 ⊢
            exact (swapOrd_ne_gt _).2 ((ne_lt x z).2
              (ht z y x ((ne_lt y z).1 ((swapOrd_ne_gt _).1 h2))
                ((ne_lt x y).1 ((swapOrd_ne_gt _).1 h1))))
          · have hd' : s.desc = false := by simpa using hd
            simp only [colCmp, hd', Bool.false_eq_true, ↓reduceIte] at h1 h2 ⊢
            exact ht x y z h1 h2

/-- The reference row compare is a total preorder on rows of the right length. -/
theorem refCmp_isOrd (hc : ∀ a b : V, cmpV a b = swapOrd (cmpV b a))
    (ht : ∀ a b c : V, cmpV a b ≠ .gt → cmpV b c ≠ .gt → cmpV a c ≠ .gt) :
    ∀ specs : List Spec,
      IsOrd (fun r : List (Option V) => r.length = specs.length) (refCmp cmpV specs) := by
  intro specs
  induction specs with
  | nil =>
    constructor
    · intro a b _ _
      cases a <;> cases b <;> simp [refCmp, swapOrd]
    · intro a b c _ _ _
      cases a <;> cases b <;> cases c <;> simp [refCmp]
  | cons s ss ih =>
    have hrow : IsOrd (fun r : Option V × List (Option V) => r.2.length = ss.length)
        (fun x y => thenOrd (colCmp cmpV s x.1 y.1) (refCmp cmpV ss x.2 y.2)) := by
      refine isOrd_then (α := Option V × List (Option V))
        (fun x y => colCmp cmpV s x.1 y.1) (fun x y => refCmp cmpV ss x.2 y.2) ?_ ?_ ?_
      · exact ⟨fun a b _ _ => (colCmp_isOrd hc ht s).1 a.1 b.1 trivial trivial,
          fun a b c _ _ _ => (colCmp_isOrd hc ht s).2 a.1 b.1 c.1 trivial trivial trivial⟩
      · intro a b pa pb _
        exact ih.1 a.2 b.2 pa pb
      · intro a b c pa pb pc _ _
        exact ih.2 a.2 b.2 c.2 pa pb pc
    constructor
    · intro a b pa pb
      cases a with
      | nil => simp at pa
      | cons x xs =>
        cases b with
        | nil => simp at pb
        | cons y ys =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at pa pb
          exact hrow.1 (x, xs) (y, ys) pa pb
    · intro a b c pa pb pc
      cases a with
      | nil => simp at pa
      | cons x xs =>
        cases b with
        | nil => simp at pb
        | cons y ys =>
          cases c with
          | nil => simp at pc
          | cons z zs =>
            simp only [List.length_cons, Nat.add_right_cancel_iff] at pa pb pc
            exact hrow.2 (x, xs) (y, ys) (z, zs) pa pb pc

theorem IsOrd.mono {α : Type} {P Q : α → Prop} {f : α → α → Ordering} (hf : IsOrd P f)
    (h : ∀ x, Q x → P x) : IsOrd Q f :=
  ⟨fun a b qa qb => hf.1 a b (h a qa) (h b qb),
   fun a b c qa qb qc => hf.2 a b c (h a qa) (h b qb) (h c qc)⟩

/-- The engine's key compare is a total preorder whatever the encoder writes: it is a
lexicographic product of orders. -/
theorem keyCmp_isOrd (hc : ∀ a b : V, cmpV a b = swapOrd (cmpV b a))
    (ht : ∀ a b c : V, cmpV a b ≠ .gt → cmpV b c ≠ .gt → cmpV a c ≠ .gt)
    (W : Nat) (specs : List Spec) :
    IsOrd (fun r : List (Option V) => r.length = specs.length) (keyCmp cmpV enc W specs) := by
  have hdrop : ∀ (r : List (Option V)) (k : Nat), r.length = specs.length →
      (r.drop k).length = (specs.drop k).length := by
    intro r k hr; simp [List.length_drop, hr]
  have hcut : IsOrd (fun r : List (Option V) => r.length = specs.length)
      (fun a b => cmpNat (cutOf enc W specs a) (cutOf enc W specs b)) :=
    (isOrd_comap cmpNat (cutOf enc W specs) isOrd_cmpNat).mono (fun _ _ => trivial)
  have hinner : IsOrd (fun r : List (Option V) => r.length = specs.length)
      (fun a b => thenOrd (cmpNat (cutOf enc W specs a) (cutOf enc W specs b))
        (refCmp cmpV (specs.drop (cutOf enc W specs a)) (a.drop (cutOf enc W specs a))
          (b.drop (cutOf enc W specs a)))) := by
    refine isOrd_then _ _ hcut ?_ ?_
    · intro a b pa pb he
      have hk := (cmpNat_eq_iff _ _).1 he
      simp only [← hk]
      exact (refCmp_isOrd hc ht _).1 _ _ (hdrop a _ pa) (hdrop b _ pb)
    · intro a b c pa pb pc h1 h2
      have hk1 := (cmpNat_eq_iff _ _).1 h1
      have hk2 := (cmpNat_eq_iff _ _).1 h2
      have e1 : cutOf enc W specs b = cutOf enc W specs a := hk1.symm
      have e2 : cutOf enc W specs c = cutOf enc W specs a := hk2 ▸ hk1.symm
      simp only [e1]
      exact (refCmp_isOrd hc ht _).2 _ _ _ (hdrop a _ pa) (hdrop b _ pb) (hdrop c _ pc)
  have hbytes : IsOrd (fun r : List (Option V) => r.length = specs.length)
      (fun a b => lexCmp (encodeKey enc W specs a) (encodeKey enc W specs b)) :=
    (isOrd_comap lexCmp (encodeKey enc W specs) isOrd_lexCmp).mono (fun _ _ => trivial)
  exact isOrd_then _ _ hbytes (fun a b pa pb _ => hinner.1 a b pa pb)
    (fun a b c pa pb pc _ _ => hinner.2 a b c pa pb pc)

/-- The sort comparator: the key compare, then arrival. -/
def entryOrd (cmpV : V → V → Ordering) (enc : V → List UInt8) (W : Nat) (specs : List Spec)
    (x y : List (Option V) × Nat) : Ordering :=
  thenOrd (keyCmp cmpV enc W specs x.1 y.1) (cmpNat x.2 y.2)

/-- With arrival as the last component the comparator is a strict total order: antisymmetric,
transitive, and equal only for the same arrival. No hypothesis on the encoder. -/
theorem keyCmp_total (hc : ∀ a b : V, cmpV a b = swapOrd (cmpV b a))
    (ht : ∀ a b c : V, cmpV a b ≠ .gt → cmpV b c ≠ .gt → cmpV a c ≠ .gt)
    (W : Nat) (specs : List Spec) :
    IsOrd (fun x : List (Option V) × Nat => x.1.length = specs.length)
      (entryOrd cmpV enc W specs) ∧
    ∀ x y, entryOrd cmpV enc W specs x y = .eq → x.2 = y.2 := by
  constructor
  · have hk := (isOrd_comap (P := fun r : List (Option V) => r.length = specs.length)
      (keyCmp cmpV enc W specs) (fun x : List (Option V) × Nat => x.1)
      (keyCmp_isOrd (enc := enc) hc ht W specs))
    refine isOrd_then _ _ hk ?_ ?_
    · intro a b _ _ _
      exact cmpNat_swap _ _
    · intro a b c _ _ _ _ _
      exact cmpNat_trans _ _ _
  · intro x y he
    unfold entryOrd at he
    revert he
    cases keyCmp cmpV enc W specs x.1 y.1 <;> simp [thenOrd]
    exact (cmpNat_eq_iff _ _).1

end Model

/-! ## Sorting by key and arrival is the stable sort by key -/

section Sorting

variable {α : Type}

/-- Insert `x` before the first element it is `le` to. -/
def ins (le : α → α → Bool) (x : α) : List α → List α
  | [] => [x]
  | y :: ys => if le x y then x :: y :: ys else y :: ins le x ys

/-- Insertion sort. Elements are inserted from the end, so an earlier element lands before
the equal ones already placed: it is stable for `le x y := cmp x y != gt`, which is the
reference's stable sort by key. -/
def isort (le : α → α → Bool) : List α → List α
  | [] => []
  | x :: xs => ins le x (isort le xs)

theorem mem_ins {le : α → α → Bool} {x y : α} {l : List α} (h : y ∈ ins le x l) :
    y = x ∨ y ∈ l := by
  induction l with
  | nil => simpa [ins] using h
  | cons z zs ih =>
    unfold ins at h
    by_cases hz : le x z
    · simp only [hz, ↓reduceIte, List.mem_cons] at h
      rcases h with h | h | h
      · exact Or.inl h
      · exact Or.inr (by simp [h])
      · exact Or.inr (by simp [h])
    · simp only [hz, Bool.false_eq_true, ↓reduceIte, List.mem_cons] at h
      rcases h with h | h
      · exact Or.inr (by simp [h])
      · rcases ih h with h' | h'
        · exact Or.inl h'
        · exact Or.inr (by simp [h'])

theorem mem_isort {le : α → α → Bool} {y : α} {l : List α} (h : y ∈ isort le l) : y ∈ l := by
  induction l with
  | nil => simp [isort] at h
  | cons z zs ih =>
    unfold isort at h
    rcases mem_ins h with h' | h'
    · simp [h']
    · exact List.mem_cons_of_mem _ (ih h')

theorem ins_congr {le le' : α → α → Bool} {x : α} {l : List α}
    (h : ∀ y ∈ l, le x y = le' x y) : ins le x l = ins le' x l := by
  induction l with
  | nil => rfl
  | cons z zs ih =>
    unfold ins
    rw [h z (List.mem_cons_self ..)]
    rw [ih (fun y hy => h y (List.mem_cons_of_mem _ hy))]

/-- Sorting by (key, arrival address) equals the stable sort by key alone, for any list whose
addresses increase in list order. -/
theorem sort_by_key_addr_eq_stable {β : Type} (cmp : β → β → Ordering) :
    ∀ l : List (β × Nat), l.Pairwise (fun x y => x.2 < y.2) →
      isort (fun x y => decide (thenOrd (cmp x.1 y.1) (cmpNat x.2 y.2) ≠ .gt)) l =
        isort (fun x y => decide (cmp x.1 y.1 ≠ .gt)) l := by
  intro l
  induction l with
  | nil => intro _; rfl
  | cons x xs ih =>
    intro hp
    rw [List.pairwise_cons] at hp
    simp only [isort]
    rw [ih hp.2]
    apply ins_congr
    intro y hy
    have hy' := mem_isort hy
    have hlt : cmpNat x.2 y.2 = .lt := by
      have := hp.1 y hy'
      simp [cmpNat, this]
    cases hcmp : cmp x.1 y.1 <;> simp [thenOrd, hlt]

end Sorting

end SagaxProofs.SortKeyOrder
