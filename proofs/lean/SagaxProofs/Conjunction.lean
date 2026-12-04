/-!
# Conjunction

Formalizes the filter stage of `crates/sagax-vm/src/interpreter/mod.rs`: a filter of several parts
runs part by part over the rows that survived the parts before it (`selFilter`), while the
reference evaluator takes one row at a time through the parts in written order, stopping at the
first part that is false or NULL (`refFilter`). The model is the rows kept and whether the run
fails; the selection forms (flat, indices, bits) denote the same rows (`SelectionForms.lean`), so
they are not modelled here.

A part is `Row -> Except E (Option Bool)`: an error, or true, false or NULL.

1. `selFilter_ok_iff`: `selFilter` ends with the rows `l` exactly when `refFilter` does, so the
   two fail together and otherwise keep the same rows. The error value may differ when several
   rows fail (part order against row order); that is the interpreter's behaviour and the tests
   compare errors by presence.
2. `reorder_within_fences`: permuting the parts inside a run of parts that cannot fail, with the
   parts around the run fixed, leaves the outcome of `selFilter` unchanged. A part that can fail
   is never moved and no part moves across it, which is the rule the interpreter's reorder keeps.
-/

namespace SagaxProofs.Conjunction

variable {Row E : Type}

/-- A filter part: an error, or true, false or NULL for a row. -/
abbrev Part (Row E : Type) := Row → Except E (Option Bool)

/-- A part keeps a row exactly when it answers true. -/
def holds (p : Part Row E) (r : Row) : Bool :=
  match p r with
  | .ok (some true) => true
  | _ => false

/-- One row through the parts in written order: stop at the first part that is false or NULL, an
error aborts. The result says whether the row is kept. -/
def refRow : List (Part Row E) → Row → Except E Bool
  | [], _ => .ok true
  | p :: ps, r =>
    match p r with
    | .error e => .error e
    | .ok b => if b == some true then refRow ps r else .ok false

/-- The reference: row by row in written order; the first error aborts. -/
def refFilter (ps : List (Part Row E)) : List Row → Except E (List Row)
  | [] => .ok []
  | r :: rs =>
    match refRow ps r with
    | .error e => .error e
    | .ok k =>
      match refFilter ps rs with
      | .error e => .error e
      | .ok rest => .ok (if k then r :: rest else rest)

/-- One part over a list of rows: keeps the rows it answers true for; an error aborts. -/
def partFilter (p : Part Row E) : List Row → Except E (List Row)
  | [] => .ok []
  | r :: rs =>
    match p r with
    | .error e => .error e
    | .ok b =>
      match partFilter p rs with
      | .error e => .error e
      | .ok rest => .ok (if b == some true then r :: rest else rest)

/-- The interpreter: part by part, each over the survivors of the parts before it. -/
def selFilter : List (Part Row E) → List Row → Except E (List Row)
  | [], rows => .ok rows
  | p :: ps, rows =>
    match partFilter p rows with
    | .error e => .error e
    | .ok kept => selFilter ps kept

/-- Whether the row stays after all the parts, for a row whose evaluation does not fail. -/
def keepRow (ps : List (Part Row E)) (r : Row) : Bool :=
  match refRow ps r with
  | .ok true => true
  | _ => false

/-- No row of `rows` makes `f` fail. -/
def AllOk {β : Type} (f : Row → Except E β) (rows : List Row) : Prop :=
  ∀ r ∈ rows, ∃ b, f r = .ok b

theorem holds_of_ok (p : Part Row E) (r : Row) (b : Option Bool) (h : p r = .ok b) :
    holds p r = (b == some true) := by
  unfold holds
  rw [h]
  cases b with
  | none => rfl
  | some v => cases v <;> rfl

theorem partFilter_ok_iff (p : Part Row E) (rows l : List Row) :
    partFilter p rows = .ok l ↔ AllOk p rows ∧ l = rows.filter (holds p) := by
  induction rows generalizing l with
  | nil =>
    constructor
    · intro h
      have hl : l = [] := by
        simp only [partFilter, Except.ok.injEq] at h
        exact h.symm
      subst hl
      exact ⟨fun r hr => absurd hr (by simp), by simp⟩
    · rintro ⟨-, rfl⟩
      simp [partFilter]
  | cons r rs ih =>
    cases hp : p r with
    | error e =>
      constructor
      · intro h
        simp [partFilter, hp] at h
      · rintro ⟨hall, -⟩
        obtain ⟨b, hb⟩ := hall r (by simp)
        rw [hp] at hb
        cases hb
    | ok b =>
      have hh := holds_of_ok p r b hp
      cases hr : partFilter p rs with
      | error e =>
        constructor
        · intro h
          simp [partFilter, hp, hr] at h
        · rintro ⟨hall, hl⟩
          have hrs : AllOk p rs := fun x hx => hall x (List.mem_cons_of_mem r hx)
          have := (ih (rs.filter (holds p))).2 ⟨hrs, rfl⟩
          rw [hr] at this
          cases this
      | ok rest =>
        have hrest := (ih rest).1 hr
        constructor
        · intro h
          simp only [partFilter, hp, hr, Except.ok.injEq] at h
          subst h
          refine ⟨?_, ?_⟩
          · intro x hx
            rcases List.mem_cons.1 hx with rfl | hx
            · exact ⟨b, hp⟩
            · exact hrest.1 x hx
          · simp only [List.filter_cons, hh]
            cases hb : (b == some true) <;> simp [hrest.2]
        · rintro ⟨hall, hl⟩
          simp only [partFilter, hp, hr, Except.ok.injEq]
          rw [hl]
          simp only [List.filter_cons, hh]
          cases hb : (b == some true) <;> simp [hrest.2]

theorem refRow_cons_ok (p : Part Row E) (ps : List (Part Row E)) (r : Row) (b : Option Bool)
    (h : p r = .ok b) :
    refRow (p :: ps) r = if b == some true then refRow ps r else .ok false := by
  simp [refRow, h]

theorem refRow_cons_error (p : Part Row E) (ps : List (Part Row E)) (r : Row) (e : E)
    (h : p r = .error e) : refRow (p :: ps) r = .error e := by
  simp [refRow, h]

theorem refFilter_ok_iff (ps : List (Part Row E)) (rows l : List Row) :
    refFilter ps rows = .ok l ↔ AllOk (refRow ps) rows ∧ l = rows.filter (keepRow ps) := by
  induction rows generalizing l with
  | nil =>
    constructor
    · intro h
      have hl : l = [] := by
        simp only [refFilter, Except.ok.injEq] at h
        exact h.symm
      subst hl
      exact ⟨fun r hr => absurd hr (by simp), by simp⟩
    · rintro ⟨-, rfl⟩
      simp [refFilter]
  | cons r rs ih =>
    cases hk : refRow ps r with
    | error e =>
      constructor
      · intro h
        simp [refFilter, hk] at h
      · rintro ⟨hall, -⟩
        obtain ⟨b, hb⟩ := hall r (by simp)
        rw [hk] at hb
        cases hb
    | ok k =>
      have hkeep : keepRow ps r = k := by
        unfold keepRow
        rw [hk]
        cases k <;> rfl
      cases hr : refFilter ps rs with
      | error e =>
        constructor
        · intro h
          simp [refFilter, hk, hr] at h
        · rintro ⟨hall, -⟩
          have hrs : AllOk (refRow ps) rs := fun x hx => hall x (List.mem_cons_of_mem r hx)
          have := (ih (rs.filter (keepRow ps))).2 ⟨hrs, rfl⟩
          rw [hr] at this
          cases this
      | ok rest =>
        have hrest := (ih rest).1 hr
        constructor
        · intro h
          simp only [refFilter, hk, hr, Except.ok.injEq] at h
          subst h
          refine ⟨?_, ?_⟩
          · intro x hx
            rcases List.mem_cons.1 hx with rfl | hx
            · exact ⟨k, hk⟩
            · exact hrest.1 x hx
          · simp only [List.filter_cons, hkeep]
            cases k <;> simp [hrest.2]
        · rintro ⟨hall, hl⟩
          simp only [refFilter, hk, hr, Except.ok.injEq]
          rw [hl]
          simp only [List.filter_cons, hkeep]
          cases k <;> simp [hrest.2]

/-- `selFilter` ends with `l` exactly when no row fails and `l` is the rows the parts keep. -/
theorem selFilter_ok_iff' (ps : List (Part Row E)) (rows l : List Row) :
    selFilter ps rows = .ok l ↔ AllOk (refRow ps) rows ∧ l = rows.filter (keepRow ps) := by
  induction ps generalizing rows l with
  | nil =>
    simp only [selFilter, Except.ok.injEq]
    constructor
    · rintro rfl
      refine ⟨fun r _ => ⟨true, rfl⟩, ?_⟩
      exact (List.filter_eq_self.2 fun r _ => rfl).symm
    · rintro ⟨-, hl⟩
      rw [hl]
      exact (List.filter_eq_self.2 fun r _ => rfl).symm
  | cons p ps ih =>
    cases hpf : partFilter p rows with
    | error e =>
      constructor
      · intro h
        simp [selFilter, hpf] at h
      · rintro ⟨hall, -⟩
        have hp : AllOk p rows := by
          intro r hr
          obtain ⟨k, hk⟩ := hall r hr
          cases hpr : p r with
          | error e' =>
            rw [refRow_cons_error p ps r e' hpr] at hk
            cases hk
          | ok b => exact ⟨b, rfl⟩
        have := (partFilter_ok_iff p rows (rows.filter (holds p))).2 ⟨hp, rfl⟩
        rw [hpf] at this
        cases this
    | ok kept =>
      have hk := (partFilter_ok_iff p rows kept).1 hpf
      obtain ⟨hallp, hkept⟩ := hk
      subst hkept
      simp only [selFilter, hpf]
      rw [ih]
      constructor
      · rintro ⟨hall, hl⟩
        refine ⟨?_, ?_⟩
        · intro r hr
          obtain ⟨b, hb⟩ := hallp r hr
          rw [refRow_cons_ok p ps r b hb]
          cases hbt : (b == some true)
          · exact ⟨false, by simp⟩
          · have hh : holds p r = true := by rw [holds_of_ok p r b hb, hbt]
            have := hall r (List.mem_filter.2 ⟨hr, hh⟩)
            simpa using this
        · rw [hl, List.filter_filter]
          apply List.filter_congr
          intro r hr
          obtain ⟨b, hb⟩ := hallp r hr
          have hh := holds_of_ok p r b hb
          unfold keepRow
          rw [refRow_cons_ok p ps r b hb, hh]
          cases hbt : (b == some true) <;> simp [keepRow]
      · rintro ⟨hall, hl⟩
        refine ⟨?_, ?_⟩
        · intro r hr
          obtain ⟨hr, hh⟩ := List.mem_filter.1 hr
          obtain ⟨b, hb⟩ := hallp r hr
          have hbt : (b == some true) = true := by rw [← holds_of_ok p r b hb]; exact hh
          obtain ⟨k, hk⟩ := hall r hr
          rw [refRow_cons_ok p ps r b hb, hbt] at hk
          exact ⟨k, by simpa using hk⟩
        · rw [hl, List.filter_filter]
          apply List.filter_congr
          intro r hr
          obtain ⟨b, hb⟩ := hallp r hr
          have hh := holds_of_ok p r b hb
          unfold keepRow
          rw [refRow_cons_ok p ps r b hb, hh]
          cases hbt : (b == some true) <;> simp [keepRow]

/-- `selFilter` ends with the rows `l` exactly when `refFilter` does: the two fail together and
otherwise keep the same rows. -/
theorem selFilter_ok_iff (ps : List (Part Row E)) (rows l : List Row) :
    selFilter ps rows = .ok l ↔ refFilter ps rows = .ok l := by
  rw [selFilter_ok_iff', refFilter_ok_iff]

/-- The two fail together. -/
theorem selFilter_fails_iff (ps : List (Part Row E)) (rows : List Row) :
    (∃ e, selFilter ps rows = .error e) ↔ (∃ e, refFilter ps rows = .error e) := by
  have key : ∀ x : Except E (List Row), (∃ e, x = .error e) ↔ ¬ ∃ l, x = .ok l := by
    intro x
    cases x with
    | error e => simp
    | ok l => simp
  rw [key, key]
  exact not_congr (exists_congr fun l => selFilter_ok_iff ps rows l)

/-- A part that never fails. -/
def NonFallible (p : Part Row E) : Prop := ∀ r, ∃ b, p r = .ok b

theorem refRow_append (a b : List (Part Row E)) (r : Row) :
    refRow (a ++ b) r =
      match refRow a r with
      | .error e => .error e
      | .ok true => refRow b r
      | .ok false => .ok false := by
  induction a with
  | nil => simp [refRow]
  | cons p a ih =>
    cases hp : p r with
    | error e => simp [refRow, hp]
    | ok v =>
      simp only [List.cons_append, refRow, hp]
      cases hv : (v == some true)
      · simp
      · simpa using ih

theorem refRow_nonfallible (mid : List (Part Row E)) (h : ∀ p ∈ mid, NonFallible p) (r : Row) :
    refRow mid r = .ok (mid.all fun p => holds p r) := by
  induction mid with
  | nil => simp [refRow]
  | cons p mid ih =>
    obtain ⟨b, hb⟩ := h p (by simp) r
    have hh := holds_of_ok p r b hb
    have ih' := ih (fun q hq => h q (List.mem_cons_of_mem p hq))
    rw [refRow_cons_ok p mid r b hb, List.all_cons, hh]
    cases hbt : (b == some true) <;> simp [ih']

/-- Parts whose rows are compared agree when every row gets the same outcome. -/
theorem selFilter_congr_refRow (ps qs : List (Part Row E)) (rows l : List Row)
    (h : ∀ r, refRow ps r = refRow qs r) :
    selFilter ps rows = .ok l ↔ selFilter qs rows = .ok l := by
  rw [selFilter_ok_iff', selFilter_ok_iff']
  have hk : ∀ r, keepRow ps r = keepRow qs r := fun r => by unfold keepRow; rw [h r]
  constructor
  · rintro ⟨hall, hl⟩
    exact ⟨fun r hr => by simpa [h r] using hall r hr, by rw [hl]; exact List.filter_congr fun r _ => hk r⟩
  · rintro ⟨hall, hl⟩
    exact ⟨fun r hr => by simpa [← h r] using hall r hr, by rw [hl]; exact List.filter_congr fun r _ => (hk r).symm⟩

/-- Permuting the parts inside a run of parts that cannot fail, the parts around it fixed,
leaves the outcome of `selFilter` unchanged. -/
theorem reorder_within_fences (pre mid mid' post : List (Part Row E))
    (hmid : ∀ p ∈ mid, NonFallible p) (hperm : mid.Perm mid') (rows l : List Row) :
    selFilter (pre ++ mid ++ post) rows = .ok l ↔ selFilter (pre ++ mid' ++ post) rows = .ok l := by
  have hmid' : ∀ p ∈ mid', NonFallible p := fun p hp => hmid p (hperm.symm.mem_iff.1 hp)
  apply selFilter_congr_refRow
  intro r
  rw [List.append_assoc, List.append_assoc, refRow_append, refRow_append pre,
    refRow_append mid, refRow_append mid', refRow_nonfallible mid hmid r,
    refRow_nonfallible mid' hmid' r]
  have hall : (mid.all fun p => holds p r) = (mid'.all fun p => holds p r) :=
    hperm.all_eq
  rw [hall]

end SagaxProofs.Conjunction
