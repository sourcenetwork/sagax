import Std.Tactic.BVDecide

/-!
# Normalized Sort Key & Prefix Split Order Laws (Phase 2 & Phase 6)

Plain-language formalization of:

1. Bytewise lexicographic total order (`lexCmp`) properties (antisymmetry, transitivity).
2. The composite prefix split law used in `crates/sagax-vm/src/blocking/mod.rs::encode_prefixed_sort_key`:
   comparing full byte keys `(a, b)` gives the exact same `Ordering` as comparing
   their fixed-width prefix `a.take k` vs `b.take k` and breaking ties on `a.drop k` vs `b.drop k`.
3. `NullsFirst` (`0x00` vs `0x80`) and `NullsLast` (`0xFF` vs `0x80`) separation guarantees,
   plus fixed-width descending byte inversion (`255 - b`).
4. The bounded sort key (Phase 2/3 kept rows): per-column segments cut at a width `W`, the key
   ending after the first cut column, ties settled by the reference's per-column compare.
   Under the encoder contract `EncOK` (byte order equals the value order, no encoding is a
   prefix of another) `keyCmp_eq_refCmp` shows the key compare equals the reference compare for
   every `W >= 1`. `SortKeyTotal.lean` continues with `keyCmp_total` (the comparator is a
   strict total order with no hypothesis on the encoder) and `sort_by_key_addr_eq_stable`
   (the (key, address) sort is the stable sort by key). That the standard dialect meets `EncOK` is tested in
   `pbt/tests/sort_key_cut.rs`, not proved.
-/

namespace SagaxProofs.SortKeyOrder

/-- Lexicographic byte comparison on arbitrary byte strings. -/
def lexCmp : List UInt8 → List UInt8 → Ordering
  | [], [] => .eq
  | [], _ :: _ => .lt
  | _ :: _, [] => .gt
  | x :: xs, y :: ys =>
    if x < y then .lt
    else if y < x then .gt
    else lexCmp xs ys

/-- Flip an `Ordering` for descending sort validation. -/
def swapOrd : Ordering → Ordering
  | .lt => .gt
  | .eq => .eq
  | .gt => .lt

/-- Lexicographic chaining of two `Ordering` comparisons. -/
def thenOrd (first second : Ordering) : Ordering :=
  match first with
  | .eq => second
  | o => o

theorem lexCmp_refl (a : List UInt8) : lexCmp a a = .eq := by
  induction a with
  | nil => rfl
  | cons x xs ih =>
    simp [lexCmp, UInt8.lt_irrefl, ih]

theorem lexCmp_eq_iff (a b : List UInt8) : lexCmp a b = .eq ↔ a = b := by
  induction a generalizing b with
  | nil =>
    cases b <;> simp [lexCmp]
  | cons x xs ih =>
    cases b with
    | nil => simp [lexCmp]
    | cons y ys =>
      simp only [lexCmp]
      by_cases hxy : x < y
      · simp only [hxy, ↓reduceIte, reduceCtorEq, false_iff, List.cons.injEq, not_and]
        intro h
        subst h
        exact absurd hxy (UInt8.lt_irrefl _)
      · by_cases hyx : y < x
        · simp only [hxy, hyx, ↓reduceIte, reduceCtorEq, false_iff, List.cons.injEq, not_and]
          intro h
          subst h
          exact absurd hyx (UInt8.lt_irrefl _)
        · have heq : x = y := by
            apply UInt8.eq_of_toBitVec_eq
            have h1 : ¬ (x.toBitVec < y.toBitVec) := hxy
            have h2 : ¬ (y.toBitVec < x.toBitVec) := hyx
            exact BitVec.le_antisymm (BitVec.not_lt.mp h2) (BitVec.not_lt.mp h1)
          subst heq
          simp only [UInt8.lt_irrefl, ↓reduceIte, List.cons.injEq, true_and]
          exact ih ys

/--
Exact Prefix Split Theorem:
Splitting normalized sort keys at any byte offset `k` into `prefix = key.take k`
and `tie_key = key.drop k` produces an `Ordering` identical to full `lexCmp a b`.
-/
theorem lexCmp_split_take_drop (a b : List UInt8) (k : Nat) :
    lexCmp a b = thenOrd (lexCmp (a.take k) (b.take k)) (lexCmp (a.drop k) (b.drop k)) := by
  induction k generalizing a b with
  | zero =>
    simp [lexCmp, thenOrd]
  | succ k ih =>
    cases a with
    | nil =>
      cases b <;> simp [lexCmp, thenOrd]
    | cons x xs =>
      cases b with
      | nil => simp [lexCmp, thenOrd]
      | cons y ys =>
        simp only [List.take_succ_cons, List.drop_succ_cons, lexCmp]
        by_cases hxy : x < y
        · simp [hxy, thenOrd]
        · by_cases hyx : y < x
          · simp [hxy, hyx, thenOrd]
          · simp only [hxy, hyx, ↓reduceIte]
            exact ih xs ys

/-- Bitwise complement flips a byte (`!b = 255 - b`). -/
def flipByte (b : UInt8) : UInt8 := ~~~b

theorem flipByte_lt_iff (x y : UInt8) : flipByte x < flipByte y ↔ y < x := by
  unfold flipByte
  bv_decide

/-- Descending bytewise complement strictly reverses `lexCmp` across equal-length payloads. -/
theorem lexCmp_flip_eq_len (a b : List UInt8) (hlen : a.length = b.length) :
    lexCmp (a.map flipByte) (b.map flipByte) = swapOrd (lexCmp a b) := by
  induction a generalizing b with
  | nil =>
    cases b with
    | nil => rfl
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    cases b with
    | nil => simp at hlen
    | cons y ys =>
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      simp only [List.map_cons, lexCmp, flipByte_lt_iff]
      by_cases hyx : y < x
      · have hnot : ¬ x < y := by
          simp only [UInt8.lt_iff_toNat_lt] at hyx ⊢
          omega
        simp [hyx, hnot, swapOrd]
      · by_cases hxy : x < y
        · simp [hyx, hxy, swapOrd]
        · simp only [hyx, hxy, ↓reduceIte]
          exact ih ys hlen

/-- `NullsFirst` places null marker `0x00` strictly before non-null marker `0x80`. -/
theorem nullsFirst_lt_nonNull (payloadA payloadB : List UInt8) :
    lexCmp ((0x00 : UInt8) :: payloadA) ((0x80 : UInt8) :: payloadB) = .lt := by
  have hlt : (0x00 : UInt8) < (0x80 : UInt8) := by decide
  simp [lexCmp, hlt]

/-- `NullsLast` places non-null marker `0x80` strictly before null marker `0xFF`. -/
theorem nonNull_lt_nullsLast (payloadA payloadB : List UInt8) :
    lexCmp ((0x80 : UInt8) :: payloadA) ((0xFF : UInt8) :: payloadB) = .lt := by
  have hlt : (0x80 : UInt8) < (0xFF : UInt8) := by decide
  simp [lexCmp, hlt]

/-! ## Prefix-free byte strings -/

theorem u8_eq_of_not_lt {x y : UInt8} (h1 : ¬ x < y) (h2 : ¬ y < x) : x = y := by
  bv_decide

theorem u8_lt_trans {x y z : UInt8} (h1 : x < y) (h2 : y < z) : x < z := by
  bv_decide

theorem u8_lt_asymm {x y : UInt8} (h : x < y) : ¬ y < x := by
  bv_decide

/-- A common head is skipped by `lexCmp`. -/
theorem lexCmp_append_cancel (s a b : List UInt8) : lexCmp (s ++ a) (s ++ b) = lexCmp a b := by
  induction s with
  | nil => rfl
  | cons x xs ih => simp [lexCmp, UInt8.lt_irrefl, ih]

/-- If neither string is a prefix of the other, what follows them never matters. -/
theorem lexCmp_append_of_not_prefix (s t a b : List UInt8)
    (h1 : ¬ s <+: t) (h2 : ¬ t <+: s) :
    lexCmp (s ++ a) (t ++ b) = lexCmp s t := by
  induction s generalizing t with
  | nil => exact absurd List.nil_prefix h1
  | cons x xs ih =>
    cases t with
    | nil => exact absurd List.nil_prefix h2
    | cons y ys =>
      by_cases hxy : x < y
      · simp [lexCmp, hxy]
      · by_cases hyx : y < x
        · simp [lexCmp, hxy, hyx]
        · have hxy' : x = y := u8_eq_of_not_lt hxy hyx
          subst hxy'
          have h1' : ¬ xs <+: ys := fun h => h1 (List.cons_prefix_cons.2 ⟨rfl, h⟩)
          have h2' : ¬ ys <+: xs := fun h => h2 (List.cons_prefix_cons.2 ⟨rfl, h⟩)
          simp only [List.cons_append, lexCmp, UInt8.lt_irrefl, ↓reduceIte]
          exact ih ys h1' h2'

/-- Complementing two byte strings, neither a prefix of the other, reverses `lexCmp`. -/
theorem lexCmp_flip_prefixFree (a b : List UInt8) (h1 : ¬ a <+: b) (h2 : ¬ b <+: a) :
    lexCmp (a.map flipByte) (b.map flipByte) = swapOrd (lexCmp a b) := by
  induction a generalizing b with
  | nil => exact absurd List.nil_prefix h1
  | cons x xs ih =>
    cases b with
    | nil => exact absurd List.nil_prefix h2
    | cons y ys =>
      simp only [List.map_cons, lexCmp, flipByte_lt_iff]
      by_cases hyx : y < x
      · have hnot : ¬ x < y := u8_lt_asymm hyx
        simp [hyx, hnot, swapOrd]
      · by_cases hxy : x < y
        · simp [hyx, hxy, swapOrd]
        · have hxy' : x = y := u8_eq_of_not_lt hxy hyx
          subst hxy'
          have h1' : ¬ xs <+: ys := fun h => h1 (List.cons_prefix_cons.2 ⟨rfl, h⟩)
          have h2' : ¬ ys <+: xs := fun h => h2 (List.cons_prefix_cons.2 ⟨rfl, h⟩)
          simp only [hyx, ↓reduceIte]
          exact ih ys h1' h2'

/-- Two segments of a prefix-free family: equal or `lexCmp` of the segments alone decides. -/
theorem lexCmp_append_of_pf (s t a b : List UInt8)
    (h1 : s <+: t → s = t) (h2 : t <+: s → t = s) :
    lexCmp (s ++ a) (t ++ b) = if s = t then lexCmp a b else lexCmp s t := by
  by_cases hst : s = t
  · subst hst
    simp [lexCmp_append_cancel]
  · have n1 : ¬ s <+: t := fun h => hst (h1 h)
    have n2 : ¬ t <+: s := fun h => hst (h2 h).symm
    simp [hst, lexCmp_append_of_not_prefix s t a b n1 n2]

theorem lexCmp_swap (a b : List UInt8) : lexCmp a b = swapOrd (lexCmp b a) := by
  induction a generalizing b with
  | nil => cases b <;> simp [lexCmp, swapOrd]
  | cons x xs ih =>
    cases b with
    | nil => simp [lexCmp, swapOrd]
    | cons y ys =>
      by_cases hxy : x < y
      · simp [lexCmp, hxy, u8_lt_asymm hxy, swapOrd]
      · by_cases hyx : y < x
        · simp [lexCmp, hxy, hyx, swapOrd]
        · simp [lexCmp, hxy, hyx, ih ys]

theorem u8_tri (a b : UInt8) : a < b ∨ a = b ∨ b < a := by
  bv_decide

theorem lexCmp_trans (a b c : List UInt8) :
    lexCmp a b ≠ .gt → lexCmp b c ≠ .gt → lexCmp a c ≠ .gt := by
  induction a generalizing b c with
  | nil => cases c <;> simp [lexCmp]
  | cons x xs ih =>
    cases b with
    | nil => simp [lexCmp]
    | cons y ys =>
      cases c with
      | nil => simp [lexCmp]
      | cons z zs =>
        intro h1 h2
        rcases u8_tri x y with hxy | hxy | hxy
        · rcases u8_tri y z with hyz | hyz | hyz
          · simp [lexCmp, u8_lt_trans hxy hyz]
          · subst hyz
            simp [lexCmp, hxy]
          · simp [lexCmp, hyz, u8_lt_asymm hyz] at h2
        · subst hxy
          rcases u8_tri x z with hyz | hyz | hyz
          · simp [lexCmp, hyz]
          · subst hyz
            simp only [lexCmp, UInt8.lt_irrefl, ↓reduceIte] at h1 h2 ⊢
            exact ih ys zs h1 h2
          · simp [lexCmp, hyz, u8_lt_asymm hyz] at h2
        · simp [lexCmp, hxy, u8_lt_asymm hxy] at h1

/-! ## Cutting a prefix-free encoding -/

/-- A bounded prefix of a prefix-free string: equal prefixes of prefix-free strings are
equal strings or both longer than the bound, and unequal prefixes order as the strings do. -/
theorem cut_cmp (W : Nat) (x y : List UInt8)
    (hxy : x <+: y → x = y) (hyx : y <+: x → y = x) :
    (x.take W ≠ y.take W → lexCmp (x.take W) (y.take W) = lexCmp x y) ∧
    (x.take W = y.take W → x = y ∨ (W < x.length ∧ W < y.length)) := by
  constructor
  · intro hne
    have hsplit := lexCmp_split_take_drop x y W
    have hnz : lexCmp (x.take W) (y.take W) ≠ .eq := fun h => hne ((lexCmp_eq_iff _ _).1 h)
    rw [hsplit]
    revert hnz
    generalize lexCmp (x.take W) (y.take W) = o
    cases o <;> simp [thenOrd]
  · intro heq
    by_cases hx : x.length ≤ W
    · left
      rw [List.take_of_length_le hx] at heq
      exact hxy (heq ▸ List.take_prefix W y)
    · by_cases hy : y.length ≤ W
      · left
        rw [List.take_of_length_le hy] at heq
        exact (hyx (heq.symm ▸ List.take_prefix W x)).symm
      · right
        exact ⟨by omega, by omega⟩

/-- A bounded prefix of `x` that is a prefix of the bounded prefix of `y` is equal to it. -/
theorem take_prefix_eq (W : Nat) (x y : List UInt8) (hxy : x <+: y → x = y)
    (h : x.take W <+: y.take W) : x.take W = y.take W := by
  by_cases hx : x.length ≤ W
  · have e : x.take W = x := List.take_of_length_le hx
    have hxe : x = y := hxy (by rw [e] at h; exact h.trans (List.take_prefix W y))
    subst hxe
    rfl
  · have hl : (x.take W).length = W := by simp; omega
    have hl2 := List.length_take_le W y
    have hl3 := h.length_le
    exact List.IsPrefix.eq_of_length h (by omega)

/-! ## The per-column model -/

/-- Direction and null placement of one key column. -/
structure Spec where
  desc : Bool
  nullsFirst : Bool

/-- Ordering of naturals as `Ordering`. -/
def cmpNat (a b : Nat) : Ordering :=
  if a < b then .lt else if b < a then .gt else .eq

theorem cmpNat_succ (a b : Nat) : cmpNat (a + 1) (b + 1) = cmpNat a b := by
  simp [cmpNat]

theorem cmpNat_self (a : Nat) : cmpNat a a = .eq := by
  simp [cmpNat]

theorem cmpNat_eq_iff (a b : Nat) : cmpNat a b = .eq ↔ a = b := by
  by_cases h : a < b
  · simp [cmpNat, h]; omega
  · by_cases h2 : b < a
    · simp [cmpNat, h, h2]; omega
    · simp [cmpNat, h, h2] <;> omega

theorem cmpNat_swap (a b : Nat) : cmpNat a b = swapOrd (cmpNat b a) := by
  by_cases h : a < b
  · simp [cmpNat, h, Nat.lt_asymm h, swapOrd]
  · by_cases h2 : b < a
    · simp [cmpNat, h, h2, swapOrd]
    · simp [cmpNat, h, h2, swapOrd]

theorem cmpNat_trans (a b c : Nat) : cmpNat a b ≠ .gt → cmpNat b c ≠ .gt → cmpNat a c ≠ .gt := by
  intro h1 h2
  by_cases h3 : c < a
  · by_cases h4 : a < b
    · by_cases h5 : b < c
      · omega
      · by_cases h6 : c < b
        · simp [cmpNat, h6, h5] at h2
        · omega
    · by_cases h5 : b < a
      · simp [cmpNat, h4, h5] at h1
      · by_cases h6 : b < c
        · omega
        · by_cases h7 : c < b
          · simp [cmpNat, h6, h7] at h2
          · omega
  · by_cases h4 : a < c
    · simp [cmpNat, h4]
    · simp [cmpNat, h4, h3]

section Model

variable {V : Type}

/-- The reference per-column compare: NULL placement ignores the direction, a descending
column reverses the value compare. -/
def colCmp (cmpV : V → V → Ordering) (s : Spec) : Option V → Option V → Ordering
  | none, none => .eq
  | none, some _ => if s.nullsFirst then .lt else .gt
  | some _, none => if s.nullsFirst then .gt else .lt
  | some a, some b => if s.desc then swapOrd (cmpV a b) else cmpV a b

/-- The reference row compare: columns in order, the first difference decides. -/
def refCmp (cmpV : V → V → Ordering) : List Spec → List (Option V) → List (Option V) → Ordering
  | s :: ss, a :: as, b :: bs => thenOrd (colCmp cmpV s a b) (refCmp cmpV ss as bs)
  | _, _, _ => .eq

/-- The encoder's contract, which `pbt/tests/sort_key_cut.rs` checks for the standard
dialect: the byte order of the ascending encodings is the value order, and no encoding is a
proper prefix of another. -/
structure EncOK (cmpV : V → V → Ordering) (enc : V → List UInt8) : Prop where
  enc_order : ∀ a b, lexCmp (enc a) (enc b) = cmpV a b
  enc_prefixFree : ∀ a b, enc a <+: enc b → enc a = enc b

/-- Marker byte of a NULL: before every value for `NullsFirst`, after for `NullsLast`. -/
def nullMarker (s : Spec) : UInt8 := if s.nullsFirst then 0x00 else 0xFF

/-- The bounded body of a value: at most `W` encoded bytes, complemented for `Desc`. -/
def body (enc : V → List UInt8) (W : Nat) (s : Spec) (v : V) : List UInt8 :=
  if s.desc then (enc v).take W |>.map flipByte else (enc v).take W

/-- One column's key bytes: the marker, then the bounded body. -/
def segment (enc : V → List UInt8) (W : Nat) (s : Spec) : Option V → List UInt8
  | none => [nullMarker s]
  | some v => 0x80 :: body enc W s v

/-- A segment is cut when the encoded body is longer than `W`. -/
def segCut (enc : V → List UInt8) (W : Nat) : Option V → Bool
  | none => false
  | some v => decide (W < (enc v).length)

/-- The key: segments up to and including the first cut one. -/
def encodeKey (enc : V → List UInt8) (W : Nat) : List Spec → List (Option V) → List UInt8
  | s :: ss, c :: cs =>
    segment enc W s c ++ (if segCut enc W c then [] else encodeKey enc W ss cs)
  | _, _ => []

/-- The column of the first cut segment, or the column count when no segment is cut. -/
def cutOf (enc : V → List UInt8) (W : Nat) : List Spec → List (Option V) → Nat
  | _ :: ss, c :: cs => if segCut enc W c then 0 else cutOf enc W ss cs + 1
  | _, _ => 0

/-- The engine's key compare: key bytes, then the cut column, then the reference compare of
the columns from the cut on. -/
def keyCmp (cmpV : V → V → Ordering) (enc : V → List UInt8) (W : Nat)
    (specs : List Spec) (a b : List (Option V)) : Ordering :=
  thenOrd (lexCmp (encodeKey enc W specs a) (encodeKey enc W specs b))
    (thenOrd (cmpNat (cutOf enc W specs a) (cutOf enc W specs b))
      (refCmp cmpV (specs.drop (cutOf enc W specs a)) (a.drop (cutOf enc W specs a))
        (b.drop (cutOf enc W specs a))))

variable {cmpV : V → V → Ordering} {enc : V → List UInt8}

theorem body_prefix_eq (h : EncOK cmpV enc) (W : Nat) (s : Spec) (x y : V)
    (hp : body enc W s x <+: body enc W s y) : body enc W s x = body enc W s y := by
  unfold body at hp ⊢
  by_cases hd : s.desc
  · simp only [hd, ↓reduceIte] at hp ⊢
    have hp' : (enc x).take W <+: (enc y).take W := by
      have := hp.map flipByte
      simpa [List.map_map, Function.comp_def, flipByte] using this
    rw [take_prefix_eq W _ _ (h.enc_prefixFree x y) hp']
  · simp only [hd] at hp ⊢
    exact take_prefix_eq W _ _ (h.enc_prefixFree x y) hp

theorem segment_prefix_eq (h : EncOK cmpV enc) (W : Nat) (s : Spec) (ca cb : Option V)
    (hp : segment enc W s ca <+: segment enc W s cb) : segment enc W s ca = segment enc W s cb := by
  cases ca with
  | none =>
    cases cb with
    | none => rfl
    | some y =>
      simp only [segment, List.cons_prefix_cons] at hp
      have h1 := hp.1
      unfold nullMarker at h1
      split at h1 <;> simp at h1
  | some x =>
    cases cb with
    | none =>
      simp only [segment, List.cons_prefix_cons] at hp
      have h1 := hp.1
      unfold nullMarker at h1
      split at h1 <;> simp at h1
    | some y =>
      simp only [segment, List.cons_prefix_cons, true_and] at hp ⊢
      rw [body_prefix_eq h W s x y hp]

theorem flipByte_flipByte (b : UInt8) : flipByte (flipByte b) = b := by
  unfold flipByte
  bv_decide

theorem enc_cmp_self (h : EncOK cmpV enc) (x : V) : cmpV x x = .eq := by
  rw [← h.enc_order x x]
  exact lexCmp_refl _

/-- Segments that differ order as the column compare does: a cut never orders two rows
against the full compare. -/
theorem segment_ne_cmp (h : EncOK cmpV enc) (W : Nat) (s : Spec) (ca cb : Option V)
    (hne : segment enc W s ca ≠ segment enc W s cb) :
    lexCmp (segment enc W s ca) (segment enc W s cb) = colCmp cmpV s ca cb := by
  cases ca with
  | none =>
    cases cb with
    | none => exact absurd rfl hne
    | some y =>
      unfold segment colCmp nullMarker
      by_cases hf : s.nullsFirst <;> simp [hf, lexCmp]
  | some x =>
    cases cb with
    | none =>
      unfold segment colCmp nullMarker
      by_cases hf : s.nullsFirst <;> simp [hf, lexCmp]
    | some y =>
      have hbody : body enc W s x ≠ body enc W s y := fun e => hne (by simp [segment, e])
      have hpf := fun (a b : V) => h.enc_prefixFree a b
      have htake : (enc x).take W ≠ (enc y).take W := by
        intro e
        apply hbody
        unfold body
        simp [e]
      have hcut := (cut_cmp W (enc x) (enc y) (hpf x y) (hpf y x)).1 htake
      have hx : ¬ (enc x).take W <+: (enc y).take W := fun hp =>
        htake (take_prefix_eq W _ _ (hpf x y) hp)
      have hy : ¬ (enc y).take W <+: (enc x).take W := fun hp =>
        htake (take_prefix_eq W _ _ (hpf y x) hp).symm
      simp only [segment, lexCmp, UInt8.lt_irrefl, ↓reduceIte, colCmp]
      unfold body
      by_cases hd : s.desc
      · simp only [hd, ↓reduceIte]
        rw [lexCmp_flip_prefixFree _ _ hx hy, hcut, h.enc_order]
      · have hd' : s.desc = false := by simpa using hd
        simp only [hd', Bool.false_eq_true, ↓reduceIte]
        rw [hcut, h.enc_order]

/-- Segments that agree have the same cut flag, and a complete one means equal columns. -/
theorem segment_eq (h : EncOK cmpV enc) (W : Nat) (s : Spec) (ca cb : Option V)
    (heq : segment enc W s ca = segment enc W s cb) :
    segCut enc W ca = segCut enc W cb ∧ (segCut enc W ca = false → colCmp cmpV s ca cb = .eq) := by
  have hpf := fun (a b : V) => h.enc_prefixFree a b
  cases ca with
  | none =>
    cases cb with
    | none => simp [segCut, colCmp]
    | some y =>
      simp only [segment, List.cons.injEq] at heq
      have h1 := heq.1
      unfold nullMarker at h1
      split at h1 <;> simp at h1
  | some x =>
    cases cb with
    | none =>
      simp only [segment, List.cons.injEq] at heq
      have h1 := heq.1
      unfold nullMarker at h1
      split at h1 <;> simp at h1
    | some y =>
      have hbody : body enc W s x = body enc W s y := by
        simpa [segment] using heq
      have htake : (enc x).take W = (enc y).take W := by
        unfold body at hbody
        by_cases hd : s.desc
        · simp only [hd, ↓reduceIte] at hbody
          have := congrArg (List.map flipByte) hbody
          simpa [List.map_map, Function.comp_def, flipByte_flipByte] using this
        · simpa [hd] using hbody
      rcases (cut_cmp W (enc x) (enc y) (hpf x y) (hpf y x)).2 htake with hxy | ⟨h1, h2⟩
      · have hc : cmpV x y = .eq := by
          rw [← h.enc_order, hxy]
          exact lexCmp_refl _
        refine ⟨by simp [segCut, hxy], fun _ => ?_⟩
        simp only [colCmp, hc]
        split <;> simp [swapOrd]
      · simp [segCut, h1, h2]

/-- The engine's key compare equals the reference's per-column compare, for every width
`W >= 1`, from the encoder contract alone. -/
theorem keyCmp_eq_refCmp (h : EncOK cmpV enc) (W : Nat) (_hW : 1 ≤ W) :
    ∀ (specs : List Spec) (a b : List (Option V)),
      a.length = specs.length → b.length = specs.length →
      keyCmp cmpV enc W specs a b = refCmp cmpV specs a b := by
  intro specs
  induction specs with
  | nil =>
    intro a b ha hb
    cases a with
    | nil =>
      cases b with
      | nil => simp [keyCmp, encodeKey, cutOf, refCmp, lexCmp, thenOrd, cmpNat_self]
      | cons _ _ => simp at hb
    | cons _ _ => simp at ha
  | cons s ss ih =>
    intro a b ha hb
    cases a with
    | nil => simp at ha
    | cons ca as =>
      cases b with
      | nil => simp at hb
      | cons cb bs =>
        simp only [List.length_cons, Nat.add_right_cancel_iff] at ha hb
        have pf1 := segment_prefix_eq h W s ca cb
        have pf2 := segment_prefix_eq h W s cb ca
        by_cases hseg : segment enc W s ca = segment enc W s cb
        · obtain ⟨hcut, hcomp⟩ := segment_eq h W s ca cb hseg
          by_cases hc : segCut enc W ca = true
          · have hc' : segCut enc W cb = true := hcut ▸ hc
            simp [keyCmp, encodeKey, cutOf, hc, hc', hseg, lexCmp_refl, cmpNat_self, refCmp,
              thenOrd]
          · have hcf : segCut enc W ca = false := by simpa using hc
            have hcf' : segCut enc W cb = false := hcut ▸ hcf
            have hc0 : colCmp cmpV s ca cb = .eq := hcomp hcf
            have hih := ih as bs ha hb
            unfold keyCmp at hih ⊢
            simp only [encodeKey, cutOf, hcf, hcf', Bool.false_eq_true, ↓reduceIte, hseg,
              lexCmp_append_cancel, cmpNat_succ, List.drop_succ_cons, refCmp, hc0, thenOrd]
            exact hih
        · have hL : lexCmp (encodeKey enc W (s :: ss) (ca :: as))
              (encodeKey enc W (s :: ss) (cb :: bs)) = colCmp cmpV s ca cb := by
            simp only [encodeKey]
            rw [lexCmp_append_of_pf _ _ _ _ pf1 pf2, ite_eq_right_iff.2 (fun e => absurd e hseg),
              segment_ne_cmp h W s ca cb hseg]
          have hne : colCmp cmpV s ca cb ≠ .eq := by
            rw [← hL]
            intro e
            have := (lexCmp_eq_iff _ _).1 (by
              simp only [encodeKey] at e
              rw [lexCmp_append_of_pf _ _ _ _ pf1 pf2, ite_eq_right_iff.2 (fun e => absurd e hseg)] at e
              exact e)
            exact hseg this
          unfold keyCmp
          rw [hL]
          simp only [refCmp]
          revert hne
          generalize colCmp cmpV s ca cb = o
          cases o <;> simp [thenOrd]

/-- A segment is determined by the head of a longer key that starts with it. -/
theorem segment_eq_of_append_prefix (h : EncOK cmpV enc) (W : Nat) (s : Spec) (ca cb : Option V)
    (ra rb : List UInt8)
    (hp : segment enc W s ca ++ ra <+: segment enc W s cb ++ rb) :
    segment enc W s ca = segment enc W s cb := by
  have h1 : segment enc W s ca <+: segment enc W s cb ++ rb :=
    (List.prefix_append _ _).trans hp
  have h2 : segment enc W s cb <+: segment enc W s cb ++ rb := List.prefix_append _ _
  rcases List.prefix_or_prefix_of_prefix h1 h2 with h3 | h3
  · exact segment_prefix_eq h W s ca cb h3
  · exact (segment_prefix_eq h W s cb ca h3).symm

/-- No key is a proper prefix of another key of the same columns. -/
theorem encodeKey_prefix_eq (h : EncOK cmpV enc) (W : Nat) :
    ∀ (specs : List Spec) (a b : List (Option V)),
      a.length = specs.length → b.length = specs.length →
      encodeKey enc W specs a <+: encodeKey enc W specs b →
      encodeKey enc W specs a = encodeKey enc W specs b := by
  intro specs
  induction specs with
  | nil => intro a b _ _ _; simp [encodeKey]
  | cons s ss ih =>
    intro a b ha hb hp
    cases a with
    | nil => simp at ha
    | cons ca as =>
      cases b with
      | nil => simp at hb
      | cons cb bs =>
        simp only [List.length_cons, Nat.add_right_cancel_iff] at ha hb
        simp only [encodeKey] at hp ⊢
        have hseg := segment_eq_of_append_prefix h W s ca cb _ _ hp
        obtain ⟨hcut, _⟩ := segment_eq h W s ca cb hseg
        rw [hseg] at hp ⊢
        rw [hcut] at hp ⊢
        have hp' := (List.prefix_append_right_inj _).1 hp
        by_cases hc : segCut enc W cb = true
        · simp [hc]
        · simp only [hc, Bool.false_eq_true, ↓reduceIte] at hp' ⊢
          rw [ih as bs ha hb hp']

/-- Equal keys have the same cut column. -/
theorem cut_eq_of_key_eq (h : EncOK cmpV enc) (W : Nat) :
    ∀ (specs : List Spec) (a b : List (Option V)),
      a.length = specs.length → b.length = specs.length →
      encodeKey enc W specs a = encodeKey enc W specs b →
      cutOf enc W specs a = cutOf enc W specs b := by
  intro specs
  induction specs with
  | nil => intro a b _ _ _; simp [cutOf]
  | cons s ss ih =>
    intro a b ha hb he
    cases a with
    | nil => simp at ha
    | cons ca as =>
      cases b with
      | nil => simp at hb
      | cons cb bs =>
        simp only [List.length_cons, Nat.add_right_cancel_iff] at ha hb
        simp only [encodeKey] at he
        have hseg := segment_eq_of_append_prefix h W s ca cb _ _ (by rw [he]; exact List.prefix_refl _)
        obtain ⟨hcut, _⟩ := segment_eq h W s ca cb hseg
        rw [hseg, hcut] at he
        have he' := List.append_cancel_left he
        by_cases hc : segCut enc W cb = true
        · simp [cutOf, hc, hcut]
        · simp only [hc, Bool.false_eq_true, ↓reduceIte] at he'
          simp [cutOf, hc, hcut, ih as bs ha hb he']

/-! ## The 16-byte entry prefix -/

/-- The first 16 key bytes, zero padded: what the two 64-bit words of a sort entry hold. -/
def pad16 (k : List UInt8) : List UInt8 :=
  k.take 16 ++ List.replicate (16 - (k.take 16).length) 0

/-- The entry compare: the padded 16-byte prefix, then the key bytes after it. -/
def entryCmp (ka kb : List UInt8) : Ordering :=
  thenOrd (lexCmp (pad16 ka) (pad16 kb)) (lexCmp (ka.drop 16) (kb.drop 16))

/-- For prefix-free keys the entry compare is the key compare. -/
theorem entryCmp_eq_lexCmp (ka kb : List UInt8)
    (h1 : ka <+: kb → ka = kb) (h2 : kb <+: ka → kb = ka) :
    entryCmp ka kb = lexCmp ka kb := by
  rw [lexCmp_split_take_drop ka kb 16]
  unfold entryCmp
  by_cases e : ka.take 16 = kb.take 16
  · have hp : pad16 ka = pad16 kb := by simp [pad16, e]
    rw [hp, lexCmp_refl, e, lexCmp_refl]
  · have hx : ¬ ka.take 16 <+: kb.take 16 := fun hp => e (take_prefix_eq 16 ka kb h1 hp)
    have hy : ¬ kb.take 16 <+: ka.take 16 := fun hp => e (take_prefix_eq 16 kb ka h2 hp).symm
    have hl : lexCmp (pad16 ka) (pad16 kb) = lexCmp (ka.take 16) (kb.take 16) :=
      lexCmp_append_of_not_prefix _ _ _ _ hx hy
    rw [hl]

/-- The entry compare of two rows' keys equals `lexCmp` of the keys. -/
theorem entryCmp_eq_keyCmp (h : EncOK cmpV enc) (W : Nat) (specs : List Spec)
    (a b : List (Option V)) (ha : a.length = specs.length) (hb : b.length = specs.length) :
    entryCmp (encodeKey enc W specs a) (encodeKey enc W specs b) =
      lexCmp (encodeKey enc W specs a) (encodeKey enc W specs b) :=
  entryCmp_eq_lexCmp _ _ (encodeKey_prefix_eq h W specs a b ha hb)
    (encodeKey_prefix_eq h W specs b a hb ha)

end Model

end SagaxProofs.SortKeyOrder
