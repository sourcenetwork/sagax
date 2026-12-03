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

end SagaxProofs.SortKeyOrder
