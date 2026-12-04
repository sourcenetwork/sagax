import SagaxProofs.ValidityWindow
import SagaxProofs.SelectionForms

/-!
# Selection-Aware Primitives

Formalizes the block body of the compare and arithmetic primitives in
`crates/sagax-simd/src/prim.rs` against the reference, which maps the element function over the
selected rows.

A selection is the predicate `sel : Nat → Bool` of the rows it selects, whatever its form (flat,
indices or bits: `SelectionForms`). A block body computes every lane densely, then masks the
result with the selection word AND both validity words; the reference visits the selected rows
and skips a row with a NULL operand.

1. `cmp_block_eq_map`: the rows a block compare keeps are exactly the selected rows with both
   operands valid and the compare true, for any total compare on any element type;
   `cmpRef_idx` states the same for the index form.
2. `arith_block_eq_map`: over `Int` restricted to the `i64` range with checked Add, Sub, Mul,
   Div, Rem and Neg as the reference defines them: the block body errs exactly when a selected
   row with valid operands fails, reports the first such row in row order (the least row of an
   ascending list) with that row's kind, and otherwise every active row holds the checked value
   and every other row holds zero. The wrapping form of Add, Sub and Mul in Rust computes the
   same value on every row that does not fail, and the value of a failing row is never read, so
   the model computes the exact `Int`.
3. `safeDiv_total`: the forced divisor is never zero and equals the divisor on every active row
   that does not fail.
4. `mask_bit_eq`: the mask word of a block is the AND of the selection word and the two validity
   words read at any bit offset (spec 1's `wordAt_bits`), bit by bit.
-/

namespace SagaxProofs.Primitives

open SagaxProofs.SelectionForms

/-! ## Compare -/

/-- Block compare: lane `r` is the dense compare, ANDed with the mask of selection and both
validities. -/
def cmpBlock {α : Type} (n : Nat) (sel va vb : Nat → Bool) (a b : Nat → α)
    (cmp : α → α → Bool) : List Bool :=
  (List.range n).map fun r => cmp (a r) (b r) && (sel r && va r && vb r)

/-- The reference: the rows that are selected, valid on both sides and pass the compare. -/
def cmpRef {α : Type} (n : Nat) (sel va vb : Nat → Bool) (a b : Nat → α)
    (cmp : α → α → Bool) : List Nat :=
  (List.range n).filter fun r => (sel r && va r && vb r) && cmp (a r) (b r)

/-- The rows a block compare keeps are the reference's rows, for every selection. -/
theorem cmp_block_eq_map {α : Type} (n : Nat) (sel va vb : Nat → Bool) (a b : Nat → α)
    (cmp : α → α → Bool) :
    bitsToIdx (cmpBlock n sel va vb a b cmp) = cmpRef n sel va vb a b cmp := by
  unfold cmpBlock cmpRef bitsToIdx
  simp only [List.length_map, List.length_range]
  apply List.filter_congr
  intro r hr
  rw [List.mem_range] at hr
  simp [List.getD_eq_getElem?_getD, hr, Bool.and_comm]

/-- The selection of an index list. -/
def selOfIdx (idx : List Nat) : Nat → Bool := fun r => decide (r ∈ idx)

/-- Over the index form the reference is the compare mapped over the listed rows. -/
theorem cmpRef_idx {α : Type} (n : Nat) (idx : List Nat) (hs : idx.Pairwise (· < ·))
    (hlt : ∀ r ∈ idx, r < n) (va vb : Nat → Bool) (a b : Nat → α) (cmp : α → α → Bool) :
    cmpRef n (selOfIdx idx) va vb a b cmp
      = idx.filter fun r => (va r && vb r) && cmp (a r) (b r) := by
  apply sorted_ext
  · unfold cmpRef
    exact List.pairwise_lt_range.filter _
  · exact hs.filter _
  · intro r
    unfold cmpRef
    simp only [List.mem_filter, List.mem_range, selOfIdx, Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨_, ⟨⟨hm, h1⟩, h2⟩, h3⟩
      exact ⟨hm, ⟨h1, h2⟩, h3⟩
    · rintro ⟨hm, ⟨h1, h2⟩, h3⟩
      exact ⟨hlt r hm, ⟨⟨hm, h1⟩, h2⟩, h3⟩

/-! ## Arithmetic -/

/-- Smallest `i64`. -/
def minI : Int := -9223372036854775808

/-- Largest `i64`. -/
def maxI : Int := 9223372036854775807

/-- `x` fits in an `i64`. -/
def inRange (x : Int) : Bool := decide (minI ≤ x ∧ x ≤ maxI)

/-- The arithmetic operators. -/
inductive Op
  | add | sub | mul | div | rem | neg
  deriving DecidableEq

/-- Why a row fails. -/
inductive Err
  | divZero | remZero | overflow (op : Op)
  deriving DecidableEq

/-- The reference's checked operation on `i64` values held as `Int`. -/
def checked : Op → Int → Int → Except Err Int
  | .add, a, b => if inRange (a + b) then .ok (a + b) else .error (.overflow .add)
  | .sub, a, b => if inRange (a - b) then .ok (a - b) else .error (.overflow .sub)
  | .mul, a, b => if inRange (a * b) then .ok (a * b) else .error (.overflow .mul)
  | .div, a, b =>
    if b = 0 then .error .divZero
    else if a = minI ∧ b = -1 then .error (.overflow .div)
    else .ok (Int.tdiv a b)
  | .rem, a, b =>
    if b = 0 then .error .remZero
    else if a = minI ∧ b = -1 then .error (.overflow .rem)
    else .ok (Int.tmod a b)
  | .neg, a, _ => if a = minI then .error (.overflow .neg) else .ok (-a)

/-- The divisor a block lane uses: 1 on a lane that is inactive, divides by zero or is
`MIN / -1`, so no lane traps. -/
def safeDiv (a b : Int) (act : Bool) : Int :=
  if act = false ∨ b = 0 ∨ (a = minI ∧ b = -1) then 1 else b

/-- The dense value of one lane. -/
def denseVal : Op → Int → Int → Bool → Int
  | .add, a, b, _ => a + b
  | .sub, a, b, _ => a - b
  | .mul, a, b, _ => a * b
  | .div, a, b, act => Int.tdiv a (safeDiv a b act)
  | .rem, a, b, act => Int.tmod a (safeDiv a b act)
  | .neg, a, _, _ => -a

/-- Whether a lane fails (before masking). -/
def failFlag : Op → Int → Int → Bool
  | .add, a, b => !inRange (a + b)
  | .sub, a, b => !inRange (a - b)
  | .mul, a, b => !inRange (a * b)
  | .div, a, b => decide (b = 0 ∨ (a = minI ∧ b = -1))
  | .rem, a, b => decide (b = 0 ∨ (a = minI ∧ b = -1))
  | .neg, a, _ => decide (a = minI)

/-- The kind of a failing lane. -/
def failKind : Op → Int → Int → Err
  | .add, _, _ => .overflow .add
  | .sub, _, _ => .overflow .sub
  | .mul, _, _ => .overflow .mul
  | .div, _, b => if b = 0 then .divZero else .overflow .div
  | .rem, _, b => if b = 0 then .remZero else .overflow .rem
  | .neg, _, _ => .overflow .neg

/-- The forced divisor is never zero, and it is the divisor itself on every active lane that
does not fail. -/
theorem safeDiv_total (a b : Int) (act : Bool) :
    safeDiv a b act ≠ 0 ∧
      (act = true → failFlag .div a b = false → safeDiv a b act = b) := by
  unfold safeDiv failFlag
  by_cases h : act = false ∨ b = 0 ∨ (a = minI ∧ b = -1)
  · simp only [h, if_true]
    refine ⟨by decide, ?_⟩
    intro hact hf
    rcases h with h | h | h
    · rw [h] at hact; exact absurd hact (by decide)
    · simp [h] at hf
    · simp [h.1, h.2] at hf
  · simp only [h, if_false]
    refine ⟨?_, fun _ _ => trivial⟩
    intro hb
    exact h (Or.inr (Or.inl hb))

/-- The reference on one lane is the dense value or the failure. -/
theorem checked_eq (op : Op) (a b : Int) :
    checked op a b =
      if failFlag op a b then .error (failKind op a b) else .ok (denseVal op a b true) := by
  cases op <;> simp only [checked, failFlag, failKind, denseVal, safeDiv]
  · by_cases h : inRange (a + b) <;> simp [h]
  · by_cases h : inRange (a - b) <;> simp [h]
  · by_cases h : inRange (a * b) <;> simp [h]
  · by_cases hb : b = 0
    · simp [hb]
    · by_cases h2 : a = minI ∧ b = -1
      · simp [hb, h2]
      · simp [hb, h2]
  · by_cases hb : b = 0
    · simp [hb]
    · by_cases h2 : a = minI ∧ b = -1
      · simp [hb, h2]
      · simp [hb, h2]
  · by_cases h : a = minI <;> simp [h]

/-- The reference over a list of rows: in order, an active row either fails (the first failure
ends the call) or gives its checked value; any other row gives zero. -/
def refArith (op : Op) (a b : Nat → Int) (act : Nat → Bool) :
    List Nat → Except (Nat × Err) (List Int)
  | [] => .ok []
  | r :: rs =>
    if act r then
      match checked op (a r) (b r) with
      | .error k => .error (r, k)
      | .ok v => (refArith op a b act rs).map (v :: ·)
    else (refArith op a b act rs).map (0 :: ·)

/-- The block body over the same rows: every lane dense, then the failure mask ANDed with the
active mask; the first masked failure is the error, otherwise every lane is selected by its
mask. -/
def blockArith (op : Op) (a b : Nat → Int) (act : Nat → Bool) (rs : List Nat) :
    Except (Nat × Err) (List Int) :=
  match rs.find? (fun r => act r && failFlag op (a r) (b r)) with
  | some r => .error (r, failKind op (a r) (b r))
  | none => .ok (rs.map fun r => if act r then denseVal op (a r) (b r) (act r) else 0)

theorem block_cons_fail (op : Op) (a b : Nat → Int) (act : Nat → Bool) (r : Nat) (rs : List Nat)
    (hact : act r = true) (hf : failFlag op (a r) (b r) = true) :
    blockArith op a b act (r :: rs) = .error (r, failKind op (a r) (b r)) := by
  simp [blockArith, List.find?_cons, hact, hf]

theorem block_cons_inactive (op : Op) (a b : Nat → Int) (act : Nat → Bool) (r : Nat)
    (rs : List Nat) (hact : act r = false) :
    blockArith op a b act (r :: rs) = (blockArith op a b act rs).map (0 :: ·) := by
  unfold blockArith
  simp only [List.find?_cons, hact, Bool.false_and]
  cases h : rs.find? (fun r => act r && failFlag op (a r) (b r)) <;> simp [hact] <;> rfl

theorem block_cons_ok (op : Op) (a b : Nat → Int) (act : Nat → Bool) (r : Nat) (rs : List Nat)
    (hact : act r = true) (hf : failFlag op (a r) (b r) = false) :
    blockArith op a b act (r :: rs)
      = (blockArith op a b act rs).map (denseVal op (a r) (b r) true :: ·) := by
  unfold blockArith
  simp only [List.find?_cons, hf, Bool.and_false]
  cases h : rs.find? (fun r => act r && failFlag op (a r) (b r)) <;> simp [hact] <;> rfl

/-- The block body equals the reference over any row list; over `List.range n` the first
failure is the least row. -/
theorem arith_block_eq_map (op : Op) (a b : Nat → Int) (act : Nat → Bool) :
    ∀ rs : List Nat, blockArith op a b act rs = refArith op a b act rs := by
  intro rs
  induction rs with
  | nil => simp [blockArith, refArith]
  | cons r rs ih =>
    by_cases hact : act r = true
    · by_cases hf : failFlag op (a r) (b r) = true
      · rw [block_cons_fail op a b act r rs hact hf]
        simp [refArith, hact, checked_eq, hf]
      · have hf' : failFlag op (a r) (b r) = false := by simpa using hf
        have hc : checked op (a r) (b r) = .ok (denseVal op (a r) (b r) true) := by
          rw [checked_eq]; simp [hf']
        rw [block_cons_ok op a b act r rs hact hf', ih]
        simp [refArith, hact, hc]
    · have hact' : act r = false := by simpa using hact
      rw [block_cons_inactive op a b act r rs hact', ih]
      simp [refArith, hact']

/-- The block body errs exactly when some active row fails. -/
theorem block_ok_iff_no_failure (op : Op) (a b : Nat → Int) (act : Nat → Bool)
    (rs : List Nat) :
    (∃ vs, blockArith op a b act rs = .ok vs) ↔
      ∀ r ∈ rs, ¬ (act r = true ∧ failFlag op (a r) (b r) = true) := by
  unfold blockArith
  constructor
  · intro ⟨vs, h⟩ r hr
    cases hf : rs.find? (fun r => act r && failFlag op (a r) (b r)) with
    | some r' => rw [hf] at h; simp at h
    | none =>
      have := List.find?_eq_none.1 hf r hr
      simpa using this
  · intro h
    have : rs.find? (fun r => act r && failFlag op (a r) (b r)) = none := by
      apply List.find?_eq_none.2
      intro r hr
      simpa using h r hr
    exact ⟨_, by rw [this]⟩

/-! ## Masks at any bit offset -/

/-- The mask word of a block: selection word AND both validity words. -/
def maskWord (selw va vb : Nat) : Nat := selw &&& va &&& vb

/-- Bit `j` of the mask is the AND of the three bits. -/
theorem maskWord_testBit (selw va vb j : Nat) :
    (maskWord selw va vb).testBit j = (selw.testBit j && va.testBit j && vb.testBit j) := by
  simp [maskWord, Nat.testBit_and, Bool.and_assoc]

/-- With validity read through `wordAt` at any bit offset, bit `j` of the mask is the selection
bit and the two validity bits of row `64 * w + j` of each window. -/
theorem mask_bit_eq (selw : Nat) (ba bb : List UInt8) (offa offb w j : Nat) (hj : j < 64) :
    (maskWord selw (ValidityWindow.wordAt ba offa w) (ValidityWindow.wordAt bb offb w)).testBit j
      = (selw.testBit j && ValidityWindow.bitAt ba (offa + 64 * w + j)
          && ValidityWindow.bitAt bb (offb + 64 * w + j)) := by
  rw [maskWord_testBit, ValidityWindow.wordAt_bits ba offa w j hj,
    ValidityWindow.wordAt_bits bb offb w j hj]

end SagaxProofs.Primitives
