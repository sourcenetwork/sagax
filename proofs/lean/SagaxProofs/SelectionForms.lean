/-!
# Selection Forms

Formalizes the three forms of `SelectionVector` in `crates/sagax-data/src/bitmap.rs`: the flat
form (rows `0..n`), the index form (ascending row indices) and the bits form (one bit per row of
the chunk, as `set_from_bitmap`, `ensure_indices`, `materialize_into` and `filter_in_place` hold
it). The model is the rows each form denotes; the Rust moves between forms and reads the same rows.

1. `idxToBits n idx` is the bits of `n` rows with the rows of `idx` set; `bitsToIdx bs` lists the
   set rows ascending (`ensure_indices` and `materialize_into`).
2. `idx_bits_same_rows`: for an index list below `n`, row `r` is in `idx` iff bit `r` is set in
   `idxToBits n idx`.
3. `bitsToIdx_idxToBits` and `idxToBits_bitsToIdx`: the round trips, the first for a strictly
   increasing list below `n`, the second for any bits.
4. `and_bits_rows`: the bitwise AND of two bit forms denotes the intersection of their rows (the
   word AND of `bitmap_and`, one word at a time).
5. `all_rows`: the flat form over `n` rows is the bits of `n` ones.

Bits are `List Bool`, one entry per row; a row past the end reads clear, as `word_at` reads zero
past its window.
-/

namespace SagaxProofs.SelectionForms

/-- Row `r` is selected by an index list. -/
def rowsOfIdx (idx : List Nat) (r : Nat) : Prop := r ∈ idx

/-- Row `r` is selected by a bits form; a row past the end is clear. -/
def rowsOfBits (bs : List Bool) (r : Nat) : Prop := bs.getD r false = true

/-- The bits of `n` rows with the rows of `idx` set. -/
def idxToBits (n : Nat) (idx : List Nat) : List Bool :=
  (List.range n).map fun r => decide (r ∈ idx)

/-- The set rows of a bits form, ascending. -/
def bitsToIdx (bs : List Bool) : List Nat :=
  (List.range bs.length).filter fun r => bs.getD r false

/-- The flat form over `n` rows as bits. -/
def allBits (n : Nat) : List Bool := List.replicate n true

/-- Bitwise AND of two bit forms (the shorter one decides the length). -/
def andBits (a b : List Bool) : List Bool := List.zipWith (fun x y => x && y) a b

theorem idxToBits_length (n : Nat) (idx : List Nat) : (idxToBits n idx).length = n := by
  simp [idxToBits]

/-- The bits form of an index list below `n` selects exactly the rows of the list. -/
theorem idx_bits_same_rows (n : Nat) (idx : List Nat) (hlt : ∀ r ∈ idx, r < n) (r : Nat) :
    rowsOfIdx idx r ↔ rowsOfBits (idxToBits n idx) r := by
  unfold rowsOfIdx rowsOfBits idxToBits
  by_cases hr : r < n
  · simp [List.getD_eq_getElem?_getD, hr]
  · have hn : r ∉ idx := fun h => hr (hlt r h)
    simp [List.getD_eq_getElem?_getD, hr, hn]

/-- A member of `bitsToIdx` is a set row below the length. -/
theorem mem_bitsToIdx (bs : List Bool) (r : Nat) :
    r ∈ bitsToIdx bs ↔ r < bs.length ∧ bs.getD r false = true := by
  simp [bitsToIdx, List.mem_filter, List.mem_range]

theorem bitsToIdx_sorted (bs : List Bool) : (bitsToIdx bs).Pairwise (· < ·) := by
  unfold bitsToIdx
  exact List.pairwise_lt_range.filter _

/-- Two strictly increasing lists with the same members are equal. -/
theorem sorted_ext : ∀ (l1 l2 : List Nat), l1.Pairwise (· < ·) → l2.Pairwise (· < ·) →
    (∀ a, a ∈ l1 ↔ a ∈ l2) → l1 = l2
  | [], [], _, _, _ => rfl
  | [], b :: t, _, _, h => by
    have := (h b).2 (by simp)
    simp at this
  | a :: s, [], _, _, h => by
    have := (h a).1 (by simp)
    simp at this
  | a :: s, b :: t, h1, h2, h => by
    rw [List.pairwise_cons] at h1 h2
    have hab : a = b := by
      have ha : a ∈ b :: t := (h a).1 (by simp)
      have hb : b ∈ a :: s := (h b).2 (by simp)
      rw [List.mem_cons] at ha hb
      rcases ha with ha | ha
      · exact ha
      · rcases hb with hb | hb
        · exact hb.symm
        · have h3 := h2.1 a ha
          have h4 := h1.1 b hb
          omega
    subst hab
    have hst : s = t := by
      apply sorted_ext s t h1.2 h2.2
      intro x
      constructor
      · intro hx
        have hx' : x ∈ a :: t := (h x).1 (by simp [hx])
        rw [List.mem_cons] at hx'
        rcases hx' with hx' | hx'
        · have := h1.1 x hx
          omega
        · exact hx'
      · intro hx
        have hx' : x ∈ a :: s := (h x).2 (by simp [hx])
        rw [List.mem_cons] at hx'
        rcases hx' with hx' | hx'
        · have := h2.1 x hx
          omega
        · exact hx'
    rw [hst]

/-- Index form to bits and back is the identity on a strictly increasing list below `n`. -/
theorem bitsToIdx_idxToBits (n : Nat) (idx : List Nat) (hs : idx.Pairwise (· < ·))
    (hlt : ∀ r ∈ idx, r < n) : bitsToIdx (idxToBits n idx) = idx := by
  apply sorted_ext _ _ (bitsToIdx_sorted _) hs
  intro r
  rw [mem_bitsToIdx, idxToBits_length]
  have h := idx_bits_same_rows n idx hlt r
  unfold rowsOfIdx rowsOfBits at h
  constructor
  · intro ⟨_, hb⟩
    exact h.2 hb
  · intro hr
    exact ⟨hlt r hr, h.1 hr⟩

/-- Bits to index form and back is the identity on any bits. -/
theorem idxToBits_bitsToIdx (bs : List Bool) : idxToBits bs.length (bitsToIdx bs) = bs := by
  apply List.ext_getElem?
  intro i
  by_cases hi : i < bs.length
  · have hm := mem_bitsToIdx bs i
    simp only [idxToBits, List.getElem?_map, List.getElem?_range, hi, if_true, Option.map_some]
    rw [List.getElem?_eq_getElem hi]
    congr 1
    by_cases hb : bs[i] = true
    · have : bs.getD i false = true := by
        simp [List.getD_eq_getElem?_getD, hi, hb]
      simp [hm, hi, this, hb]
    · have : ¬ bs.getD i false = true := by
        simp [List.getD_eq_getElem?_getD, hi, hb]
      simp [hm, this, hb]
      intro _
      simpa [List.getElem?_eq_getElem hi] using hb
  · unfold idxToBits
    rw [List.getElem?_eq_none (by simp; omega), List.getElem?_eq_none (by omega)]

/-- The AND of two bit forms selects the rows both select. -/
theorem and_bits_rows_aux : ∀ (a b : List Bool) (r : Nat),
    (List.zipWith (fun x y => x && y) a b).getD r false = true ↔
      (a.getD r false = true ∧ b.getD r false = true)
  | [], _, r => by simp
  | _ :: _, [], r => by simp
  | x :: xs, y :: ys, 0 => by simp
  | x :: xs, y :: ys, r + 1 => by
    simpa using and_bits_rows_aux xs ys r

theorem and_bits_rows (a b : List Bool) (r : Nat) :
    rowsOfBits (andBits a b) r ↔ rowsOfBits a r ∧ rowsOfBits b r :=
  and_bits_rows_aux a b r

/-- The flat form over `n` rows selects the rows below `n`. -/
theorem all_rows (n r : Nat) : rowsOfBits (allBits n) r ↔ r < n := by
  unfold rowsOfBits allBits
  by_cases h : r < n <;> simp [List.getD_eq_getElem?_getD, h]

end SagaxProofs.SelectionForms
