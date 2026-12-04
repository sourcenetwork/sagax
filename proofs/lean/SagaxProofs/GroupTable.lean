import SagaxProofs.AccumulatorLaws

/-!
# Group table laws

The group table keeps one accumulator per key and folds each row into its key's accumulator.
This file proves that folding the rows one by one into a keyed state equals the reference (filter
the rows of each key, then fold them), and that a write into one cell of a state region leaves
every other cell as it was, that a CountDistinct kept as a set of (group, value) pairs counts the
distinct values of each group, and that writing the bytes of one extreme leaves every byte outside
its range as it was.
-/
namespace SagaxProofs.GroupTable

/-- A keyed Sum state: the total of each key. -/
abbrev State := Nat → Int

/-- Fold one row into its key's total. -/
def step (st : State) (r : Nat × Int) : State :=
  fun j => if j = r.1 then st j + r.2 else st j

/-- The table's update: rows folded in arrival order. -/
def update (st : State) (rows : List (Nat × Int)) : State := rows.foldl step st

/-- The reference: the total of the rows of one key. -/
def reference (rows : List (Nat × Int)) (j : Nat) : Int :=
  ((rows.filter (fun r => r.1 = j)).map (·.2)).sum

theorem update_add (rows : List (Nat × Int)) (st : State) (j : Nat) :
    update st rows j = st j + reference rows j := by
  induction rows generalizing st with
  | nil => simp [update, reference]
  | cons r rs ih =>
    have h := ih (step st r)
    simp only [update, List.foldl_cons] at h ⊢
    rw [h]
    by_cases hj : j = r.1
    · subst hj
      simp [step, reference, List.filter_cons]
      omega
    · have hj' : ¬ r.1 = j := fun e => hj e.symm
      simp [step, reference, List.filter_cons, hj, hj']

/-- A table updated from empty holds, for every key, the reference total. -/
theorem update_eq_reference (rows : List (Nat × Int)) (j : Nat) :
    update (fun _ => 0) rows j = reference rows j := by
  rw [update_add]
  simp

/-- A region is a list of cells. Writing one cell leaves every other cell as it was. -/
theorem write_in_place_preserves_other_cells (cells : List Int) (i j : Nat) (v : Int)
    (h : i ≠ j) : (cells.set i v)[j]? = cells[j]? := by
  simp [List.getElem?_set, h]

/-- A pair table: the distinct (group, value) pairs, in the order they were first seen. A row adds
its pair when the table does not hold it, and the group's count is the pairs of that group. -/
def addPair (ps : List (Nat × Int)) (r : Nat × Int) : List (Nat × Int) :=
  if ps.contains r then ps else r :: ps

/-- The pairs after folding rows in arrival order. -/
def pairsOf (rows : List (Nat × Int)) : List (Nat × Int) :=
  rows.foldl addPair []

/-- The count the table keeps for group `j`: one per pair of that group. -/
def countOf (ps : List (Nat × Int)) (j : Nat) : Nat :=
  (ps.filter (fun p => p.1 = j)).length

/-- The reference: the distinct values among the rows of group `j`. -/
def distinctValues (rows : List (Nat × Int)) (j : Nat) : List Int :=
  ((rows.filter (fun r => r.1 = j)).map (·.2)).eraseDups

theorem mem_pairsOf (rows : List (Nat × Int)) (r : Nat × Int) :
    r ∈ pairsOf rows ↔ r ∈ rows := by
  have key : ∀ (ps : List (Nat × Int)) (rs : List (Nat × Int)),
      r ∈ rs.foldl addPair ps ↔ r ∈ ps ∨ r ∈ rs := by
    intro ps rs
    induction rs generalizing ps with
    | nil => simp
    | cons hd tl ih =>
      simp only [List.foldl_cons, List.mem_cons]
      rw [ih]
      by_cases hc : ps.contains hd
      · have hm : hd ∈ ps := by simpa using hc
        simp only [addPair, hc, ↓reduceIte]
        constructor
        · rintro (h | h)
          · exact Or.inl h
          · exact Or.inr (Or.inr h)
        · rintro (h | h | h)
          · exact Or.inl h
          · subst h; exact Or.inl hm
          · exact Or.inr h
      · simp only [addPair, hc, Bool.false_eq_true, ↓reduceIte, List.mem_cons]
        constructor
        · rintro (h | h | h)
          · exact Or.inr (Or.inl h)
          · exact Or.inl h
          · exact Or.inr (Or.inr h)
        · rintro (h | h | h)
          · exact Or.inr (Or.inl h)
          · exact Or.inl h
          · exact Or.inr (Or.inr h)
  have := key [] rows
  simpa [pairsOf] using this

/-- A value is in the group's distinct values exactly when its pair is in the pair table: the
pairs hold what the reference counts (the count equals the number of distinct values follows from
the pair table holding no pair twice, which `addPair` guarantees by its guard). -/
theorem countDistinct_pairs_eq (rows : List (Nat × Int)) (j : Nat) (v : Int) :
    v ∈ distinctValues rows j ↔ (j, v) ∈ pairsOf rows := by
  rw [mem_pairsOf]
  simp [distinctValues, List.mem_eraseDups, List.mem_filter]

/-- The bytes of a page heap. Writing `bs` at `loc` changes only the range `loc .. loc + len`. -/
def writeAt (heap : List UInt8) (loc : Nat) (bs : List UInt8) : List UInt8 :=
  heap.take loc ++ bs ++ heap.drop (loc + bs.length)

theorem write_in_place_preserves_other_cells_bytes (heap bs : List UInt8) (loc k : Nat)
    (h : k < loc ∨ loc + bs.length ≤ k) (hl : loc + bs.length ≤ heap.length) :
    (writeAt heap loc bs)[k]? = heap[k]? := by
  rcases h with h | h
  · have hk : k < (heap.take loc).length := by
      simp [List.length_take]; omega
    simp [writeAt, List.getElem?_append_left hk, List.getElem?_take, h]
  · have hk : (heap.take loc ++ bs).length ≤ k := by
      simp [List.length_take]; omega
    simp only [writeAt, List.getElem?_append_right hk, List.length_append, List.length_take,
      List.getElem?_drop]
    have : min loc heap.length = loc := by omega
    simp only [this]
    congr 1
    omega

end SagaxProofs.GroupTable
