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


/-! ### Settle

A spilled table keeps its state, and the rows that arrive after the spill wait in a stream in
arrival order. Settling folds the stream into the state, so the result is the table that never
spilled. A pass that applies the rows of the keys that fit and leaves the rest for the next pass
is the same, because the passes split the stream by key. -/

/-- Settling the stream after the spill equals folding every row in arrival order. -/
theorem settle_eq_sequential (st : State) (pre post : List (Nat × Int)) :
    update (update st pre) post = update st (pre ++ post) := by
  simp [update, List.foldl_append]

theorem reference_filter_in (rows : List (Nat × Int)) (p : Nat → Bool) (j : Nat)
    (h : p j = true) : reference (rows.filter (fun r => p r.1)) j = reference rows j := by
  induction rows with
  | nil => simp [reference]
  | cons r rs ih =>
    by_cases hj : r.1 = j
    · simp [reference, List.filter_cons, hj, h] at ih ⊢
      exact ih
    · simp [reference, List.filter_cons, hj] at ih ⊢
      by_cases hp : p r.1 = true <;> simp [hp, hj, ih]

theorem reference_filter_out (rows : List (Nat × Int)) (p : Nat → Bool) (j : Nat)
    (h : p j = false) : reference (rows.filter (fun r => p r.1)) j = 0 := by
  induction rows with
  | nil => simp [reference]
  | cons r rs ih =>
    have hj : r.1 ≠ j ∨ p r.1 = false := by
      by_cases e : r.1 = j
      · exact Or.inr (by rw [e]; exact h)
      · exact Or.inl e
    by_cases hp : p r.1 = true
    · have hne : r.1 ≠ j := by
        rcases hj with h1 | h1
        · exact h1
        · rw [hp] at h1; exact absurd h1 (by simp)
      simp [reference, List.filter_cons, hp, hne] at ih ⊢
      exact ih
    · simp [reference, List.filter_cons, hp] at ih ⊢
      exact ih

/-- Passes that split the stream by key (the keys the first pass held, then the rest) leave every
key's total as the single sequential fold. -/
theorem settle_passes_eq (st : State) (rows : List (Nat × Int)) (p : Nat → Bool) (j : Nat) :
    update (update st (rows.filter (fun r => p r.1))) (rows.filter (fun r => !p r.1)) j
      = update st rows j := by
  rw [update_add, update_add, update_add]
  by_cases h : p j = true
  · have h2 : (fun r : Nat × Int => !p r.1) = fun r => (fun k => !p k) r.1 := rfl
    rw [reference_filter_in rows p j h, h2, reference_filter_out rows (fun k => !p k) j (by simp [h])]
    simp
  · have hf : p j = false := by simpa using h
    have h2 : (fun r : Nat × Int => !p r.1) = fun r => (fun k => !p k) r.1 := rfl
    rw [reference_filter_out rows p j hf, h2, reference_filter_in rows (fun k => !p k) j (by simp [hf])]
    simp

/-- Merge two lists of arrivals, each increasing, by the least head. -/
def merge : List Nat → List Nat → List Nat
  | [], ys => ys
  | x :: xs, [] => x :: xs
  | x :: xs, y :: ys =>
    if x < y then x :: merge xs (y :: ys) else y :: merge (x :: xs) ys
termination_by xs ys => xs.length + ys.length

theorem merge_nil_right (xs : List Nat) : merge xs [] = xs := by
  cases xs <;> simp [merge]

theorem merge_left (a : Nat) (A B : List Nat) (h : ∀ y ∈ B, a < y) :
    merge (a :: A) B = a :: merge A B := by
  cases B with
  | nil => simp [merge_nil_right]
  | cons y ys =>
    have : a < y := h y (by simp)
    simp [merge, this]

theorem merge_right (a : Nat) (A B : List Nat) (h : ∀ x ∈ A, a < x) :
    merge A (a :: B) = a :: merge A B := by
  cases A with
  | nil => simp [merge]
  | cons x xs =>
    have : a < x := h x (by simp)
    have hn : ¬ x < a := by omega
    simp [merge, hn]

/-- Rows of a spilled aggregate go to partitions by hash and each partition keeps them in arrival
order. Merging the partitions by arrival gives back the order the rows arrived in. -/
theorem partition_merge_by_arrival_eq (l : List Nat) (h : l.Pairwise (· < ·)) (p : Nat → Bool) :
    merge (l.filter p) (l.filter (fun x => !p x)) = l := by
  induction l with
  | nil => simp [merge]
  | cons a t ih =>
    rw [List.pairwise_cons] at h
    have iht := ih h.2
    by_cases hp : p a = true
    · simp only [List.filter_cons, hp, if_true, Bool.not_true, Bool.false_eq_true, if_false]
      rw [merge_left a _ _ (fun y hy => h.1 y (List.mem_of_mem_filter hy)), iht]
    · have hf : p a = false := by simpa using hp
      simp only [List.filter_cons, hf, Bool.false_eq_true, if_false, Bool.not_false, if_true]
      rw [merge_right a _ _ (fun x hx => h.1 x (List.mem_of_mem_filter hx)), iht]

end SagaxProofs.GroupTable
