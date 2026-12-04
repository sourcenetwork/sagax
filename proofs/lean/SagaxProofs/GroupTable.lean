/-!
# Group table laws

The group table keeps one accumulator per key and folds each row into its key's accumulator.
This file proves that folding the rows one by one into a keyed state equals the reference (filter
the rows of each key, then fold them), and that a write into one cell of a state region leaves
every other cell as it was.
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

end SagaxProofs.GroupTable
