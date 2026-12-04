/-!
# Key loop (native tier, step 8)

The `KeyLoop` stage (`crates/sagax-jit/src/compiler/key_loop.rs`) hashes a key row at a time: for
each selected row it folds every key column into the running hash. The interpreter
(`hash_key_columns`) goes column at a time: for each column it folds that column into the running
hash of every selected row. Each row's hash depends only on its own cells, in column order, so the
two orders give the same hash per row. The per-cell function (`hash_word` and the view hash) is
tested bit for bit against rapidhash (`crates/sagax-jit/tests/key_loop.rs`); here the function is
any step `Nat → Nat → Nat`.
-/

namespace SagaxProofs.KeyLoop

/-- A column is the cell value at each row. -/
abbrev Col := Nat → Nat

/-- Column major (the interpreter): per column, fold it into the hash of every row. -/
def colMajor (step : Nat → Nat → Nat) (seed : Nat) (cols : List Col) (rows : List Nat) :
    List Nat :=
  cols.foldl (fun hs c => List.zipWith (fun h r => step h (c r)) hs rows)
    (rows.map fun _ => seed)

/-- Row major (the generated loop): per row, fold every column into its hash. -/
def rowMajor (step : Nat → Nat → Nat) (seed : Nat) (cols : List Col) (rows : List Nat) :
    List Nat :=
  rows.map fun r => cols.foldl (fun h c => step h (c r)) seed

/-- A step that returns the hash it was given leaves a list of the rows' length as it was. -/
private theorem zipWith_keep : ∀ (hs rows : List Nat), hs.length = rows.length →
    List.zipWith (fun h _ => h) hs rows = hs
  | [], [], _ => rfl
  | h :: t, r :: rs, hl => by simp [List.zipWith_cons_cons, zipWith_keep t rs (by simpa using hl)]

/-- Mapping a second step over a zip is the zip of the composed steps. -/
private theorem zipWith_zipWith (f : Nat → Nat → Nat) (g : Nat → Nat → Nat) :
    ∀ (hs rows : List Nat), hs.length = rows.length →
    List.zipWith g (List.zipWith f hs rows) rows = List.zipWith (fun h r => g (f h r) r) hs rows
  | [], [], _ => rfl
  | h :: t, r :: rs, hl => by
    simp [List.zipWith_cons_cons, zipWith_zipWith f g t rs (by simpa using hl)]

/-- Folding a column into every row's hash is the same as folding it into each row alone. -/
private theorem fold_zip (step : Nat → Nat → Nat) (cols : List Col) :
    ∀ (hs rows : List Nat), hs.length = rows.length →
      cols.foldl (fun hs c => List.zipWith (fun h r => step h (c r)) hs rows) hs
        = List.zipWith (fun h r => cols.foldl (fun h c => step h (c r)) h) hs rows := by
  induction cols with
  | nil => intro hs rows hl; simp [zipWith_keep hs rows hl]
  | cons c cs ih =>
    intro hs rows hl
    simp only [List.foldl_cons]
    rw [ih _ rows (by simp [hl]), zipWith_zipWith _ _ hs rows hl]

/-- The generated row loop gives the hash array the column-at-a-time interpreter gives. -/
theorem rowMajor_eq_colMajor (step : Nat → Nat → Nat) (seed : Nat) (cols : List Col)
    (rows : List Nat) : rowMajor step seed cols rows = colMajor step seed cols rows := by
  unfold rowMajor colMajor
  rw [fold_zip step cols _ rows (by simp)]
  induction rows with
  | nil => simp
  | cons r rs ih => simp [List.zipWith_cons_cons, ih]

end SagaxProofs.KeyLoop
