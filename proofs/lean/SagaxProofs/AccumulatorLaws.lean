/-!
# Accumulator Merge Laws (Phase 6)

Plain-language formalization of parallel / spilled aggregate accumulator states in
`crates/sagax-vm/src/blocking/acc.rs`:

- `Count`, `Sum`, `Min`, `Max`, and `Avg` (`sum` and `count`) states all form
  commutative monoids under `merge`, guaranteeing identical final aggregates
  regardless of chunk splits, thread scheduling, or 16-partition hash-spill order.
- `CountDistinct` union over key lists preserves exact set membership.
-/

namespace SagaxProofs.AccumulatorLaws

/-- State for streaming `COUNT`. -/
structure CountState where
  count : Nat
  deriving DecidableEq, Repr

def CountState.empty : CountState := ⟨0⟩
def CountState.merge (a b : CountState) : CountState := ⟨a.count + b.count⟩

theorem count_merge_comm (a b : CountState) : a.merge b = b.merge a := by
  cases a; cases b; simp [CountState.merge, Nat.add_comm]

theorem count_merge_assoc (a b c : CountState) :
    (a.merge b).merge c = a.merge (b.merge c) := by
  cases a; cases b; cases c; simp [CountState.merge, Nat.add_assoc]

theorem count_merge_empty_left (a : CountState) : CountState.empty.merge a = a := by
  cases a; simp [CountState.empty, CountState.merge]

theorem count_merge_empty_right (a : CountState) : a.merge CountState.empty = a := by
  cases a; simp [CountState.empty, CountState.merge]

/-- State for exact signed `SUM`. -/
structure SumState where
  total : Int
  deriving DecidableEq, Repr

def SumState.empty : SumState := ⟨0⟩
def SumState.merge (a b : SumState) : SumState := ⟨a.total + b.total⟩

theorem sum_merge_comm (a b : SumState) : a.merge b = b.merge a := by
  cases a; cases b; simp [SumState.merge, Int.add_comm]

theorem sum_merge_assoc (a b c : SumState) :
    (a.merge b).merge c = a.merge (b.merge c) := by
  cases a; cases b; cases c; simp [SumState.merge, Int.add_assoc]

theorem sum_merge_empty_left (a : SumState) : SumState.empty.merge a = a := by
  cases a; simp [SumState.empty, SumState.merge]

theorem sum_merge_empty_right (a : SumState) : a.merge SumState.empty = a := by
  cases a; simp [SumState.empty, SumState.merge]

/-- Optional integer state shared by `MIN` and `MAX`. -/
def mergeMin (a b : Option Int) : Option Int :=
  match a, b with
  | none, x => x
  | x, none => x
  | some x, some y => some (if x <= y then x else y)

def mergeMax (a b : Option Int) : Option Int :=
  match a, b with
  | none, x => x
  | x, none => x
  | some x, some y => some (if x <= y then y else x)

theorem mergeMin_comm (a b : Option Int) : mergeMin a b = mergeMin b a := by
  cases a <;> cases b <;> simp [mergeMin]
  next x y =>
    split <;> split <;> omega

theorem mergeMin_assoc (a b c : Option Int) :
    mergeMin (mergeMin a b) c = mergeMin a (mergeMin b c) := by
  cases a <;> cases b <;> cases c <;> simp [mergeMin]
  next x y z =>
    by_cases h1 : x ≤ y <;> by_cases h2 : y ≤ z <;> by_cases h3 : x ≤ z <;>
      simp [h1, h2, h3] <;> try omega

theorem mergeMin_none_left (a : Option Int) : mergeMin none a = a := by
  cases a <;> rfl

theorem mergeMin_none_right (a : Option Int) : mergeMin a none = a := by
  cases a <;> rfl

theorem mergeMax_comm (a b : Option Int) : mergeMax a b = mergeMax b a := by
  cases a <;> cases b <;> simp [mergeMax]
  next x y =>
    split <;> split <;> omega

theorem mergeMax_assoc (a b c : Option Int) :
    mergeMax (mergeMax a b) c = mergeMax a (mergeMax b c) := by
  cases a <;> cases b <;> cases c <;> simp [mergeMax]
  next x y z =>
    by_cases h1 : x ≤ y <;> by_cases h2 : y ≤ z <;> by_cases h3 : x ≤ z <;>
      simp [h1, h2, h3] <;> try omega

theorem mergeMax_none_left (a : Option Int) : mergeMax none a = a := by
  cases a <;> rfl

theorem mergeMax_none_right (a : Option Int) : mergeMax a none = a := by
  cases a <;> rfl

/-- Two-part `AVG` accumulator pairing signed sum and non-null count. -/
structure AvgState where
  sum : Int
  count : Nat
  deriving DecidableEq, Repr

def AvgState.empty : AvgState := ⟨0, 0⟩
def AvgState.merge (a b : AvgState) : AvgState := ⟨a.sum + b.sum, a.count + b.count⟩

theorem avg_merge_comm (a b : AvgState) : a.merge b = b.merge a := by
  cases a; cases b; simp [AvgState.merge, Int.add_comm, Nat.add_comm]

theorem avg_merge_assoc (a b c : AvgState) :
    (a.merge b).merge c = a.merge (b.merge c) := by
  cases a; cases b; cases c; simp [AvgState.merge, Int.add_assoc, Nat.add_assoc]

theorem avg_merge_empty_left (a : AvgState) : AvgState.empty.merge a = a := by
  cases a; simp [AvgState.empty, AvgState.merge]

theorem avg_merge_empty_right (a : AvgState) : a.merge AvgState.empty = a := by
  cases a; simp [AvgState.empty, AvgState.merge]

/-- Partition-union model for `CountDistinct`. -/
def distinctUnion {α : Type} [BEq α] (a b : List α) : List α :=
  b.foldl (fun acc x => if acc.contains x then acc else x :: acc) a

theorem mem_distinctUnion {α : Type} [BEq α] [LawfulBEq α] (x : α) (a b : List α) :
    x ∈ distinctUnion a b ↔ x ∈ a ∨ x ∈ b := by
  unfold distinctUnion
  induction b generalizing a with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.foldl_cons, List.mem_cons]
    have hstep := ih (if a.contains hd then a else hd :: a)
    rw [hstep]
    by_cases hc : a.contains hd
    · simp only [hc, ↓reduceIte]
      have hmem : hd ∈ a := List.contains_iff_mem.mp hc
      constructor
      · intro h
        rcases h with ha | htl
        · exact Or.inl ha
        · exact Or.inr (Or.inr htl)
      · intro h
        rcases h with ha | (rfl | htl)
        · exact Or.inl ha
        · exact Or.inl hmem
        · exact Or.inr htl
    · simp only [hc, Bool.false_eq_true, ↓reduceIte, List.mem_cons]
      constructor
      · intro h
        rcases h with (rfl | ha) | htl
        · exact Or.inr (Or.inl rfl)
        · exact Or.inl ha
        · exact Or.inr (Or.inr htl)
      · intro h
        rcases h with ha | rfl | htl
        · exact Or.inl (Or.inr ha)
        · exact Or.inl (Or.inl rfl)
        · exact Or.inr htl

/-! ## Int64 sum: the range check is on the final total (D:37)

The Int64 `Sum` accumulates exactly (an i128 in Rust: fewer than 2^64 values of 64 bits cannot
overflow it) and checks the total against the Int64 range once, at the end. The check therefore
answers the same for every order and every split of the values.
-/

/-- Exact sum of the Int64 values, in list order. -/
def isum : List Int -> Int
  | [] => 0
  | x :: xs => x + isum xs

/-- The Int64 range. -/
def fitsI64 (n : Int) : Prop := -9223372036854775808 <= n /\ n < 9223372036854775808

theorem isum_perm {l1 l2 : List Int} (h : l1.Perm l2) : isum l1 = isum l2 := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [isum, ih]
  | swap x y l => simp only [isum]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

theorem isum_append (xs ys : List Int) : isum (xs ++ ys) = isum xs + isum ys := by
  induction xs with
  | nil => simp [isum]
  | cons x xs ih => simp only [List.cons_append, isum, ih]; omega

/-- Reordering the values never changes whether the total fits Int64. -/
theorem sum_range_check_order_free {l1 l2 : List Int} (h : l1.Perm l2) :
    fitsI64 (isum l1) <-> fitsI64 (isum l2) := by
  rw [isum_perm h]

/-- Splitting the values into runs (partial sums merged by exact addition) never changes it either. -/
theorem sum_range_check_split (xs ys : List Int) :
    fitsI64 (isum (xs ++ ys)) <-> fitsI64 (isum xs + isum ys) := by
  rw [isum_append]

end SagaxProofs.AccumulatorLaws
