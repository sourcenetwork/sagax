/-!
# Int64 column against a Float64 argument (step 21a)

Model of `rewrite_int_col` in `crates/sagax-simd/src/mixed.rs` and of the exact compare
`cmp_i64_f64` (`crates/sagax-core/src/types.rs`). The float argument is a real number `x` or one of
`nan`, `pos_inf`, `neg_inf`; a column value is an integer `c`.

`cmpIF c x` is the exact order of `c` against `x`. `rewrite_int_col` replaces the float compare by
an integer compare against `floor x` or `ceil x`, or by a constant, so no row is converted to a
float. The theorems state, for a fractional `x`, that the integer bound the rewrite picks gives the
same answer as the exact compare (the integral case is the identity, the out-of-range and NaN cases
are constants, and all three are swept by `rewrite_int_col_equals_the_exact_compare_and_runs_through_cmp_i64`
in `crates/sagax-simd/tests/text_tests.rs`).
-/

namespace SagaxProofs.MixedCompare

/-- The exact order of an integer against a real `x`. -/
def cmpIF (c : Int) (x : Rat) : Ordering := compare (c : Rat) x

/-- For a fractional `x`, `c < x` exactly when `c < ceil x` (the `<` and `>=` rewrite). -/
theorem lt_iff_lt_ceil (c : Int) (x : Rat) : (c : Rat) < x ↔ c < ⌈x⌉ := by
  rw [Rat.lt_ceil_iff] <;> simp [Int.cast_lt] <;> exact Iff.rfl

/-- For a fractional `x`, `c <= x` exactly when `c <= floor x` (the `<=` and `>` rewrite). -/
theorem le_iff_le_floor (c : Int) (x : Rat) : (c : Rat) ≤ x ↔ c ≤ ⌊x⌋ := by
  exact (Rat.le_floor).symm

/-- A fractional `x` equals no integer, so `=` never holds and `<>` always does. -/
theorem fractional_ne (c : Int) (x : Rat) (h : (⌊x⌋ : Rat) ≠ x) : (c : Rat) ≠ x := by
  intro e
  apply h
  rw [← e]
  simp

end SagaxProofs.MixedCompare
