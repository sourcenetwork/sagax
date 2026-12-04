/-!
# Int64 column against a Float64 argument (step 21a)

Model of `rewrite_int_col` in `crates/sagax-simd/src/mixed.rs`. A fractional float `x` lies
strictly between two integers `f = floor x` and `f + 1 = ceil x`. To an integer column value `c`
every such `x` is the same: it is above `f` and below `f + 1`. The model takes the half-way point
`f + 1/2` and doubles both sides, so the compare is over `Int` (`2 * c` against `2 * f + 1`), which
`omega` decides.

- `cmpIF`: the exact order of `c` against the fractional `x` between `f` and `f + 1`.
- `lt_iff_lt_ceil`, `ge_iff_ge_ceil`: `c < x` and `c >= x` are `c < ceil x` and `c >= ceil x`.
- `le_iff_le_floor`, `gt_iff_gt_floor`: `c <= x` and `c > x` are `c <= floor x` and `c > floor x`.
- `frac_ne`: a fractional `x` equals no integer, so `=` never holds and `<>` always does.

The integral, NaN, infinite and out-of-range cases are constants or the identity; they are swept
by `rewrite_int_col_equals_the_exact_compare_and_runs_through_cmp_i64` in
`crates/sagax-simd/tests/text_tests.rs` and by `tests/tests/mixed_numeric.rs` against the
reference evaluator.
-/

namespace SagaxProofs.MixedCompare

/-- The exact order of integer `c` against the fractional `x` strictly between `f` and `f + 1`. -/
def cmpIF (c f : Int) : Ordering := compare (2 * c) (2 * f + 1)

theorem lt_iff_lt_ceil (c f : Int) : 2 * c < 2 * f + 1 ↔ c < f + 1 := by omega

theorem ge_iff_ge_ceil (c f : Int) : 2 * c ≥ 2 * f + 1 ↔ c ≥ f + 1 := by omega

theorem le_iff_le_floor (c f : Int) : 2 * c ≤ 2 * f + 1 ↔ c ≤ f := by omega

theorem gt_iff_gt_floor (c f : Int) : 2 * c > 2 * f + 1 ↔ c > f := by omega

theorem frac_ne (c f : Int) : 2 * c ≠ 2 * f + 1 := by omega

end SagaxProofs.MixedCompare
