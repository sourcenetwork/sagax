//! A numeric compare of a column against a Float64 argument, on either side, against the
//! reference evaluator's compare of each row. A shape the primitives do not cover answers `false`
//! and the caller runs the reference compare, so only a covered shape is checked row by row.

use sagax_core::{DataType, ParamValue, ScalarValue, SimdTier, StandardDialect};
use sagax_data::{ChunkArena, ColumnVector, SelectionVector};
use sagax_plan::BinaryOp;
use sagax_plan::reference::eval_binary_non_null;
use sagax_simd::SimdTable;

use super::prims::{PrimBufs, Side, binary};

const EDGES: [i64; 12] = [
    i64::MIN,
    -(1 << 53) - 1,
    -(1 << 53),
    -2,
    -1,
    0,
    1,
    2,
    (1 << 53) - 1,
    1 << 53,
    (1 << 53) + 1,
    i64::MAX,
];

const FLOATS: [f64; 14] = [
    0.0,
    -0.0,
    0.5,
    -1.5,
    2.0,
    9_007_199_254_740_992.0,
    -9_007_199_254_740_992.0,
    9_007_199_254_740_994.0,
    9_223_372_036_854_775_808.0,
    -9_223_372_036_854_775_808.0,
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    1.5,
];

const COMPARES: [BinaryOp; 6] = [
    BinaryOp::Eq,
    BinaryOp::Ne,
    BinaryOp::Lt,
    BinaryOp::Le,
    BinaryOp::Gt,
    BinaryOp::Ge,
];

const ROWS: usize = 200;

fn column(ty: &DataType) -> ColumnVector {
    let mut arena = ChunkArena::default();
    let mut col = ColumnVector::with_capacity(ty.clone(), ROWS);
    for i in 0..ROWS {
        let v = EDGES[i % EDGES.len()];
        let cell = match (i % 7 == 3, ty) {
            (true, _) => ScalarValue::Null,
            (false, DataType::Timestamp) => ScalarValue::Timestamp(v),
            (false, _) => ScalarValue::Int64(v),
        };
        col.push_scalar(&cell, &mut arena).unwrap();
    }
    col
}

/// Every row of `col op x` (`x op col` when `param_left`) that a covered shape computes equals the
/// reference compare. Returns whether the primitives covered the shape.
fn check(ty: &DataType, simd: &SimdTable, op: BinaryOp, x: f64, param_left: bool) -> bool {
    let col = column(ty);
    let sel = SelectionVector::new_flat(ROWS);
    let mut dst = ColumnVector::with_capacity(DataType::Bool, ROWS);
    let c = Side::of_col(&col, ROWS).unwrap();
    let p = Side::of_param(ParamValue::Float64(x)).unwrap();
    let (l, r) = if param_left { (p, c) } else { (c, p) };
    let covered = binary(
        l,
        op,
        r,
        ROWS,
        &sel,
        simd,
        &mut PrimBufs::default(),
        &mut dst,
    )
    .unwrap();
    if !covered {
        return false;
    }
    let d = StandardDialect::new();
    for row in 0..ROWS {
        // SAFETY: `row < ROWS`, the length of both columns.
        let cell = unsafe { col.get_scalar(row) };
        let want = if cell.is_null() {
            ScalarValue::Null
        } else {
            let arg = ScalarValue::Float64(x);
            let (lv, rv) = if param_left {
                (&arg, &cell)
            } else {
                (&cell, &arg)
            };
            eval_binary_non_null(&d, op, lv, rv).unwrap()
        };
        // SAFETY: `dst` holds `ROWS` rows after a covered compare.
        let got = if dst.validity.is_valid(row) {
            unsafe { dst.get_scalar(row) }
        } else {
            ScalarValue::Null
        };
        assert_eq!(
            got, want,
            "{ty:?} {op:?} {x:?} param_left {param_left} row {row}"
        );
    }
    true
}

fn tables() -> Vec<SimdTable> {
    [
        SimdTier::Scalar,
        SimdTier::Sse2,
        SimdTier::Avx2,
        SimdTier::Avx512,
        SimdTier::Neon,
    ]
    .into_iter()
    .filter_map(SimdTable::for_tier)
    .collect()
}

#[test]
fn an_int_column_against_a_float_argument_is_covered_and_matches_the_reference() {
    for simd in tables() {
        for op in COMPARES {
            for x in FLOATS {
                for param_left in [false, true] {
                    assert!(check(&DataType::Int64, &simd, op, x, param_left));
                }
            }
        }
    }
}

#[test]
fn a_timestamp_column_against_a_float_argument_matches_the_reference() {
    for simd in tables() {
        for op in COMPARES {
            for x in FLOATS {
                for param_left in [false, true] {
                    check(&DataType::Timestamp, &simd, op, x, param_left);
                }
            }
        }
    }
}
