//! An Int64 column compared with a Float64 argument as an Int64 compare against an integer, so the
//! primitive that serves it is `cmp_i64` and the answer is the exact one `cmp_i64_f64` gives
//! (`sagax-core/src/types.rs`): no row is converted to a float, so `2^53 + 1` is greater than
//! `2.0^53`, NaN is above every integer, and the infinities are outside every integer.

use crate::CmpKind;

/// What `column op float_argument` becomes over an Int64 column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntCmp {
    /// The same answer for every valid row.
    Const(bool),
    /// `column kind c`.
    Cmp(CmpKind, i64),
}

/// The operator with its operands swapped: `a op b` is `b flip(op) a`.
pub fn flip(op: CmpKind) -> CmpKind {
    match op {
        CmpKind::Lt => CmpKind::Gt,
        CmpKind::Le => CmpKind::Ge,
        CmpKind::Gt => CmpKind::Lt,
        CmpKind::Ge => CmpKind::Le,
        other => other,
    }
}

/// `2^63`, the first float above every `i64`.
const TWO_63: f64 = 9_223_372_036_854_775_808.0;

/// Rewrite `column op x` (`x op column` when `param_left`) over an Int64 column into an integer
/// compare or a constant. NaN and `+inf` are above every integer, `-inf` and anything below
/// `-2^63` are below every integer; inside the range an integral `x` compares as itself, and a
/// fractional one rounds the bound toward the side the operator keeps (`<` and `>=` to the
/// ceiling, `<=` and `>` to the floor), `=` never holds and `<>` always does.
pub fn rewrite_int_col(op: CmpKind, x: f64, param_left: bool) -> IntCmp {
    let op = if param_left { flip(op) } else { op };
    // `column < x` for every column value.
    let below = |op| IntCmp::Const(matches!(op, CmpKind::Ne | CmpKind::Lt | CmpKind::Le));
    // `column > x` for every column value.
    let above = |op| IntCmp::Const(matches!(op, CmpKind::Ne | CmpKind::Gt | CmpKind::Ge));
    if x.is_nan() || x >= TWO_63 {
        return below(op);
    }
    if x < -TWO_63 {
        return above(op);
    }
    if x.fract() == 0.0 {
        return IntCmp::Cmp(op, x as i64);
    }
    match op {
        CmpKind::Eq => IntCmp::Const(false),
        CmpKind::Ne => IntCmp::Const(true),
        CmpKind::Lt | CmpKind::Ge => IntCmp::Cmp(op, x.ceil() as i64),
        CmpKind::Le | CmpKind::Gt => IntCmp::Cmp(op, x.floor() as i64),
    }
}
