//! The interpreter's entry to the selection-aware primitives of `sagax-simd`.
//!
//! Operands, selection and output are built from the pooled columns once per call and every row
//! is read and written inside the primitive, so a numeric compare, arithmetic step or null test
//! costs a few word operations per 64 rows and nothing per row here. A row that is not selected,
//! or whose operand is NULL, is never read for an answer and never reported as an error (the
//! reference's rule, held by the primitives). A shape no primitive covers answers `false` and
//! the caller runs its general path.

use sagax_core::vector::{
    ArgVec, BitsRef, CmpOut, ColRef, NumIn, ScalarScratch, Sel, SelOut, StringView,
};
use sagax_core::{DataType, Dialect, ParamValue, Result, SagaxError};
use sagax_data::vector::ColumnData;
use sagax_data::{ColumnVector, SelectionVector, ValidityBitmap};
use sagax_plan::{BinaryOp, UnaryOp};
use sagax_simd::mixed::{IntCmp, rewrite_int_col};
use sagax_simd::text::{InTable, LikeShape};
use sagax_simd::{ArithKind, ArithOut, CmpKind, SimdTable, into_error};

use super::helpers::op_to_cmp_kind;
use super::pool::{Operand, begin};
use super::prepared::FilterScratch;

/// The form a filter part writes its surviving rows in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Form {
    /// Ascending row indices.
    Idx,
    /// One bit per row of the chunk.
    Bits,
}

/// The two word buffers a primitive writes a Bool result into (value bits and validity bits),
/// kept per expression for the whole run.
#[derive(Debug, Default)]
pub(super) struct PrimBufs {
    vals: Vec<u64>,
    valid: Vec<u64>,
    /// Pooled buffers of the dialect's vector compare, kept for the whole run.
    cmp_out: Vec<Option<core::cmp::Ordering>>,
    eq_out: Vec<Option<bool>>,
    scalar: ScalarScratch,
    /// The Float64 form of an Int64 operand of a mixed arithmetic instruction, and the validity
    /// words the cast writes (the arithmetic reads the operand's own validity).
    cast_vals: Vec<f64>,
    cast_valid: Vec<u64>,
}

impl PrimBufs {
    /// Both buffers zeroed and sized for `rows` rows; capacity is kept across chunks.
    fn sized(&mut self, rows: usize) -> (&mut [u64], &mut [u64]) {
        let words = rows.div_ceil(64);
        self.vals.clear();
        self.vals.resize(words, 0);
        self.valid.clear();
        self.valid.resize(words, 0);
        (&mut self.vals, &mut self.valid)
    }
}

fn not_covered(what: &str) -> SagaxError {
    SagaxError::Execution(format!("the {what} column has an unexpected type"))
}

/// The selection of `selection` as the form a primitive reads, without copying it.
pub(super) fn sel_of(selection: &SelectionVector, rows: usize) -> Sel<'_> {
    if selection.is_flat() {
        Sel::All(selection.len().min(rows) as u32)
    } else if let Some(words) = selection.bitmap_words() {
        Sel::Bits(words, rows as u32)
    } else {
        Sel::Idx(selection.indices().unwrap_or(&[]))
    }
}

/// The validity of `v` over `rows` rows as a window, in place. `None` when the bitmap is shorter
/// than `rows` and not all valid, so no primitive may read it.
pub(super) fn bits_of(v: &ValidityBitmap, rows: usize) -> Option<BitsRef> {
    if v.is_all_valid() {
        return Some(BitsRef::all_ones(rows as u32));
    }
    if v.len() < rows {
        return None;
    }
    let (ptr, bit_offset) = v.abi();
    Some(BitsRef {
        ptr,
        bit_offset,
        len: rows as u32,
    })
}

/// One side of a primitive: Int64 and Timestamp values read as `i64`, Float64, or String or Bytes
/// views (the flag is true for Bytes; the reference compares a String only with a String).
/// A Timestamp is not an Int64 against a Float64: the exact integer compare and the cast of the
/// mixed forms are Int64's, so the flag of an `Int` side (true for Timestamp) keeps them off it.
#[derive(Clone, Copy)]
pub(super) enum Side<'a> {
    /// Int64, or Timestamp when the flag is true.
    Int(NumIn<'a, i64>, bool),
    /// Float64.
    Flt(NumIn<'a, f64>),
    /// String or Bytes views.
    Str(NumIn<'a, StringView>, bool),
}

impl<'a> Side<'a> {
    /// A column of the chunk over its first `rows` rows; `None` for any other type or a column
    /// shorter than `rows`.
    pub(super) fn of_col(c: &'a ColumnVector, rows: usize) -> Option<Self> {
        let valid = bits_of(&c.validity, rows)?;
        match &c.data {
            ColumnData::Int64(v) => Some(Self::Int(NumIn::Col(v.get(..rows)?, valid), false)),
            ColumnData::Timestamp(v) => Some(Self::Int(NumIn::Col(v.get(..rows)?, valid), true)),
            ColumnData::Float64(v) => Some(Self::Flt(NumIn::Col(v.get(..rows)?, valid))),
            ColumnData::String(v) => Some(Self::Str(NumIn::Col(v.get(..rows)?, valid), false)),
            ColumnData::Bytes(v) => Some(Self::Str(NumIn::Col(v.get(..rows)?, valid), true)),
            _ => None,
        }
    }

    /// An argument value; `None` for NULL and for every other type. A String or Bytes side holds
    /// a view over the argument's bytes: the argument must outlive every use of the side.
    pub(super) fn of_param(p: ParamValue<'_>) -> Option<Self> {
        // SAFETY: the view borrows the argument, which every caller holds for the whole call.
        let view = |b: &[u8]| NumIn::Scalar(unsafe { StringView::from_borrowed(b) });
        match p {
            ParamValue::Int64(v) => Some(Self::Int(NumIn::Scalar(v), false)),
            ParamValue::Timestamp(v) => Some(Self::Int(NumIn::Scalar(v), true)),
            ParamValue::Float64(v) => Some(Self::Flt(NumIn::Scalar(v))),
            ParamValue::String(s) => Some(Self::Str(view(s.as_bytes()), false)),
            ParamValue::Bytes(b) => Some(Self::Str(view(b), true)),
            _ => None,
        }
    }

    /// An operand of a binary instruction.
    pub(super) fn of_operand(o: &Operand<'a>, rows: usize) -> Option<Self> {
        match o {
            Operand::Col(c) | Operand::Reg(c) => Self::of_col(c, rows),
            Operand::Param(arg, _) => Self::of_param(arg.value),
        }
    }

    fn is_scalar(&self) -> bool {
        matches!(
            self,
            Self::Int(NumIn::Scalar(_), _)
                | Self::Flt(NumIn::Scalar(_))
                | Self::Str(NumIn::Scalar(_), _)
        )
    }
}

/// Words of the value bits of a Bool result into a Bool column of `rows` rows, one byte per row,
/// and its validity words.
fn store_bool(dst: &mut ColumnVector, vals: &[u64], valid: &[u64], rows: usize) -> Result<()> {
    let ColumnData::Bool(d) = &mut dst.data else {
        return Err(not_covered("Bool result"));
    };
    d.clear();
    d.resize(rows, 0);
    for (bytes, &w) in d.chunks_mut(64).zip(vals) {
        for (k, b) in bytes.iter_mut().enumerate() {
            *b = (w >> k) as u8 & 1;
        }
    }
    dst.validity.set_from_words(valid, rows);
    Ok(())
}

fn arith_kind(op: BinaryOp) -> Option<ArithKind> {
    match op {
        BinaryOp::Add => Some(ArithKind::Add),
        BinaryOp::Sub => Some(ArithKind::Sub),
        BinaryOp::Mul => Some(ArithKind::Mul),
        BinaryOp::Div => Some(ArithKind::Div),
        BinaryOp::Rem => Some(ArithKind::Rem),
        _ => None,
    }
}

/// Arithmetic of an Int64 operand and a Float64 operand: the Int64 operand is cast to Float64 into
/// a pooled register (a scalar is cast in place) and the Float64 primitive runs, `int_left` saying
/// which side the Int64 operand is.
#[allow(clippy::too_many_arguments)]
fn arith_mixed(
    kind: ArithKind,
    int: NumIn<'_, i64>,
    flt: NumIn<'_, f64>,
    int_left: bool,
    rows: usize,
    selection: &SelectionVector,
    simd: &SimdTable,
    bufs: &mut PrimBufs,
    dst: &mut ColumnVector,
) -> Result<bool> {
    // Taken out of `bufs` so the cast register can be read while `arith` borrows `bufs` again.
    let mut cast = std::mem::take(&mut bufs.cast_vals);
    let converted = match int {
        NumIn::Scalar(i) => NumIn::Scalar(i as f64),
        NumIn::Col(vals, bits) => {
            cast.clear();
            cast.resize(rows, 0.0);
            bufs.cast_valid.clear();
            bufs.cast_valid.resize(rows.div_ceil(64), 0);
            let sel = sel_of(selection, rows);
            if let Err(e) = simd.cast_i64_f64(vals, bits, sel, &mut cast, &mut bufs.cast_valid) {
                bufs.cast_vals = cast;
                return Err(e);
            }
            // The operand's own validity is the cast's, so the arithmetic reads that window.
            NumIn::Col(&cast[..], bits)
        }
    };
    let (a, b) = if int_left {
        (Side::Flt(converted), Side::Flt(flt))
    } else {
        (Side::Flt(flt), Side::Flt(converted))
    };
    let done = arith(kind, a, b, rows, selection, simd, bufs, dst);
    bufs.cast_vals = cast;
    done
}

/// Checked or IEEE arithmetic of two numeric sides into `dst`; `Ok(false)` for sides that are
/// neither numeric nor of one kind (an Int64 and a Float64 side are cast, see [`arith_mixed`]).
#[allow(clippy::too_many_arguments)]
fn arith(
    kind: ArithKind,
    a: Side<'_>,
    b: Side<'_>,
    rows: usize,
    selection: &SelectionVector,
    simd: &SimdTable,
    bufs: &mut PrimBufs,
    dst: &mut ColumnVector,
) -> Result<bool> {
    let sel = sel_of(selection, rows);
    match (a, b) {
        (Side::Int(a, _), Side::Int(b, _)) => {
            begin(dst, &DataType::Int64);
            let ColumnData::Int64(out) = &mut dst.data else {
                return Err(not_covered("Int64 result"));
            };
            let out = out.owned_mut();
            out.clear();
            out.resize(rows, 0);
            let (_, valid) = bufs.sized(rows);
            if let Some(e) = simd.arith_i64(kind, a, b, sel, ArithOut { vals: out, valid })? {
                return Err(into_error(e));
            }
        }
        (Side::Flt(a), Side::Flt(b)) => {
            begin(dst, &DataType::Float64);
            let ColumnData::Float64(out) = &mut dst.data else {
                return Err(not_covered("Float64 result"));
            };
            let out = out.owned_mut();
            out.clear();
            out.resize(rows, 0.0);
            let (_, valid) = bufs.sized(rows);
            if let Some(e) = simd.arith_f64(kind, a, b, sel, ArithOut { vals: out, valid })? {
                return Err(into_error(e));
            }
        }
        (Side::Int(a, false), Side::Flt(b)) => {
            return arith_mixed(kind, a, b, true, rows, selection, simd, bufs, dst);
        }
        (Side::Flt(a), Side::Int(b, false)) => {
            return arith_mixed(kind, b, a, false, rows, selection, simd, bufs, dst);
        }
        _ => return Ok(false),
    }
    dst.validity.set_from_words(&bufs.valid, rows);
    Ok(true)
}

/// The compare of two numeric sides under `sel`, written as `out`; `Ok(None)` for mixed sides,
/// else the rows kept.
fn run_cmp(
    simd: &SimdTable,
    ck: CmpKind,
    a: Side<'_>,
    b: Side<'_>,
    sel: Sel<'_>,
    out: CmpOut<'_>,
) -> Result<Option<usize>> {
    match (a, b) {
        (Side::Int(a, _), Side::Int(b, _)) => simd.cmp_i64(ck, a, b, sel, out).map(Some),
        // An Int64 column against a Float64 argument compares exactly, as an integer compare.
        (Side::Int(NumIn::Col(v, bits), false), Side::Flt(NumIn::Scalar(x))) => {
            int_col_float_arg(simd, ck, v, bits, x, false, sel, out).map(Some)
        }
        (Side::Flt(NumIn::Scalar(x)), Side::Int(NumIn::Col(v, bits), false)) => {
            int_col_float_arg(simd, ck, v, bits, x, true, sel, out).map(Some)
        }
        (Side::Flt(a), Side::Flt(b)) => simd.cmp_f64(ck, a, b, sel, out).map(Some),
        (Side::Str(a, x), Side::Str(b, y)) if x == y => simd.cmp_view(ck, a, b, sel, out).map(Some),
        _ => Ok(None),
    }
}

/// `column ck x` (`x ck column` when `param_left`) over an Int64 column through `cmp_i64`.
#[allow(clippy::too_many_arguments)]
fn int_col_float_arg(
    simd: &SimdTable,
    ck: CmpKind,
    vals: &[i64],
    valid: BitsRef,
    x: f64,
    param_left: bool,
    sel: Sel<'_>,
    out: CmpOut<'_>,
) -> Result<usize> {
    let col = NumIn::Col(vals, valid);
    match rewrite_int_col(ck, x, param_left) {
        IntCmp::Cmp(kind, c) => simd.cmp_i64(kind, col, NumIn::Scalar(c), sel, out),
        // The column against itself: equal where valid, so Eq holds and Ne does not.
        IntCmp::Const(holds) => {
            let kind = if holds { CmpKind::Eq } else { CmpKind::Ne };
            simd.cmp_i64(kind, col, col, sel, out)
        }
    }
}

/// Evaluate `l op r` over `rows` rows into `dst` for the compares and the arithmetic operators
/// the primitives cover. `Ok(false)` when the operands are not two numeric sides of one kind, or
/// both are arguments: `dst` is then untouched and the caller runs its general path.
#[allow(clippy::too_many_arguments)]
pub(super) fn binary(
    l: Side<'_>,
    op: BinaryOp,
    r: Side<'_>,
    rows: usize,
    selection: &SelectionVector,
    simd: &SimdTable,
    bufs: &mut PrimBufs,
    dst: &mut ColumnVector,
) -> Result<bool> {
    if l.is_scalar() && r.is_scalar() {
        return Ok(false);
    }
    if let Some(ck) = op_to_cmp_kind(op) {
        let sel = sel_of(selection, rows);
        let (vals, valid) = bufs.sized(rows);
        let out = CmpOut::Bool { vals, valid };
        if run_cmp(simd, ck, l, r, sel, out)?.is_none() {
            return Ok(false);
        }
        begin(dst, &DataType::Bool);
        store_bool(dst, &bufs.vals, &bufs.valid, rows)?;
        return Ok(true);
    }
    match arith_kind(op) {
        Some(kind) => arith(kind, l, r, rows, selection, simd, bufs, dst),
        None => Ok(false),
    }
}

/// Evaluate the unary operator `op` over the column `src` into `dst`: negation through the
/// arithmetic primitives, `IS NULL` and `IS NOT NULL` as word operations over the validity and
/// the active rows. `Ok(false)` for every other operator and type.
#[allow(clippy::too_many_arguments)]
pub(super) fn unary(
    op: UnaryOp,
    src: &ColumnVector,
    rows: usize,
    selection: &SelectionVector,
    active: Option<&[u64]>,
    simd: &SimdTable,
    bufs: &mut PrimBufs,
    dst: &mut ColumnVector,
) -> Result<bool> {
    match op {
        UnaryOp::Neg => match Side::of_col(src, rows) {
            Some(side @ Side::Int(..)) => arith(
                ArithKind::Neg,
                side,
                Side::Int(NumIn::Scalar(0), false),
                rows,
                selection,
                simd,
                bufs,
                dst,
            ),
            Some(side @ Side::Flt(_)) => arith(
                ArithKind::Neg,
                side,
                Side::Flt(NumIn::Scalar(0.0)),
                rows,
                selection,
                simd,
                bufs,
                dst,
            ),
            _ => Ok(false),
        },
        UnaryOp::IsNull | UnaryOp::IsNotNull => {
            // A JSON cell can hold a JSON null while valid, so only validity answers elsewhere.
            if matches!(src.data, ColumnData::Json(_))
                || (src.validity.len() < rows && !src.validity.is_all_valid())
            {
                return Ok(false);
            }
            let want_null = matches!(op, UnaryOp::IsNull);
            let (vals, valid) = bufs.sized(rows);
            for (w, (v, n)) in vals.iter_mut().zip(valid.iter_mut()).enumerate() {
                let act = match active {
                    Some(a) => a.get(w).copied().unwrap_or(0),
                    None => tail_mask(rows, w),
                };
                let ok = src.validity.word(w);
                *v = if want_null { !ok & act } else { ok & act };
                *n = act;
            }
            begin(dst, &DataType::Bool);
            store_bool(dst, &bufs.vals, &bufs.valid, rows)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// A column of the chunk as an argument of the dialect's vector compare, in place; `None` for a
/// type the vector form cannot borrow (Bool is one byte per row until its bits land) or a
/// validity shorter than `rows`.
fn col_ref(c: &ColumnVector, rows: usize) -> Option<ColRef<'_>> {
    let valid = bits_of(&c.validity, rows)?;
    Some(match &c.data {
        ColumnData::Int64(v) => ColRef::Int64(v.get(..rows)?, valid),
        ColumnData::Timestamp(v) => ColRef::Timestamp(v.get(..rows)?, valid),
        ColumnData::Float64(v) => ColRef::Float64(v.get(..rows)?, valid),
        ColumnData::String(v) => ColRef::Str(v.get(..rows)?, valid),
        ColumnData::Bytes(v) => ColRef::Bytes(v.get(..rows)?, valid),
        _ => return None,
    })
}

/// A column as an argument of [`dialect_binary`].
pub(super) fn col_arg(c: &ColumnVector, rows: usize) -> Option<ArgVec<'_>> {
    col_ref(c, rows).map(ArgVec::Col)
}

/// An operand as an argument of [`dialect_binary`].
pub(super) fn operand_arg<'a>(o: &Operand<'a>, rows: usize) -> Option<ArgVec<'a>> {
    match o {
        Operand::Col(c) | Operand::Reg(c) => col_arg(c, rows),
        Operand::Param(a, _) => Some(ArgVec::Param(a.value)),
    }
}

/// Evaluate a compare `l op r` through the dialect's own order, once per chunk
/// ([`Dialect::compare_vec`] and [`Dialect::equals_vec`]), for operands whose type the dialect
/// does not order as the engine does. `Ok(false)` for an operator that is not a compare and for
/// operands the vector form cannot borrow: `dst` is then untouched.
#[allow(clippy::too_many_arguments)]
pub(super) fn dialect_binary(
    a: Option<ArgVec<'_>>,
    op: BinaryOp,
    b: Option<ArgVec<'_>>,
    rows: usize,
    selection: &SelectionVector,
    dialect: &dyn Dialect,
    bufs: &mut PrimBufs,
    dst: &mut ColumnVector,
) -> Result<bool> {
    let (Some(a), Some(b)) = (a, b) else {
        return Ok(false);
    };
    let Some(ck) = op_to_cmp_kind(op) else {
        return Ok(false);
    };
    let sel = sel_of(selection, rows);
    let words = rows.div_ceil(64);
    bufs.vals.clear();
    bufs.vals.resize(words, 0);
    bufs.valid.clear();
    bufs.valid.resize(words, 0);
    let set = |vals: &mut [u64], valid: &mut [u64], row: usize, hit: bool| {
        valid[row / 64] |= 1u64 << (row % 64);
        vals[row / 64] |= u64::from(hit) << (row % 64);
    };
    if matches!(ck, CmpKind::Eq | CmpKind::Ne) {
        let strict = matches!(op, BinaryOp::StrictEq | BinaryOp::StrictNe);
        bufs.eq_out.clear();
        bufs.eq_out.resize(rows, None);
        dialect.equals_vec(&a, &b, !strict, sel, &mut bufs.scalar, &mut bufs.eq_out)?;
        for (row, v) in bufs.eq_out.iter().enumerate() {
            if let Some(eq) = *v {
                set(
                    &mut bufs.vals,
                    &mut bufs.valid,
                    row,
                    eq == (ck == CmpKind::Eq),
                );
            }
        }
    } else {
        bufs.cmp_out.clear();
        bufs.cmp_out.resize(rows, None);
        dialect.compare_vec(&a, &b, sel, &mut bufs.scalar, &mut bufs.cmp_out)?;
        for (row, v) in bufs.cmp_out.iter().enumerate() {
            if let Some(o) = *v {
                let hit = match ck {
                    CmpKind::Lt => o.is_lt(),
                    CmpKind::Le => o.is_le(),
                    CmpKind::Gt => o.is_gt(),
                    _ => o.is_ge(),
                };
                set(&mut bufs.vals, &mut bufs.valid, row, hit);
            }
        }
    }
    begin(dst, &DataType::Bool);
    store_bool(dst, &bufs.vals, &bufs.valid, rows)?;
    Ok(true)
}

/// Evaluate `src LIKE pattern` over a String column into `dst` as a Bool column: a row is NULL
/// where it is not selected or the value is NULL. `Ok(false)` when `src` is not a String column
/// the primitive can read: `dst` is then untouched.
#[allow(clippy::too_many_arguments)]
pub(super) fn like(
    src: &ColumnVector,
    shape: LikeShape,
    piece: &[u8],
    rows: usize,
    selection: &SelectionVector,
    simd: &SimdTable,
    bufs: &mut PrimBufs,
    dst: &mut ColumnVector,
) -> Result<bool> {
    let Some(Side::Str(hay, false)) = Side::of_col(src, rows) else {
        return Ok(false);
    };
    let (vals, valid) = bufs.sized(rows);
    simd.like(
        shape,
        hay,
        piece,
        sel_of(selection, rows),
        CmpOut::Bool { vals, valid },
    )?;
    begin(dst, &DataType::Bool);
    store_bool(dst, &bufs.vals, &bufs.valid, rows)?;
    Ok(true)
}

/// Evaluate `src IN list` over a column into `dst` as a Bool column through the list's table: a
/// row is NULL where it is not selected, the value is NULL, or it is not found and the list holds
/// a NULL. `tbl` is [`PreparedInList::probe_table`] of `src`. `Ok(false)` when `src` is not a
/// column the primitive can read: `dst` is then untouched.
#[allow(clippy::too_many_arguments)]
pub(super) fn in_probe(
    tbl: &InTable,
    has_null: bool,
    src: &ColumnVector,
    rows: usize,
    selection: &SelectionVector,
    simd: &SimdTable,
    bufs: &mut PrimBufs,
    dst: &mut ColumnVector,
) -> Result<bool> {
    let Some(side) = Side::of_col(src, rows) else {
        return Ok(false);
    };
    let sel = sel_of(selection, rows);
    let (vals, valid) = bufs.sized(rows);
    let out = CmpOut::Bool { vals, valid };
    match side {
        Side::Int(NumIn::Col(v, bits), _) => simd.in_i64(tbl, has_null, v, bits, sel, out)?,
        Side::Flt(NumIn::Col(v, bits)) => simd.in_f64(tbl, has_null, v, bits, sel, out)?,
        Side::Str(NumIn::Col(v, bits), _) => simd.in_view(tbl, has_null, v, bits, sel, out)?,
        _ => return Ok(false),
    };
    begin(dst, &DataType::Bool);
    store_bool(dst, &bufs.vals, &bufs.valid, rows)?;
    Ok(true)
}

/// Cast an Int64 column to Float64 into `dst`, a row being NULL where it is not selected or the
/// value is NULL. `Ok(false)` when `src` is not an Int64 column the primitive can read: `dst` is
/// then untouched.
pub(super) fn cast_int_to_float(
    src: &ColumnVector,
    rows: usize,
    selection: &SelectionVector,
    simd: &SimdTable,
    bufs: &mut PrimBufs,
    dst: &mut ColumnVector,
) -> Result<bool> {
    let (ColumnData::Int64(_), Some(Side::Int(NumIn::Col(vals, bits), _))) =
        (&src.data, Side::of_col(src, rows))
    else {
        return Ok(false);
    };
    begin(dst, &DataType::Float64);
    let ColumnData::Float64(out) = &mut dst.data else {
        return Err(not_covered("Float64 result"));
    };
    let out = out.owned_mut();
    out.clear();
    out.resize(rows, 0.0);
    let (_, valid) = bufs.sized(rows);
    simd.cast_i64_f64(vals, bits, sel_of(selection, rows), out, valid)?;
    dst.validity.set_from_words(&bufs.valid, rows);
    Ok(true)
}

/// The rows of word `w` that lie below `rows`.
#[inline]
fn tail_mask(rows: usize, w: usize) -> u64 {
    let rem = rows - w * 64;
    if rem >= 64 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

/// Keep the rows of `selection` where `a ck b` holds, writing the survivors back into
/// `selection` in `form`. `Ok(false)` when the sides are not of one numeric kind: the selection
/// is then untouched.
#[allow(clippy::too_many_arguments)]
pub(super) fn filter(
    a: Side<'_>,
    ck: CmpKind,
    b: Side<'_>,
    rows: usize,
    selection: &mut SelectionVector,
    form: Form,
    simd: &SimdTable,
    scratch: &mut FilterScratch,
) -> Result<bool> {
    let kept = {
        let sel = sel_of(selection, rows);
        match form {
            Form::Idx => {
                scratch.indices.clear();
                scratch.indices.resize(rows, 0);
                let out = CmpOut::Filter(SelOut::Idx(&mut scratch.indices));
                run_cmp(simd, ck, a, b, sel, out)?
            }
            Form::Bits => {
                scratch.bitmap_words.clear();
                scratch.bitmap_words.resize(rows.div_ceil(64), 0);
                let out = CmpOut::Filter(SelOut::Bits(&mut scratch.bitmap_words));
                run_cmp(simd, ck, a, b, sel, out)?
            }
        }
    };
    let Some(kept) = kept else {
        return Ok(false);
    };
    match form {
        Form::Idx => {
            let idx = scratch
                .indices
                .get(..kept)
                .ok_or_else(|| not_covered("filter"))?;
            selection.set_indices(idx);
        }
        Form::Bits => selection.set_from_bitmap(&scratch.bitmap_words, rows),
    }
    Ok(true)
}
