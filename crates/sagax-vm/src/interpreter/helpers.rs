//! Helper kernels, SIMD/bitmap fused paths, and arena-backed expression evaluation.

use std::borrow::Cow;

use sagax_core::types::canon_f64_cmp;
use sagax_core::{DataType, Dialect, ParamValue, Result, SagaxError, ScalarValue};
use sagax_data::vector::ColumnData;
use sagax_data::{
    ChunkArena, ColumnVector, DEFAULT_CHUNK_CAP, DataChunk, SelectionMode, SelectionVector,
    StringView,
};
use sagax_plan::BinaryOp;
use sagax_plan::reference::eval_binary_non_null;
use sagax_simd::{CmpKind, SimdTable};

use super::args::{Arg, Args};
use super::eval_expr_chunk_in_arena;
use super::pool::{Operand, begin};
use super::prepared::FilterScratch;
use super::scalar_ops::{col_scalar, view_cmp_scalar};
use crate::bytecode::{ExprCode, RegInst};
use crate::state::{ExecutionKnobs, NativeHooks};

/// Lightweight zero-copy view over a chunk's columns paired with a custom [`SelectionVector`].
pub(super) struct EvalView<'a> {
    pub(super) columns: &'a [ColumnVector],
    pub(super) row_count: usize,
    pub(super) selection: &'a SelectionVector,
}

impl<'a> EvalView<'a> {
    #[inline]
    pub(super) fn from_chunk(chunk: &'a DataChunk) -> Self {
        Self {
            columns: &chunk.columns,
            row_count: chunk.row_count,
            selection: &chunk.selection,
        }
    }

    #[inline]
    pub(super) fn with_selection(&self, selection: &'a SelectionVector) -> Self {
        Self {
            columns: self.columns,
            row_count: self.row_count,
            selection,
        }
    }
}

/// Evaluate `expr`, interning every long string/byte view (loaded or computed) into `target_arena`
/// so the returned [`ColumnVector`] never borrows from the source chunk's arena.
pub fn eval_expr_into_arena(
    expr: &ExprCode,
    chunk: &DataChunk,
    params: &[ParamValue<'_>],
    dialect: &dyn Dialect,
    simd: &SimdTable,
    target_arena: &mut ChunkArena,
) -> Result<ColumnVector> {
    eval_expr_chunk_in_arena(expr, chunk, params, dialect, simd, target_arena, true)
}

/// Build an O(1)-lookup active-row bitmap when `selection` is non-flat (or truncated).
///
/// Returns `None` when every row in `0..row_count` is active (flat selection).
#[inline]
pub(super) fn prepare_active_bitmap<'a>(
    selection: &SelectionVector,
    row_count: usize,
    buf: &'a mut Vec<u64>,
) -> Option<&'a [u64]> {
    if selection.is_flat() && selection.len() >= row_count {
        None
    } else {
        selection.to_bitmap(row_count, buf);
        Some(buf.as_slice())
    }
}

/// Check if `row` is active using a prebuilt bitmap (`None` means all rows `0..row_count` active).
#[inline]
pub(super) fn is_row_active(bitmap: Option<&[u64]>, row_count: usize, row: usize) -> bool {
    match bitmap {
        None => row < row_count,
        Some(words) => {
            row < row_count
                && words
                    .get(row >> 6)
                    .is_some_and(|w| ((*w) >> (row & 63)) & 1 != 0)
        }
    }
}

/// Clone `col`, copying any non-inline [`StringView`]s into `arena` so `col` outlives its source.
pub(super) fn clone_reintern_views(
    col: &ColumnVector,
    arena: &mut ChunkArena,
) -> Result<ColumnVector> {
    Ok(match &col.data {
        ColumnData::String(views) => ColumnVector {
            data_type: col.data_type.clone(),
            validity: col.validity.clone(),
            data: ColumnData::String(copy_views(views, arena)?),
        },
        ColumnData::Bytes(views) => ColumnVector {
            data_type: col.data_type.clone(),
            validity: col.validity.clone(),
            data: ColumnData::Bytes(copy_views(views, arena)?),
        },
        ColumnData::List {
            offsets,
            child,
            elem_type,
        } => ColumnVector {
            data_type: col.data_type.clone(),
            validity: col.validity.clone(),
            data: ColumnData::List {
                offsets: offsets.clone(),
                child: Box::new(clone_reintern_views(child, arena)?),
                elem_type: elem_type.clone(),
            },
        },
        _ => col.clone(),
    })
}

fn copy_views(views: &[StringView], arena: &mut ChunkArena) -> Result<Vec<StringView>> {
    views
        .iter()
        .map(|v| {
            if v.is_inline() {
                Ok(*v)
            } else {
                arena.view(unsafe { v.as_bytes() })
            }
        })
        .collect()
}

#[inline]
pub(super) fn try_eval_native_multi_filter(
    op_index: u16,
    predicates: &[ExprCode],
    chunk: &mut DataChunk,
    params: Args<'_>,
    native: &NativeHooks,
    scratch: &mut FilterScratch,
) -> bool {
    let Some(f) = native.multi_filter else {
        return false;
    };
    if native.multi_filter_op != Some(op_index)
        || !chunk.selection.is_flat()
        || chunk.row_count == 0
        || chunk.row_count > DEFAULT_CHUNK_CAP
        || chunk.columns.len() > 32
        || params.len() > 32
        || predicates.is_empty()
    {
        return false;
    }

    for pred in predicates {
        let [RegInst::FusedColCmpParam { col, op, param, .. }] = pred.insts.as_slice() else {
            return false;
        };
        let Some(c) = chunk.columns.get(*col as usize) else {
            return false;
        };
        let Some(p) = params.get(*param as usize) else {
            return false;
        };
        if matches!(p, ParamValue::Null) {
            return false;
        }
        let type_ok = matches!(
            (&c.data, p),
            (
                ColumnData::Int64(_) | ColumnData::Timestamp(_),
                ParamValue::Int64(_) | ParamValue::Timestamp(_)
            ) | (ColumnData::Float64(_), ParamValue::Float64(_))
                | (ColumnData::Bool(_), ParamValue::Bool(_))
                | (ColumnData::String(_), ParamValue::String(_))
        );
        if !type_ok {
            return false;
        }
        if !matches!(
            op,
            BinaryOp::Eq
                | BinaryOp::StrictEq
                | BinaryOp::Ne
                | BinaryOp::StrictNe
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
        ) {
            return false;
        }
    }

    let mut col_ptrs = [core::ptr::null::<u8>(); 32];
    let mut valids = [[0usize; 2]; 32];
    for (i, c) in chunk.columns.iter().enumerate() {
        col_ptrs[i] = match &c.data {
            ColumnData::Int64(v) | ColumnData::Timestamp(v) => v.as_ptr().cast::<u8>(),
            ColumnData::Float64(v) => v.as_ptr().cast::<u8>(),
            ColumnData::Bool(v) => v.as_ptr(),
            ColumnData::String(v) => v.as_ptr().cast::<u8>(),
            _ => core::ptr::null(),
        };
        let (bytes, bit_off) = c.validity.abi();
        valids[i] = [bytes as usize, bit_off as usize];
    }
    let mut sv_params = [StringView::EMPTY; 32];
    let mut param_words = [0u64; 32];
    for i in 0..params.len() {
        param_words[i] = match params.value(i) {
            ParamValue::Int64(v) | ParamValue::Timestamp(v) => v as u64,
            ParamValue::Float64(v) => v.to_bits(),
            ParamValue::Bool(b) => u64::from(b),
            ParamValue::String(s) => {
                // SAFETY: `params` outlives the native call directly below.
                sv_params[i] = unsafe { StringView::from_borrowed(s.as_bytes()) };
                (&raw const sv_params[i]) as u64
            }
            _ => 0,
        };
    }
    scratch.native_mask.resize(chunk.row_count, 0);
    // SAFETY: `abi()` of every column covers `bit_offset + row_count` bits (`lend` copies a
    // buffer too short for its window), so the kernel's byte reads stay inside the validity bytes.
    let rc = unsafe {
        f(
            native.helpers_ptr,
            col_ptrs.as_ptr(),
            valids.as_ptr(),
            chunk.row_count,
            param_words.as_ptr(),
            scratch.native_mask.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return false;
    }

    scratch.indices.clear();
    for (row, &keep) in scratch.native_mask[..chunk.row_count].iter().enumerate() {
        if keep != 0 {
            scratch.indices.push(row as u16);
        }
    }
    chunk.selection.set_indices(&scratch.indices);
    true
}

#[inline]
pub(super) fn op_to_cmp_kind(op: BinaryOp) -> Option<CmpKind> {
    match op {
        BinaryOp::Eq | BinaryOp::StrictEq => Some(CmpKind::Eq),
        BinaryOp::Ne | BinaryOp::StrictNe => Some(CmpKind::Ne),
        BinaryOp::Lt => Some(CmpKind::Lt),
        BinaryOp::Le => Some(CmpKind::Le),
        BinaryOp::Gt => Some(CmpKind::Gt),
        BinaryOp::Ge => Some(CmpKind::Ge),
        _ => None,
    }
}

#[inline]
pub(super) fn should_use_bitmap(knobs: &ExecutionKnobs, active: usize, domain_len: usize) -> bool {
    let ratio = active as f64 / domain_len.max(1) as f64;
    (knobs.bitmap_threshold < 1.0 || knobs.selection_mode == SelectionMode::Bitmap)
        && ratio >= knobs.bitmap_threshold
}

pub(super) fn commit_bitmap_selection(
    words: &[u64],
    domain_len: usize,
    knobs: &ExecutionKnobs,
    selection: &mut SelectionVector,
    scratch_idx: &mut Vec<u16>,
) {
    let mut hits = 0usize;
    let total_words = domain_len.div_ceil(64);
    for (w_idx, &word) in words.iter().take(total_words).enumerate() {
        let valid_bits = if w_idx + 1 == total_words && !domain_len.is_multiple_of(64) {
            word & ((1u64 << (domain_len % 64)) - 1)
        } else {
            word
        };
        hits += valid_bits.count_ones() as usize;
    }
    if hits > 0 && should_use_bitmap(knobs, hits, domain_len) {
        selection.set_from_bitmap(words, domain_len);
        return;
    }
    unpack_bitmap_indices(words, domain_len, scratch_idx);
    selection.set_indices(scratch_idx);
}

pub(super) fn unpack_bitmap_indices(words: &[u64], domain_len: usize, out: &mut Vec<u16>) {
    out.clear();
    for (w_idx, &word) in words.iter().enumerate() {
        let mut w = word;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            let row = w_idx * 64 + bit;
            if row < domain_len {
                out.push(row as u16);
            }
            w &= w - 1;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_eval_fused_filter_in_place(
    col: &ColumnVector,
    op: BinaryOp,
    param: ParamValue<'_>,
    domain_len: usize,
    selection: &mut SelectionVector,
    knobs: &ExecutionKnobs,
    simd: &SimdTable,
    scratch: &mut FilterScratch,
) -> bool {
    let Some(ck) = op_to_cmp_kind(op) else {
        return false;
    };

    // In SQL/ReferenceEvaluator, any comparison against Null returns Null (drops row in Filter).
    if matches!(param, ParamValue::Null) || matches!(col.data, ColumnData::Null) {
        selection.set_indices(&[]);
        return true;
    }

    // A bits selection that stays below the bitmap threshold runs the indexed kernels.
    if selection.is_bitmap() && !should_use_bitmap(knobs, selection.len(), domain_len) {
        selection.ensure_indices();
    }

    match (&col.data, param) {
        (
            ColumnData::Int64(vals) | ColumnData::Timestamp(vals),
            ParamValue::Int64(p) | ParamValue::Timestamp(p),
        ) => {
            let n = domain_len.min(vals.len());
            if col.validity.is_all_valid() {
                if selection.is_flat() && should_use_bitmap(knobs, selection.len(), n) {
                    let words = n.div_ceil(64);
                    scratch.bitmap_words.resize(words, 0);
                    (simd.filter_i64_param_bitmap)(&vals[..n], ck, p, &mut scratch.bitmap_words);
                    commit_bitmap_selection(
                        &scratch.bitmap_words,
                        n,
                        knobs,
                        selection,
                        &mut scratch.indices,
                    );
                } else if selection.is_flat() {
                    (simd.filter_i64_param)(&vals[..n], ck, p, &mut scratch.indices);
                    selection.set_indices(&scratch.indices);
                } else if selection.is_bitmap() && should_use_bitmap(knobs, selection.len(), n) {
                    let words = n.div_ceil(64);
                    scratch.bitmap_words.resize(words, 0);
                    (simd.filter_i64_param_bitmap)(&vals[..n], ck, p, &mut scratch.bitmap_words);
                    if let Some(prev) = selection.bitmap_words() {
                        (simd.bitmap_and)(
                            &mut scratch.bitmap_words[..prev.len().min(words)],
                            &prev[..prev.len().min(words)],
                        );
                    }
                    commit_bitmap_selection(
                        &scratch.bitmap_words,
                        n,
                        knobs,
                        selection,
                        &mut scratch.indices,
                    );
                } else if let Some(sel) = selection.indices() {
                    (simd.filter_i64_selected)(&vals[..n], sel, ck, p, &mut scratch.indices);
                    selection.set_indices(&scratch.indices);
                } else {
                    selection.filter_in_place(|row| cmp_i64_val(vals[row], p, ck));
                }
            } else {
                selection.filter_in_place(|row| {
                    col.validity.is_valid(row) && cmp_i64_val(vals[row], p, ck)
                });
            }
            true
        }
        (ColumnData::Float64(vals), ParamValue::Float64(p)) => {
            let n = domain_len.min(vals.len());
            if col.validity.is_all_valid() {
                if selection.is_flat() && should_use_bitmap(knobs, selection.len(), n) {
                    let words = n.div_ceil(64);
                    scratch.bitmap_words.resize(words, 0);
                    (simd.filter_f64_param_bitmap)(&vals[..n], ck, p, &mut scratch.bitmap_words);
                    commit_bitmap_selection(
                        &scratch.bitmap_words,
                        n,
                        knobs,
                        selection,
                        &mut scratch.indices,
                    );
                } else if selection.is_flat() {
                    (simd.filter_f64_param)(&vals[..n], ck, p, &mut scratch.indices);
                    selection.set_indices(&scratch.indices);
                } else if selection.is_bitmap() && should_use_bitmap(knobs, selection.len(), n) {
                    let words = n.div_ceil(64);
                    scratch.bitmap_words.resize(words, 0);
                    (simd.filter_f64_param_bitmap)(&vals[..n], ck, p, &mut scratch.bitmap_words);
                    if let Some(prev) = selection.bitmap_words() {
                        (simd.bitmap_and)(
                            &mut scratch.bitmap_words[..prev.len().min(words)],
                            &prev[..prev.len().min(words)],
                        );
                    }
                    commit_bitmap_selection(
                        &scratch.bitmap_words,
                        n,
                        knobs,
                        selection,
                        &mut scratch.indices,
                    );
                } else if let Some(sel) = selection.indices() {
                    (simd.filter_f64_selected)(&vals[..n], sel, ck, p, &mut scratch.indices);
                    selection.set_indices(&scratch.indices);
                } else {
                    selection.filter_in_place(|row| cmp_ordering(canon_f64_cmp(vals[row], p), ck));
                }
            } else {
                selection.filter_in_place(|row| {
                    col.validity.is_valid(row) && cmp_ordering(canon_f64_cmp(vals[row], p), ck)
                });
            }
            true
        }
        (ColumnData::Bool(vals), ParamValue::Bool(p)) => {
            let pb = u8::from(p);
            selection.filter_in_place(|row| {
                col.validity.is_valid(row) && cmp_ordering(vals[row].cmp(&pb), ck)
            });
            true
        }
        (ColumnData::String(views) | ColumnData::Bytes(views), ParamValue::String(s)) => {
            let pview = unsafe { StringView::from_borrowed(s.as_bytes()) };
            selection.filter_in_place(|row| {
                col.validity.is_valid(row) && unsafe { eval_view_cmp(&views[row], &pview, op) }
            });
            true
        }
        (ColumnData::String(views) | ColumnData::Bytes(views), ParamValue::Bytes(b)) => {
            let pview = unsafe { StringView::from_borrowed(b) };
            selection.filter_in_place(|row| {
                col.validity.is_valid(row) && unsafe { eval_view_cmp(&views[row], &pview, op) }
            });
            true
        }
        _ => false,
    }
}

#[inline]
fn cmp_i64_val(a: i64, b: i64, ck: CmpKind) -> bool {
    match ck {
        CmpKind::Eq => a == b,
        CmpKind::Ne => a != b,
        CmpKind::Lt => a < b,
        CmpKind::Le => a <= b,
        CmpKind::Gt => a > b,
        CmpKind::Ge => a >= b,
    }
}

#[inline]
fn cmp_ordering(ord: core::cmp::Ordering, ck: CmpKind) -> bool {
    match ck {
        CmpKind::Eq => ord == core::cmp::Ordering::Equal,
        CmpKind::Ne => ord != core::cmp::Ordering::Equal,
        CmpKind::Lt => ord == core::cmp::Ordering::Less,
        CmpKind::Le => ord != core::cmp::Ordering::Greater,
        CmpKind::Gt => ord == core::cmp::Ordering::Greater,
        CmpKind::Ge => ord != core::cmp::Ordering::Less,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_fused_col_cmp_param(
    col: &ColumnVector,
    op: BinaryOp,
    arg: Arg<'_>,
    view: &EvalView<'_>,
    active_bmp: Option<&[u64]>,
    dialect: &dyn Dialect,
    simd: &SimdTable,
    arena: &mut ChunkArena,
    matched: &mut Vec<u16>,
    dst: &mut ColumnVector,
) -> Result<()> {
    let row_count = view.row_count;
    begin(dst, &DataType::Bool);
    let cmp_kind = op_to_cmp_kind(op);
    let param = arg.value;

    if matches!(param, ParamValue::Null) {
        dst.pad_nulls_to(row_count);
        return Ok(());
    }

    match (&col.data, param, cmp_kind) {
        (
            ColumnData::Int64(vals) | ColumnData::Timestamp(vals),
            ParamValue::Int64(p) | ParamValue::Timestamp(p),
            Some(ck),
        ) if col.validity.is_all_valid() && view.selection.is_flat() => {
            matched.clear();
            (simd.filter_i64_param)(&vals[..row_count.min(vals.len())], ck, p, matched);
            fill_matched(dst, matched, row_count)
        }
        (ColumnData::Float64(vals), ParamValue::Float64(p), Some(ck))
            if col.validity.is_all_valid() && view.selection.is_flat() =>
        {
            matched.clear();
            (simd.filter_f64_param)(&vals[..row_count.min(vals.len())], ck, p, matched);
            fill_matched(dst, matched, row_count)
        }
        (ColumnData::String(views) | ColumnData::Bytes(views), ParamValue::String(s), _)
            if is_view_cmp_op(op) =>
        {
            eval_fused_view_cmp(col, views, s.as_bytes(), op, dst);
            Ok(())
        }
        (ColumnData::String(views) | ColumnData::Bytes(views), ParamValue::Bytes(b), _)
            if is_view_cmp_op(op) =>
        {
            eval_fused_view_cmp(col, views, b, op, dst);
            Ok(())
        }
        _ => {
            let pv = arg.scalar();
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row) || !col.validity.is_valid(row) {
                    dst.push_null();
                    continue;
                }
                let lv = unsafe { col.get_scalar(row) };
                let v = eval_binary_non_null(dialect, op, &lv, &pv)?;
                dst.push_scalar(&v, arena)?;
            }
            Ok(())
        }
    }
}

/// Write a Bool result of `row_count` rows that is true at `matched` and valid everywhere.
fn fill_matched(dst: &mut ColumnVector, matched: &[u16], row_count: usize) -> Result<()> {
    let ColumnData::Bool(d) = &mut dst.data else {
        return Err(SagaxError::Execution(
            "comparison result column is not Bool".to_owned(),
        ));
    };
    d.clear();
    d.resize(row_count, 0);
    for &idx in matched {
        d[idx as usize] = 1;
    }
    dst.validity.clear();
    dst.validity.resize(row_count, true);
    Ok(())
}

/// Fill a flat all-valid Bool result with the rows `matched` marks.
fn finish_cmp(dst: &mut ColumnVector, matched: &[u16], row_count: usize) -> Result<()> {
    begin(dst, &DataType::Bool);
    fill_matched(dst, matched, row_count)
}

/// Evaluate `l op r` into `dst`. A scalar operand is read in place, never broadcast.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_binary_into(
    l: Operand<'_>,
    op: BinaryOp,
    r: Operand<'_>,
    view: &EvalView<'_>,
    active_bmp: Option<&[u64]>,
    dialect: &dyn Dialect,
    simd: &SimdTable,
    arena: &mut ChunkArena,
    matched: &mut Vec<u16>,
    dst: &mut ColumnVector,
) -> Result<()> {
    let row_count = view.row_count;
    let all_active = view.selection.is_flat();
    let full = all_active && view.selection.len() >= row_count;

    if let (Some(l), Some(r)) = (l.vector(), r.vector()) {
        let flat_all_valid = l.validity.is_all_valid() && r.validity.is_all_valid() && all_active;

        // Checked i64 SIMD arithmetic path for flat all-valid chunks.
        if flat_all_valid
            && let (ColumnData::Int64(la), ColumnData::Int64(rb)) = (&l.data, &r.data)
            && matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul)
        {
            begin(dst, &DataType::Int64);
            let ColumnData::Int64(out) = &mut dst.data else {
                return Err(SagaxError::Execution(
                    "arithmetic result column is not Int64".to_owned(),
                ));
            };
            let out = out.owned_mut();
            out.resize(row_count, 0);
            match op {
                BinaryOp::Add => (simd.checked_add_i64)(&la[..row_count], &rb[..row_count], out)?,
                BinaryOp::Sub => (simd.checked_sub_i64)(&la[..row_count], &rb[..row_count], out)?,
                BinaryOp::Mul => (simd.checked_mul_i64)(&la[..row_count], &rb[..row_count], out)?,
                _ => {}
            }
            dst.validity.resize(row_count, true);
            return Ok(());
        }

        // Float64 SIMD arithmetic path for flat all-valid chunks.
        if flat_all_valid
            && let (ColumnData::Float64(la), ColumnData::Float64(rb)) = (&l.data, &r.data)
            && matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul)
        {
            begin(dst, &DataType::Float64);
            let ColumnData::Float64(out) = &mut dst.data else {
                return Err(SagaxError::Execution(
                    "arithmetic result column is not Float64".to_owned(),
                ));
            };
            let out = out.owned_mut();
            out.resize(row_count, 0.0);
            match op {
                BinaryOp::Add => (simd.add_f64)(&la[..row_count], &rb[..row_count], out),
                BinaryOp::Sub => (simd.sub_f64)(&la[..row_count], &rb[..row_count], out),
                BinaryOp::Mul => (simd.mul_f64)(&la[..row_count], &rb[..row_count], out),
                _ => {}
            }
            dst.validity.resize(row_count, true);
            return Ok(());
        }

        // SIMD column-vs-column comparison path for flat all-valid chunks.
        if flat_all_valid && let Some(ck) = op_to_cmp_kind(op) {
            match (&l.data, &r.data) {
                (
                    ColumnData::Int64(la) | ColumnData::Timestamp(la),
                    ColumnData::Int64(rb) | ColumnData::Timestamp(rb),
                ) => {
                    matched.clear();
                    (simd.filter_i64_col)(&la[..row_count], ck, &rb[..row_count], matched);
                    return finish_cmp(dst, matched, row_count);
                }
                (ColumnData::Float64(la), ColumnData::Float64(rb)) => {
                    matched.clear();
                    (simd.filter_f64_col)(&la[..row_count], ck, &rb[..row_count], matched);
                    return finish_cmp(dst, matched, row_count);
                }
                _ => {}
            }
        }

        // StringView column comparison fast path.
        if let (
            ColumnData::String(ls) | ColumnData::Bytes(ls),
            ColumnData::String(rs) | ColumnData::Bytes(rs),
        ) = (&l.data, &r.data)
            && is_view_cmp_op(op)
        {
            begin(dst, &DataType::Bool);
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row)
                    || !l.validity.is_valid(row)
                    || !r.validity.is_valid(row)
                {
                    dst.push_null();
                    continue;
                }
                let hit = unsafe { eval_view_cmp(&ls[row], &rs[row], op) };
                dst.push_scalar(&ScalarValue::Bool(hit), arena)?;
            }
            return Ok(());
        }
    } else if let Some((col, param, param_left)) = match (l, r) {
        (Operand::Param(p, _), other) => other.vector().map(|c| (c, p.value, true)),
        (other, Operand::Param(p, _)) => other.vector().map(|c| (c, p.value, false)),
        _ => None,
    } {
        if full
            && col.validity.is_all_valid()
            && col_scalar(col, param, param_left, op, row_count, dst)
        {
            return Ok(());
        }
        if is_view_cmp_op(op)
            && let (ColumnData::String(views) | ColumnData::Bytes(views), Some(pbytes)) = (
                &col.data,
                match param {
                    ParamValue::String(s) => Some(s.as_bytes()),
                    ParamValue::Bytes(b) => Some(b),
                    _ => None,
                },
            )
        {
            view_cmp_scalar(
                col, views, pbytes, param_left, op, active_bmp, row_count, dst,
            );
            return Ok(());
        }
    }

    let out_ty = match op {
        BinaryOp::And
        | BinaryOp::Or
        | BinaryOp::Eq
        | BinaryOp::Ne
        | BinaryOp::StrictEq
        | BinaryOp::StrictNe
        | BinaryOp::Lt
        | BinaryOp::Le
        | BinaryOp::Gt
        | BinaryOp::Ge => DataType::Bool,
        _ => {
            if *l.data_type() == DataType::Float64 || *r.data_type() == DataType::Float64 {
                DataType::Float64
            } else {
                DataType::Int64
            }
        }
    };
    begin(dst, &out_ty);
    // An argument side is resolved once, not per row.
    let lp = match l {
        Operand::Param(a, _) => Some(a.scalar()),
        _ => None,
    };
    let rp = match r {
        Operand::Param(a, _) => Some(a.scalar()),
        _ => None,
    };
    for row in 0..row_count {
        if !is_row_active(active_bmp, row_count, row) {
            dst.push_null();
            continue;
        }
        let lv = lp.as_deref().map_or_else(|| l.at(row), Cow::Borrowed);
        let rv = rp.as_deref().map_or_else(|| r.at(row), Cow::Borrowed);
        match op {
            BinaryOp::And => {
                if matches!(*lv, ScalarValue::Bool(false))
                    || matches!(*rv, ScalarValue::Bool(false))
                {
                    dst.push_scalar(&ScalarValue::Bool(false), arena)?;
                } else if matches!(*lv, ScalarValue::Bool(true))
                    && matches!(*rv, ScalarValue::Bool(true))
                {
                    dst.push_scalar(&ScalarValue::Bool(true), arena)?;
                } else {
                    dst.push_null();
                }
            }
            BinaryOp::Or => {
                if matches!(*lv, ScalarValue::Bool(true)) || matches!(*rv, ScalarValue::Bool(true))
                {
                    dst.push_scalar(&ScalarValue::Bool(true), arena)?;
                } else if matches!(*lv, ScalarValue::Bool(false))
                    && matches!(*rv, ScalarValue::Bool(false))
                {
                    dst.push_scalar(&ScalarValue::Bool(false), arena)?;
                } else {
                    dst.push_null();
                }
            }
            _ => {
                if lv.is_null() || rv.is_null() {
                    dst.push_null();
                } else {
                    let v = eval_binary_non_null(dialect, op, &lv, &rv)?;
                    dst.push_scalar(&v, arena)?;
                }
            }
        }
    }
    Ok(())
}

/// Copy `src` into `out` (rows and validity), reusing `out`'s buffers. Long views are interned
/// into `arena` when given, so the copy never borrows from the source chunk's arena.
pub(super) fn copy_column_into(
    src: &ColumnVector,
    out: &mut ColumnVector,
    arena: Option<&mut ChunkArena>,
) -> Result<()> {
    begin(out, &src.data_type);
    match (&src.data, &mut out.data) {
        (ColumnData::Bool(s), ColumnData::Bool(d)) => d.extend_from_slice(s),
        (ColumnData::Int64(s), ColumnData::Int64(d))
        | (ColumnData::Timestamp(s), ColumnData::Timestamp(d)) => {
            d.owned_mut().extend_from_slice(s)
        }
        (ColumnData::Float64(s), ColumnData::Float64(d)) => d.owned_mut().extend_from_slice(s),
        (ColumnData::String(s), ColumnData::String(d))
        | (ColumnData::Bytes(s), ColumnData::Bytes(d)) => match arena {
            Some(arena) => {
                d.reserve(s.len());
                for v in s {
                    d.push(if v.is_inline() {
                        *v
                    } else {
                        // SAFETY: the source chunk's backing memory is live during the copy.
                        arena.view(unsafe { v.as_bytes() })?
                    });
                }
            }
            None => d.extend_from_slice(s),
        },
        _ => {
            *out = match arena {
                Some(arena) => clone_reintern_views(src, arena)?,
                None => src.clone(),
            };
            return Ok(());
        }
    }
    out.validity.copy_from(&src.validity);
    Ok(())
}

/// Fill `out` with `row_count` copies of `val`.
pub(super) fn broadcast_into(
    val: &ScalarValue,
    ty: &DataType,
    row_count: usize,
    out: &mut ColumnVector,
    arena: &mut ChunkArena,
) -> Result<()> {
    begin(out, ty);
    for _ in 0..row_count {
        out.push_scalar(val, arena)?;
    }
    Ok(())
}

#[inline]
pub(super) fn is_view_cmp_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Eq
            | BinaryOp::StrictEq
            | BinaryOp::Ne
            | BinaryOp::StrictNe
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
    )
}

fn eval_fused_view_cmp(
    col: &ColumnVector,
    views: &[StringView],
    pbytes: &[u8],
    op: BinaryOp,
    out: &mut ColumnVector,
) {
    let pview = unsafe { StringView::from_borrowed(pbytes) };
    let ColumnData::Bool(dst) = &mut out.data else {
        unreachable!();
    };
    dst.reserve(views.len());
    for (row, view) in views.iter().enumerate() {
        if !col.validity.is_valid(row) {
            dst.push(0);
            out.validity.push(false);
        } else {
            let hit = unsafe { eval_view_cmp(view, &pview, op) };
            dst.push(u8::from(hit));
            out.validity.push(true);
        }
    }
}

/// # Safety
/// Both views must point at live backing memory for the duration of the call.
pub(super) unsafe fn eval_view_cmp(a: &StringView, b: &StringView, op: BinaryOp) -> bool {
    match op {
        BinaryOp::Eq | BinaryOp::StrictEq => unsafe { a.eq_bytes(b) },
        BinaryOp::Ne | BinaryOp::StrictNe => !unsafe { a.eq_bytes(b) },
        BinaryOp::Lt => (unsafe { a.cmp_bytes(b) }) == core::cmp::Ordering::Less,
        BinaryOp::Le => (unsafe { a.cmp_bytes(b) }) != core::cmp::Ordering::Greater,
        BinaryOp::Gt => (unsafe { a.cmp_bytes(b) }) == core::cmp::Ordering::Greater,
        BinaryOp::Ge => (unsafe { a.cmp_bytes(b) }) != core::cmp::Ordering::Less,
        _ => false,
    }
}
