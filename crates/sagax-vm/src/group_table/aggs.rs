//! The aggregates of the group table: the state each one keeps in a fixed region of the group's
//! row, the update over one chunk through the grouped primitives of `sagax-simd`, and the
//! finalize of a state into an output value.
//!
//! No `ScalarValue` is built on the update path. A state is plain words (`repr(C)`, no padding),
//! so a page's region is read as a slice of states; the grouped primitive gets that slice and the
//! slot of each row within the page.
//!
//! Sum by the input's planned type: Int64 keeps an exact `i128` total and a count and never
//! touches an `f64`; Float64 keeps the `f64` total in row order and a count; an input that can hold
//! both keeps the `i128` total of the Int64 values, the `f64` total of every value and whether a
//! Float64 was seen. Avg keeps the `f64` total in row order and a count, as the reference does.
//! Min and Max of Int64, Timestamp and Float64 under the engine's order use the primitives; under
//! a dialect whose order is not the engine's, and for Bool, each value is compared with the
//! current extreme through the dialect. Min and Max of String and Bytes keep a 16-byte extreme
//! region whose bytes live in the group's page ([`KeptStore::overwrite_bytes`]); Json, List,
//! Tuple and FixedVector keep their stored form there and decode it to compare. CountDistinct
//! keeps only a count here: the distinct (group, value) pairs live in a table of their own, and
//! each new pair adds one.

use core::cmp::Ordering;

use sagax_core::{DataType, Dialect, ParamValue, Result, SagaxError};
use sagax_data::kept::{EXTREME_WIDTH, KeptStore, RowAddr, RunMemory};
use sagax_data::{ChunkArena, ColumnData, ColumnVector, StringView};
use sagax_simd::SimdTable;
use sagax_simd::agg::{ExtF64, ExtI64, SumF64, SumInt, SumMixed};

use crate::hash_key::valid_bits;

/// What a Sum's input can hold.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SumInput {
    /// Only Int64 values.
    Int,
    /// Only Float64 values.
    Float,
    /// Int64 and Float64 values, in any chunk.
    Mixed,
}

/// The aggregate function.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AggOp {
    /// Count of the non-NULL values of the input, or of the rows when it has none.
    Count,
    /// Sum.
    Sum(SumInput),
    /// Arithmetic mean.
    Avg,
    /// Number of distinct non-NULL values of the input.
    CountDistinct,
    /// Smallest value under the dialect's order.
    Min,
    /// Largest value under the dialect's order.
    Max,
}

/// One aggregate of a group table.
#[derive(Clone, Debug)]
pub(crate) struct AggSpec {
    /// The function.
    pub(crate) op: AggOp,
    /// The chunk column it reads; `None` is `Count(*)`.
    pub(crate) col: Option<usize>,
    /// The type of that column (unused for `Count(*)`).
    pub(crate) ty: DataType,
}

/// A state stored in a region: plain words, every bit pattern a value.
///
/// # Safety
/// Implementors are `repr(C)` types made only of 8-byte integers and floats with no padding, whose
/// alignment is at most 8 (a region starts on an 8-byte boundary).
pub(super) unsafe trait Pod: Copy {}
// SAFETY: each is `repr(C)` over 8-byte words with no padding (`sagax-simd` states), or a word.
unsafe impl Pod for i64 {}
unsafe impl Pod for SumInt {}
unsafe impl Pod for SumF64 {}
unsafe impl Pod for SumMixed {}
unsafe impl Pod for ExtI64 {}
unsafe impl Pod for ExtF64 {}

fn misaligned() -> SagaxError {
    SagaxError::Execution("a group state region does not hold whole states".to_owned())
}

/// A region's bytes as states.
pub(super) fn states<S: Pod>(b: &[u8]) -> Result<&[S]> {
    // SAFETY: `S: Pod` (every bit pattern is a value); the prefix and suffix are checked empty.
    let (pre, mid, post) = unsafe { b.align_to::<S>() };
    if pre.is_empty() && post.is_empty() {
        Ok(mid)
    } else {
        Err(misaligned())
    }
}

/// A region's bytes as states, for writing.
pub(super) fn states_mut<S: Pod>(b: &mut [u8]) -> Result<&mut [S]> {
    // SAFETY: as in `states`.
    let (pre, mid, post) = unsafe { b.align_to_mut::<S>() };
    if pre.is_empty() && post.is_empty() {
        Ok(mid)
    } else {
        Err(misaligned())
    }
}

/// How a Min or Max compares.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Via {
    /// Not an extreme.
    None,
    /// The primitives: the engine's order over Int64, Timestamp or Float64.
    Prim,
    /// The dialect's `compare`, value by value.
    Dialect,
    /// A String extreme in an extreme region.
    Str,
    /// A Bytes extreme in an extreme region.
    Bytes,
    /// A Json, List, Tuple or FixedVector extreme, stored encoded in an extreme region.
    Nested,
}

/// An aggregate with the region that holds its state.
#[derive(Clone, Debug)]
pub(super) struct AggPlan {
    pub(super) spec: AggSpec,
    /// Kept column of the region.
    pub(super) region: usize,
    /// Bytes of one state.
    pub(super) width: usize,
    via: Via,
}

fn unsupported(what: &str) -> SagaxError {
    SagaxError::Execution(format!("the group table does not take {what}"))
}

impl AggPlan {
    /// The plan of `spec` with its state in kept column `region`, and the bytes of that state.
    pub(super) fn new(spec: AggSpec, region: usize, dialect: &dyn Dialect) -> Result<Self> {
        use core::mem::size_of;
        let ty = &spec.ty;
        let numeric = matches!(ty, DataType::Int64 | DataType::Float64 | DataType::Null);
        let (width, via) = match spec.op {
            AggOp::Count => (size_of::<i64>(), Via::None),
            AggOp::Sum(SumInput::Int) if matches!(ty, DataType::Int64 | DataType::Null) => {
                (size_of::<SumInt>(), Via::None)
            }
            AggOp::Sum(SumInput::Float) if matches!(ty, DataType::Float64 | DataType::Null) => {
                (size_of::<SumF64>(), Via::None)
            }
            AggOp::Sum(SumInput::Mixed) if numeric => (size_of::<SumMixed>(), Via::None),
            AggOp::Avg if numeric => (size_of::<SumF64>(), Via::None),
            AggOp::CountDistinct => (size_of::<i64>(), Via::None),
            AggOp::Min | AggOp::Max => match ty {
                DataType::String => (EXTREME_WIDTH, Via::Str),
                DataType::Bytes => (EXTREME_WIDTH, Via::Bytes),
                DataType::Json
                | DataType::List(_)
                | DataType::FixedVector(_)
                | DataType::Tuple(_) => (EXTREME_WIDTH, Via::Nested),
                _ => {
                    let prim = matches!(
                        ty,
                        DataType::Int64 | DataType::Float64 | DataType::Timestamp
                    ) && dialect.engine_order(ty);
                    (
                        size_of::<ExtI64>(),
                        if prim { Via::Prim } else { Via::Dialect },
                    )
                }
            },
            _ => return Err(unsupported("a Sum or Avg over a type that is not numeric")),
        };
        if spec.col.is_none() && spec.op != AggOp::Count {
            return Err(unsupported(
                "an aggregate with no input column other than Count",
            ));
        }
        Ok(Self {
            spec,
            region,
            width,
            via,
        })
    }

    /// The type of the output column.
    pub(super) fn out_type(&self) -> DataType {
        match self.spec.op {
            AggOp::Count | AggOp::CountDistinct => DataType::Int64,
            AggOp::Avg => DataType::Float64,
            AggOp::Sum(SumInput::Mixed) => DataType::Float64,
            AggOp::Sum(_) | AggOp::Min | AggOp::Max => self.spec.ty.clone(),
        }
    }
}

/// What an update needs besides the store.
pub(super) struct Ctx<'a> {
    pub(super) simd: &'a SimdTable,
    pub(super) dialect: &'a dyn Dialect,
    /// Rows of the chunk the primitives look at.
    pub(super) limit: usize,
}

fn short() -> SagaxError {
    SagaxError::Execution("an aggregate input has fewer rows than the chunk".to_owned())
}

fn wrong_input() -> SagaxError {
    SagaxError::Execution("an aggregate input does not match the type of its aggregate".to_owned())
}

fn empty_region() -> SagaxError {
    SagaxError::Execution("a group state region is empty".to_owned())
}

/// Run the grouped primitive `$g` (with `gids`) or the reduction primitive `$r` (without).
macro_rules! run {
    ($cx:expr, $g:ident, $r:ident, $vals:expr, $valid:expr, $sel:expr, $gids:expr, $st:expr) => {
        match $gids {
            Some(g) => ($cx.simd.agg.$g)($vals, $valid, $sel, g, $st),
            None => {
                let s = $st.first_mut().ok_or_else(empty_region)?;
                ($cx.simd.agg.$r)($vals, $valid, $sel, s);
                Ok(())
            }
        }
    };
}

/// Fold the rows of this chunk that `sel` names (`None`: rows `0..limit`) into the states of the
/// groups on `page`, `gids[row]` being the slot of a row's group in the page; with no `gids` the
/// one group is slot 0 (the reduction form).
///
/// A CountDistinct changes nothing here: its pairs are folded by the table, which adds one per new
/// pair. A String, Bytes or nested extreme may charge `mem` for a larger page.
///
/// # Safety
/// Every long view in `col` must have live backing memory.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn apply(
    plan: &AggPlan,
    cx: &Ctx<'_>,
    col: Option<&ColumnVector>,
    store: &mut KeptStore,
    mem: &mut RunMemory,
    page: usize,
    sel: Option<&[u16]>,
    gids: Option<&[u32]>,
) -> Result<()> {
    let limit = cx.limit;
    if plan.spec.op == AggOp::CountDistinct {
        return Ok(());
    }
    if let Some(c) = col
        && matches!(c.data, ColumnData::Null)
    {
        // A column of nothing but NULL adds no value to any aggregate.
        return Ok(());
    }
    if matches!(plan.via, Via::Str | Via::Bytes | Via::Nested) {
        let c = col.ok_or_else(wrong_input)?;
        // SAFETY: forwarded from this function's contract.
        return unsafe { extremes_in_pages(plan, cx, c, (store, mem), page, sel, gids) };
    }
    let valid = col.and_then(|c| valid_bits(&c.validity, limit));
    let bytes = store.region_mut(page, plan.region)?;
    match plan.spec.op {
        AggOp::CountDistinct => Ok(()),
        AggOp::Count => {
            let st = states_mut::<i64>(bytes)?;
            match gids {
                Some(g) => (cx.simd.agg.count_grouped)(limit, valid, sel, g, st),
                None => {
                    (cx.simd.agg.count_reduce)(
                        limit,
                        valid,
                        sel,
                        st.first_mut().ok_or_else(empty_region)?,
                    );
                    Ok(())
                }
            }
        }
        AggOp::Sum(input) => {
            let c = col.ok_or_else(wrong_input)?;
            match (input, &c.data) {
                (SumInput::Int, ColumnData::Int64(v)) => {
                    let (v, st) = (
                        v.get(..limit).ok_or_else(short)?,
                        states_mut::<SumInt>(bytes)?,
                    );
                    run!(cx, sum_int_grouped, sum_int_reduce, v, valid, sel, gids, st)
                }
                (SumInput::Float, ColumnData::Float64(v)) => {
                    let (v, st) = (
                        v.get(..limit).ok_or_else(short)?,
                        states_mut::<SumF64>(bytes)?,
                    );
                    run!(cx, sum_f64_grouped, sum_f64_reduce, v, valid, sel, gids, st)
                }
                (SumInput::Mixed, ColumnData::Int64(v)) => {
                    let (v, st) = (
                        v.get(..limit).ok_or_else(short)?,
                        states_mut::<SumMixed>(bytes)?,
                    );
                    run!(
                        cx,
                        sum_mixed_int_grouped,
                        sum_mixed_int_reduce,
                        v,
                        valid,
                        sel,
                        gids,
                        st
                    )
                }
                (SumInput::Mixed, ColumnData::Float64(v)) => {
                    let (v, st) = (
                        v.get(..limit).ok_or_else(short)?,
                        states_mut::<SumMixed>(bytes)?,
                    );
                    run!(
                        cx,
                        sum_mixed_f64_grouped,
                        sum_mixed_f64_reduce,
                        v,
                        valid,
                        sel,
                        gids,
                        st
                    )
                }
                _ => Err(wrong_input()),
            }
        }
        AggOp::Avg => {
            let c = col.ok_or_else(wrong_input)?;
            let st = states_mut::<SumF64>(bytes)?;
            match &c.data {
                ColumnData::Int64(v) => {
                    let v = v.get(..limit).ok_or_else(short)?;
                    run!(cx, avg_int_grouped, avg_int_reduce, v, valid, sel, gids, st)
                }
                ColumnData::Float64(v) => {
                    let v = v.get(..limit).ok_or_else(short)?;
                    run!(cx, sum_f64_grouped, sum_f64_reduce, v, valid, sel, gids, st)
                }
                _ => Err(wrong_input()),
            }
        }
        AggOp::Min | AggOp::Max => {
            let c = col.ok_or_else(wrong_input)?;
            let is_max = plan.spec.op == AggOp::Max;
            if plan.via == Via::Prim {
                match &c.data {
                    ColumnData::Int64(v) | ColumnData::Timestamp(v) => {
                        let v = v.get(..limit).ok_or_else(short)?;
                        let st = states_mut::<ExtI64>(bytes)?;
                        if is_max {
                            run!(cx, max_int_grouped, max_int_reduce, v, valid, sel, gids, st)
                        } else {
                            run!(cx, min_int_grouped, min_int_reduce, v, valid, sel, gids, st)
                        }
                    }
                    ColumnData::Float64(v) => {
                        let v = v.get(..limit).ok_or_else(short)?;
                        let st = states_mut::<ExtF64>(bytes)?;
                        if is_max {
                            run!(cx, max_f64_grouped, max_f64_reduce, v, valid, sel, gids, st)
                        } else {
                            run!(cx, min_f64_grouped, min_f64_reduce, v, valid, sel, gids, st)
                        }
                    }
                    _ => Err(wrong_input()),
                }
            } else {
                extremes_by_dialect(cx, c, bytes, sel, gids, is_max)
            }
        }
    }
}

/// The Min or Max of a String, Bytes or nested value: each valid selected value is compared with
/// its group's current extreme (read from the page, decoded when nested) through the engine's
/// order or the dialect's, and a strictly better one is written with
/// [`KeptStore::overwrite_bytes`] (over the old bytes when it fits, else appended). The group of
/// a row is slot `gids[row]` of `page`, or slot 0 with no `gids`.
///
/// # Safety
/// Every long view in `c` must have live backing memory.
// vertexia: one compare and at most one write per value; a nested value is decoded and built per
// row, which allocates. A String or Bytes extreme compares borrowed bytes and allocates nothing.
unsafe fn extremes_in_pages(
    plan: &AggPlan,
    cx: &Ctx<'_>,
    c: &ColumnVector,
    (store, mem): (&mut KeptStore, &mut RunMemory),
    page: usize,
    sel: Option<&[u16]>,
    gids: Option<&[u32]>,
) -> Result<()> {
    let better = if plan.spec.op == AggOp::Max {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    let n = sel.map_or(cx.limit, <[u16]>::len);
    let engine = cx.dialect.engine_order(&plan.spec.ty);
    for i in 0..n {
        let row = sel
            .map_or(Some(i), |s| s.get(i).map(|&r| usize::from(r)))
            .ok_or_else(short)?;
        if !c.validity.is_valid(row) {
            continue;
        }
        let g = gids.map_or(Ok(0), |g| g.get(row).copied().ok_or_else(short))?;
        let addr = RowAddr::new(
            page,
            u16::try_from(g)
                .map_err(|_| SagaxError::Execution("a group slot is out of range".to_owned()))?,
        );
        if plan.via == Via::Nested {
            // SAFETY: the caller's contract.
            let new = unsafe { c.get_scalar(row) };
            let take = store
                .extreme_value(addr, plan.region)?
                .is_none_or(|cur| cx.dialect.compare_scalar(&new, &cur) == better);
            if take {
                store.overwrite_value(addr, plan.region, &new, mem)?;
            }
            continue;
        }
        let (ColumnData::String(v) | ColumnData::Bytes(v)) = &c.data else {
            return Err(wrong_input());
        };
        let view = v.get(row).ok_or_else(short)?;
        // SAFETY: the caller's contract.
        let new = unsafe { view.as_bytes() };
        let take = match store.extreme_bytes(addr, plan.region)? {
            None => true,
            Some(cur) => {
                let ord = if engine {
                    new.cmp(cur)
                } else if plan.via == Via::Str {
                    let (a, b) = (as_str(new)?, as_str(cur)?);
                    cx.dialect
                        .compare(ParamValue::String(a), ParamValue::String(b))
                } else {
                    cx.dialect
                        .compare(ParamValue::Bytes(new), ParamValue::Bytes(cur))
                };
                ord == better
            }
        };
        if take {
            store.overwrite_bytes(addr, plan.region, new, plan.via == Via::Str, mem)?;
        }
    }
    Ok(())
}

fn as_str(b: &[u8]) -> Result<&str> {
    core::str::from_utf8(b)
        .map_err(|_| SagaxError::Execution("a String value is not valid UTF-8".to_owned()))
}

/// The value of row `row` of a Bool, Int64 or Timestamp column as the word a state keeps.
fn int_word(c: &ColumnVector, row: usize) -> Result<i64> {
    match &c.data {
        ColumnData::Int64(v) | ColumnData::Timestamp(v) => v.get(row).copied().ok_or_else(short),
        ColumnData::Bool(v) => v.get(row).map(|&b| i64::from(b != 0)).ok_or_else(short),
        _ => Err(wrong_input()),
    }
}

/// A state word of the type of `c` as the dialect's compare takes it.
fn int_param(c: &ColumnVector, x: i64) -> Result<ParamValue<'static>> {
    match &c.data {
        ColumnData::Int64(_) => Ok(ParamValue::Int64(x)),
        ColumnData::Timestamp(_) => Ok(ParamValue::Timestamp(x)),
        ColumnData::Bool(_) => Ok(ParamValue::Bool(x != 0)),
        _ => Err(wrong_input()),
    }
}

/// The Min or Max of a Bool, or of a type under a dialect whose order is not the engine's: each
/// valid selected value is compared with its group's current extreme through `Dialect::compare`,
/// and a strictly better one replaces it, as the reference does. A Bool is kept as 0 or 1.
// vertexia: one dialect call per value; the dialect's vector compare, gathering the chunk's
// extremes and writing the winners back, replaces it when that compare exists.
fn extremes_by_dialect(
    cx: &Ctx<'_>,
    c: &ColumnVector,
    bytes: &mut [u8],
    sel: Option<&[u16]>,
    gids: Option<&[u32]>,
    is_max: bool,
) -> Result<()> {
    let better = if is_max {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    let n = sel.map_or(cx.limit, <[u16]>::len);
    let rows = (0..n).map(|i| sel.map_or(Some(i), |s| s.get(i).map(|&r| usize::from(r))));
    if let ColumnData::Float64(vals) = &c.data {
        let st = states_mut::<ExtF64>(bytes)?;
        for row in rows {
            let row = row.ok_or_else(short)?;
            if !c.validity.is_valid(row) {
                continue;
            }
            let g = gids.map_or(Ok(0), |g| g.get(row).map(|&g| g as usize).ok_or_else(short))?;
            let new = *vals.get(row).ok_or_else(short)?;
            let cur = st.get_mut(g).ok_or_else(empty_region)?;
            if cur.valid == 0
                || cx
                    .dialect
                    .compare(ParamValue::Float64(new), ParamValue::Float64(cur.val))
                    == better
            {
                *cur = ExtF64 { val: new, valid: 1 };
            }
        }
        return Ok(());
    }
    let st = states_mut::<ExtI64>(bytes)?;
    for row in rows {
        let row = row.ok_or_else(short)?;
        if !c.validity.is_valid(row) {
            continue;
        }
        let g = gids.map_or(Ok(0), |g| g.get(row).map(|&g| g as usize).ok_or_else(short))?;
        let new = int_word(c, row)?;
        let cur = st.get_mut(g).ok_or_else(empty_region)?;
        if cur.valid == 0
            || cx
                .dialect
                .compare(int_param(c, new)?, int_param(c, cur.val)?)
                == better
        {
            *cur = ExtI64 { val: new, valid: 1 };
        }
    }
    Ok(())
}

/// Append one nullable value to an output column of the matching type.
fn push<T: Copy>(
    col: &mut ColumnVector,
    x: Option<T>,
    put: impl FnOnce(&mut ColumnData, T) -> bool,
) -> Result<()> {
    match x {
        None => col.push_null(),
        Some(x) => {
            if !put(&mut col.data, x) {
                return Err(wrong_input());
            }
            col.validity.push(true);
        }
    }
    Ok(())
}

fn push_i64(col: &mut ColumnVector, x: Option<i64>) -> Result<()> {
    push(col, x, |d, x| match d {
        ColumnData::Int64(v) | ColumnData::Timestamp(v) => {
            v.owned_mut().push(x);
            true
        }
        ColumnData::Bool(v) => {
            v.push(u8::from(x != 0));
            true
        }
        _ => false,
    })
}

fn push_f64(col: &mut ColumnVector, x: Option<f64>) -> Result<()> {
    push(col, x, |d, x| match d {
        ColumnData::Float64(v) => {
            v.owned_mut().push(x);
            true
        }
        _ => false,
    })
}

/// Append a view over `b`, bytes of a group page, to a String or Bytes output column.
fn push_view(col: &mut ColumnVector, b: &[u8]) -> Result<()> {
    match &mut col.data {
        ColumnData::String(v) | ColumnData::Bytes(v) => {
            // SAFETY: `b` lies in a page of the group store, which stays in memory and is not
            // written while the output chunk is held: the table writes extremes only while it
            // takes input, and the caller holds no output chunk then.
            v.push(unsafe { StringView::from_borrowed(b) });
            col.validity.push(true);
            Ok(())
        }
        _ => Err(wrong_input()),
    }
}

/// The exact total of an Int64 Sum, which must fit Int64 (the check is on the final total, so the
/// answer does not depend on the order or the split of the values).
fn checked_total(t: i128) -> Result<i64> {
    i64::try_from(t).map_err(|_| SagaxError::Execution("sum overflow".to_owned()))
}

/// Finalize the state of each group at `addrs` into the output column `out` (cleared first): the
/// value, or NULL for a group that saw no value. One state read per group.
pub(super) fn finalize_into(
    plan: &AggPlan,
    store: &KeptStore,
    addrs: &[RowAddr],
    out: &mut ColumnVector,
    arena: &mut ChunkArena,
) -> Result<()> {
    out.clear();
    if matches!(out.data, ColumnData::Null) {
        for _ in addrs {
            out.push_null();
        }
        return Ok(());
    }
    for a in addrs {
        match plan.via {
            Via::Str | Via::Bytes => {
                match store.extreme_bytes(*a, plan.region)? {
                    None => out.push_null(),
                    Some(b) => push_view(out, b)?,
                }
                continue;
            }
            Via::Nested => {
                match store.extreme_value(*a, plan.region)? {
                    None => out.push_null(),
                    Some(v) => out.push_scalar(&v, arena)?,
                }
                continue;
            }
            Via::None | Via::Prim | Via::Dialect => {}
        }
        let bytes = store.region(a.page(), plan.region)?;
        let at = a.slot();
        match (plan.spec.op, &plan.spec.ty) {
            (AggOp::Count | AggOp::CountDistinct, _) => {
                let n = states::<i64>(bytes)?
                    .get(at)
                    .copied()
                    .ok_or_else(empty_region)?;
                push_i64(out, Some(n))?;
            }
            (AggOp::Sum(SumInput::Int), _) => {
                let st = states::<SumInt>(bytes)?.get(at).ok_or_else(empty_region)?;
                let x = if st.count == 0 {
                    None
                } else {
                    Some(checked_total(st.total())?)
                };
                push_i64(out, x)?;
            }
            (AggOp::Sum(SumInput::Float), _) => {
                let st = states::<SumF64>(bytes)?.get(at).ok_or_else(empty_region)?;
                push_f64(out, (st.count != 0).then_some(st.sum))?;
            }
            (AggOp::Sum(SumInput::Mixed), _) => {
                let st = states::<SumMixed>(bytes)?
                    .get(at)
                    .ok_or_else(empty_region)?;
                let x = if st.count == 0 {
                    None
                } else if st.has_float != 0 {
                    Some(st.float)
                } else {
                    Some(checked_total(st.int_total())? as f64)
                };
                push_f64(out, x)?;
            }
            (AggOp::Avg, _) => {
                let st = states::<SumF64>(bytes)?.get(at).ok_or_else(empty_region)?;
                push_f64(out, (st.count != 0).then(|| st.sum / st.count as f64))?;
            }
            (AggOp::Min | AggOp::Max, DataType::Float64) => {
                let st = states::<ExtF64>(bytes)?.get(at).ok_or_else(empty_region)?;
                push_f64(out, (st.valid != 0).then_some(st.val))?;
            }
            (AggOp::Min | AggOp::Max, _) => {
                let st = states::<ExtI64>(bytes)?.get(at).ok_or_else(empty_region)?;
                push_i64(out, (st.valid != 0).then_some(st.val))?;
            }
        }
    }
    Ok(())
}
