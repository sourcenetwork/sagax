//! Key equality of the group table: the reference's (`total_cmp` equal on every key column), as
//! applied to two values of the same column type. Same-type fixed values compare canonical words
//! (an f64 canonicalized as the hash primitive does, so `-0.0` equals `0.0` and every NaN equals
//! every NaN), views compare length then bytes, and a NULL equals a NULL and nothing else. An
//! Int64 never meets a Float64 here: every key column of a table has one type, which the chunks
//! it takes must have.

use core::cmp::Ordering;

use sagax_core::types::canon_f64_bits;
use sagax_core::{ParamValue, Result, SagaxError};
use sagax_data::kept::{KeptStore, RowAddr};
use sagax_data::{CellRef, ColumnData, ColumnVector};

fn mismatch() -> SagaxError {
    SagaxError::Execution("a key column does not match the type of the group table".to_owned())
}

fn view_eq(a: &sagax_data::StringView, b: &[u8]) -> bool {
    // SAFETY: the views of a chunk handed to the group table are live for the call (the contract
    // of `GroupTable::update`).
    a.len() as usize == b.len() && unsafe { a.as_bytes() } == b
}

fn vec_eq(a: &[f32], b: &[f32]) -> bool {
    ParamValue::FixedVector(a).total_cmp(&ParamValue::FixedVector(b)) == Ordering::Equal
}

/// Whether the stored key cell `cell` equals row `row` of `data` (`valid` says whether that row
/// is not NULL).
fn cell_eq(data: &ColumnData, valid: bool, row: usize, cell: CellRef<'_>) -> Result<bool> {
    if !valid {
        return Ok(matches!(cell, CellRef::Null));
    }
    Ok(match (data, cell) {
        (_, CellRef::Null) => false,
        (ColumnData::Int64(v), CellRef::Int64(x))
        | (ColumnData::Timestamp(v), CellRef::Timestamp(x)) => v.get(row) == Some(&x),
        (ColumnData::Float64(v), CellRef::Float64(x)) => v
            .get(row)
            .is_some_and(|&a| canon_f64_bits(a) == canon_f64_bits(x)),
        (ColumnData::Bool(v), CellRef::Bool(x)) => v.get(row).is_some_and(|&a| (a != 0) == x),
        (ColumnData::String(v), CellRef::Str(s)) => {
            v.get(row).is_some_and(|w| view_eq(w, s.as_bytes()))
        }
        (ColumnData::Bytes(v), CellRef::Bytes(b)) => v.get(row).is_some_and(|w| view_eq(w, b)),
        (ColumnData::FixedVector { dim, data }, CellRef::FixedVector(f)) => {
            let d = *dim as usize;
            data.get(row * d..row * d + d).is_some_and(|a| vec_eq(a, f))
        }
        _ => return Err(mismatch()),
    })
}

/// Whether row `row` of the key columns `cols` equals the key stored at `addr`; kept column `j` of
/// the store holds key `j`.
///
/// # Safety
/// The long views of the columns must have live backing memory.
pub(super) unsafe fn eq_store(
    store: &KeptStore,
    cols: &[&ColumnVector],
    row: usize,
    addr: RowAddr,
) -> Result<bool> {
    for (j, col) in cols.iter().enumerate() {
        let eq = match &col.data {
            // vertexia: a nested key is compared as an owned value, which allocates per candidate;
            // a borrowed compare of the serialized bytes would not.
            ColumnData::Json(_) | ColumnData::List { .. } | ColumnData::Tuple { .. } => {
                let stored = store.owned(addr, j)?;
                // SAFETY: the caller's contract.
                let mine = unsafe { col.get_scalar(row) };
                mine.total_cmp(&stored) == Ordering::Equal
            }
            data => cell_eq(data, col.validity.is_valid(row), row, store.cell(addr, j)?)?,
        };
        if !eq {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether rows `a` and `b` of the key columns `cols` are equal.
///
/// # Safety
/// The long views of the columns must have live backing memory.
pub(super) unsafe fn eq_rows(cols: &[&ColumnVector], a: usize, b: usize) -> bool {
    cols.iter().all(|col| {
        let (va, vb) = (col.validity.is_valid(a), col.validity.is_valid(b));
        if va != vb {
            return false;
        }
        if !va {
            return true;
        }
        match &col.data {
            ColumnData::Null => true,
            ColumnData::Int64(v) | ColumnData::Timestamp(v) => v.get(a) == v.get(b),
            ColumnData::Float64(v) => match (v.get(a), v.get(b)) {
                (Some(&x), Some(&y)) => canon_f64_bits(x) == canon_f64_bits(y),
                _ => false,
            },
            ColumnData::Bool(v) => match (v.get(a), v.get(b)) {
                (Some(&x), Some(&y)) => (x != 0) == (y != 0),
                _ => false,
            },
            ColumnData::String(v) | ColumnData::Bytes(v) => match (v.get(a), v.get(b)) {
                // SAFETY: the caller's contract.
                (Some(x), Some(y)) => view_eq(x, unsafe { y.as_bytes() }),
                _ => false,
            },
            ColumnData::FixedVector { dim, data } => {
                let d = *dim as usize;
                match (data.get(a * d..a * d + d), data.get(b * d..b * d + d)) {
                    (Some(x), Some(y)) => vec_eq(x, y),
                    _ => false,
                }
            }
            ColumnData::Json(_) | ColumnData::List { .. } | ColumnData::Tuple { .. } => {
                // SAFETY: the caller's contract.
                let (x, y) = unsafe { (col.get_scalar(a), col.get_scalar(b)) };
                x.total_cmp(&y) == Ordering::Equal
            }
        }
    })
}
