//! Rows of a kept store pushed one cell at a time onto the columns of a chunk, for the merges of a
//! spilled join: the rows of one output chunk come from several stores in an order no single
//! `KeptStore::gather` can give. A fixed value is copied (8 bytes), a long string becomes a 16-byte
//! view over the page that holds it, so no value byte is copied; a nested value is read as an owned
//! value, as `gather` does.

use sagax_core::{DataType, Result};
use sagax_data::kept::{KeptStore, RowAddr};
use sagax_data::{CellRef, ChunkArena, ColumnData, ColumnVector, StringView};

use super::corrupt;

/// Append kept column `c` of row `addr` to `col`. The page of the row must stay in memory until
/// the chunk is released: a view over a long value points into it.
pub(super) fn push_stored(
    col: &mut ColumnVector,
    store: &KeptStore,
    addr: RowAddr,
    c: usize,
    arena: &mut ChunkArena,
) -> Result<()> {
    if matches!(
        store.col_type(c),
        Some(DataType::Json | DataType::List(_) | DataType::Tuple(_))
    ) {
        let v = store.owned(addr, c)?;
        return col.push_scalar(&v, arena);
    }
    let cell = store.cell(addr, c)?;
    if matches!(cell, CellRef::Null) {
        col.push_null();
        return Ok(());
    }
    let ColumnVector { data, validity, .. } = col;
    match (data, cell) {
        (ColumnData::Bool(v), CellRef::Bool(b)) => v.push(u8::from(b)),
        (ColumnData::Int64(v), CellRef::Int64(x))
        | (ColumnData::Timestamp(v), CellRef::Timestamp(x)) => v.owned_mut().push(x),
        (ColumnData::Float64(v), CellRef::Float64(x)) => v.owned_mut().push(x),
        // SAFETY: the bytes lie in a kept page or large value that stays in memory until the
        // chunk is released (the caller's contract); the page never moves.
        (ColumnData::String(v), CellRef::Str(s)) => {
            v.push(unsafe { StringView::from_borrowed(s.as_bytes()) })
        }
        // SAFETY: as above.
        (ColumnData::Bytes(v), CellRef::Bytes(b)) => {
            v.push(unsafe { StringView::from_borrowed(b) })
        }
        (ColumnData::FixedVector { data, .. }, CellRef::FixedVector(f)) => {
            data.extend_from_slice(f)
        }
        _ => return Err(corrupt()),
    }
    validity.push(true);
    Ok(())
}

/// Append a NULL to each of `cols`.
pub(super) fn push_nulls(cols: &mut [ColumnVector]) {
    for c in cols {
        c.push_null();
    }
}
