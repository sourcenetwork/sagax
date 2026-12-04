//! Placement of densely loaded survivor columns at their physical rows (lent batch path only).
//!
//! vertexia: removed when lent columns are bound in place (docs/plans/perf/1-scan-path.md step 12).

use sagax_core::{DataType, Result};
use sagax_data::vector::ColumnData;
use sagax_data::{ChunkArena, ColumnVector, SelectionVector, StringView, ValidityBitmap};

fn place_slice<T: Copy>(
    src: &[T],
    dense_valid: &ValidityBitmap,
    selection: &SelectionVector,
    dst: &mut Vec<T>,
    full_valid: &mut ValidityBitmap,
    row_count: usize,
    fill: T,
) {
    dst.clear();
    dst.resize(row_count, fill);
    full_valid.clear();
    full_valid.resize(
        row_count,
        dense_valid.is_all_valid() && selection.len() == row_count,
    );
    for (pos, &val) in src.iter().enumerate().take(selection.len()) {
        let r = selection.get(pos) as usize;
        if dense_valid.is_valid(pos) {
            dst[r] = val;
            full_valid.set(r, true);
        } else {
            full_valid.set(r, false);
        }
    }
}

/// Spread the `selection.len()` dense rows of `dense` into `full`, row `pos` landing at
/// `selection.get(pos)` of `row_count` rows; every other row is null. Reuses `full`'s buffers.
pub(super) fn place_dense_col(
    dense: &ColumnVector,
    selection: &SelectionVector,
    row_count: usize,
    data_type: DataType,
    arena: &mut ChunkArena,
    full: &mut ColumnVector,
) -> Result<()> {
    if full.data_type != data_type {
        *full = ColumnVector::with_capacity(data_type, row_count);
    }
    let (v, fv) = (&dense.validity, &mut full.validity);
    match (&dense.data, &mut full.data) {
        (ColumnData::Bool(src), ColumnData::Bool(dst)) => {
            place_slice(src, v, selection, dst, fv, row_count, 0)
        }
        (
            ColumnData::Int64(src) | ColumnData::Timestamp(src),
            ColumnData::Int64(dst) | ColumnData::Timestamp(dst),
        ) => place_slice(src, v, selection, dst.owned_mut(), fv, row_count, 0),
        (ColumnData::Float64(src), ColumnData::Float64(dst)) => {
            place_slice(src, v, selection, dst.owned_mut(), fv, row_count, 0.0)
        }
        (
            ColumnData::String(src) | ColumnData::Bytes(src),
            ColumnData::String(dst) | ColumnData::Bytes(dst),
        ) => place_slice(src, v, selection, dst, fv, row_count, StringView::default()),
        _ => {
            full.clear();
            let mut sel_pos = 0usize;
            for r in 0..row_count {
                if sel_pos < selection.len() && selection.get(sel_pos) as usize == r {
                    let sv = unsafe { dense.get_scalar(sel_pos) };
                    full.push_scalar(&sv, arena)?;
                    sel_pos += 1;
                } else {
                    full.push_null();
                }
            }
        }
    }
    Ok(())
}
