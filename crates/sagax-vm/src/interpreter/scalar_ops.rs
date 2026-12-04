//! Per-row string and bytes compares of a column against an argument; the numeric kernels live
//! in the primitives (see `prims`).

use sagax_core::DataType;
use sagax_data::vector::ColumnData;
use sagax_data::{ColumnVector, StringView};
use sagax_plan::BinaryOp;

use super::helpers::{eval_view_cmp, is_row_active};
use super::pool::begin;

/// Compare a string or bytes column with a scalar's bytes row by row; inactive and null rows
/// are null.
#[allow(clippy::too_many_arguments)]
pub(super) fn view_cmp_scalar(
    col: &ColumnVector,
    views: &[StringView],
    pbytes: &[u8],
    param_left: bool,
    op: BinaryOp,
    active: Option<&[u64]>,
    row_count: usize,
    dst: &mut ColumnVector,
) {
    begin(dst, &DataType::Bool);
    let ColumnData::Bool(d) = &mut dst.data else {
        return;
    };
    // SAFETY: `pbytes` outlives this call, and the column's views are live during evaluation.
    let pview = unsafe { StringView::from_borrowed(pbytes) };
    d.reserve(row_count);
    for (row, view) in views.iter().enumerate().take(row_count) {
        if !is_row_active(active, row_count, row) || !col.validity.is_valid(row) {
            d.push(0);
            dst.validity.push(false);
            continue;
        }
        // SAFETY: `view` belongs to `col`, whose backing memory is live for the evaluation, and
        // `pview` borrows `pbytes`, which outlives the loop.
        let hit = unsafe {
            if param_left {
                eval_view_cmp(&pview, view, op)
            } else {
                eval_view_cmp(view, &pview, op)
            }
        };
        d.push(u8::from(hit));
        dst.validity.push(true);
    }
}
