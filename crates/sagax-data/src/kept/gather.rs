//! `KeptStore::gather`: rebuild a [`DataChunk`] from row addresses.
//!
//! Fixed values are copied; a string longer than 12 bytes becomes a [`StringView`] over the page
//! heap or the large value, so no value byte is copied. That makes `gather` unsafe: the views
//! carry no lifetime, so the caller upholds the hold rule on the function. The column type is
//! matched once per column.

use sagax_core::{Result, SagaxError, ScalarValue};

use super::codec::{read_json_value, read_value};
use super::layout::Kind;
use super::layout::RowAddr;
use super::store::{KeptStore, Page, damaged};
use crate::DEFAULT_CHUNK_CAP;
use crate::string_view::StringView;
use crate::vector::{ColumnData, ColumnVector, DataChunk};

impl KeptStore {
    /// Gather the rows at `addrs` (at most [`DEFAULT_CHUNK_CAP`]) into `out`, in that order,
    /// taking the kept columns `cols` as the chunk's columns. `out` is reset, keeping its
    /// buffers when its schema already matches. Every page must be in memory and every large
    /// value read back; a released or spilled page is an error.
    ///
    /// # Safety
    /// A string longer than 12 bytes in `out` is a view into page memory, not a copy. The caller
    /// must not read `out` (nor any chunk derived from it that still holds those views) after a
    /// page it was gathered from is spilled, the store is dropped, or the run's memory ends.
    pub unsafe fn gather(
        &self,
        addrs: &[RowAddr],
        cols: &[usize],
        out: &mut DataChunk,
    ) -> Result<()> {
        if addrs.len() > DEFAULT_CHUNK_CAP {
            return Err(SagaxError::Execution(
                "a chunk holds at most 1,024 rows".to_owned(),
            ));
        }
        let mut same = out.columns.len() == cols.len();
        for (c, &k) in out.columns.iter().zip(cols) {
            same = same && self.col_type(k).is_some_and(|t| *t == c.data_type);
        }
        if same {
            out.reset();
        } else {
            out.columns.clear();
            for &k in cols {
                let ty = self.col_type(k).ok_or_else(|| {
                    SagaxError::Execution("a kept column does not exist".to_owned())
                })?;
                out.columns
                    .push(ColumnVector::with_capacity(ty.clone(), DEFAULT_CHUNK_CAP));
            }
            out.selection.reset_flat(0);
            out.row_count = 0;
            out.arena.reset();
        }
        // SAFETY: the caller of this function upholds the hold rule `gather_cols` states.
        unsafe { self.gather_cols(addrs, cols, out, 0)? };
        out.row_count = addrs.len();
        out.selection.reset_flat(addrs.len());
        Ok(())
    }

    /// Gather the rows at `addrs` (at most [`DEFAULT_CHUNK_CAP`]) of the kept columns `cols` into
    /// columns `first..first + cols.len()` of `out`, which the caller has shaped (types equal to
    /// the kept columns') and sized: this sets neither the row count nor the selection, and
    /// leaves every other column of `out` alone. The rest of the contract is [`KeptStore::gather`]'s.
    ///
    /// # Safety
    /// The hold rule of [`KeptStore::gather`]: a string longer than 12 bytes in `out` is a view
    /// into page memory, so `out` is not read after a page it was gathered from is spilled, the
    /// store is dropped, or the run's memory ends.
    pub unsafe fn gather_cols(
        &self,
        addrs: &[RowAddr],
        cols: &[usize],
        out: &mut DataChunk,
        first: usize,
    ) -> Result<()> {
        if addrs.len() > DEFAULT_CHUNK_CAP {
            return Err(SagaxError::Execution(
                "a chunk holds at most 1,024 rows".to_owned(),
            ));
        }
        let n = addrs.len();
        let rows_buf;
        let rows: &[Row<'_>] = if let Some(a0) = addrs.first() {
            rows_buf = self.resolve(addrs, Row::at(self.mem_page(a0.page())?, 0))?;
            rows_buf.get(..n).ok_or_else(damaged)?
        } else {
            &[]
        };
        let DataChunk { columns, arena, .. } = out;
        let dst = columns
            .get_mut(first..first + cols.len())
            .ok_or_else(|| SagaxError::Execution("a kept column does not exist".to_owned()))?;
        for (col, &k) in dst.iter_mut().zip(cols) {
            if self.col_type(k).is_none_or(|t| *t != col.data_type) {
                return Err(SagaxError::Execution(
                    "a column does not match the kept row layout".to_owned(),
                ));
            }
            self.gather_col(k, rows, col, arena)?;
        }
        Ok(())
    }

    /// Resolve every address to its page and row slot, once for all columns: the page is looked
    /// up when it changes, and its fixed part is checked to lie inside the buffer once per page.
    /// `pad` fills the unused tail of the array.
    fn resolve<'a>(
        &'a self,
        addrs: &[RowAddr],
        pad: Row<'a>,
    ) -> Result<[Row<'a>; DEFAULT_CHUNK_CAP]> {
        let mut rows = [pad; DEFAULT_CHUNK_CAP];
        let heap_start = self.layout.heap_start as usize;
        let mut last: Option<(usize, &Page)> = None;
        for (r, a) in rows.iter_mut().zip(addrs) {
            let p = match last {
                Some((n, p)) if n == a.page() => p,
                _ => {
                    let p = self.mem_page(a.page())?;
                    if p.buf.len_bytes() < heap_start {
                        return Err(damaged());
                    }
                    last = Some((a.page(), p));
                    p
                }
            };
            if a.slot() >= usize::from(p.rows) {
                return Err(SagaxError::Execution(
                    "a row address is outside this store".to_owned(),
                ));
            }
            *r = Row::at(p, a.slot());
        }
        Ok(rows)
    }

    fn gather_col(
        &self,
        k: usize,
        rows: &[Row<'_>],
        col: &mut ColumnVector,
        arena: &mut crate::string_view::ChunkArena,
    ) -> Result<()> {
        let kc = self.col(k)?;
        if kc.kind.is_region() {
            return Err(SagaxError::Execution(
                "a kept state region is read as bytes, not as a value".to_owned(),
            ));
        }
        let n = rows.len();
        match kc.kind {
            Kind::Null
            | Kind::Bool
            | Kind::Int64
            | Kind::Float64
            | Kind::Timestamp
            | Kind::Str
            | Kind::Bytes => {
                col.reset_all_null(n);
            }
            _ => col.clear(),
        }
        let ColumnVector { data, validity, .. } = col;
        let at = kc.data_off as usize;
        let valid_at = kc.valid_off as usize;
        // A row is valid when its bit is set. SAFETY: a resolved row is a slot below the page's
        // row count, which is at most the rows per page; the layout puts the validity bits of
        // that many rows, then their value slots, inside the fixed part, and `resolve` checked
        // the fixed part lies inside the page buffer.
        let is_valid = |r: &Row<'_>| -> bool {
            kc.kind != Kind::Null
                && (unsafe { r.p.buf.read_array::<1>(valid_at + r.slot / 8) }[0] >> (r.slot % 8))
                    & 1
                    == 1
        };
        // SAFETY (both): as above for the value slot of a valid row.
        let word = |r: &Row<'_>| -> [u8; 8] { unsafe { r.p.buf.read_array::<8>(at + r.slot * 8) } };
        match data {
            ColumnData::Null => {}
            ColumnData::Bool(v) => {
                let v = v.get_mut(..n).ok_or_else(damaged)?;
                for (i, (d, r)) in v.iter_mut().zip(rows).enumerate() {
                    if is_valid(r) {
                        // SAFETY: as above.
                        *d = unsafe { r.p.buf.read_array::<1>(at + r.slot) }[0];
                        validity.set(i, true);
                    }
                }
            }
            ColumnData::Int64(v) | ColumnData::Timestamp(v) => {
                let v = v.owned_mut().get_mut(..n).ok_or_else(damaged)?;
                for (i, (d, r)) in v.iter_mut().zip(rows).enumerate() {
                    if is_valid(r) {
                        *d = i64::from_le_bytes(word(r));
                        validity.set(i, true);
                    }
                }
            }
            ColumnData::Float64(v) => {
                let v = v.owned_mut().get_mut(..n).ok_or_else(damaged)?;
                for (i, (d, r)) in v.iter_mut().zip(rows).enumerate() {
                    if is_valid(r) {
                        *d = f64::from_le_bytes(word(r));
                        validity.set(i, true);
                    }
                }
            }
            ColumnData::String(v) | ColumnData::Bytes(v) => {
                let v = v.get_mut(..n).ok_or_else(damaged)?;
                for (i, (d, r)) in v.iter_mut().zip(rows).enumerate() {
                    if is_valid(r) {
                        let b = self.slot_bytes(r.p, kc, r.slot)?;
                        // SAFETY: `b` lies in a page or large value that stays in memory while
                        // the chunk is held (the fence), and the page never moves.
                        *d = unsafe { StringView::from_borrowed(b) };
                        validity.set(i, true);
                    }
                }
            }
            ColumnData::FixedVector { dim, data } => {
                let d = *dim as usize;
                for r in rows {
                    let valid = is_valid(r);
                    validity.push(valid);
                    if valid {
                        let raw = r.p.buf.region(at + r.slot * d * 4, d * 4)?;
                        data.extend(
                            raw.as_chunks::<4>()
                                .0
                                .iter()
                                .map(|b| f32::from_le_bytes(*b)),
                        );
                    } else {
                        data.resize(data.len() + d, 0.0);
                    }
                }
            }
            ColumnData::Json(v) => {
                for r in rows {
                    let valid = is_valid(r);
                    validity.push(valid);
                    v.push(if valid {
                        read_json_value(self.slot_bytes(r.p, kc, r.slot)?)?
                    } else {
                        sagax_core::JsonValue::Null
                    });
                }
            }
            ColumnData::List { offsets, child, .. } => {
                for r in rows {
                    let valid = is_valid(r);
                    validity.push(valid);
                    if valid {
                        let ScalarValue::List(items) =
                            read_value(self.slot_bytes(r.p, kc, r.slot)?)?
                        else {
                            return Err(damaged());
                        };
                        for item in &items {
                            child.push_scalar(item, arena)?;
                        }
                    }
                    offsets.push(child.len() as u32);
                }
            }
            ColumnData::Tuple { rows: out, .. } => {
                for r in rows {
                    let valid = is_valid(r);
                    validity.push(valid);
                    out.push(if valid {
                        let ScalarValue::List(items) =
                            read_value(self.slot_bytes(r.p, kc, r.slot)?)?
                        else {
                            return Err(damaged());
                        };
                        items
                    } else {
                        Vec::new()
                    });
                }
            }
        }
        Ok(())
    }
}

/// One resolved address: its in-memory page and a row slot below the page's row count.
#[derive(Clone, Copy)]
struct Row<'a> {
    p: &'a Page,
    slot: usize,
}

impl<'a> Row<'a> {
    fn at(p: &'a Page, slot: usize) -> Self {
        Self { p, slot }
    }
}
