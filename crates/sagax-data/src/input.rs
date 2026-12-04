//! Input contracts for row stores ([`RowPage`]) and column stores ([`ColumnBatch`]).
//!
//! Row pages hold borrowed `(key, value)` slices pointing into host storage blocks.
//! Column batches lend Arrow-compatible buffers directly without copying data bytes.

use sagax_core::{DataType, FieldId, JsonValue, Result, SagaxError};

use crate::bitmap::SelectionVector;
use crate::string_view::StringView;
use crate::vector::{ColumnData, ColumnVector, DataChunk};

/// Single row entry within a host-provided [`RowPage`].
#[derive(Clone, Copy, Debug)]
pub struct RowEntry<'a> {
    /// Raw storage key bytes (empty if absent).
    pub key: &'a [u8],
    /// Raw stored row/document bytes.
    pub value: &'a [u8],
    /// Optional document identifier slice carried alongside the entry.
    pub doc_id: Option<&'a [u8]>,
    /// Deletion tombstone marker.
    pub deleted: bool,
    /// Document version / MVCC timestamp.
    pub version: u64,
}

/// Borrowed page of row entries handed by the host for one `resume` step.
///
/// Contract P: a view the decoder builds from an entry points into bytes the host lent. The host
/// keeps the page unchanged for the `resume` that received it and for every later `resume` that
/// is passed the same page (the driver checks by identity that it is); once the driver asks for
/// the next page the host may rewrite it. No view of a page is read after the call that received
/// it returns, unless the next call is passed the same page and the driver verified it (a held
/// chunk). The cross-chunk pack takes views without copying and is handed on before the call
/// returns; every other holder that outlives the call (pending rows, blocking sinks, index keys,
/// the kept-row store) copies first. The same rule holds for the buffers of a [`ColumnBatch`].
#[derive(Clone, Copy, Debug)]
pub struct RowPage<'a> {
    /// Host-assigned page identifier for diagnostics and pinning. Unique per page within a run:
    /// the driver tells the current page from another one by it, together with where the
    /// entries live.
    pub page_id: u64,
    /// Entries valid until the host releases the page: it passes the same page again on every
    /// `resume` call until the driver asks for the next one.
    pub entries: &'a [RowEntry<'a>],
}

/// Borrowed Arrow-compatible buffer reference for a single column in a [`ColumnBatch`].
#[derive(Clone, Copy, Debug)]
pub enum ColumnBufferRef<'a> {
    /// Bit-packed LSB-first boolean values and optional validity bitmap.
    Bool {
        /// Bit-packed values (`(bits[i / 8] >> (i % 8)) & 1 != 0`).
        bits: &'a [u8],
        /// Optional LSB-first validity bitmap (empty means all valid).
        validity: &'a [u8],
    },
    /// Contiguous native `i64` buffer.
    Int64 {
        /// Values slice.
        values: &'a [i64],
        /// Optional validity bitmap.
        validity: &'a [u8],
    },
    /// Contiguous native `f64` buffer.
    Float64 {
        /// Values slice.
        values: &'a [f64],
        /// Optional validity bitmap.
        validity: &'a [u8],
    },
    /// Contiguous nanosecond UTC timestamps.
    Timestamp {
        /// Values slice.
        values: &'a [i64],
        /// Optional validity bitmap.
        validity: &'a [u8],
    },
    /// Arrow-style UTF-8 column: `offsets` (`len + 1` entries) into contiguous `data` bytes.
    Utf8 {
        /// Byte offsets (`len + 1` entries).
        offsets: &'a [i32],
        /// Concatenated UTF-8 payload bytes.
        data: &'a [u8],
        /// Optional validity bitmap.
        validity: &'a [u8],
    },
    /// Arrow-style Binary column: `offsets` (`len + 1` entries) into contiguous `data` bytes.
    Binary {
        /// Byte offsets (`len + 1` entries).
        offsets: &'a [i32],
        /// Concatenated payload bytes.
        data: &'a [u8],
        /// Optional validity bitmap.
        validity: &'a [u8],
    },
    /// Fixed-dimension `f32` vector column (`len * dim` contiguous `f32` values).
    FixedVector {
        /// Vector dimensionality.
        dim: u32,
        /// Flat element slice.
        data: &'a [f32],
        /// Optional validity bitmap.
        validity: &'a [u8],
    },
    /// Pre-parsed JSON column.
    Json {
        /// Borrowed JSON values.
        values: &'a [JsonValue],
        /// Optional validity bitmap.
        validity: &'a [u8],
    },
    /// Arrow-style all-null column.
    Null {
        /// Logical length.
        len: usize,
    },
    /// Arrow-style List column: `offsets` (`len + 1`) indexing into nested `child` buffer.
    List {
        /// Child element offsets (`len + 1` entries).
        offsets: &'a [i32],
        /// Nested child elements buffer.
        child: &'a ColumnBufferRef<'a>,
        /// Optional validity bitmap.
        validity: &'a [u8],
    },
}

/// Lent column batch handed by a column store or columnar index.
#[derive(Clone, Copy, Debug)]
pub struct ColumnBatch<'a> {
    /// Columns matched by `(FieldId, ColumnBufferRef)`.
    pub columns: &'a [(FieldId, ColumnBufferRef<'a>)],
    /// Number of rows in this batch.
    pub len: usize,
}

/// A [`ColumnBatch`] whose every column was checked once, by [`ColumnBatch::checked`].
///
/// The wrapper holds the shared borrows of the batch for `'a`, so the buffers cannot change while
/// it exists; that is why the check made once stays true. Memory safety never depends on it (the
/// bind clamps offsets and range-checks buffers at every bind): what it saves is the per-query
/// UTF-8 and offsets pass over a batch that a host keeps across queries.
#[derive(Clone, Copy, Debug)]
pub struct CheckedBatch<'a>(ColumnBatch<'a>);

impl<'a> CheckedBatch<'a> {
    /// The checked batch.
    pub fn batch(&self) -> &ColumnBatch<'a> {
        &self.0
    }
}

impl<'a> ColumnBatch<'a> {
    /// Check every column of the batch for its `len` (see [`ColumnBatch::check_columns`], over all
    /// columns rather than a projection) and return the batch with the proof of it.
    pub fn checked(self) -> Result<CheckedBatch<'a>> {
        for (_, buf) in self.columns {
            check_buffer(buf, self.len)?;
        }
        Ok(CheckedBatch(self))
    }

    /// Check the columns of `projection` once for the whole batch: every buffer covers the batch
    /// length, offsets of `Utf8` and `Binary` columns are non-negative, non-decreasing and inside
    /// `data`, and a `Utf8` column holds valid UTF-8 with every value boundary on a character
    /// boundary (which makes each value valid on its own). [`ColumnBatch::bind_range`] relies on it.
    ///
    /// An invalid batch fails with [`SagaxError::ColumnBatch`], also for rows that are null or not
    /// selected: the check is over the buffers, not over the rows a query reads.
    pub fn check_columns(&self, projection: &[FieldId]) -> Result<()> {
        for &fid in projection {
            let buf = self.buffer(fid)?;
            check_buffer(buf, self.len)?;
        }
        Ok(())
    }

    fn buffer(&self, fid: FieldId) -> Result<&ColumnBufferRef<'a>> {
        self.columns
            .iter()
            .find(|(id, _)| *id == fid)
            .map(|(_, buf)| buf)
            .ok_or_else(|| {
                SagaxError::ColumnBatch(format!("missing field {:?} in ColumnBatch", fid))
            })
    }

    /// Bind rows `[start, end)` of `projection` into the columns of `dst`, one column per field
    /// in order, without copying a fixed-width value or a validity bit: `Int64`, `Float64` and
    /// `Timestamp` values and the validity of every column are lent from the batch buffers.
    /// `Utf8` and `Binary` columns get one 16-byte view per value in the column's pooled view
    /// vector. Bool values are unpacked to one byte per row, and `FixedVector`, `Json` and
    /// `List` values are copied.
    ///
    /// Sets `dst.row_count`. When `dst.row_count` already equals `end - start` the caller has set
    /// `dst.selection` over these rows and views are built for the selected rows only, the other
    /// slots being [`StringView::EMPTY`], so no slot refers to bytes the query does not read;
    /// otherwise every row is bound and the selection is reset to all rows.
    ///
    /// # Safety
    /// [`ColumnBatch::check_columns`] must have passed for `projection` on this batch, for the
    /// UTF-8 validity of `Utf8` values. No read outside a buffer depends on it: offsets are
    /// clamped into the data and buffers are range-checked at every bind. The buffers
    /// must stay readable until `dst`'s columns are read for the last time: after a `Yield` the
    /// lent pointers stay in the pool slot unread until the next bind or `release_lent`, and are
    /// read only inside a call that verified the input. No per-value writer may run on the bound
    /// columns meanwhile.
    pub unsafe fn bind_range(
        &self,
        projection: &[FieldId],
        start: usize,
        end: usize,
        dst: &mut DataChunk,
    ) -> Result<()> {
        if start > end || end > self.len {
            return Err(SagaxError::ColumnBatch(format!(
                "invalid batch range {start}..{end} for batch len {}",
                self.len
            )));
        }
        if dst.columns.len() != projection.len() {
            return Err(SagaxError::ColumnBatch(format!(
                "projection len {} does not match chunk columns {}",
                projection.len(),
                dst.columns.len()
            )));
        }
        let count = end - start;
        let all_rows = dst.row_count != count;
        if all_rows {
            dst.selection.reset_flat(count);
            dst.row_count = count;
        }
        let sel = (!all_rows && !(dst.selection.is_flat() && dst.selection.len() == count))
            .then_some(&dst.selection);
        for (col, &fid) in dst.columns.iter_mut().zip(projection) {
            let buf = self.buffer(fid)?;
            // SAFETY: forwarded from this function's contract.
            unsafe { bind_column(buf, start, end, sel, col)? };
        }
        Ok(())
    }
}

/// One column's share of [`ColumnBatch::check_columns`] over `rows` rows.
fn check_buffer(buf: &ColumnBufferRef<'_>, rows: usize) -> Result<()> {
    let short = |what: &str| {
        Err(SagaxError::ColumnBatch(format!(
            "{what} buffer shorter than batch length"
        )))
    };
    match buf {
        ColumnBufferRef::Null { len } if *len < rows => short("Null"),
        ColumnBufferRef::Bool { bits, .. } if bits.len() * 8 < rows => short("Bool"),
        ColumnBufferRef::Int64 { values, .. } | ColumnBufferRef::Timestamp { values, .. }
            if values.len() < rows =>
        {
            short("Int64")
        }
        ColumnBufferRef::Float64 { values, .. } if values.len() < rows => short("Float64"),
        ColumnBufferRef::Json { values, .. } if values.len() < rows => short("Json"),
        ColumnBufferRef::FixedVector { dim, data, .. } => {
            let need = rows.checked_mul(*dim as usize).ok_or_else(|| {
                SagaxError::ColumnBatch("FixedVector buffer size overflow".to_owned())
            })?;
            if data.len() < need {
                return Err(SagaxError::ColumnBatch(
                    "FixedVector buffer shorter than batch length * dim".to_owned(),
                ));
            }
            Ok(())
        }
        ColumnBufferRef::Utf8 { offsets, data, .. } => check_offsets(offsets, data, rows, true),
        ColumnBufferRef::Binary { offsets, data, .. } => check_offsets(offsets, data, rows, false),
        ColumnBufferRef::List { offsets, child, .. } => {
            if rows == 0 {
                return Ok(());
            }
            if offsets.len() <= rows {
                return Err(SagaxError::ColumnBatch(
                    "List offsets buffer shorter than batch length + 1".to_owned(),
                ));
            }
            let mut prev = 0usize;
            for &o in &offsets[..=rows] {
                let o = usize::try_from(o).map_err(|_| {
                    SagaxError::ColumnBatch("negative List offset in column batch".to_owned())
                })?;
                if o < prev {
                    return Err(SagaxError::ColumnBatch(
                        "descending List offsets".to_owned(),
                    ));
                }
                prev = o;
            }
            check_buffer(child, prev)
        }
        _ => Ok(()),
    }
}

/// Offsets of a `Utf8` or `Binary` column: `rows + 1` non-negative, non-decreasing entries inside
/// `data`; for `utf8`, the bytes they span are valid UTF-8 and no interior offset splits a
/// character, so every value between two offsets is valid UTF-8 on its own.
fn check_offsets(offsets: &[i32], data: &[u8], rows: usize, utf8: bool) -> Result<()> {
    let bad = |m: &str| Err(SagaxError::ColumnBatch(m.to_owned()));
    if rows == 0 {
        // A column of no rows needs no offsets.
        return Ok(());
    }
    if offsets.len() <= rows {
        return bad("offsets buffer shorter than batch length + 1");
    }
    let offsets = &offsets[..=rows];
    let mut prev = 0i32;
    // One pass, no early exit per value: a bad offset sets a flag.
    let mut ordered = offsets[0] >= 0;
    for &o in offsets {
        ordered &= o >= prev;
        prev = o;
    }
    if !ordered {
        return bad("negative or descending offset in column batch");
    }
    let (first, last) = (offsets[0] as usize, offsets[rows] as usize);
    if last > data.len() {
        return Err(SagaxError::ColumnBatch(format!(
            "invalid offset slice {first}..{last} for data len {}",
            data.len()
        )));
    }
    if !utf8 {
        return Ok(());
    }
    let span = &data[first..last];
    let mut on_boundary = true;
    for &o in offsets.iter().take(rows).skip(1) {
        // `o <= last <= data.len()`; an offset at `last` ends the span and needs no test.
        on_boundary &= o as usize >= last || data[o as usize] & 0xC0 != 0x80;
    }
    if !on_boundary || core::str::from_utf8(span).is_err() {
        return bad("invalid UTF-8 in lent column batch");
    }
    Ok(())
}

/// The error for a buffer that does not cover the rows being bound.
fn short_buffer(what: &str) -> SagaxError {
    SagaxError::ColumnBatch(format!("{what} buffer shorter than batch length"))
}

/// Calls `f(row)` for every selected row below `count`, in order, walking the selection's own
/// form once: the index slice, the set bits word by word, or `0..len` when flat.
#[inline(always)]
fn for_each_selected(sel: &SelectionVector, count: usize, mut f: impl FnMut(usize)) {
    if let Some(ix) = sel.indices() {
        ix.iter()
            .map(|&i| i as usize)
            .filter(|&i| i < count)
            .for_each(f);
    } else if let Some(words) = sel.bitmap_words() {
        for (wi, &word) in words.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let i = wi * 64 + w.trailing_zeros() as usize;
                w &= w - 1;
                if i < count {
                    f(i);
                }
            }
        }
    } else {
        for i in 0..sel.len().min(count) {
            f(i);
        }
    }
}

/// A selection keeping at least `1 / SEL_VALIDATE_DENOM` of a bind's rows validates the whole
/// offsets window once and builds its views unclamped; a sparser one clamps per selected row.
// vertexia: the crossover is not yet measured; measure the window pass against the per-row clamp
// and set it from the numbers.
const SEL_VALIDATE_DENOM: usize = 8;

/// `true` when every offset of `offs` is non-negative, the sequence is non-decreasing and the
/// last is at most `data_len`: every span `offs[i]..offs[i + 1]` then lies inside the data. A
/// branch-free fold, so it vectorizes.
fn window_is_clean(offs: &[i32], data_len: usize) -> bool {
    let (Some(&first), Some(&last)) = (offs.first(), offs.last()) else {
        return true;
    };
    let decreasing = offs
        .windows(2)
        .fold(0u32, |bad, w| bad | u32::from(w[1] < w[0]));
    // A negative last offset sign-extends past any `data_len`, so it is flagged here too.
    (first >= 0) & (decreasing == 0) & (last as usize <= data_len)
}

/// The clamping loop: any offsets, views for `spare.len().min(offs.len() - 1)` rows.
#[cold]
#[inline(never)]
fn bind_clamped(offs: &[i32], data: &[u8], spare: &mut [core::mem::MaybeUninit<StringView>]) {
    for (slot, w) in spare.iter_mut().zip(offs.windows(2)) {
        // SAFETY: the data buffer outlives the binding.
        slot.write(unsafe { StringView::from_span(data, w[0] as usize, w[1] as usize) });
    }
}

/// Bind one column of a checked batch (see [`ColumnBatch::bind_range`]). `sel` limits the views
/// of `Utf8` and `Binary` columns to the selected rows.
unsafe fn bind_column(
    buf: &ColumnBufferRef<'_>,
    start: usize,
    end: usize,
    sel: Option<&SelectionVector>,
    out: &mut ColumnVector,
) -> Result<()> {
    let count = end - start;
    out.clear();
    match (buf, &mut out.data) {
        (ColumnBufferRef::Null { .. }, ColumnData::Null) => {
            out.validity.reset_all_null(count);
            return Ok(());
        }
        (ColumnBufferRef::Bool { bits, validity }, ColumnData::Bool(dst)) => {
            let bits = bits
                .get(..end.div_ceil(8))
                .ok_or_else(|| short_buffer("Bool"))?;
            dst.reserve(count);
            dst.extend(
                (start..end).map(|i| (bits.get(i / 8).copied().unwrap_or(0) >> (i % 8)) & 1),
            );
            // SAFETY: the buffer outlives the binding (contract of `bind_range`).
            unsafe { out.validity.lend(validity, start, count) };
        }
        (ColumnBufferRef::Int64 { values, validity }, ColumnData::Int64(dst))
        | (ColumnBufferRef::Timestamp { values, validity }, ColumnData::Timestamp(dst)) => {
            let values = values
                .get(start..end)
                .ok_or_else(|| short_buffer("Int64"))?;
            // SAFETY: as above; `values` is the checked sub-slice.
            unsafe {
                dst.lend(values);
                out.validity.lend(validity, start, count);
            }
        }
        (ColumnBufferRef::Float64 { values, validity }, ColumnData::Float64(dst)) => {
            let values = values
                .get(start..end)
                .ok_or_else(|| short_buffer("Float64"))?;
            // SAFETY: as above; `values` is the checked sub-slice.
            unsafe {
                dst.lend(values);
                out.validity.lend(validity, start, count);
            }
        }
        (
            ColumnBufferRef::Utf8 {
                offsets,
                data,
                validity,
            },
            ColumnData::String(dst),
        )
        | (
            ColumnBufferRef::Binary {
                offsets,
                data,
                validity,
            },
            ColumnData::Bytes(dst),
        ) => {
            // A column of no rows needs no offsets (Arrow hosts send none for an empty array).
            let offs = if count == 0 {
                &[][..]
            } else {
                offsets
                    .get(start..=end)
                    .ok_or_else(|| short_buffer("offsets"))?
            };
            // Offsets are data read here, never trusted from an earlier check: a window that
            // passes `window_is_clean` in this bind is built unclamped; any other window goes
            // through `from_span`, which clamps them into `data`, so wrong offsets give wrong
            // views and no read outside it.
            match sel {
                None => {
                    dst.reserve(count);
                    if window_is_clean(offs, data.len()) {
                        let spare = dst.spare_capacity_mut();
                        for (slot, w) in spare.iter_mut().zip(offs.windows(2)) {
                            // SAFETY: the window is clean (`0 <= w[0] <= w[1] <= data.len()`);
                            // the data buffer outlives the binding.
                            slot.write(unsafe {
                                StringView::from_span_unclamped(data, w[0] as usize, w[1] as usize)
                            });
                        }
                    } else {
                        bind_clamped(offs, data, dst.spare_capacity_mut());
                    }
                    // SAFETY: `offs` has `count + 1` entries (or `count` is 0), so `count` slots
                    // of the reserved spare capacity were written.
                    unsafe { dst.set_len(dst.len() + count) };
                }
                Some(sel) => {
                    dst.resize(count, StringView::EMPTY);
                    let clean = sel.len() * SEL_VALIDATE_DENOM >= count
                        && window_is_clean(offs, data.len());
                    // Rows at or past `count` are skipped, so `i < count` bounds `dst` (resized to
                    // `count`) and `offs` (`count + 1` entries when `count > 0`).
                    if clean {
                        for_each_selected(
                            sel,
                            count,
                            #[inline(always)]
                            |i| {
                                // SAFETY: `i < count` (see above); the window is clean; the data
                                // buffer outlives the binding.
                                unsafe {
                                    let (s, e) =
                                        (*offs.get_unchecked(i), *offs.get_unchecked(i + 1));
                                    *dst.get_unchecked_mut(i) = StringView::from_span_unclamped(
                                        data, s as usize, e as usize,
                                    );
                                }
                            },
                        );
                    } else {
                        for_each_selected(
                            sel,
                            count,
                            #[inline(always)]
                            |i| {
                                // SAFETY: `i < count` (see above); the data buffer outlives the
                                // binding; `from_span` clamps the offsets.
                                unsafe {
                                    let (s, e) =
                                        (*offs.get_unchecked(i), *offs.get_unchecked(i + 1));
                                    *dst.get_unchecked_mut(i) =
                                        StringView::from_span(data, s as usize, e as usize);
                                }
                            },
                        );
                    }
                }
            }
            // SAFETY: as above.
            unsafe { out.validity.lend(validity, start, count) };
        }
        (
            ColumnBufferRef::FixedVector {
                dim: bdim,
                data,
                validity,
            },
            ColumnData::FixedVector {
                dim: vdim,
                data: dst,
            },
        ) => {
            if bdim != vdim {
                return Err(SagaxError::ColumnBatch(format!(
                    "vector dim mismatch: batch {bdim} vs vector {vdim}"
                )));
            }
            let d = *bdim as usize;
            let rows = data
                .get(start * d..end * d)
                .ok_or_else(|| short_buffer("FixedVector"))?;
            dst.extend_from_slice(rows);
            // SAFETY: as above.
            unsafe { out.validity.lend(validity, start, count) };
        }
        (ColumnBufferRef::Json { values, validity }, ColumnData::Json(dst)) => {
            let rows = values.get(start..end).ok_or_else(|| short_buffer("Json"))?;
            dst.extend_from_slice(rows);
            // SAFETY: as above.
            unsafe { out.validity.lend(validity, start, count) };
        }
        (
            ColumnBufferRef::List {
                offsets,
                child,
                validity,
            },
            ColumnData::List {
                elem_type,
                offsets: doff,
                child: dchild,
            },
        ) => {
            // SAFETY: as above.
            unsafe { out.validity.lend(validity, start, count) };
            let offs = if count == 0 {
                &[][..]
            } else {
                offsets
                    .get(start..=end)
                    .ok_or_else(|| short_buffer("List offsets"))?
            };
            let mut sub_vec = ColumnVector::with_capacity(elem_type.clone(), 0);
            for pos in 0..count {
                if !out.validity.is_valid(pos) {
                    doff.push(dchild.len() as u32);
                    continue;
                }
                let (s_off, e_off) = match (offs.get(pos), offs.get(pos + 1)) {
                    (Some(&s), Some(&e)) => (s as usize, e as usize),
                    _ => return Err(short_buffer("List offsets")),
                };
                // SAFETY: as above; the child bind range-checks its buffers itself.
                unsafe { bind_column(child, s_off, e_off, None, &mut sub_vec)? };
                dchild.append_range(&sub_vec, 0, sub_vec.len(), None)?;
                doff.push(dchild.len() as u32);
            }
        }
        (buf_other, _) => {
            return Err(SagaxError::ColumnBatch(format!(
                "column buffer type {:?} does not match target vector type {:?}",
                core::mem::discriminant(buf_other),
                out.data_type
            )));
        }
    }
    Ok(())
}

/// Verify that a [`DataType`] matches a [`ColumnBufferRef`].
pub fn buffer_matches_type(buf: &ColumnBufferRef<'_>, ty: &DataType) -> bool {
    match (buf, ty) {
        (ColumnBufferRef::Null { .. }, DataType::Null)
        | (ColumnBufferRef::Bool { .. }, DataType::Bool)
        | (ColumnBufferRef::Int64 { .. }, DataType::Int64)
        | (ColumnBufferRef::Float64 { .. }, DataType::Float64)
        | (ColumnBufferRef::Timestamp { .. }, DataType::Timestamp)
        | (ColumnBufferRef::Utf8 { .. }, DataType::String)
        | (ColumnBufferRef::Binary { .. }, DataType::Bytes)
        | (ColumnBufferRef::Json { .. }, DataType::Json) => true,
        (ColumnBufferRef::FixedVector { dim: a, .. }, DataType::FixedVector(b)) => a == b,
        (ColumnBufferRef::List { child, .. }, DataType::List(elem)) => {
            buffer_matches_type(child, elem)
        }
        _ => false,
    }
}
