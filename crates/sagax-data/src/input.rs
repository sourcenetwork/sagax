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
/// the next page the host may rewrite it. No view of a page is read after that, and every holder
/// that outlives the page (pending rows, the cross-chunk pack, blocking sinks, index keys, the
/// kept-row store) copies first. The same rule holds for the buffers of a [`ColumnBatch`].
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

impl<'a> ColumnBatch<'a> {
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
    /// [`ColumnBatch::check_columns`] must have passed for `projection` on this batch, and the
    /// buffers must stay readable and unchanged until `dst`'s columns are cleared (the driver does
    /// so before the host's borrow of the batch ends). No per-value writer may run on the bound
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
            dst.reserve(count);
            for i in start..end {
                dst.push((bits[i / 8] >> (i % 8)) & 1);
            }
            // SAFETY: the buffer outlives the binding (contract of `bind_range`).
            unsafe { out.validity.lend(validity, start, count) };
        }
        (ColumnBufferRef::Int64 { values, validity }, ColumnData::Int64(dst))
        | (ColumnBufferRef::Timestamp { values, validity }, ColumnData::Timestamp(dst)) => {
            // SAFETY: as above; `check_columns` ensured `values.len() >= end`.
            unsafe {
                dst.lend(&values[start..end]);
                out.validity.lend(validity, start, count);
            }
        }
        (ColumnBufferRef::Float64 { values, validity }, ColumnData::Float64(dst)) => {
            // SAFETY: as above.
            unsafe {
                dst.lend(&values[start..end]);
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
            let offs = &offsets[start..=end];
            match sel {
                None => {
                    dst.reserve(count);
                    for w in offs.windows(2) {
                        // SAFETY: `check_columns` ensured `0 <= w[0] <= w[1] <= data.len()`.
                        let bytes = unsafe { data.get_unchecked(w[0] as usize..w[1] as usize) };
                        // SAFETY: the data buffer outlives the binding.
                        dst.push(unsafe { StringView::from_borrowed(bytes) });
                    }
                }
                Some(sel) => {
                    dst.resize(count, StringView::EMPTY);
                    for p in 0..sel.len() {
                        let i = sel.get(p) as usize;
                        // SAFETY: as above, for the row `i < count` of the checked batch.
                        let bytes =
                            unsafe { data.get_unchecked(offs[i] as usize..offs[i + 1] as usize) };
                        // SAFETY: the data buffer outlives the binding.
                        dst[i] = unsafe { StringView::from_borrowed(bytes) };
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
            dst.extend_from_slice(&data[start * d..end * d]);
            // SAFETY: as above.
            unsafe { out.validity.lend(validity, start, count) };
        }
        (ColumnBufferRef::Json { values, validity }, ColumnData::Json(dst)) => {
            dst.extend_from_slice(&values[start..end]);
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
            let mut sub_vec = ColumnVector::with_capacity(elem_type.clone(), 0);
            for pos in 0..count {
                if !out.validity.is_valid(pos) {
                    doff.push(dchild.len() as u32);
                    continue;
                }
                let (s_off, e_off) = (
                    offsets[start + pos] as usize,
                    offsets[start + pos + 1] as usize,
                );
                // SAFETY: the child buffer was checked over `0..offsets[len]` by `check_columns`.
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
