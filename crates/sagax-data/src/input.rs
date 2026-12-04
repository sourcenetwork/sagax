//! Input contracts for row stores ([`RowPage`]) and column stores ([`ColumnBatch`]).
//!
//! Row pages hold borrowed `(key, value)` slices pointing into host storage blocks.
//! Column batches lend Arrow-compatible buffers directly without copying data bytes.

use sagax_core::{DataType, FieldId, JsonValue, Result, SagaxError};

use crate::bitmap::ValidityBitmap;
use crate::string_view::{ChunkArena, StringView};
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
    /// Materialize a slice `[start..end]` of this batch into `dst` [`DataChunk`] using the requested
    /// `projection` field order.
    ///
    /// # Safety
    /// For `Utf8` and `Binary` columns with values > 12 bytes, the batch's underlying `data` slice
    /// must outlive `dst`'s usage within the current `resume` step (or `copy_long_views` must be
    /// `true` to intern into `dst.arena`).
    pub unsafe fn load_chunk_range(
        &self,
        projection: &[FieldId],
        start: usize,
        end: usize,
        copy_long_views: bool,
        dst: &mut DataChunk,
    ) -> Result<()> {
        if start > end || end > self.len {
            return Err(SagaxError::ColumnBatch(format!(
                "invalid batch range {start}..{end} for batch len {}",
                self.len
            )));
        }
        let count = end - start;
        dst.reset();
        if dst.columns.len() != projection.len() {
            return Err(SagaxError::ColumnBatch(format!(
                "projection len {} does not match chunk columns {}",
                projection.len(),
                dst.columns.len()
            )));
        }

        for (col_idx, &fid) in projection.iter().enumerate() {
            let (_, buf) = self
                .columns
                .iter()
                .find(|(id, _)| *id == fid)
                .ok_or_else(|| {
                    SagaxError::ColumnBatch(format!("missing field {:?} in ColumnBatch", fid))
                })?;
            let vec_out = &mut dst.columns[col_idx];
            unsafe {
                load_column_slice(
                    buf,
                    start,
                    end,
                    None,
                    copy_long_views,
                    vec_out,
                    &mut dst.arena,
                )?
            };
        }
        dst.row_count = count;
        dst.selection.reset_flat(count);
        Ok(())
    }

    /// Materialize only the selected local rows (`selected_local` offsets relative to `start`) from `[start..end]`.
    ///
    /// # Safety
    /// Same lifetime contract as [`ColumnBatch::load_chunk_range`].
    pub unsafe fn load_selected_range(
        &self,
        projection: &[FieldId],
        start: usize,
        end: usize,
        selected_local: &[u16],
        copy_long_views: bool,
        dst: &mut DataChunk,
    ) -> Result<()> {
        if start > end || end > self.len {
            return Err(SagaxError::ColumnBatch(format!(
                "invalid batch range {start}..{end} for batch len {}",
                self.len
            )));
        }
        dst.reset();
        if dst.columns.len() != projection.len() {
            return Err(SagaxError::ColumnBatch(format!(
                "projection len {} does not match chunk columns {}",
                projection.len(),
                dst.columns.len()
            )));
        }
        for (col_idx, &fid) in projection.iter().enumerate() {
            let (_, buf) = self
                .columns
                .iter()
                .find(|(id, _)| *id == fid)
                .ok_or_else(|| {
                    SagaxError::ColumnBatch(format!("missing field {:?} in ColumnBatch", fid))
                })?;
            let vec_out = &mut dst.columns[col_idx];
            unsafe {
                load_column_slice(
                    buf,
                    start,
                    end,
                    Some(selected_local),
                    copy_long_views,
                    vec_out,
                    &mut dst.arena,
                )?
            };
        }
        dst.row_count = selected_local.len();
        dst.selection.reset_flat(selected_local.len());
        Ok(())
    }

    /// Borrow an `Int64`/`Timestamp` raw slice directly for zero-copy predicate evaluation.
    pub fn borrow_i64_slice(
        &self,
        fid: FieldId,
        start: usize,
        end: usize,
    ) -> Option<(&[i64], &[u8])> {
        if start > end || end > self.len {
            return None;
        }
        let (_, buf) = self.columns.iter().find(|(id, _)| *id == fid)?;
        match buf {
            ColumnBufferRef::Int64 { values, validity }
            | ColumnBufferRef::Timestamp { values, validity } => {
                if values.len() < end {
                    return None;
                }
                Some((&values[start..end], validity))
            }
            _ => None,
        }
    }

    /// Borrow a `Float64` raw slice directly for zero-copy predicate evaluation.
    pub fn borrow_f64_slice(
        &self,
        fid: FieldId,
        start: usize,
        end: usize,
    ) -> Option<(&[f64], &[u8])> {
        if start > end || end > self.len {
            return None;
        }
        let (_, buf) = self.columns.iter().find(|(id, _)| *id == fid)?;
        match buf {
            ColumnBufferRef::Float64 { values, validity } => {
                if values.len() < end {
                    return None;
                }
                Some((&values[start..end], validity))
            }
            _ => None,
        }
    }
}

unsafe fn load_column_slice(
    buf: &ColumnBufferRef<'_>,
    start: usize,
    end: usize,
    selected_local: Option<&[u16]>,
    copy_long_views: bool,
    out: &mut ColumnVector,
    arena: &mut ChunkArena,
) -> Result<()> {
    let count = selected_local.map_or(end - start, <[u16]>::len);
    out.clear();
    match (buf, &mut out.data) {
        (ColumnBufferRef::Null { len, .. }, ColumnData::Null) => {
            if *len < end {
                return Err(SagaxError::ColumnBatch(
                    "Null buffer shorter than batch length".to_owned(),
                ));
            }
            out.validity = ValidityBitmap::new_all_null(count);
        }
        (ColumnBufferRef::Bool { bits, validity }, ColumnData::Bool(dst)) => {
            if bits.len() * 8 < end {
                return Err(SagaxError::ColumnBatch(
                    "Bool buffer shorter than batch length".to_owned(),
                ));
            }
            dst.reserve(count);
            match selected_local {
                Some(sel) => {
                    for &loc in sel {
                        let i = start + loc as usize;
                        dst.push((bits[i / 8] >> (i % 8)) & 1);
                    }
                    out.validity = slice_selected_validity(validity, start, sel);
                }
                None => {
                    for i in start..end {
                        dst.push((bits[i / 8] >> (i % 8)) & 1);
                    }
                    out.validity = slice_validity(validity, start, end);
                }
            }
        }
        (ColumnBufferRef::Int64 { values, validity }, ColumnData::Int64(dst)) => {
            let dst = dst.owned_mut();
            if values.len() < end {
                return Err(SagaxError::ColumnBatch(
                    "Int64 buffer shorter than batch length".to_owned(),
                ));
            }
            match selected_local {
                Some(sel) => {
                    dst.reserve(count);
                    for &loc in sel {
                        dst.push(values[start + loc as usize]);
                    }
                    out.validity = slice_selected_validity(validity, start, sel);
                }
                None => {
                    dst.extend_from_slice(&values[start..end]);
                    out.validity = slice_validity(validity, start, end);
                }
            }
        }
        (ColumnBufferRef::Float64 { values, validity }, ColumnData::Float64(dst)) => {
            let dst = dst.owned_mut();
            if values.len() < end {
                return Err(SagaxError::ColumnBatch(
                    "Float64 buffer shorter than batch length".to_owned(),
                ));
            }
            match selected_local {
                Some(sel) => {
                    dst.reserve(count);
                    for &loc in sel {
                        dst.push(values[start + loc as usize]);
                    }
                    out.validity = slice_selected_validity(validity, start, sel);
                }
                None => {
                    dst.extend_from_slice(&values[start..end]);
                    out.validity = slice_validity(validity, start, end);
                }
            }
        }
        (ColumnBufferRef::Timestamp { values, validity }, ColumnData::Timestamp(dst)) => {
            let dst = dst.owned_mut();
            if values.len() < end {
                return Err(SagaxError::ColumnBatch(
                    "Timestamp buffer shorter than batch length".to_owned(),
                ));
            }
            match selected_local {
                Some(sel) => {
                    dst.reserve(count);
                    for &loc in sel {
                        dst.push(values[start + loc as usize]);
                    }
                    out.validity = slice_selected_validity(validity, start, sel);
                }
                None => {
                    dst.extend_from_slice(&values[start..end]);
                    out.validity = slice_validity(validity, start, end);
                }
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
            if offsets.len() <= end {
                return Err(SagaxError::ColumnBatch(
                    "offsets buffer shorter than batch length + 1".to_owned(),
                ));
            }
            let is_utf8 = matches!(buf, ColumnBufferRef::Utf8 { .. });
            dst.reserve(count);
            let val_bm = match selected_local {
                Some(sel) => slice_selected_validity(validity, start, sel),
                None => slice_validity(validity, start, end),
            };
            for pos in 0..count {
                if !val_bm.is_valid(pos) {
                    dst.push(StringView::EMPTY);
                    continue;
                }
                let i = match selected_local {
                    Some(sel) => start + sel[pos] as usize,
                    None => start + pos,
                };
                let s_off = usize::try_from(offsets[i]).map_err(|_| {
                    SagaxError::ColumnBatch("negative offset in column batch".to_owned())
                })?;
                let e_off = usize::try_from(offsets[i + 1]).map_err(|_| {
                    SagaxError::ColumnBatch("negative offset in column batch".to_owned())
                })?;
                if e_off < s_off || e_off > data.len() {
                    return Err(SagaxError::ColumnBatch(format!(
                        "invalid offset slice {s_off}..{e_off} for data len {}",
                        data.len()
                    )));
                }
                let slice = &data[s_off..e_off];
                if is_utf8 && core::str::from_utf8(slice).is_err() {
                    return Err(SagaxError::ColumnBatch(
                        "invalid UTF-8 in lent column batch".to_owned(),
                    ));
                }
                let view = if copy_long_views {
                    StringView::from_arena(slice, arena)
                } else {
                    unsafe { StringView::from_borrowed(slice) }
                };
                dst.push(view);
            }
            out.validity = val_bm;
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
            let need = end.checked_mul(d).ok_or_else(|| {
                SagaxError::ColumnBatch("FixedVector buffer size overflow".to_owned())
            })?;
            if data.len() < need {
                return Err(SagaxError::ColumnBatch(
                    "FixedVector buffer shorter than batch length * dim".to_owned(),
                ));
            }
            match selected_local {
                Some(sel) => {
                    dst.reserve(count * d);
                    for &loc in sel {
                        let i = start + loc as usize;
                        dst.extend_from_slice(&data[i * d..(i + 1) * d]);
                    }
                    out.validity = slice_selected_validity(validity, start, sel);
                }
                None => {
                    dst.extend_from_slice(&data[start * d..need]);
                    out.validity = slice_validity(validity, start, end);
                }
            }
        }
        (ColumnBufferRef::Json { values, validity }, ColumnData::Json(dst)) => {
            if values.len() < end {
                return Err(SagaxError::ColumnBatch(
                    "Json buffer shorter than batch length".to_owned(),
                ));
            }
            match selected_local {
                Some(sel) => {
                    dst.reserve(count);
                    for &loc in sel {
                        dst.push(values[start + loc as usize].clone());
                    }
                    out.validity = slice_selected_validity(validity, start, sel);
                }
                None => {
                    dst.extend_from_slice(&values[start..end]);
                    out.validity = slice_validity(validity, start, end);
                }
            }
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
            if offsets.len() <= end {
                return Err(SagaxError::ColumnBatch(
                    "List offsets buffer shorter than batch length + 1".to_owned(),
                ));
            }
            let val_bm = match selected_local {
                Some(sel) => slice_selected_validity(validity, start, sel),
                None => slice_validity(validity, start, end),
            };
            let mut sub_vec = ColumnVector::with_capacity(elem_type.clone(), 0);
            for pos in 0..count {
                if !val_bm.is_valid(pos) {
                    doff.push(dchild.len() as u32);
                    continue;
                }
                let i = match selected_local {
                    Some(sel) => start + sel[pos] as usize,
                    None => start + pos,
                };
                let s_off = usize::try_from(offsets[i]).map_err(|_| {
                    SagaxError::ColumnBatch("negative List offset in column batch".to_owned())
                })?;
                let e_off = usize::try_from(offsets[i + 1]).map_err(|_| {
                    SagaxError::ColumnBatch("negative List offset in column batch".to_owned())
                })?;
                if e_off < s_off {
                    return Err(SagaxError::ColumnBatch(
                        "descending List offsets".to_owned(),
                    ));
                }
                sub_vec.clear();
                unsafe {
                    load_column_slice(
                        child,
                        s_off,
                        e_off,
                        None,
                        copy_long_views,
                        &mut sub_vec,
                        arena,
                    )?
                };
                dchild.append_range(
                    &sub_vec,
                    0,
                    sub_vec.len(),
                    if copy_long_views { Some(arena) } else { None },
                )?;
                doff.push(dchild.len() as u32);
            }
            out.validity = val_bm;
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

fn slice_validity(bytes: &[u8], start: usize, end: usize) -> ValidityBitmap {
    let count = end - start;
    if bytes.is_empty() {
        return ValidityBitmap::new_all_valid(count);
    }
    // vertexia: allocates a fresh bitmap per chunk, so a lent column with a validity buffer
    // allocates per chunk; read the lent validity in place through a bit offset instead.
    let mut bm = ValidityBitmap::new_all_valid(count);
    for (local, global) in (start..end).enumerate() {
        let byte_idx = global / 8;
        let bit_idx = global % 8;
        let valid = bytes.get(byte_idx).is_some_and(|b| (b >> bit_idx) & 1 == 1);
        if !valid {
            bm.set(local, false);
        }
    }
    bm.recompute_all_valid();
    bm
}

fn slice_selected_validity(bytes: &[u8], start: usize, selected_local: &[u16]) -> ValidityBitmap {
    let count = selected_local.len();
    if bytes.is_empty() {
        return ValidityBitmap::new_all_valid(count);
    }
    // vertexia: allocates a fresh bitmap per chunk, so a lent column with a validity buffer
    // allocates per chunk; read the lent validity in place through a bit offset instead.
    let mut bm = ValidityBitmap::new_all_valid(count);
    for (pos, &loc) in selected_local.iter().enumerate() {
        let global = start + loc as usize;
        let byte_idx = global / 8;
        let bit_idx = global % 8;
        let valid = bytes.get(byte_idx).is_some_and(|b| (b >> bit_idx) & 1 == 1);
        if !valid {
            bm.set(pos, false);
        }
    }
    bm.recompute_all_valid();
    bm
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
