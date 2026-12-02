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
    /// Host-assigned page identifier for diagnostics and pinning.
    pub page_id: u64,
    /// Entries valid for the duration of the `resume` call.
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
                load_column_slice(buf, start, end, copy_long_views, vec_out, &mut dst.arena)?
            };
        }
        dst.row_count = count;
        dst.selection.reset_flat(count);
        Ok(())
    }
}

unsafe fn load_column_slice(
    buf: &ColumnBufferRef<'_>,
    start: usize,
    end: usize,
    copy_long_views: bool,
    out: &mut ColumnVector,
    arena: &mut ChunkArena,
) -> Result<()> {
    let count = end - start;
    out.clear();
    match (buf, &mut out.data) {
        (ColumnBufferRef::Bool { bits, validity }, ColumnData::Bool(dst)) => {
            if bits.len() * 8 < end {
                return Err(SagaxError::ColumnBatch(
                    "Bool buffer shorter than batch length".to_owned(),
                ));
            }
            dst.reserve(count);
            for i in start..end {
                let bit = (bits[i / 8] >> (i % 8)) & 1;
                dst.push(bit);
            }
            out.validity = slice_validity(validity, start, end);
        }
        (ColumnBufferRef::Int64 { values, validity }, ColumnData::Int64(dst)) => {
            if values.len() < end {
                return Err(SagaxError::ColumnBatch(
                    "Int64 buffer shorter than batch length".to_owned(),
                ));
            }
            dst.extend_from_slice(&values[start..end]);
            out.validity = slice_validity(validity, start, end);
        }
        (ColumnBufferRef::Float64 { values, validity }, ColumnData::Float64(dst)) => {
            if values.len() < end {
                return Err(SagaxError::ColumnBatch(
                    "Float64 buffer shorter than batch length".to_owned(),
                ));
            }
            dst.extend_from_slice(&values[start..end]);
            out.validity = slice_validity(validity, start, end);
        }
        (ColumnBufferRef::Timestamp { values, validity }, ColumnData::Timestamp(dst)) => {
            if values.len() < end {
                return Err(SagaxError::ColumnBatch(
                    "Timestamp buffer shorter than batch length".to_owned(),
                ));
            }
            dst.extend_from_slice(&values[start..end]);
            out.validity = slice_validity(validity, start, end);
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
            let val_bm = slice_validity(validity, start, end);
            for (local_idx, i) in (start..end).enumerate() {
                if !val_bm.is_valid(local_idx) {
                    dst.push(StringView::EMPTY);
                    continue;
                }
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
            let need = end * d;
            if data.len() < need {
                return Err(SagaxError::ColumnBatch(
                    "FixedVector buffer shorter than batch length * dim".to_owned(),
                ));
            }
            dst.extend_from_slice(&data[start * d..need]);
            out.validity = slice_validity(validity, start, end);
        }
        (ColumnBufferRef::Json { values, validity }, ColumnData::Json(dst)) => {
            if values.len() < end {
                return Err(SagaxError::ColumnBatch(
                    "Json buffer shorter than batch length".to_owned(),
                ));
            }
            dst.extend_from_slice(&values[start..end]);
            out.validity = slice_validity(validity, start, end);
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

/// Verify that a [`DataType`] matches a [`ColumnBufferRef`].
pub fn buffer_matches_type(buf: &ColumnBufferRef<'_>, ty: &DataType) -> bool {
    matches!(
        (buf, ty),
        (ColumnBufferRef::Bool { .. }, DataType::Bool)
            | (ColumnBufferRef::Int64 { .. }, DataType::Int64)
            | (ColumnBufferRef::Float64 { .. }, DataType::Float64)
            | (ColumnBufferRef::Timestamp { .. }, DataType::Timestamp)
            | (ColumnBufferRef::Utf8 { .. }, DataType::String)
            | (ColumnBufferRef::Binary { .. }, DataType::Bytes)
            | (ColumnBufferRef::Json { .. }, DataType::Json)
    ) || matches!(
        (buf, ty),
        (ColumnBufferRef::FixedVector { dim: a, .. }, DataType::FixedVector(b)) if a == b
    )
}
