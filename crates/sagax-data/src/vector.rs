//! Typed column vectors and fixed-cap [`DataChunk`]s shared by both tiers.

use sagax_core::{DataType, JsonValue, Result, SagaxError, ScalarValue};

use crate::bitmap::{SelectionVector, ValidityBitmap};
use crate::buf::Buf;
use crate::string_view::{ChunkArena, StringView};

/// Homogeneous typed vector storage for up to [`crate::DEFAULT_CHUNK_CAP`] rows.
#[derive(Clone, Debug)]
pub enum ColumnData {
    /// Untyped null column (no payload buffer).
    Null,
    /// Packed booleans (`0` or `1` per row for SIMD-friendly vectorization).
    Bool(Vec<u8>),
    /// 64-bit signed integers.
    Int64(Buf<i64>),
    /// 64-bit IEEE floats.
    Float64(Buf<f64>),
    /// UTC nanosecond timestamps.
    Timestamp(Buf<i64>),
    /// 16-byte UTF-8 string views.
    String(Vec<StringView>),
    /// 16-byte raw byte views.
    Bytes(Vec<StringView>),
    /// Dynamic JSON values.
    Json(Vec<JsonValue>),
    /// Nested list column stored as Arrow-compatible `offsets` (`len + 1`) over `child`.
    List {
        /// Element type.
        elem_type: DataType,
        /// Start offsets (`row_count + 1` entries).
        offsets: Vec<u32>,
        /// Child element vector.
        child: Box<ColumnVector>,
    },
    /// Fixed-dimension `f32` embedding vectors stored flat (`row_count * dim` elements).
    FixedVector {
        /// Vector dimensionality.
        dim: u32,
        /// Contiguous element data.
        data: Vec<f32>,
    },
    /// Heterogeneous tuple rows (used inside nested `_group` and `NestJoin` columns).
    Tuple {
        /// Element schema.
        fields: Vec<DataType>,
        /// Row slices matching `fields`.
        rows: Vec<Vec<ScalarValue>>,
    },
}

/// Text of the error for a decode row that lies outside its chunk.
pub(crate) const OUTSIDE_CHUNK: &str = "decode row is outside its chunk";

/// A write at a row the column does not have.
pub(crate) struct OutsideChunk;

/// Why a flat column refused a scalar; `Copy`-sized, so a refusal builds no message.
pub(crate) enum FlatMiss {
    /// The scalar does not fit the column type.
    Mismatch,
    /// The row is outside the chunk.
    OutsideChunk,
    /// A string or bytes value is longer than a view can hold (`u32::MAX` bytes).
    TooLong,
    /// The arena's block was refused by the memory ledger.
    Budget {
        /// Bytes asked of the ledger.
        requested: usize,
        /// Bytes the ledger still had.
        available: usize,
    },
}

impl FlatMiss {
    /// The miss for an error from [`ChunkArena::view`]: a ledger refusal, else a value
    /// longer than a view holds.
    fn arena(e: SagaxError) -> Self {
        match e {
            SagaxError::MemoryBudgetExceeded {
                requested,
                available,
            } => Self::Budget {
                requested,
                available,
            },
            _ => Self::TooLong,
        }
    }
}

/// [`put_at`] without an error message: the one way it fails is a row outside its chunk.
#[inline(always)]
pub(crate) fn try_put_at<T>(
    vals: &mut Vec<T>,
    validity: &mut ValidityBitmap,
    at: Option<usize>,
    x: T,
) -> core::result::Result<(), OutsideChunk> {
    match at {
        None => {
            vals.push(x);
            validity.push(true);
        }
        Some(i) => {
            let slot = vals.get_mut(i).ok_or(OutsideChunk)?;
            *slot = x;
            validity.set(i, true);
        }
    }
    Ok(())
}

/// Store a valid row: appended when `at` is `None`, else written at row `at` of a column already
/// sized to its chunk width.
#[inline(always)]
pub(crate) fn put_at<T>(
    vals: &mut Vec<T>,
    validity: &mut ValidityBitmap,
    at: Option<usize>,
    x: T,
) -> Result<()> {
    try_put_at(vals, validity, at, x).map_err(|_| SagaxError::Layout(OUTSIDE_CHUNK.to_owned()))
}

/// Typed column vector paired with a [`ValidityBitmap`].
#[derive(Clone, Debug)]
pub struct ColumnVector {
    /// Column logical type.
    pub data_type: DataType,
    /// Value storage.
    pub data: ColumnData,
    /// Null/validity bitmap.
    pub validity: ValidityBitmap,
}

impl ColumnVector {
    /// Create an empty [`ColumnVector`] matching `data_type` with reserved `cap` rows.
    pub fn with_capacity(data_type: DataType, cap: usize) -> Self {
        let data = match &data_type {
            DataType::Null => ColumnData::Null,
            DataType::Bool => ColumnData::Bool(Vec::with_capacity(cap)),
            DataType::Int64 => ColumnData::Int64(Buf::with_capacity(cap)),
            DataType::Float64 => ColumnData::Float64(Buf::with_capacity(cap)),
            DataType::Timestamp => ColumnData::Timestamp(Buf::with_capacity(cap)),
            DataType::String => ColumnData::String(Vec::with_capacity(cap)),
            DataType::Bytes => ColumnData::Bytes(Vec::with_capacity(cap)),
            DataType::Json => ColumnData::Json(Vec::with_capacity(cap)),
            DataType::List(inner) => {
                let mut offsets = Vec::with_capacity(cap + 1);
                offsets.push(0);
                ColumnData::List {
                    elem_type: (**inner).clone(),
                    offsets,
                    child: Box::new(Self::with_capacity((**inner).clone(), cap)),
                }
            }
            DataType::FixedVector(dim) => ColumnData::FixedVector {
                dim: *dim,
                data: Vec::with_capacity(cap * (*dim as usize)),
            },
            DataType::Tuple(fields) => ColumnData::Tuple {
                fields: fields.clone(),
                rows: Vec::with_capacity(cap),
            },
        };
        Self {
            data_type,
            data,
            validity: ValidityBitmap::new_all_valid(0),
        }
    }

    /// Clear all rows while preserving allocated buffer capacities.
    pub fn clear(&mut self) {
        self.validity.clear();
        match &mut self.data {
            ColumnData::Null => {}
            ColumnData::Bool(v) => v.clear(),
            ColumnData::Int64(v) => v.clear(),
            ColumnData::Float64(v) => v.clear(),
            ColumnData::Timestamp(v) => v.clear(),
            ColumnData::String(v) | ColumnData::Bytes(v) => v.clear(),
            ColumnData::Json(v) => v.clear(),
            ColumnData::List { offsets, child, .. } => {
                offsets.clear();
                offsets.push(0);
                child.clear();
            }
            ColumnData::FixedVector { data, .. } => data.clear(),
            ColumnData::Tuple { rows, .. } => rows.clear(),
        }
    }

    /// Number of physical rows currently stored in this vector.
    pub fn len(&self) -> usize {
        self.validity.len()
    }

    /// Returns `true` if `len() == 0`.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Append a [`ScalarValue`] into this vector, interning >12B strings/bytes into `arena`.
    pub fn push_scalar(&mut self, val: &ScalarValue, arena: &mut ChunkArena) -> Result<()> {
        if val.is_null() {
            self.push_null();
            return Ok(());
        }
        self.put_scalar(None, val, arena)
    }

    /// Append a null slot (pushing default placeholder payload to keep indices aligned).
    pub fn push_null(&mut self) {
        self.validity.push(false);
        match &mut self.data {
            ColumnData::Null => {}
            ColumnData::Bool(v) => v.push(0),
            // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
            ColumnData::Int64(v) | ColumnData::Timestamp(v) => unsafe { v.vec_mut() }.push(0),
            // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
            ColumnData::Float64(v) => unsafe { v.vec_mut() }.push(0.0),
            ColumnData::String(v) | ColumnData::Bytes(v) => v.push(StringView::EMPTY),
            ColumnData::Json(v) => v.push(JsonValue::Null),
            ColumnData::List { offsets, child, .. } => {
                offsets.push(child.len() as u32);
            }
            ColumnData::FixedVector { dim, data } => {
                data.resize(data.len() + (*dim as usize), 0.0);
            }
            ColumnData::Tuple { rows, .. } => {
                rows.push(Vec::new());
            }
        }
    }

    /// Append null slots until the vector holds `len` rows. Flat types fill in one bulk resize.
    pub fn pad_nulls_to(&mut self, len: usize) {
        let cur = self.len();
        if cur >= len {
            return;
        }
        match &mut self.data {
            ColumnData::Bool(v) => v.resize(len, 0),
            ColumnData::Int64(v) | ColumnData::Timestamp(v) => v.owned_mut().resize(len, 0),
            ColumnData::Float64(v) => v.owned_mut().resize(len, 0.0),
            ColumnData::String(v) | ColumnData::Bytes(v) => v.resize(len, StringView::EMPTY),
            _ => {
                for _ in cur..len {
                    self.push_null();
                }
                return;
            }
        }
        self.validity.resize(len, false);
    }

    /// Borrow the first `len` values of an `Int64` column as `&[u64]` with identical bit
    /// representation, without copying. Returns `None` if the column is not `Int64` or shorter.
    #[inline]
    pub fn as_u64_slice(&self, len: usize) -> Option<&[u64]> {
        let ColumnData::Int64(vals) = &self.data else {
            return None;
        };
        let slice = vals.get(..len)?;
        // SAFETY: `i64` and `u64` have identical size, alignment, and valid bit patterns.
        Some(unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<u64>(), slice.len()) })
    }

    /// Whether every row is one fixed-width slot, so a row can be written at its own index.
    ///
    /// A staged row decode that fills the columns of a chunk at their page rows needs every
    /// destination column to be flat; the driver asks the columns themselves.
    pub fn is_flat(&self) -> bool {
        matches!(
            self.data,
            ColumnData::Null
                | ColumnData::Bool(_)
                | ColumnData::Int64(_)
                | ColumnData::Float64(_)
                | ColumnData::Timestamp(_)
                | ColumnData::String(_)
                | ColumnData::Bytes(_)
        )
    }

    /// Size a flat, empty column to `len` null rows in one step, keeping buffer capacity.
    pub(crate) fn reset_all_null(&mut self, len: usize) {
        match &mut self.data {
            ColumnData::Bool(v) => v.resize(len, 0),
            ColumnData::Int64(v) | ColumnData::Timestamp(v) => v.owned_mut().resize(len, 0),
            ColumnData::Float64(v) => v.owned_mut().resize(len, 0.0),
            ColumnData::String(v) | ColumnData::Bytes(v) => v.resize(len, StringView::EMPTY),
            _ => {}
        }
        self.validity.reset_all_null(len);
    }

    /// Return row `idx` of a flat column to the null placeholder.
    pub(crate) fn clear_at(&mut self, idx: usize) {
        self.validity.set(idx, false);
        match &mut self.data {
            ColumnData::Bool(v) => v.get_mut(idx).map(|x| *x = 0),
            ColumnData::Int64(v) | ColumnData::Timestamp(v) => {
                // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                unsafe { v.vec_mut() }.get_mut(idx).map(|x| *x = 0)
            }
            // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
            ColumnData::Float64(v) => unsafe { v.vec_mut() }.get_mut(idx).map(|x| *x = 0.0),
            ColumnData::String(v) | ColumnData::Bytes(v) => {
                v.get_mut(idx).map(|x| *x = StringView::EMPTY)
            }
            _ => None,
        };
    }

    /// Null row for a decode: a no-op when `at` names a flat row already null, else an append.
    pub(crate) fn push_null_at(&mut self, at: Option<usize>) {
        if at.is_none() || !self.is_flat() {
            self.push_null();
        }
    }

    /// [`Self::push_scalar`], or an in-place write at row `at` when the column is flat.
    pub(crate) fn push_scalar_at(
        &mut self,
        at: Option<usize>,
        val: &ScalarValue,
        arena: &mut ChunkArena,
    ) -> Result<()> {
        if at.is_none() || !self.is_flat() {
            return self.push_scalar(val, arena);
        }
        if val.is_null() {
            return Ok(());
        }
        self.put_scalar(at, val, arena)
    }

    /// The one scalar-to-column coercion table for flat columns: append when `at` is `None`,
    /// else write row `at`. A refusal is a plain value; [`Self::put_scalar`] words it. Inlined
    /// into its callers so the append path carries no `at` test.
    #[inline(always)]
    pub(crate) fn try_put_flat_scalar(
        &mut self,
        at: Option<usize>,
        val: &ScalarValue,
        arena: &mut ChunkArena,
    ) -> core::result::Result<(), FlatMiss> {
        let validity = &mut self.validity;
        let put = |r: core::result::Result<(), OutsideChunk>| r.map_err(|_| FlatMiss::OutsideChunk);
        match (&mut self.data, val) {
            (ColumnData::Null, _) => {
                if at.is_none() {
                    validity.push(false);
                }
                Ok(())
            }
            (ColumnData::Bool(v), ScalarValue::Bool(b)) => {
                put(try_put_at(v, validity, at, u8::from(*b)))
            }
            (ColumnData::Int64(v), ScalarValue::Int64(i)) => {
                // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                put(try_put_at(unsafe { v.vec_mut() }, validity, at, *i))
            }
            (ColumnData::Float64(v), ScalarValue::Float64(f)) => {
                // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                put(try_put_at(unsafe { v.vec_mut() }, validity, at, *f))
            }
            (ColumnData::Float64(v), ScalarValue::Int64(i)) => {
                // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                put(try_put_at(unsafe { v.vec_mut() }, validity, at, *i as f64))
            }
            (ColumnData::Timestamp(v), ScalarValue::Timestamp(t)) => {
                // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                put(try_put_at(unsafe { v.vec_mut() }, validity, at, *t))
            }
            (ColumnData::String(v), ScalarValue::String(s)) => {
                if u32::try_from(s.len()).is_err() {
                    return Err(FlatMiss::TooLong);
                }
                put(try_put_at(
                    v,
                    validity,
                    at,
                    arena.view(s.as_bytes()).map_err(FlatMiss::arena)?,
                ))
            }
            (ColumnData::Bytes(v), ScalarValue::Bytes(b)) => {
                if u32::try_from(b.len()).is_err() {
                    return Err(FlatMiss::TooLong);
                }
                put(try_put_at(
                    v,
                    validity,
                    at,
                    arena.view(b).map_err(FlatMiss::arena)?,
                ))
            }
            _ => Err(FlatMiss::Mismatch),
        }
    }

    /// Store a non-null scalar: a flat column through [`Self::try_put_flat_scalar`], every
    /// other column by appending. Inlined into both callers.
    #[inline(always)]
    fn put_scalar(
        &mut self,
        at: Option<usize>,
        val: &ScalarValue,
        arena: &mut ChunkArena,
    ) -> Result<()> {
        match self.try_put_flat_scalar(at, val, arena) {
            Ok(()) => Ok(()),
            Err(FlatMiss::OutsideChunk) => Err(SagaxError::Layout(OUTSIDE_CHUNK.to_owned())),
            Err(FlatMiss::TooLong) => {
                Err(SagaxError::Layout("value is longer than 4 GiB".to_owned()))
            }
            Err(FlatMiss::Budget {
                requested,
                available,
            }) => Err(SagaxError::MemoryBudgetExceeded {
                requested,
                available,
            }),
            Err(FlatMiss::Mismatch) => self.append_nested_scalar(val, arena),
        }
    }

    /// Append a scalar to a column that is not flat, or report that the value does not fit.
    fn append_nested_scalar(&mut self, val: &ScalarValue, arena: &mut ChunkArena) -> Result<()> {
        let validity = &mut self.validity;
        match (&mut self.data, val) {
            (ColumnData::Json(v), ScalarValue::Json(j)) => {
                v.push(j.clone());
                validity.push(true);
                Ok(())
            }
            (ColumnData::List { offsets, child, .. }, ScalarValue::List(items)) => {
                for item in items {
                    child.push_scalar(item, arena)?;
                }
                offsets.push(child.len() as u32);
                validity.push(true);
                Ok(())
            }
            (ColumnData::FixedVector { dim, data }, ScalarValue::FixedVector(vec)) => {
                if vec.len() != *dim as usize {
                    return Err(SagaxError::Execution(format!(
                        "expected vector dim {dim}, got {}",
                        vec.len()
                    )));
                }
                data.extend_from_slice(vec);
                validity.push(true);
                Ok(())
            }
            (ColumnData::Tuple { fields, rows }, ScalarValue::List(items)) => {
                if items.len() != fields.len() {
                    return Err(SagaxError::Execution(format!(
                        "expected tuple width {}, got {}",
                        fields.len(),
                        items.len()
                    )));
                }
                rows.push(items.clone());
                validity.push(true);
                Ok(())
            }
            _ => Err(SagaxError::Execution(format!(
                "type mismatch pushing a value into {:?}",
                self.data_type
            ))),
        }
    }

    /// Read row `idx` out as an owned [`ScalarValue`].
    ///
    /// # Safety
    /// Any non-inline [`StringView`] in this vector must still have live backing memory.
    pub unsafe fn get_scalar(&self, idx: usize) -> ScalarValue {
        if !self.validity.is_valid(idx) {
            return ScalarValue::Null;
        }
        match &self.data {
            ColumnData::Null => ScalarValue::Null,
            ColumnData::Bool(v) => ScalarValue::Bool(v[idx] != 0),
            ColumnData::Int64(v) => ScalarValue::Int64(v[idx]),
            ColumnData::Float64(v) => ScalarValue::Float64(v[idx]),
            ColumnData::Timestamp(v) => ScalarValue::Timestamp(v[idx]),
            ColumnData::String(v) => {
                let bytes = unsafe { v[idx].as_bytes() };
                ScalarValue::String(String::from_utf8_lossy(bytes).into_owned())
            }
            ColumnData::Bytes(v) => {
                let bytes = unsafe { v[idx].as_bytes() };
                ScalarValue::Bytes(bytes.to_vec())
            }
            ColumnData::Json(v) => ScalarValue::Json(v[idx].clone()),
            ColumnData::List { offsets, child, .. } => {
                let start = offsets[idx] as usize;
                let end = offsets[idx + 1] as usize;
                let mut items = Vec::with_capacity(end - start);
                for c in start..end {
                    items.push(unsafe { child.get_scalar(c) });
                }
                ScalarValue::List(items)
            }
            ColumnData::FixedVector { dim, data } => {
                let d = *dim as usize;
                let start = idx * d;
                ScalarValue::FixedVector(data[start..start + d].to_vec())
            }
            ColumnData::Tuple { rows, .. } => ScalarValue::List(rows[idx].clone()),
        }
    }

    fn append_single_row(
        &mut self,
        src: &Self,
        r: usize,
        arena_opt: Option<&mut ChunkArena>,
    ) -> Result<()> {
        if !src.validity.is_valid(r) {
            self.push_null();
            return Ok(());
        }
        match (&mut self.data, &src.data) {
            (ColumnData::Null, ColumnData::Null) => self.validity.push(false),
            (ColumnData::Bool(dst), ColumnData::Bool(s)) => {
                dst.push(s[r]);
                self.validity.push(true);
            }
            (ColumnData::String(dst), ColumnData::String(s))
            | (ColumnData::Bytes(dst), ColumnData::Bytes(s)) => {
                let view = s[r];
                let out_view = if !view.is_inline() {
                    if let Some(arena) = arena_opt {
                        // SAFETY: `src` backing page/arena is live during compaction.
                        let bytes = unsafe { view.as_bytes() };
                        arena.view(bytes)?
                    } else {
                        view
                    }
                } else {
                    view
                };
                dst.push(out_view);
                self.validity.push(true);
            }
            (ColumnData::Json(dst), ColumnData::Json(s)) => {
                dst.push(s[r].clone());
                self.validity.push(true);
            }
            (
                ColumnData::List {
                    offsets: doff,
                    child: dchild,
                    ..
                },
                ColumnData::List {
                    offsets: soff,
                    child: schild,
                    ..
                },
            ) => {
                let start = soff[r] as usize;
                let end = soff[r + 1] as usize;
                dchild.append_range(schild, start, end, arena_opt)?;
                doff.push(dchild.len() as u32);
                self.validity.push(true);
            }
            (
                ColumnData::FixedVector {
                    dim: dd,
                    data: ddata,
                },
                ColumnData::FixedVector {
                    dim: sd,
                    data: sdata,
                },
            ) if dd == sd => {
                let d = *dd as usize;
                ddata.extend_from_slice(&sdata[r * d..(r + 1) * d]);
                self.validity.push(true);
            }
            (ColumnData::Tuple { rows: drows, .. }, ColumnData::Tuple { rows: srows, .. }) => {
                drows.push(srows[r].clone());
                self.validity.push(true);
            }
            _ => {
                return Err(SagaxError::Execution(
                    "column type mismatch in append_selected".to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Append the physical rows `rows` of `src`. The numeric kinds run one hoisted loop over
    /// `src` as a slice into the owned destination; the rest go row by row.
    fn append_rows(
        &mut self,
        src: &Self,
        rows: impl Iterator<Item = usize>,
        mut arena: Option<&mut ChunkArena>,
    ) -> Result<()> {
        match (&mut self.data, &src.data) {
            (ColumnData::Int64(d), ColumnData::Int64(s))
            | (ColumnData::Timestamp(d), ColumnData::Timestamp(s)) => {
                copy_rows(d.owned_mut(), s, &mut self.validity, &src.validity, rows, 0);
            }
            (ColumnData::Float64(d), ColumnData::Float64(s)) => {
                copy_rows(
                    d.owned_mut(),
                    s,
                    &mut self.validity,
                    &src.validity,
                    rows,
                    0.0,
                );
            }
            _ => {
                for r in rows {
                    self.append_single_row(src, r, arena.as_deref_mut())?;
                }
            }
        }
        Ok(())
    }

    /// Whether a string or bytes view among rows `start..` has its value outside the view (longer
    /// than 12 bytes), so the view points at bytes that live elsewhere. Lists are inspected
    /// recursively across the elements owned by rows `start..`. Other column types hold no view.
    pub fn has_long_view_from(&self, start: usize) -> bool {
        match &self.data {
            ColumnData::String(v) | ColumnData::Bytes(v) => v
                .get(start..)
                .is_some_and(|tail| tail.iter().any(|view| !view.is_inline())),
            ColumnData::List { offsets, child, .. } => offsets
                .get(start)
                .is_some_and(|&child_start| child.has_long_view_from(child_start as usize)),
            _ => false,
        }
    }

    /// Whether this column holds any lent host buffer or non-inline string/bytes view
    /// pointing outside owned chunk memory.
    pub fn has_lent_data(&self) -> bool {
        if self.validity.is_lent() {
            return true;
        }
        match &self.data {
            ColumnData::Int64(b) | ColumnData::Timestamp(b) => b.is_lent(),
            ColumnData::Float64(b) => b.is_lent(),
            ColumnData::String(v) | ColumnData::Bytes(v) => v.iter().any(|s| !s.is_inline()),
            ColumnData::List { child, .. } => child.has_lent_data(),
            _ => false,
        }
    }

    /// Append a contiguous physical row range `start..end` from `src` into `self`.
    pub fn append_range(
        &mut self,
        src: &Self,
        start: usize,
        end: usize,
        copy_long_views_into: Option<&mut ChunkArena>,
    ) -> Result<()> {
        self.append_rows(src, start..end, copy_long_views_into)
    }

    /// Append selected rows from `src` at indices `sel` into `self`.
    ///
    /// For [`StringView`] columns, views move as 16 bytes when `arena` is shared or bytes are
    /// interned into `dst_arena` if cross-chunk independence is required.
    pub fn append_selected(
        &mut self,
        src: &Self,
        sel: &SelectionVector,
        copy_long_views_into: Option<&mut ChunkArena>,
    ) -> Result<()> {
        self.append_rows(
            src,
            (0..sel.len()).map(|pos| sel.get(pos) as usize),
            copy_long_views_into,
        )
    }
}

/// Append rows `rows` of `s` (null where `sv` says so) to `d`, one validity bit per row.
#[inline]
fn copy_rows<T: Copy>(
    d: &mut Vec<T>,
    s: &[T],
    validity: &mut ValidityBitmap,
    sv: &ValidityBitmap,
    rows: impl Iterator<Item = usize>,
    null: T,
) {
    for r in rows {
        if sv.is_valid(r) {
            d.push(s[r]);
            validity.push(true);
        } else {
            validity.push(false);
            d.push(null);
        }
    }
}

/// Chunk of columnar vectors processed together by a pipeline step.
#[derive(Debug)]
pub struct DataChunk {
    /// Column vectors.
    pub columns: Vec<ColumnVector>,
    /// Active selection vector over physical rows `0..row_count`.
    pub selection: SelectionVector,
    /// Total physical rows stored in the vectors.
    pub row_count: usize,
    /// Chunk-local arena for computed or compacted strings.
    pub arena: ChunkArena,
}

impl Default for DataChunk {
    fn default() -> Self {
        Self::empty()
    }
}

impl DataChunk {
    /// Construct an empty [`DataChunk`] with zero columns.
    pub fn empty() -> Self {
        Self {
            columns: Vec::new(),
            selection: SelectionVector::new_flat(0),
            row_count: 0,
            arena: ChunkArena::default(),
        }
    }

    /// Construct an empty [`DataChunk`] matching `schema` with preallocated vector capacity `cap`.
    pub fn with_schema(schema: &[DataType], cap: usize) -> Self {
        let columns = schema
            .iter()
            .map(|ty| ColumnVector::with_capacity(ty.clone(), cap))
            .collect();
        Self {
            columns,
            selection: SelectionVector::new_flat(0),
            row_count: 0,
            arena: ChunkArena::default(),
        }
    }

    /// Reset for `schema`, reusing existing column allocations when `schema` matches.
    pub fn reset_for_schema(&mut self, schema: &[DataType], cap: usize) {
        let same = self.columns.len() == schema.len()
            && self
                .columns
                .iter()
                .zip(schema.iter())
                .all(|(col, ty)| &col.data_type == ty);
        if same {
            self.reset();
            return;
        }
        self.columns.clear();
        self.columns.extend(
            schema
                .iter()
                .map(|ty| ColumnVector::with_capacity(ty.clone(), cap)),
        );
        self.selection.reset_flat(0);
        self.row_count = 0;
        self.arena.reset();
    }

    /// Clear every column, selection vector, and chunk arena while keeping allocations for reuse.
    pub fn reset(&mut self) {
        for col in &mut self.columns {
            col.clear();
        }
        self.selection.reset_flat(0);
        self.row_count = 0;
        self.arena.reset();
    }

    /// Number of selected active rows.
    #[inline]
    pub fn active_len(&self) -> usize {
        self.selection.len()
    }

    /// Whether any column holds lent buffers or non-inline views into host memory.
    pub fn has_lent_data(&self) -> bool {
        self.columns.iter().any(ColumnVector::has_lent_data)
    }

    /// Compact selected rows from `self` into `dst`, moving 16-byte string views without copying
    /// backing page bytes when `copy_long_views` is `false`.
    pub fn compact_into(&self, dst: &mut DataChunk, copy_long_views: bool) -> Result<()> {
        if dst.columns.len() != self.columns.len() {
            return Err(SagaxError::Execution(
                "target chunk schema length mismatch in compact_into".to_owned(),
            ));
        }
        let dst_before = dst.row_count;
        for (dst_col, src_col) in dst.columns.iter_mut().zip(self.columns.iter()) {
            let arena_ref = if copy_long_views {
                Some(&mut dst.arena)
            } else {
                None
            };
            dst_col.append_selected(src_col, &self.selection, arena_ref)?;
        }
        dst.row_count = dst
            .columns
            .first()
            .map_or(dst_before + self.selection.len(), ColumnVector::len);
        dst.selection.reset_flat(dst.row_count);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn send_sync<T: Send + Sync>() {}

    #[test]
    fn storage_types_stay_send_and_sync() {
        send_sync::<ColumnVector>();
        send_sync::<DataChunk>();
        send_sync::<ColumnData>();
        send_sync::<ValidityBitmap>();
        send_sync::<Buf<i64>>();
    }

    #[test]
    fn numeric_appends_keep_values_order_and_nulls() {
        let mut arena = ChunkArena::default();
        for (ty, mk) in [
            (
                DataType::Int64,
                (|i| ScalarValue::Int64(i * 7)) as fn(i64) -> ScalarValue,
            ),
            (DataType::Float64, |i| ScalarValue::Float64(i as f64 + 0.5)),
            (DataType::Timestamp, |i| ScalarValue::Timestamp(i * 3)),
        ] {
            let mut src = ColumnVector::with_capacity(ty.clone(), 8);
            for i in 0..8 {
                if i % 3 == 1 {
                    src.push_null();
                } else {
                    src.push_scalar(&mk(i), &mut arena).unwrap();
                }
            }
            let mut sel = SelectionVector::new_flat(0);
            sel.set_indices(&[6, 0, 1, 5]);
            let mut a = ColumnVector::with_capacity(ty.clone(), 8);
            a.append_selected(&src, &sel, None).unwrap();
            let mut b = ColumnVector::with_capacity(ty.clone(), 8);
            b.append_range(&src, 2, 7, None).unwrap();
            for (col, rows) in [(&a, vec![6usize, 0, 1, 5]), (&b, (2..7).collect())] {
                assert_eq!(col.len(), rows.len());
                for (k, &r) in rows.iter().enumerate() {
                    assert_eq!(col.validity.is_valid(k), src.validity.is_valid(r));
                    if src.validity.is_valid(r) {
                        // SAFETY: numeric columns hold no views.
                        let (got, want) = unsafe { (col.get_scalar(k), src.get_scalar(r)) };
                        assert_eq!(got, want, "{ty:?} row {r}");
                    }
                }
            }
        }
    }

    #[test]
    fn has_long_view_from_inspects_nested_lists() {
        let mut arena = ChunkArena::default();
        let mut list_col =
            ColumnVector::with_capacity(DataType::List(Box::new(DataType::String)), 4);
        list_col
            .push_scalar(
                &ScalarValue::List(vec![ScalarValue::String("short".to_owned())]),
                &mut arena,
            )
            .unwrap();
        assert!(!list_col.has_long_view_from(0));
        list_col.push_null();
        assert!(!list_col.has_long_view_from(0));
        list_col
            .push_scalar(
                &ScalarValue::List(vec![ScalarValue::String(
                    "longer-than-twelve-bytes".to_owned(),
                )]),
                &mut arena,
            )
            .unwrap();
        assert!(list_col.has_long_view_from(0));
        assert!(list_col.has_long_view_from(2));
        assert!(!list_col.has_long_view_from(3));

        let nested_ty = DataType::List(Box::new(DataType::List(Box::new(DataType::String))));
        let mut nested = ColumnVector::with_capacity(nested_ty, 2);
        nested
            .push_scalar(
                &ScalarValue::List(vec![ScalarValue::List(vec![ScalarValue::String(
                    "tiny".to_owned(),
                )])]),
                &mut arena,
            )
            .unwrap();
        assert!(!nested.has_long_view_from(0));
        nested
            .push_scalar(
                &ScalarValue::List(vec![ScalarValue::List(vec![ScalarValue::String(
                    "nested-long-string-view".to_owned(),
                )])]),
                &mut arena,
            )
            .unwrap();
        assert!(nested.has_long_view_from(0));
        assert!(nested.has_long_view_from(1));
        assert!(!nested.has_long_view_from(2));
    }
}
