//! Borrowed access to one cell or one row of a [`DataChunk`], honouring its selection.
//!
//! A [`CellRef`] points into the chunk's own buffers (page heaps, lent batches or the chunk
//! arena for strings), so reading it builds no owned value and allocates nothing. It is valid
//! only while the chunk and the memory its string views point into stay alive and unchanged.

use core::ops::Range;

use sagax_core::{JsonValue, Result, SagaxError, ScalarValue};

use crate::vector::{ColumnData, ColumnVector, DataChunk};

/// One borrowed value of a column.
#[derive(Clone, Debug)]
pub enum CellRef<'a> {
    /// SQL NULL.
    Null,
    /// Boolean.
    Bool(bool),
    /// Signed 64-bit integer.
    Int64(i64),
    /// 64-bit float.
    Float64(f64),
    /// UTC nanosecond timestamp.
    Timestamp(i64),
    /// UTF-8 string, borrowed from the chunk.
    Str(&'a str),
    /// Raw bytes, borrowed from the chunk.
    Bytes(&'a [u8]),
    /// JSON value.
    Json(&'a JsonValue),
    /// Fixed-dimension `f32` vector.
    FixedVector(&'a [f32]),
    /// Tuple fields.
    Tuple(&'a [ScalarValue]),
    /// List: the elements are rows `range` of `child`; read them with [`ColumnVector::cell`].
    List {
        /// Element column.
        child: &'a ColumnVector,
        /// Element rows of this list within `child`.
        range: Range<usize>,
    },
}

fn out_of_range() -> SagaxError {
    SagaxError::Execution("row or column is outside its chunk".to_owned())
}

impl ColumnVector {
    /// Borrow row `idx` (a physical row) without building an owned value.
    ///
    /// Returns an error when `idx` is outside the column or a string is not valid UTF-8.
    ///
    /// # Safety
    /// Any non-inline string or bytes view in this vector must still have live backing memory.
    pub unsafe fn cell(&self, idx: usize) -> Result<CellRef<'_>> {
        if idx >= self.validity.len() {
            return Err(out_of_range());
        }
        if !self.validity.is_valid(idx) {
            return Ok(CellRef::Null);
        }
        let cell = match &self.data {
            ColumnData::Null => CellRef::Null,
            ColumnData::Bool(v) => CellRef::Bool(*v.get(idx).ok_or_else(out_of_range)? != 0),
            ColumnData::Int64(v) => CellRef::Int64(*v.get(idx).ok_or_else(out_of_range)?),
            ColumnData::Float64(v) => CellRef::Float64(*v.get(idx).ok_or_else(out_of_range)?),
            ColumnData::Timestamp(v) => CellRef::Timestamp(*v.get(idx).ok_or_else(out_of_range)?),
            ColumnData::String(v) => {
                let view = v.get(idx).ok_or_else(out_of_range)?;
                // SAFETY: the caller guarantees the view's backing memory is live.
                let bytes = unsafe { view.as_bytes() };
                CellRef::Str(core::str::from_utf8(bytes).map_err(|_| {
                    SagaxError::Execution("a string value is not valid UTF-8".to_owned())
                })?)
            }
            ColumnData::Bytes(v) => {
                let view = v.get(idx).ok_or_else(out_of_range)?;
                // SAFETY: the caller guarantees the view's backing memory is live.
                CellRef::Bytes(unsafe { view.as_bytes() })
            }
            ColumnData::Json(v) => CellRef::Json(v.get(idx).ok_or_else(out_of_range)?),
            ColumnData::List { offsets, child, .. } => {
                let start = *offsets.get(idx).ok_or_else(out_of_range)? as usize;
                let end = *offsets.get(idx + 1).ok_or_else(out_of_range)? as usize;
                CellRef::List {
                    child,
                    range: start..end,
                }
            }
            ColumnData::FixedVector { dim, data } => {
                let d = *dim as usize;
                let start = idx.checked_mul(d).ok_or_else(out_of_range)?;
                CellRef::FixedVector(data.get(start..start + d).ok_or_else(out_of_range)?)
            }
            ColumnData::Tuple { rows, .. } => {
                CellRef::Tuple(rows.get(idx).ok_or_else(out_of_range)?.as_slice())
            }
        };
        Ok(cell)
    }
}

/// One selected row of a chunk.
#[derive(Clone, Copy, Debug)]
pub struct RowRef<'a> {
    chunk: &'a DataChunk,
    phys: usize,
}

impl<'a> RowRef<'a> {
    /// Number of columns.
    pub fn width(&self) -> usize {
        self.chunk.columns.len()
    }

    /// Borrow column `i` of this row; an error when the column does not exist.
    pub fn cell(&self, i: usize) -> Result<CellRef<'a>> {
        let col = self.chunk.columns.get(i).ok_or_else(out_of_range)?;
        // SAFETY: `DataChunk::rows` made the caller uphold the view lifetime contract.
        unsafe { col.cell(self.phys) }
    }
}

/// Iterator over the selected rows of a chunk, in selection order.
#[derive(Clone, Debug)]
pub struct Rows<'a> {
    chunk: &'a DataChunk,
    pos: usize,
}

impl<'a> Iterator for Rows<'a> {
    type Item = RowRef<'a>;

    #[inline]
    fn next(&mut self) -> Option<RowRef<'a>> {
        if self.pos >= self.chunk.selection.len() {
            return None;
        }
        let phys = self.chunk.selection.get(self.pos) as usize;
        self.pos += 1;
        Some(RowRef {
            chunk: self.chunk,
            phys,
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.chunk.selection.len().saturating_sub(self.pos);
        (n, Some(n))
    }
}

impl ExactSizeIterator for Rows<'_> {}

impl DataChunk {
    /// Iterate the selected rows as borrowed [`RowRef`]s, allocating nothing.
    ///
    /// # Safety
    /// Any non-inline string or bytes view in the chunk must still have live backing memory for
    /// as long as the rows and cells are read.
    pub unsafe fn rows(&self) -> Rows<'_> {
        Rows {
            chunk: self,
            pos: 0,
        }
    }
}
