//! The row a host fallback fills: one setter per wanted field, written straight into the columns.
//!
//! Invariant: every wanted index is set exactly once; the decoder rejects a fallback that leaves
//! one unset, and a second set of an index is an error, so columns never get out of step.

use core::marker::PhantomData;

use sagax_core::{Result, SagaxError, ScalarValue};

use crate::string_view::StringView;
use crate::vector::{ColumnData, ColumnVector, put_at};

/// Destination of one fallback-decoded row, indexed by position in the wanted field list.
///
/// `'p` is the lifetime of the page the row came from: `set_str_in_page` and
/// `set_bytes_in_page` store a view of page bytes without copying, so they take `&'p` data.
pub struct FallbackRow<'a, 'p> {
    dst: &'a mut [ColumnVector],
    at: Option<usize>,
    arena: &'a mut crate::ChunkArena,
    set: &'a mut [bool],
    _page: PhantomData<&'p [u8]>,
}

fn mismatch() -> SagaxError {
    SagaxError::Layout("fallback value does not match the type of its column".to_owned())
}

impl<'a, 'p> FallbackRow<'a, 'p> {
    pub(super) fn new(
        dst: &'a mut [ColumnVector],
        at: Option<usize>,
        arena: &'a mut crate::ChunkArena,
        set: &'a mut [bool],
    ) -> Self {
        Self {
            dst,
            at,
            arena,
            set,
            _page: PhantomData,
        }
    }

    /// Number of wanted fields this row holds.
    pub fn len(&self) -> usize {
        self.dst.len()
    }

    /// Whether the row holds no wanted fields.
    pub fn is_empty(&self) -> bool {
        self.dst.is_empty()
    }

    /// Claim wanted index `i` for one write, returning its column and the shared state.
    fn take(
        &mut self,
        i: usize,
    ) -> Result<(&mut ColumnVector, Option<usize>, &mut crate::ChunkArena)> {
        let (Some(col), Some(set)) = (self.dst.get_mut(i), self.set.get_mut(i)) else {
            return Err(SagaxError::Layout(format!(
                "fallback field index {i} is out of range"
            )));
        };
        if core::mem::replace(set, true) {
            return Err(SagaxError::Layout(format!(
                "fallback field index {i} was set twice"
            )));
        }
        Ok((col, self.at, &mut *self.arena))
    }

    /// Set wanted field `i` to null.
    pub fn set_null(&mut self, i: usize) -> Result<()> {
        let (col, at, _) = self.take(i)?;
        col.push_null_at(at);
        Ok(())
    }

    /// Set wanted field `i` to a boolean.
    pub fn set_bool(&mut self, i: usize, v: bool) -> Result<()> {
        self.typed(i, &ScalarValue::Bool(v))
    }

    /// Set wanted field `i` to an integer (an `Int64` or `Float64` column).
    pub fn set_i64(&mut self, i: usize, v: i64) -> Result<()> {
        self.typed(i, &ScalarValue::Int64(v))
    }

    /// Set wanted field `i` to a float.
    pub fn set_f64(&mut self, i: usize, v: f64) -> Result<()> {
        self.typed(i, &ScalarValue::Float64(v))
    }

    /// Set wanted field `i` to a string that lives in the page: stored as a view, not copied.
    pub fn set_str_in_page(&mut self, i: usize, v: &'p str) -> Result<()> {
        let (col, at, _) = self.take(i)?;
        let ColumnData::String(dst) = &mut col.data else {
            return Err(mismatch());
        };
        // SAFETY: `v` is `'p` data of the page lent to this resume; every holder that outlives
        // the resume copies the view first, as for the views the layout decoder builds.
        let view = unsafe { StringView::from_borrowed(v.as_bytes()) };
        put_at(dst, &mut col.validity, at, view)
    }

    /// Set wanted field `i` to bytes that live in the page: stored as a view, not copied.
    pub fn set_bytes_in_page(&mut self, i: usize, v: &'p [u8]) -> Result<()> {
        let (col, at, _) = self.take(i)?;
        let ColumnData::Bytes(dst) = &mut col.data else {
            return Err(mismatch());
        };
        // SAFETY: as in `set_str_in_page`.
        let view = unsafe { StringView::from_borrowed(v) };
        put_at(dst, &mut col.validity, at, view)
    }

    /// Set wanted field `i` to a string the host built: copied into the chunk arena when long.
    pub fn set_str_copied(&mut self, i: usize, v: &str) -> Result<()> {
        let (col, at, arena) = self.take(i)?;
        let ColumnData::String(dst) = &mut col.data else {
            return Err(mismatch());
        };
        put_at(
            dst,
            &mut col.validity,
            at,
            StringView::from_arena(v.as_bytes(), arena),
        )
    }

    /// Set wanted field `i` to bytes the host built: copied into the chunk arena when long.
    pub fn set_bytes_copied(&mut self, i: usize, v: &[u8]) -> Result<()> {
        let (col, at, arena) = self.take(i)?;
        let ColumnData::Bytes(dst) = &mut col.data else {
            return Err(mismatch());
        };
        put_at(dst, &mut col.validity, at, StringView::from_arena(v, arena))
    }

    /// Set wanted field `i` from an owned scalar, with the column coercions of a pushed value.
    pub fn set_scalar(&mut self, i: usize, v: &ScalarValue) -> Result<()> {
        let (col, at, arena) = self.take(i)?;
        col.push_scalar_at(at, v, arena)
    }

    fn typed(&mut self, i: usize, v: &ScalarValue) -> Result<()> {
        let (col, at, arena) = self.take(i)?;
        col.push_scalar_at(at, v, arena).map_err(|_| mismatch())
    }
}
