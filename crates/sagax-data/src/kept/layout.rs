//! Page layout of a [`super::KeptStore`]: where each column's validity bits and values, the key
//! slots and the heap lie inside a page, and the 16-byte page view of a string.
//!
//! All offsets are relative to the page start and fit `u32`, so a page holds offsets, never
//! pointers, and moves between buffers, spill and workers as plain bytes. Every region starts on
//! an 8-byte boundary.

use sagax_core::{DataType, Result, SagaxError};

use super::pool::PAGE_MAX;

// The page words and views are written in little-endian order and read back as native values.
const _: () = assert!(cfg!(target_endian = "little"));

/// First word of every page, so a spilled page of another format is refused.
pub(super) const MAGIC: u32 = 0x4b50_4731;
/// Header bytes: magic, byte length, rows, column count, heap start, heap top, row capacity.
pub(super) const HEADER: usize = 32;
/// A `loc` with this bit set names an entry of the large value table instead of a heap offset.
pub(super) const LARGE_BIT: u32 = 1 << 31;
/// A value longer than this is stored out of line, so no single value fills a page.
pub(super) const LARGE_MIN: usize = PAGE_MAX / 4;
/// Bytes of one page view.
pub(super) const VIEW: usize = 16;
/// Bytes of one key slot: offset `u32`, length `u16`, cut column `u16`.
pub(super) const KEY_SLOT: usize = 8;
/// The `cut` of a key that no column cut.
pub const NO_CUT: u16 = u16::MAX;

/// Address of a kept row: the page number in the high bits and the row slot in the low 16 bits.
/// Page numbers rise with arrival and are never reused within a store.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct RowAddr(u64);

impl RowAddr {
    /// The address of row `slot` of page `page`.
    pub fn new(page: usize, slot: u16) -> Self {
        Self(((page as u64) << 16) | u64::from(slot))
    }

    /// Page number.
    pub fn page(self) -> usize {
        (self.0 >> 16) as usize
    }

    /// Row slot within its page.
    pub fn slot(self) -> usize {
        (self.0 & 0xffff) as usize
    }
}

/// How one column's values are stored.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    /// Untyped null: validity only.
    Null,
    /// One byte per row.
    Bool,
    /// One little-endian word per row.
    Int64,
    /// One word of float bits per row.
    Float64,
    /// One word per row.
    Timestamp,
    /// `dim` floats per row.
    Fixed(u32),
    /// A 16-byte page view of UTF-8 text.
    Str,
    /// A 16-byte page view of bytes.
    Bytes,
    /// `(loc, len)` of the serialized value.
    Json,
    /// `(loc, len)` of the serialized value.
    List,
    /// `(loc, len)` of the serialized value.
    Tuple,
    /// `w` bytes per row of caller-owned state (a multiple of 8), zero when the row is created,
    /// written only through [`super::KeptStore::region_mut`]. An `i128` total is two
    /// little-endian words of a region.
    Region(u32),
}

impl Kind {
    fn of(ty: &DataType) -> Self {
        match ty {
            DataType::Null => Self::Null,
            DataType::Bool => Self::Bool,
            DataType::Int64 => Self::Int64,
            DataType::Float64 => Self::Float64,
            DataType::Timestamp => Self::Timestamp,
            DataType::String => Self::Str,
            DataType::Bytes => Self::Bytes,
            DataType::Json => Self::Json,
            DataType::List(_) => Self::List,
            DataType::FixedVector(d) => Self::Fixed(*d),
            DataType::Tuple(_) => Self::Tuple,
        }
    }

    /// Whether the value is a string or bytes view.
    pub(super) fn is_view(self) -> bool {
        matches!(self, Self::Str | Self::Bytes)
    }

    /// Whether the column is a state region rather than a value column.
    pub(super) fn is_region(self) -> bool {
        matches!(self, Self::Region(_))
    }

    /// Whether the value is a serialized nested value.
    pub(super) fn is_nested(self) -> bool {
        matches!(self, Self::Json | Self::List | Self::Tuple)
    }

    /// Bytes of one row's value slot.
    fn width(self) -> Option<usize> {
        Some(match self {
            Self::Null => 0,
            Self::Bool => 1,
            Self::Int64 | Self::Float64 | Self::Timestamp => 8,
            Self::Fixed(d) => (d as usize).checked_mul(4)?,
            Self::Str | Self::Bytes => VIEW,
            Self::Json | Self::List | Self::Tuple => 8,
            Self::Region(w) => w as usize,
        })
    }
}

/// One kept column: its type and where its regions start in a page.
#[derive(Clone, Debug)]
pub(super) struct KeptCol {
    pub(super) ty: DataType,
    pub(super) kind: Kind,
    /// Start of the validity bits.
    pub(super) valid_off: u32,
    /// Start of the value slots.
    pub(super) data_off: u32,
}

impl KeptCol {
    /// Bytes of one row's value slot.
    pub(super) fn width(&self) -> usize {
        self.kind.width().unwrap_or(0)
    }
}

fn too_wide() -> SagaxError {
    SagaxError::Execution("a row is too wide to be kept by this query".to_owned())
}

fn align8(n: usize) -> Option<usize> {
    n.checked_add(7).map(|v| v & !7)
}

/// The fixed part of a page for a schema: column regions for `rpp` rows, then the key slots.
pub(super) struct Layout {
    /// The value columns (one per schema entry), then the state regions.
    pub(super) cols: Box<[KeptCol]>,
    /// Number of value columns: the leading entries of `cols`.
    pub(super) data_cols: usize,
    /// Rows a page holds.
    pub(super) rpp: u16,
    /// Offset of the key slots, when the store is keyed.
    pub(super) key_off: Option<u32>,
    /// Offset of the heap, which is the end of the fixed part.
    pub(super) heap_start: u32,
}

impl Layout {
    /// Lay out `schema` for at most `rows_per_page` rows, fewer when a row is so wide that
    /// `rows_per_page` rows would pass half of [`PAGE_MAX`]. A keyed store reserves a key slot per
    /// row. After the value columns come one state region per entry of `regions`, each that many
    /// bytes per row (a multiple of 8).
    pub(super) fn new(
        schema: &[DataType],
        regions: &[usize],
        rows_per_page: u16,
        keyed: bool,
    ) -> Result<Self> {
        let mut kinds: Vec<Kind> = schema.iter().map(Kind::of).collect();
        for &w in regions {
            if w == 0 || w & 7 != 0 {
                return Err(too_wide());
            }
            kinds.push(Kind::Region(u32::try_from(w).map_err(|_| too_wide())?));
        }
        let mut row_bytes = if keyed { KEY_SLOT } else { 0 };
        for k in &kinds {
            row_bytes = k
                .width()
                .and_then(|w| row_bytes.checked_add(w + 1))
                .ok_or_else(too_wide)?;
        }
        let fit = (PAGE_MAX / 2 / row_bytes.max(1)).max(1);
        let rpp = usize::from(rows_per_page.max(1)).min(fit);
        let mut at = HEADER;
        let mut cols = Vec::with_capacity(kinds.len());
        for (i, kind) in kinds.into_iter().enumerate() {
            let ty = schema.get(i).cloned().unwrap_or(DataType::Null);
            let valid_off = at;
            at = align8(rpp.div_ceil(8))
                .and_then(|b| at.checked_add(b))
                .ok_or_else(too_wide)?;
            let data_off = at;
            at = kind
                .width()
                .and_then(|w| w.checked_mul(rpp))
                .and_then(align8)
                .and_then(|b| at.checked_add(b))
                .ok_or_else(too_wide)?;
            cols.push(KeptCol {
                ty,
                kind,
                valid_off: u32::try_from(valid_off).map_err(|_| too_wide())?,
                data_off: u32::try_from(data_off).map_err(|_| too_wide())?,
            });
        }
        let key_off = keyed.then_some(at);
        if keyed {
            at = at.checked_add(KEY_SLOT * rpp).ok_or_else(too_wide)?;
        }
        if at >= LARGE_BIT as usize {
            return Err(too_wide());
        }
        Ok(Self {
            cols: cols.into_boxed_slice(),
            data_cols: schema.len(),
            rpp: u16::try_from(rpp).map_err(|_| too_wide())?,
            key_off: key_off.map(|k| k as u32),
            heap_start: at as u32,
        })
    }
}

#[inline]
pub(super) fn rd_u32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_addr_round_trips_and_orders_by_page_then_slot() {
        let a = RowAddr::new(3, 7);
        assert_eq!((a.page(), a.slot()), (3, 7));
        assert!(RowAddr::new(3, 65_535) < RowAddr::new(4, 0));
        assert!(RowAddr::new(3, 1) < RowAddr::new(3, 2));
    }

    #[test]
    fn regions_are_aligned_and_disjoint() {
        let schema = [
            DataType::Int64,
            DataType::Bool,
            DataType::String,
            DataType::FixedVector(3),
            DataType::Json,
        ];
        let l = Layout::new(&schema, &[], 100, true).unwrap();
        let mut end = HEADER;
        for c in l.cols.iter() {
            assert_eq!(c.valid_off as usize % 8, 0);
            assert_eq!(c.data_off as usize % 8, 0);
            assert!(c.valid_off as usize >= end);
            assert!(c.data_off > c.valid_off);
            end = c.data_off as usize + c.width() * 100;
        }
        let key_off = l.key_off.unwrap() as usize;
        assert!(key_off >= end && l.heap_start as usize >= key_off + KEY_SLOT * 100);
        assert_eq!(l.heap_start % 8, 0);
    }

    #[test]
    fn a_wide_row_lowers_the_rows_per_page() {
        let l = Layout::new(&[DataType::FixedVector(1536)], &[], 1024, false).unwrap();
        assert!(l.rpp < 1024 && l.rpp >= 1);
        assert!(l.heap_start as usize <= PAGE_MAX);
    }

    #[test]
    fn regions_follow_the_value_columns_and_must_be_whole_words() {
        let l = Layout::new(&[DataType::Int64, DataType::String], &[24, 16], 64, false).unwrap();
        assert_eq!((l.data_cols, l.cols.len()), (2, 4));
        assert_eq!(l.cols[2].kind, Kind::Region(24));
        assert_eq!(l.cols[3].width(), 16);
        assert!(l.cols[3].data_off > l.cols[2].data_off);
        assert!(Layout::new(&[DataType::Int64], &[12], 64, false).is_err());
        assert!(Layout::new(&[DataType::Int64], &[0], 64, false).is_err());
    }

    #[test]
    fn a_row_past_the_offset_range_is_an_error() {
        assert!(Layout::new(&[DataType::FixedVector(u32::MAX)], &[], 1, false).is_err());
    }
}
