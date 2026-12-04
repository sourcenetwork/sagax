//! [`KeptStore`]: rows kept together in charged, columnar pages, with large values out of line.
//!
//! A page is a block of bytes of offsets and values with no pointers, so it spills, reads back and
//! moves between workers as it is. Invariants: every page and large value buffer is charged
//! through [`RunMemory`] before it exists and given back through it; a page number is never
//! reused; a page is in exactly one of memory, spill or released; a read of a released page is an
//! error; no in-memory page refers to a large value that is only in spill unless the caller reads
//! it back first.

use sagax_core::{DataType, Result, SagaxError, SpillHandle};

use super::codec::read_value;
use super::layout::{KeptCol, Kind, LARGE_BIT, Layout, NO_CUT, RowAddr, rd_u32};
use super::pool::{ChargedVec, PageBuf, RunMemory};
use crate::cell::CellRef;

/// How a store is laid out and bounded.
#[derive(Clone, Copy, Debug)]
pub struct KeptConfig {
    /// Rows a page may hold (the run's chunk cap); a very wide row lowers it.
    pub rows_per_page: u16,
    /// Bytes of pages and large values the store may hold in memory before it must spill.
    pub budget: usize,
    /// Bytes reserved per row for an encoded sort key, or 0 for a store without keys.
    pub key_bound: usize,
}

/// One page in memory.
pub(super) struct Page {
    pub(super) buf: PageBuf,
    pub(super) rows: u16,
    pub(super) heap_top: u32,
}

/// See [`KeptStore::loc`].
pub(super) enum Loc<'a> {
    Bytes(&'a [u8]),
    Large { idx: usize, len: u32 },
}

pub(super) enum PageSlot {
    Mem(Page),
    Spilled { handle: SpillHandle, len: u32 },
    Released,
}

/// A page and the large values that arrived with it.
pub(super) struct PageEntry {
    pub(super) slot: PageSlot,
    /// Range of the large value table written while this page was open.
    pub(super) larges: (u32, u32),
    /// Marked by [`KeptStore::release_page`], freed at the next [`KeptStore::fence`].
    pub(super) retired: bool,
}

/// A value stored out of line: in memory, in spill, or both after a read back.
pub(super) struct LargeSlot {
    pub(super) len: u32,
    /// Written by a string column, so its bytes were checked as UTF-8 before they were stored.
    pub(super) utf8: bool,
    pub(super) mem: Option<PageBuf>,
    pub(super) spilled: Option<(SpillHandle, u64)>,
}

/// Rows kept in pages. See the module documentation.
pub struct KeptStore {
    pub(super) layout: Layout,
    pub(super) key_bound: usize,
    pub(super) pages: ChargedVec<PageEntry>,
    pub(super) larges: ChargedVec<LargeSlot>,
    pub(super) retired: ChargedVec<usize>,
    /// The page taking appends: always the newest one.
    pub(super) open: Option<usize>,
    pub(super) budget: usize,
    pub(super) held: usize,
    /// The spill slot all large values of this store go to, and the next write offset.
    pub(super) large_spill: Option<(SpillHandle, u64)>,
    pub(super) heap_bytes: u64,
    pub(super) heap_rows: u64,
    /// Heap bytes each row of the window being appended needs.
    pub(super) need: ChargedVec<u32>,
    /// Heap offset each row of the page being written was given.
    pub(super) offs: ChargedVec<u32>,
    /// Serialized nested values of the window that fit a page, charged; a longer one is measured
    /// only and serialized again into the buffer it goes to.
    pub(super) nested: ChargedVec<u8>,
    /// For each nested column and window row, its range in `nested`, or `(0, len)` for a value
    /// kept out of line, or `(0, 0)` for none.
    pub(super) spans: ChargedVec<(u32, u32)>,
}

pub(super) fn damaged() -> SagaxError {
    SagaxError::Spill("a page read back from the spill store is damaged".to_owned())
}

pub(super) fn not_in_memory() -> SagaxError {
    SagaxError::Execution("a kept value is not in memory and must be read back first".to_owned())
}

pub(super) fn released() -> SagaxError {
    SagaxError::Execution("a kept page was already released".to_owned())
}

/// A value longer than a view can describe (4 GiB) is refused, never cut.
pub(super) fn value_len(len: usize) -> Result<u32> {
    u32::try_from(len).map_err(|_| {
        SagaxError::Execution("a value longer than 4 GiB cannot be kept by this query".to_owned())
    })
}

/// Whether `e` is a refusal by the memory ledger.
pub(super) fn is_refusal(e: &SagaxError) -> bool {
    matches!(e, SagaxError::MemoryBudgetExceeded { .. })
}

/// Append to a charged vector, growing it in doubling steps through the ledger.
pub(super) fn push_charged<T>(v: &mut ChargedVec<T>, mem: &mut RunMemory, x: T) -> Result<()> {
    let x = match v.push(x) {
        Ok(()) => return Ok(()),
        Err(x) => x,
    };
    let grow = v.len().max(8);
    mem.reserve_vec(v, grow)?;
    v.push(x)
        .map_err(|_| SagaxError::Execution("memory accounting is out of balance".to_owned()))
}

impl KeptStore {
    /// An empty store for rows of `schema`.
    pub fn new(schema: &[DataType], cfg: KeptConfig) -> Result<Self> {
        Self::with_regions(schema, &[], cfg)
    }

    /// An empty store for rows of `schema` that also keeps a state region per entry of `regions`
    /// (bytes per row, a multiple of 8) after the value columns, as columns `schema.len()` on.
    /// A region is zero when its row is appended and is read and written only through
    /// [`KeptStore::region`] and [`KeptStore::region_mut`]; `append_selected` takes one source
    /// column per value column.
    pub fn with_regions(schema: &[DataType], regions: &[usize], cfg: KeptConfig) -> Result<Self> {
        if cfg.key_bound > usize::from(u16::MAX) {
            return Err(SagaxError::Execution(
                "a sort key may be at most 64 KiB".to_owned(),
            ));
        }
        let layout = Layout::new(schema, regions, cfg.rows_per_page, cfg.key_bound > 0)?;
        Ok(Self {
            layout,
            key_bound: cfg.key_bound,
            pages: ChargedVec::default(),
            larges: ChargedVec::default(),
            retired: ChargedVec::default(),
            open: None,
            budget: cfg.budget,
            held: 0,
            large_spill: None,
            heap_bytes: 0,
            heap_rows: 0,
            need: ChargedVec::default(),
            offs: ChargedVec::default(),
            nested: ChargedVec::default(),
            spans: ChargedVec::default(),
        })
    }

    /// Number of value columns kept (the state regions are not counted).
    pub fn width(&self) -> usize {
        self.layout.data_cols
    }

    /// Type of kept column `i`.
    pub fn col_type(&self, i: usize) -> Option<&DataType> {
        self.layout.cols.get(i).map(|c| &c.ty)
    }

    /// Rows one page holds.
    pub fn rows_per_page(&self) -> usize {
        usize::from(self.layout.rpp)
    }

    /// Bytes of the buffer of a page with no heap: the fixed part of one page, which is what a
    /// budget is divided by to count pages.
    pub fn fixed_page_bytes(&self) -> usize {
        super::pool::page_size_for(self.layout.heap_start as usize)
    }

    /// Page numbers handed out so far, released ones included.
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Bytes of pages and large values currently in memory.
    pub fn held(&self) -> usize {
        self.held
    }

    /// Bytes the store may hold in memory before it must spill.
    pub fn budget(&self) -> usize {
        self.budget
    }

    /// Rows of an in-memory page, or `None` when it is spilled or released.
    pub fn page_rows(&self, page: usize) -> Option<usize> {
        match &self.pages.as_slice().get(page)?.slot {
            PageSlot::Mem(p) => Some(usize::from(p.rows)),
            _ => None,
        }
    }

    /// Whether the page is in memory.
    pub fn is_resident(&self, page: usize) -> bool {
        self.page_rows(page).is_some()
    }

    /// Whether the page is in the spill store.
    pub fn is_spilled(&self, page: usize) -> bool {
        matches!(
            self.pages.as_slice().get(page).map(|e| &e.slot),
            Some(PageSlot::Spilled { .. })
        )
    }

    /// Whether the page was released and its memory freed.
    pub fn is_released(&self, page: usize) -> bool {
        matches!(
            self.pages.as_slice().get(page).map(|e| &e.slot),
            Some(PageSlot::Released)
        )
    }

    /// The bytes of an in-memory page, as they would be written to spill.
    pub fn page_bytes(&self, page: usize) -> Result<&[u8]> {
        let p = self.mem_page(page)?;
        p.buf.region(0, p.heap_top as usize)
    }

    pub(super) fn mem_page(&self, page: usize) -> Result<&Page> {
        match self.pages.as_slice().get(page).map(|e| &e.slot) {
            Some(PageSlot::Mem(p)) => Ok(p),
            Some(PageSlot::Spilled { .. }) => Err(SagaxError::Execution(
                "a kept page is in the spill store and must be read back first".to_owned(),
            )),
            Some(PageSlot::Released) => Err(released()),
            None => Err(SagaxError::Execution(
                "a row address is outside this store".to_owned(),
            )),
        }
    }

    /// The page and row slot of `addr`, checked to be a row of an in-memory page.
    pub(super) fn locate(&self, addr: RowAddr) -> Result<(&Page, usize)> {
        let p = self.mem_page(addr.page())?;
        if addr.slot() >= usize::from(p.rows) {
            return Err(SagaxError::Execution(
                "a row address is outside this store".to_owned(),
            ));
        }
        Ok((p, addr.slot()))
    }

    pub(super) fn col(&self, i: usize) -> Result<&KeptCol> {
        self.layout
            .cols
            .get(i)
            .ok_or_else(|| SagaxError::Execution("a kept column does not exist".to_owned()))
    }

    /// Where the bytes of a string, bytes or nested value slot are: in the slot itself or the
    /// page heap (borrowed), or in the large value table (not borrowed, since it may be spilled).
    pub(super) fn loc<'a>(&'a self, p: &'a Page, kc: &KeptCol, slot: usize) -> Result<Loc<'a>> {
        let width = kc.width();
        let at = kc.data_off as usize + slot * width;
        let raw = p.buf.region(at, width)?;
        let (len, loc) = if kc.kind.is_view() {
            let len = rd_u32(raw, 0).ok_or_else(damaged)?;
            if len <= 12 {
                return raw
                    .get(4..4 + len as usize)
                    .map(Loc::Bytes)
                    .ok_or_else(damaged);
            }
            (len, rd_u32(raw, 8).ok_or_else(damaged)?)
        } else {
            (
                rd_u32(raw, 4).ok_or_else(damaged)?,
                rd_u32(raw, 0).ok_or_else(damaged)?,
            )
        };
        if loc & LARGE_BIT != 0 {
            return Ok(Loc::Large {
                idx: (loc & !LARGE_BIT) as usize,
                len,
            });
        }
        let (loc, len) = (loc as usize, len as usize);
        let end = loc.checked_add(len).ok_or_else(damaged)?;
        if loc < self.layout.heap_start as usize || end > p.heap_top as usize {
            return Err(damaged());
        }
        p.buf.region(loc, len).map(Loc::Bytes)
    }

    /// The large value `idx` of length `len` if it is in memory; `None` when only in spill.
    pub(super) fn large_bytes(&self, idx: usize, len: u32) -> Result<Option<&[u8]>> {
        let l = self.larges.as_slice().get(idx).ok_or_else(damaged)?;
        if l.len != len {
            return Err(damaged());
        }
        l.mem
            .as_ref()
            .map(|b| b.region(0, len as usize))
            .transpose()
    }

    /// The bytes of a string, bytes or nested value slot; a large value must be in memory.
    pub(super) fn slot_bytes<'a>(
        &'a self,
        p: &'a Page,
        kc: &KeptCol,
        slot: usize,
    ) -> Result<&'a [u8]> {
        match self.loc(p, kc, slot)? {
            Loc::Bytes(b) => Ok(b),
            Loc::Large { idx, len } => self.large_bytes(idx, len)?.ok_or_else(not_in_memory),
        }
    }

    /// The encoded sort key of row `addr` and the key column that was cut (`None` when no column
    /// was). Empty for a store without keys.
    pub fn key(&self, addr: RowAddr) -> Result<(&[u8], Option<u16>)> {
        let ko = self
            .layout
            .key_off
            .ok_or_else(|| SagaxError::Execution("this store keeps no sort keys".to_owned()))?
            as usize;
        let (p, slot) = self.locate(addr)?;
        let raw = p.buf.region(ko + slot * 8, 8)?;
        let off = rd_u32(raw, 0).ok_or_else(damaged)? as usize;
        let tail: [u8; 4] = raw
            .get(4..8)
            .and_then(|b| b.try_into().ok())
            .ok_or_else(damaged)?;
        let len = usize::from(u16::from_le_bytes([tail[0], tail[1]]));
        let cut = u16::from_le_bytes([tail[2], tail[3]]);
        if off < self.layout.heap_start as usize || off + len > p.heap_top as usize {
            return Err(damaged());
        }
        Ok((p.buf.region(off, len)?, (cut != NO_CUT).then_some(cut)))
    }

    /// One borrowed value: a number, bool, string, bytes or float vector. A nested value (JSON,
    /// list, tuple) has no borrowed form; read it with [`KeptStore::owned`].
    pub fn cell(&self, addr: RowAddr, col: usize) -> Result<CellRef<'_>> {
        let kc = self.col(col)?;
        if kc.kind.is_region() {
            return Err(SagaxError::Execution(
                "a kept state region is read as bytes, not as a value".to_owned(),
            ));
        }
        let (p, slot) = self.locate(addr)?;
        if !self.is_valid(p, kc, slot)? {
            return Ok(CellRef::Null);
        }
        let word = |p: &Page| -> Result<[u8; 8]> {
            p.buf
                .region(kc.data_off as usize + slot * 8, 8)?
                .try_into()
                .map_err(|_| damaged())
        };
        Ok(match kc.kind {
            Kind::Null => CellRef::Null,
            Kind::Bool => CellRef::Bool(p.buf.region(kc.data_off as usize + slot, 1)?[0] != 0),
            Kind::Int64 => CellRef::Int64(i64::from_le_bytes(word(p)?)),
            Kind::Timestamp => CellRef::Timestamp(i64::from_le_bytes(word(p)?)),
            Kind::Float64 => CellRef::Float64(f64::from_le_bytes(word(p)?)),
            Kind::Fixed(d) => {
                let raw = p
                    .buf
                    .region(kc.data_off as usize + slot * d as usize * 4, d as usize * 4)?;
                // SAFETY: any four bytes are a valid f32; the bytes are 4-aligned (the region
                // starts on an 8-byte boundary and each row is a whole number of f32), checked
                // by the empty prefix and suffix below.
                let (pre, mid, post) = unsafe { raw.align_to::<f32>() };
                if !pre.is_empty() || !post.is_empty() {
                    return Err(damaged());
                }
                CellRef::FixedVector(mid)
            }
            Kind::Str => {
                let b = self.slot_bytes(p, kc, slot)?;
                // SAFETY: `append_selected` requires every valid String value to be UTF-8, the
                // bytes of a value column are never written again (only state regions are, by
                // `region_mut`), and a page or large value read back from spill is checked before
                // it is used.
                CellRef::Str(unsafe { core::str::from_utf8_unchecked(b) })
            }
            Kind::Bytes => CellRef::Bytes(self.slot_bytes(p, kc, slot)?),
            Kind::Json | Kind::List | Kind::Tuple => {
                return Err(SagaxError::Execution(
                    "a nested kept value is read as an owned value".to_owned(),
                ));
            }
            Kind::Region(_) => {
                return Err(SagaxError::Execution(
                    "a kept state region is read as bytes, not as a value".to_owned(),
                ));
            }
        })
    }

    pub(super) fn is_valid(&self, p: &Page, kc: &KeptCol, slot: usize) -> Result<bool> {
        let b = p.buf.region(kc.valid_off as usize + slot / 8, 1)?[0];
        Ok((b >> (slot % 8)) & 1 == 1)
    }

    /// One value of a nested column (JSON, list or tuple) as an owned value. A null is
    /// [`sagax_core::ScalarValue::Null`].
    pub fn owned(&self, addr: RowAddr, col: usize) -> Result<sagax_core::ScalarValue> {
        let kc = self.col(col)?;
        let (p, slot) = self.locate(addr)?;
        if !kc.kind.is_nested() {
            return Err(SagaxError::Execution(
                "only a nested kept value is read as an owned value".to_owned(),
            ));
        }
        if !self.is_valid(p, kc, slot)? {
            return Ok(sagax_core::ScalarValue::Null);
        }
        read_value(self.slot_bytes(p, kc, slot)?)
    }
}
