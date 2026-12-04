//! `KeptStore::append_selected`: copy the selected rows of a chunk into pages.
//!
//! Per call and page one pass measures the heap the rows need, so a page is sized from the data
//! and a short count is decided before a byte is written. Fixed columns are then copied column by
//! column from the selected positions into one bounds-checked region per chunk and column; the
//! column type is matched once per column. Long values go to the page heap, a value longer than a
//! quarter of [`PAGE_MAX`] out of line. Sort keys are encoded row by row into heap space reserved
//! for the largest key, so there is no overflow and no retry.

use sagax_core::{Dialect, NullOrder, ParamValue, Result, SagaxError, SortDir, SpillStore};

use super::codec::write_cell;
use super::layout::{KeptCol, Kind, LARGE_BIT, LARGE_MIN, NO_CUT, RowAddr};
use super::pool::{PAGE_MAX, PageBuf, RunMemory, page_size_for};
use super::spill::{put_header, write_large};
use super::store::{
    KeptStore, LargeSlot, Page, PageEntry, PageSlot, is_refusal, push_charged, value_len,
};
use crate::bitmap::SelectionVector;
use crate::cell::CellRef;
use crate::string_view::StringView;
use crate::vector::{ColumnData, ColumnVector, DataChunk};

/// One key column of a sorted store.
#[derive(Clone, Copy, Debug)]
pub struct KeyCol {
    /// Column of the input chunk holding the key value.
    pub col: usize,
    /// Sort direction.
    pub dir: SortDir,
    /// Where NULL sorts.
    pub nulls: NullOrder,
}

/// How a sort key is encoded: the dialect, the key columns, and the bytes of encoded value each
/// column keeps before it is cut.
pub struct KeySpec<'a> {
    /// The dialect whose encoder writes the key.
    pub dialect: &'a dyn Dialect,
    /// Key columns in order.
    pub cols: &'a [KeyCol],
    /// Encoded bytes kept per column, after its marker.
    pub width: usize,
}

impl KeySpec<'_> {
    /// The most bytes one encoded key takes: a marker and `width` bytes per column.
    pub fn bound(&self) -> usize {
        self.cols.len().saturating_mul(self.width.saturating_add(1))
    }
}

/// What to append: the selected rows of `chunk` from position `from` on.
pub struct AppendSrc<'a> {
    /// The input chunk.
    pub chunk: &'a DataChunk,
    /// First selected position to append; a store that filled up resumes here.
    pub from: usize,
    /// For each kept column, the chunk column that supplies it.
    pub cols: &'a [usize],
    /// The key encoding, for a store made with a key bound; `None` otherwise.
    pub keys: Option<&'a KeySpec<'a>>,
}

#[cfg(test)]
thread_local! {
    /// Rows measured by the current thread, so a test can see a chunk is measured once.
    pub(super) static MEASURED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct Measure {
    total: usize,
    any_large: bool,
}

fn mismatch() -> SagaxError {
    SagaxError::Execution("a column does not match the kept row layout".to_owned())
}

fn outside() -> SagaxError {
    SagaxError::Execution("a row is outside its chunk".to_owned())
}

fn param_of<'a>(c: &'a CellRef<'a>) -> Option<ParamValue<'a>> {
    Some(match c {
        CellRef::Null => ParamValue::Null,
        CellRef::Bool(b) => ParamValue::Bool(*b),
        CellRef::Int64(i) => ParamValue::Int64(*i),
        CellRef::Float64(f) => ParamValue::Float64(*f),
        CellRef::Timestamp(t) => ParamValue::Timestamp(*t),
        CellRef::Str(s) => ParamValue::String(s),
        CellRef::Bytes(b) => ParamValue::Bytes(b),
        CellRef::Json(j) => ParamValue::Json(j),
        CellRef::FixedVector(v) => ParamValue::FixedVector(v),
        CellRef::Tuple(t) => ParamValue::List(t),
        CellRef::List { .. } => return None,
    })
}

fn view_data(col: &ColumnVector) -> Result<&[StringView]> {
    match &col.data {
        ColumnData::String(v) | ColumnData::Bytes(v) => Ok(v),
        _ => Err(mismatch()),
    }
}

/// Copy fixed width values of the selected positions into `count` word slots of the page.
fn write_words<T: Copy>(
    buf: &mut PageBuf,
    at: usize,
    v: &[T],
    sel: &SelectionVector,
    from: usize,
    count: usize,
    bits: impl Fn(T) -> u64,
) -> Result<()> {
    let dst = buf.region_mut(at, count * 8)?;
    for (i, d) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let x = *v.get(sel.get(from + i) as usize).ok_or_else(outside)?;
        d.copy_from_slice(&bits(x).to_le_bytes());
    }
    Ok(())
}

/// A page row whose value is out of line: its slot names the large value `idx`.
fn put_large_slot(slot: &mut [u8], kind: Kind, len: u32, prefix: [u8; 4], idx: u32) -> Result<()> {
    let loc = (LARGE_BIT | idx).to_le_bytes();
    if kind.is_view() {
        put(slot, 0, &len.to_le_bytes())?;
        put(slot, 4, &prefix)?;
        put(slot, 8, &loc)
    } else {
        put(slot, 0, &loc)?;
        put(slot, 4, &len.to_le_bytes())
    }
}

/// Copy `bytes` to offset `at` of a slot, or fail when the slot is too short for it.
fn put(slot: &mut [u8], at: usize, bytes: &[u8]) -> Result<()> {
    slot.get_mut(at..at + bytes.len())
        .ok_or_else(mismatch)?
        .copy_from_slice(bytes);
    Ok(())
}

impl KeptStore {
    /// Append the selected rows of `src.chunk` from position `src.from`, writing each new row's
    /// address to `addrs_out` (which must hold at least the rows left), and return how many rows
    /// were appended. Fewer than the rows left means the store is at its budget or the ledger
    /// refused memory while it holds some: spill or release a page, then call again with `from`
    /// advanced by the count. With nothing held a refusal is the error. A string longer than a
    /// quarter of [`PAGE_MAX`] is stored out of line, one larger than the whole budget goes
    /// straight to the spill store. A value past 4 GiB is an error, never a cut.
    ///
    /// # Safety
    /// Every non-inline string or bytes view in the chunk's kept and key columns must still have
    /// live backing memory, and every valid value of a `String` column must be UTF-8:
    /// [`KeptStore::cell`] hands the stored bytes out as `&str` without a second check.
    pub unsafe fn append_selected(
        &mut self,
        src: &AppendSrc<'_>,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
        addrs_out: &mut [RowAddr],
    ) -> Result<usize> {
        let n = src.chunk.selection.len();
        self.check_source(src, n, addrs_out.len())?;
        self.need.clear();
        let rpp = self.rows_per_page();
        mem.reserve_vec(&mut self.need, rpp)?;
        // write_rows sets each slot before it reads it, so the vector is sized once per store.
        let have = self.offs.len();
        if have < rpp {
            mem.reserve_vec(&mut self.offs, rpp - have)?;
            if !self.offs.resize_within(rpp, 0) {
                return Err(mismatch());
            }
        }
        let mut pos = src.from;
        // The window is measured once and consumed page by page; it is measured again only when
        // its rows are used up, so a chunk costs one measuring pass however many pages it fills.
        let (mut base, mut len) = (pos, 0);
        let mut m = Measure {
            total: 0,
            any_large: false,
        };
        while pos < n {
            if pos >= base + len {
                (base, len) = (pos, (n - pos).min(rpp));
                // SAFETY: forwarded from this function's contract.
                m = unsafe { self.measure(src, base, len)? };
            }
            let off = pos - base;
            let window = len - off;
            let Some((pi, mut count)) = self.fit(&m, off, window, mem)? else {
                break;
            };
            let mut stalled = false;
            if m.any_large {
                // SAFETY: as above.
                (count, stalled) =
                    unsafe { self.place_larges(src, pi, (pos, off), count, mem, spill)? };
            }
            if count > 0 {
                let out = addrs_out.get_mut(pos - src.from..).ok_or_else(outside)?;
                // SAFETY: as above.
                unsafe { self.write_rows(pi, src, (pos, off), count, out)? };
                let used = self
                    .need
                    .as_slice()
                    .get(off..off + count)
                    .ok_or_else(outside)?;
                m.total = m
                    .total
                    .saturating_sub(used.iter().map(|&n| n as usize).sum());
                pos += count;
            }
            if stalled {
                break;
            }
        }
        Ok(pos - src.from)
    }

    fn check_source(&self, src: &AppendSrc<'_>, n: usize, room: usize) -> Result<()> {
        if src.from > n || src.cols.len() != self.layout.cols.len() {
            return Err(mismatch());
        }
        if room < n - src.from {
            return Err(SagaxError::Execution(
                "the address slice is shorter than the rows to append".to_owned(),
            ));
        }
        for (kc, &ci) in self.layout.cols.iter().zip(src.cols) {
            let col = src.chunk.columns.get(ci).ok_or_else(mismatch)?;
            if col.data_type != kc.ty {
                return Err(mismatch());
            }
        }
        match src.keys {
            Some(k) if self.key_bound > 0 && k.bound() == self.key_bound => {
                if k.cols.iter().any(|c| c.col >= src.chunk.columns.len()) {
                    return Err(mismatch());
                }
                Ok(())
            }
            None if self.key_bound == 0 => Ok(()),
            _ => Err(SagaxError::Execution(
                "the sort key does not match this kept store".to_owned(),
            )),
        }
    }

    /// Heap bytes each of the next `window` rows needs, with nested values serialized into the
    /// scratch.
    unsafe fn measure(
        &mut self,
        src: &AppendSrc<'_>,
        pos: usize,
        window: usize,
    ) -> Result<Measure> {
        #[cfg(test)]
        MEASURED.with(|c| c.set(c.get() + window));
        let sel = &src.chunk.selection;
        let fill = u32::try_from(self.key_bound).unwrap_or(u32::MAX);
        if !self.need.resize_within(window, fill) {
            return Err(mismatch());
        }
        self.need.as_mut_slice().fill(fill);
        self.nested.clear();
        let rpp = self.rows_per_page();
        let nested_cols = self
            .layout
            .cols
            .iter()
            .filter(|c| c.kind.is_nested())
            .count();
        self.spans.clear();
        self.spans.resize(nested_cols * rpp, (0, 0));
        let mut any_large = false;
        let mut nci = 0;
        for (kc, &ci) in self.layout.cols.iter().zip(src.cols) {
            let col = src.chunk.columns.get(ci).ok_or_else(mismatch)?;
            let need = self.need.as_mut_slice();
            if kc.kind.is_view() {
                let v = view_data(col)?;
                for (i, n) in need.iter_mut().enumerate() {
                    let phys = sel.get(pos + i) as usize;
                    if !col.validity.is_valid(phys) {
                        continue;
                    }
                    let len = v.get(phys).ok_or_else(outside)?.len() as usize;
                    if len > LARGE_MIN {
                        any_large = true;
                    } else if len > 12 {
                        *n = n.saturating_add(len as u32);
                    }
                }
            } else if kc.kind.is_nested() {
                for (i, n) in need.iter_mut().enumerate() {
                    let phys = sel.get(pos + i) as usize;
                    if !col.validity.is_valid(phys) {
                        continue;
                    }
                    // SAFETY: forwarded from the caller's contract.
                    let cell = unsafe { col.cell(phys)? };
                    let start = self.nested.len();
                    // SAFETY: as above.
                    unsafe { write_cell(&mut self.nested, &cell, 0)? };
                    let len = self.nested.len() - start;
                    value_len(len)?;
                    let end = u32::try_from(self.nested.len()).map_err(|_| mismatch())?;
                    *self.spans.get_mut(nci * rpp + i).ok_or_else(outside)? = (start as u32, end);
                    if len > LARGE_MIN {
                        any_large = true;
                    } else {
                        *n = n.saturating_add(len as u32);
                    }
                }
                nci += 1;
            }
        }
        let total = self.need.as_slice().iter().map(|&n| n as usize).sum();
        Ok(Measure { total, any_large })
    }

    /// The open page and how many of the window's rows it takes, opening a page when the open one
    /// takes none; `None` when the store must spill first.
    fn fit(
        &mut self,
        m: &Measure,
        off: usize,
        window: usize,
        mem: &mut RunMemory,
    ) -> Result<Option<(usize, usize)>> {
        for _ in 0..2 {
            if let Some(pi) = self.open
                && let Ok(p) = self.mem_page(pi)
            {
                let free_heap = p.buf.len_bytes() - p.heap_top as usize;
                let free_rows = self.rows_per_page() - usize::from(p.rows);
                let mut acc = 0usize;
                let count = self
                    .need
                    .as_slice()
                    .get(off..off + window.min(free_rows))
                    .ok_or_else(outside)?
                    .iter()
                    .take_while(|&&n| {
                        acc += n as usize;
                        acc <= free_heap
                    })
                    .count();
                if count > 0 {
                    return Ok(Some((pi, count)));
                }
                self.open = None;
            }
            if !self.open_page(m, off, window, mem)? {
                return Ok(None);
            }
        }
        Err(SagaxError::Execution(
            "a kept page cannot hold a single row".to_owned(),
        ))
    }

    /// Open a page sized from the window's heap need or the running bytes per row, whichever is
    /// larger, up to [`PAGE_MAX`] unless one row needs more. `false` when the store is at its
    /// budget or the ledger refused and there is something to spill.
    fn open_page(
        &mut self,
        m: &Measure,
        off: usize,
        window: usize,
        mem: &mut RunMemory,
    ) -> Result<bool> {
        let heap_start = self.layout.heap_start as usize;
        let first = self.need.as_slice().get(off).copied().unwrap_or(0) as usize;
        let per_row = self
            .heap_bytes
            .checked_div(self.heap_rows)
            .map_or(m.total / window.max(1), |v| v as usize);
        let want = m.total.max(per_row.saturating_mul(self.rows_per_page()));
        let min_size = heap_start.saturating_add(first);
        let size_want = heap_start
            .saturating_add(want)
            .min(PAGE_MAX.max(min_size))
            .max(min_size);
        if page_size_for(size_want) >= LARGE_BIT as usize {
            return Err(SagaxError::Execution(
                "a row is too wide to be kept by this query".to_owned(),
            ));
        }
        if self.held > 0 && self.held + page_size_for(size_want) > self.budget {
            return Ok(false);
        }
        let grow = self.pages.len().max(8);
        if !self.pages.has_room()
            && let Err(e) = mem.reserve_vec(&mut self.pages, grow)
        {
            return if is_refusal(&e) && self.held > 0 {
                Ok(false)
            } else {
                Err(e)
            };
        }
        let mut buf = match mem.take_page(size_want) {
            Ok(b) => b,
            Err(e) if is_refusal(&e) && self.held > 0 => return Ok(false),
            Err(e) => return Err(e),
        };
        // Only the fixed part must start clear; the heap is written before it is read.
        buf.zero_prefix(heap_start)?;
        self.held += buf.len_bytes();
        let at = self.larges.len() as u32;
        let entry = PageEntry {
            slot: PageSlot::Mem(Page {
                buf,
                rows: 0,
                heap_top: self.layout.heap_start,
            }),
            larges: (at, at),
            retired: false,
        };
        push_charged(&mut self.pages, mem, entry)?;
        self.open = Some(self.pages.len() - 1);
        Ok(true)
    }

    /// Place the out of line values of the first `count` rows, in row order, writing their page
    /// slots. Returns how many rows are complete and whether the store stalled at the next one
    /// (what it placed for that row is undone).
    unsafe fn place_larges(
        &mut self,
        src: &AppendSrc<'_>,
        pi: usize,
        at: (usize, usize),
        count: usize,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<(usize, bool)> {
        let nested = std::mem::take(&mut self.nested);
        // SAFETY: forwarded from the caller's contract.
        let r = unsafe { self.place_larges_in(src, &nested, pi, at, count, mem, spill) };
        self.nested = nested;
        r
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn place_larges_in(
        &mut self,
        src: &AppendSrc<'_>,
        nested: &[u8],
        pi: usize,
        (pos, off): (usize, usize),
        count: usize,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<(usize, bool)> {
        let sel = &src.chunk.selection;
        let rpp = self.rows_per_page();
        let r0 = usize::from(self.mem_page(pi)?.rows);
        for i in 0..count {
            let phys = sel.get(pos + i) as usize;
            let mark = self.larges.len();
            let mut nci = 0;
            for k in 0..self.layout.cols.len() {
                let kc = self.layout.cols.get(k).ok_or_else(mismatch)?;
                let (kind, data_off, width) = (kc.kind, kc.data_off as usize, kc.width());
                let col = src
                    .chunk
                    .columns
                    .get(*src.cols.get(k).ok_or_else(mismatch)?)
                    .ok_or_else(mismatch)?;
                let valid = col.validity.is_valid(phys);
                let found = if kind.is_view() && valid {
                    let view = view_data(col)?.get(phys).ok_or_else(outside)?;
                    // SAFETY: forwarded from the caller's contract.
                    (view.len() as usize > LARGE_MIN)
                        .then(|| (unsafe { view.as_bytes() }, view.prefix_bytes()))
                } else if kind.is_nested() {
                    let (s, e) = *self.spans.get(nci * rpp + off + i).ok_or_else(outside)?;
                    nci += 1;
                    if valid && (e - s) as usize > LARGE_MIN {
                        let b = nested.get(s as usize..e as usize).ok_or_else(outside)?;
                        Some((b, [0; 4]))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let Some((bytes, prefix)) = found else {
                    continue;
                };
                // Spilling cannot free what the open page and this row's own values hold when
                // the page has no rows yet, so a store holding only those never stalls.
                let floor = if i == 0 && r0 == 0 {
                    self.mem_page(pi)?.buf.len_bytes() + self.larges_held_since(mark)
                } else {
                    0
                };
                let Some(idx) = self.place_large(bytes, pi, floor, mem, spill)? else {
                    self.rollback_larges(mark, pi, mem)?;
                    return Ok((i, true));
                };
                let page = self.mem_page_mut(pi)?;
                let slot = page.buf.region_mut(data_off + (r0 + i) * width, width)?;
                put_large_slot(slot, kind, bytes.len() as u32, prefix, idx)?;
            }
        }
        Ok((count, false))
    }

    fn mem_page_mut(&mut self, pi: usize) -> Result<&mut Page> {
        match self.pages.as_mut_slice().get_mut(pi).map(|e| &mut e.slot) {
            Some(PageSlot::Mem(p)) => Ok(p),
            _ => Err(SagaxError::Execution(
                "a kept page is not in memory".to_owned(),
            )),
        }
    }

    /// Bytes of in-memory large values placed after table length `from`.
    fn larges_held_since(&self, from: usize) -> usize {
        self.larges
            .as_slice()
            .get(from..)
            .into_iter()
            .flatten()
            .filter_map(|l| l.mem.as_ref().map(PageBuf::len_bytes))
            .sum()
    }

    /// Drop the large values placed after table length `to`, freeing the memory they hold.
    fn rollback_larges(&mut self, to: usize, pi: usize, mem: &mut RunMemory) -> Result<()> {
        while self.larges.len() > to {
            if let Some(l) = self.larges.pop()
                && let Some(buf) = l.mem
            {
                self.held = self.held.saturating_sub(buf.len_bytes());
                mem.give_page(buf)?;
            }
        }
        if let Some(e) = self.pages.as_mut_slice().get_mut(pi) {
            e.larges.1 = to as u32;
        }
        Ok(())
    }

    /// Store one value out of line and return its table index, or `None` to stall: the store is at
    /// its budget, or the ledger refused, and it holds more than `floor` bytes, which is what
    /// spilling cannot free. With nothing more held the value is taken (a budget overrun of at
    /// most one value) or, when the ledger refuses it, written straight to spill.
    fn place_large(
        &mut self,
        bytes: &[u8],
        pi: usize,
        floor: usize,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<Option<u32>> {
        let len = value_len(bytes.len())?;
        if self.larges.len() >= (LARGE_BIT - 1) as usize {
            return Err(SagaxError::Execution(
                "a kept store holds at most 2^31 large values".to_owned(),
            ));
        }
        let grow = self.larges.len().max(8);
        if !self.larges.has_room()
            && let Err(e) = mem.reserve_vec(&mut self.larges, grow)
        {
            return if is_refusal(&e) && self.held > floor {
                Ok(None)
            } else {
                Err(e)
            };
        }
        let mut slot = LargeSlot {
            len,
            mem: None,
            spilled: None,
        };
        let mut direct = bytes.len() > self.budget;
        if !direct {
            if self.held > floor && self.held + ((bytes.len() + 7) & !7) > self.budget {
                return Ok(None);
            }
            match mem.take_exact(bytes.len()) {
                Ok(mut buf) => {
                    if let Err(e) = buf.fill_exact(bytes) {
                        mem.give_page(buf)?;
                        return Err(e);
                    }
                    self.held += buf.len_bytes();
                    slot.mem = Some(buf);
                }
                Err(e) if is_refusal(&e) => {
                    if self.held > floor {
                        return Ok(None);
                    }
                    direct = true;
                }
                Err(e) => return Err(e),
            }
        }
        if direct {
            slot.spilled = Some(write_large(&mut self.large_spill, spill, bytes)?);
        }
        push_charged(&mut self.larges, mem, slot)?;
        let idx = self.larges.len() - 1;
        if let Some(e) = self.pages.as_mut_slice().get_mut(pi) {
            e.larges.1 = self.larges.len() as u32;
        }
        Ok(Some(idx as u32))
    }

    /// Write the first `count` rows of the window into page `pi`: validity, fixed values, heap
    /// bytes, view slots and keys, then advance the page.
    unsafe fn write_rows(
        &mut self,
        pi: usize,
        src: &AppendSrc<'_>,
        (pos, off): (usize, usize),
        count: usize,
        addrs: &mut [RowAddr],
    ) -> Result<()> {
        let sel = &src.chunk.selection;
        let rpp = self.rows_per_page();
        let Self {
            layout,
            pages,
            nested,
            spans,
            offs,
            key_bound,
            heap_bytes,
            heap_rows,
            ..
        } = self;
        let Some(PageEntry {
            slot: PageSlot::Mem(page),
            ..
        }) = pages.as_mut_slice().get_mut(pi)
        else {
            return Err(mismatch());
        };
        let r0 = usize::from(page.rows);
        let start = page.heap_top as usize;
        let mut top = start;
        let mut nci = 0;
        let buf = &mut page.buf;
        for (kc, &ci) in layout.cols.iter().zip(src.cols) {
            let col = src.chunk.columns.get(ci).ok_or_else(mismatch)?;
            write_valid(buf, kc, r0, count, col, sel, pos)?;
            let at = kc.data_off as usize;
            match kc.kind {
                Kind::Null => {}
                Kind::Bool => {
                    let ColumnData::Bool(v) = &col.data else {
                        return Err(mismatch());
                    };
                    let dst = buf.region_mut(at + r0, count)?;
                    for (i, d) in dst.iter_mut().enumerate() {
                        *d = *v.get(sel.get(pos + i) as usize).ok_or_else(outside)?;
                    }
                }
                Kind::Int64 | Kind::Timestamp => {
                    let (ColumnData::Int64(v) | ColumnData::Timestamp(v)) = &col.data else {
                        return Err(mismatch());
                    };
                    write_words(buf, at + r0 * 8, v, sel, pos, count, |x| x as u64)?;
                }
                Kind::Float64 => {
                    let ColumnData::Float64(v) = &col.data else {
                        return Err(mismatch());
                    };
                    write_words(buf, at + r0 * 8, v, sel, pos, count, f64::to_bits)?;
                }
                Kind::Fixed(d) => {
                    let ColumnData::FixedVector { data, .. } = &col.data else {
                        return Err(mismatch());
                    };
                    let d = d as usize;
                    let dst = buf.region_mut(at + r0 * d * 4, count * d * 4)?;
                    for (i, row) in dst.chunks_exact_mut((d * 4).max(1)).enumerate().take(count) {
                        let phys = sel.get(pos + i) as usize;
                        let s = data.get(phys * d..phys * d + d).ok_or_else(outside)?;
                        for (b, f) in row.as_chunks_mut::<4>().0.iter_mut().zip(s) {
                            b.copy_from_slice(&f.to_le_bytes());
                        }
                    }
                }
                Kind::Str | Kind::Bytes => {
                    let v = view_data(col)?;
                    // Pass one: long values into the heap, their offsets into `need`.
                    for (i, n) in offs.as_mut_slice().iter_mut().enumerate().take(count) {
                        let phys = sel.get(pos + i) as usize;
                        *n = 0;
                        if !col.validity.is_valid(phys) {
                            continue;
                        }
                        let view = v.get(phys).ok_or_else(outside)?;
                        if view.len() > 12 && view.len() as usize <= LARGE_MIN {
                            // SAFETY: forwarded from the caller's contract.
                            let bytes = unsafe { view.as_bytes() };
                            buf.write_at(top, bytes)?;
                            *n = top as u32;
                            top += bytes.len();
                        }
                    }
                    // Pass two: the 16-byte slots.
                    let dst = buf.region_mut(at + r0 * 16, count * 16)?;
                    for (i, slot) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                        let phys = sel.get(pos + i) as usize;
                        if !col.validity.is_valid(phys) {
                            continue;
                        }
                        let view = v.get(phys).ok_or_else(outside)?;
                        let len = view.len();
                        if len <= 12 {
                            // SAFETY: an inline view has all 16 bytes initialized and the page
                            // view of a short string is the same bytes (little endian, asserted).
                            let raw: [u8; 16] = unsafe { core::mem::transmute_copy(view) };
                            slot.copy_from_slice(&raw);
                        } else if len as usize <= LARGE_MIN {
                            let o = offs.as_slice().get(i).ok_or_else(outside)?;
                            put(slot, 0, &len.to_le_bytes())?;
                            put(slot, 4, &view.prefix_bytes())?;
                            put(slot, 8, &o.to_le_bytes())?;
                            put(slot, 12, &[0; 4])?;
                        }
                    }
                }
                Kind::Json | Kind::List | Kind::Tuple => {
                    let base = nci * rpp;
                    nci += 1;
                    let dst_at = at + r0 * 8;
                    for (i, n) in offs.as_mut_slice().iter_mut().enumerate().take(count) {
                        *n = 0;
                        let (s, e) = *spans.get(base + off + i).ok_or_else(outside)?;
                        if e > s && (e - s) as usize <= LARGE_MIN {
                            let b = nested.get(s as usize..e as usize).ok_or_else(outside)?;
                            buf.write_at(top, b)?;
                            *n = top as u32;
                            top += (e - s) as usize;
                        }
                    }
                    let dst = buf.region_mut(dst_at, count * 8)?;
                    for (i, slot) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                        let (s, e) = *spans.get(base + off + i).ok_or_else(outside)?;
                        if e > s && (e - s) as usize <= LARGE_MIN {
                            let o = offs.as_slice().get(i).ok_or_else(outside)?;
                            put(slot, 0, &o.to_le_bytes())?;
                            put(slot, 4, &(e - s).to_le_bytes())?;
                        }
                    }
                }
            }
        }
        if let (Some(keys), Some(ko)) = (src.keys, layout.key_off) {
            for i in 0..count {
                let phys = sel.get(pos + i) as usize;
                let mut w = sagax_core::KeyWriter::new(buf.region_mut(top, *key_bound)?);
                let mut cut = NO_CUT;
                for (c, kcol) in keys.cols.iter().enumerate() {
                    w.begin_segment(keys.width);
                    let col = src.chunk.columns.get(kcol.col).ok_or_else(mismatch)?;
                    // SAFETY: forwarded from the caller's contract.
                    let cell = unsafe { col.cell(phys)? };
                    match param_of(&cell) {
                        Some(p) => keys
                            .dialect
                            .encode_sort_key(p, kcol.dir, kcol.nulls, &mut w),
                        None => {
                            // vertexia: a List typed key builds an owned value per row; a
                            // borrowed list form would remove the allocation.
                            // SAFETY: as above.
                            let owned = unsafe { col.get_scalar(phys) };
                            keys.dialect.encode_sort_key(
                                owned.as_param(),
                                kcol.dir,
                                kcol.nulls,
                                &mut w,
                            );
                        }
                    }
                    if w.cut() {
                        cut = c as u16;
                        break;
                    }
                }
                let len = w.len();
                let slot = buf.region_mut(ko as usize + (r0 + i) * 8, 8)?;
                put(slot, 0, &(top as u32).to_le_bytes())?;
                put(slot, 4, &(len as u16).to_le_bytes())?;
                put(slot, 6, &cut.to_le_bytes())?;
                top += len;
            }
        }
        page.rows += count as u16;
        page.heap_top = top as u32;
        put_header(layout, page)?;
        *heap_bytes += (top - start) as u64;
        *heap_rows += count as u64;
        for (i, a) in addrs.iter_mut().enumerate().take(count) {
            *a = RowAddr::new(pi, (r0 + i) as u16);
        }
        Ok(())
    }
}

/// Set the validity bits of `count` rows starting at row `r0`.
fn write_valid(
    buf: &mut PageBuf,
    kc: &KeptCol,
    r0: usize,
    count: usize,
    col: &ColumnVector,
    sel: &SelectionVector,
    pos: usize,
) -> Result<()> {
    if kc.kind == Kind::Null {
        return Ok(());
    }
    let shift = r0 % 8;
    let bits = buf.region_mut(kc.valid_off as usize + r0 / 8, (shift + count).div_ceil(8))?;
    for i in 0..count {
        if col.validity.is_valid(sel.get(pos + i) as usize) {
            let b = shift + i;
            *bits.get_mut(b / 8).ok_or_else(outside)? |= 1 << (b % 8);
        }
    }
    Ok(())
}
