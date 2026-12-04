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
use super::sink::Probe;
use super::spill::put_header;
use super::store::{KeptStore, Page, PageEntry, PageSlot, is_refusal, push_charged, value_len};
use crate::bitmap::SelectionVector;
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
    /// The most bytes the nested scratch held at the end of a measuring pass.
    pub(super) static SCRATCH_PEAK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct Measure {
    total: usize,
    any_large: bool,
    /// Rows of the window measured, which is fewer than asked when the scratch filled.
    rows: usize,
}

pub(super) fn mismatch() -> SagaxError {
    SagaxError::Execution("a column does not match the kept row layout".to_owned())
}

pub(super) fn outside() -> SagaxError {
    SagaxError::Execution("a row is outside its chunk".to_owned())
}

pub(super) fn view_data(col: &ColumnVector) -> Result<&[StringView]> {
    match &col.data {
        ColumnData::String(v) | ColumnData::Bytes(v) => Ok(v),
        _ => Err(mismatch()),
    }
}

/// `v` when position `hi`, the largest one a window selects, is inside it. This is the one bounds
/// decision per window and column that lets the copy loops index without a check.
fn covered<T>(v: &[T], hi: usize) -> Result<&[T]> {
    if v.len() > hi { Ok(v) } else { Err(outside()) }
}

/// Copy fixed width values of the selected positions into `count` word slots of the page. `hi` is
/// the largest selected position.
fn write_words<T: Copy>(
    buf: &mut PageBuf,
    at: usize,
    v: &[T],
    (sel, from, count, hi): (&SelectionVector, usize, usize, usize),
    bits: impl Fn(T) -> u64,
) -> Result<()> {
    let v = covered(v, hi)?;
    let dst = buf.region_mut(at, count * 8)?;
    for (i, d) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        // SAFETY: `covered` checked that `v` is longer than `hi`, which is at least every
        // selected position.
        let x = unsafe { *v.get_unchecked(sel.get(from + i) as usize) };
        d.copy_from_slice(&bits(x).to_le_bytes());
    }
    Ok(())
}

/// Copy `bytes` to offset `at` of a slot, or fail when the slot is too short for it.
pub(super) fn put(slot: &mut [u8], at: usize, bytes: &[u8]) -> Result<()> {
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
            rows: 0,
        };
        while pos < n {
            if pos >= base + len {
                base = pos;
                // SAFETY: forwarded from this function's contract.
                let measured = unsafe { self.measure(src, base, (n - pos).min(rpp), mem) };
                m = match measured {
                    Ok(m) => m,
                    // The scratch could not grow: spill or release, then call again.
                    Err(e) if is_refusal(&e) && self.held > 0 => break,
                    Err(e) => return Err(e),
                };
                len = m.rows;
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
        if src.from > n || src.cols.len() != self.layout.data_cols {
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

    /// Heap bytes each of the next `window` rows needs. A nested value is serialized once into the
    /// scratch when it fits a page and only measured when it does not; the window ends early when
    /// the scratch would pass a page, so it is bounded by heap bytes, not by rows. Returns the
    /// rows measured.
    unsafe fn measure(
        &mut self,
        src: &AppendSrc<'_>,
        pos: usize,
        window: usize,
        mem: &mut RunMemory,
    ) -> Result<Measure> {
        #[cfg(test)]
        MEASURED.with(|c| c.set(c.get() + window));
        let sel = &src.chunk.selection;
        let fill = u32::try_from(self.key_bound).unwrap_or(u32::MAX);
        if !self.need.resize_within(window, fill) {
            return Err(mismatch());
        }
        self.need.as_mut_slice().fill(fill);
        let rpp = self.rows_per_page();
        let Self {
            layout,
            need,
            nested,
            spans,
            ..
        } = self;
        let nested_cols = layout.cols.iter().filter(|c| c.kind.is_nested()).count();
        let want = nested_cols * rpp;
        if spans.len() < want {
            mem.reserve_vec(spans, want - spans.len())?;
            if !spans.resize_within(want, (0, 0)) {
                return Err(mismatch());
            }
        }
        nested.clear();
        let mut rows = window;
        let mut any_large = false;
        let mut nci = 0;
        for (kc, &ci) in layout.cols.iter().zip(src.cols) {
            let col = src.chunk.columns.get(ci).ok_or_else(mismatch)?;
            let needs = need.as_mut_slice().get_mut(..rows).ok_or_else(outside)?;
            if kc.kind.is_view() {
                let v = view_data(col)?;
                for (i, n) in needs.iter_mut().enumerate() {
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
                let col_spans = spans
                    .as_mut_slice()
                    .get_mut(nci * rpp..(nci + 1) * rpp)
                    .ok_or_else(outside)?;
                for (i, n) in needs.iter_mut().enumerate() {
                    let phys = sel.get(pos + i) as usize;
                    let span = col_spans.get_mut(i).ok_or_else(outside)?;
                    *span = (0, 0);
                    if !col.validity.is_valid(phys) {
                        continue;
                    }
                    if i > 0 && nested.len() >= PAGE_MAX {
                        rows = i;
                        break;
                    }
                    // SAFETY: forwarded from the caller's contract.
                    let cell = unsafe { col.cell(phys)? };
                    let start = nested.len();
                    let mut probe = Probe::new(nested, mem);
                    // SAFETY: as above.
                    unsafe { write_cell(&mut probe, &cell, 0)? };
                    let len = value_len(usize::try_from(probe.finish()).unwrap_or(usize::MAX))?;
                    if len as usize > LARGE_MIN {
                        any_large = true;
                        *span = (0, len);
                    } else {
                        *span = (start as u32, start as u32 + len);
                        *n = n.saturating_add(len);
                    }
                }
                nci += 1;
            }
        }
        need.truncate(rows);
        #[cfg(test)]
        SCRATCH_PEAK.with(|c| c.set(c.get().max(nested.len())));
        let total = need.as_slice().iter().map(|&n| n as usize).sum();
        Ok(Measure {
            total,
            any_large,
            rows,
        })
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
        // The largest selected position: each column is checked against it once, not per row.
        let hi = (0..count)
            .map(|i| sel.get(pos + i) as usize)
            .max()
            .ok_or_else(outside)?;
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
                    let v = covered(v, hi)?;
                    let dst = buf.region_mut(at + r0, count)?;
                    for (i, d) in dst.iter_mut().enumerate() {
                        // SAFETY: `covered` checked `v` is longer than every selected position.
                        *d = unsafe { *v.get_unchecked(sel.get(pos + i) as usize) };
                    }
                }
                Kind::Int64 | Kind::Timestamp => {
                    let (ColumnData::Int64(v) | ColumnData::Timestamp(v)) = &col.data else {
                        return Err(mismatch());
                    };
                    write_words(buf, at + r0 * 8, v, (sel, pos, count, hi), |x| x as u64)?;
                }
                Kind::Float64 => {
                    let ColumnData::Float64(v) = &col.data else {
                        return Err(mismatch());
                    };
                    write_words(buf, at + r0 * 8, v, (sel, pos, count, hi), f64::to_bits)?;
                }
                Kind::Fixed(d) => {
                    let ColumnData::FixedVector { data, .. } = &col.data else {
                        return Err(mismatch());
                    };
                    let d = d as usize;
                    let reach = hi.checked_add(1).and_then(|n| n.checked_mul(d));
                    if reach.is_none_or(|r| data.len() < r) {
                        return Err(outside());
                    }
                    let dst = buf.region_mut(at + r0 * d * 4, count * d * 4)?;
                    for (i, row) in dst.chunks_exact_mut((d * 4).max(1)).enumerate().take(count) {
                        let phys = sel.get(pos + i) as usize;
                        // SAFETY: `phys <= hi`, so `phys * d + d <= (hi + 1) * d <= data.len()`,
                        // checked above.
                        let s = unsafe { data.get_unchecked(phys * d..phys * d + d) };
                        for (b, f) in row.as_chunks_mut::<4>().0.iter_mut().zip(s) {
                            b.copy_from_slice(&f.to_le_bytes());
                        }
                    }
                }
                Kind::Str | Kind::Bytes => {
                    let v = covered(view_data(col)?, hi)?;
                    // Pass one: long values into the heap, their offsets into `offs`.
                    for (i, n) in offs.as_mut_slice().iter_mut().enumerate().take(count) {
                        let phys = sel.get(pos + i) as usize;
                        *n = 0;
                        if !col.validity.is_valid(phys) {
                            continue;
                        }
                        // SAFETY: `covered` checked `v` is longer than every selected position.
                        let view = unsafe { v.get_unchecked(phys) };
                        if view.len() > 12 && view.len() as usize <= LARGE_MIN {
                            // SAFETY: forwarded from the caller's contract.
                            let bytes = unsafe { view.as_bytes() };
                            buf.write_at(top, bytes)?;
                            *n = top as u32;
                            top += bytes.len();
                        }
                    }
                    // Pass two: the 16-byte slots.
                    let heap_offs = offs.as_slice().get(..count).ok_or_else(outside)?;
                    let dst = buf.region_mut(at + r0 * 16, count * 16)?;
                    for (i, (slot, o)) in dst
                        .as_chunks_mut::<16>()
                        .0
                        .iter_mut()
                        .zip(heap_offs)
                        .enumerate()
                    {
                        let phys = sel.get(pos + i) as usize;
                        if !col.validity.is_valid(phys) {
                            continue;
                        }
                        // SAFETY: as in pass one.
                        let view = unsafe { v.get_unchecked(phys) };
                        let len = view.len();
                        if len <= 12 {
                            // SAFETY: an inline view has all 16 bytes initialized and the page
                            // view of a short string is the same bytes (little endian, asserted).
                            let raw: [u8; 16] = unsafe { core::mem::transmute_copy(view) };
                            *slot = raw;
                        } else if len as usize <= LARGE_MIN {
                            slot[0..4].copy_from_slice(&len.to_le_bytes());
                            slot[4..8].copy_from_slice(&view.prefix_bytes());
                            slot[8..12].copy_from_slice(&o.to_le_bytes());
                            slot[12..16].copy_from_slice(&[0; 4]);
                        }
                    }
                }
                Kind::Region(_) => return Err(mismatch()),
                Kind::Json | Kind::List | Kind::Tuple => {
                    let base = nci * rpp + off;
                    nci += 1;
                    let ranges = spans
                        .as_slice()
                        .get(base..base + count)
                        .ok_or_else(outside)?;
                    for (n, &(s, e)) in offs.as_mut_slice().iter_mut().zip(ranges) {
                        *n = 0;
                        if e > s && (e - s) as usize <= LARGE_MIN {
                            let b = nested
                                .as_slice()
                                .get(s as usize..e as usize)
                                .ok_or_else(outside)?;
                            buf.write_at(top, b)?;
                            *n = top as u32;
                            top += (e - s) as usize;
                        }
                    }
                    let heap_offs = offs.as_slice().get(..count).ok_or_else(outside)?;
                    let dst = buf.region_mut(at + r0 * 8, count * 8)?;
                    for ((slot, &(s, e)), o) in dst
                        .as_chunks_mut::<8>()
                        .0
                        .iter_mut()
                        .zip(ranges)
                        .zip(heap_offs)
                    {
                        if e > s && (e - s) as usize <= LARGE_MIN {
                            slot[0..4].copy_from_slice(&o.to_le_bytes());
                            slot[4..8].copy_from_slice(&(e - s).to_le_bytes());
                        }
                    }
                }
            }
        }
        if let (Some(keys), Some(ko)) = (src.keys, layout.key_off) {
            // One region for the window's keys, each row in its own `key_bound` bytes: every key
            // column is encoded for all rows in one loop, then the keys are packed together.
            let kb = *key_bound;
            let state = offs.as_mut_slice().get_mut(..count).ok_or_else(outside)?;
            state.fill(u32::from(NO_CUT) << 16);
            {
                let region = buf.region_mut(top, count * kb)?;
                for (c, kcol) in keys.cols.iter().enumerate() {
                    let col = src.chunk.columns.get(kcol.col).ok_or_else(mismatch)?;
                    let mut ctx = KeyCtx {
                        keys,
                        kcol,
                        c,
                        kb,
                        region: &mut *region,
                        state: &mut *state,
                    };
                    // SAFETY: forwarded from the caller's contract.
                    unsafe { ctx.column(col, sel, pos)? };
                }
            }
            let mut cur = top;
            for (i, st) in state.iter().enumerate() {
                let (len, cut) = ((st & 0xffff) as usize, (st >> 16) as u16);
                let from = top + i * kb;
                if from != cur {
                    let moved = buf.region_mut(cur, from + len - cur)?;
                    moved.copy_within(from - cur.., 0);
                }
                let slot = buf.region_mut(ko as usize + (r0 + i) * 8, 8)?;
                put(slot, 0, &(cur as u32).to_le_bytes())?;
                put(slot, 4, &(len as u16).to_le_bytes())?;
                put(slot, 6, &cut.to_le_bytes())?;
                cur += len;
            }
            top = cur;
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

/// One key column being encoded for every row of a window.
struct KeyCtx<'a, 'r> {
    keys: &'a KeySpec<'a>,
    kcol: &'a KeyCol,
    /// Index of the column in the key.
    c: usize,
    /// Bytes reserved per row.
    kb: usize,
    region: &'r mut [u8],
    /// Per row: the bytes of key written so far (low 16 bits) and the key column that was cut,
    /// or [`NO_CUT`] (high 16 bits).
    state: &'r mut [u32],
}

impl KeyCtx<'_, '_> {
    /// Whether an earlier key column already cut row `i`'s key, so this one adds nothing.
    fn cut_before(&self, i: usize) -> bool {
        self.state
            .get(i)
            .is_some_and(|s| s >> 16 != u32::from(NO_CUT))
    }

    /// Encode one value of the column for row `i`, then record how far its key reached.
    /// `forced` says the value was handed over cut short, so the key is cut however it ends.
    fn row(&mut self, i: usize, p: ParamValue<'_>, forced: bool) -> Result<()> {
        let st = *self.state.get(i).ok_or_else(outside)?;
        let len = (st & 0xffff) as usize;
        let room = self
            .region
            .get_mut(i * self.kb + len..(i + 1) * self.kb)
            .ok_or_else(outside)?;
        let mut w = sagax_core::KeyWriter::new(room);
        w.begin_segment(self.keys.width);
        self.keys
            .dialect
            .encode_sort_key(p, self.kcol.dir, self.kcol.nulls, &mut w);
        let cut = w.cut() || forced;
        let end = (len + w.len()) as u32;
        let slot = self.state.get_mut(i).ok_or_else(outside)?;
        *slot = end
            | (if cut {
                self.c as u32
            } else {
                u32::from(NO_CUT)
            }) << 16;
        Ok(())
    }

    /// Encode this column for every row of the window. The column type is matched once; each arm
    /// is one loop over the typed values. A row whose key an earlier column cut is skipped.
    ///
    /// # Safety
    /// As for [`KeptStore::append_selected`].
    unsafe fn column(
        &mut self,
        col: &ColumnVector,
        sel: &SelectionVector,
        pos: usize,
    ) -> Result<()> {
        let count = self.state.len();
        // The most bytes of a value that can matter: past the width plus a character the cut
        // can fall inside, the rest of a value never reaches the key.
        let keep = self.keys.width + 4;
        macro_rules! rows {
            (|$phys:ident| $val:expr) => {
                for i in 0..count {
                    if self
                        .state
                        .get(i)
                        .is_some_and(|s| s >> 16 != u32::from(NO_CUT))
                    {
                        continue;
                    }
                    let $phys = sel.get(pos + i) as usize;
                    if !col.validity.is_valid($phys) {
                        self.row(i, ParamValue::Null, false)?;
                        continue;
                    }
                    let (p, forced): (ParamValue<'_>, bool) = $val;
                    self.row(i, p, forced)?;
                }
            };
        }
        match &col.data {
            ColumnData::Null => rows!(|_p| (ParamValue::Null, false)),
            ColumnData::Bool(v) => {
                rows!(|p| (ParamValue::Bool(*v.get(p).ok_or_else(outside)? != 0), false))
            }
            ColumnData::Int64(v) => {
                rows!(|p| (ParamValue::Int64(*v.get(p).ok_or_else(outside)?), false))
            }
            ColumnData::Timestamp(v) => {
                rows!(|p| (ParamValue::Timestamp(*v.get(p).ok_or_else(outside)?), false))
            }
            ColumnData::Float64(v) => {
                rows!(|p| (ParamValue::Float64(*v.get(p).ok_or_else(outside)?), false))
            }
            ColumnData::String(v) => rows!(|p| {
                let view = v.get(p).ok_or_else(outside)?;
                // SAFETY: forwarded from the caller's contract.
                let b = unsafe { view.as_bytes() };
                let n = char_cut(b, keep);
                // SAFETY: a valid String value is UTF-8 (the caller's contract) and `n` is a
                // character boundary, so the prefix is UTF-8.
                let s = unsafe { core::str::from_utf8_unchecked(&b[..n]) };
                (ParamValue::String(s), n < b.len())
            }),
            ColumnData::Bytes(v) => rows!(|p| {
                let view = v.get(p).ok_or_else(outside)?;
                // SAFETY: forwarded from the caller's contract.
                let b = unsafe { view.as_bytes() };
                let n = b.len().min(self.keys.width + 1);
                (ParamValue::Bytes(&b[..n]), n < b.len())
            }),
            ColumnData::Json(v) => {
                rows!(|p| (ParamValue::Json(v.get(p).ok_or_else(outside)?), false))
            }
            ColumnData::FixedVector { dim, data } => rows!(|p| {
                let d = *dim as usize;
                let at = p.checked_mul(d).ok_or_else(outside)?;
                (
                    ParamValue::FixedVector(data.get(at..at + d).ok_or_else(outside)?),
                    false,
                )
            }),
            ColumnData::Tuple { rows: t, .. } => rows!(|p| (
                ParamValue::List(t.get(p).ok_or_else(outside)?.as_slice()),
                false
            )),
            ColumnData::List { .. } => {
                for i in 0..count {
                    if self.cut_before(i) {
                        continue;
                    }
                    let p = sel.get(pos + i) as usize;
                    if !col.validity.is_valid(p) {
                        self.row(i, ParamValue::Null, false)?;
                        continue;
                    }
                    // vertexia: a List typed key builds an owned value per row; a borrowed list
                    // form would remove the allocation.
                    // SAFETY: forwarded from the caller's contract.
                    let owned = unsafe { col.get_scalar(p) };
                    self.row(i, owned.as_param(), false)?;
                }
            }
        }
        Ok(())
    }
}

/// How many leading bytes of `b` to hand an encoder that keeps `keep - 4` bytes at most: all of
/// it when short, else `keep` bytes backed up to a character boundary of UTF-8 text.
fn char_cut(b: &[u8], keep: usize) -> usize {
    if b.len() <= keep {
        return b.len();
    }
    let mut n = keep;
    while n > 0 && b.get(n).is_some_and(|&x| x & 0xC0 == 0x80) {
        n -= 1;
    }
    n
}
