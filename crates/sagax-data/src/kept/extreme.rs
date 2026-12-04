//! Extreme regions of a [`KeptStore`]: a running Min or Max of a String, Bytes or nested value,
//! kept in a 16-byte state region of the row and its bytes in the heap of the same page.
//!
//! The region holds four little-endian words: the length of the value, its offset in the page,
//! the length of the byte range it owns (`cap`), and a flag that is 1 once a value was written. A
//! new extreme is written over the old one's bytes when it fits in `cap`, else appended to the
//! page heap (the page buffer is replaced by a larger one when the heap is full). Nothing is
//! compacted: a superseded range stays in the page and stays charged until the page is spilled
//! or released, and it counts toward the store's held bytes. Because the bytes stay in the page
//! of their row, a page still spills, reads back and moves as bytes, and a write reaches only the
//! row's own region and the heap range it names: the validity bits, the other columns and every
//! other row's cells gather as before.
//!
//! A write may move or overwrite bytes a gathered view points at, so it runs only while no chunk
//! gathered from that page is held.

use sagax_core::{Result, SagaxError, ScalarValue};

use super::codec::{encode_value, read_value};
use super::layout::{LARGE_BIT, RowAddr, rd_u32};
use super::pool::RunMemory;
use super::spill::put_header;
use super::store::{KeptStore, PageEntry, PageSlot, damaged, not_in_memory, value_len};

/// Bytes of an extreme region: length, offset, owned length, flag.
pub const EXTREME_WIDTH: usize = 16;

fn not_extreme() -> SagaxError {
    SagaxError::Execution("a kept column is not an extreme region".to_owned())
}

fn too_wide() -> SagaxError {
    SagaxError::Execution("a value is too wide to be kept by this query".to_owned())
}

impl KeptStore {
    /// Offset in the page of the slot of row `addr` in extreme region `col`.
    fn extreme_at(&self, addr: RowAddr, col: usize) -> Result<usize> {
        let kc = self.col(col)?;
        if !kc.kind.is_region() || kc.width() != EXTREME_WIDTH {
            return Err(not_extreme());
        }
        Ok(kc.data_off as usize + addr.slot() * EXTREME_WIDTH)
    }

    /// The `(len, loc, cap)` of the value of row `addr` in extreme region `col`, or `None` when
    /// no value was written. The range is checked to lie in the heap.
    fn extreme_slot(&self, addr: RowAddr, col: usize) -> Result<Option<(u32, u32, u32)>> {
        let at = self.extreme_at(addr, col)?;
        let (p, _) = self.locate(addr)?;
        let raw = p.buf.region(at, EXTREME_WIDTH)?;
        let word = |i: usize| rd_u32(raw, i * 4).ok_or_else(damaged);
        if word(3)? != 1 {
            return Ok(None);
        }
        let (len, loc, cap) = (word(0)?, word(1)?, word(2)?);
        let end = (loc as usize)
            .checked_add(cap as usize)
            .ok_or_else(damaged)?;
        if len > cap
            || (loc as usize) < self.layout.heap_start as usize
            || end > p.heap_top as usize
        {
            return Err(damaged());
        }
        Ok(Some((len, loc, cap)))
    }

    /// The bytes of the value of row `addr` in extreme region `col`, or `None` when none was
    /// written. They stay valid until the next write to this page.
    pub fn extreme_bytes(&self, addr: RowAddr, col: usize) -> Result<Option<&[u8]>> {
        let Some((len, loc, _)) = self.extreme_slot(addr, col)? else {
            return Ok(None);
        };
        let (p, _) = self.locate(addr)?;
        p.buf.region(loc as usize, len as usize).map(Some)
    }

    /// The value of row `addr` in extreme region `col` written by [`KeptStore::overwrite_value`],
    /// decoded, or `None` when none was written.
    pub fn extreme_value(&self, addr: RowAddr, col: usize) -> Result<Option<ScalarValue>> {
        self.extreme_bytes(addr, col)?.map(read_value).transpose()
    }

    /// Write `bytes` as the value of row `addr` in extreme region `col`: over the old value's
    /// range when they fit in it, else appended to the heap of the row's page. `utf8` checks that
    /// the bytes are UTF-8 first (a String extreme), and a failure writes nothing. A grown page is
    /// charged through `mem` before it exists, and a refusal is the error with the page as it
    /// was. The page must be in memory and no chunk gathered from it may be held.
    pub fn overwrite_bytes(
        &mut self,
        addr: RowAddr,
        col: usize,
        bytes: &[u8],
        utf8: bool,
        mem: &mut RunMemory,
    ) -> Result<()> {
        if utf8 && core::str::from_utf8(bytes).is_err() {
            return Err(SagaxError::Execution(
                "a String value is not valid UTF-8".to_owned(),
            ));
        }
        let len = value_len(bytes.len())?;
        let at = self.extreme_at(addr, col)?;
        let old = self.extreme_slot(addr, col)?;
        let in_place = old.filter(|&(_, _, cap)| len <= cap);
        if in_place.is_none() {
            self.make_room(addr.page(), bytes.len(), mem)?;
        }
        let Self { layout, pages, .. } = self;
        let Some(PageEntry {
            slot: PageSlot::Mem(p),
            ..
        }) = pages.as_mut_slice().get_mut(addr.page())
        else {
            return Err(not_in_memory());
        };
        let (loc, cap) = match in_place {
            Some((_, loc, cap)) => (loc, cap),
            None => {
                let top = p.heap_top;
                p.heap_top = top + len;
                put_header(layout, p)?;
                (top, len)
            }
        };
        p.buf.write_at(loc as usize, bytes)?;
        let slot = p.buf.region_mut(at, EXTREME_WIDTH)?;
        for (d, w) in slot
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip([len, loc, cap, 1])
        {
            *d = w.to_le_bytes();
        }
        Ok(())
    }

    /// [`KeptStore::overwrite_bytes`] of the stored form of a nested value (Json, List, Tuple),
    /// which [`KeptStore::extreme_value`] decodes.
    // vertexia: the stored form is built in a fresh buffer per new extreme, which allocates; a
    // serializer writing straight into the page would not.
    pub fn overwrite_value(
        &mut self,
        addr: RowAddr,
        col: usize,
        v: &ScalarValue,
        mem: &mut RunMemory,
    ) -> Result<()> {
        let bytes = encode_value(v)?;
        self.overwrite_bytes(addr, col, &bytes, false, mem)
    }

    /// The most bytes a call of [`KeptStore::overwrite_bytes`] with `bytes` bytes may newly charge
    /// (a replaced page buffer plus its copy at once), for a caller that wants room first.
    pub fn overwrite_bound(&self, bytes: usize) -> usize {
        super::pool::page_size_for(
            (self.layout.heap_start as usize)
                .saturating_add(bytes)
                .saturating_add(super::pool::PAGE_MAX),
        )
        .saturating_mul(2)
    }

    /// Make the heap of in-memory page `page` hold `need` more bytes: the buffer is replaced by a
    /// larger one, charged first, when it does not.
    fn make_room(&mut self, page: usize, need: usize, mem: &mut RunMemory) -> Result<()> {
        let heap_start = self.layout.heap_start as usize;
        let Some(PageEntry {
            slot: PageSlot::Mem(p),
            ..
        }) = self.pages.as_slice().get(page)
        else {
            return Err(not_in_memory());
        };
        let top = p.heap_top as usize;
        let end = top
            .checked_add(need)
            .filter(|&e| e < LARGE_BIT as usize)
            .ok_or_else(too_wide)?;
        if end <= p.buf.len_bytes() {
            return Ok(());
        }
        // A quarter more than the heap so far, so a run of growing extremes copies the page
        // a bounded number of times.
        let mut new = mem.take_page(end + (top - heap_start) / 4)?;
        let copied = p
            .buf
            .region(0, top)
            .and_then(|src| new.write_at(0, src).map(|_| ()));
        if let Err(e) = copied {
            mem.give_page(new)?;
            return Err(e);
        }
        let new_len = new.len_bytes();
        let Some(PageEntry {
            slot: PageSlot::Mem(p),
            ..
        }) = self.pages.as_mut_slice().get_mut(page)
        else {
            return Err(not_in_memory());
        };
        let old = std::mem::replace(&mut p.buf, new);
        self.held = self.held.saturating_sub(old.len_bytes()) + new_len;
        mem.give_page(old)
    }
}
