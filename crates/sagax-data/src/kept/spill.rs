//! Moving [`KeptStore`] pages and large values between memory and the spill store, and giving
//! them back: `spill_page`, `read_page`, `load_large`, `release_page`, `fence` and `release`.
//!
//! A page is written once per eviction, as the bytes it has (the fixed part and the used heap).
//! A large value is written to spill at most once in the store's life and keeps that copy when it
//! is read back, so evicting it again writes nothing.

use sagax_core::{Result, SpillHandle, SpillStore};

use super::codec::Sink;
use super::layout::{HEADER, Layout, MAGIC, RowAddr, rd_u32};
use super::pool::RunMemory;
use super::sink::{SpillSink, no_fit};
use super::store::{KeptStore, Loc, Page, PageEntry, PageSlot, damaged, push_charged, released};
use crate::kept::layout::Kind;

/// Write a large value to the store's one spill slot and return where it landed.
pub(super) fn write_large(
    slot: &mut Option<(SpillHandle, u64)>,
    spill: &dyn SpillStore,
    bytes: &[u8],
) -> Result<(SpillHandle, u64)> {
    write_large_with(slot, spill, bytes.len(), |s| s.put(bytes))
}

/// Write a large value of `len` bytes, which `write` puts into the sink piece by piece, to the
/// store's one spill slot and return where it landed. A value that writes any other length is an
/// error.
pub(super) fn write_large_with(
    slot: &mut Option<(SpillHandle, u64)>,
    spill: &dyn SpillStore,
    len: usize,
    write: impl FnOnce(&mut SpillSink<'_>) -> Result<()>,
) -> Result<(SpillHandle, u64)> {
    let (h, off) = match *slot {
        Some(s) => s,
        None => (spill.create_spill()?, 0),
    };
    let mut sink = SpillSink::new(spill, h);
    write(&mut sink)?;
    let n = sink.finish()?;
    if n != len as u64 {
        return Err(no_fit());
    }
    *slot = Some((h, off + n));
    Ok((h, off))
}

/// Write the page header: magic, byte length, rows, columns, heap start, heap top, row capacity.
/// It is kept current in memory, so a page's bytes are the same before and after a spill.
pub(super) fn put_header(layout: &Layout, p: &mut Page) -> Result<()> {
    let words = [
        MAGIC,
        p.heap_top,
        u32::from(p.rows),
        layout.cols.len() as u32,
        layout.heap_start,
        p.heap_top,
        u32::from(layout.rpp),
    ];
    for (dst, w) in p
        .buf
        .region_mut(0, HEADER)?
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(words)
    {
        dst.copy_from_slice(&w.to_le_bytes());
    }
    Ok(())
}

impl KeptStore {
    fn write_header(&mut self, page: usize) -> Result<()> {
        let Some(PageEntry {
            slot: PageSlot::Mem(p),
            ..
        }) = self.pages.as_mut_slice().get_mut(page)
        else {
            return Err(released());
        };
        put_header(&self.layout, p)
    }

    /// Write page `page` to the spill store and free its memory. Large values of the page that
    /// are in memory are written once (to the store's large value slot) and freed too; one that
    /// was read back keeps its earlier copy and writes nothing. The page keeps its number. The
    /// memory is freed at once: the caller holds no chunk gathered from this page.
    pub fn spill_page(
        &mut self,
        page: usize,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        self.mem_page(page)?;
        let (lo, hi) = self.pages.as_slice().get(page).ok_or_else(damaged)?.larges;
        for i in lo..hi {
            let Some(l) = self.larges.as_mut_slice().get_mut(i as usize) else {
                return Err(damaged());
            };
            let Some(buf) = l.mem.take() else { continue };
            if l.spilled.is_none() {
                let at = buf
                    .region(0, l.len as usize)
                    .and_then(|b| write_large(&mut self.large_spill, spill, b));
                match at {
                    Ok(at) => l.spilled = Some(at),
                    Err(e) => {
                        l.mem = Some(buf);
                        return Err(e);
                    }
                }
            }
            self.held = self.held.saturating_sub(buf.len_bytes());
            mem.give_page(buf)?;
        }
        self.write_header(page)?;
        let Some(PageSlot::Mem(p)) = self.pages.as_slice().get(page).map(|e| &e.slot) else {
            return Err(released());
        };
        let len = p.heap_top;
        let handle = spill.create_spill()?;
        if let Err(e) = p
            .buf
            .region(0, len as usize)
            .and_then(|b| spill.write_spill(handle, b))
        {
            spill.drop_spill(handle);
            return Err(e);
        }
        let entry = self
            .pages
            .as_mut_slice()
            .get_mut(page)
            .ok_or_else(damaged)?;
        let slot = std::mem::replace(&mut entry.slot, PageSlot::Spilled { handle, len });
        if let PageSlot::Mem(p) = slot {
            self.held = self.held.saturating_sub(p.buf.len_bytes());
            mem.give_page(p.buf)?;
        }
        if self.open == Some(page) {
            self.open = None;
        }
        Ok(())
    }

    /// The row count of a spilled page's bytes, or an error when its header is not this store's.
    fn check_header(&self, b: &[u8], len: usize) -> Result<u16> {
        let w = |i: usize| rd_u32(b, i * 4).ok_or_else(damaged);
        let rows = w(2)?;
        let ok = w(0)? == MAGIC
            && w(1)? as usize == len
            && rows <= u32::from(self.layout.rpp)
            && w(3)? as usize == self.layout.cols.len()
            && w(4)? == self.layout.heap_start
            && w(5)? as usize == len
            && w(6)? == u32::from(self.layout.rpp)
            && len >= self.layout.heap_start as usize;
        if !ok {
            return Err(damaged());
        }
        u16::try_from(rows).map_err(|_| damaged())
    }

    /// Check every string of an in-memory page is UTF-8. A large value that is not in memory
    /// cannot be read here, so a string slot may name it only when a string column wrote it (its
    /// bytes were checked when stored); the flag is one byte per large value, nothing on a store
    /// that never spills.
    fn check_utf8(&self, p: &Page) -> Result<()> {
        for kc in self.layout.cols.iter().filter(|c| c.kind == Kind::Str) {
            for slot in 0..usize::from(p.rows) {
                if !self.is_valid(p, kc, slot)? {
                    continue;
                }
                let bytes = match self.loc(p, kc, slot)? {
                    Loc::Bytes(b) => b,
                    Loc::Large { idx, len } => match self.large_bytes(idx, len)? {
                        Some(b) => b,
                        None if self.larges.as_slice().get(idx).is_some_and(|l| l.utf8) => {
                            continue;
                        }
                        None => return Err(damaged()),
                    },
                };
                core::str::from_utf8(bytes).map_err(|_| damaged())?;
            }
        }
        Ok(())
    }

    /// Bring a spilled page back into memory, charged first, and drop its spill copy. A header
    /// that does not match this store, or a string that is not UTF-8, is an error.
    pub fn read_page(
        &mut self,
        page: usize,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        let (handle, len) = match self.pages.as_slice().get(page).map(|e| &e.slot) {
            Some(PageSlot::Spilled { handle, len }) => (*handle, *len as usize),
            Some(PageSlot::Mem(_)) => return Ok(()),
            Some(PageSlot::Released) => return Err(released()),
            None => return Err(damaged()),
        };
        let mut buf = mem.take_page(len)?;
        let read = buf
            .region_mut(0, len)
            .and_then(|dst| spill.read_spill_into(handle, 0, dst))
            .and_then(|n| if n == len { Ok(()) } else { Err(damaged()) })
            .and_then(|()| self.check_header(buf.region(0, len)?, len));
        let rows = match read {
            Ok(rows) => rows,
            Err(e) => {
                mem.give_page(buf)?;
                return Err(e);
            }
        };
        let held = buf.len_bytes();
        let p = Page {
            buf,
            rows,
            heap_top: len as u32,
        };
        if let Err(e) = self.check_utf8(&p) {
            mem.give_page(p.buf)?;
            return Err(e);
        }
        self.pages
            .as_mut_slice()
            .get_mut(page)
            .ok_or_else(damaged)?
            .slot = PageSlot::Mem(p);
        self.held += held;
        spill.drop_spill(handle);
        Ok(())
    }

    /// Bring the large value of row `addr`, column `col` into memory when it is only in spill:
    /// charged first, whole, and the spill copy stays. Does nothing for a value that is not large
    /// or already in memory. Call it before reading a row whose value may have been spilled.
    pub fn load_large(
        &mut self,
        addr: RowAddr,
        col: usize,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        let kc = self.col(col)?;
        if !kc.kind.is_view() && !kc.kind.is_nested() {
            return Ok(());
        }
        let is_str = kc.kind == Kind::Str;
        let (p, slot) = self.locate(addr)?;
        if !self.is_valid(p, kc, slot)? {
            return Ok(());
        }
        let Loc::Large { idx, len } = self.loc(p, kc, slot)? else {
            return Ok(());
        };
        let l = self.larges.as_slice().get(idx).ok_or_else(damaged)?;
        if l.mem.is_some() {
            return Ok(());
        }
        let (handle, off) = l.spilled.ok_or_else(damaged)?;
        let mut buf = mem.take_exact(len as usize)?;
        let read = buf
            .region_mut(0, len as usize)
            .and_then(|dst| spill.read_spill_into(handle, off, dst))
            .and_then(|n| {
                if n == len as usize {
                    Ok(())
                } else {
                    Err(damaged())
                }
            })
            .and_then(|()| {
                if is_str {
                    core::str::from_utf8(buf.region(0, len as usize)?).map_err(|_| damaged())?;
                }
                Ok(())
            });
        if let Err(e) = read {
            mem.give_page(buf)?;
            return Err(e);
        }
        self.held += buf.len_bytes();
        self.larges
            .as_mut_slice()
            .get_mut(idx)
            .ok_or_else(damaged)?
            .mem = Some(buf);
        Ok(())
    }

    /// Mark a page for release. Its memory stays readable, since a chunk gathered from it may
    /// still be held, until the next [`KeptStore::fence`]. Releasing a page twice is an error.
    pub fn release_page(&mut self, page: usize, mem: &mut RunMemory) -> Result<()> {
        let Some(e) = self.pages.as_mut_slice().get_mut(page) else {
            return Err(damaged());
        };
        if e.retired || matches!(e.slot, PageSlot::Released) {
            return Err(released());
        }
        e.retired = true;
        if self.open == Some(page) {
            self.open = None;
        }
        push_charged(&mut self.retired, mem, page)
    }

    /// Free every page marked by [`KeptStore::release_page`], with its large values. The caller
    /// calls it only when no chunk gathered from those pages is held: at its next gather or when
    /// its held chunk has been emitted. A read of a freed page is an error.
    pub fn fence(&mut self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        while let Some(page) = self.retired.pop() {
            self.free_page(page, mem, spill)?;
        }
        self.retired.clear();
        Ok(())
    }

    fn free_page(
        &mut self,
        page: usize,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        let Some(e) = self.pages.as_mut_slice().get_mut(page) else {
            return Err(damaged());
        };
        e.retired = false;
        let (lo, hi) = e.larges;
        match std::mem::replace(&mut e.slot, PageSlot::Released) {
            PageSlot::Mem(p) => {
                self.held = self.held.saturating_sub(p.buf.len_bytes());
                mem.give_page(p.buf)?;
            }
            PageSlot::Spilled { handle, .. } => spill.drop_spill(handle),
            PageSlot::Released => return Err(released()),
        }
        if self.open == Some(page) {
            self.open = None;
        }
        for l in self
            .larges
            .as_mut_slice()
            .get_mut(lo as usize..hi as usize)
            .into_iter()
            .flatten()
        {
            if let Some(buf) = l.mem.take() {
                self.held = self.held.saturating_sub(buf.len_bytes());
                mem.give_page(buf)?;
            }
        }
        Ok(())
    }

    /// Free everything the store holds: every page, large value, spill handle and the vectors that
    /// were charged for it, so the ledger balance is back where it was before the store.
    pub fn release(mut self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        for page in 0..self.pages.len() {
            if !self.is_released(page) {
                self.free_page(page, mem, spill)?;
            }
        }
        for l in self.larges.as_mut_slice() {
            if let Some(buf) = l.mem.take() {
                mem.give_page(buf)?;
            }
        }
        if let Some((h, _)) = self.large_spill.take() {
            spill.drop_spill(h);
        }
        mem.release_vec(std::mem::take(&mut self.pages))?;
        mem.release_vec(std::mem::take(&mut self.larges))?;
        mem.release_vec(std::mem::take(&mut self.retired))?;
        mem.release_vec(std::mem::take(&mut self.need))?;
        mem.release_vec(std::mem::take(&mut self.offs))?;
        mem.release_vec(std::mem::take(&mut self.nested))?;
        mem.release_vec(std::mem::take(&mut self.spans))?;
        Ok(())
    }
}
