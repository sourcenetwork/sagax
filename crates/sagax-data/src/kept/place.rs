//! Out of line values of `KeptStore::append_selected`: a string, bytes or nested value longer than
//! a quarter of [`PAGE_MAX`] is kept in a buffer of its own, charged first, or written straight to
//! spill when it is larger than the whole budget or the ledger refuses it with nothing left to
//! spill. A nested value is serialized once, into the buffer or spill slot it is destined for.

use sagax_core::{Result, SagaxError, SpillHandle, SpillStore};

use super::append::{AppendSrc, mismatch, outside, put, view_data};
use super::codec::write_cell;
use super::layout::{Kind, LARGE_BIT, LARGE_MIN};
use super::pool::{PageBuf, RunMemory};
use super::sink::{PageSink, SpillSink};
use super::spill::{write_large, write_large_with};
use super::store::{KeptStore, LargeSlot, Page, PageSlot, is_refusal, push_charged, value_len};
use crate::cell::CellRef;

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

/// One value to keep out of line: bytes already in the chunk, or a nested cell of a known stored
/// length, written piece by piece to wherever it goes.
enum LargeSrc<'a> {
    Bytes(&'a [u8]),
    Cell { cell: CellRef<'a>, len: usize },
}

impl LargeSrc<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Bytes(b) => b.len(),
            Self::Cell { len, .. } => *len,
        }
    }

    /// Fill a fresh exact buffer with the value; the buffer comes back in every case.
    ///
    /// # Safety
    /// Any non-inline view the cell reaches must still have live backing memory.
    unsafe fn fill(&self, buf: PageBuf) -> (PageBuf, Result<()>) {
        match self {
            Self::Bytes(b) => {
                let mut buf = buf;
                let r = buf.fill_exact(b);
                (buf, r)
            }
            Self::Cell { cell, len } => {
                let mut sink = PageSink::new(buf);
                // SAFETY: forwarded from the caller's contract.
                let r = unsafe { write_cell(&mut sink, cell, 0) }.and_then(|()| sink.check(*len));
                (sink.into_buf(), r)
            }
        }
    }

    /// Write the value to the store's spill slot.
    ///
    /// # Safety
    /// As for [`LargeSrc::fill`].
    unsafe fn spill(
        &self,
        slot: &mut Option<(SpillHandle, u64)>,
        spill: &dyn SpillStore,
    ) -> Result<(SpillHandle, u64)> {
        match self {
            Self::Bytes(b) => write_large(slot, spill, b),
            Self::Cell { cell, len } => {
                write_large_with(slot, spill, *len, |s: &mut SpillSink<'_>| {
                    // SAFETY: forwarded from the caller's contract.
                    unsafe { write_cell(s, cell, 0) }
                })
            }
        }
    }
}

impl KeptStore {
    /// Place the out of line values of the first `count` rows, in row order, writing their page
    /// slots. Returns how many rows are complete and whether the store stalled at the next one
    /// (what it placed for that row is undone).
    ///
    /// # Safety
    /// As for [`KeptStore::append_selected`].
    pub(super) unsafe fn place_larges(
        &mut self,
        src: &AppendSrc<'_>,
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
                    (view.len() as usize > LARGE_MIN).then(|| {
                        (
                            LargeSrc::Bytes(unsafe { view.as_bytes() }),
                            view.prefix_bytes(),
                        )
                    })
                } else if kind.is_nested() {
                    let (s, e) = *self
                        .spans
                        .as_slice()
                        .get(nci * rpp + off + i)
                        .ok_or_else(outside)?;
                    nci += 1;
                    if valid && (e - s) as usize > LARGE_MIN {
                        // SAFETY: forwarded from the caller's contract.
                        let cell = unsafe { col.cell(phys)? };
                        Some((
                            LargeSrc::Cell {
                                cell,
                                len: (e - s) as usize,
                            },
                            [0; 4],
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let Some((value, prefix)) = found else {
                    continue;
                };
                // Spilling cannot free what the open page holds when it has no rows yet, so a
                // store holding only that, and this row's own values, never stalls.
                let floor = if i == 0 && r0 == 0 {
                    self.mem_page(pi)?.buf.len_bytes()
                } else {
                    0
                };
                let row_held = self.larges_held_since(mark);
                // SAFETY: as above.
                let Some(idx) =
                    (unsafe { self.place_large(&value, kind == Kind::Str, pi, (floor, row_held), mem, spill)? })
                else {
                    self.rollback_larges(mark, pi, mem)?;
                    return Ok((i, true));
                };
                let page = self.mem_page_mut(pi)?;
                let slot = page.buf.region_mut(data_off + (r0 + i) * width, width)?;
                put_large_slot(slot, kind, value.len() as u32, prefix, idx)?;
            }
        }
        Ok((count, false))
    }

    pub(super) fn mem_page_mut(&mut self, pi: usize) -> Result<&mut Page> {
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
    /// its budget, or the ledger refused, and it holds more than `floor` plus the `row_held` bytes
    /// of this row's earlier values, which is what spilling cannot free. With nothing more held,
    /// the first value of a row is taken even past the budget (an overrun of at most one value)
    /// and a later one that does not fit, or any the ledger refuses, is written straight to spill.
    ///
    /// # Safety
    /// As for [`LargeSrc::fill`].
    unsafe fn place_large(
        &mut self,
        value: &LargeSrc<'_>,
        utf8: bool,
        pi: usize,
        (floor, row_held): (usize, usize),
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<Option<u32>> {
        let len = value_len(value.len())?;
        if self.larges.len() >= (LARGE_BIT - 1) as usize {
            return Err(SagaxError::Execution(
                "a kept store holds at most 2^31 large values".to_owned(),
            ));
        }
        let spillable = self.held > floor + row_held;
        let grow = self.larges.len().max(8);
        if !self.larges.has_room()
            && let Err(e) = mem.reserve_vec(&mut self.larges, grow)
        {
            return if is_refusal(&e) && spillable {
                Ok(None)
            } else {
                Err(e)
            };
        }
        let mut slot = LargeSlot {
            len,
            utf8,
            mem: None,
            spilled: None,
        };
        let mut direct = value.len() > self.budget;
        if !direct && self.held + ((value.len() + 7) & !7) > self.budget {
            if spillable {
                return Ok(None);
            }
            // Nothing to spill: the row's first value may overrun the budget, a later one does not.
            direct = row_held > 0;
        }
        if !direct {
            match mem.take_exact(value.len()) {
                Ok(buf) => {
                    // SAFETY: forwarded from the caller's contract.
                    let (buf, r) = unsafe { value.fill(buf) };
                    if let Err(e) = r {
                        mem.give_page(buf)?;
                        return Err(e);
                    }
                    self.held += buf.len_bytes();
                    slot.mem = Some(buf);
                }
                Err(e) if is_refusal(&e) => {
                    if spillable {
                        return Ok(None);
                    }
                    direct = true;
                }
                Err(e) => return Err(e),
            }
        }
        if direct {
            // SAFETY: as above.
            slot.spilled = Some(unsafe { value.spill(&mut self.large_spill, spill)? });
        }
        push_charged(&mut self.larges, mem, slot)?;
        let idx = self.larges.len() - 1;
        if let Some(e) = self.pages.as_mut_slice().get_mut(pi) {
            e.larges.1 = self.larges.len() as u32;
        }
        Ok(Some(idx as u32))
    }
}
