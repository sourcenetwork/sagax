//! A row stream: the rows of a chunk that a spilled partition (or the first table, once spilled)
//! must see later, kept in a [`KeptStore`] in arrival order.
//!
//! A row holds the chunk columns the table reads (its keys and aggregate inputs, in ascending
//! column order) and one 16-byte region of two words: the row's arrival, and a mask whose bits
//! `0..63` say which aggregates' filters took the row and whose bit 63 says the row was applied.
//! Only the page being written or read is in memory: a push spills every earlier page, a read
//! brings one back, and a page whose rows were all applied is released.

use sagax_core::{DataType, Result, SpillStore};
use sagax_data::kept::{AppendSrc, KeptConfig, KeptStore, RowAddr, RunMemory};
use sagax_data::{DEFAULT_CHUNK_CAP, DataChunk};

use super::{CAP, bad, over};

/// Bit of a row's mask that says it was applied.
pub(super) const APPLIED: u64 = 1 << 63;
/// Bytes of the per-row region: arrival, mask.
const META: usize = 16;

/// Rows of a chunk kept for later. See the module documentation.
pub(super) struct RowStream {
    store: KeptStore,
    /// The chunk columns kept, ascending; kept column `k` supplies chunk column `used[k]`.
    used: Box<[usize]>,
    /// Types of every chunk column, so a gathered chunk has the shape the table checks.
    types: Box<[DataType]>,
    meta_col: usize,
    rows: u64,
    unapplied: u64,
}

impl RowStream {
    /// An empty stream of the chunk columns `used` (ascending) of a chunk of `types`.
    pub(super) fn new(types: &[DataType], used: &[usize]) -> Result<Self> {
        let kept: Vec<DataType> = used
            .iter()
            .map(|&c| types.get(c).cloned().ok_or_else(|| bad("a column the chunk lacks")))
            .collect::<Result<_>>()?;
        let store = KeptStore::with_regions(
            &kept,
            &[META],
            KeptConfig {
                rows_per_page: DEFAULT_CHUNK_CAP as u16,
                budget: usize::MAX >> 2,
                key_bound: 0,
            },
        )?;
        Ok(Self {
            store,
            used: used.into(),
            types: types.into(),
            meta_col: used.len(),
            rows: 0,
            unapplied: 0,
        })
    }

    /// Rows pushed and not yet applied.
    pub(super) fn unapplied(&self) -> u64 {
        self.unapplied
    }

    /// Rows pushed.
    pub(super) fn rows(&self) -> u64 {
        self.rows
    }

    /// Bytes of the stream's pages in memory.
    pub(super) fn held(&self) -> usize {
        self.store.held()
    }

    /// Bytes of one page of this stream with no heap.
    pub(super) fn fixed_page_bytes(&self) -> usize {
        self.store.fixed_page_bytes()
    }

    /// Append the selected rows of `chunk`, in selection order. `arrival` and `mask` are indexed
    /// by chunk row. Every page but the last is spilled as soon as the next one is open.
    ///
    /// # Safety
    /// As [`super::GroupTable::update`]: the views of the kept columns are live.
    pub(super) unsafe fn push(
        &mut self,
        chunk: &DataChunk,
        arrival: &[u64],
        mask: &[u64],
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        let n = chunk.selection.len();
        let mut addrs = [RowAddr::new(0, 0); CAP];
        let mut from = 0;
        while from < n {
            let src = AppendSrc {
                chunk,
                from,
                cols: &self.used,
                keys: None,
            };
            // SAFETY: the caller's contract.
            let got = unsafe {
                self.store
                    .append_selected(&src, mem, spill, addrs.get_mut(..n).ok_or_else(over)?)?
            };
            if got == 0 {
                return Err(bad("a stream that took no row"));
            }
            for (i, &a) in addrs.iter().enumerate().skip(from).take(got) {
                let row = usize::from(chunk.selection.get(i));
                let m = mask.get(row).copied().ok_or_else(over)? & !APPLIED;
                let at = arrival.get(row).copied().ok_or_else(over)?;
                let slot = self.store.region_slot_mut(a, self.meta_col)?;
                for (d, w) in slot.as_chunks_mut::<8>().0.iter_mut().zip([at, m]) {
                    *d = w.to_le_bytes();
                }
            }
            from += got;
            self.rows += got as u64;
            self.unapplied += got as u64;
            self.spill_closed(mem, spill)?;
        }
        Ok(())
    }

    /// Spill every resident page but the newest.
    fn spill_closed(&mut self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        let last = self.store.page_count().saturating_sub(1);
        for p in 0..last {
            if self.store.is_resident(p) {
                self.store.spill_page(p, mem, spill)?;
            }
        }
        Ok(())
    }

    /// Spill every resident page, the newest too.
    pub(super) fn spill_all(&mut self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        for p in 0..self.store.page_count() {
            if self.store.is_resident(p) {
                self.store.spill_page(p, mem, spill)?;
            }
        }
        Ok(())
    }

    /// Pages the stream has (some released).
    pub(super) fn pages(&self) -> usize {
        self.store.page_count()
    }

    /// Bring page `page` into memory and gather its rows (at most 1,024) into `out`, shaped as
    /// the chunk the table reads, with each row's arrival and mask in `arrival` and `mask` by
    /// position. Returns the rows, or 0 for a released page. `out` is valid until the page is
    /// finished.
    pub(super) fn load(
        &mut self,
        page: usize,
        out: &mut DataChunk,
        arrival: &mut [u64],
        mask: &mut [u64],
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<usize> {
        if self.store.is_released(page) {
            return Ok(0);
        }
        self.store.read_page(page, mem, spill)?;
        let n = self
            .store
            .page_rows(page)
            .ok_or_else(|| bad("a stream page that is not in memory"))?;
        let addrs: Vec<RowAddr> = (0..n).map(|s| RowAddr::new(page, s as u16)).collect();
        out.reset_for_schema(&self.types, CAP);
        for (k, &c) in self.used.iter().enumerate() {
            self.store.gather_cols(&addrs, &[k], out, c)?;
        }
        out.row_count = n;
        out.selection.reset_flat(n);
        let meta = self.store.region(page, self.meta_col)?;
        for (i, w) in meta.chunks_exact(META).enumerate() {
            let word = |o: usize| {
                w.get(o..o + 8)
                    .and_then(|b| <[u8; 8]>::try_from(b).ok())
                    .map(u64::from_le_bytes)
                    .ok_or_else(over)
            };
            *arrival.get_mut(i).ok_or_else(over)? = word(0)?;
            *mask.get_mut(i).ok_or_else(over)? = word(8)?;
        }
        Ok(n)
    }

    /// Set the applied bit of the rows of `page` listed in `rows` (slots) and count them.
    pub(super) fn mark_applied(&mut self, page: usize, rows: &[u16]) -> Result<()> {
        let meta = self.store.region_mut(page, self.meta_col)?;
        for &r in rows {
            let w = meta
                .get_mut(usize::from(r) * META + 8..usize::from(r) * META + 16)
                .ok_or_else(over)?;
            let m = u64::from_le_bytes(<[u8; 8]>::try_from(&*w).map_err(|_| over())?) | APPLIED;
            w.copy_from_slice(&m.to_le_bytes());
        }
        self.unapplied = self.unapplied.saturating_sub(rows.len() as u64);
        Ok(())
    }

    /// Done with `page` after a pass: release it when every row was applied, else spill it.
    pub(super) fn finish_page(
        &mut self,
        page: usize,
        pending: bool,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        if pending {
            self.store.spill_page(page, mem, spill)
        } else {
            self.store.release_page(page, mem)?;
            self.store.fence(mem, spill)
        }
    }

    /// Give every page back.
    pub(super) fn release(self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        self.store.release(mem, spill)
    }
}
