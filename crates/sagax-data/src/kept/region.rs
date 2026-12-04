//! State regions of a [`KeptStore`]: per-row bytes owned by the caller, written in place.
//!
//! A region column (see [`KeptStore::with_regions`]) is laid out like a value column, one slot of
//! its width per row, in the fixed part of the page, so it spills, reads back and moves with the
//! page as bytes. Nothing but [`KeptStore::region_mut`] writes a page after `append_selected`,
//! and it reaches only the slots of one region column of one in-memory page: the validity bits,
//! the other columns, the keys and the heap are outside its range, so every value that was
//! gathered before a region write gathers the same after it.

use sagax_core::{Result, SagaxError};

use super::layout::RowAddr;
use super::store::{KeptStore, PageEntry, PageSlot};

fn not_a_region() -> SagaxError {
    SagaxError::Execution("a kept column is not a state region".to_owned())
}

impl KeptStore {
    /// Bytes per row of the state region column `col`.
    pub fn region_width(&self, col: usize) -> Result<usize> {
        let kc = self.col(col)?;
        if kc.kind.is_region() {
            Ok(kc.width())
        } else {
            Err(not_a_region())
        }
    }

    /// The slots of region column `col` of an in-memory page: `rows * width` bytes, row `r` at
    /// `r * width`, 8-byte aligned.
    pub fn region(&self, page: usize, col: usize) -> Result<&[u8]> {
        let kc = self.col(col)?;
        if !kc.kind.is_region() {
            return Err(not_a_region());
        }
        let p = self.mem_page(page)?;
        p.buf
            .region(kc.data_off as usize, usize::from(p.rows) * kc.width())
    }

    /// The slots of region column `col` of an in-memory page, for writing in place: the same
    /// bytes as [`KeptStore::region`]. No other cell of the page is reachable through it.
    pub fn region_mut(&mut self, page: usize, col: usize) -> Result<&mut [u8]> {
        let Self { layout, pages, .. } = self;
        let kc = layout.cols.get(col).ok_or_else(not_a_region)?;
        if !kc.kind.is_region() {
            return Err(not_a_region());
        }
        match pages.as_mut_slice().get_mut(page) {
            Some(PageEntry {
                slot: PageSlot::Mem(p),
                ..
            }) => {
                let len = usize::from(p.rows) * kc.width();
                p.buf.region_mut(kc.data_off as usize, len)
            }
            _ => Err(SagaxError::Execution(
                "a kept page is not in memory".to_owned(),
            )),
        }
    }

    /// The slot of row `addr` in region column `col`, for writing in place.
    pub fn region_slot_mut(&mut self, addr: RowAddr, col: usize) -> Result<&mut [u8]> {
        let w = self.region_width(col)?;
        self.region_mut(addr.page(), col)?
            .get_mut(addr.slot() * w..(addr.slot() + 1) * w)
            .ok_or_else(|| SagaxError::Execution("a row address is outside this store".to_owned()))
    }
}
