//! Matched bits of a probe partition of a spilled join: one bit per probe row in row order, which
//! a segment pass sets for the rows that had a passing pair. The bits live in the spill store as
//! whole words. A pass reads the old bits and writes the new ones strictly in row order, a block
//! of words at a time, so one pass holds two small blocks however many probe rows there are; its
//! end makes the new bits the old ones. A partition that no pass has touched has no slot and
//! every bit is 0.

use sagax_core::{Result, SpillHandle, SpillStore};
use sagax_data::kept::{ChargedVec, RunMemory};

use super::corrupt;

/// Words of a block read or written at once.
const BLOCK: usize = 64;

/// The bits of one probe partition. See the module documentation.
#[derive(Default)]
pub(super) struct BitStream {
    old: Option<SpillHandle>,
    old_words: u64,
    new: Option<SpillHandle>,
    write: bool,
    /// Next row ordinal of the pass.
    ord: u64,
    rd: ChargedVec<u64>,
    rd_base: u64,
    wr: ChargedVec<u64>,
    bytes: ChargedVec<u8>,
    cur_old: u64,
    cur_new: u64,
}

impl BitStream {
    /// Start a pass over the partition's rows from the first. With `write`, the pass sets bits
    /// and [`BitStream::end`] keeps them.
    pub(super) fn begin(&mut self, mem: &mut RunMemory, write: bool) -> Result<()> {
        self.rd.clear();
        self.wr.clear();
        self.bytes.clear();
        mem.reserve_vec(&mut self.rd, BLOCK)?;
        mem.reserve_vec(&mut self.wr, BLOCK)?;
        mem.reserve_vec(&mut self.bytes, BLOCK * 8)?;
        self.write = write;
        self.ord = 0;
        self.rd_base = u64::MAX;
        self.new = None;
        self.cur_old = 0;
        self.cur_new = 0;
        Ok(())
    }

    /// The old bit of the next row, with the new bit (old or `hit`) written when the pass writes.
    pub(super) fn step(&mut self, hit: bool, spill: &dyn SpillStore) -> Result<bool> {
        let b = (self.ord % 64) as u32;
        if b == 0 {
            self.cur_old = self.old_word(self.ord / 64, spill)?;
            self.cur_new = 0;
        }
        let old = (self.cur_old >> b) & 1 == 1;
        if self.write {
            self.cur_new |= u64::from(old || hit) << b;
            if b == 63 {
                self.push_word(self.cur_new, spill)?;
            }
        }
        self.ord += 1;
        Ok(old)
    }

    fn old_word(&mut self, w: u64, spill: &dyn SpillStore) -> Result<u64> {
        let Some(h) = self.old else { return Ok(0) };
        if w >= self.old_words {
            return Err(corrupt());
        }
        if self.rd_base == u64::MAX || w < self.rd_base || w >= self.rd_base + BLOCK as u64 {
            let base = w - w % BLOCK as u64;
            let n = ((self.old_words - base) as usize).min(BLOCK);
            if !self.bytes.resize_within(n * 8, 0) {
                return Err(corrupt());
            }
            let got = spill.read_spill_into(h, base * 8, self.bytes.as_mut_slice())?;
            if got != n * 8 {
                return Err(corrupt());
            }
            self.rd.clear();
            for c in self.bytes.as_slice().as_chunks::<8>().0 {
                self.rd
                    .push(u64::from_le_bytes(*c))
                    .map_err(|_| corrupt())?;
            }
            self.rd_base = base;
        }
        self.rd
            .as_slice()
            .get((w - self.rd_base) as usize)
            .copied()
            .ok_or_else(corrupt)
    }

    fn push_word(&mut self, w: u64, spill: &dyn SpillStore) -> Result<()> {
        self.wr.push(w).map_err(|_| corrupt())?;
        if self.wr.len() == BLOCK {
            self.flush(spill)?;
        }
        Ok(())
    }

    fn flush(&mut self, spill: &dyn SpillStore) -> Result<()> {
        if self.wr.is_empty() {
            return Ok(());
        }
        let h = match self.new {
            Some(h) => h,
            None => {
                let h = spill.create_spill()?;
                self.new = Some(h);
                h
            }
        };
        self.bytes.clear();
        for &w in self.wr.as_slice() {
            if !self.bytes.extend_within(&w.to_le_bytes()) {
                return Err(corrupt());
            }
        }
        spill.write_spill(h, self.bytes.as_slice())?;
        self.wr.clear();
        Ok(())
    }

    /// End the pass: the rows visited are all the partition's rows. A writing pass keeps its bits
    /// in place of the old ones.
    pub(super) fn end(&mut self, spill: &dyn SpillStore) -> Result<()> {
        if !self.write {
            return Ok(());
        }
        if !self.ord.is_multiple_of(64) {
            self.push_word(self.cur_new, spill)?;
        }
        self.flush(spill)?;
        if let Some(h) = self.old.take() {
            spill.drop_spill(h);
        }
        self.old = self.new.take();
        self.old_words = self.ord.div_ceil(64);
        self.write = false;
        Ok(())
    }

    /// Free the spill slots and the charged blocks.
    pub(super) fn release(self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        let Self {
            old,
            new,
            rd,
            wr,
            bytes,
            old_words: _,
            write: _,
            ord: _,
            rd_base: _,
            cur_old: _,
            cur_new: _,
        } = self;
        for h in [old, new].into_iter().flatten() {
            spill.drop_spill(h);
        }
        mem.release_vec(rd)?;
        mem.release_vec(wr)?;
        mem.release_vec(bytes)
    }
}
