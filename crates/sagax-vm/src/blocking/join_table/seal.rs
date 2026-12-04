//! Seal: the directory of a join table, built in three budgeted passes over the build rows in
//! build order. Pass one finds each row's slot (tag, stored hash, then key equality against the
//! slot's first row), notes it and counts rows per slot; the runs of keys seen more than once are
//! then laid out; pass three writes those rows' addresses into their runs. Every pass is linear:
//! no step walks along a key's rows. One work unit is counted per row per pass and per
//! block of slots zeroed, and the position is saved when the budget is spent, so a call does at
//! most its budget plus one chunk of work.

use sagax_core::{Result, SagaxError};
use sagax_data::DEFAULT_CHUNK_CAP;
use sagax_data::kept::{ChargedVec, KeptStore, RowAddr, RunMemory};

use super::eq::{stored_hash, stored_key_eq};
use super::{
    DUP_BIT, JoinTable, MAX_SLOTS, NO_SLOT, Phase, WORDS_PER_PAGE, at, corrupt, pack, put, tag_of,
    unpack,
};

/// Where seal stands.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) enum Step {
    /// Zero the tags, entries and counts of the directory.
    #[default]
    Zero,
    /// Find each row's slot.
    Pass1,
    /// Zero the runs of repeated keys.
    ZeroDups,
    /// Give each repeated key its run.
    Layout,
    /// Write each repeated key's row addresses into its run.
    Pass3,
}

/// The rows of the store in build order: pages by number, slots within a page.
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct RowCursor {
    page: usize,
    slot: usize,
    ord: usize,
}

impl RowCursor {
    /// A cursor at the first row of page `page`; ordinals count from there.
    pub(super) fn at(page: usize) -> Self {
        Self {
            page,
            slot: 0,
            ord: 0,
        }
    }

    /// The next row and its ordinal among the rows from the cursor's start, or `None` after the
    /// last row of the pages below `end`.
    pub(super) fn next(
        &mut self,
        store: &KeptStore,
        end: usize,
    ) -> Result<Option<(RowAddr, usize)>> {
        loop {
            if self.page >= store.page_count().min(end) {
                return Ok(None);
            }
            let rows = store.page_rows(self.page).ok_or_else(|| {
                SagaxError::Execution("a build page of the join is not in memory".to_owned())
            })?;
            if self.slot < rows {
                let addr = RowAddr::new(self.page, self.slot as u16);
                let ord = self.ord;
                self.slot += 1;
                self.ord += 1;
                return Ok(Some((addr, ord)));
            }
            self.page += 1;
            self.slot = 0;
        }
    }
}

/// The saved position of a seal.
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct SealState {
    step: Step,
    cursor: RowCursor,
    /// Next slot of the layout pass.
    at: usize,
    /// Next free word of `dups`.
    next_off: usize,
}

/// Grow `v` with `x` to `target` elements, a chunk at a time while the budget lasts. Returns
/// whether it got there.
fn grow<T: Clone>(
    v: &mut ChargedVec<T>,
    target: usize,
    x: T,
    budget_left: &mut usize,
) -> Result<bool> {
    while v.len() < target {
        if *budget_left == 0 {
            return Ok(false);
        }
        let n = (target - v.len()).min(DEFAULT_CHUNK_CAP);
        if !v.resize_within(v.len() + n, x.clone()) {
            return Err(corrupt());
        }
        *budget_left = budget_left.saturating_sub(n);
    }
    Ok(true)
}

impl JoinTable {
    /// Work on the directory until it is built or `budget_left` is spent; each unit is one row of
    /// a pass or one block of slots zeroed. Returns whether the table is sealed; when it is not,
    /// call again with a fresh budget. Sealing a sealed table does nothing.
    pub(crate) fn seal(&mut self, mem: &mut RunMemory, budget_left: &mut usize) -> Result<bool> {
        match self.phase {
            Phase::Sealed => return Ok(true),
            Phase::Build if self.sp.is_some() => {
                return Err(SagaxError::Execution(
                    "a join table that spilled ends its build side with finish_build".to_owned(),
                ));
            }
            Phase::Build => self.begin_seal(mem)?,
            Phase::Sealing => {}
        }
        loop {
            match self.st.step {
                Step::Zero => {
                    let cap = self.dir.mask as usize + 1;
                    let words = self.matched_words();
                    if !(grow(&mut self.dir.tags, cap, 0, budget_left)?
                        && grow(&mut self.dir.entries, cap, 0, budget_left)?
                        && grow(&mut self.counts, cap, 0, budget_left)?
                        && grow(&mut self.matched_bits, words, 0, budget_left)?)
                    {
                        return Ok(false);
                    }
                    self.st.step = Step::Pass1;
                }
                Step::Pass1 => {
                    while *budget_left > 0 {
                        let Some((addr, _)) = self.st.cursor.next(&self.store, self.row_end())?
                        else {
                            mem.reserve_vec(&mut self.dir.dups, self.dup_words)?;
                            self.st.step = Step::ZeroDups;
                            break;
                        };
                        self.seal_row(addr)?;
                        *budget_left = budget_left.saturating_sub(1);
                    }
                    if self.st.step == Step::Pass1 {
                        return Ok(false);
                    }
                }
                Step::ZeroDups => {
                    if !grow(&mut self.dir.dups, self.dup_words, 0, budget_left)? {
                        return Ok(false);
                    }
                    self.st.step = Step::Layout;
                }
                Step::Layout => {
                    let cap = self.dir.mask as usize + 1;
                    while self.st.at < cap {
                        if *budget_left == 0 {
                            return Ok(false);
                        }
                        self.lay_out_slot(self.st.at)?;
                        self.st.at += 1;
                        *budget_left = budget_left.saturating_sub(1);
                    }
                    self.st.cursor = RowCursor::at(self.seg_lo);
                    self.st.step = Step::Pass3;
                }
                Step::Pass3 => {
                    while *budget_left > 0 {
                        let Some((addr, ord)) = self.st.cursor.next(&self.store, self.row_end())?
                        else {
                            mem.release_vec(std::mem::take(&mut self.slot_of))?;
                            mem.release_vec(std::mem::take(&mut self.counts))?;
                            self.phase = Phase::Sealed;
                            return Ok(true);
                        };
                        self.fill_run(addr, ord)?;
                        *budget_left = budget_left.saturating_sub(1);
                    }
                    return Ok(false);
                }
            }
        }
    }

    /// Size the directory from the exact row count (load at most 1/2) and charge it with the seal
    /// scratch before any of it exists.
    fn begin_seal(&mut self, mem: &mut RunMemory) -> Result<()> {
        let rows = usize::try_from(self.seal_rows()).unwrap_or(usize::MAX);
        let dir_rows = usize::try_from(self.dir_rows).unwrap_or(usize::MAX);
        let cap = dir_rows
            .saturating_mul(2)
            .max(8)
            .checked_next_power_of_two()
            .filter(|&c| c <= MAX_SLOTS && rows < NO_SLOT as usize)
            .ok_or_else(|| {
                SagaxError::Execution(
                    "the build side has too many rows for one join table".to_owned(),
                )
            })?;
        mem.reserve_vec(&mut self.dir.tags, cap)?;
        mem.reserve_vec(&mut self.dir.entries, cap)?;
        mem.reserve_vec(&mut self.counts, cap)?;
        mem.reserve_vec(&mut self.slot_of, rows)?;
        let words = self.matched_words();
        mem.reserve_vec(&mut self.matched_bits, words)?;
        self.dir.mask = (cap - 1) as u64;
        self.st = SealState {
            cursor: RowCursor::at(self.seg_lo),
            ..SealState::default()
        };
        self.phase = Phase::Sealing;
        Ok(())
    }

    /// Words of matched bits: a few for each store page when the kind marks matched rows, else none.
    fn matched_words(&self) -> usize {
        if self.marks_matched() {
            (self.row_end() - self.seg_lo) * WORDS_PER_PAGE
        } else {
            0
        }
    }

    /// Pass one for one row: find or claim its slot and count it.
    fn seal_row(&mut self, addr: RowAddr) -> Result<()> {
        if self.keep_null_keys && self.key_is_null(addr)? {
            return self.slot_of.push(NO_SLOT).map_err(|_| corrupt());
        }
        let h = stored_hash(&self.store, self.width, addr)?;
        let tag = tag_of(h);
        let mask = self.dir.mask as usize;
        let mut s = (h as usize) & mask;
        for _ in 0..=mask {
            let t = at(&self.dir.tags, s)?;
            if t == 0 {
                put(&mut self.dir.tags, s, tag)?;
                put(&mut self.dir.entries, s, pack(addr))?;
                put(&mut self.counts, s, 1)?;
                return self.slot_of.push(s as u32).map_err(|_| corrupt());
            }
            if t == tag {
                let first = unpack(at(&self.dir.entries, s)?);
                if stored_hash(&self.store, self.width, first)? == h
                    && stored_key_eq(&self.store, &self.keys, addr, first)?
                {
                    let n = at(&self.counts, s)?.checked_add(1).ok_or_else(|| {
                        SagaxError::Execution(
                            "a join key has more rows than one join table holds".to_owned(),
                        )
                    })?;
                    put(&mut self.counts, s, n)?;
                    // A second row makes a run of count and two rows; each further row adds one.
                    self.dup_words += if n == 2 { 3 } else { 1 };
                    return self.slot_of.push(s as u32).map_err(|_| corrupt());
                }
            }
            s = (s + 1) & mask;
        }
        Err(corrupt())
    }

    /// Pass two for one slot: a key with several rows gets a run in `dups` and its entry points
    /// there; its count becomes the fill position of pass three.
    fn lay_out_slot(&mut self, s: usize) -> Result<()> {
        let n = at(&self.counts, s)? as usize;
        if n < 2 {
            return Ok(());
        }
        let off = self.st.next_off;
        put(&mut self.dir.dups, off, n as u64)?;
        put(&mut self.dir.entries, s, DUP_BIT | off as u64)?;
        put(&mut self.counts, s, 0)?;
        self.st.next_off = off + 1 + n;
        Ok(())
    }

    /// Pass three for one row: a row of a repeated key goes to the next place of its run.
    fn fill_run(&mut self, addr: RowAddr, ord: usize) -> Result<()> {
        let s = at(&self.slot_of, ord)?;
        if s == NO_SLOT {
            return Ok(());
        }
        let s = s as usize;
        let e = at(&self.dir.entries, s)?;
        if e & DUP_BIT == 0 {
            return Ok(());
        }
        let k = at(&self.counts, s)? as usize;
        let off = (e & !DUP_BIT) as usize;
        put(&mut self.dir.dups, off + 1 + k, pack(addr))?;
        put(&mut self.counts, s, k as u32 + 1)
    }
}
