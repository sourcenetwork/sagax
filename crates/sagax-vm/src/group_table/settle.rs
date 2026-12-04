//! Settling the rows a spilled table kept aside, and emitting the groups in arrival order.
//!
//! A stream's rows are applied to its table in passes. A pass reads the stream page by page and,
//! while memory allows, applies every unapplied row. Once a batch does not fit (the pass is
//! latched), only rows whose group is already in the table are applied: a row that would create a
//! group is left in the stream, and so is every later row of that key, since the key stays absent
//! for the rest of the pass. A group that exists at the end of a pass therefore saw all its rows,
//! in the order they arrived, so no group is split across passes and a Float64 sum is the sum of
//! the same additions in the same order as without a spill. The table of a finished pass is spilled
//! and a fresh table takes the next pass; a pass that applies nothing is an error.
//!
//! A CountDistinct is counted as the rows are applied: a row that adds a new (group, value) pair
//! adds one to its group's count, so the pair table is read back with its group table. A segment's
//! group pages plus its pair pages must fit the budget, so a CountDistinct larger than the budget
//! fails with the budget error rather than a wrong count.
//! Output is a merge by arrival of every table (the first table's groups, each partition's, and
//! the tables the passes made): each is already in arrival order, so the next group is the least
//! first row among the tables' cursors, and a run of groups from one table is gathered at once.

use sagax_core::{Result, SpillStore};
use sagax_data::kept::{ChargedVec, RowAddr, RunMemory};
use sagax_data::{DataChunk, SelectionVector};

use super::rows::{APPLIED, RowStream};
use super::spill::{Env, MAX_AGGS, SpillTable, out_of_budget};
use super::{
    CAP, Finalize, Given, GroupCx, GroupTable, HEAD_WIDTH, at_slice, bad, key_refs, over, put,
    room, set, sized,
};
use crate::hash_key::hash_key_columns;

/// Scratch of a settle, charged once.
struct Settle {
    chunk: DataChunk,
    arrival: ChargedVec<u64>,
    mask: ChargedVec<u64>,
    hashes: ChargedVec<u64>,
    cand: ChargedVec<u16>,
    hits: ChargedVec<u16>,
    done: ChargedVec<u16>,
    fsub: Vec<ChargedVec<u16>>,
    sel: SelectionVector,
}

impl Settle {
    fn new(aggs: usize, mem: &mut RunMemory) -> Result<Self> {
        let mut sel = SelectionVector::new_flat(0);
        sel.set_indices(&[0; CAP]);
        let mut fsub = Vec::with_capacity(aggs);
        for _ in 0..aggs {
            fsub.push(room(mem, CAP)?);
        }
        Ok(Self {
            // vertexia: the gathered chunk's columns are outside the ledger, one chunk per settle.
            chunk: DataChunk::empty(),
            arrival: sized(mem, CAP, 0)?,
            mask: sized(mem, CAP, 0)?,
            hashes: sized(mem, CAP, 0)?,
            cand: room(mem, CAP)?,
            hits: room(mem, CAP)?,
            done: room(mem, CAP)?,
            fsub,
            sel,
        })
    }

    fn release(self, mem: &mut RunMemory) -> Result<()> {
        mem.release_vec(self.arrival)?;
        mem.release_vec(self.mask)?;
        mem.release_vec(self.hashes)?;
        mem.release_vec(self.cand)?;
        mem.release_vec(self.hits)?;
        mem.release_vec(self.done)?;
        for v in self.fsub {
            mem.release_vec(v)?;
        }
        Ok(())
    }

    /// Apply `rows` (slots of the loaded page, increasing) to `table`, each aggregate taking the
    /// rows whose mask has its bit.
    ///
    /// # Safety
    /// The loaded page is in memory.
    unsafe fn apply(
        &mut self,
        table: &mut GroupTable,
        rows: &[u16],
        cx: &mut GroupCx<'_>,
    ) -> Result<()> {
        let aggs = self.fsub.len();
        let mut fl: [Option<&[u16]>; MAX_AGGS] = [None; MAX_AGGS];
        for (k, slot) in self.fsub.iter_mut().enumerate() {
            slot.clear();
            for &r in rows {
                if at_slice(self.mask.as_slice(), usize::from(r))? & (1 << k) != 0 {
                    put(slot, r)?;
                }
            }
        }
        for (k, slot) in self.fsub.iter().enumerate() {
            if slot.len() < rows.len() {
                *fl.get_mut(k).ok_or_else(over)? = Some(slot.as_slice());
            }
        }
        self.sel.set_indices(rows);
        std::mem::swap(&mut self.chunk.selection, &mut self.sel);
        let given = Given {
            hashes: self.hashes.as_slice(),
            arrival: self.arrival.as_slice(),
        };
        // SAFETY: the caller's contract.
        let r = unsafe {
            table.update_with(
                &mut self.chunk,
                fl.get(..aggs).ok_or_else(over)?,
                cx,
                Some(given),
            )
        };
        std::mem::swap(&mut self.chunk.selection, &mut self.sel);
        r
    }
}

/// One pass over `stream` into `table` (see the module documentation). `true` when it applied a
/// row.
fn pass(
    env: &Env,
    table: &mut GroupTable,
    stream: &mut RowStream,
    ss: &mut Settle,
    cx: &mut GroupCx<'_>,
) -> Result<bool> {
    let mut latched = false;
    let mut applied = 0usize;
    for page in 0..stream.pages() {
        // SAFETY: `ss.chunk` is read only until `finish_page` below spills or releases the page;
        // it is reloaded before the next page's rows are read.
        let n = unsafe {
            stream.load(
                page,
                &mut ss.chunk,
                ss.arrival.as_mut_slice(),
                ss.mask.as_mut_slice(),
                cx.mem,
                cx.spill,
            )?
        };
        if n == 0 {
            continue;
        }
        ss.cand.clear();
        for i in 0..n {
            if at_slice(ss.mask.as_slice(), i)? & APPLIED == 0 {
                put(&mut ss.cand, i as u16)?;
            }
        }
        if ss.cand.is_empty() {
            stream.finish_page(page, false, cx.mem, cx.spill)?;
            continue;
        }
        if env.key_cols.is_empty() {
            ss.hashes.as_mut_slice().fill(0);
        } else {
            let Settle {
                chunk,
                hashes,
                cand,
                ..
            } = &mut *ss;
            let h = hashes.as_mut_slice().get_mut(..n).ok_or_else(over)?;
            key_refs(chunk, &env.key_cols, |cols| {
                hash_key_columns(cx.simd, cols, Some(cand.as_slice()), h)
            })?;
        }
        ss.done.clear();
        let total = ss.cand.len();
        let mut k = 0;
        if !latched {
            k = total;
            while k > 0 && !fits(env, table, ss, k, false, cx) {
                k /= 2;
            }
            latched = k < total;
        }
        if k > 0 {
            let rows = ss.cand.as_slice().get(..k).ok_or_else(over)?.to_vec();
            // SAFETY: the page is loaded and stays so until it is finished.
            unsafe { ss.apply(table, &rows, cx)? };
            for r in rows {
                put(&mut ss.done, r)?;
            }
        }
        if k < total {
            let rest = ss.cand.as_slice().get(k..).ok_or_else(over)?.to_vec();
            table.probe(&ss.chunk, ss.hashes.as_slice(), &rest, &mut ss.hits)?;
            if !ss.hits.is_empty() {
                let hits = ss.hits.as_slice().to_vec();
                // Every hit lands in this pass (its group lives here), in batches that fit.
                let mut at = 0;
                while at < hits.len() {
                    let mut k = hits.len() - at;
                    if table.hits_grow() {
                        ss.cand.clear();
                        for &r in hits.get(at..).ok_or_else(over)? {
                            put(&mut ss.cand, r)?;
                        }
                        while k > 0 && !fits(env, table, ss, k, true, cx) {
                            k /= 2;
                        }
                        if k == 0 {
                            return Err(out_of_budget());
                        }
                    }
                    let batch = hits.get(at..at + k).ok_or_else(over)?;
                    // SAFETY: as above.
                    unsafe { ss.apply(table, batch, cx)? };
                    for &r in batch {
                        put(&mut ss.done, r)?;
                    }
                    at += k;
                }
            }
        }
        let done = ss.done.as_slice();
        stream.mark_applied(page, done)?;
        applied += done.len();
        stream.finish_page(page, done.len() < total, cx.mem, cx.spill)?;
    }
    Ok(applied > 0)
}

/// Whether `k` more rows (the first `k` candidates, `hits` when all join existing groups) fit in memory beside `table`.
fn fits(
    env: &Env,
    table: &GroupTable,
    ss: &mut Settle,
    k: usize,
    hits: bool,
    cx: &mut GroupCx<'_>,
) -> bool {
    let Some(head) = ss.cand.as_slice().get(..k) else {
        return false;
    };
    ss.sel.set_indices(head);
    std::mem::swap(&mut ss.chunk.selection, &mut ss.sel);
    let growth = table.dir.growth_bytes(k);
    let bound = if hits {
        env.bound_hits(&ss.chunk, k, growth)
    } else {
        env.bound(&ss.chunk, k, 1, growth)
    };
    std::mem::swap(&mut ss.chunk.selection, &mut ss.sel);
    table.held().saturating_add(bound) <= env.settle_limit && cx.mem.would_fit(bound)
}

/// Settle `stream` into `base` and, for what does not fit, into tables of `extra`.
fn settle_unit(
    env: &Env,
    base: &mut Option<GroupTable>,
    stream: &mut RowStream,
    extra: &mut Vec<GroupTable>,
    ss: &mut Settle,
    cx: &mut GroupCx<'_>,
) -> Result<()> {
    if base.is_none() {
        *base = Some(env.table(cx.dialect, cx.mem)?);
    }
    base.as_mut().ok_or_else(over)?.read_all(cx.mem, cx.spill)?;
    let mut which: Option<usize> = None;
    loop {
        let table = match which {
            None => base.as_mut().ok_or_else(over)?,
            Some(i) => extra.get_mut(i).ok_or_else(over)?,
        };
        let progressed = pass(env, table, stream, ss, cx)?;
        table.spill_all(cx.mem, cx.spill)?;
        table.drop_dirs(false, cx.mem)?;
        if stream.unapplied() == 0 {
            return Ok(());
        }
        if !progressed {
            return Err(out_of_budget());
        }
        extra.push(env.table(cx.dialect, cx.mem)?);
        which = Some(extra.len() - 1);
    }
}

/// Where the merge is in one table.
#[derive(Clone, Copy)]
struct Cursor {
    page: usize,
    slot: usize,
    first: u64,
    live: bool,
}

/// The tables of a settled aggregate and the merge over them.
pub(super) struct Merge {
    tables: Vec<GroupTable>,
    cur: Vec<Cursor>,
    tmp: DataChunk,
    addrs: ChargedVec<RowAddr>,
}

impl Merge {
    pub(super) fn release(self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        for t in self.tables {
            t.release(mem, spill)?;
        }
        mem.release_vec(self.addrs)
    }
}

/// The first row of group `slot` of `page` of `table`.
fn first_row(table: &GroupTable, page: usize, slot: usize) -> Result<u64> {
    let head = table.store.region(page, table.head_col)?;
    head.get(slot * HEAD_WIDTH + 16..slot * HEAD_WIDTH + 24)
        .and_then(|b| <[u8; 8]>::try_from(b).ok())
        .map(u64::from_le_bytes)
        .ok_or_else(over)
}

/// Move the cursor to the next group of its table, reading its page and giving back the one it
/// left.
fn seek(
    table: &mut GroupTable,
    c: &mut Cursor,
    mem: &mut RunMemory,
    spill: &dyn SpillStore,
) -> Result<()> {
    loop {
        if c.page >= table.store.page_count() {
            c.live = false;
            return Ok(());
        }
        table.store.read_page(c.page, mem, spill)?;
        let rows = table
            .store
            .page_rows(c.page)
            .ok_or_else(|| bad("a group page that is not in memory"))?;
        if c.slot >= rows {
            table.store.release_page(c.page, mem)?;
            table.store.fence(mem, spill)?;
            c.page += 1;
            c.slot = 0;
            continue;
        }
        c.first = first_row(table, c.page, c.slot)?;
        c.live = true;
        return Ok(());
    }
}

impl SpillTable {
    /// Apply every row kept aside to the table it belongs to.
    // vertexia: CountDistinct is counted incrementally at settle, not by streaming the pairs; a
    // pair stream settled in passes of its own would lift the segment-fits-the-budget ceiling.
    pub(super) fn settle(&mut self, cx: &mut GroupCx<'_>) -> Result<()> {
        for i in 0..self.parts.len() {
            let held = self
                .parts
                .get(i)
                .is_some_and(|p| !p.spilled && p.table.is_some());
            if held {
                self.spill_part(i, cx)?;
            }
        }
        let mut ss = Settle::new(self.env.aggs.len(), cx.mem)?;
        let Self {
            env,
            g0,
            g0_rows,
            g0_extra,
            parts,
            ..
        } = self;
        let mut res = Ok(());
        if let Some(s) = g0_rows.as_mut()
            && s.unapplied() > 0
        {
            res = settle_unit(env, g0, s, g0_extra, &mut ss, cx);
        }
        for p in parts.iter_mut() {
            if res.is_err() {
                break;
            }
            if let Some(s) = p.rows.as_mut()
                && s.unapplied() > 0
            {
                res = settle_unit(env, &mut p.table, s, &mut p.extra, &mut ss, cx);
            }
        }
        self.passes = self.g0_extra.len() + self.parts.iter().map(|p| p.extra.len()).sum::<usize>();
        ss.release(cx.mem)?;
        res
    }

    /// Gather every table into the merge and give the streams back.
    pub(super) fn begin_merge(&mut self, cx: &mut GroupCx<'_>) -> Result<()> {
        let mut tables = Vec::new();
        tables.extend(self.g0.take());
        tables.append(&mut self.g0_extra);
        if let Some(s) = self.g0_rows.take() {
            s.release(cx.mem, cx.spill)?;
        }
        for p in self.parts.iter_mut() {
            tables.extend(p.table.take());
            tables.append(&mut p.extra);
            if let Some(s) = p.rows.take() {
                s.release(cx.mem, cx.spill)?;
            }
        }
        let mut cur = vec![
            Cursor {
                page: 0,
                slot: 0,
                first: 0,
                live: true
            };
            tables.len()
        ];
        for (t, c) in tables.iter_mut().zip(cur.iter_mut()) {
            seek(t, c, cx.mem, cx.spill)?;
        }
        self.merge = Some(Merge {
            tables,
            cur,
            tmp: DataChunk::empty(),
            addrs: sized(cx.mem, CAP, RowAddr::new(0, 0))?,
        });
        Ok(())
    }

    /// The next groups of the merge, at most 1,024 and at most `*budget`.
    pub(super) fn merge_next(
        &mut self,
        out: &mut DataChunk,
        budget: &mut usize,
        cx: &mut GroupCx<'_>,
    ) -> Result<Finalize> {
        let m = self
            .merge
            .as_mut()
            .ok_or_else(|| bad("a merge that was not begun"))?;
        let Merge {
            tables,
            cur,
            tmp,
            addrs,
        } = m;
        if !cur.iter().any(|c| c.live) {
            return Ok(Finalize::Done);
        }
        let take = (*budget).min(CAP);
        if take == 0 {
            return Ok(Finalize::Yield);
        }
        {
            let t = tables.first().ok_or_else(over)?;
            out.reset_for_schema(&t.out_types, CAP);
        }
        let mut n = 0;
        while n < take {
            let (mut best, mut b1, mut b2) = (None, u64::MAX, u64::MAX);
            for (i, c) in cur.iter().enumerate().filter(|(_, c)| c.live) {
                if c.first < b1 {
                    b2 = b1;
                    b1 = c.first;
                    best = Some(i);
                } else if c.first < b2 {
                    b2 = c.first;
                }
            }
            // vertexia: a linear scan over the tables per run; a heap of cursors once a query
            // has more than a few hundred tables.
            let Some(i) = best else { break };
            let (t, c) = (
                tables.get_mut(i).ok_or_else(over)?,
                cur.get_mut(i).ok_or_else(over)?,
            );
            let rows = t
                .store
                .page_rows(c.page)
                .ok_or_else(|| bad("a group page that is not in memory"))?;
            let mut k = 0;
            while c.slot + k < rows && n + k < take {
                if k > 0 && first_row(t, c.page, c.slot + k)? >= b2 {
                    break;
                }
                set(addrs, k, RowAddr::new(c.page, (c.slot + k) as u16))?;
                k += 1;
            }
            t.finalize_addrs(addrs.as_slice().get(..k).ok_or_else(over)?, tmp)?;
            // vertexia: a run of one group costs a gather and an append; the long values are copied
            // into the output's arena because the page they sit in is given back at once.
            let DataChunk { columns, arena, .. } = &mut *out;
            for (d, s) in columns.iter_mut().zip(tmp.columns.iter()) {
                d.append_selected(s, &tmp.selection, Some(&mut *arena))?;
            }
            n += k;
            c.slot += k;
            seek(t, c, cx.mem, cx.spill)?;
        }
        out.row_count = n;
        out.selection.reset_flat(n);
        *budget -= n;
        Ok(Finalize::Rows)
    }
}
