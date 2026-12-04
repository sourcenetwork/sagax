//! The segment passes of a spilled join. A segment is read back, sealed like a whole build side
//! (a directory over its rows only), and joined with the probe partitions that can match it: every
//! partition for a segment of R0, its own for a segment of a build partition. A pass emits only
//! the passing pairs, writing them to a run of that probe partition with the probe row's arrival
//! number, and ORs the rows that had a pair into the partition's matched bits. The build rows of
//! the segment no pair passed are written to the unmatched stream of the segment's source
//! (Right and Full). The segment's pages are then written back to spill and the directory freed.
//!
//! Every step saves its position in [`Finish`] and yields when the work budget is spent.

use sagax_core::{Result, SpillStore};
use sagax_data::kept::{RowAddr, RunMemory};
use sagax_data::{CellRef, ColumnData, ColumnVector, DEFAULT_CHUNK_CAP};
use sagax_plan::JoinKind;
use sagax_simd::SimdTable;

use super::finish::{Finish, Pass, Seg, Stage};
use super::probe::{OnFilter, ProbeCursor, Probed};
use super::rows::push_stored;
use super::spill::{PartStore, Spill};
use super::{Dir, JoinTable, Phase, corrupt, swap_columns};

/// The probe partitions a segment of `src` is joined with.
fn scan_hi(src: usize, p: usize) -> usize {
    if src == 0 { p } else { src }
}

impl JoinTable {
    /// Read the segment's pages back (loading the values stored out of line), counting the rows
    /// that go in the directory; then size the directory.
    pub(super) fn fin_load(
        &mut self,
        sp: &mut Spill,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
        budget_left: &mut usize,
    ) -> Result<()> {
        let Spill { parts, fin, .. } = sp;
        let Finish { seg, big, .. } = fin;
        if !seg.swapped {
            if seg.src >= 1 {
                let part = parts.get_mut(seg.src - 1).ok_or_else(corrupt)?;
                std::mem::swap(&mut self.store, &mut part.store);
            }
            seg.swapped = true;
        }
        while seg.load_next < seg.hi {
            if *budget_left == 0 {
                return Ok(());
            }
            let page = seg.load_next;
            self.store.read_page(page, mem, spill)?;
            let rows = self.store.page_rows(page).ok_or_else(corrupt)?;
            let mut nulls = 0;
            for slot in 0..rows {
                let addr = RowAddr::new(page, slot as u16);
                // vertexia: values stored out of line are loaded whole and not counted in the
                // segment's size; the grant refuses the load if they do not fit.
                for &c in big.iter() {
                    self.store.load_large(addr, c, mem, spill)?;
                }
                if self.keep_null_keys && self.key_is_null(addr)? {
                    nulls += 1;
                }
            }
            seg.dir_rows += (rows - nulls) as u64;
            seg.load_next += 1;
            *budget_left = budget_left.saturating_sub(rows.max(1));
        }
        self.seg_lo = seg.lo;
        self.seg_hi = seg.hi;
        self.seg_rows = seg.rows;
        self.dir_rows = seg.dir_rows;
        self.phase = Phase::Build;
        fin.stage = Stage::Seal;
        Ok(())
    }

    /// The segment is sealed: start its passes.
    pub(super) fn fin_seal_done(&mut self, sp: &mut Spill) {
        let Spill { sz, fin, probe, .. } = sp;
        if probe.is_none() {
            fin.stage = Stage::Unmatched;
            return;
        }
        self.pass_mode = true;
        let lo = if fin.seg.src == 0 { 0 } else { fin.seg.src - 1 };
        let hi = scan_hi(fin.seg.src, sz.p);
        // A segment passes over probe partitions `lo..hi`; an empty range skips to the unmatched rows.
        fin.pass = Pass {
            pb: lo.min(hi),
            ..Pass::default()
        };
        fin.stage = Stage::Scan;
    }

    /// Pass the probe partitions over the sealed segment, a probe page at a time.
    pub(super) fn fin_scan(
        &mut self,
        sp: &mut Spill,
        simd: &SimdTable,
        mut on: Option<&mut dyn OnFilter>,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
        budget_left: &mut usize,
    ) -> Result<()> {
        let Spill { sz, fin, probe, .. } = sp;
        let Some(ps) = probe.as_mut() else {
            fin.stage = Stage::Unmatched;
            return Ok(());
        };
        let hi_b = scan_hi(fin.seg.src, sz.p);
        let decides = !ps.bits.is_empty();
        let has_runs = matches!(
            self.kind,
            JoinKind::Inner | JoinKind::Right | JoinKind::Left | JoinKind::Full
        );
        let nleft = ps.nleft;
        let arr = ps.pcols.len();
        loop {
            if *budget_left == 0 {
                return Ok(());
            }
            if fin.pass.pb >= hi_b {
                self.pass_mode = false;
                fin.stage = Stage::Unmatched;
                return Ok(());
            }
            let pb = fin.pass.pb;
            let part = ps.parts.get_mut(pb).ok_or_else(corrupt)?;
            if !fin.pass.open {
                if part.meta.pages() == 0 {
                    fin.pass.pb += 1;
                    continue;
                }
                if decides {
                    ps.bits.get_mut(pb).ok_or_else(corrupt)?.begin(mem, true)?;
                }
                if has_runs {
                    let run = PartStore::new(&fin.rec_types, sz.rows)?;
                    fin.runs.get_mut(pb).ok_or_else(corrupt)?.push(run);
                }
                fin.pass.open = true;
                fin.pass.page = 0;
                fin.pass.in_page = false;
            }
            let page = fin.pass.page;
            if !fin.pass.in_page {
                if page >= part.meta.pages() {
                    if decides {
                        ps.bits.get_mut(pb).ok_or_else(corrupt)?.end(spill)?;
                    }
                    if has_runs {
                        let run = fin
                            .runs
                            .get_mut(pb)
                            .and_then(|r| r.last_mut())
                            .ok_or_else(corrupt)?;
                        run.close_all(mem, spill)?;
                    }
                    fin.pass.pb += 1;
                    fin.pass.open = false;
                    continue;
                }
                part.store.read_page(page, mem, spill)?;
                let rows = part.store.page_rows(page).ok_or_else(corrupt)?;
                fin.pchunk.reset_for_schema(&ps.types, DEFAULT_CHUNK_CAP);
                for slot in 0..rows {
                    let addr = RowAddr::new(page, slot as u16);
                    part.load_row(addr, mem, spill)?;
                    for c in 0..=arr {
                        let col = fin.pchunk.columns.get_mut(c).ok_or_else(corrupt)?;
                        push_stored(col, &part.store, addr, c, &mut fin.pchunk.arena)?;
                    }
                }
                fin.pchunk.row_count = rows;
                fin.pchunk.selection.reset_flat(rows);
                fin.pass.in_page = true;
                fin.pass.cursor = ProbeCursor::default();
                fin.chunk_hits.as_mut_slice().fill(0);
                *budget_left = budget_left.saturating_sub(rows.max(1));
                continue;
            }
            let done = self.probe(
                simd,
                &fin.pchunk,
                &ps.key_pos,
                ps.stage_cols.get(..nleft).ok_or_else(corrupt)?,
                on.as_mut().map(|o| &mut **o as &mut dyn OnFilter),
                &mut fin.pout,
                &mut fin.pass.cursor,
                budget_left,
            )? == Probed::Done;
            if decides {
                for &h in self.hits.as_slice() {
                    let h = usize::from(h);
                    let w = fin
                        .chunk_hits
                        .as_mut_slice()
                        .get_mut(h / 64)
                        .ok_or_else(corrupt)?;
                    *w |= 1 << (h % 64);
                }
            }
            if has_runs && fin.pout.row_count > 0 {
                self.write_record(fin, part, page, pb, arr, mem, spill)?;
            }
            if done {
                if decides {
                    let bits = ps.bits.get_mut(pb).ok_or_else(corrupt)?;
                    for i in 0..fin.pchunk.row_count {
                        let w = fin
                            .chunk_hits
                            .as_slice()
                            .get(i / 64)
                            .copied()
                            .ok_or_else(corrupt)?;
                        bits.step((w >> (i % 64)) & 1 == 1, spill)?;
                    }
                }
                // The page is needed again by the next pass.
                part.store.spill_page(page, mem, spill)?;
                fin.pass.page += 1;
                fin.pass.in_page = false;
            }
        }
    }

    /// Append the pass output of a call to the partition's open run: the output columns, then the
    /// probe row's arrival number (read from the probe store at the row the pair came from).
    #[allow(clippy::too_many_arguments)] // the finish state, the probe page and its position, the memory and the spill store are one call
    fn write_record(
        &mut self,
        fin: &mut Finish,
        part: &PartStore,
        page: usize,
        pb: usize,
        arr: usize,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        let w = self.out_schema.len();
        let cnt = fin.pout.row_count;
        swap_columns(&mut fin.pout, &mut fin.rec, w);
        let res = (|| {
            {
                let col = fin.rec.columns.get_mut(w).ok_or_else(corrupt)?;
                col.clear();
                let ColumnVector { data, validity, .. } = col;
                let ColumnData::Int64(v) = data else {
                    return Err(corrupt());
                };
                let v = v.owned_mut();
                for &pos in self.out_pos.as_slice() {
                    match part.store.cell(RowAddr::new(page, pos), arr)? {
                        CellRef::Int64(a) => v.push(a),
                        _ => return Err(corrupt()),
                    }
                }
                validity.resize(cnt, true);
            }
            fin.rec.row_count = cnt;
            fin.rec.selection.reset_flat(cnt);
            let run = fin
                .runs
                .get_mut(pb)
                .and_then(|r| r.last_mut())
                .ok_or_else(corrupt)?;
            // SAFETY: the record's views point into the segment's pages and the probe page, which
            // stay in memory through this call; the strings are the ones the stores validated.
            unsafe {
                run.append_all(
                    &fin.rec,
                    &fin.rec_cols,
                    self.addrs.as_mut_slice(),
                    mem,
                    spill,
                )
            }
        })();
        swap_columns(&mut fin.pout, &mut fin.rec, w);
        res
    }

    /// Write the segment's build rows no pair passed to its source's unmatched stream with their
    /// build arrival, a page at a time (Right and Full).
    pub(super) fn fin_unmatched(
        &mut self,
        sp: &mut Spill,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
        budget_left: &mut usize,
    ) -> Result<()> {
        let fin = &mut sp.fin;
        if !self.marks_matched() {
            fin.stage = Stage::Unload;
            return Ok(());
        }
        let width = self.width;
        while fin.seg.um_page < fin.seg.hi {
            if *budget_left == 0 {
                return Ok(());
            }
            let page = fin.seg.um_page;
            let rows = self.store.page_rows(page).ok_or_else(corrupt)?;
            let seg: &mut Seg = &mut fin.seg;
            fin.uchunk
                .reset_for_schema(&fin.um_types, DEFAULT_CHUNK_CAP);
            let mut n = 0;
            for slot in 0..rows {
                let addr = RowAddr::new(page, slot as u16);
                let ord = if seg.src == 0 {
                    seg.um_ord + slot as u64
                } else {
                    match self.store.cell(addr, width + 1)? {
                        CellRef::Int64(a) => a as u64,
                        _ => return Err(corrupt()),
                    }
                };
                if self.is_matched(addr)? {
                    continue;
                }
                for c in 0..width {
                    let col = fin.uchunk.columns.get_mut(c).ok_or_else(corrupt)?;
                    push_stored(col, &self.store, addr, c, &mut fin.uchunk.arena)?;
                }
                let col = fin.uchunk.columns.get_mut(width).ok_or_else(corrupt)?;
                let ColumnVector { data, validity, .. } = col;
                let ColumnData::Int64(v) = data else {
                    return Err(corrupt());
                };
                v.owned_mut().push(ord as i64);
                validity.push(true);
                n += 1;
            }
            seg.um_ord += rows as u64;
            seg.um_page += 1;
            if n > 0 {
                fin.uchunk.row_count = n;
                fin.uchunk.selection.reset_flat(n);
                let un = fin.unmatched.get_mut(seg.src).ok_or_else(corrupt)?;
                // SAFETY: the views point into the segment's pages, in memory until the unload.
                unsafe {
                    un.append_all(
                        &fin.uchunk,
                        &fin.um_cols,
                        self.addrs.as_mut_slice(),
                        mem,
                        spill,
                    )
                }?;
            }
            *budget_left = budget_left.saturating_sub(rows.max(1));
        }
        fin.stage = Stage::Unload;
        Ok(())
    }

    /// Free the segment's directory, write its pages back to spill and give the table's own store
    /// back; the next segment is planned.
    pub(super) fn fin_unload(
        &mut self,
        sp: &mut Spill,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        let Spill { parts, fin, .. } = sp;
        self.reset_dir(mem)?;
        for page in fin.seg.lo..fin.seg.hi {
            self.store.spill_page(page, mem, spill)?;
        }
        if fin.seg.src >= 1 {
            let part = parts.get_mut(fin.seg.src - 1).ok_or_else(corrupt)?;
            std::mem::swap(&mut self.store, &mut part.store);
        }
        fin.seg.swapped = false;
        self.seg_lo = 0;
        self.seg_hi = usize::MAX;
        self.seg_rows = 0;
        self.pass_mode = false;
        self.phase = Phase::Sealed;
        fin.stage = Stage::NextSeg;
        Ok(())
    }

    /// Release the directory and the matched bits, leaving the table ready for another segment.
    fn reset_dir(&mut self, mem: &mut RunMemory) -> Result<()> {
        let Dir {
            tags,
            entries,
            dups,
            mask: _,
        } = std::mem::take(&mut self.dir);
        mem.release_vec(tags)?;
        mem.release_vec(entries)?;
        mem.release_vec(dups)?;
        mem.release_vec(std::mem::take(&mut self.slot_of))?;
        mem.release_vec(std::mem::take(&mut self.counts))?;
        mem.release_vec(std::mem::take(&mut self.matched_bits))?;
        self.dup_words = 0;
        self.st = Default::default();
        Ok(())
    }
}
