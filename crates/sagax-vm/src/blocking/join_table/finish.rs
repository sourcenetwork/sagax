//! The end of a spilled join, as a resumable state machine: the passes over the segments (in
//! `passes.rs`), the merges that put the kept output rows back in the reference order, the final
//! emit and the drain of unmatched build rows.
//!
//! Order. A probe row matches only the rows of R0 (the pages built before the first spill) and of
//! its own build partition, and R0 precedes every partition in build order. So the output rows of
//! one probe row are the rows of the passes in pass order, and a merge of the passes' runs keyed on
//! (probe arrival, run rank) restores the reference order inside one probe partition; the
//! partitions' arrivals are distinct, so one merge across them restores the global probe order.
//! Each pass writes one run per probe partition. The runs of a partition are merged `fan` at a
//! time, in rank order, until one is left. The final merge then reads, per partition, its run and
//! its probe stream (a probe row with no passing pair is padded, or kept or dropped by the kind,
//! from the partition's matched bits) and writes chunks of at most `out_cap` rows.
//!
//! Every reader holds at most the page it reads and the one before it, and the one before it is
//! closed only at the start of the next call, after the chunk that views it has been taken.

use sagax_core::{DataType, Result, SagaxError, SpillStore};
use sagax_data::kept::{ChargedVec, RowAddr, RunMemory};
use sagax_data::{CellRef, DEFAULT_CHUNK_CAP, DataChunk};
use sagax_plan::JoinKind;
use sagax_simd::SimdTable;

use super::probe::{OnFilter, ProbeCursor, Probed};
use super::rows::{push_nulls, push_stored};
use super::spill::{PartStore, Spill, dir_bytes, large_cols};
use super::{JoinTable, Phase, corrupt};

/// Where the end of a spilled join stands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Stage {
    Start,
    NextSeg,
    Load,
    Seal,
    Scan,
    Unmatched,
    Unload,
    Compact,
    Emit,
    Done,
}

/// A segment of the build side: pages `lo..hi` of R0 (`src` 0) or of build partition `src - 1`,
/// small enough that their directory fits the grant beside the reserve.
#[derive(Clone, Copy, Debug)]
pub(super) struct Seg {
    pub(super) src: usize,
    pub(super) lo: usize,
    pub(super) hi: usize,
    pub(super) rows: u64,
    pub(super) dir_rows: u64,
    /// Next page to read back.
    pub(super) load_next: usize,
    /// Whether the segment's pages are the table's store (the partition's store is swapped in).
    pub(super) swapped: bool,
    /// Next page whose unmatched rows are written.
    pub(super) um_page: usize,
    /// Build arrival of the next row to write (R0 only; a partition row carries its own).
    pub(super) um_ord: u64,
}

/// The position of a segment pass over the probe partitions.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Pass {
    /// Probe partition being scanned.
    pub(super) pb: usize,
    /// Whether the partition's scan has begun (its bits and run are open).
    pub(super) open: bool,
    /// Next page of the partition, or the page held in `pchunk` when `in_page`.
    pub(super) page: usize,
    pub(super) in_page: bool,
    pub(super) cursor: ProbeCursor,
}

/// How a reader's rows are used.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Role {
    /// Rows of a run, or of an unmatched stream.
    Run,
    /// Probe rows of partition `b` (`p` is the null stream).
    Probe(usize),
}

/// What the head of a reader holds.
enum Head {
    End,
    Key(i64),
    /// The reader needs a third page: the chunk must be taken first.
    Flush,
}

/// A sequential reader of a store whose rows are ordered by the Int64 column `key_col`.
pub(super) struct Rd {
    ps: PartStore,
    key_col: usize,
    role: Role,
    page: usize,
    slot: usize,
    rows: usize,
    loaded: bool,
    old: Option<usize>,
}

impl Rd {
    fn new(ps: PartStore, key_col: usize, role: Role) -> Self {
        Self {
            ps,
            key_col,
            role,
            page: 0,
            slot: 0,
            rows: 0,
            loaded: false,
            old: None,
        }
    }

    fn addr(&self) -> RowAddr {
        RowAddr::new(self.page, self.slot as u16)
    }

    /// The key of the next row, reading its page back when needed.
    fn head(&mut self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<Head> {
        loop {
            if self.loaded {
                if self.slot < self.rows {
                    return match self.ps.store.cell(self.addr(), self.key_col)? {
                        CellRef::Int64(k) => Ok(Head::Key(k)),
                        _ => Err(corrupt()),
                    };
                }
                if self.old.is_some() {
                    return Ok(Head::Flush);
                }
                self.old = Some(self.page);
                self.page += 1;
                self.slot = 0;
                self.rows = 0;
                self.loaded = false;
            }
            if self.page >= self.ps.meta.pages() {
                return Ok(Head::End);
            }
            self.ps.store.read_page(self.page, mem, spill)?;
            self.rows = self.ps.store.page_rows(self.page).ok_or_else(corrupt)?;
            self.loaded = true;
        }
    }

    /// Free the page read before the current one.
    fn close_old(&mut self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        if let Some(p) = self.old.take() {
            self.ps.store.release_page(p, mem)?;
            self.ps.store.fence(mem, spill)?;
        }
        Ok(())
    }
}

/// The reader to take the next row from.
enum Pick {
    End,
    Flush,
    Row(usize),
}

/// The reader with the smallest key, the lowest index among equals.
fn pick(rds: &mut [Rd], mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<Pick> {
    // vertexia: a scan of the readers per row; a loser tree if the fan ever needs to be large.
    let mut best: Option<(i64, usize)> = None;
    for (i, rd) in rds.iter_mut().enumerate() {
        match rd.head(mem, spill)? {
            Head::End => {}
            Head::Flush => return Ok(Pick::Flush),
            Head::Key(k) => {
                if best.is_none_or(|(b, _)| k < b) {
                    best = Some((k, i));
                }
            }
        }
    }
    Ok(best.map_or(Pick::End, |(_, i)| Pick::Row(i)))
}

/// A merge in progress.
pub(super) struct Job {
    rds: Vec<Rd>,
    /// The run a level merge writes.
    out: Option<PartStore>,
    /// The probe partition a level merge belongs to.
    b: usize,
    /// The final non-empty chunk was returned to the caller; the next call releases the readers
    /// once the caller has consumed every view pointing into their pages.
    eof: bool,
}

impl Job {
    fn close_old(&mut self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        self.rds
            .iter_mut()
            .try_for_each(|r| r.close_old(mem, spill))
    }

    fn release(self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        let Self {
            rds,
            out,
            b: _,
            eof: _,
        } = self;
        for rd in rds {
            rd.ps.release(mem, spill)?;
        }
        match out {
            Some(o) => o.release(mem, spill),
            None => Ok(()),
        }
    }
}

/// What a spilled table keeps for the end of the join. See the module documentation.
pub(super) struct Finish {
    pub(super) stage: Stage,
    pub(super) seg: Seg,
    /// Next source to plan a segment from (0 is R0, `b + 1` partition `b`) and its next page.
    pub(super) src: usize,
    pub(super) next_page: usize,
    /// Build arrival of the first row of the next R0 segment.
    pub(super) base_next: u64,
    /// Segments planned: of R0, and of each build partition.
    pub(super) r0_segs: u32,
    pub(super) part_segs: Vec<u32>,
    /// The runs of each probe partition, in pass order.
    pub(super) runs: Vec<Vec<PartStore>>,
    /// The build rows no pair passed, per source (Right and Full), in build order.
    pub(super) unmatched: Vec<PartStore>,
    pub(super) pass: Pass,
    /// The probe rows of the page being passed, the pass output, the run record and the
    /// unmatched record chunks.
    pub(super) pchunk: DataChunk,
    pub(super) pout: DataChunk,
    pub(super) rec: DataChunk,
    pub(super) uchunk: DataChunk,
    /// One bit per row of `pchunk` that had a passing pair, across the calls that join it.
    pub(super) chunk_hits: ChargedVec<u64>,
    /// Build columns whose values may be out of line.
    pub(super) big: Vec<usize>,
    pub(super) rec_types: Vec<DataType>,
    pub(super) rec_cols: Vec<usize>,
    pub(super) um_types: Vec<DataType>,
    pub(super) um_cols: Vec<usize>,
    /// Next probe partition to compact.
    pub(super) merge_b: usize,
    pub(super) job: Option<Job>,
}

impl Finish {
    pub(super) fn new() -> Self {
        Self {
            stage: Stage::Start,
            seg: Seg {
                src: 0,
                lo: 0,
                hi: 0,
                rows: 0,
                dir_rows: 0,
                load_next: 0,
                swapped: false,
                um_page: 0,
                um_ord: 0,
            },
            src: 0,
            next_page: 0,
            base_next: 0,
            r0_segs: 0,
            part_segs: Vec::new(),
            runs: Vec::new(),
            unmatched: Vec::new(),
            pass: Pass::default(),
            pchunk: DataChunk::empty(),
            pout: DataChunk::empty(),
            rec: DataChunk::empty(),
            uchunk: DataChunk::empty(),
            chunk_hits: ChargedVec::default(),
            big: Vec::new(),
            rec_types: Vec::new(),
            rec_cols: Vec::new(),
            um_types: Vec::new(),
            um_cols: Vec::new(),
            merge_b: 0,
            job: None,
        }
    }

    pub(super) fn release(self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        let Self {
            runs,
            unmatched,
            chunk_hits,
            job,
            stage: _,
            seg: _,
            r0_segs: _,
            part_segs: _,
            src: _,
            next_page: _,
            base_next: _,
            pass: _,
            pchunk: _,
            pout: _,
            rec: _,
            uchunk: _,
            big: _,
            rec_types: _,
            rec_cols: _,
            um_types: _,
            um_cols: _,
            merge_b: _,
        } = self;
        for r in runs.into_iter().flatten() {
            r.release(mem, spill)?;
        }
        for u in unmatched {
            u.release(mem, spill)?;
        }
        if let Some(j) = job {
            j.release(mem, spill)?;
        }
        mem.release_vec(chunk_hits)
    }
}

/// The error of a grant too small for a piece of the build side.
fn too_small() -> SagaxError {
    SagaxError::Execution(
        "the memory a join may use is too small for its build side; raise the memory limit"
            .to_owned(),
    )
}

impl JoinTable {
    /// Join every probe row kept by [`JoinTable::probe_spilled`] with the build side and emit the
    /// output in chunks of at most `out_cap` rows, in the order the reference gives: probe order, then
    /// build order within a key. Call it after the last probe chunk has been given, with the same
    /// `out` kept until each [`Probed::More`] chunk is taken, until it returns [`Probed::Done`].
    /// One work unit is charged per row examined or copied; a spent budget returns `More` with the
    /// position saved (the chunk may be empty). `on` is the join's ON filter, as for `probe`.
    /// For Right and Full the unmatched build rows come from [`JoinTable::drain_spilled`] after.
    #[allow(clippy::too_many_arguments)] // the filter, the output, the ledger, the spill store and the budget are one call
    pub(crate) fn finish_probe(
        &mut self,
        simd: &SimdTable,
        mut on: Option<&mut dyn OnFilter>,
        out: &mut DataChunk,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
        budget_left: &mut usize,
    ) -> Result<Probed> {
        let Some(mut sp) = self.sp.take() else {
            return Err(SagaxError::Execution(
                "a join table that did not spill is probed with probe".to_owned(),
            ));
        };
        // A pass that loads or seals a segment holds the table outside `Sealed` between calls.
        if self.phase != Phase::Sealed && sp.fin.stage == Stage::Start {
            self.sp = Some(sp);
            return Err(SagaxError::Execution(
                "a join is finished only after its build side ends".to_owned(),
            ));
        }
        let r = self.finish_in(&mut sp, simd, &mut on, out, mem, spill, budget_left);
        self.sp = Some(sp);
        r
    }

    #[allow(clippy::too_many_arguments)] // see `finish_probe`
    fn finish_in(
        &mut self,
        sp: &mut Spill,
        simd: &SimdTable,
        on: &mut Option<&mut dyn OnFilter>,
        out: &mut DataChunk,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
        budget_left: &mut usize,
    ) -> Result<Probed> {
        out.reset_for_schema(&[], DEFAULT_CHUNK_CAP);
        out.row_count = 0;
        out.selection.reset_flat(0);
        if let Some(j) = sp.fin.job.as_mut() {
            j.close_old(mem, spill)?;
        }
        if sp.fin.stage == Stage::Emit && sp.fin.job.as_ref().is_some_and(|j| j.eof) {
            if let Some(j) = sp.fin.job.take() {
                j.release(mem, spill)?;
            }
            sp.fin.stage = Stage::Done;
            return Ok(Probed::Done);
        }
        loop {
            if *budget_left == 0 {
                return Ok(Probed::More);
            }
            match sp.fin.stage {
                Stage::Start => self.fin_start(sp, mem, spill)?,
                Stage::NextSeg => self.fin_next_seg(sp)?,
                Stage::Load => self.fin_load(sp, mem, spill, budget_left)?,
                Stage::Seal => {
                    if self.seal(mem, budget_left)? {
                        self.fin_seal_done(sp);
                    }
                }
                Stage::Scan => self.fin_scan(
                    sp,
                    simd,
                    on.as_mut().map(|o| &mut **o as &mut dyn OnFilter),
                    mem,
                    spill,
                    budget_left,
                )?,
                Stage::Unmatched => self.fin_unmatched(sp, mem, spill, budget_left)?,
                Stage::Unload => self.fin_unload(sp, mem, spill)?,
                Stage::Compact => self.fin_compact(sp, mem, spill, budget_left)?,
                Stage::Emit => return self.fin_emit(sp, out, mem, spill, budget_left),
                Stage::Done => return Ok(Probed::Done),
            }
        }
    }

    /// Size the scratch of the end of the join.
    fn fin_start(
        &mut self,
        sp: &mut Spill,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        let Spill { sz, fin, probe, .. } = sp;
        let marks = self.marks_matched();
        if probe.is_none() && !marks {
            fin.stage = Stage::Done;
            return Ok(());
        }
        fin.part_segs = vec![0; sz.p];
        fin.big = large_cols((0..self.width).filter_map(|i| self.store.col_type(i)));
        if let Some(ps) = probe.as_mut() {
            for part in &mut ps.parts {
                part.close_all(mem, spill)?;
            }
            let types = &ps.types;
            self.ensure_schema(ps.nleft, |i| types.get(i).ok_or_else(corrupt))?;
            fin.rec_types = self.out_schema.clone();
            fin.rec_types.push(DataType::Int64);
            fin.rec_cols = (0..fin.rec_types.len()).collect();
            fin.pchunk = DataChunk::with_schema(&ps.types, DEFAULT_CHUNK_CAP);
            fin.rec = DataChunk::with_schema(&fin.rec_types, DEFAULT_CHUNK_CAP);
            mem.reserve_vec(&mut fin.chunk_hits, DEFAULT_CHUNK_CAP / 64)?;
            if !fin.chunk_hits.resize_within(DEFAULT_CHUNK_CAP / 64, 0) {
                return Err(corrupt());
            }
            fin.runs = (0..sz.p).map(|_| Vec::new()).collect();
        }
        if marks {
            fin.um_types = (0..self.width)
                .map(|i| self.store.col_type(i).cloned().ok_or_else(corrupt))
                .collect::<Result<Vec<_>>>()?;
            fin.um_types.push(DataType::Int64);
            fin.um_cols = (0..fin.um_types.len()).collect();
            fin.uchunk = DataChunk::with_schema(&fin.um_types, DEFAULT_CHUNK_CAP);
            for _ in 0..=sz.p {
                fin.unmatched.push(PartStore::new(&fin.um_types, sz.rows)?);
            }
        }
        fin.stage = Stage::NextSeg;
        Ok(())
    }

    /// Plan the next segment: the pages of the next source that fit beside the reserve with their
    /// directory, or move on to the merges when every source is done.
    fn fin_next_seg(&mut self, sp: &mut Spill) -> Result<()> {
        let avail = self.budget.saturating_sub(sp.sz.reserve);
        let p = sp.sz.p;
        loop {
            let fin = &mut sp.fin;
            if fin.src > p {
                fin.stage = Stage::Compact;
                return Ok(());
            }
            let meta = if fin.src == 0 {
                &sp.r0
            } else {
                &sp.parts.get(fin.src - 1).ok_or_else(corrupt)?.meta
            };
            if fin.next_page >= meta.pages() {
                fin.src += 1;
                fin.next_page = 0;
                fin.base_next = 0;
                continue;
            }
            let lo = fin.next_page;
            let (mut hi, mut rows, mut bytes) = (lo, 0u64, 0usize);
            while hi < meta.pages() {
                let r = u64::from(meta.rows_at(hi)?);
                let b = meta.bytes_at(hi)? as usize;
                if hi > lo && bytes + b + dir_bytes(rows + r) > avail {
                    break;
                }
                bytes += b;
                rows += r;
                hi += 1;
            }
            if bytes + dir_bytes(rows) > avail {
                return Err(too_small());
            }
            fin.seg = Seg {
                src: fin.src,
                lo,
                hi,
                rows,
                dir_rows: 0,
                load_next: lo,
                swapped: false,
                um_page: lo,
                um_ord: fin.base_next,
            };
            fin.next_page = hi;
            fin.base_next += rows;
            if fin.src == 0 {
                fin.r0_segs += 1;
            } else if let Some(n) = fin.part_segs.get_mut(fin.src - 1) {
                *n += 1;
            }
            fin.stage = Stage::Load;
            return Ok(());
        }
    }

    /// Merge the runs of each probe partition, `fan` at a time in rank order, until one is left;
    /// then start the final emit.
    fn fin_compact(
        &mut self,
        sp: &mut Spill,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
        budget_left: &mut usize,
    ) -> Result<()> {
        let Spill { sz, fin, .. } = sp;
        if fin.job.is_none() {
            while fin.merge_b < sz.p && fin.runs.get(fin.merge_b).is_none_or(|r| r.len() <= 1) {
                fin.merge_b += 1;
            }
            if fin.merge_b >= sz.p {
                return self.start_emit(sp, mem);
            }
            let b = fin.merge_b;
            let runs = fin.runs.get_mut(b).ok_or_else(corrupt)?;
            let k = sz.fan.min(runs.len());
            let key = fin.rec_types.len() - 1;
            let rds = runs
                .drain(..k)
                .map(|r| Rd::new(r, key, Role::Run))
                .collect();
            fin.job = Some(Job {
                rds,
                out: Some(PartStore::new(&fin.rec_types, sp.sz.rows)?),
                b,
                eof: false,
            });
        }
        let Some(job) = fin.job.as_mut() else {
            return Err(corrupt());
        };
        // The previous call's rows are appended, so the pages they came from can go.
        job.close_old(mem, spill)?;
        let w = fin.rec_types.len();
        let rec = &mut fin.rec;
        rec.reset_for_schema(&fin.rec_types, DEFAULT_CHUNK_CAP);
        let mut n = 0;
        let end = loop {
            if n == DEFAULT_CHUNK_CAP || *budget_left == 0 {
                break false;
            }
            match pick(&mut job.rds, mem, spill)? {
                Pick::End => break true,
                Pick::Flush => break false,
                Pick::Row(i) => {
                    let rd = job.rds.get_mut(i).ok_or_else(corrupt)?;
                    let addr = rd.addr();
                    rd.ps.load_row(addr, mem, spill)?;
                    for c in 0..w {
                        let col = rec.columns.get_mut(c).ok_or_else(corrupt)?;
                        push_stored(col, &rd.ps.store, addr, c, &mut rec.arena)?;
                    }
                    rd.slot += 1;
                    n += 1;
                    *budget_left = budget_left.saturating_sub(1);
                }
            }
        };
        rec.row_count = n;
        rec.selection.reset_flat(n);
        if n > 0 {
            let out = job.out.as_mut().ok_or_else(corrupt)?;
            // SAFETY: every view of `rec` points into a page of a reader, which stays in memory
            // until the next call closes it; the strings are the ones the stores validated.
            unsafe { out.append_all(rec, &fin.rec_cols, self.addrs.as_mut_slice(), mem, spill) }?;
        }
        if end {
            let Some(Job {
                rds,
                out,
                b,
                eof: _,
            }) = fin.job.take()
            else {
                return Err(corrupt());
            };
            for rd in rds {
                rd.ps.release(mem, spill)?;
            }
            let mut o = out.ok_or_else(corrupt)?;
            o.close_all(mem, spill)?;
            fin.runs.get_mut(b).ok_or_else(corrupt)?.insert(0, o);
        }
        Ok(())
    }

    /// Open the readers of the final emit: each partition's run, then each probe stream (a run
    /// before a stream, so a probe row's passing rows come before its own decision).
    fn start_emit(&mut self, sp: &mut Spill, mem: &mut RunMemory) -> Result<()> {
        let Spill { sz, fin, probe, .. } = sp;
        let runs_kind = matches!(
            self.kind,
            JoinKind::Inner | JoinKind::Right | JoinKind::Left | JoinKind::Full
        );
        let mut rds = Vec::new();
        if runs_kind {
            let key = fin.rec_types.len().saturating_sub(1);
            for b in 0..sz.p {
                if let Some(run) = fin.runs.get_mut(b).and_then(Vec::pop) {
                    rds.push(Rd::new(run, key, Role::Run));
                }
            }
        }
        if let Some(ps) = probe.as_mut()
            && !ps.bits.is_empty()
        {
            let key = ps.pcols.len();
            for (b, part) in std::mem::take(&mut ps.parts).into_iter().enumerate() {
                if let Some(bits) = ps.bits.get_mut(b) {
                    bits.begin(mem, false)?;
                }
                rds.push(Rd::new(part, key, Role::Probe(b)));
            }
        }
        fin.job = Some(Job {
            rds,
            out: None,
            b: 0,
            eof: false,
        });
        fin.stage = Stage::Emit;
        Ok(())
    }

    /// Take rows from the readers in key order into `out`: a run's row whole, a probe row as its
    /// decision says.
    fn fin_emit(
        &mut self,
        sp: &mut Spill,
        out: &mut DataChunk,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
        budget_left: &mut usize,
    ) -> Result<Probed> {
        let Spill { sz, fin, probe, .. } = sp;
        let semi_anti = matches!(self.kind, JoinKind::Semi | JoinKind::Anti);
        let width = if semi_anti {
            self.out_left
        } else {
            self.out_schema.len()
        };
        out.reset_for_schema(
            self.out_schema.get(..width).ok_or_else(corrupt)?,
            DEFAULT_CHUNK_CAP,
        );
        let Some(job) = fin.job.as_mut() else {
            return Err(corrupt());
        };
        let nleft = self.out_left;
        let mut n = 0;
        let done = loop {
            if n == self.out_cap || *budget_left == 0 {
                break false;
            }
            match pick(&mut job.rds, mem, spill)? {
                Pick::End => break true,
                Pick::Flush => break false,
                Pick::Row(i) => {
                    let rd = job.rds.get_mut(i).ok_or_else(corrupt)?;
                    let addr = rd.addr();
                    rd.ps.load_row(addr, mem, spill)?;
                    let store = &rd.ps.store;
                    match rd.role {
                        Role::Run => {
                            for c in 0..width {
                                let col = out.columns.get_mut(c).ok_or_else(corrupt)?;
                                push_stored(col, store, addr, c, &mut out.arena)?;
                            }
                            n += 1;
                        }
                        Role::Probe(b) => {
                            let hit = match probe.as_mut().and_then(|ps| ps.bits.get_mut(b)) {
                                Some(bits) if b < sz.p => bits.step(false, spill)?,
                                _ => false,
                            };
                            let emit = match self.kind {
                                JoinKind::Left | JoinKind::Full | JoinKind::Anti => !hit,
                                JoinKind::Semi => hit,
                                _ => false,
                            };
                            if emit {
                                for c in 0..nleft {
                                    let col = out.columns.get_mut(c).ok_or_else(corrupt)?;
                                    push_stored(col, store, addr, c, &mut out.arena)?;
                                }
                                if !semi_anti {
                                    push_nulls(out.columns.get_mut(nleft..).ok_or_else(corrupt)?);
                                }
                                n += 1;
                            }
                        }
                    }
                    rd.slot += 1;
                    *budget_left = budget_left.saturating_sub(1);
                }
            }
        };
        out.row_count = n;
        out.selection.reset_flat(n);
        if done {
            if n > 0 {
                // Keep reader pages and out-of-line large buffers live while the caller consumes
                // `out`; the following call releases `job` and returns `(Probed::Done, 0)`.
                if let Some(job) = fin.job.as_mut() {
                    job.eof = true;
                }
                return Ok(Probed::More);
            }
            if let Some(j) = fin.job.take() {
                j.release(mem, spill)?;
            }
            fin.stage = Stage::Done;
            return Ok(Probed::Done);
        }
        Ok(Probed::More)
    }

    /// Emit the build rows no pair passed (Right and Full), in build order, as
    /// `left_types.len()` null columns and then the build columns, in chunks of at most `out_cap` rows.
    /// Call it after [`JoinTable::finish_probe`] returned [`Probed::Done`]; when the final batch
    /// is non-empty, [`Probed::More`] is returned so the reader's pages stay live while the caller
    /// consumes `out`, and the next call releases them and returns [`Probed::Done`] with zero rows.
    /// A kind that keeps no unmatched build rows drains nothing. One work unit is charged per row.
    pub(crate) fn drain_spilled(
        &mut self,
        left_types: &[DataType],
        out: &mut DataChunk,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
        budget_left: &mut usize,
    ) -> Result<Probed> {
        let Some(mut sp) = self.sp.take() else {
            return Err(SagaxError::Execution(
                "a join table that did not spill is drained with drain".to_owned(),
            ));
        };
        let r = self.drain_in(&mut sp, left_types, out, mem, spill, budget_left);
        self.sp = Some(sp);
        r
    }

    fn drain_in(
        &mut self,
        sp: &mut Spill,
        left_types: &[DataType],
        out: &mut DataChunk,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
        budget_left: &mut usize,
    ) -> Result<Probed> {
        let fin = &mut sp.fin;
        if fin.stage != Stage::Done && !(fin.stage == Stage::Start && !self.marks_matched()) {
            return Err(SagaxError::Execution(
                "a join is drained only after its probe side is finished".to_owned(),
            ));
        }
        self.ensure_schema(left_types.len(), |i| left_types.get(i).ok_or_else(corrupt))?;
        out.reset_for_schema(&self.out_schema, DEFAULT_CHUNK_CAP);
        let nleft = left_types.len();
        if fin.job.as_ref().is_some_and(|j| j.eof) {
            if let Some(j) = fin.job.take() {
                j.release(mem, spill)?;
            }
            out.row_count = 0;
            out.selection.reset_flat(0);
            fin.stage = Stage::Done;
            return Ok(Probed::Done);
        }
        if let Some(j) = fin.job.as_mut() {
            j.close_old(mem, spill)?;
        } else if self.marks_matched() && !fin.unmatched.is_empty() {
            for u in &mut fin.unmatched {
                u.close_all(mem, spill)?;
            }
            let rds = std::mem::take(&mut fin.unmatched)
                .into_iter()
                .map(|u| Rd::new(u, self.width, Role::Run))
                .collect();
            fin.job = Some(Job {
                rds,
                out: None,
                b: 0,
                eof: false,
            });
        }
        let Some(job) = fin.job.as_mut() else {
            out.row_count = 0;
            out.selection.reset_flat(0);
            return Ok(Probed::Done);
        };
        let mut n = 0;
        let done = loop {
            if n == self.out_cap || *budget_left == 0 {
                break false;
            }
            match pick(&mut job.rds, mem, spill)? {
                Pick::End => break true,
                Pick::Flush => break false,
                Pick::Row(i) => {
                    let rd = job.rds.get_mut(i).ok_or_else(corrupt)?;
                    let addr = rd.addr();
                    rd.ps.load_row(addr, mem, spill)?;
                    for c in 0..self.width {
                        let col = out.columns.get_mut(nleft + c).ok_or_else(corrupt)?;
                        push_stored(col, &rd.ps.store, addr, c, &mut out.arena)?;
                    }
                    rd.slot += 1;
                    n += 1;
                    *budget_left = budget_left.saturating_sub(1);
                }
            }
        };
        for col in out.columns.iter_mut().take(nleft) {
            col.pad_nulls_to(n);
        }
        out.row_count = n;
        out.selection.reset_flat(n);
        if done {
            if n > 0 {
                // Keep reader pages and out-of-line large buffers live while the caller consumes
                // `out`; the following call releases `job` and returns `(Probed::Done, 0)`.
                if let Some(job) = fin.job.as_mut() {
                    job.eof = true;
                }
                return Ok(Probed::More);
            }
            if let Some(j) = fin.job.take() {
                j.release(mem, spill)?;
            }
            fin.stage = Stage::Done;
            return Ok(Probed::Done);
        }
        Ok(Probed::More)
    }
}
