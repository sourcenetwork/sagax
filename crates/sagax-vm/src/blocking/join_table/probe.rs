//! Probe of a sealed join table over a whole chunk: hash, resolve each selected row to its entry,
//! expand entries to candidate pairs of (probe row, build row) in probe order and then build order,
//! run the ON filter over the candidates, and build the output chunk by the join kind from a pair
//! buffer of at most one chunk. A stop inside a row's run or at a full buffer or a spent budget
//! keeps a [`ProbeCursor`]; the host passes the same chunk again.

use sagax_core::{Result, SagaxError};
use sagax_data::kept::RowAddr;
use sagax_data::{ColumnVector, DEFAULT_CHUNK_CAP, DataChunk};
use sagax_plan::JoinKind;
use sagax_simd::SimdTable;

use super::eq::{KeyCols, hash_chunk, probe_key_eq, stored_hash};
use super::{DUP_BIT, JoinTable, NO_MATCH, Phase, at, corrupt, tag_of, too_wide, unpack};

/// The ON filter of a join, evaluated over the candidate pairs of a call.
pub(crate) trait OnFilter {
    /// Whether evaluating the filter on a candidate can return an error. A filter that cannot lets
    /// Semi and Anti stop at a key's first passing pair; one that can has every candidate
    /// evaluated, as the reference does, so the same queries fail.
    fn can_fail(&self) -> bool;

    /// Evaluate the filter on every row of `candidates` (the probe's left columns followed by the
    /// build columns, a flat selection) and set `pass[i]` to whether row `i` is true; NULL and
    /// false do not pass. `pass` is as long as the chunk.
    fn eval(&mut self, candidates: &DataChunk, pass: &mut [bool]) -> Result<()>;
}

/// Where a probe stopped inside its chunk.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ProbeCursor {
    /// Selected position of the row being expanded.
    pos: usize,
    /// Candidates of that row already examined.
    run_pos: usize,
    /// Whether one of those candidates passed the ON filter.
    matched_any: bool,
    /// Whether the chunk's rows are resolved to entries.
    resolved: bool,
    /// Selected rows of the chunk being probed.
    rows: usize,
}

impl ProbeCursor {
    /// Whether the chunk's rows are resolved to entries, so the probe key columns are not read again.
    pub(crate) fn is_resolved(&self) -> bool {
        self.resolved
    }
}

/// What a probe call left for the caller.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Probed {
    /// The output chunk holds some rows (maybe none, when the budget ran out) and the chunk has
    /// more to emit: call again with the same chunk and cursor.
    More,
    /// The output chunk holds the last rows of the chunk.
    Done,
}

/// The candidates of an entry word: where its run starts in `dups` (unused for a single row) and
/// how many rows it has.
fn run_of(dups: &[u64], e: u64) -> Result<(usize, usize)> {
    if e & DUP_BIT == 0 {
        return Ok((0, 1));
    }
    let off = (e & !DUP_BIT) as usize;
    let count = dups.get(off).copied().ok_or_else(corrupt)?;
    Ok((off, count as usize))
}

impl JoinTable {
    /// Join the selected rows of `chunk`, whose key columns are `keys`, with the build rows. The
    /// output chunk `out` is reset and gets, for at most 1,024 rows, the columns `left_cols` of
    /// `chunk` (fixed values and 16-byte views, no value byte copied) followed by the build columns
    /// (nothing after the left columns for Semi and Anti), by the table's kind and the optional ON
    /// filter `on`, over the probe rows in order and each one's build rows in build order.
    ///
    /// One work unit is charged per selected row on the call that resolves it and one per
    /// candidate pair examined; the call stops when the budget is spent, the candidate buffer is
    /// full or the output chunk is full, and returns [`Probed::More`].
    ///
    /// While `More` is returned the caller passes the same chunk (unchanged) and the same
    /// `cursor`, once it has taken everything of `out`. Every long string or bytes view of `chunk`
    /// must point at live memory, and the build pages must stay in memory, until the output chunk
    /// is released. An error from the ON filter fails the call; the table is then not probed again.
    #[allow(clippy::too_many_arguments)] // the chunk, its keys and columns, the filter, the output, the cursor and the budget are one call
    pub(crate) fn probe(
        &mut self,
        simd: &SimdTable,
        chunk: &DataChunk,
        keys: &[usize],
        left_cols: &[usize],
        mut on: Option<&mut dyn OnFilter>,
        out: &mut DataChunk,
        cursor: &mut ProbeCursor,
        budget_left: &mut usize,
    ) -> Result<Probed> {
        if self.phase != Phase::Sealed {
            return Err(SagaxError::Execution(
                "a join table is probed only after it is sealed".to_owned(),
            ));
        }
        if self.sp.is_some() {
            return Err(SagaxError::Execution(
                "a join table that spilled is probed with probe_spilled".to_owned(),
            ));
        }
        if keys.len() != self.keys.len() {
            return Err(SagaxError::Execution(
                "the probe has a different number of keys than the build".to_owned(),
            ));
        }
        let n = chunk.selection.len();
        if cursor.resolved {
            if cursor.rows != n {
                return Err(SagaxError::Execution(
                    "the probe chunk changed before its rows were all joined".to_owned(),
                ));
            }
        } else {
            self.resolve(simd, chunk, keys, budget_left)?;
            *cursor = ProbeCursor {
                resolved: true,
                rows: n,
                ..ProbeCursor::default()
            };
        }
        self.ensure_schema(left_cols.len(), |i| {
            left_cols
                .get(i)
                .and_then(|&c| chunk.columns.get(c))
                .map(|col| &col.data_type)
                .ok_or_else(|| {
                    SagaxError::Execution(
                        "an output column is not a column of the chunk".to_owned(),
                    )
                })
        })?;

        let has_on = on.is_some();
        let semi_anti = matches!(self.eff_kind(), JoinKind::Semi | JoinKind::Anti);
        // Semi and Anti with no ON filter are decided by whether the key has a row: no candidates.
        let by_entry = semi_anti && !has_on;
        // Either leaves a key's rows at its first passing pair only when no candidate can fail.
        let shortcut = semi_anti && on.as_ref().is_some_and(|f| !f.can_fail());

        let end = self.expand(chunk, cursor, by_entry, budget_left)?;
        let cands = self.pair_pos.len();
        let right = self.emits_right();
        if right || (has_on && cands > 0) {
            self.build_candidates(chunk, left_cols)?;
        }
        if let Some(f) = on.as_mut()
            && cands > 0
        {
            if !self.pass.resize_within(cands, false) {
                return Err(corrupt());
            }
            f.eval(&self.cand, self.pass.as_mut_slice())?;
        }
        let identity = self.plan(chunk, cursor, end, by_entry, has_on, shortcut)?;
        self.emit(chunk, left_cols, out, identity)?;

        if end.0 < cursor.rows {
            Ok(Probed::More)
        } else {
            *cursor = ProbeCursor::default();
            Ok(Probed::Done)
        }
    }

    /// Hash the chunk and find each selected row's entry: `matched[pos]` is the entry word of the
    /// key's row or run, or [`NO_MATCH`]. A row with a NULL key column has none.
    fn resolve(
        &mut self,
        simd: &SimdTable,
        chunk: &DataChunk,
        keys: &[usize],
        budget_left: &mut usize,
    ) -> Result<()> {
        let n = chunk.selection.len();
        if chunk.row_count > DEFAULT_CHUNK_CAP || n > DEFAULT_CHUNK_CAP {
            return Err(too_wide());
        }
        let hlen = if chunk.selection.is_flat() {
            n
        } else {
            chunk.row_count
        };
        if !self.hash.resize_within(hlen, 0) {
            return Err(corrupt());
        }
        hash_chunk(simd, chunk, keys, self.hash.as_mut_slice())?;
        let cols = KeyCols::new(chunk, keys)?;
        self.matched.clear();
        for p in 0..n {
            let r = usize::from(chunk.selection.get(p));
            let m = if cols.as_slice().iter().any(|c| !c.validity.is_valid(r)) {
                NO_MATCH
            } else {
                self.find(at(&self.hash, r)?, cols.as_slice(), r)?
            };
            self.matched.push(m).map_err(|_| corrupt())?;
            if !self.pass_mode && self.sp.is_none() {
                if m == NO_MATCH {
                    self.probe_misses += 1;
                } else {
                    self.probe_hits += 1;
                }
            }
        }
        *budget_left = budget_left.saturating_sub(n);
        Ok(())
    }

    /// The entry word of the key of probe row `row`, or [`NO_MATCH`]: walk from the hash's slot
    /// while the tag is set; a tag match is a candidate, checked by stored hash and then key.
    fn find(&self, h: u64, cols: &[&ColumnVector], row: usize) -> Result<u64> {
        let tag = tag_of(h);
        let mask = self.dir.mask as usize;
        let mut s = (h as usize) & mask;
        for _ in 0..=mask {
            let t = at(&self.dir.tags, s)?;
            if t == 0 {
                return Ok(NO_MATCH);
            }
            if t == tag {
                let e = at(&self.dir.entries, s)?;
                let first = self.first_row(e)?;
                if stored_hash(&self.store, self.width, first)? == h
                    && probe_key_eq(&self.store, &self.keys, first, cols, row)?
                {
                    return Ok(e);
                }
            }
            s = (s + 1) & mask;
        }
        Err(corrupt())
    }

    /// The first build row of an entry: its only row, or the first of its run.
    fn first_row(&self, e: u64) -> Result<RowAddr> {
        if e & DUP_BIT == 0 {
            Ok(unpack(e))
        } else {
            Ok(unpack(at(&self.dir.dups, (e & !DUP_BIT) as usize + 1)?))
        }
    }

    /// Fill the candidate buffers from the cursor: probe rows in order, each one's build rows in
    /// build order, one work unit per candidate. Stops when the buffer is full, the budget is
    /// spent, or the rows the call may emit are all promised. Returns where it stopped as
    /// (position, candidates of that row examined): rows before it are complete, the row at it is
    /// not; `(rows, 0)` means the chunk is done.
    ///
    /// A candidate can become an output row, and a row with none can become a padded row or a
    /// Semi or Anti row, so each is counted against the chunk's capacity as it is taken: no call
    /// emits more than 1,024 rows.
    fn expand(
        &mut self,
        chunk: &DataChunk,
        cursor: &ProbeCursor,
        by_entry: bool,
        budget_left: &mut usize,
    ) -> Result<(usize, usize)> {
        self.pair_pos.clear();
        self.pair_addr.clear();
        let n = cursor.rows;
        let kind = self.eff_kind();
        let per_candidate = !matches!(kind, JoinKind::Semi | JoinKind::Anti);
        let (mut p, mut k) = (cursor.pos, cursor.run_pos);
        let mut outs = 0usize;
        'rows: while p < n {
            let e = at(&self.matched, p)?;
            let (off, count) = if e == NO_MATCH || by_entry {
                (0, 0)
            } else {
                run_of(self.dir.dups.as_slice(), e)?
            };
            let reserve = match kind {
                JoinKind::Semi | JoinKind::Anti => 1,
                JoinKind::Left | JoinKind::Full => usize::from(count == 0),
                JoinKind::Inner | JoinKind::Right => 0,
            };
            if outs + reserve > DEFAULT_CHUNK_CAP {
                break 'rows;
            }
            outs += reserve;
            let phys = chunk.selection.get(p);
            while k < count {
                if self.pair_pos.len() == DEFAULT_CHUNK_CAP
                    || *budget_left == 0
                    || (per_candidate && outs == DEFAULT_CHUNK_CAP)
                {
                    break 'rows;
                }
                let addr = if e & DUP_BIT == 0 {
                    unpack(e)
                } else {
                    unpack(at(&self.dir.dups, off + 1 + k)?)
                };
                self.pair_pos.push(phys).map_err(|_| corrupt())?;
                self.pair_addr.push(addr).map_err(|_| corrupt())?;
                *budget_left = budget_left.saturating_sub(1);
                outs += usize::from(per_candidate);
                k += 1;
            }
            p += 1;
            k = 0;
        }
        Ok((p, k))
    }

    /// Build the candidate chunk: the probe's `left_cols` by position, the build columns gathered
    /// for the candidates, swapped in whole so no value is copied twice.
    fn build_candidates(&mut self, chunk: &DataChunk, left_cols: &[usize]) -> Result<()> {
        let cnt = self.pair_pos.len();
        self.pair_sel.set_indices(self.pair_pos.as_slice());
        self.cand
            .reset_for_schema(&self.out_schema, DEFAULT_CHUNK_CAP);
        for (dst, &c) in self.cand.columns.iter_mut().zip(left_cols) {
            let src = chunk.columns.get(c).ok_or_else(corrupt)?;
            dst.append_selected(src, &self.pair_sel, None)?;
        }
        // SAFETY: the probe runs on a sealed table in memory (a spilled one goes through
        // `probe_spilled`), so its store neither spills nor appends while the candidate and
        // output chunks are read; the caller runs the output through the stages after the join
        // before it calls the table again, and the table outlives them until the pipeline ends.
        unsafe {
            self.store.gather(
                self.pair_addr.as_slice(),
                &self.right_cols,
                &mut self.gather,
            )?;
        }
        for (dst, src) in self
            .cand
            .columns
            .iter_mut()
            .skip(left_cols.len())
            .zip(self.gather.columns.iter_mut())
        {
            std::mem::swap(dst, src);
        }
        // Nested values gathered into the arena travel with their columns.
        std::mem::swap(&mut self.cand.arena, &mut self.gather.arena);
        self.cand.row_count = cnt;
        self.cand.selection.reset_flat(cnt);
        Ok(())
    }

    /// Decide each probe row of the call in order and list the output rows in `out_pos` and
    /// `out_cand`, setting matched bits for the passing pairs of Right and Full. The rows before
    /// `end` are complete; the row at `end` keeps its state in `cursor`. Returns whether the
    /// output rows are exactly the candidates in order (every candidate passed, no padded row), so
    /// the candidate chunk is the output chunk.
    fn plan(
        &mut self,
        chunk: &DataChunk,
        cursor: &mut ProbeCursor,
        end: (usize, usize),
        by_entry: bool,
        has_on: bool,
        shortcut: bool,
    ) -> Result<bool> {
        self.out_pos.clear();
        self.out_cand.clear();
        self.hits.clear();
        let kind = self.eff_kind();
        let n = cursor.rows;
        // The null row of the candidate chunk, one past its last candidate.
        let null_row = self.pair_pos.len() as u16;
        let marks = self.marks_matched();
        let (mut p, mut k) = (cursor.pos, cursor.run_pos);
        let mut any = cursor.matched_any;
        let mut ci = 0usize;
        let mut identity = self.emits_right();
        while p < n {
            let e = at(&self.matched, p)?;
            let count = if e == NO_MATCH || by_entry {
                0
            } else {
                run_of(self.dir.dups.as_slice(), e)?.1
            };
            let last = p == end.0;
            let kend = if last { end.1 } else { count };
            let phys = chunk.selection.get(p);
            let mut decided = false;
            let mut c = k;
            while c < kend {
                let this = ci;
                ci += 1;
                c += 1;
                if has_on && !at(&self.pass, this)? {
                    identity = false;
                    continue;
                }
                any = true;
                match kind {
                    JoinKind::Semi | JoinKind::Anti => {
                        if shortcut {
                            // The row is decided; its other candidates in this call are skipped.
                            ci += kend - c;
                            decided = true;
                            break;
                        }
                    }
                    _ => {
                        self.out_pos.push(phys).map_err(|_| corrupt())?;
                        self.out_cand.push(this as u16).map_err(|_| corrupt())?;
                        if marks {
                            let addr = at(&self.pair_addr, this)?;
                            self.set_matched(addr)?;
                        }
                    }
                }
            }
            if last && !decided {
                *cursor = ProbeCursor {
                    pos: p,
                    run_pos: kend,
                    matched_any: any,
                    ..*cursor
                };
                break;
            }
            let present = if by_entry { e != NO_MATCH } else { any };
            if self.pass_mode && present {
                // A segment pass of a spilled join: the final merge decides the row from the bits.
                self.hits.push(p as u16).map_err(|_| corrupt())?;
            }
            let row = match kind {
                _ if self.pass_mode => None,
                JoinKind::Left | JoinKind::Full if !present => {
                    identity = false;
                    Some(null_row)
                }
                JoinKind::Semi if present => Some(0),
                JoinKind::Anti if !present => Some(0),
                _ => None,
            };
            if let Some(cand) = row {
                self.out_pos.push(phys).map_err(|_| corrupt())?;
                self.out_cand.push(cand).map_err(|_| corrupt())?;
            }
            p += 1;
            k = 0;
            any = false;
            if last {
                // Decided inside the call's last row: the next call starts after it.
                *cursor = ProbeCursor {
                    pos: p,
                    run_pos: 0,
                    matched_any: false,
                    ..*cursor
                };
                break;
            }
        }
        Ok(identity)
    }

    /// Build `out` from the output rows: the candidate chunk itself when it is the output,
    /// else the left columns by position from the probe chunk and the right columns selected
    /// from the candidate chunk, a padded row taking its null row.
    fn emit(
        &mut self,
        chunk: &DataChunk,
        left_cols: &[usize],
        out: &mut DataChunk,
        identity: bool,
    ) -> Result<()> {
        let cnt = self.out_pos.len();
        if identity {
            std::mem::swap(out, &mut self.cand);
            return Ok(());
        }
        let right = self.emits_right();
        let width = if right {
            self.out_schema.len()
        } else {
            self.out_left
        };
        out.reset_for_schema(
            self.out_schema.get(..width).ok_or_else(corrupt)?,
            DEFAULT_CHUNK_CAP,
        );
        self.pair_sel.set_indices(self.out_pos.as_slice());
        for (dst, &c) in out.columns.iter_mut().zip(left_cols) {
            let src = chunk.columns.get(c).ok_or_else(corrupt)?;
            dst.append_selected(src, &self.pair_sel, None)?;
        }
        if right {
            for col in self.cand.columns.iter_mut().skip(self.out_left) {
                col.push_null();
            }
            self.pair_sel.set_indices(self.out_cand.as_slice());
            for (dst, src) in out
                .columns
                .iter_mut()
                .skip(self.out_left)
                .zip(self.cand.columns.iter().skip(self.out_left))
            {
                dst.append_selected(src, &self.pair_sel, None)?;
            }
            std::mem::swap(&mut out.arena, &mut self.cand.arena);
        }
        out.row_count = cnt;
        out.selection.reset_flat(cnt);
        Ok(())
    }

    /// The schema of the candidate chunk: `left` probe columns, whose types `ty` gives, then the
    /// build columns. Rebuilt only when it changes.
    pub(super) fn ensure_schema<'a>(
        &mut self,
        left: usize,
        ty: impl Fn(usize) -> Result<&'a sagax_core::DataType>,
    ) -> Result<()> {
        let same = self.out_schema.len() == left + self.width
            && self.out_left == left
            && self
                .out_schema
                .iter()
                .take(left)
                .enumerate()
                .all(|(i, t)| ty(i).is_ok_and(|u| u == t));
        if same {
            return Ok(());
        }
        self.out_schema.clear();
        for i in 0..left {
            self.out_schema.push(ty(i)?.clone());
        }
        for i in 0..self.width {
            let t = self.store.col_type(i).ok_or_else(corrupt)?;
            self.out_schema.push(t.clone());
        }
        self.out_left = left;
        Ok(())
    }
}
