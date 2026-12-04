//! Probe of a sealed join table over a whole chunk: hash, resolve each selected row to its entry,
//! expand entries to pairs of (probe row, build row) in probe order and then build order, and build
//! the output chunk from a pair buffer of at most one chunk. A stop inside a row's run or at a
//! full buffer or a spent budget keeps a [`ProbeCursor`]; the host passes the same chunk again.

use sagax_core::{Result, SagaxError};
use sagax_data::kept::RowAddr;
use sagax_data::{ColumnVector, DEFAULT_CHUNK_CAP, DataChunk};
use sagax_simd::SimdTable;

use super::eq::{KeyCols, hash_chunk, probe_key_eq, stored_hash};
use super::{DUP_BIT, JoinTable, NO_MATCH, Phase, at, corrupt, tag_of, too_wide, unpack};

/// Where a probe stopped inside its chunk.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ProbeCursor {
    /// Selected position of the row being expanded.
    pos: usize,
    /// Rows of that row's run already emitted.
    run_pos: usize,
    /// Whether the chunk's rows are resolved to entries.
    resolved: bool,
    /// Selected rows of the chunk being probed.
    rows: usize,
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

impl JoinTable {
    /// Join the selected rows of `chunk`, whose key columns are `keys`, with the build rows. The
    /// output chunk `out` gets the columns `left_cols` of `chunk` (fixed values and 16-byte views,
    /// no value byte copied) followed by the build columns, for at most 1,024 pairs, each probe
    /// row's matches in build order; the output is reset first. One work unit is charged per
    /// selected row on the call that resolves it and one per pair emitted; the call stops when the
    /// budget is spent or the pair buffer is full and returns [`Probed::More`].
    ///
    /// While `More` is returned the caller passes the same chunk (unchanged) and the same
    /// `cursor`. Every long string or bytes view of `chunk` must point at live memory, and the
    /// build pages must stay in memory, until the output chunk is released.
    #[allow(clippy::too_many_arguments)] // the chunk, its keys and columns, the output, the cursor and the budget are one call
    pub(crate) fn probe(
        &mut self,
        simd: &SimdTable,
        chunk: &DataChunk,
        keys: &[usize],
        left_cols: &[usize],
        out: &mut DataChunk,
        cursor: &mut ProbeCursor,
        budget_left: &mut usize,
    ) -> Result<Probed> {
        if self.phase != Phase::Sealed {
            return Err(SagaxError::Execution(
                "a join table is probed only after it is sealed".to_owned(),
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
        self.ensure_out_schema(chunk, left_cols)?;
        let more = self.expand(chunk, cursor, budget_left)?;
        self.emit(chunk, left_cols, out)?;
        if more {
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

    /// Fill the pair buffers from the cursor: probe rows in order, each one's build rows in build
    /// order. Returns whether rows remain (the buffer is full or the budget spent).
    fn expand(
        &mut self,
        chunk: &DataChunk,
        cursor: &mut ProbeCursor,
        budget_left: &mut usize,
    ) -> Result<bool> {
        self.pair_pos.clear();
        self.pair_addr.clear();
        let n = cursor.rows;
        let (mut p, mut k) = (cursor.pos, cursor.run_pos);
        let mut more = false;
        'rows: while p < n {
            let e = at(&self.matched, p)?;
            if e == NO_MATCH {
                p += 1;
                k = 0;
                continue;
            }
            let phys = chunk.selection.get(p);
            let (off, count) = if e & DUP_BIT == 0 {
                (0, 1)
            } else {
                let off = (e & !DUP_BIT) as usize;
                (off, at(&self.dir.dups, off)? as usize)
            };
            while k < count {
                if self.pair_pos.len() == DEFAULT_CHUNK_CAP || *budget_left == 0 {
                    more = true;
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
                k += 1;
            }
            p += 1;
            k = 0;
        }
        cursor.pos = p;
        cursor.run_pos = k;
        Ok(more)
    }

    /// The output schema: the probe's `left_cols`, then the build columns. Rebuilt only when it
    /// changes.
    fn ensure_out_schema(&mut self, chunk: &DataChunk, left_cols: &[usize]) -> Result<()> {
        let same = self.out_schema.len() == left_cols.len() + self.width
            && left_cols.iter().zip(&self.out_schema).all(|(&c, t)| {
                chunk
                    .columns
                    .get(c)
                    .is_some_and(|col| col.data_type == *t)
            });
        if same {
            return Ok(());
        }
        self.out_schema.clear();
        for &c in left_cols {
            let col = chunk.columns.get(c).ok_or_else(|| {
                SagaxError::Execution("an output column is not a column of the chunk".to_owned())
            })?;
            self.out_schema.push(col.data_type.clone());
        }
        for i in 0..self.width {
            let ty = self.store.col_type(i).ok_or_else(corrupt)?;
            self.out_schema.push(ty.clone());
        }
        Ok(())
    }

    /// Build `out` from the pair buffers: left columns by position from the probe chunk, right
    /// columns gathered from the store, swapped in whole so no value is copied twice.
    fn emit(&mut self, chunk: &DataChunk, left_cols: &[usize], out: &mut DataChunk) -> Result<()> {
        let cnt = self.pair_pos.len();
        self.pair_sel.set_indices(self.pair_pos.as_slice());
        out.reset_for_schema(&self.out_schema, DEFAULT_CHUNK_CAP);
        for (dst, &c) in out.columns.iter_mut().zip(left_cols) {
            let src = chunk.columns.get(c).ok_or_else(corrupt)?;
            dst.append_selected(src, &self.pair_sel, None)?;
        }
        self.store
            .gather(self.pair_addr.as_slice(), &self.right_cols, &mut self.gather)?;
        for (dst, src) in out
            .columns
            .iter_mut()
            .skip(left_cols.len())
            .zip(self.gather.columns.iter_mut())
        {
            std::mem::swap(dst, src);
        }
        // Nested values gathered into the arena travel with their columns.
        std::mem::swap(&mut out.arena, &mut self.gather.arena);
        out.row_count = cnt;
        out.selection.reset_flat(cnt);
        Ok(())
    }
}
