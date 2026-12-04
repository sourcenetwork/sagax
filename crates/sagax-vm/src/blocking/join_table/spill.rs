//! The spill of a join table: when the build side does not fit its grant, the pages built so far
//! (R0) are written as they are, later build rows go to the pages of their partition (a power of
//! two of them, chosen by hash bits the directory does not use) with their arrival number, and
//! the probe rows go to probe partitions the same way. Nothing is moved or copied again after its
//! one copy into a page: a page is written once when it fills and read back as it is.
//!
//! This file holds what a spilled table keeps ([`Spill`], [`PartStore`], [`Meta`]), the build side
//! (first spill, routing a chunk to its partition, end of build) and the probe side that only
//! keeps rows ([`JoinTable::probe_spilled`]). The passes over the kept rows are in `passes.rs` and
//! `finish.rs`.

use sagax_core::{DataType, Result, SagaxError, SpillStore};
use sagax_data::kept::{
    AppendSrc, ChargedVec, KeptConfig, KeptStore, PAGE_MAX, PAGE_MIN, RowAddr, RunMemory,
    page_size_for,
};
use sagax_data::{ColumnData, ColumnVector, DEFAULT_CHUNK_CAP, DataChunk, SelectionVector};
use sagax_plan::JoinKind;
use sagax_simd::SimdTable;

use super::bits::BitStream;
use super::eq::{KeyCols, hash_chunk};
use super::finish::Finish;
use super::{JoinTable, Phase, corrupt, too_wide};

/// Bytes of the table's fixed scratch vectors (hash, selection, addresses, pairs): about 64 a row.
const SCRATCH_BYTES: usize = DEFAULT_CHUNK_CAP * 64;
/// Bytes of the blocks of one matched-bit stream.
const BITS_BYTES: usize = 2048;

/// How a spilled join is cut, from its budget.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sizes {
    /// Partitions: the largest power of two, at most 256 and at least 2, whose merge readers (a
    /// run and a probe stream each, two pages each) take at most a quarter of the budget.
    pub(super) p: usize,
    /// Rows a page of a partition, run or unmatched stream holds: a small budget gets small pages.
    pub(super) rows: usize,
    /// What the passes and the final merge keep beside a segment: the readers' pages, the
    /// fixed scratch, the bit streams and a margin for vectors that grow in steps.
    pub(super) reserve: usize,
    /// Runs one merge reads at once: a page each, a quarter of the budget's pages, at least 2.
    pub(super) fan: usize,
}

/// The cut of a spilled join for a budget in bytes and the bytes a row takes in a stream page: a
/// stream page holds a few thousand rows at most, so a small budget still has many pages.
pub(super) fn sizes(budget: usize, row_bytes: usize) -> Sizes {
    let rows = (budget / 4096).clamp(64, DEFAULT_CHUNK_CAP);
    let unit = (budget / 64)
        .clamp(PAGE_MIN, PAGE_MAX)
        .max(page_size_for(rows * row_bytes));
    let mut p = 2;
    while p < 256 && (8usize * p + 4).saturating_mul(unit).saturating_mul(4) <= budget {
        p *= 2;
    }
    Sizes {
        p,
        rows,
        reserve: (4 * p + 4) * unit + SCRATCH_BYTES + p * BITS_BYTES + budget / 32,
        fan: (budget / unit / 4).max(2),
    }
}

/// Bytes the directory of a segment of `rows` rows takes with its seal scratch: a tag, an entry
/// and a count per slot (load at most 1/2), a slot, a run share and a matched bit per row.
pub(super) fn dir_bytes(rows: u64) -> usize {
    let rows = usize::try_from(rows).unwrap_or(usize::MAX / 64);
    let cap = rows
        .saturating_mul(2)
        .max(8)
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX / 64);
    cap.saturating_mul(13)
        .saturating_add(rows.saturating_mul(17))
}

/// Append to a charged vector, growing it in doubling steps through the ledger.
pub(super) fn push_vec<T>(v: &mut ChargedVec<T>, mem: &mut RunMemory, x: T) -> Result<()> {
    let x = match v.push(x) {
        Ok(()) => return Ok(()),
        Err(x) => x,
    };
    let grow = v.len().max(8);
    mem.reserve_vec(v, grow)?;
    v.push(x).map_err(|_| corrupt())
}

/// The positions among `types` whose values may be stored out of line, so a read of a row loads
/// them first.
pub(super) fn large_cols<'a>(types: impl Iterator<Item = &'a DataType>) -> Vec<usize> {
    types
        .enumerate()
        .filter(|(_, t)| {
            matches!(
                t,
                DataType::String
                    | DataType::Bytes
                    | DataType::Json
                    | DataType::List(_)
                    | DataType::Tuple(_)
            )
        })
        .map(|(i, _)| i)
        .collect()
}

/// What the spilled pages of a store hold, by page number.
#[derive(Default)]
pub(super) struct Meta {
    rows: ChargedVec<u32>,
    bytes: ChargedVec<u32>,
}

impl Meta {
    /// Pages recorded.
    pub(super) fn pages(&self) -> usize {
        self.rows.len()
    }

    /// Rows of page `p`.
    pub(super) fn rows_at(&self, p: usize) -> Result<u32> {
        self.rows.as_slice().get(p).copied().ok_or_else(corrupt)
    }

    /// Bytes page `p` takes in memory when it is read back.
    pub(super) fn bytes_at(&self, p: usize) -> Result<u32> {
        self.bytes.as_slice().get(p).copied().ok_or_else(corrupt)
    }

    /// Bytes of the pages recorded.
    pub(super) fn total_bytes(&self) -> u64 {
        self.bytes.as_slice().iter().map(|&b| u64::from(b)).sum()
    }

    fn push(&mut self, mem: &mut RunMemory, rows: u32, bytes: u32) -> Result<()> {
        push_vec(&mut self.rows, mem, rows)?;
        push_vec(&mut self.bytes, mem, bytes)
    }

    fn release(self, mem: &mut RunMemory) -> Result<()> {
        mem.release_vec(self.rows)?;
        mem.release_vec(self.bytes)
    }
}

/// Write page `page` of `store` to spill and record what it holds, so a segment can be planned
/// without reading it. Pages are recorded in page order.
pub(super) fn spill_record(
    store: &mut KeptStore,
    page: usize,
    meta: &mut Meta,
    mem: &mut RunMemory,
    spill: &dyn SpillStore,
) -> Result<()> {
    let rows = store.page_rows(page).ok_or_else(corrupt)?;
    let bytes = page_size_for(store.page_bytes(page)?.len());
    store.spill_page(page, mem, spill)?;
    meta.push(
        mem,
        u32::try_from(rows).map_err(|_| corrupt())?,
        u32::try_from(bytes).map_err(|_| corrupt())?,
    )
}

/// A store of one stream of a spilled join (a build or probe partition, a run, the null stream)
/// whose pages are written to spill as soon as they are full: at most its newest page is in memory
/// while rows are appended. The last column is the row's arrival number (or the probe arrival of a
/// run record).
pub(super) struct PartStore {
    pub(super) store: KeptStore,
    pub(super) meta: Meta,
    /// Pages below this are in the spill store and in `meta`.
    cleared: usize,
    /// Rows appended.
    pub(super) rows: u64,
    /// Columns whose values may be out of line (strings, bytes, nested): loaded before a row is read.
    loads: Vec<usize>,
}

impl PartStore {
    pub(super) fn new(schema: &[DataType], rows_per_page: usize) -> Result<Self> {
        let store = KeptStore::new(
            schema,
            KeptConfig {
                rows_per_page: rows_per_page.min(DEFAULT_CHUNK_CAP) as u16,
                // The table spills each page itself when the next one opens.
                budget: usize::MAX / 2,
                key_bound: 0,
            },
        )?;
        let loads = large_cols(schema.iter());
        Ok(Self {
            store,
            meta: Meta::default(),
            cleared: 0,
            rows: 0,
            loads,
        })
    }

    /// Append every selected row of `chunk`, taking the kept columns from `cols`, and write every
    /// page but the newest to spill. A store that is refused memory writes its pages out and goes on.
    ///
    /// # Safety
    /// As [`KeptStore::append_selected`]: every long view of the chunk's kept columns points at live
    /// memory and every valid String is UTF-8.
    pub(super) unsafe fn append_all(
        &mut self,
        chunk: &DataChunk,
        cols: &[usize],
        addrs: &mut [RowAddr],
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        let n = chunk.selection.len();
        let mut from = 0;
        while from < n {
            let src = AppendSrc {
                chunk,
                from,
                cols,
                keys: None,
            };
            // SAFETY: forwarded from this function's contract.
            let got = unsafe { self.store.append_selected(&src, mem, spill, addrs) }?;
            from += got;
            if from < n && self.clear_to(self.store.page_count(), mem, spill)? == 0 && got == 0 {
                return Err(SagaxError::Execution(
                    "the memory a join may use is too small to keep one page".to_owned(),
                ));
            }
        }
        self.rows += n as u64;
        self.clear_to(self.store.page_count().saturating_sub(1), mem, spill)?;
        Ok(())
    }

    /// Write the pages below `to` that are not yet in spill; returns how many.
    fn clear_to(
        &mut self,
        to: usize,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<usize> {
        let from = self.cleared;
        while self.cleared < to {
            spill_record(&mut self.store, self.cleared, &mut self.meta, mem, spill)?;
            self.cleared += 1;
        }
        Ok(self.cleared - from)
    }

    /// Write every page to spill: the end of appends.
    pub(super) fn close_all(&mut self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        self.clear_to(self.store.page_count(), mem, spill)?;
        Ok(())
    }

    /// Load the out of line values of row `addr` so it can be read.
    pub(super) fn load_row(
        &mut self,
        addr: RowAddr,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        for &c in &self.loads {
            self.store.load_large(addr, c, mem, spill)?;
        }
        Ok(())
    }

    /// Free the store and its records.
    pub(super) fn release(self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        let Self {
            store,
            meta,
            cleared: _,
            rows: _,
            loads: _,
        } = self;
        store.release(mem, spill)?;
        meta.release(mem)
    }
}

/// The probe rows of a spilled join, kept by partition.
pub(super) struct ProbeSide {
    /// The partitions, then the null stream (probe rows with a NULL key, kept only by kinds that
    /// emit a row for them).
    pub(super) parts: Vec<PartStore>,
    /// The chunk column each stored probe column comes from, and the keys they were made for.
    pub(super) src_left: Vec<usize>,
    pub(super) src_keys: Vec<usize>,
    pub(super) pcols: Vec<usize>,
    /// Stored column types: the probe columns, then the arrival.
    pub(super) types: Vec<DataType>,
    /// Stored position of each key column.
    pub(super) key_pos: Vec<usize>,
    /// The first `nleft` stored columns are the columns the join outputs from the probe side.
    pub(super) nleft: usize,
    pub(super) stage: DataChunk,
    pub(super) stage_cols: Vec<usize>,
    /// Probe rows seen: the next arrival number.
    pub(super) rows: u64,
    /// One bit stream per partition, for the kinds that decide a probe row from its matched bit.
    pub(super) bits: Vec<BitStream>,
}

/// What a spilled table keeps.
pub(super) struct Spill {
    pub(super) sz: Sizes,
    /// Build partitions: schema is the build columns, the hash and the arrival.
    pub(super) parts: Vec<PartStore>,
    /// The pages of the table's own store, written at the first spill.
    pub(super) r0: Meta,
    pub(super) stage_cols: Vec<usize>,
    pub(super) part_sel: ChargedVec<u16>,
    pub(super) part_cnt: ChargedVec<u32>,
    pub(super) probe: Option<ProbeSide>,
    pub(super) fin: Finish,
}

/// Sort the selected positions `from..sel.len()` into `part_sel` by bucket, keeping position order
/// within a bucket. Afterwards the rows of bucket `b` are `part_sel[start..part_cnt[b]]` with
/// `start` the previous bucket's end (0 for the first).
fn bucket_sort(
    part_sel: &mut ChargedVec<u16>,
    part_cnt: &mut ChargedVec<u32>,
    sel: &SelectionVector,
    from: usize,
    buckets: usize,
    bucket: impl Fn(usize) -> usize,
) -> Result<()> {
    let n = sel.len();
    if !part_cnt.resize_within(buckets + 1, 0) || !part_sel.resize_within(n - from, 0) {
        return Err(corrupt());
    }
    let cnt = part_cnt.as_mut_slice();
    cnt.fill(0);
    for p in from..n {
        let b = bucket(usize::from(sel.get(p)));
        *cnt.get_mut(b + 1).ok_or_else(corrupt)? += 1;
    }
    for b in 0..buckets {
        let prev = *cnt.get(b).ok_or_else(corrupt)?;
        *cnt.get_mut(b + 1).ok_or_else(corrupt)? += prev;
    }
    let dst = part_sel.as_mut_slice();
    for p in from..n {
        let phys = sel.get(p);
        let b = bucket(usize::from(phys));
        let at = cnt.get_mut(b).ok_or_else(corrupt)?;
        *dst.get_mut(*at as usize).ok_or_else(corrupt)? = phys;
        *at += 1;
    }
    Ok(())
}

/// The range of bucket `b` in `part_sel` after [`bucket_sort`].
fn bucket_range(part_cnt: &ChargedVec<u32>, b: usize) -> Result<(usize, usize)> {
    let end = part_cnt.as_slice().get(b).copied().ok_or_else(corrupt)? as usize;
    let start = if b == 0 {
        0
    } else {
        part_cnt
            .as_slice()
            .get(b - 1)
            .copied()
            .ok_or_else(corrupt)? as usize
    };
    Ok((start, end))
}

/// Make `col` an Int64 column of `len` rows holding `vals` at their rows, 0 elsewhere.
fn set_i64(
    col: &mut ColumnVector,
    len: usize,
    vals: impl Iterator<Item = (usize, i64)>,
) -> Result<()> {
    col.clear();
    let ColumnVector { data, validity, .. } = col;
    let ColumnData::Int64(v) = data else {
        return Err(corrupt());
    };
    let v = v.owned_mut();
    v.resize(len, 0);
    for (i, x) in vals {
        *v.get_mut(i).ok_or_else(corrupt)? = x;
    }
    validity.resize(len, true);
    Ok(())
}

/// Exchange the columns `idx` of `a` with the first columns of `b`.
fn swap_cols(a: &mut DataChunk, b: &mut DataChunk, idx: &[usize]) -> Result<()> {
    for (i, &c) in idx.iter().enumerate() {
        let x = a.columns.get_mut(c).ok_or_else(corrupt)?;
        let y = b.columns.get_mut(i).ok_or_else(corrupt)?;
        std::mem::swap(x, y);
    }
    Ok(())
}

impl JoinTable {
    /// Whether the build side has spilled: the rest of the join goes through `finish_build`,
    /// `probe_spilled`, `finish_probe` and `drain_spilled`.
    pub(crate) fn is_spilled(&self) -> bool {
        self.sp.is_some()
    }

    /// How a spilled join was cut, once its passes have run: the partitions, the segments of R0 and
    /// the most segments of one build partition. `None` for a table that did not spill.
    #[cfg(test)]
    pub(crate) fn spill_shape(&self) -> Option<(usize, u32, u32)> {
        let sp = self.sp.as_ref()?;
        let most = sp.fin.part_segs.iter().copied().max().unwrap_or(0);
        Some((sp.sz.p, sp.fin.r0_segs, most))
    }

    /// Append the staged rows: to the store while it takes them, and once it is at its budget the
    /// pages built so far are written as they are (the first spill) and the rest of this chunk and
    /// every later chunk go to partitions.
    pub(super) fn append_staged(
        &mut self,
        want: usize,
        hlen: usize,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        let mut from = 0;
        if self.sp.is_none() {
            let src = AppendSrc {
                chunk: &self.stage,
                from: 0,
                cols: &self.stage_cols,
                keys: None,
            };
            // SAFETY: `ingest`'s contract: the chunk's long views are live and its String values
            // are UTF-8; the stage holds the chunk's own columns until they are swapped back.
            from = unsafe {
                self.store
                    .append_selected(&src, mem, spill, self.addrs.as_mut_slice())
            }?;
            if from >= want {
                return Ok(());
            }
            self.first_spill(mem, spill)?;
        }
        self.append_parted(from, want, hlen, mem, spill)
    }

    /// The first spill: the pages built so far are written as they are, and later build rows go
    /// to partitions.
    pub(super) fn first_spill(
        &mut self,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        // A stream page holds two more Int64 cells a row than a build page: the hash column's twin.
        let rpp = self.store.rows_per_page().max(1);
        let row_bytes = match self.store.page_bytes(0) {
            Ok(b) => (b.len() + 8 * rpp).div_ceil(rpp),
            Err(_) => 0,
        };
        let sz = sizes(self.budget, row_bytes);
        let mut schema: Vec<DataType> = Vec::with_capacity(self.width + 2);
        for i in 0..=self.width {
            schema.push(self.store.col_type(i).ok_or_else(corrupt)?.clone());
        }
        schema.push(DataType::Int64);
        let mut parts = Vec::with_capacity(sz.p);
        for _ in 0..sz.p {
            parts.push(PartStore::new(&schema, sz.rows)?);
        }
        let mut sp = Box::new(Spill {
            sz,
            parts,
            r0: Meta::default(),
            stage_cols: (0..schema.len()).collect(),
            part_sel: ChargedVec::default(),
            part_cnt: ChargedVec::default(),
            probe: None,
            fin: Finish::new(),
        });
        mem.reserve_vec(&mut sp.part_sel, DEFAULT_CHUNK_CAP)?;
        mem.reserve_vec(&mut sp.part_cnt, sz.p + 2)?;
        for page in 0..self.store.page_count() {
            spill_record(&mut self.store, page, &mut sp.r0, mem, spill)?;
        }
        self.sp = Some(sp);
        Ok(())
    }

    /// Append the staged rows `from..want` to the partitions of their hash, with their arrival
    /// number (the rows kept before this chunk, plus the row's position among its selected rows).
    pub(super) fn append_parted(
        &mut self,
        from: usize,
        want: usize,
        hlen: usize,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        let Some(mut sp) = self.sp.take() else {
            return Err(corrupt());
        };
        let r = self.append_parted_in(&mut sp, from, want, hlen, mem, spill);
        self.sp = Some(sp);
        r
    }

    fn append_parted_in(
        &mut self,
        sp: &mut Spill,
        from: usize,
        want: usize,
        hlen: usize,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        let p = sp.sz.p;
        let base = self.rows;
        {
            let sel = &self.stage.selection;
            let col = self
                .stage
                .columns
                .get_mut(self.width + 1)
                .ok_or_else(corrupt)?;
            let vals = (0..want).map(|i| (usize::from(sel.get(i)), (base + i as u64) as i64));
            set_i64(col, hlen, vals)?;
        }
        let hash = self.hash.as_slice();
        bucket_sort(
            &mut sp.part_sel,
            &mut sp.part_cnt,
            &self.stage.selection,
            from,
            p,
            |phys| (hash.get(phys).copied().unwrap_or(0) >> 40) as usize & (p - 1),
        )?;
        std::mem::swap(&mut self.stage.selection, &mut self.spare_sel);
        let mut res = Ok(());
        for b in 0..p {
            let (a, z) = bucket_range(&sp.part_cnt, b)?;
            if a == z {
                continue;
            }
            let Some(rows) = sp.part_sel.as_slice().get(a..z) else {
                res = Err(corrupt());
                break;
            };
            self.stage.selection.set_indices(rows);
            let Some(part) = sp.parts.get_mut(b) else {
                res = Err(corrupt());
                break;
            };
            // SAFETY: `ingest`'s contract: the chunk's long views are live and its String values
            // are UTF-8; the stage holds the chunk's own columns until they are swapped back.
            res = unsafe {
                part.append_all(
                    &self.stage,
                    &sp.stage_cols,
                    self.addrs.as_mut_slice(),
                    mem,
                    spill,
                )
            };
            if res.is_err() {
                break;
            }
        }
        std::mem::swap(&mut self.stage.selection, &mut self.spare_sel);
        res
    }

    /// End of the build side of a spilled table: every partition page is written to spill.
    pub(crate) fn finish_build(
        &mut self,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        if self.phase != Phase::Build {
            return Err(SagaxError::Execution(
                "the build side of a join ends once".to_owned(),
            ));
        }
        let Some(sp) = self.sp.as_mut() else {
            return Err(SagaxError::Execution(
                "a join table that did not spill is sealed with seal".to_owned(),
            ));
        };
        for part in &mut sp.parts {
            part.close_all(mem, spill)?;
        }
        self.phase = Phase::Sealed;
        Ok(())
    }

    /// Keep the selected rows of a probe chunk of a spilled join: each goes to the probe partition
    /// of its key hash (a NULL key to the null stream, or nowhere for a kind that emits nothing for
    /// it) with its arrival number. Nothing is output; the output comes from `finish_probe` once
    /// every probe chunk has been given. `left_cols` are the probe columns the join outputs, in
    /// output order; the chunk's columns and selection are unchanged on return. Every long view of
    /// the chunk must point at live memory and every valid String must be UTF-8.
    pub(crate) fn probe_spilled(
        &mut self,
        simd: &SimdTable,
        chunk: &mut DataChunk,
        keys: &[usize],
        left_cols: &[usize],
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        if self.phase != Phase::Sealed {
            return Err(SagaxError::Execution(
                "a join table is probed only after its build side ends".to_owned(),
            ));
        }
        if keys.len() != self.keys.len() {
            return Err(SagaxError::Execution(
                "the probe has a different number of keys than the build".to_owned(),
            ));
        }
        let Some(mut sp) = self.sp.take() else {
            return Err(SagaxError::Execution(
                "a join table that did not spill is probed with probe".to_owned(),
            ));
        };
        let r = self.probe_spilled_in(&mut sp, simd, chunk, keys, left_cols, mem, spill);
        self.sp = Some(sp);
        r
    }

    #[allow(clippy::too_many_arguments)] // the table's parts, the chunk and its columns, memory and spill are one call
    fn probe_spilled_in(
        &mut self,
        sp: &mut Spill,
        simd: &SimdTable,
        chunk: &mut DataChunk,
        keys: &[usize],
        left_cols: &[usize],
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        let n = chunk.selection.len();
        if n == 0 {
            return Ok(());
        }
        if chunk.row_count > DEFAULT_CHUNK_CAP || n > DEFAULT_CHUNK_CAP {
            return Err(too_wide());
        }
        let p = sp.sz.p;
        if sp.probe.is_none() {
            sp.probe = Some(ProbeSide::new(
                chunk, keys, left_cols, self.kind, p, sp.sz.rows,
            )?);
        }
        let Some(ps) = sp.probe.as_mut() else {
            return Err(corrupt());
        };
        if ps.src_keys != keys || ps.src_left != left_cols {
            return Err(SagaxError::Execution(
                "the probe columns changed while the join was being probed".to_owned(),
            ));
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
        let keeps_null = matches!(self.kind, JoinKind::Left | JoinKind::Full | JoinKind::Anti);
        {
            let cols = KeyCols::new(chunk, keys)?;
            let hash = self.hash.as_slice();
            bucket_sort(
                &mut sp.part_sel,
                &mut sp.part_cnt,
                &chunk.selection,
                0,
                p + 1,
                |phys| {
                    if cols.as_slice().iter().any(|c| !c.validity.is_valid(phys)) {
                        p
                    } else {
                        (hash.get(phys).copied().unwrap_or(0) >> 40) as usize & (p - 1)
                    }
                },
            )?;
        }
        let base = ps.rows;
        {
            let sel = &chunk.selection;
            let acol = ps
                .stage
                .columns
                .get_mut(ps.pcols.len())
                .ok_or_else(corrupt)?;
            set_i64(
                acol,
                hlen,
                (0..n).map(|i| (usize::from(sel.get(i)), (base + i as u64) as i64)),
            )?;
        }
        swap_cols(chunk, &mut ps.stage, &ps.pcols)?;
        ps.stage.row_count = chunk.row_count;
        let mut res = Ok(());
        for b in 0..=p {
            if b == p && !keeps_null {
                continue;
            }
            let (a, z) = bucket_range(&sp.part_cnt, b)?;
            if a == z {
                continue;
            }
            let Some(rows) = sp.part_sel.as_slice().get(a..z) else {
                res = Err(corrupt());
                break;
            };
            ps.stage.selection.set_indices(rows);
            let Some(part) = ps.parts.get_mut(b) else {
                res = Err(corrupt());
                break;
            };
            // SAFETY: this function's contract: the chunk's long views are live and its String
            // values are UTF-8; the stage holds the chunk's own columns until swapped back below.
            res = unsafe {
                part.append_all(
                    &ps.stage,
                    &ps.stage_cols,
                    self.addrs.as_mut_slice(),
                    mem,
                    spill,
                )
            };
            if res.is_err() {
                break;
            }
        }
        // The columns go back to the chunk, which is unchanged for the caller.
        swap_cols(chunk, &mut ps.stage, &ps.pcols)?;
        res?;
        ps.rows += n as u64;
        Ok(())
    }

    /// Free the spill state: partitions, probe streams, runs and bit streams.
    pub(super) fn release_spill(
        sp: Spill,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        let Spill {
            sz: _,
            parts,
            r0,
            stage_cols: _,
            part_sel,
            part_cnt,
            probe,
            fin,
        } = sp;
        for part in parts {
            part.release(mem, spill)?;
        }
        r0.release(mem)?;
        mem.release_vec(part_sel)?;
        mem.release_vec(part_cnt)?;
        if let Some(ps) = probe {
            ps.release(mem, spill)?;
        }
        fin.release(mem, spill)
    }
}

impl ProbeSide {
    fn new(
        chunk: &DataChunk,
        keys: &[usize],
        left_cols: &[usize],
        kind: JoinKind,
        p: usize,
        rows: usize,
    ) -> Result<Self> {
        let mut pcols = left_cols.to_vec();
        let mut key_pos = Vec::with_capacity(keys.len());
        for &k in keys {
            let found = pcols.iter().position(|&c| c == k);
            let at = match found {
                Some(i) => i,
                None => {
                    pcols.push(k);
                    pcols.len() - 1
                }
            };
            key_pos.push(at);
        }
        let mut types = Vec::with_capacity(pcols.len() + 2);
        for &c in &pcols {
            types.push(
                chunk
                    .columns
                    .get(c)
                    .ok_or_else(|| {
                        SagaxError::Execution(
                            "a probe column is not a column of the chunk".to_owned(),
                        )
                    })?
                    .data_type
                    .clone(),
            );
        }
        types.push(DataType::Int64);
        let mut parts = Vec::with_capacity(p + 1);
        for _ in 0..=p {
            parts.push(PartStore::new(&types, rows)?);
        }
        let decides = matches!(
            kind,
            JoinKind::Left | JoinKind::Full | JoinKind::Semi | JoinKind::Anti
        );
        let bits = if decides {
            (0..p).map(|_| BitStream::default()).collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            parts,
            src_left: left_cols.to_vec(),
            src_keys: keys.to_vec(),
            nleft: left_cols.len(),
            stage: DataChunk::with_schema(&types, DEFAULT_CHUNK_CAP),
            stage_cols: (0..types.len()).collect(),
            pcols,
            types,
            key_pos,
            rows: 0,
            bits,
        })
    }

    fn release(self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        let Self {
            parts,
            bits,
            src_left: _,
            src_keys: _,
            pcols: _,
            types: _,
            key_pos: _,
            nleft: _,
            stage: _,
            stage_cols: _,
            rows: _,
        } = self;
        for part in parts {
            part.release(mem, spill)?;
        }
        for b in bits {
            b.release(mem, spill)?;
        }
        Ok(())
    }
}

impl JoinTable {
    /// Bytes of pages the join wrote to the spill store: the table's own pages and the build and
    /// probe partitions. Merge runs and matched-bit streams are not counted, so a join that
    /// merges reports less than it wrote. Zero for a join that never spilled.
    pub(crate) fn spilled_bytes(&self) -> u64 {
        let Some(sp) = self.sp.as_deref() else {
            return 0;
        };
        let parts = |v: &[PartStore]| v.iter().map(|p| p.meta.total_bytes()).sum::<u64>();
        sp.r0.total_bytes() + parts(&sp.parts) + sp.probe.as_ref().map_or(0, |p| parts(&p.parts))
    }
}
