//! The join table: build rows kept once in a [`KeptStore`], a directory of one-byte tags and entries
//! built over them in one budgeted seal, and a probe that works a whole chunk at a time.
//!
//! Build: the rows of every build chunk are appended to the store with their key hash as one more
//! fixed column, one copy per kept row. A row with a NULL key column is dropped unless the table
//! was made to keep it (a join that must emit unmatched build rows); it is never in the directory.
//! Nothing is written into a store page after its append.
//!
//! Seal, once, after the build input ends: the directory is sized from the exact row count (load at
//! most 1/2). It holds a tag per slot (0 marks an empty slot) and an entry per slot: the address of
//! the key's only row, or a marked index into `dups` where the key's run is its row count followed
//! by its row addresses in build order. Seal walks the rows three times in build order (find each
//! row's slot, lay out the runs of repeated keys, write the runs), counts one work unit per row per
//! pass and yields with its position saved, so a call does at most its budget plus one chunk of work.
//!
//! Probe: the chunk is hashed with `hash_key_columns`, each row walks the directory by tag, then
//! stored hash, then key equality (the reference's `total_cmp` over every key column). Candidate
//! pairs of (probe row, build row) fill a buffer of at most one chunk; the candidate chunk takes its
//! left columns by position from the probe chunk and its right columns by [`KeptStore::gather`], so
//! no value byte is copied. An ON filter runs over that chunk; the kind then decides what each probe
//! row emits (Inner and Right the passing pairs, Left and Full also a padded row when none passed,
//! Semi and Anti the probe row alone). A probe row with more candidates than the buffer holds, or a
//! spent budget, saves a [`ProbeCursor`] and the host passes the same chunk again.
//!
//! Right and Full keep every build row, NULL keys included, and set one matched bit per build row
//! when a pair passes; after the probe input ends [`JoinTable::drain`] emits the rows with no bit,
//! in build order, with an all-null left side.
//!
//! The output chunk of a call holds views into the probe chunk (left side) and into store pages
//! (right side) and copies no value byte. The store never releases a page while the table is
//! alive, so a host that cannot take the whole output chunk keeps it with its emit position and
//! passes the same probe chunk again; the next probe call is made only after it is emitted.
//!
//! Invariants: build and probe hash through the one function; the directory is read only after seal
//! ends; every byte the table holds beyond the store is charged through [`RunMemory`] and released by
//! [`JoinTable::release`]; output order is probe order, then build order within a key, then the
//! unmatched build rows in build order.

mod bits;
mod drain;
mod eq;
mod finish;
mod passes;
mod probe;
mod rows;
mod seal;
mod spill;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_kinds;
#[cfg(test)]
mod tests_spill;

use sagax_core::{DataType, Result, SagaxError, SpillStore};
use sagax_data::kept::{ChargedVec, KeptConfig, KeptStore, RowAddr, RunMemory};
use sagax_data::{ColumnData, DEFAULT_CHUNK_CAP, DataChunk, SelectionVector};
use sagax_plan::JoinKind;
use sagax_simd::SimdTable;

pub(crate) use drain::DrainCursor;
pub(crate) use probe::{OnFilter, ProbeCursor, Probed};

use eq::{hash_chunk, stored_key_is_null};
use seal::SealState;
use spill::Spill;

/// Most key columns a join may have. The probe holds its key columns in an array of this size so
/// no chunk allocates; a plan with more is refused when the table is made.
// vertexia: 16 key columns; a pooled slice of column references lifts it if a plan needs more.
pub(crate) const MAX_KEYS: usize = 16;

/// Marks an entry whose key has several rows: the rest of the entry indexes `dups`. Page numbers
/// stay below 2^47, so the top bit of a packed address is free.
pub(super) const DUP_BIT: u64 = 1 << 63;
/// A probe row with no match in the resolved list.
pub(super) const NO_MATCH: u64 = u64::MAX;
/// A row that is not in the directory (NULL key).
pub(super) const NO_SLOT: u32 = u32::MAX;
/// Directory slots are indexed by `u32`, so a directory holds at most 2^31 slots.
pub(super) const MAX_SLOTS: usize = 1 << 31;

const _: () = assert!(DEFAULT_CHUNK_CAP <= u16::MAX as usize);

/// Matched bits per store page: one per slot of a page of [`DEFAULT_CHUNK_CAP`] rows.
const PAGE_BITS: usize = DEFAULT_CHUNK_CAP;
/// Words of matched bits per store page.
pub(super) const WORDS_PER_PAGE: usize = PAGE_BITS / 64;
const _: () = assert!(DEFAULT_CHUNK_CAP.is_multiple_of(64));

/// How a join table is bounded and what it keeps.
#[derive(Clone, Copy, Debug)]
pub(crate) struct JoinConfig {
    /// Bytes of build pages the store may hold in memory.
    pub budget: usize,
    /// The join kind. Right and Full keep build rows with a NULL key column (they can only come
    /// out unmatched); they are in the store, never in the directory.
    pub kind: JoinKind,
}

pub(super) fn corrupt() -> SagaxError {
    SagaxError::Execution("the join table is inconsistent".to_owned())
}

fn too_wide() -> SagaxError {
    SagaxError::Execution("a chunk holds at most 1,024 rows".to_owned())
}

/// Element `i` of a charged vector.
pub(super) fn at<T: Copy>(v: &ChargedVec<T>, i: usize) -> Result<T> {
    v.as_slice().get(i).copied().ok_or_else(corrupt)
}

/// Set element `i` of a charged vector.
pub(super) fn put<T>(v: &mut ChargedVec<T>, i: usize, x: T) -> Result<()> {
    *v.as_mut_slice().get_mut(i).ok_or_else(corrupt)? = x;
    Ok(())
}

/// The one-byte tag of a hash: its top byte, never 0 (0 marks an empty slot).
#[inline]
pub(super) fn tag_of(h: u64) -> u8 {
    ((h >> 56) as u8).max(1)
}

/// The word index and mask of the matched bit of a build row of the segment that starts at page
/// `lo` (0 for a table that never spilled).
#[inline]
pub(super) fn bit_of(a: RowAddr, lo: usize) -> (usize, u64) {
    let b = a.page().saturating_sub(lo) * PAGE_BITS + a.slot();
    (b / 64, 1 << (b % 64))
}

/// A row address as a directory entry word.
#[inline]
pub(super) fn pack(a: RowAddr) -> u64 {
    ((a.page() as u64) << 16) | a.slot() as u64
}

/// The row address of an entry word without [`DUP_BIT`].
#[inline]
pub(super) fn unpack(e: u64) -> RowAddr {
    RowAddr::new((e >> 16) as usize, (e & 0xffff) as u16)
}

/// Where a table is in its life.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Build,
    Sealing,
    Sealed,
}

/// The directory: a tag and an entry per slot, and the runs of repeated keys.
#[derive(Default)]
struct Dir {
    tags: ChargedVec<u8>,
    entries: ChargedVec<u64>,
    dups: ChargedVec<u64>,
    mask: u64,
}

/// A join table. See the module documentation.
pub(crate) struct JoinTable {
    store: KeptStore,
    /// Build columns kept; the store has one more, the key hash, at index `width`.
    width: usize,
    /// Key columns among the build columns.
    keys: Vec<usize>,
    kind: JoinKind,
    /// Bytes of build pages the store may hold in memory (the config's budget).
    budget: usize,
    keep_null_keys: bool,
    /// Rows an output chunk holds at most: [`DEFAULT_CHUNK_CAP`] unless the run's chunk cap is
    /// lower (see [`JoinTable::set_out_cap`]).
    out_cap: usize,
    phase: Phase,
    /// Rows appended, and the ones of them with no NULL key column.
    rows: u64,
    dir_rows: u64,
    /// Words `dups` needs: per repeated key, its count and its row addresses.
    dup_words: usize,
    dir: Dir,
    st: SealState,
    /// Row slot of each build row in build order (seal scratch), and the rows per slot.
    slot_of: ChargedVec<u32>,
    counts: ChargedVec<u32>,
    /// Build input swapped in for the append: the build columns, then the hash column.
    stage: DataChunk,
    stage_cols: Vec<usize>,
    /// Rows gathered from the store for the right side of a chunk.
    gather: DataChunk,
    right_cols: Vec<usize>,
    /// The probe's left columns followed by the build columns: the schema of the candidate chunk
    /// the ON filter reads, and of the output chunk unless the kind is Semi or Anti.
    out_schema: Vec<DataType>,
    /// Columns of `out_schema` that are the probe's.
    out_left: usize,
    /// The candidate pairs of a call as a chunk (left columns, then gathered right columns).
    cand: DataChunk,
    hash: ChargedVec<u64>,
    sel: ChargedVec<u16>,
    addrs: ChargedVec<RowAddr>,
    /// The entry word of each selected probe row of the chunk being probed.
    matched: ChargedVec<u64>,
    /// One bit per build row (Right and Full): the row passed a pair. Sized at seal, from the pages.
    matched_bits: ChargedVec<u64>,
    /// Candidate pairs of a call: the probe row's physical index and the build row.
    pair_pos: ChargedVec<u16>,
    pair_addr: ChargedVec<RowAddr>,
    /// Whether each candidate passed the ON filter.
    pass: ChargedVec<bool>,
    /// The output rows of a call: the probe row's physical index, and the candidate whose right
    /// side the row takes (the null row, one past the last candidate, for a padded row).
    out_pos: ChargedVec<u16>,
    out_cand: ChargedVec<u16>,
    pair_sel: SelectionVector,
    /// The first and one past the last store page the directory covers: every page for a table
    /// that never spilled, a run of pages for a segment of a spilled one.
    seg_lo: usize,
    seg_hi: usize,
    /// Rows of the segment the directory covers (a spilled table only).
    seg_rows: u64,
    /// Whether a probe is a segment pass of a spilled join: it emits only passing pairs and lists
    /// the probe rows that had one in `hits`, and leaves padding and Semi and Anti to the final merge.
    pass_mode: bool,
    /// Selected positions of the probe rows of the last call that had a passing pair (pass mode).
    hits: ChargedVec<u16>,
    /// A selection parked while the stage's own is used.
    spare_sel: SelectionVector,
    /// Probe rows with and without a build entry for their key, over the in-memory probes. A
    /// spilled join does not count: its rows are matched by segment passes, not once.
    probe_hits: u64,
    probe_misses: u64,
    /// The spill of the build side and the passes over it; `None` until the build side spills.
    sp: Option<Box<Spill>>,
}

impl JoinTable {
    /// A table for build rows of `right_schema`, joined on the columns `keys` of that schema. The
    /// build chunks, the key columns of the probe chunks and the kinds of the keys are the
    /// caller's; a key pair of two types other than Int64 and Float64 never matches, as in the
    /// reference.
    pub(crate) fn new(
        right_schema: &[DataType],
        keys: &[usize],
        cfg: JoinConfig,
        mem: &mut RunMemory,
    ) -> Result<Self> {
        if keys.is_empty() || keys.len() > MAX_KEYS {
            return Err(SagaxError::Execution(
                "a join has between 1 and 16 key columns".to_owned(),
            ));
        }
        if keys.iter().any(|&k| k >= right_schema.len()) {
            return Err(SagaxError::Execution(
                "a join key is not a column of the build side".to_owned(),
            ));
        }
        let width = right_schema.len();
        let mut schema = right_schema.to_vec();
        schema.push(DataType::Int64);
        // The stage also has the arrival column that rows kept after a spill carry.
        let mut stage_schema = schema.clone();
        stage_schema.push(DataType::Int64);
        let store = KeptStore::new(
            &schema,
            KeptConfig {
                rows_per_page: DEFAULT_CHUNK_CAP as u16,
                budget: cfg.budget,
                key_bound: 0,
            },
        )?;
        let mut t = Self {
            store,
            width,
            keys: keys.to_vec(),
            kind: cfg.kind,
            budget: cfg.budget,
            keep_null_keys: matches!(cfg.kind, JoinKind::Right | JoinKind::Full),
            out_cap: DEFAULT_CHUNK_CAP,
            phase: Phase::Build,
            rows: 0,
            dir_rows: 0,
            dup_words: 0,
            dir: Dir::default(),
            st: SealState::default(),
            slot_of: ChargedVec::default(),
            counts: ChargedVec::default(),
            stage: DataChunk::with_schema(&stage_schema, DEFAULT_CHUNK_CAP),
            stage_cols: (0..=width).collect(),
            gather: DataChunk::with_schema(right_schema, DEFAULT_CHUNK_CAP),
            right_cols: (0..width).collect(),
            out_schema: Vec::new(),
            out_left: 0,
            cand: DataChunk::empty(),
            hash: ChargedVec::default(),
            sel: ChargedVec::default(),
            addrs: ChargedVec::default(),
            matched: ChargedVec::default(),
            matched_bits: ChargedVec::default(),
            pair_pos: ChargedVec::default(),
            pair_addr: ChargedVec::default(),
            pass: ChargedVec::default(),
            out_pos: ChargedVec::default(),
            out_cand: ChargedVec::default(),
            pair_sel: SelectionVector::default(),
            seg_lo: 0,
            seg_hi: usize::MAX,
            seg_rows: 0,
            pass_mode: false,
            hits: ChargedVec::default(),
            spare_sel: SelectionVector::default(),
            probe_hits: 0,
            probe_misses: 0,
            sp: None,
        };
        // The scratch is charged once here and sized to one chunk, so no chunk charges the ledger.
        // A refusal drops `t` with part of it charged; the run's end writes that off.
        mem.reserve_vec(&mut t.hash, DEFAULT_CHUNK_CAP)?;
        mem.reserve_vec(&mut t.sel, DEFAULT_CHUNK_CAP)?;
        mem.reserve_vec(&mut t.addrs, DEFAULT_CHUNK_CAP)?;
        mem.reserve_vec(&mut t.matched, DEFAULT_CHUNK_CAP)?;
        mem.reserve_vec(&mut t.pair_pos, DEFAULT_CHUNK_CAP)?;
        mem.reserve_vec(&mut t.pair_addr, DEFAULT_CHUNK_CAP)?;
        mem.reserve_vec(&mut t.pass, DEFAULT_CHUNK_CAP)?;
        mem.reserve_vec(&mut t.out_pos, DEFAULT_CHUNK_CAP)?;
        mem.reserve_vec(&mut t.out_cand, DEFAULT_CHUNK_CAP)?;
        mem.reserve_vec(&mut t.hits, DEFAULT_CHUNK_CAP)?;
        if !t.addrs.resize_within(DEFAULT_CHUNK_CAP, RowAddr::new(0, 0)) {
            return Err(corrupt());
        }
        Ok(t)
    }

    /// Bound the rows of every output chunk (probe, spilled passes and drain) to `cap`, at most
    /// [`DEFAULT_CHUNK_CAP`] and at least 1: the driver passes its chunk cap, so a join emits
    /// chunks no wider than the chunks its source reads.
    pub(crate) fn set_out_cap(&mut self, cap: usize) {
        self.out_cap = cap.clamp(1, DEFAULT_CHUNK_CAP);
    }

    /// Rows kept in the store, rows with a NULL key included when the table keeps them.
    #[cfg(test)]
    pub(crate) fn rows(&self) -> u64 {
        self.rows
    }

    /// The probe rows with and without a build entry for their key since the last call, which
    /// resets the counts. Rows of a spilled join are not counted.
    pub(crate) fn take_probe_counts(&mut self) -> (u64, u64) {
        (
            core::mem::take(&mut self.probe_hits),
            core::mem::take(&mut self.probe_misses),
        )
    }

    /// Append the selected rows of a build chunk. The chunk holds exactly the build columns of the
    /// schema the table was made with; its columns and selection are swapped into the table for
    /// the call and back before it returns, so nothing is copied but the rows' values into pages.
    /// Every long string or bytes view of the chunk must point at live memory, and every valid
    /// String value must be UTF-8, as for any read of the chunk.
    ///
    /// A store that reaches its budget spills: its pages are written as they are, and this chunk's
    /// remaining rows and every later one are kept in partitions (see `spill.rs`).
    pub(crate) fn ingest(
        &mut self,
        simd: &SimdTable,
        chunk: &mut DataChunk,
        mem: &mut RunMemory,
        spill: &dyn SpillStore,
    ) -> Result<()> {
        if self.phase != Phase::Build {
            return Err(SagaxError::Execution(
                "rows cannot be added to a join table once it is sealed".to_owned(),
            ));
        }
        if chunk.columns.len() != self.width {
            return Err(SagaxError::Execution(
                "a build chunk does not match the join's build columns".to_owned(),
            ));
        }
        let n = chunk.selection.len();
        if n == 0 {
            return Ok(());
        }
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
        hash_chunk(simd, chunk, &self.keys, self.hash.as_mut_slice())?;

        let nulls = self.scan_null_keys(chunk, n)?;
        let filter = nulls > 0 && !self.keep_null_keys;
        let want = if filter { n - nulls } else { n };
        if want == 0 {
            return Ok(());
        }
        self.fill_hash_column(hlen)?;

        swap_columns(chunk, &mut self.stage, self.width);
        if filter {
            self.stage.selection.set_indices(self.sel.as_slice());
        } else {
            std::mem::swap(&mut chunk.selection, &mut self.stage.selection);
        }
        self.stage.row_count = chunk.row_count;
        let done = self.append_staged(want, hlen, mem, spill);
        swap_columns(chunk, &mut self.stage, self.width);
        if !filter {
            std::mem::swap(&mut chunk.selection, &mut self.stage.selection);
        }
        done?;
        self.rows += want as u64;
        self.dir_rows += (n - nulls) as u64;
        Ok(())
    }

    /// Count the selected rows with a NULL key column and, when there are some, list the others in
    /// `self.sel`. Reads validity only when a key column has a NULL.
    fn scan_null_keys(&mut self, chunk: &DataChunk, n: usize) -> Result<usize> {
        let all_valid = self.keys.iter().all(|&k| {
            chunk
                .columns
                .get(k)
                .is_some_and(|c| c.validity.is_all_valid())
        });
        if all_valid {
            return Ok(0);
        }
        self.sel.clear();
        let mut nulls = 0;
        for p in 0..n {
            let phys = chunk.selection.get(p);
            let r = usize::from(phys);
            let null = self
                .keys
                .iter()
                .any(|&k| chunk.columns.get(k).is_none_or(|c| !c.validity.is_valid(r)));
            if null {
                nulls += 1;
            } else {
                self.sel.push(phys).map_err(|_| corrupt())?;
            }
        }
        Ok(nulls)
    }

    /// The hash column of the stage: the row hashes as Int64 words, one per physical row.
    fn fill_hash_column(&mut self, hlen: usize) -> Result<()> {
        let col = self.stage.columns.get_mut(self.width).ok_or_else(corrupt)?;
        col.clear();
        let ColumnData::Int64(v) = &mut col.data else {
            return Err(corrupt());
        };
        v.owned_mut()
            .extend(self.hash.as_slice().iter().map(|&h| h as i64));
        col.validity.resize(hlen, true);
        Ok(())
    }

    /// Free everything the table holds: the store, the directory and the scratch, so the ledger
    /// is back where it was before the table.
    pub(crate) fn release(self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        let Self {
            store,
            dir,
            slot_of,
            counts,
            hash,
            sel,
            addrs,
            matched,
            matched_bits,
            pair_pos,
            pair_addr,
            pass,
            out_pos,
            out_cand,
            hits,
            sp,
            budget: _,
            seg_lo: _,
            seg_hi: _,
            seg_rows: _,
            pass_mode: _,
            spare_sel: _,
            probe_hits: _,
            probe_misses: _,
            width: _,
            keys: _,
            kind: _,
            keep_null_keys: _,
            out_cap: _,
            phase: _,
            rows: _,
            dir_rows: _,
            dup_words: _,
            st: _,
            stage: _,
            stage_cols: _,
            gather: _,
            right_cols: _,
            out_schema: _,
            out_left: _,
            cand: _,
            pair_sel: _,
        } = self;
        store.release(mem, spill)?;
        let Dir {
            tags,
            entries,
            dups,
            mask: _,
        } = dir;
        mem.release_vec(tags)?;
        mem.release_vec(entries)?;
        mem.release_vec(dups)?;
        mem.release_vec(slot_of)?;
        mem.release_vec(counts)?;
        mem.release_vec(hash)?;
        mem.release_vec(sel)?;
        mem.release_vec(addrs)?;
        mem.release_vec(matched)?;
        mem.release_vec(matched_bits)?;
        mem.release_vec(pair_pos)?;
        mem.release_vec(pair_addr)?;
        mem.release_vec(pass)?;
        mem.release_vec(out_pos)?;
        mem.release_vec(out_cand)?;
        mem.release_vec(hits)?;
        match sp {
            Some(sp) => JoinTable::release_spill(*sp, mem, spill),
            None => Ok(()),
        }
    }

    /// The kind a probe works to: the table's, except that a segment pass of a spilled join emits
    /// only passing pairs (Left as Inner, Full as Right), the padding and the Semi and Anti rows
    /// being decided by the final merge from the matched bits.
    pub(super) fn eff_kind(&self) -> JoinKind {
        match (self.pass_mode, self.kind) {
            (true, JoinKind::Left) => JoinKind::Inner,
            (true, JoinKind::Full) => JoinKind::Right,
            (_, k) => k,
        }
    }

    /// Whether the kind emits the build columns (every kind but Semi and Anti).
    fn emits_right(&self) -> bool {
        !matches!(self.kind, JoinKind::Semi | JoinKind::Anti)
    }

    /// Rows the directory is sized for: all of them, or the rows of the loaded segment.
    pub(super) fn seal_rows(&self) -> u64 {
        if self.seg_hi == usize::MAX {
            self.rows
        } else {
            self.seg_rows
        }
    }

    /// One past the last store page the directory covers.
    pub(super) fn row_end(&self) -> usize {
        self.seg_hi.min(self.store.page_count())
    }

    /// Whether the kind marks matched build rows (Right and Full).
    fn marks_matched(&self) -> bool {
        self.keep_null_keys
    }

    /// Set the matched bit of a build row.
    fn set_matched(&mut self, addr: RowAddr) -> Result<()> {
        let (w, m) = bit_of(addr, self.seg_lo);
        let v = at(&self.matched_bits, w)?;
        put(&mut self.matched_bits, w, v | m)
    }

    /// Whether the matched bit of a build row is set.
    fn is_matched(&self, addr: RowAddr) -> Result<bool> {
        let (w, m) = bit_of(addr, self.seg_lo);
        Ok(at(&self.matched_bits, w)? & m != 0)
    }

    /// Whether the key columns of the store row `addr` hold a NULL.
    fn key_is_null(&self, addr: RowAddr) -> Result<bool> {
        stored_key_is_null(&self.store, &self.keys, addr)
    }
}

/// Exchange the first `width` columns of two chunks: a swap of column headers, no value moves.
fn swap_columns(a: &mut DataChunk, b: &mut DataChunk, width: usize) {
    for (x, y) in a.columns.iter_mut().zip(b.columns.iter_mut()).take(width) {
        std::mem::swap(x, y);
    }
}
