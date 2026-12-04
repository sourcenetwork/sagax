//! The group table: groups kept in a [`KeptStore`] of pages, found through a directory that
//! stores each group's hash beside its address, updated one call per column per chunk.
//!
//! A group is one row of the group store: the key columns (one copy per group, long values in the
//! page heap), then fixed state regions: the head (key hash, ordinal, first row) and one region per
//! aggregate, written in place with [`KeptStore::region_mut`]. Groups are appended in arrival
//! order, so walking the pages in order and the slots of each page in order is arrival order and
//! output never depends on a hash. The directory is [`dir::Directory`]: open addressing with sliced
//! growth, so no call does work in proportion to the table.
//!
//! An update hashes the key columns once ([`hash_key_columns`]), looks each selected row up (a
//! hash compare, then one compare per key column on equal hashes), registers a row that finds no
//! group under a pending address that stands for its first row (so a later row of the same chunk
//! with the same key finds it), appends the keys of all new groups in one `append_selected`, and
//! turns the pending addresses into real ones. Each aggregate is then updated by one primitive
//! call per page the chunk's groups lie on, over the rows of that page, with no `ScalarValue`.
//!
//! A CountDistinct keeps a count in the group's row and its distinct (group id, value) pairs in a
//! second table of this kind, keyed on a synthetic Int64 column holding the group's address and
//! the value, with no aggregate ([`pairs`]). A pair's hash is the group's stored hash with the
//! value mixed in, so the group's key is neither hashed, compared nor copied again; a new pair adds
//! one to its group's count.
//!
//! The table itself holds everything in memory: an update that needs more than the table's budget
//! or the ledger's grant fails with that error and leaves the table unusable; it is dropped. The
//! spilling table ([`spill`]) wraps tables of this kind, decides before each chunk whether the
//! chunk fits, and settles what it kept aside ([`settle`]); members and parts are built on it by
//! later steps.

mod aggs;
mod dir;
mod keys;
mod pairs;
mod rows;
mod settle;
mod spill;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_pairs;
#[cfg(test)]
mod tests_spill;

use sagax_core::{DataType, Dialect, Result, SagaxError, SpillStore};
use sagax_data::kept::{AppendSrc, ChargedVec, KeptConfig, KeptStore, RowAddr, RunMemory};
use sagax_data::{ColumnData, ColumnVector, DEFAULT_CHUNK_CAP, DataChunk, SelectionVector};
use sagax_simd::SimdTable;

use crate::hash_key::hash_key_columns;
use dir::Directory;
use keys::{eq_rows, eq_store};

pub(crate) use aggs::{AggOp, AggSpec, SumInput};
use aggs::{AggPlan, Ctx};
pub(crate) use spill::SpillTable;

/// Rows of a chunk.
const CAP: usize = DEFAULT_CHUNK_CAP;
/// Groups a page holds.
// vertexia: fixed, small enough that a table of a few groups holds a small page; a page sized from
// the data (the groups seen so far) once measured.
const GROUPS_PER_PAGE: u16 = 256;
/// Bytes of the head region: key hash, ordinal, first row.
const HEAD_WIDTH: usize = 24;
/// A directory address with this bit set is a group created by a row of the chunk being updated.
const PENDING: u64 = 1 << 63;
/// The low bits of a pending address: that row.
const ROW_MASK: u64 = 0xffff;
/// Key columns whose references are held on the stack; more take one `Vec` per chunk.
// vertexia: a table with more than 8 key columns allocates per chunk; a scratch of references
// sized once cannot outlive the chunk's borrow, so it needs a different shape to avoid that.
const KEY_STACK: usize = 8;

fn over() -> SagaxError {
    SagaxError::Execution("a chunk has more rows than the group table takes".to_owned())
}

fn bad(what: &str) -> SagaxError {
    SagaxError::Execution(format!("the group table was given {what}"))
}

fn addr_bits(a: RowAddr) -> u64 {
    ((a.page() as u64) << 16) | a.slot() as u64
}

fn addr_of(bits: u64) -> RowAddr {
    RowAddr::new((bits >> 16) as usize, (bits & 0xffff) as u16)
}

/// What an update or finalize call works with.
pub(crate) struct GroupCx<'a> {
    /// The CPU tier's primitives.
    pub(crate) simd: &'a SimdTable,
    /// The dialect whose order Min and Max follow.
    pub(crate) dialect: &'a dyn Dialect,
    /// The run's memory.
    pub(crate) mem: &'a mut RunMemory,
    /// Where pages would spill.
    pub(crate) spill: &'a dyn SpillStore,
}

/// The answer of [`GroupTable::finalize_next`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Finalize {
    /// `out` holds the next groups.
    Rows,
    /// The budget is spent and groups remain: call again with a new budget.
    Yield,
    /// Every group was emitted.
    Done,
}

/// Preallocated per-chunk arrays, charged once when the table is made.
struct Scratch {
    /// Hash of each row.
    hashes: ChargedVec<u64>,
    /// Directory address of each row's group (a pending address until the keys are appended).
    pos: ChargedVec<u64>,
    /// Slot of each row's group within its page.
    gids: ChargedVec<u32>,
    /// For a row that created a group: the real directory address.
    real_of: ChargedVec<u64>,
    /// Rows that created a group, in row order, and their position among the selected rows.
    news: ChargedVec<u16>,
    news_p: ChargedVec<u32>,
    new_addrs: ChargedVec<RowAddr>,
    /// Rows ordered by (page, row), for a chunk whose groups lie on several pages.
    order: ChargedVec<u64>,
    /// The same for the rows of one aggregate's filter.
    forder: ChargedVec<u64>,
    /// The rows of one page's run.
    runsel: ChargedVec<u16>,
    /// The groups of one output chunk.
    fin_addrs: ChargedVec<RowAddr>,
    /// The arrival (`first_row` of a group the row creates) of each row.
    arrival: ChargedVec<u64>,
    /// Hash of a pair of each row: its group's hash with the value mixed in.
    phash: ChargedVec<u64>,
    /// The rows of one pair update.
    psel: ChargedVec<u16>,
}

fn sized<T: Clone>(mem: &mut RunMemory, n: usize, fill: T) -> Result<ChargedVec<T>> {
    let mut v = ChargedVec::default();
    mem.reserve_vec(&mut v, n)?;
    if !v.resize_within(n, fill) {
        return Err(bad("memory that is out of balance"));
    }
    Ok(v)
}

fn room<T>(mem: &mut RunMemory, n: usize) -> Result<ChargedVec<T>> {
    let mut v = ChargedVec::default();
    mem.reserve_vec(&mut v, n)?;
    Ok(v)
}

impl Scratch {
    fn new(mem: &mut RunMemory) -> Result<Self> {
        Ok(Self {
            hashes: sized(mem, CAP, 0)?,
            pos: sized(mem, CAP, 0)?,
            gids: sized(mem, CAP, 0)?,
            real_of: sized(mem, CAP, 0)?,
            news: room(mem, CAP)?,
            news_p: room(mem, CAP)?,
            new_addrs: sized(mem, CAP, RowAddr::new(0, 0))?,
            order: room(mem, CAP)?,
            forder: room(mem, CAP)?,
            runsel: room(mem, CAP)?,
            fin_addrs: sized(mem, CAP, RowAddr::new(0, 0))?,
            arrival: sized(mem, CAP, 0)?,
            phash: sized(mem, CAP, 0)?,
            psel: room(mem, CAP)?,
        })
    }

    fn release(self, mem: &mut RunMemory) -> Result<()> {
        mem.release_vec(self.hashes)?;
        mem.release_vec(self.pos)?;
        mem.release_vec(self.gids)?;
        mem.release_vec(self.real_of)?;
        mem.release_vec(self.news)?;
        mem.release_vec(self.news_p)?;
        mem.release_vec(self.new_addrs)?;
        mem.release_vec(self.order)?;
        mem.release_vec(self.forder)?;
        mem.release_vec(self.runsel)?;
        mem.release_vec(self.fin_addrs)?;
        mem.release_vec(self.arrival)?;
        mem.release_vec(self.phash)?;
        mem.release_vec(self.psel)
    }
}

/// Push to a vector sized for a whole chunk.
fn put<T>(v: &mut ChargedVec<T>, x: T) -> Result<()> {
    v.push(x).map_err(|_| over())
}

fn at<T: Copy>(v: &ChargedVec<T>, i: usize) -> Result<T> {
    v.as_slice().get(i).copied().ok_or_else(over)
}

fn at_slice<T: Copy>(v: &[T], i: usize) -> Result<T> {
    v.get(i).copied().ok_or_else(over)
}

fn set<T>(v: &mut ChargedVec<T>, i: usize, x: T) -> Result<()> {
    *v.as_mut_slice().get_mut(i).ok_or_else(over)? = x;
    Ok(())
}

/// Hand `f` the key columns of `chunk`, held on the stack when there are few.
fn key_refs<'c, R>(
    chunk: &'c DataChunk,
    key_cols: &[usize],
    f: impl FnOnce(&[&'c ColumnVector]) -> Result<R>,
) -> Result<R> {
    let col = |k: usize| {
        chunk
            .columns
            .get(k)
            .ok_or_else(|| bad("a key column that the chunk does not have"))
    };
    let Some(&first) = key_cols.first() else {
        return f(&[]);
    };
    let first = col(first)?;
    let mut stack = [first; KEY_STACK];
    let heap: Vec<&ColumnVector>;
    let cols: &[&ColumnVector] = if key_cols.len() <= KEY_STACK {
        for (d, &k) in stack.iter_mut().zip(key_cols) {
            *d = col(k)?;
        }
        stack.get(..key_cols.len()).ok_or_else(over)?
    } else {
        heap = key_cols.iter().map(|&k| col(k)).collect::<Result<_>>()?;
        &heap
    };
    f(cols)
}

/// The rows an aggregate reads: those of its filter, else of the chunk's selection (flat: rows
/// `0..n`).
fn rows_of(list: Option<&[u16]>, n: usize) -> impl Iterator<Item = usize> + '_ {
    (0..list.map_or(n, <[u16]>::len))
        .filter_map(move |i| list.map_or(Some(i), |s| s.get(i).map(|&r| usize::from(r))))
}

/// How the rows of a list lie over the pages.
#[derive(Clone, Copy)]
enum Runs {
    /// No row.
    Empty,
    /// Every row's group is on this page.
    Single(usize),
    /// On several pages: the rows ordered by (page, row) are in an order vector.
    Many,
}

/// Classify the rows of `list` by the page of their group (`pos`), filling `order` when they lie
/// on several pages.
fn plan_runs(
    list: Option<&[u16]>,
    n: usize,
    pos: &[u64],
    order: &mut ChargedVec<u64>,
) -> Result<Runs> {
    let mut first = None;
    let mut many = false;
    for row in rows_of(list, n) {
        let b = pos.get(row).copied().ok_or_else(over)? - 1;
        match first {
            None => first = Some(b >> 16),
            Some(f) if f != b >> 16 => {
                many = true;
                break;
            }
            Some(_) => {}
        }
    }
    let Some(first) = first else {
        return Ok(Runs::Empty);
    };
    if !many {
        return Ok(Runs::Single(first as usize));
    }
    order.clear();
    for row in rows_of(list, n) {
        let b = pos.get(row).copied().ok_or_else(over)? - 1;
        put(order, (b & !0xffff) | row as u64)?;
    }
    order.as_mut_slice().sort_unstable();
    Ok(Runs::Many)
}

/// Call `f(store, page, rows)` once per page the planned rows lie on, with the rows of that page
/// in row order (`list` itself when there is one page).
fn drive(
    store: &mut KeptStore,
    runs: Runs,
    order: &[u64],
    runsel: &mut ChargedVec<u16>,
    list: Option<&[u16]>,
    mut f: impl FnMut(&mut KeptStore, usize, Option<&[u16]>) -> Result<()>,
) -> Result<()> {
    match runs {
        Runs::Empty => Ok(()),
        Runs::Single(page) => f(store, page, list),
        Runs::Many => {
            let mut i = 0;
            while let Some(&head) = order.get(i) {
                let page = head >> 16;
                runsel.clear();
                while let Some(&x) = order.get(i)
                    && x >> 16 == page
                {
                    put(runsel, (x & ROW_MASK) as u16)?;
                    i += 1;
                }
                f(store, page as usize, Some(runsel.as_slice()))?;
            }
            Ok(())
        }
    }
}

/// Groups kept in pages and found through a directory. See the module documentation.
pub(crate) struct GroupTable {
    store: KeptStore,
    dir: Directory,
    key_types: Box<[DataType]>,
    /// The chunk column of each key.
    key_cols: Box<[usize]>,
    /// `0..keys`: the kept columns holding the keys.
    key_kept: Box<[usize]>,
    aggs: Box<[AggPlan]>,
    /// Kept column of the head region.
    head_col: usize,
    out_types: Box<[DataType]>,
    ordinal: u32,
    /// Selected rows seen, which is the `first_row` of a group created by the next row.
    rows_seen: u64,
    groups: u64,
    emitted: u64,
    /// Next group to emit: its page and slot.
    cursor: (usize, usize),
    news_sel: SelectionVector,
    sc: Scratch,
    /// For each CountDistinct aggregate, the table of its distinct (group, value) pairs.
    pairs: Box<[Option<Box<GroupTable>>]>,
    /// The group-id column of a pair update, held here between chunks.
    // vertexia: 8 KiB per table outside the ledger, since a column's buffer cannot be charged;
    // a charged column buffer would put it inside.
    gid_col: Option<ColumnVector>,
    pair_sel: SelectionVector,
}

/// Hashes and arrivals of the rows of a chunk, computed by the caller, indexed by chunk row.
#[derive(Clone, Copy)]
struct Given<'g> {
    hashes: &'g [u64],
    arrival: &'g [u64],
}

impl GroupTable {
    /// A table grouping on the chunk columns `key_cols` (of types `key_types`; none is the one
    /// group of an ungrouped aggregate) and keeping `aggs`. `ordinal` is written into each group's
    /// head. The store may hold `budget` bytes in memory. Everything is charged through `mem`.
    pub(crate) fn new(
        key_types: &[DataType],
        key_cols: &[usize],
        aggs: &[AggSpec],
        ordinal: u32,
        budget: usize,
        dialect: &dyn Dialect,
        mem: &mut RunMemory,
    ) -> Result<Self> {
        if key_types.len() != key_cols.len() {
            return Err(bad("a different number of key types and key columns"));
        }
        let keys = key_types.len();
        let head_col = keys;
        let plans = aggs
            .iter()
            .enumerate()
            .map(|(k, s)| AggPlan::new(s.clone(), head_col + 1 + k, dialect))
            .collect::<Result<Vec<_>>>()?;
        let regions: Vec<usize> = std::iter::once(HEAD_WIDTH)
            .chain(plans.iter().map(|p| p.width))
            .collect();
        let store = KeptStore::with_regions(
            key_types,
            &regions,
            KeptConfig {
                rows_per_page: GROUPS_PER_PAGE,
                budget,
                key_bound: 0,
            },
        )?;
        let out_types = key_types
            .iter()
            .cloned()
            .chain(plans.iter().map(AggPlan::out_type))
            .collect();
        let mut news_sel = SelectionVector::new_flat(0);
        news_sel.set_indices(&[0; CAP]);
        let mut pairs = Vec::with_capacity(plans.len());
        for p in &plans {
            pairs.push(if p.spec.op == AggOp::CountDistinct {
                let col = p
                    .spec
                    .col
                    .ok_or_else(|| bad("a CountDistinct with no input column"))?;
                Some(Box::new(Self::new(
                    &[DataType::Int64, p.spec.ty.clone()],
                    &[0, col],
                    &[],
                    ordinal,
                    budget,
                    dialect,
                    mem,
                )?))
            } else {
                None
            });
        }
        let gid_col = if pairs.iter().any(Option::is_some) {
            let mut g = ColumnVector::with_capacity(DataType::Int64, CAP);
            if let ColumnData::Int64(v) = &mut g.data {
                v.owned_mut().resize(CAP, 0);
            }
            g.validity.resize(CAP, true);
            Some(g)
        } else {
            None
        };
        Ok(Self {
            store,
            dir: Directory::new(mem)?,
            key_types: key_types.into(),
            key_cols: key_cols.into(),
            key_kept: (0..keys).collect(),
            aggs: plans.into(),
            head_col,
            out_types,
            ordinal,
            rows_seen: 0,
            groups: 0,
            emitted: 0,
            cursor: (0, 0),
            news_sel,
            sc: Scratch::new(mem)?,
            pairs: pairs.into(),
            gid_col,
            pair_sel: SelectionVector::new_flat(0),
        })
    }

    /// Groups created so far.
    #[cfg(test)]
    pub(crate) fn groups(&self) -> u64 {
        self.groups
    }

    /// Slots the directory cleared or moved so far.
    #[cfg(test)]
    pub(crate) fn slots_touched(&self) -> u64 {
        self.dir.touched()
    }

    /// The group store, for inspection.
    #[cfg(test)]
    pub(crate) fn store(&self) -> &KeptStore {
        &self.store
    }

    /// Fold the selected rows of `chunk` into the groups. `filters[k]` lists the rows aggregate
    /// `k` takes (increasing, each selected); `None` is every selected row. The groups of new keys
    /// are created in row order, so arrival order is kept. On an error the table must be dropped.
    ///
    /// # Safety
    /// Every long string or bytes view in the chunk's key and aggregate columns must have live
    /// backing memory, and every valid value of a String key column must be UTF-8.
    #[cfg(test)]
    pub(crate) unsafe fn update(
        &mut self,
        chunk: &mut DataChunk,
        filters: &[Option<&[u16]>],
        cx: &mut GroupCx<'_>,
    ) -> Result<()> {
        // SAFETY: forwarded from this function's contract.
        unsafe { self.update_with(chunk, filters, cx, None) }
    }

    /// [`GroupTable::update`] with the hash and the arrival of each row given by the caller
    /// (`given`, indexed by chunk row) instead of computed here: the spilling table hashes a
    /// chunk once to route it, and a pair update seeds its hashes from its group's.
    ///
    /// # Safety
    /// As [`GroupTable::update`].
    unsafe fn update_with(
        &mut self,
        chunk: &mut DataChunk,
        filters: &[Option<&[u16]>],
        cx: &mut GroupCx<'_>,
        given: Option<Given<'_>>,
    ) -> Result<()> {
        self.sc.news.clear();
        self.sc.news_p.clear();
        if filters.len() != self.aggs.len() {
            return Err(bad("a different number of filters and aggregates"));
        }
        let n = chunk.selection.len();
        let limit = if chunk.selection.is_flat() {
            n
        } else {
            chunk.row_count
        };
        if limit > CAP {
            return Err(over());
        }
        self.check_columns(chunk, limit)?;
        let acx = Ctx {
            simd: cx.simd,
            dialect: cx.dialect,
            limit,
        };
        if self.key_cols.is_empty() {
            self.ensure_single(cx)?;
            // SAFETY: forwarded from this function's contract.
            unsafe {
                self.update_single(chunk, filters, &acx, cx.mem)?;
                self.update_pairs(chunk, filters, (n, limit), cx)?;
            }
        } else if n > 0 {
            self.fill_given(chunk, n, given)?;
            // SAFETY: forwarded from this function's contract.
            unsafe {
                self.lookup(chunk, n, limit, given.is_some(), cx)?;
                self.append_news(chunk, cx)?;
            }
            self.publish_news(chunk, n)?;
            // SAFETY: as above.
            unsafe {
                self.update_grouped(chunk, filters, &acx, n, cx.mem)?;
                self.update_pairs(chunk, filters, (n, limit), cx)?;
            }
        }
        if given.is_none() {
            self.rows_seen += n as u64;
        }
        Ok(())
    }

    /// Copy the given hashes and arrivals of the selected rows into the scratch, or give each row
    /// its arrival (the rows seen before it plus its position) when nothing is given.
    fn fill_given(&mut self, chunk: &DataChunk, n: usize, given: Option<Given<'_>>) -> Result<()> {
        for p in 0..n {
            let row = usize::from(chunk.selection.get(p));
            match given {
                Some(g) => {
                    set(&mut self.sc.hashes, row, at_slice(g.hashes, row)?)?;
                    set(&mut self.sc.arrival, row, at_slice(g.arrival, row)?)?;
                }
                None => set(&mut self.sc.arrival, row, self.rows_seen + p as u64)?,
            }
        }
        Ok(())
    }

    fn check_columns(&self, chunk: &DataChunk, limit: usize) -> Result<()> {
        for (&c, ty) in self.key_cols.iter().zip(self.key_types.iter()) {
            let col = chunk
                .columns
                .get(c)
                .ok_or_else(|| bad("a key column that the chunk does not have"))?;
            if col.data_type != *ty || col.len() < limit {
                return Err(bad("a key column of another type or too short"));
            }
        }
        for plan in self.aggs.iter() {
            if let Some(c) = plan.spec.col {
                let col = chunk
                    .columns
                    .get(c)
                    .ok_or_else(|| bad("an aggregate input that the chunk does not have"))?;
                if col.len() < limit {
                    return Err(bad("an aggregate input shorter than the chunk"));
                }
            }
        }
        Ok(())
    }

    /// The one group of an ungrouped aggregate, created before the first row or the output.
    fn ensure_single(&mut self, cx: &mut GroupCx<'_>) -> Result<()> {
        if self.groups > 0 {
            return Ok(());
        }
        let mut blank = DataChunk::empty();
        blank.row_count = 1;
        blank.selection.reset_flat(1);
        let src = AppendSrc {
            chunk: &blank,
            from: 0,
            cols: &[],
            keys: None,
        };
        let mut addr = [RowAddr::new(0, 0)];
        // SAFETY: the chunk has no value column, so there is no view to be live and no string to
        // be UTF-8.
        let k = unsafe {
            self.store
                .append_selected(&src, cx.mem, cx.spill, &mut addr)?
        };
        if k != 1 {
            return Err(self.out_of_budget());
        }
        self.write_head(addr[0], 0, 0)?;
        self.groups = 1;
        Ok(())
    }

    fn out_of_budget(&self) -> SagaxError {
        SagaxError::Execution("the aggregate needs more memory than its budget allows".to_owned())
    }

    fn write_head(&mut self, addr: RowAddr, hash: u64, first_row: u64) -> Result<()> {
        let ordinal = u64::from(self.ordinal);
        let slot = self.store.region_slot_mut(addr, self.head_col)?;
        for (d, w) in slot
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip([hash, ordinal, first_row])
        {
            *d = w.to_le_bytes();
        }
        Ok(())
    }

    /// The ungrouped update: every aggregate takes its rows into the one group, by its reduction
    /// primitive.
    ///
    /// # Safety
    /// As [`GroupTable::update`].
    unsafe fn update_single(
        &mut self,
        chunk: &DataChunk,
        filters: &[Option<&[u16]>],
        acx: &Ctx<'_>,
        mem: &mut RunMemory,
    ) -> Result<()> {
        for (plan, filter) in self.aggs.iter().zip(filters) {
            let col = plan.spec.col.and_then(|c| chunk.columns.get(c));
            let sel = filter.or(chunk.selection.indices());
            // SAFETY: the caller's contract.
            unsafe { aggs::apply(plan, acx, col, &mut self.store, mem, 0, sel, None)? };
        }
        Ok(())
    }

    /// Hash the keys and find each selected row's group; a row with no group registers one under
    /// a pending address (its first row), which later rows with the same key find.
    ///
    /// # Safety
    /// As [`GroupTable::update`].
    unsafe fn lookup(
        &mut self,
        chunk: &DataChunk,
        n: usize,
        limit: usize,
        hashed: bool,
        cx: &mut GroupCx<'_>,
    ) -> Result<()> {
        let Self {
            store,
            dir,
            sc,
            key_cols,
            ..
        } = self;
        key_refs(chunk, key_cols, |cols| {
            let hashes = sc.hashes.as_mut_slice().get_mut(..limit).ok_or_else(over)?;
            if !hashed {
                hash_key_columns(cx.simd, cols, chunk.selection.indices(), hashes)?;
            }
            dir.advance(n, cx.mem)?;
            sc.news.clear();
            sc.news_p.clear();
            for p in 0..n {
                let row = usize::from(chunk.selection.get(p));
                let h = hashes.get(row).copied().ok_or_else(over)?;
                let found = dir.find(h, &mut |bits| {
                    if bits >= PENDING {
                        // SAFETY: the caller's contract.
                        Ok(unsafe { eq_rows(cols, row, (bits & ROW_MASK) as usize) })
                    } else {
                        // SAFETY: as above.
                        unsafe { eq_store(store, cols, row, addr_of(bits - 1)) }
                    }
                })?;
                let slot = match found {
                    Some(bits) => bits,
                    None => {
                        let pending = PENDING | row as u64;
                        dir.insert(h, pending, cx.mem)?;
                        put(&mut sc.news, row as u16)?;
                        put(&mut sc.news_p, p as u32)?;
                        pending
                    }
                };
                set(&mut sc.pos, row, slot)?;
            }
            Ok(())
        })
    }

    /// Append the keys of the groups that `lookup` registered, in one call, with the chunk's
    /// selection swapped for those rows.
    ///
    /// # Safety
    /// As [`GroupTable::update`].
    unsafe fn append_news(&mut self, chunk: &mut DataChunk, cx: &mut GroupCx<'_>) -> Result<()> {
        let k = self.sc.news.len();
        if k == 0 {
            return Ok(());
        }
        self.news_sel.set_indices(self.sc.news.as_slice());
        std::mem::swap(&mut chunk.selection, &mut self.news_sel);
        let got = {
            let src = AppendSrc {
                chunk: &*chunk,
                from: 0,
                cols: &self.key_cols,
                keys: None,
            };
            // SAFETY: the caller's contract.
            unsafe {
                self.store
                    .append_selected(&src, cx.mem, cx.spill, self.sc.new_addrs.as_mut_slice())
            }
        };
        std::mem::swap(&mut chunk.selection, &mut self.news_sel);
        if got? != k {
            return Err(self.out_of_budget());
        }
        Ok(())
    }

    /// Give each new group its head, make its directory slot real and point every row at its
    /// group.
    fn publish_news(&mut self, chunk: &DataChunk, n: usize) -> Result<()> {
        for i in 0..self.sc.news.len() {
            let row = usize::from(at(&self.sc.news, i)?);
            let addr = at(&self.sc.new_addrs, i)?;
            let hash = at(&self.sc.hashes, row)?;
            let first_row = at(&self.sc.arrival, row)?;
            let bits = addr_bits(addr) + 1;
            set(&mut self.sc.real_of, row, bits)?;
            self.write_head(addr, hash, first_row)?;
            self.dir.patch(hash, PENDING | row as u64, bits)?;
        }
        self.groups += self.sc.news.len() as u64;
        for p in 0..n {
            let row = usize::from(chunk.selection.get(p));
            let b = at(&self.sc.pos, row)?;
            if b >= PENDING {
                let real = at(&self.sc.real_of, (b & ROW_MASK) as usize)?;
                set(&mut self.sc.pos, row, real)?;
            }
        }
        Ok(())
    }

    /// Update every aggregate: one primitive call per page the rows' groups lie on.
    ///
    /// # Safety
    /// As [`GroupTable::update`].
    unsafe fn update_grouped(
        &mut self,
        chunk: &DataChunk,
        filters: &[Option<&[u16]>],
        acx: &Ctx<'_>,
        n: usize,
        mem: &mut RunMemory,
    ) -> Result<()> {
        let Self {
            store, sc, aggs, ..
        } = self;
        for p in 0..n {
            let row = usize::from(chunk.selection.get(p));
            let b = at(&sc.pos, row)? - 1;
            set(&mut sc.gids, row, (b & 0xffff) as u32)?;
        }
        let selected = chunk.selection.indices();
        let main = plan_runs(selected, n, sc.pos.as_slice(), &mut sc.order)?;
        for (plan, filter) in aggs.iter().zip(filters) {
            let col = plan.spec.col.and_then(|c| chunk.columns.get(c));
            let list = filter.or(selected);
            let (runs, order) = if filter.is_some() {
                let r = plan_runs(list, n, sc.pos.as_slice(), &mut sc.forder)?;
                (r, sc.forder.as_slice())
            } else {
                (main, sc.order.as_slice())
            };
            let gids = sc.gids.as_slice();
            drive(
                store,
                runs,
                order,
                &mut sc.runsel,
                list,
                |store, page, sel| {
                    // SAFETY: the caller's contract.
                    unsafe { aggs::apply(plan, acx, col, store, mem, page, sel, Some(gids)) }
                },
            )?;
        }
        Ok(())
    }

    /// Emit the next groups into `out`, at most 1,024 and at most `*budget`, which is reduced by
    /// the groups emitted (one work unit per group): the keys as they were first seen, then each
    /// aggregate's value. [`Finalize::Yield`] when the budget is spent and groups remain. An
    /// ungrouped table with no input emits its one group. A Sum whose Int64 total leaves Int64 is
    /// an error ("sum overflow").
    pub(crate) fn finalize_next(
        &mut self,
        out: &mut DataChunk,
        budget: &mut usize,
        cx: &mut GroupCx<'_>,
    ) -> Result<Finalize> {
        if self.key_cols.is_empty() {
            self.ensure_single(cx)?;
        }
        if self.emitted >= self.groups {
            return Ok(Finalize::Done);
        }
        let take = (*budget).min(CAP);
        if take == 0 {
            return Ok(Finalize::Yield);
        }
        let (mut page, mut slot, mut n) = (self.cursor.0, self.cursor.1, 0);
        while n < take && page < self.store.page_count() {
            let rows = self
                .store
                .page_rows(page)
                .ok_or_else(|| bad("a group page that is not in memory"))?;
            if slot >= rows {
                page += 1;
                slot = 0;
                continue;
            }
            set(&mut self.sc.fin_addrs, n, RowAddr::new(page, slot as u16))?;
            n += 1;
            slot += 1;
        }
        self.cursor = (page, slot);
        let addrs = self.sc.fin_addrs.as_slice().get(..n).ok_or_else(over)?;
        self.finalize_addrs(addrs, out)?;
        self.emitted += n as u64;
        *budget -= n;
        Ok(Finalize::Rows)
    }

    /// Gather the groups at `addrs` (in-memory pages of this table, at most 1,024) into `out`:
    /// the keys as first seen, then each aggregate's value.
    fn finalize_addrs(&self, addrs: &[RowAddr], out: &mut DataChunk) -> Result<()> {
        out.reset_for_schema(&self.out_types, CAP);
        // SAFETY: every caller reads `out` before it next touches the table's pages: the driver
        // copies it into rows, and the merge copies it into its output arena, both before any
        // spill, append or release of these pages.
        unsafe { self.store.gather_cols(addrs, &self.key_kept, out, 0)? };
        let keys = self.key_kept.len();
        let DataChunk { columns, arena, .. } = &mut *out;
        for (plan, col) in self.aggs.iter().zip(columns.iter_mut().skip(keys)) {
            aggs::finalize_into(plan, &self.store, addrs, col, arena)?;
        }
        out.row_count = addrs.len();
        out.selection.reset_flat(addrs.len());
        Ok(())
    }

    /// Give every page, the directory, the pair tables and the scratch back to the ledger.
    pub(crate) fn release(self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        for p in self.pairs.into_vec().into_iter().flatten() {
            p.release(mem, spill)?;
        }
        self.dir.release(mem)?;
        self.sc.release(mem)?;
        self.store.release(mem, spill)
    }
}
