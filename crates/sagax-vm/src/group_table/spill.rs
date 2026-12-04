//! The spilling group table: a [`GroupTable`] that, when a chunk would not fit its memory, gives
//! its pages to the spill store and keeps going.
//!
//! Until the first spill every row goes to the first table (G0). At the first spill G0's pages are
//! written out and its group directory stays in memory as a filter: a later row whose hash is in
//! it may belong to a group in G0, so it is appended to G0's row stream ([`RowStream`]) and applied
//! at settle. Every other row goes to a partition chosen from the high bits of its hash: a table
//! kept in memory, or, once memory ran short and the largest partition was spilled, that
//! partition's row stream. Rows reach a stream in arrival order, so a group's rows are applied in
//! the order they arrived, whatever the memory ([`settle`](super::settle)).
//!
//! Before each chunk the table adds a pessimistic bound on what the chunk can newly hold (page
//! classes rounded up, directory growth, the bytes of long values) to what it holds, and spills the
//! largest resident partition while the sum exceeds the budget less a reserve; the ledger is asked
//! for the bound too, so a refusal there is a spill as well. Memory that is neither the pages nor
//! the directories (each table's scratch vectors) is charged to the ledger and covered by the
//! reserve.

use sagax_core::{DataType, Dialect, Result, SagaxError, SpillStore};
use sagax_data::kept::{ChargedVec, RowAddr, RunMemory};
use sagax_data::{ColumnData, DEFAULT_CHUNK_CAP, DataChunk, SelectionVector};

use super::dir::Directory;
use super::keys::eq_store;
use super::rows::RowStream;
use super::settle::Merge;
use super::{
    AggOp, AggSpec, CAP, Finalize, Given, GroupCx, GroupTable, addr_bits, addr_of, at_slice, bad,
    key_refs, over, put, room, set, sized,
};
use crate::hash_key::hash_key_columns;

/// The most aggregates a spilling table takes: a row's mask holds one filter bit each and the
/// applied bit.
pub(super) const MAX_AGGS: usize = 63;
/// Partitions at most.
const MAX_PARTS: usize = 256;
/// Bytes kept back for the output chunk of a finalize call.
// vertexia: fixed, a chunk of wide rows may need more; sized from the first output once measured.
const OUT_RESERVE: usize = 256 * 1024;
/// Bytes a row of a Json, List, Tuple or vector column is bounded by before it is measured.
// vertexia: a heuristic bound; a larger value reaches the ledger, which refuses it by name.
pub(super) const NESTED_ROW: usize = 1024;

pub(super) fn out_of_budget() -> SagaxError {
    SagaxError::Execution("the aggregate needs more memory than its budget allows".to_owned())
}

/// What every table of one aggregate shares.
pub(super) struct Env {
    pub(super) key_types: Box<[DataType]>,
    pub(super) key_cols: Box<[usize]>,
    pub(super) aggs: Box<[AggSpec]>,
    /// Types of every chunk column.
    pub(super) types: Box<[DataType]>,
    /// The chunk columns a table reads, ascending.
    pub(super) used: Box<[usize]>,
    pub(super) ordinal: u32,
    pub(super) budget: usize,
    /// Memory a bound may use: the budget less the reserve.
    pub(super) limit: usize,
    /// Memory a settle's bound may use: the other tables and streams are on disk by then, so
    /// only the settle's own pages and the output reserve are held back.
    pub(super) settle_limit: usize,
    /// Bytes of a page of a table or a stream with no heap, the larger of the two.
    pub(super) page: usize,
    /// Rows a page holds.
    pub(super) rpp: usize,
    pub(super) parts: usize,
    /// Aggregates with a pair table.
    pub(super) distinct: usize,
    /// Aggregates with a bytes extreme.
    pub(super) extremes: usize,
}

impl Env {
    /// A table of the aggregate.
    pub(super) fn table(&self, dialect: &dyn Dialect, mem: &mut RunMemory) -> Result<GroupTable> {
        GroupTable::new(
            &self.key_types,
            &self.key_cols,
            &self.aggs,
            self.ordinal,
            self.budget,
            dialect,
            mem,
        )
    }

    /// The bytes of the long values of the selected rows of the columns a table reads.
    fn heap_bytes(&self, chunk: &DataChunk, n: usize) -> usize {
        let mut total = 0usize;
        for &c in self.used.iter() {
            let Some(col) = chunk.columns.get(c) else {
                continue;
            };
            total = total.saturating_add(match &col.data {
                ColumnData::String(v) | ColumnData::Bytes(v) => (0..n)
                    .filter_map(|p| v.get(usize::from(chunk.selection.get(p))))
                    .map(|s| s.len() as usize)
                    .sum(),
                ColumnData::Json(_) | ColumnData::List { .. } | ColumnData::FixedVector { .. } => {
                    n.saturating_mul(NESTED_ROW)
                }
                _ => 0,
            });
        }
        total
    }

    /// The most `n` selected rows of `chunk`, spread over `dests` destinations, can newly hold:
    /// pages rounded up to their class (a destination is a table or a stream, never both), the long
    /// values, a directory growth of `dir_growth` bytes and the page copies of a bytes extreme.
    pub(super) fn bound(
        &self,
        chunk: &DataChunk,
        n: usize,
        dests: usize,
        dir_growth: usize,
    ) -> usize {
        let pages = dests.min(n) + n.div_ceil(self.rpp.max(1)) + 1;
        let heap = self.heap_bytes(chunk, n);
        pages
            .saturating_mul(1 + self.distinct)
            .saturating_mul(self.page)
            .saturating_add(heap.saturating_mul(2))
            .saturating_add(dir_growth.saturating_mul(2))
            .saturating_add(
                self.extremes
                    .saturating_mul(dests.min(n))
                    .saturating_mul(overwrite_bound(heap)),
            )
    }
}

impl Env {
    /// As [`Env::bound`] for `n` rows that all hit existing groups: no group page is made, only
    /// pair pages, long values, a directory growth and extreme copies.
    pub(super) fn bound_hits(&self, chunk: &DataChunk, n: usize, dir_growth: usize) -> usize {
        let pages = n.div_ceil(self.rpp.max(1)) + 1;
        let heap = self.heap_bytes(chunk, n);
        pages
            .saturating_mul(self.distinct)
            .saturating_mul(self.page)
            .saturating_add(heap.saturating_mul(2))
            .saturating_add(dir_growth.saturating_mul(2))
            .saturating_add(self.extremes.saturating_mul(overwrite_bound(heap)))
    }
}

fn overwrite_bound(heap: usize) -> usize {
    // A page replaced by one with room for the largest extreme and its copy at once.
    heap.saturating_add(DEFAULT_CHUNK_CAP).saturating_mul(2)
}

/// One partition: its table while in memory, and its row stream once it spilled.
pub(super) struct Part {
    pub(super) table: Option<GroupTable>,
    pub(super) rows: Option<RowStream>,
    pub(super) spilled: bool,
    /// Tables the settle made for rows that did not fit (see [`settle`](super::settle)).
    pub(super) extra: Vec<GroupTable>,
}

/// Per-chunk routing scratch.
struct Route {
    hashes: ChargedVec<u64>,
    arrival: ChargedVec<u64>,
    /// Destination of each row: 0 is G0, `1 + i` partition `i`.
    dest: ChargedVec<u16>,
    /// Filter bits of each row.
    fmask: ChargedVec<u64>,
    /// `(dest << 16) | row` of the selected rows, sorted.
    order: ChargedVec<u64>,
    sub: ChargedVec<u16>,
    /// For each aggregate, the rows of its filter that lie in `sub`.
    fsub: Box<[ChargedVec<u16>]>,
    sel: SelectionVector,
}

/// A group table that spills. See the module documentation.
pub(crate) struct SpillTable {
    pub(super) env: Env,
    pub(super) g0: Option<GroupTable>,
    pub(super) g0_rows: Option<RowStream>,
    pub(super) g0_extra: Vec<GroupTable>,
    pub(super) parts: Vec<Part>,
    pub(super) spilled: bool,
    rows_seen: u64,
    sc: Route,
    pub(super) merge: Option<Merge>,
    /// Tables the settle made for rows that did not fit.
    pub(super) passes: usize,
}

/// Rows of `list` (increasing) that lie in `sub` (increasing), into `out`.
pub(super) fn intersect(list: &[u16], sub: &[u16], out: &mut ChargedVec<u16>) -> Result<()> {
    out.clear();
    let (mut i, mut j) = (0, 0);
    while let (Some(&a), Some(&b)) = (list.get(i), sub.get(j)) {
        match a.cmp(&b) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                put(out, a)?;
                i += 1;
                j += 1;
            }
        }
    }
    Ok(())
}

impl SpillTable {
    /// A table grouping the chunk columns `key_cols` (of `key_types`) with `aggs`, over chunks of
    /// `types`, that holds at most about `budget` bytes in memory.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        key_types: &[DataType],
        key_cols: &[usize],
        aggs: &[AggSpec],
        types: &[DataType],
        ordinal: u32,
        budget: usize,
        dialect: &dyn Dialect,
        mem: &mut RunMemory,
    ) -> Result<Self> {
        if aggs.len() > MAX_AGGS {
            return Err(bad("more aggregates than a row's mask holds"));
        }
        let mut used: Vec<usize> = key_cols
            .iter()
            .copied()
            .chain(aggs.iter().filter_map(|a| a.col))
            .collect();
        used.sort_unstable();
        used.dedup();
        let g0 = GroupTable::new(key_types, key_cols, aggs, ordinal, budget, dialect, mem)?;
        let probe = RowStream::new(types, &used)?;
        let page = g0.store.fixed_page_bytes().max(probe.fixed_page_bytes());
        let base = g0.held().max(page);
        // The largest power of two of at most 256 partitions, at most an eighth of the budget in
        // tables at their smallest, and at least 2.
        let fit = (budget / base.saturating_mul(8)).clamp(2, MAX_PARTS);
        let parts = 1usize << fit.ilog2();
        let reserve = parts.saturating_mul(base).saturating_add(OUT_RESERVE);
        let settle_limit =
            budget.saturating_sub(OUT_RESERVE.saturating_add(page.saturating_mul(2)));
        let limit = budget.saturating_sub(reserve);
        let env = Env {
            key_types: key_types.into(),
            key_cols: key_cols.into(),
            aggs: aggs.into(),
            types: types.into(),
            used: used.into(),
            ordinal,
            budget,
            limit,
            settle_limit,
            page,
            rpp: g0.store.rows_per_page(),
            parts,
            distinct: aggs.iter().filter(|a| a.op == AggOp::CountDistinct).count(),
            extremes: aggs
                .iter()
                .filter(|a| matches!(a.op, AggOp::Min | AggOp::Max))
                .filter(|a| {
                    !matches!(
                        a.ty,
                        DataType::Int64 | DataType::Float64 | DataType::Timestamp
                    )
                })
                .count(),
        };
        let mut sel = SelectionVector::new_flat(0);
        sel.set_indices(&[0; CAP]);
        let mut fsub = Vec::with_capacity(aggs.len());
        for _ in aggs {
            fsub.push(room(mem, CAP)?);
        }
        let sc = Route {
            hashes: sized(mem, CAP, 0)?,
            arrival: sized(mem, CAP, 0)?,
            dest: sized(mem, CAP, 0)?,
            fmask: sized(mem, CAP, 0)?,
            order: room(mem, CAP)?,
            sub: room(mem, CAP)?,
            fsub: fsub.into(),
            sel,
        };
        probe.release(mem, &sagax_core::MemorySpillStore::new())?;
        Ok(Self {
            env,
            g0: Some(g0),
            g0_rows: None,
            g0_extra: Vec::new(),
            parts: Vec::new(),
            spilled: false,
            rows_seen: 0,
            sc,
            merge: None,
            passes: 0,
        })
    }

    pub(super) fn g0_mut(&mut self) -> Result<&mut GroupTable> {
        self.g0
            .as_mut()
            .ok_or_else(|| bad("a first table that was moved"))
    }

    /// Whether the table spilled.
    #[cfg(test)]
    pub(crate) fn spilled(&self) -> bool {
        self.spilled
    }

    /// Bytes of pages, directories and streams in memory.
    pub(crate) fn held(&self) -> usize {
        self.g0.iter().map(GroupTable::held).sum::<usize>()
            + self.g0_rows.iter().map(RowStream::held).sum::<usize>()
            + self
                .parts
                .iter()
                .map(|p| {
                    p.table.iter().map(GroupTable::held).sum::<usize>()
                        + p.rows.iter().map(RowStream::held).sum::<usize>()
                })
                .sum::<usize>()
    }

    /// Whether the ledger grants `bytes` more right now.
    fn ledger_grants(mem: &RunMemory, bytes: usize) -> bool {
        mem.would_fit(bytes)
    }

    /// Fold the selected rows of `chunk` in. As [`GroupTable::update`].
    ///
    /// # Safety
    /// As [`GroupTable::update`].
    pub(crate) unsafe fn update(
        &mut self,
        chunk: &mut DataChunk,
        filters: &[Option<&[u16]>],
        cx: &mut GroupCx<'_>,
    ) -> Result<()> {
        if filters.len() != self.env.aggs.len() {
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
        self.hash_rows(chunk, n, limit, cx)?;
        for p in 0..n {
            let row = usize::from(chunk.selection.get(p));
            set(&mut self.sc.arrival, row, self.rows_seen + p as u64)?;
        }
        self.rows_seen += n as u64;
        if !self.spilled {
            let bound = self.env.bound(chunk, n, 1, self.dir_growth(n));
            let held = self.held();
            if held.saturating_add(bound) <= self.env.limit && Self::ledger_grants(cx.mem, bound) {
                let Self { g0, sc, .. } = self;
                let given = Given {
                    hashes: sc.hashes.as_slice(),
                    arrival: sc.arrival.as_slice(),
                };
                let g0 = g0
                    .as_mut()
                    .ok_or_else(|| bad("a first table that was moved"))?;
                // SAFETY: forwarded from this function's contract.
                return unsafe { g0.update_with(chunk, filters, cx, Some(given)) };
            }
            self.spill_first(cx)?;
        }
        // SAFETY: as above.
        unsafe { self.route(chunk, filters, n, cx) }
    }

    fn dir_growth(&self, n: usize) -> usize {
        self.g0
            .iter()
            .map(|g| g.dir.growth_bytes(n))
            .max()
            .unwrap_or(0)
    }

    /// Hash the selected rows' keys (the one hash 0 of an ungrouped aggregate).
    fn hash_rows(
        &mut self,
        chunk: &DataChunk,
        n: usize,
        limit: usize,
        cx: &GroupCx<'_>,
    ) -> Result<()> {
        let hashes = self
            .sc
            .hashes
            .as_mut_slice()
            .get_mut(..limit)
            .ok_or_else(over)?;
        if self.env.key_cols.is_empty() {
            hashes.fill(0);
            return Ok(());
        }
        if n == 0 {
            return Ok(());
        }
        key_refs(chunk, &self.env.key_cols, |cols| {
            hash_key_columns(cx.simd, cols, chunk.selection.indices(), hashes)
        })
    }

    /// The first spill: G0's pages go to the spill store, its pair directories are given back and
    /// its group directory stays as the filter; the streams and partitions are made.
    fn spill_first(&mut self, cx: &mut GroupCx<'_>) -> Result<()> {
        let g0 = self.g0_mut()?;
        g0.spill_all(cx.mem, cx.spill)?;
        g0.drop_dirs(true, cx.mem)?;
        self.g0_rows = Some(RowStream::new(&self.env.types, &self.env.used)?);
        self.parts = (0..self.env.parts)
            .map(|_| Part {
                table: None,
                rows: None,
                spilled: false,
                extra: Vec::new(),
            })
            .collect();
        self.spilled = true;
        Ok(())
    }

    /// Spill partition `i`: its pages and directory go, and its rows go to a stream from now on.
    pub(super) fn spill_part(&mut self, i: usize, cx: &mut GroupCx<'_>) -> Result<()> {
        let stream = RowStream::new(&self.env.types, &self.env.used)?;
        let part = self.parts.get_mut(i).ok_or_else(over)?;
        if let Some(t) = part.table.as_mut() {
            t.spill_all(cx.mem, cx.spill)?;
            t.drop_dirs(false, cx.mem)?;
        }
        part.rows = Some(stream);
        part.spilled = true;
        Ok(())
    }

    /// The resident partition holding the most bytes.
    fn largest_resident(&self) -> Option<usize> {
        self.parts
            .iter()
            .enumerate()
            .filter(|(_, p)| !p.spilled && p.table.is_some())
            .max_by_key(|(_, p)| p.table.as_ref().map_or(0, GroupTable::held))
            .map(|(i, _)| i)
    }

    /// Route the chunk after the first spill: to G0's stream, a resident partition or a
    /// partition's stream, in arrival order within each.
    ///
    /// # Safety
    /// As [`GroupTable::update`].
    unsafe fn route(
        &mut self,
        chunk: &mut DataChunk,
        filters: &[Option<&[u16]>],
        n: usize,
        cx: &mut GroupCx<'_>,
    ) -> Result<()> {
        self.assign(chunk, filters, n)?;
        let dests = self
            .sc
            .order
            .as_slice()
            .iter()
            .map(|o| o >> 16)
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        let bound = self.env.bound(chunk, n, dests, self.dir_growth(n));
        while self.held().saturating_add(bound) > self.env.limit
            || !Self::ledger_grants(cx.mem, bound)
        {
            let Some(i) = self.largest_resident() else {
                return Err(out_of_budget());
            };
            self.spill_part(i, cx)?;
        }
        let mut i = 0;
        while let Some(&head) = self.sc.order.as_slice().get(i) {
            let d = (head >> 16) as usize;
            self.sc.sub.clear();
            while let Some(&x) = self.sc.order.as_slice().get(i)
                && (x >> 16) as usize == d
            {
                put(&mut self.sc.sub, (x & 0xffff) as u16)?;
                i += 1;
            }
            // SAFETY: forwarded from this function's contract.
            unsafe { self.send(d, chunk, filters, cx)? };
        }
        Ok(())
    }

    /// Give each selected row its destination and filter mask, and order the rows by
    /// (destination, row).
    fn assign(&mut self, chunk: &DataChunk, filters: &[Option<&[u16]>], n: usize) -> Result<()> {
        let parts = self.env.parts;
        let grouped = !self.env.key_cols.is_empty();
        let Self { g0, sc, .. } = self;
        let g0 = g0
            .as_ref()
            .ok_or_else(|| bad("a first table that was moved"))?;
        sc.order.clear();
        for p in 0..n {
            let row = usize::from(chunk.selection.get(p));
            let h = at_slice(sc.hashes.as_slice(), row)?;
            let d = if !grouped || g0.dir.has_hash(h)? {
                0
            } else {
                1 + ((h >> 32) as usize & (parts - 1))
            };
            set(&mut sc.dest, row, d as u16)?;
            set(&mut sc.fmask, row, 0)?;
            put(&mut sc.order, ((d as u64) << 16) | row as u64)?;
        }
        for (k, f) in filters.iter().enumerate() {
            match f {
                None => {
                    for p in 0..n {
                        let row = usize::from(chunk.selection.get(p));
                        *sc.fmask.as_mut_slice().get_mut(row).ok_or_else(over)? |= 1 << k;
                    }
                }
                Some(list) => {
                    for &row in list.iter() {
                        *sc.fmask
                            .as_mut_slice()
                            .get_mut(usize::from(row))
                            .ok_or_else(over)? |= 1 << k;
                    }
                }
            }
        }
        sc.order.as_mut_slice().sort_unstable();
        Ok(())
    }

    /// Send the rows in `sub` to destination `d`.
    ///
    /// # Safety
    /// As [`GroupTable::update`].
    unsafe fn send(
        &mut self,
        d: usize,
        chunk: &mut DataChunk,
        filters: &[Option<&[u16]>],
        cx: &mut GroupCx<'_>,
    ) -> Result<()> {
        let Self {
            env,
            g0_rows,
            parts,
            sc,
            ..
        } = self;
        let Route {
            hashes,
            arrival,
            fmask,
            sub,
            fsub,
            sel,
            ..
        } = sc;
        sel.set_indices(sub.as_slice());
        std::mem::swap(&mut chunk.selection, sel);
        let res = (|| -> Result<()> {
            let part = match d {
                0 => None,
                _ => Some(parts.get_mut(d - 1).ok_or_else(over)?),
            };
            let stream = match part {
                None => Some(
                    g0_rows
                        .as_mut()
                        .ok_or_else(|| bad("a stream that was not made"))?,
                ),
                Some(p) if p.spilled => p.rows.as_mut(),
                Some(_) => None,
            };
            if let Some(s) = stream {
                // SAFETY: forwarded from this function's contract.
                return unsafe {
                    s.push(
                        chunk,
                        arrival.as_slice(),
                        fmask.as_slice(),
                        cx.mem,
                        cx.spill,
                    )
                };
            }
            let part = parts.get_mut(d - 1).ok_or_else(over)?;
            if part.table.is_none() {
                part.table = Some(env.table(cx.dialect, cx.mem)?);
            }
            let table = part.table.as_mut().ok_or_else(over)?;
            let mut fl: [Option<&[u16]>; MAX_AGGS] = [None; MAX_AGGS];
            for (k, f) in filters.iter().enumerate() {
                if let Some(list) = f {
                    intersect(list, sub.as_slice(), fsub.get_mut(k).ok_or_else(over)?)?;
                }
            }
            for ((k, f), slot) in filters.iter().enumerate().zip(fsub.iter()) {
                if f.is_some() {
                    *fl.get_mut(k).ok_or_else(over)? = Some(slot.as_slice());
                }
            }
            let given = Given {
                hashes: hashes.as_slice(),
                arrival: arrival.as_slice(),
            };
            // SAFETY: forwarded from this function's contract.
            unsafe {
                table.update_with(
                    chunk,
                    fl.get(..filters.len()).ok_or_else(over)?,
                    cx,
                    Some(given),
                )
            }
        })();
        std::mem::swap(&mut chunk.selection, sel);
        res
    }

    /// Emit the next groups, in arrival order. The first call after a spill settles every row
    /// kept aside. As [`GroupTable::finalize_next`].
    pub(crate) fn finalize_next(
        &mut self,
        out: &mut DataChunk,
        budget: &mut usize,
        cx: &mut GroupCx<'_>,
    ) -> Result<Finalize> {
        if !self.spilled {
            return self.g0_mut()?.finalize_next(out, budget, cx);
        }
        if self.merge.is_none() {
            self.settle(cx)?;
            self.begin_merge(cx)?;
        }
        self.merge_next(out, budget, cx)
    }

    /// Give everything back.
    pub(crate) fn release(mut self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        if let Some(m) = self.merge.take() {
            m.release(mem, spill)?;
        }
        if let Some(g) = self.g0.take() {
            g.release(mem, spill)?;
        }
        if let Some(s) = self.g0_rows.take() {
            s.release(mem, spill)?;
        }
        for t in self.g0_extra.drain(..) {
            t.release(mem, spill)?;
        }
        for p in self.parts.drain(..) {
            if let Some(t) = p.table {
                t.release(mem, spill)?;
            }
            if let Some(s) = p.rows {
                s.release(mem, spill)?;
            }
            for t in p.extra {
                t.release(mem, spill)?;
            }
        }
        let Route {
            hashes,
            arrival,
            dest,
            fmask,
            order,
            sub,
            fsub,
            ..
        } = self.sc;
        mem.release_vec(hashes)?;
        mem.release_vec(arrival)?;
        mem.release_vec(dest)?;
        mem.release_vec(fmask)?;
        mem.release_vec(order)?;
        mem.release_vec(sub)?;
        for v in fsub.into_vec() {
            mem.release_vec(v)?;
        }
        Ok(())
    }
}

impl GroupTable {
    /// Bytes of pages and directories in memory, the pair tables' included.
    pub(super) fn held(&self) -> usize {
        self.store.held()
            + self.dir.bytes()
            + self.pairs.iter().flatten().map(|p| p.held()).sum::<usize>()
    }

    /// Write every page in memory to the spill store, the pair tables' included.
    pub(super) fn spill_all(&mut self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        for p in 0..self.store.page_count() {
            if self.store.is_resident(p) {
                self.store.spill_page(p, mem, spill)?;
            }
        }
        for p in self.pairs.iter_mut().flatten() {
            p.spill_all(mem, spill)?;
        }
        Ok(())
    }

    /// Give the directories back (the group directory only when `keep_group_dir` is false). They
    /// are rebuilt from the groups' stored hashes by [`GroupTable::read_all`].
    pub(super) fn drop_dirs(&mut self, keep_group_dir: bool, mem: &mut RunMemory) -> Result<()> {
        if !keep_group_dir {
            std::mem::replace(&mut self.dir, Directory::dropped()).release(mem)?;
        }
        for p in self.pairs.iter_mut().flatten() {
            p.drop_dirs(false, mem)?;
        }
        Ok(())
    }

    /// Bring every page back and rebuild the directories that were given back.
    pub(super) fn read_all(&mut self, mem: &mut RunMemory, spill: &dyn SpillStore) -> Result<()> {
        for p in 0..self.store.page_count() {
            self.store.read_page(p, mem, spill)?;
        }
        if !self.key_cols.is_empty() && self.dir.bytes() == 0 {
            self.rebuild_dir(mem)?;
        }
        for p in self.pairs.iter_mut().flatten() {
            p.read_all(mem, spill)?;
        }
        Ok(())
    }

    fn rebuild_dir(&mut self, mem: &mut RunMemory) -> Result<()> {
        let mut dir = Directory::new(mem)?;
        for page in 0..self.store.page_count() {
            let head = self.store.region(page, self.head_col)?;
            for (slot, w) in head
                .as_chunks::<{ super::HEAD_WIDTH }>()
                .0
                .iter()
                .enumerate()
            {
                let hash = w
                    .get(..8)
                    .and_then(|b| <[u8; 8]>::try_from(b).ok())
                    .map(u64::from_le_bytes)
                    .ok_or_else(over)?;
                dir.advance(1, mem)?;
                dir.insert(hash, addr_bits(RowAddr::new(page, slot as u16)) + 1, mem)?;
            }
        }
        dir.finish(mem)?;
        std::mem::replace(&mut self.dir, dir).release(mem)
    }

    /// The rows of `rows` (selected rows of `chunk`, increasing) whose group is in the table,
    /// into `hits`: the table's directory must be in memory. An ungrouped table's one group holds
    /// every row.
    pub(super) fn probe(
        &self,
        chunk: &DataChunk,
        hashes: &[u64],
        rows: &[u16],
        hits: &mut ChargedVec<u16>,
    ) -> Result<()> {
        hits.clear();
        if self.key_cols.is_empty() {
            for &r in rows {
                put(hits, r)?;
            }
            return Ok(());
        }
        key_refs(chunk, &self.key_cols, |cols| {
            for &row in rows {
                let h = at_slice(hashes, usize::from(row))?;
                let found = self.dir.find(h, &mut |bits| {
                    // SAFETY: the caller keeps the chunk's views live.
                    unsafe { eq_store(&self.store, cols, usize::from(row), addr_of(bits - 1)) }
                })?;
                if found.is_some() {
                    put(hits, row)?;
                }
            }
            Ok(())
        })
    }

    /// Whether an update of rows that hit existing groups can still grow the table: a pair table
    /// or a bytes extreme may.
    pub(super) fn hits_grow(&self) -> bool {
        self.pairs.iter().any(Option::is_some)
            || self
                .aggs
                .iter()
                .any(|a| a.width == sagax_data::kept::EXTREME_WIDTH)
    }
}
