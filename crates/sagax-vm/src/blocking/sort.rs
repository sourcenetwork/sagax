//! Blocking external sort (`ExternalSort`), streaming k-way merge (`SortMergeCursor`),
//! and ledger-accounted bounded top-k (`BoundedTopK`).

use core::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::Arc;

use crate::handle::Shared;

use sagax_core::{Ledger, RankKind, Result, ScalarValue, SpillHandle, SpillStore, UnlimitedLedger};

use super::{KeyedRow, deserialize_keyed_row, read_u32, row_approx_bytes, serialize_keyed_row};

const SPILL_READ_CHUNK: usize = 256 * 1024;

/// External sorter supporting `Ledger` accounting, `SpillStore` k-way merge,
/// full-key tiebreaking over prefixed sort keys, and streaming `prefix_sorted_len` group flushes.
pub struct ExternalSort<'l> {
    ledger: Shared<'l, dyn Ledger>,
    spill: Shared<'l, dyn SpillStore>,
    soft_budget_bytes: usize,
    held_bytes: usize,
    peak_held_bytes: usize,
    spill_bytes: u64,
    rows: Vec<KeyedRow>,
    spilled_runs: Vec<SpillHandle>,
    has_prefix_groups: bool,
    last_prefix: Option<Vec<u8>>,
    completed_groups: VecDeque<Vec<ScalarValue>>,
}

impl<'l> ExternalSort<'l> {
    /// Create a new external sorter charging every buffered row to `ledger`.
    pub fn new(
        ledger: Shared<'l, dyn Ledger>,
        spill: Shared<'l, dyn SpillStore>,
        soft_budget_bytes: usize,
    ) -> Self {
        Self {
            ledger,
            spill,
            soft_budget_bytes: soft_budget_bytes.max(1024),
            held_bytes: 0,
            peak_held_bytes: 0,
            spill_bytes: 0,
            rows: Vec::new(),
            spilled_runs: Vec::new(),
            has_prefix_groups: false,
            last_prefix: None,
            completed_groups: VecDeque::new(),
        }
    }

    /// Enable streaming group sorting when leading `prefix_sorted_len` keys are already ordered.
    pub fn with_prefix_sorted_len(mut self, prefix_sorted_len: u16) -> Self {
        self.has_prefix_groups = prefix_sorted_len > 0 && self.spilled_runs.is_empty();
        self
    }

    fn reserve_bytes(&mut self, bytes: usize) -> Result<()> {
        if self.held_bytes + bytes > self.soft_budget_bytes && !self.rows.is_empty() {
            self.spill_current_run()?;
        }
        if self.ledger.try_reserve(bytes).is_err() {
            if !self.rows.is_empty() {
                self.spill_current_run()?;
            }
            self.ledger.try_reserve(bytes)?;
        }
        self.held_bytes += bytes;
        if self.held_bytes > self.peak_held_bytes {
            self.peak_held_bytes = self.held_bytes;
        }
        Ok(())
    }

    /// Push a row with its encoded sort key, spilling a sorted run if budget is reached.
    pub fn push(&mut self, sort_key: Vec<u8>, row: Vec<ScalarValue>) -> Result<()> {
        self.push_full(&[], sort_key, Vec::new(), row)
    }

    /// Push a row with optional upstream-ordered `prefix_key`, prefixed `sort_key`, and full `tie_key`.
    pub fn push_full(
        &mut self,
        prefix_key: &[u8],
        sort_key: Vec<u8>,
        tie_key: Vec<u8>,
        row: Vec<ScalarValue>,
    ) -> Result<()> {
        if self.has_prefix_groups {
            if let Some(prev) = &self.last_prefix
                && prev.as_slice() != prefix_key
            {
                self.flush_prefix_group()?;
            }
            if self.last_prefix.as_deref() != Some(prefix_key) {
                self.last_prefix = Some(prefix_key.to_vec());
            }
        }
        let need = row_approx_bytes(&row) + sort_key.len() + tie_key.len() + 24;
        self.reserve_bytes(need)?;
        self.rows.push(KeyedRow {
            sort_key,
            tie_key,
            row,
        });
        Ok(())
    }

    fn flush_prefix_group(&mut self) -> Result<()> {
        if self.rows.is_empty() {
            return Ok(());
        }
        if !self.spilled_runs.is_empty() {
            // Once spilled, fall back cleanly to global run merge for this boundary.
            return self.spill_current_run();
        }
        self.rows.sort_unstable_by(KeyedRow::cmp_key);
        for kr in self.rows.drain(..) {
            self.completed_groups.push_back(kr.row);
        }
        Ok(())
    }

    /// Drain ready rows already sorted in earlier prefix groups (returns empty if none).
    pub fn take_ready_prefix_rows(&mut self) -> Vec<Vec<ScalarValue>> {
        if self.completed_groups.is_empty() || !self.spilled_runs.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.completed_groups.len());
        while let Some(r) = self.completed_groups.pop_front() {
            let b = row_approx_bytes(&r) + 24;
            let rel = b.min(self.held_bytes);
            if rel > 0 {
                self.ledger.release(rel);
                self.held_bytes -= rel;
            }
            out.push(r);
        }
        out
    }

    fn spill_current_run(&mut self) -> Result<()> {
        self.has_prefix_groups = false;
        self.rows.sort_unstable_by(KeyedRow::cmp_key);
        let mut buf = Vec::new();
        for kr in &self.rows {
            serialize_keyed_row(kr, &mut buf);
        }
        let handle = self.spill.create_spill()?;
        self.spill.write_spill(handle, &buf)?;
        self.spill_bytes = self.spill_bytes.saturating_add(buf.len() as u64);
        self.spilled_runs.push(handle);
        self.rows.clear();
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
        Ok(())
    }

    /// Total bytes written to [`SpillStore`] during this sort.
    pub fn spill_bytes(&self) -> u64 {
        self.spill_bytes
    }

    /// Peak reserved bytes charged to [`Ledger`].
    pub fn peak_held_bytes(&self) -> usize {
        self.peak_held_bytes
    }

    /// Convert this sorter into a streaming k-way merge cursor releasing memory gradually.
    pub fn into_cursor(mut self) -> Result<SortMergeCursor<'l>> {
        if self.has_prefix_groups && self.spilled_runs.is_empty() {
            self.flush_prefix_group()?;
        } else {
            self.rows.sort_unstable_by(KeyedRow::cmp_key);
        }

        let spill_bytes = self.spill_bytes;
        let peak_held_bytes = self.peak_held_bytes;
        let ledger = self.ledger.clone();
        let spill = self.spill.clone();
        let held_bytes = core::mem::take(&mut self.held_bytes);
        let completed_groups = core::mem::take(&mut self.completed_groups);
        let in_mem = core::mem::take(&mut self.rows);
        let handles = core::mem::take(&mut self.spilled_runs);

        if handles.is_empty() {
            return Ok(SortMergeCursor {
                ledger,
                held_bytes,
                spill_bytes,
                peak_held_bytes,
                prefix_ready: completed_groups,
                in_mem_only: Some(in_mem.into_iter()),
                streams: Vec::new(),
                heap: BinaryHeap::new(),
                skip: 0,
            });
        }

        let mut streams: Vec<RunStream> = Vec::with_capacity(handles.len() + 2);
        if !completed_groups.is_empty() {
            // Unreached when handles is empty, kept defensive.
            let rem: Vec<KeyedRow> = completed_groups
                .into_iter()
                .map(|row| KeyedRow {
                    sort_key: Vec::new(),
                    tie_key: Vec::new(),
                    row,
                })
                .collect();
            streams.push(RunStream::Memory(rem.into_iter()));
        }
        if !in_mem.is_empty() {
            streams.push(RunStream::Memory(in_mem.into_iter()));
        }
        for h in handles {
            streams.push(RunStream::Spill(SpillRunReader::new(spill.clone(), h)));
        }

        let mut heap = BinaryHeap::with_capacity(streams.len());
        for (idx, st) in streams.iter_mut().enumerate() {
            if let Some(first) = st.next_row()? {
                heap.push(MergeEntry {
                    kr: first,
                    stream_idx: idx,
                });
            }
        }
        Ok(SortMergeCursor {
            ledger,
            held_bytes,
            spill_bytes,
            peak_held_bytes,
            prefix_ready: VecDeque::new(),
            in_mem_only: None,
            streams,
            heap,
            skip: 0,
        })
    }

    /// Sort all rows (merging spilled runs if any) and return all ordered output rows.
    pub fn finish(self) -> Result<Vec<Vec<ScalarValue>>> {
        let mut cursor = self.into_cursor()?;
        let mut all = Vec::new();
        while !cursor.next_batch(usize::MAX, &mut all)?.0 {}
        Ok(all)
    }
}

impl Drop for ExternalSort<'_> {
    fn drop(&mut self) {
        for h in self.spilled_runs.drain(..) {
            self.spill.drop_spill(h);
        }
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}

struct SpillRunReader<'l> {
    spill: Shared<'l, dyn SpillStore>,
    handle: Option<SpillHandle>,
    offset: u64,
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
}

impl<'l> SpillRunReader<'l> {
    fn new(spill: Shared<'l, dyn SpillStore>, handle: SpillHandle) -> Self {
        Self {
            spill,
            handle: Some(handle),
            offset: 0,
            buf: Vec::new(),
            pos: 0,
            eof: false,
        }
    }

    fn fill_until(&mut self, needed: usize) -> Result<bool> {
        while self.buf.len().saturating_sub(self.pos) < needed {
            if self.eof {
                return Ok(false);
            }
            if self.pos > 0 {
                self.buf.drain(..self.pos);
                self.pos = 0;
            }
            let Some(h) = self.handle else {
                self.eof = true;
                return Ok(false);
            };
            let chunk = self.spill.read_spill(h, self.offset, SPILL_READ_CHUNK)?;
            if chunk.is_empty() {
                self.eof = true;
                self.spill.drop_spill(h);
                self.handle = None;
                return Ok(self.buf.len() >= needed);
            }
            self.offset += chunk.len() as u64;
            self.buf.extend_from_slice(&chunk);
        }
        Ok(true)
    }

    fn next_row(&mut self) -> Result<Option<KeyedRow>> {
        if !self.fill_until(4)? {
            return Ok(None);
        }
        let mut tmp_pos = self.pos;
        let payload_len = read_u32(&self.buf, &mut tmp_pos)? as usize;
        if !self.fill_until(4 + payload_len)? {
            return Ok(None);
        }
        let kr = deserialize_keyed_row(&self.buf, &mut self.pos)?;
        Ok(Some(kr))
    }
}

impl Drop for SpillRunReader<'_> {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            self.spill.drop_spill(h);
        }
    }
}

enum RunStream<'l> {
    Memory(std::vec::IntoIter<KeyedRow>),
    Spill(SpillRunReader<'l>),
}

impl<'l> RunStream<'l> {
    fn next_row(&mut self) -> Result<Option<KeyedRow>> {
        match self {
            Self::Memory(it) => Ok(it.next()),
            Self::Spill(reader) => reader.next_row(),
        }
    }
}

struct MergeEntry {
    kr: KeyedRow,
    stream_idx: usize,
}

impl PartialEq for MergeEntry {
    fn eq(&self, other: &Self) -> bool {
        self.kr.cmp_key(&other.kr) == Ordering::Equal
    }
}
impl Eq for MergeEntry {}
impl PartialOrd for MergeEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MergeEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other.kr.cmp_key(&self.kr)
    }
}

/// Incremental resumable cursor yielding sorted rows in bounded batches.
pub struct SortMergeCursor<'l> {
    ledger: Shared<'l, dyn Ledger>,
    held_bytes: usize,
    spill_bytes: u64,
    peak_held_bytes: usize,
    prefix_ready: VecDeque<Vec<ScalarValue>>,
    in_mem_only: Option<std::vec::IntoIter<KeyedRow>>,
    streams: Vec<RunStream<'l>>,
    heap: BinaryHeap<MergeEntry>,
    skip: usize,
}

impl<'l> SortMergeCursor<'l> {
    /// Drop the first `rows` sorted rows instead of emitting them (an `OFFSET`).
    pub fn with_skip(mut self, rows: usize) -> Self {
        self.skip = rows;
        self
    }

    fn emit(&mut self, row: Vec<ScalarValue>, out: &mut Vec<Vec<ScalarValue>>, worked: &mut usize) {
        *worked += 1;
        if self.skip > 0 {
            self.skip -= 1;
        } else {
            out.push(row);
        }
    }

    /// Total spill bytes produced during sorting.
    pub fn spill_bytes(&self) -> u64 {
        self.spill_bytes
    }

    /// Peak ledger reservation observed during sorting.
    pub fn peak_held_bytes(&self) -> usize {
        self.peak_held_bytes
    }

    /// Pop up to `budget_rows` sorted rows, kept or skipped by the offset, into `out`. Returns
    /// whether the cursor is exhausted and the rows read back, kept or skipped.
    pub fn next_batch(
        &mut self,
        budget_rows: usize,
        out: &mut Vec<Vec<ScalarValue>>,
    ) -> Result<(bool, usize)> {
        let mut worked = 0usize;
        while worked < budget_rows {
            if let Some(row) = self.prefix_ready.pop_front() {
                self.emit(row, out, &mut worked);
                continue;
            }
            if let Some(it) = &mut self.in_mem_only {
                if let Some(kr) = it.next() {
                    self.emit(kr.row, out, &mut worked);
                    continue;
                }
                self.in_mem_only = None;
                self.release_held();
                return Ok((true, worked));
            }
            let Some(top) = self.heap.pop() else {
                self.release_held();
                return Ok((true, worked));
            };
            let s_idx = top.stream_idx;
            self.emit(top.kr.row, out, &mut worked);
            if let Some(next) = self.streams[s_idx].next_row()? {
                self.heap.push(MergeEntry {
                    kr: next,
                    stream_idx: s_idx,
                });
            }
        }
        Ok((false, worked))
    }

    fn release_held(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}

impl Drop for SortMergeCursor<'_> {
    fn drop(&mut self) {
        self.release_held();
    }
}

/// Bounded top-k sort holding at most `limit + offset` rows in a max-heap, charged to [`Ledger`].
pub struct BoundedTopK<'l> {
    cap: usize,
    offset: usize,
    heap: BinaryHeap<TopKEntry>,
    seq: u64,
    ledger: Shared<'l, dyn Ledger>,
    held_bytes: usize,
    peak_held_bytes: usize,
}

#[derive(Clone, Debug)]
struct TopKEntry {
    sort_key: Vec<u8>,
    tie_key: Vec<u8>,
    seq: u64,
    approx_bytes: usize,
    row: Vec<ScalarValue>,
    /// Rank of `sort_key` and its kind, when the entry came through `push_ranked`.
    rank: StoredRank,
}

/// A rank as 9 bytes: the low 64 bits plus one tag byte (kind in bits 2.., class in bits 0..2),
/// so an entry stays at 8-byte alignment instead of the 16 a `u128` forces. Tag 0 means no rank.
#[derive(Clone, Copy, Debug)]
struct StoredRank {
    word: u64,
    tag: u8,
}

impl StoredRank {
    const NONE: Self = Self { word: 0, tag: 0 };

    fn new(kind: RankKind, rank: u128) -> Self {
        Self {
            word: rank as u64,
            tag: ((kind as u8 + 1) << 2) | (rank >> 64) as u8,
        }
    }

    /// The rank, when it was stored for `kind`.
    #[inline]
    fn of(self, kind: RankKind) -> Option<u128> {
        (self.tag >> 2 == kind as u8 + 1)
            .then(|| (u128::from(self.tag & 3) << 64) | u128::from(self.word))
    }
}

/// What a caller holding the rank of a candidate key may do, from [`BoundedTopK::gate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopKGate {
    /// The heap has room: every row is admitted.
    Open,
    /// The heap is full and its worst key carries a rank of the asked kind: a row is admitted
    /// only when its rank is strictly below this one.
    Below(u128),
    /// The heap is full and its worst key has no rank of the asked kind: the caller compares
    /// encoded keys with [`BoundedTopK::would_accept`].
    ByKey,
}

impl PartialEq for TopKEntry {
    fn eq(&self, other: &Self) -> bool {
        self.sort_key == other.sort_key && self.tie_key == other.tie_key && self.seq == other.seq
    }
}
impl Eq for TopKEntry {}
impl PartialOrd for TopKEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TopKEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort_key
            .cmp(&other.sort_key)
            .then_with(|| self.tie_key.cmp(&other.tie_key))
            .then_with(|| self.seq.cmp(&other.seq))
    }
}

impl<'l> BoundedTopK<'l> {
    /// Create a bounded top-k heap using `UnlimitedLedger`.
    pub fn new(limit: usize, offset: usize) -> Self {
        Self::new_with_ledger(
            limit,
            offset,
            Shared::owned(Arc::new(UnlimitedLedger::new())),
        )
    }

    /// Create a bounded top-k heap keeping `limit` rows after `offset`, charged to `ledger`.
    pub fn new_with_ledger(limit: usize, offset: usize, ledger: Shared<'l, dyn Ledger>) -> Self {
        let cap = limit.saturating_add(offset);
        Self {
            cap,
            offset,
            heap: BinaryHeap::with_capacity(cap.min(4096) + 1),
            seq: 0,
            ledger,
            held_bytes: 0,
            peak_held_bytes: 0,
        }
    }

    /// Return `true` if a row with `(sort_key, tie_key)` would be admitted into this bounded heap.
    #[inline]
    pub fn would_accept(&self, sort_key: &[u8], tie_key: &[u8]) -> bool {
        if self.cap == 0 {
            return false;
        }
        if self.heap.len() < self.cap {
            return true;
        }
        self.heap.peek().is_some_and(|worst| {
            (sort_key, tie_key) < (worst.sort_key.as_slice(), worst.tie_key.as_slice())
        })
    }

    /// Peak reserved bytes charged to [`Ledger`].
    pub fn peak_held_bytes(&self) -> usize {
        self.peak_held_bytes
    }

    /// Offer one row with its normalized sort key (compatibility wrapper).
    pub fn push(&mut self, sort_key: Vec<u8>, row: Vec<ScalarValue>) -> Result<()> {
        self.push_full(sort_key, Vec::new(), row)
    }

    /// Offer one row with optional prefix-tiebreak key.
    pub fn push_full(
        &mut self,
        sort_key: Vec<u8>,
        tie_key: Vec<u8>,
        row: Vec<ScalarValue>,
    ) -> Result<()> {
        self.push_entry(StoredRank::NONE, sort_key, tie_key, row)
    }

    /// [`BoundedTopK::push_full`] that also records the rank of `sort_key` for `kind`, so
    /// [`BoundedTopK::gate`] can later admit rows by rank. The rank must order as the key does.
    pub fn push_ranked(
        &mut self,
        kind: RankKind,
        rank: u128,
        sort_key: Vec<u8>,
        tie_key: Vec<u8>,
        row: Vec<ScalarValue>,
    ) -> Result<()> {
        self.push_entry(StoredRank::new(kind, rank), sort_key, tie_key, row)
    }

    /// How rows of `kind` are admitted now. With a zero cap nothing is admitted.
    ///
    /// Comparing only with the worst entry is enough: the candidate and the worst entry have
    /// the same kind, so their ranks order as their keys do, and no other entry takes part in
    /// the admission test.
    #[inline]
    pub fn gate(&self, kind: RankKind) -> TopKGate {
        if self.cap == 0 {
            return TopKGate::Below(0);
        }
        if self.heap.len() < self.cap {
            return TopKGate::Open;
        }
        match self.heap.peek().and_then(|w| w.rank.of(kind)) {
            Some(r) => TopKGate::Below(r),
            None => TopKGate::ByKey,
        }
    }

    fn push_entry(
        &mut self,
        rank: StoredRank,
        sort_key: Vec<u8>,
        tie_key: Vec<u8>,
        row: Vec<ScalarValue>,
    ) -> Result<()> {
        if self.cap == 0 {
            return Ok(());
        }
        let seq = self.seq;
        self.seq += 1;
        let approx_bytes = row_approx_bytes(&row) + sort_key.len() + tie_key.len() + 24;
        if self.heap.len() < self.cap {
            self.ledger.try_reserve(approx_bytes)?;
            self.held_bytes += approx_bytes;
            if self.held_bytes > self.peak_held_bytes {
                self.peak_held_bytes = self.held_bytes;
            }
            self.heap.push(TopKEntry {
                sort_key,
                tie_key,
                seq,
                approx_bytes,
                row,
                rank,
            });
        } else if let Some(worst) = self.heap.peek()
            && (sort_key.as_slice(), tie_key.as_slice())
                < (worst.sort_key.as_slice(), worst.tie_key.as_slice())
        {
            if let Some(evicted) = self.heap.pop() {
                let rel = evicted.approx_bytes.min(self.held_bytes);
                if rel > 0 {
                    self.ledger.release(rel);
                    self.held_bytes -= rel;
                }
            }
            self.ledger.try_reserve(approx_bytes)?;
            self.held_bytes += approx_bytes;
            if self.held_bytes > self.peak_held_bytes {
                self.peak_held_bytes = self.held_bytes;
            }
            self.heap.push(TopKEntry {
                sort_key,
                tie_key,
                seq,
                approx_bytes,
                row,
                rank,
            });
        }
        Ok(())
    }

    /// Drain sorted rows skipping `offset`.
    pub fn finish(mut self) -> Vec<Vec<ScalarValue>> {
        let mut items = core::mem::take(&mut self.heap).into_sorted_vec();
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
        if self.offset >= items.len() {
            return Vec::new();
        }
        items.drain(0..self.offset);
        items.into_iter().map(|e| e.row).collect()
    }
}

impl Drop for BoundedTopK<'_> {
    fn drop(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}

#[cfg(test)]
mod topk_gate_tests {
    use super::*;

    fn push(t: &mut BoundedTopK, kind: RankKind, rank: u64) {
        let row = vec![ScalarValue::Int64(rank as i64)];
        t.push_ranked(
            kind,
            u128::from(rank),
            rank.to_be_bytes().to_vec(),
            Vec::new(),
            row,
        )
        .unwrap();
    }

    #[test]
    fn gate_is_open_until_limit_plus_offset_rows_are_in() {
        let mut t = BoundedTopK::new(2, 1);
        for r in [5, 3] {
            assert_eq!(t.gate(RankKind::Int64), TopKGate::Open);
            push(&mut t, RankKind::Int64, r);
        }
        assert_eq!(t.gate(RankKind::Int64), TopKGate::Open);
        push(&mut t, RankKind::Int64, 4);
        assert_eq!(t.gate(RankKind::Int64), TopKGate::Below(5));
    }

    #[test]
    fn a_stored_rank_round_trips_and_the_entry_stays_small() {
        for kind in [RankKind::Int64, RankKind::Float64, RankKind::Timestamp] {
            for r in [0u128, 1, u128::from(u64::MAX), 1 << 64, (2 << 64) | 7] {
                let s = StoredRank::new(kind, r);
                assert_eq!(s.of(kind), Some(r));
                for other in [RankKind::Int64, RankKind::Float64, RankKind::Timestamp] {
                    assert_eq!(s.of(other).is_some(), other == kind);
                }
            }
        }
        assert_eq!(StoredRank::NONE.of(RankKind::Int64), None);
        assert!(core::mem::size_of::<TopKEntry>() <= 104);
    }

    #[test]
    fn worst_rank_follows_evictions() {
        let mut t = BoundedTopK::new(2, 0);
        push(&mut t, RankKind::Int64, 9);
        push(&mut t, RankKind::Int64, 7);
        assert_eq!(t.gate(RankKind::Int64), TopKGate::Below(9));
        push(&mut t, RankKind::Int64, 1);
        assert_eq!(t.gate(RankKind::Int64), TopKGate::Below(7));
        push(&mut t, RankKind::Int64, 2);
        assert_eq!(t.gate(RankKind::Int64), TopKGate::Below(2));
    }

    #[test]
    fn gate_is_by_key_without_a_rank_of_the_asked_kind() {
        let mut t = BoundedTopK::new(1, 0);
        t.push_full(vec![1], Vec::new(), vec![ScalarValue::Null])
            .unwrap();
        assert_eq!(t.gate(RankKind::Int64), TopKGate::ByKey);
        let mut t = BoundedTopK::new(1, 0);
        push(&mut t, RankKind::Float64, 1);
        assert_eq!(t.gate(RankKind::Int64), TopKGate::ByKey);
        assert_eq!(t.gate(RankKind::Float64), TopKGate::Below(1));
    }

    #[test]
    fn zero_cap_admits_nothing() {
        let t = BoundedTopK::new(0, 0);
        assert_eq!(t.gate(RankKind::Timestamp), TopKGate::Below(0));
        assert!(!t.would_accept(&[0], &[]));
    }

    #[test]
    fn equal_rank_is_rejected_so_the_later_row_loses_a_tie() {
        let mut t = BoundedTopK::new(1, 0);
        push(&mut t, RankKind::Int64, 4);
        let TopKGate::Below(w) = t.gate(RankKind::Int64) else {
            panic!("expected a rank gate");
        };
        assert!(!(u128::from(4u64) < w));
        assert!(!t.would_accept(&4u64.to_be_bytes(), &[]));
        assert!(t.would_accept(&3u64.to_be_bytes(), &[]));
    }
}
