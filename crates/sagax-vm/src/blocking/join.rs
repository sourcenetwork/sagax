//! Blocking hash join, nest join, distinct, set operation, and rank fusion operators.

use core::cmp::Ordering;
use std::sync::Arc;

use rapidhash::{RapidHashMap, RapidHashSet};
use sagax_core::{Ledger, MemorySpillStore, Result, ScalarValue, SpillStore, UnlimitedLedger};
use sagax_plan::SetOpKind;

use super::join_spill::{HashJoinSpiller, JOIN_NUM_PARTS};
use super::{HashableKey, row_approx_bytes};
use crate::state::NativeHooks;

const EMPTY_SLOT: (u8, u32) = (0, u32::MAX);

/// Built-once hash join table storing contiguous rows with a flat open-addressed `(tag, row_idx)`
/// directory and automatic 16-partition Grace-hash spill fallback on tight memory budgets.
pub struct HashJoinTable {
    rows: Vec<Vec<ScalarValue>>,
    keys: Vec<HashableKey>,
    hashes: Vec<u64>,
    slots: Vec<(u8, u32)>,
    mask: usize,
    matched_right: Vec<bool>,
    ledger: Arc<dyn Ledger>,
    spill: Arc<dyn SpillStore>,
    soft_budget: usize,
    held_bytes: usize,
    peak_held_bytes: usize,
    right_width: usize,
    spiller: Option<HashJoinSpiller>,
}

impl HashJoinTable {
    /// Create an unspilled hash join build buffer charging `ledger`.
    pub fn new(ledger: Arc<dyn Ledger>, right_width: usize) -> Self {
        Self::new_with_spill(
            ledger,
            Arc::new(MemorySpillStore::new()),
            usize::MAX,
            right_width,
        )
    }

    /// Create a hash join build buffer supporting partitioned spill above `soft_budget`.
    pub fn new_with_spill(
        ledger: Arc<dyn Ledger>,
        spill: Arc<dyn SpillStore>,
        soft_budget: usize,
        right_width: usize,
    ) -> Self {
        Self {
            rows: Vec::new(),
            keys: Vec::new(),
            hashes: Vec::new(),
            slots: Vec::new(),
            mask: 0,
            matched_right: Vec::new(),
            ledger,
            spill,
            soft_budget: soft_budget.max(4096),
            held_bytes: 0,
            peak_held_bytes: 0,
            right_width,
            spiller: None,
        }
    }

    fn try_reserve(&mut self, bytes: usize) -> Result<bool> {
        if bytes == 0 {
            return Ok(true);
        }
        if self.held_bytes + bytes > self.soft_budget || self.ledger.try_reserve(bytes).is_err() {
            return Ok(false);
        }
        self.held_bytes += bytes;
        if self.held_bytes > self.peak_held_bytes {
            self.peak_held_bytes = self.held_bytes;
        }
        Ok(true)
    }

    fn release_held(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }

    /// Optional native key-hash accelerator for single `i64`/`Timestamp` columns.
    pub fn hash_i64_batch(vals: &[i64], native: &NativeHooks, out: &mut Vec<u64>) -> bool {
        let Some(kf) = native.key_hash else {
            return false;
        };
        if vals.is_empty() {
            out.clear();
            return true;
        }
        let col_ptrs = [vals.as_ptr().cast::<u8>()];
        let valid_ptrs = [core::ptr::null::<u64>()];
        out.resize(vals.len(), 0);
        let rc = unsafe {
            kf(
                native.helpers_ptr,
                col_ptrs.as_ptr(),
                valid_ptrs.as_ptr(),
                vals.len(),
                out.as_mut_ptr(),
            )
        };
        rc == 0
    }

    /// Insert one build-side row with its evaluated key columns.
    pub fn push_build_row(&mut self, key: Vec<ScalarValue>, row: Vec<ScalarValue>) -> Result<()> {
        let h = hash_key_slice(&key);
        self.push_build_row_with_hash(key, h, row)
    }

    /// Insert one build-side row with a precomputed hash.
    pub fn push_build_row_with_hash(
        &mut self,
        key: Vec<ScalarValue>,
        h: u64,
        row: Vec<ScalarValue>,
    ) -> Result<()> {
        if let Some(sp) = &mut self.spiller {
            return sp.spill_build_row(h, &key, &row);
        }
        let charge = row_approx_bytes(&row) + 40;
        if !self.try_reserve(charge)? {
            self.transition_to_spill()?;
            return self
                .spiller
                .as_mut()
                .unwrap()
                .spill_build_row(h, &key, &row);
        }
        self.keys.push(HashableKey(key));
        self.hashes.push(h);
        self.rows.push(row);
        Ok(())
    }

    fn transition_to_spill(&mut self) -> Result<()> {
        let mut sp = HashJoinSpiller::new(Arc::clone(&self.spill));
        let rows = core::mem::take(&mut self.rows);
        let keys = core::mem::take(&mut self.keys);
        let hashes = core::mem::take(&mut self.hashes);
        for ((row, hk), h) in rows.into_iter().zip(keys).zip(hashes) {
            sp.spill_build_row(h, &hk.0, &row)?;
        }
        self.release_held();
        self.spiller = Some(sp);
        Ok(())
    }

    /// Freeze the build side into a flat open-addressed `(u8, u32)` tag directory (or keep spilled).
    pub fn seal(&mut self) -> Result<()> {
        if self.spiller.is_some() {
            return Ok(());
        }
        let cap = (self.rows.len() * 2).max(16).next_power_of_two();
        let dir_bytes = cap * core::mem::size_of::<(u8, u32)>() + self.rows.len();
        if !self.try_reserve(dir_bytes)? {
            if !self.rows.is_empty() {
                self.transition_to_spill()?;
                return Ok(());
            }
            self.ledger.try_reserve(dir_bytes)?;
            self.held_bytes += dir_bytes;
            if self.held_bytes > self.peak_held_bytes {
                self.peak_held_bytes = self.held_bytes;
            }
        }
        self.mask = cap - 1;
        self.slots = vec![EMPTY_SLOT; cap];
        self.matched_right = vec![false; self.rows.len()];
        for (row_idx, (&h, key)) in self.hashes.iter().zip(self.keys.iter()).enumerate() {
            if key.0.iter().any(ScalarValue::is_null) {
                continue;
            }
            let tag = (h >> 56) as u8;
            let mut idx = (h as usize) & self.mask;
            while self.slots[idx].1 != u32::MAX {
                idx = (idx + 1) & self.mask;
            }
            self.slots[idx] = (tag, row_idx as u32);
        }
        Ok(())
    }

    /// Returns `true` if this table spilled into Grace-hash disk partitions.
    pub fn is_spilled(&self) -> bool {
        self.spiller.is_some()
    }

    /// Spill a probe row when [`Self::is_spilled`] is true.
    pub fn spill_probe_row(&mut self, key: Vec<ScalarValue>, lrow: Vec<ScalarValue>) -> Result<()> {
        let h = hash_key_slice(&key);
        let sp = self.spiller.as_mut().ok_or_else(|| {
            sagax_core::SagaxError::Execution("table not in spill mode".to_owned())
        })?;
        sp.spill_probe_row(h, &key, &lrow)
    }

    /// Total number of spilled partitions (`16`).
    pub fn num_spilled_partitions(&self) -> usize {
        JOIN_NUM_PARTS
    }

    /// Load partition `part` into a transient unspilled [`HashJoinTable`] plus its probe rows.
    #[allow(clippy::type_complexity)]
    pub fn take_spilled_partition(
        &mut self,
        part: usize,
    ) -> Result<Option<(HashJoinTable, Vec<(Vec<ScalarValue>, Vec<ScalarValue>)>)>> {
        let Some(sp) = &mut self.spiller else {
            return Ok(None);
        };
        let Some((build_rows, probe_rows)) = sp.take_partition(part)? else {
            return Ok(None);
        };
        let mut local = HashJoinTable::new_with_spill(
            Arc::new(UnlimitedLedger::new()),
            Arc::clone(&self.spill),
            usize::MAX,
            self.right_width,
        );
        for (k, h, r) in build_rows {
            local.push_build_row_with_hash(k, h, r)?;
        }
        local.seal()?;
        Ok(Some((local, probe_rows)))
    }

    /// Take spilled right-side rows that had null join keys (for `Right`/`Full` outer joins).
    pub fn take_spilled_null_right(&mut self) -> Result<Vec<Vec<ScalarValue>>> {
        match &mut self.spiller {
            Some(sp) => sp.take_null_right(),
            None => Ok(Vec::new()),
        }
    }

    /// Take spilled left probe rows that had null join keys (for `Left`/`Full`/`Anti` joins).
    pub fn take_spilled_null_probe(&mut self) -> Result<Vec<Vec<ScalarValue>>> {
        match &mut self.spiller {
            Some(sp) => sp.take_null_probe(),
            None => Ok(Vec::new()),
        }
    }

    /// Total bytes written to [`SpillStore`].
    pub fn spill_bytes(&self) -> u64 {
        self.spiller
            .as_ref()
            .map_or(0, HashJoinSpiller::spill_bytes)
    }

    /// Probe matching build-side rows `(row_idx, &[ScalarValue])`, filtering on 1-byte fingerprint tags.
    pub fn probe_indices(&self, probe_key: &[ScalarValue]) -> Vec<(usize, &[ScalarValue])> {
        if self.slots.is_empty() || probe_key.iter().any(ScalarValue::is_null) {
            return Vec::new();
        }
        let h = hash_key_slice(probe_key);
        let tag = (h >> 56) as u8;
        let mut idx = (h as usize) & self.mask;
        let mut hits = Vec::new();
        loop {
            let (slot_tag, row_idx) = self.slots[idx];
            if row_idx == u32::MAX {
                break;
            }
            let r = row_idx as usize;
            if slot_tag == tag && self.hashes[r] == h && keys_equal(&self.keys[r].0, probe_key) {
                hits.push((r, self.rows[r].as_slice()));
            }
            idx = (idx + 1) & self.mask;
        }
        hits
    }

    /// Backwards-compatible slice-only probe wrapper.
    pub fn probe(&self, probe_key: &[ScalarValue]) -> Vec<&[ScalarValue]> {
        self.probe_indices(probe_key)
            .into_iter()
            .map(|(_, row)| row)
            .collect()
    }

    /// Mark right-side row `row_idx` as matched for `Right`/`Full` outer joins.
    #[inline]
    pub fn mark_matched(&mut self, row_idx: usize) {
        if let Some(m) = self.matched_right.get_mut(row_idx) {
            *m = true;
        }
    }

    /// Collect all unmatched right-side rows padded with `left_width` leading `Null`s.
    pub fn unmatched_right_rows(&self, left_width: usize) -> Vec<Vec<ScalarValue>> {
        let mut out = Vec::new();
        for (r, &matched) in self.matched_right.iter().enumerate() {
            if !matched {
                let mut combined = vec![ScalarValue::Null; left_width];
                combined.extend(self.rows[r].iter().cloned());
                out.push(combined);
            }
        }
        out
    }

    /// Right-side schema width for outer join null padding.
    pub fn right_width(&self) -> usize {
        self.right_width
    }

    /// Peak reserved bytes charged to [`Ledger`].
    pub fn peak_held_bytes(&self) -> usize {
        self.peak_held_bytes
    }
}

impl Drop for HashJoinTable {
    fn drop(&mut self) {
        self.release_held();
    }
}

fn hash_key_slice(keys: &[ScalarValue]) -> u64 {
    let mut h = rapidhash::fast::RapidHasher::default_const();
    for v in keys {
        v.hash_into(&mut h);
    }
    core::hash::Hasher::finish(&h)
}

#[inline]
fn keys_equal(a: &[ScalarValue], b: &[ScalarValue]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.total_cmp(y) == Ordering::Equal)
}

/// Keyed entry list `(encoded_sort_key, row)` held per parent key during nested joins.
pub type SortedNestEntries = RapidHashMap<HashableKey, Vec<(Vec<u8>, Vec<ScalarValue>)>>;

/// Nested join child collector grouped by parent join key with `Ledger` accounting.
pub struct NestJoinState {
    /// Collected child rows per key.
    pub children: RapidHashMap<HashableKey, Vec<Vec<ScalarValue>>>,
    /// Optional child sort keys `(dir, nulls)` + pre-encoded key bytes.
    pub sorted_entries: SortedNestEntries,
    /// Optional per-parent limit.
    pub child_limit: Option<usize>,
    /// Optional per-parent offset.
    pub child_offset: usize,
    ledger: Arc<dyn Ledger>,
    held_bytes: usize,
    peak_held_bytes: usize,
}

impl Default for NestJoinState {
    fn default() -> Self {
        Self::new()
    }
}

impl NestJoinState {
    /// Create empty nest join state using `UnlimitedLedger`.
    pub fn new() -> Self {
        Self::new_with_ledger(Arc::new(UnlimitedLedger::new()))
    }

    /// Create empty nest join state charging child allocations to `ledger`.
    pub fn new_with_ledger(ledger: Arc<dyn Ledger>) -> Self {
        Self {
            children: RapidHashMap::default(),
            sorted_entries: RapidHashMap::default(),
            child_limit: None,
            child_offset: 0,
            ledger,
            held_bytes: 0,
            peak_held_bytes: 0,
        }
    }

    /// Peak reserved bytes charged to [`Ledger`].
    pub fn peak_held_bytes(&self) -> usize {
        self.peak_held_bytes
    }

    /// Add one child row keyed by `key` with optional normalized sort key.
    pub fn push_child(
        &mut self,
        key: ScalarValue,
        sort_key: Vec<u8>,
        row: Vec<ScalarValue>,
    ) -> Result<()> {
        if key.is_null() {
            return Ok(());
        }
        let charge = row_approx_bytes(&row) + sort_key.len() + 32;
        self.ledger.try_reserve(charge)?;
        self.held_bytes += charge;
        if self.held_bytes > self.peak_held_bytes {
            self.peak_held_bytes = self.held_bytes;
        }
        let hk = HashableKey(vec![key]);
        self.sorted_entries
            .entry(hk)
            .or_default()
            .push((sort_key, row));
        Ok(())
    }

    /// Sort and slice `[offset..offset+limit]` for each parent's child group.
    pub fn seal(&mut self, has_sort: bool, limit: Option<usize>, offset: usize) {
        self.child_limit = limit;
        self.child_offset = offset;
        let entries = core::mem::take(&mut self.sorted_entries);
        for (hk, mut list) in entries {
            if has_sort {
                list.sort_by(|a, b| a.0.cmp(&b.0));
            }
            let iter = list.into_iter().map(|(_, r)| r).skip(offset);
            let rows: Vec<Vec<ScalarValue>> = match limit {
                Some(lim) => iter.take(lim).collect(),
                None => iter.collect(),
            };
            self.children.insert(hk, rows);
        }
    }
}

impl Drop for NestJoinState {
    fn drop(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}

/// Blocking duplicate eliminator preserving arrival order with `Ledger` accounting.
pub struct DistinctState {
    seen: RapidHashSet<HashableKey>,
    rows: Vec<Vec<ScalarValue>>,
    key_cols: Vec<u16>,
    ledger: Arc<dyn Ledger>,
    held_bytes: usize,
    peak_held_bytes: usize,
}

impl DistinctState {
    /// Create a distinct state using `UnlimitedLedger`.
    pub fn new(key_cols: Vec<u16>) -> Self {
        Self::new_with_ledger(key_cols, Arc::new(UnlimitedLedger::new()))
    }

    /// Create a distinct state deduplicating by `key_cols` (empty = whole row), charged to `ledger`.
    pub fn new_with_ledger(key_cols: Vec<u16>, ledger: Arc<dyn Ledger>) -> Self {
        Self {
            seen: RapidHashSet::default(),
            rows: Vec::new(),
            key_cols,
            ledger,
            held_bytes: 0,
            peak_held_bytes: 0,
        }
    }

    /// Peak reserved bytes charged to [`Ledger`].
    pub fn peak_held_bytes(&self) -> usize {
        self.peak_held_bytes
    }

    /// Offer a row.
    pub fn push(&mut self, row: Vec<ScalarValue>) -> Result<()> {
        let key = if self.key_cols.is_empty() {
            HashableKey(row.clone())
        } else {
            HashableKey(
                self.key_cols
                    .iter()
                    .map(|&c| row[c as usize].clone())
                    .collect(),
            )
        };
        if self.seen.insert(key) {
            let charge = row_approx_bytes(&row) + 32;
            self.ledger.try_reserve(charge)?;
            self.held_bytes += charge;
            if self.held_bytes > self.peak_held_bytes {
                self.peak_held_bytes = self.held_bytes;
            }
            self.rows.push(row);
        }
        Ok(())
    }

    /// Consume unique rows.
    pub fn finish(mut self) -> Vec<Vec<ScalarValue>> {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
        core::mem::take(&mut self.rows)
    }
}

impl Drop for DistinctState {
    fn drop(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}

/// Set operation accumulator (`Union`, `UnionAll`, `Intersect`, `Except`) with `Ledger` accounting.
pub struct SetOpState {
    left: Vec<Vec<ScalarValue>>,
    right: Vec<Vec<ScalarValue>>,
    ledger: Arc<dyn Ledger>,
    held_bytes: usize,
    peak_held_bytes: usize,
}

impl Default for SetOpState {
    fn default() -> Self {
        Self::new()
    }
}

impl SetOpState {
    /// Create empty set op state using `UnlimitedLedger`.
    pub fn new() -> Self {
        Self::new_with_ledger(Arc::new(UnlimitedLedger::new()))
    }

    /// Create empty set op state charging rows to `ledger`.
    pub fn new_with_ledger(ledger: Arc<dyn Ledger>) -> Self {
        Self {
            left: Vec::new(),
            right: Vec::new(),
            ledger,
            held_bytes: 0,
            peak_held_bytes: 0,
        }
    }

    /// Peak reserved bytes charged to [`Ledger`].
    pub fn peak_held_bytes(&self) -> usize {
        self.peak_held_bytes
    }

    /// Append a row to the left or right input branch.
    pub fn push(&mut self, is_left: bool, row: Vec<ScalarValue>) -> Result<()> {
        let charge = row_approx_bytes(&row) + 16;
        self.ledger.try_reserve(charge)?;
        self.held_bytes += charge;
        if self.held_bytes > self.peak_held_bytes {
            self.peak_held_bytes = self.held_bytes;
        }
        if is_left {
            self.left.push(row);
        } else {
            self.right.push(row);
        }
        Ok(())
    }

    /// Finalize the set operation into output rows.
    pub fn finish(mut self, kind: SetOpKind) -> Vec<Vec<ScalarValue>> {
        let left = core::mem::take(&mut self.left);
        let right = core::mem::take(&mut self.right);
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
        match kind {
            SetOpKind::UnionAll => {
                let mut out = left;
                out.extend(right);
                out
            }
            SetOpKind::Union => {
                let mut seen = RapidHashSet::default();
                let mut out = Vec::new();
                for row in left.into_iter().chain(right) {
                    if seen.insert(HashableKey(row.clone())) {
                        out.push(row);
                    }
                }
                out
            }
            SetOpKind::Intersect => {
                let rset: RapidHashSet<HashableKey> = right.into_iter().map(HashableKey).collect();
                let mut seen = RapidHashSet::default();
                let mut out = Vec::new();
                for row in left {
                    let hk = HashableKey(row.clone());
                    if rset.contains(&hk) && seen.insert(hk) {
                        out.push(row);
                    }
                }
                out
            }
            SetOpKind::Except => {
                let rset: RapidHashSet<HashableKey> = right.into_iter().map(HashableKey).collect();
                let mut seen = RapidHashSet::default();
                let mut out = Vec::new();
                for row in left {
                    let hk = HashableKey(row.clone());
                    if !rset.contains(&hk) && seen.insert(hk) {
                        out.push(row);
                    }
                }
                out
            }
        }
    }
}

impl Drop for SetOpState {
    fn drop(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}

/// Reciprocal Rank Fusion accumulator across two ranked input pipelines with `Ledger` accounting.
pub struct RankFusionState {
    left: Vec<Vec<ScalarValue>>,
    right: Vec<Vec<ScalarValue>>,
    ledger: Arc<dyn Ledger>,
    held_bytes: usize,
    peak_held_bytes: usize,
}

impl Default for RankFusionState {
    fn default() -> Self {
        Self::new()
    }
}

impl RankFusionState {
    /// Create empty rank fusion state using `UnlimitedLedger`.
    pub fn new() -> Self {
        Self::new_with_ledger(Arc::new(UnlimitedLedger::new()))
    }

    /// Create empty rank fusion state charging rows to `ledger`.
    pub fn new_with_ledger(ledger: Arc<dyn Ledger>) -> Self {
        Self {
            left: Vec::new(),
            right: Vec::new(),
            ledger,
            held_bytes: 0,
            peak_held_bytes: 0,
        }
    }

    /// Peak reserved bytes charged to [`Ledger`].
    pub fn peak_held_bytes(&self) -> usize {
        self.peak_held_bytes
    }

    /// Append a row to the left or right ranked stream.
    pub fn push(&mut self, is_left: bool, row: Vec<ScalarValue>) -> Result<()> {
        let charge = row_approx_bytes(&row) + 16;
        self.ledger.try_reserve(charge)?;
        self.held_bytes += charge;
        if self.held_bytes > self.peak_held_bytes {
            self.peak_held_bytes = self.held_bytes;
        }
        if is_left {
            self.left.push(row);
        } else {
            self.right.push(row);
        }
        Ok(())
    }

    /// Fuse ranks using `score = sum(1 / (k + rank + 1))` with deterministic `score DESC, id ASC` tiebreak.
    pub fn finish(mut self, id_col: u16, score_col: u16, k: i64) -> Vec<Vec<ScalarValue>> {
        let mut left = core::mem::take(&mut self.left);
        let mut right = core::mem::take(&mut self.right);
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }

        let kf = k.max(1) as f64;
        let id_c = id_col as usize;
        let sc_c = score_col as usize;
        let sort_ranked = |rows: &mut Vec<Vec<ScalarValue>>| {
            rows.sort_by(|a, b| {
                let sa = match a.get(sc_c) {
                    Some(ScalarValue::Float64(f)) => *f,
                    Some(ScalarValue::Int64(i)) => *i as f64,
                    _ => f64::NEG_INFINITY,
                };
                let sb = match b.get(sc_c) {
                    Some(ScalarValue::Float64(f)) => *f,
                    Some(ScalarValue::Int64(i)) => *i as f64,
                    _ => f64::NEG_INFINITY,
                };
                sb.total_cmp(&sa).then_with(|| a[id_c].total_cmp(&b[id_c]))
            });
        };
        sort_ranked(&mut left);
        sort_ranked(&mut right);

        let mut scores: RapidHashMap<HashableKey, (f64, Vec<ScalarValue>)> =
            RapidHashMap::default();
        let mut add_ranked = |rows: Vec<Vec<ScalarValue>>| {
            let mut seen_in_input: RapidHashSet<HashableKey> = RapidHashSet::default();
            for (rank, row) in rows.into_iter().enumerate() {
                let id = HashableKey(vec![row[id_c].clone()]);
                if !seen_in_input.insert(id.clone()) {
                    continue;
                }
                let rrf = 1.0 / (kf + (rank as f64) + 1.0);
                scores
                    .entry(id)
                    .and_modify(|(s, _)| *s += rrf)
                    .or_insert((rrf, row));
            }
        };
        add_ranked(left);
        add_ranked(right);

        let mut merged: Vec<(f64, Vec<ScalarValue>)> = scores
            .into_values()
            .map(|(s, mut row)| {
                row[sc_c] = ScalarValue::Float64(s);
                (s, row)
            })
            .collect();
        merged.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1[id_c].total_cmp(&b.1[id_c]))
        });
        merged.into_iter().map(|(_, r)| r).collect()
    }
}

impl Drop for RankFusionState {
    fn drop(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}
