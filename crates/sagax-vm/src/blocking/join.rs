//! Blocking hash join, nest join, distinct, set operation, and rank fusion operators.

use core::cmp::Ordering;
use std::sync::Arc;

use rapidhash::{RapidHashMap, RapidHashSet};
use sagax_core::{Ledger, Result, ScalarValue};
use sagax_plan::SetOpKind;

use super::{HashableKey, row_approx_bytes};

/// Built-once hash join table storing contiguous rows with a 1-byte fingerprint tag per slot.
pub struct HashJoinTable {
    rows: Vec<Vec<ScalarValue>>,
    keys: Vec<HashableKey>,
    hashes: Vec<u64>,
    buckets: Vec<Vec<(u8, u32)>>,
    mask: usize,
    ledger: Arc<dyn Ledger>,
    held_bytes: usize,
    right_width: usize,
}

impl HashJoinTable {
    /// Create an empty hash join build buffer.
    pub fn new(ledger: Arc<dyn Ledger>, right_width: usize) -> Self {
        Self {
            rows: Vec::new(),
            keys: Vec::new(),
            hashes: Vec::new(),
            buckets: Vec::new(),
            mask: 0,
            ledger,
            held_bytes: 0,
            right_width,
        }
    }

    /// Insert one build-side row with its evaluated key columns (null keys are skipped per SQL semantics).
    pub fn push_build_row(&mut self, key: Vec<ScalarValue>, row: Vec<ScalarValue>) -> Result<()> {
        if key.iter().any(ScalarValue::is_null) {
            return Ok(());
        }
        let charge = row_approx_bytes(&row) + 32;
        self.ledger.try_reserve(charge)?;
        self.held_bytes += charge;
        let h = hash_key_slice(&key);
        self.keys.push(HashableKey(key));
        self.hashes.push(h);
        self.rows.push(row);
        Ok(())
    }

    /// Freeze the build side into a flat bucket directory with 1-byte filter tags.
    pub fn seal(&mut self) {
        let cap = (self.rows.len() * 2).max(16).next_power_of_two();
        self.mask = cap - 1;
        self.buckets = vec![Vec::new(); cap];
        for (row_idx, &h) in self.hashes.iter().enumerate() {
            let tag = (h >> 56) as u8;
            let b = (h as usize) & self.mask;
            self.buckets[b].push((tag, row_idx as u32));
        }
    }

    /// Probe matching build-side rows for `probe_key`, checking the 1-byte tag before touching rows.
    pub fn probe(&self, probe_key: &[ScalarValue]) -> Vec<&[ScalarValue]> {
        if self.buckets.is_empty() || probe_key.iter().any(ScalarValue::is_null) {
            return Vec::new();
        }
        let h = hash_key_slice(probe_key);
        let tag = (h >> 56) as u8;
        let b = (h as usize) & self.mask;
        let mut hits = Vec::new();
        for &(slot_tag, row_idx) in &self.buckets[b] {
            if slot_tag != tag {
                continue;
            }
            let r = row_idx as usize;
            if self.hashes[r] == h && keys_equal(&self.keys[r].0, probe_key) {
                hits.push(self.rows[r].as_slice());
            }
        }
        hits
    }

    /// Right-side schema width for left-outer null padding.
    pub fn right_width(&self) -> usize {
        self.right_width
    }
}

impl Drop for HashJoinTable {
    fn drop(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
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

/// Nested join child collector grouped by parent join key.
pub struct NestJoinState {
    /// Collected child rows per key.
    pub children: RapidHashMap<HashableKey, Vec<Vec<ScalarValue>>>,
    /// Optional child sort keys `(dir, nulls)` + pre-encoded key bytes.
    pub sorted_entries: SortedNestEntries,
    /// Optional per-parent limit.
    pub child_limit: Option<usize>,
}

impl Default for NestJoinState {
    fn default() -> Self {
        Self::new()
    }
}

impl NestJoinState {
    /// Create empty nest join state.
    pub fn new() -> Self {
        Self {
            children: RapidHashMap::default(),
            sorted_entries: RapidHashMap::default(),
            child_limit: None,
        }
    }

    /// Add one child row keyed by `key` with optional normalized sort key.
    pub fn push_child(&mut self, key: ScalarValue, sort_key: Vec<u8>, row: Vec<ScalarValue>) {
        if key.is_null() {
            return;
        }
        let hk = HashableKey(vec![key]);
        self.sorted_entries
            .entry(hk)
            .or_default()
            .push((sort_key, row));
    }

    /// Sort and truncate each parent's child group.
    pub fn seal(&mut self, has_sort: bool, limit: Option<usize>) {
        self.child_limit = limit;
        let entries = core::mem::take(&mut self.sorted_entries);
        for (hk, mut list) in entries {
            if has_sort {
                list.sort_by(|a, b| a.0.cmp(&b.0));
            }
            if let Some(lim) = limit {
                list.truncate(lim);
            }
            let rows = list.into_iter().map(|(_, r)| r).collect();
            self.children.insert(hk, rows);
        }
    }
}

/// Blocking duplicate eliminator preserving arrival order.
pub struct DistinctState {
    seen: RapidHashSet<HashableKey>,
    rows: Vec<Vec<ScalarValue>>,
    key_cols: Vec<u16>,
}

impl DistinctState {
    /// Create a distinct state deduplicating by `key_cols` (empty = whole row).
    pub fn new(key_cols: Vec<u16>) -> Self {
        Self {
            seen: RapidHashSet::default(),
            rows: Vec::new(),
            key_cols,
        }
    }

    /// Offer a row.
    pub fn push(&mut self, row: Vec<ScalarValue>) {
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
            self.rows.push(row);
        }
    }

    /// Consume unique rows.
    pub fn finish(self) -> Vec<Vec<ScalarValue>> {
        self.rows
    }
}

/// Set operation accumulator (`Union`, `UnionAll`, `Intersect`, `Except`).
#[derive(Default)]
pub struct SetOpState {
    left: Vec<Vec<ScalarValue>>,
    right: Vec<Vec<ScalarValue>>,
}

impl SetOpState {
    /// Create empty set op state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a row to the left or right input branch.
    pub fn push(&mut self, is_left: bool, row: Vec<ScalarValue>) {
        if is_left {
            self.left.push(row);
        } else {
            self.right.push(row);
        }
    }

    /// Finalize the set operation into output rows.
    pub fn finish(self, kind: SetOpKind) -> Vec<Vec<ScalarValue>> {
        match kind {
            SetOpKind::UnionAll => {
                let mut out = self.left;
                out.extend(self.right);
                out
            }
            SetOpKind::Union => {
                let mut seen = RapidHashSet::default();
                let mut out = Vec::new();
                for row in self.left.into_iter().chain(self.right) {
                    if seen.insert(HashableKey(row.clone())) {
                        out.push(row);
                    }
                }
                out
            }
            SetOpKind::Intersect => {
                let rset: RapidHashSet<HashableKey> =
                    self.right.into_iter().map(HashableKey).collect();
                let mut seen = RapidHashSet::default();
                let mut out = Vec::new();
                for row in self.left {
                    let hk = HashableKey(row.clone());
                    if rset.contains(&hk) && seen.insert(hk) {
                        out.push(row);
                    }
                }
                out
            }
            SetOpKind::Except => {
                let rset: RapidHashSet<HashableKey> =
                    self.right.into_iter().map(HashableKey).collect();
                let mut seen = RapidHashSet::default();
                let mut out = Vec::new();
                for row in self.left {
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

/// Reciprocal Rank Fusion accumulator across two ranked input pipelines.
#[derive(Default)]
pub struct RankFusionState {
    left: Vec<Vec<ScalarValue>>,
    right: Vec<Vec<ScalarValue>>,
}

impl RankFusionState {
    /// Create empty rank fusion state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a row to the left or right ranked stream.
    pub fn push(&mut self, is_left: bool, row: Vec<ScalarValue>) {
        if is_left {
            self.left.push(row);
        } else {
            self.right.push(row);
        }
    }

    /// Fuse ranks using `score = sum(1 / (k + rank + 1))` and return rows sorted descending.
    pub fn finish(self, id_col: u16, score_col: u16, k: i64) -> Vec<Vec<ScalarValue>> {
        let kf = k.max(1) as f64;
        let mut scores: RapidHashMap<HashableKey, (f64, Vec<ScalarValue>)> =
            RapidHashMap::default();
        for (rank, row) in self.left.into_iter().enumerate() {
            let id = HashableKey(vec![row[id_col as usize].clone()]);
            let rrf = 1.0 / (kf + (rank as f64) + 1.0);
            scores
                .entry(id)
                .and_modify(|(s, _)| *s += rrf)
                .or_insert((rrf, row));
        }
        for (rank, row) in self.right.into_iter().enumerate() {
            let id = HashableKey(vec![row[id_col as usize].clone()]);
            let rrf = 1.0 / (kf + (rank as f64) + 1.0);
            scores
                .entry(id)
                .and_modify(|(s, _)| *s += rrf)
                .or_insert((rrf, row));
        }
        let mut merged: Vec<(f64, Vec<ScalarValue>)> = scores
            .into_values()
            .map(|(s, mut row)| {
                row[score_col as usize] = ScalarValue::Float64(s);
                (s, row)
            })
            .collect();
        merged.sort_by(|a, b| b.0.total_cmp(&a.0));
        merged.into_iter().map(|(_, r)| r).collect()
    }
}
