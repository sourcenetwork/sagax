//! Blocking nest join, distinct, set operation, and rank fusion operators.

use std::sync::Arc;

use crate::handle::Shared;

use rapidhash::{RapidHashMap, RapidHashSet};
use sagax_core::{Ledger, Result, ScalarValue, UnlimitedLedger};
use sagax_plan::SetOpKind;

use super::{HashableKey, row_approx_bytes};

/// Sorted nest children per key: pre-encoded sort key bytes plus the row.
pub type SortedNestEntries = RapidHashMap<HashableKey, Vec<(Vec<u8>, Vec<ScalarValue>)>>;

/// Nested join child collector grouped by parent join key with `Ledger` accounting.
pub struct NestJoinState<'l> {
    /// Collected child rows per key.
    pub children: RapidHashMap<HashableKey, Vec<Vec<ScalarValue>>>,
    /// Optional child sort keys `(dir, nulls)` + pre-encoded key bytes.
    pub sorted_entries: SortedNestEntries,
    /// Optional per-parent limit.
    pub child_limit: Option<usize>,
    /// Optional per-parent offset.
    pub child_offset: usize,
    ledger: Shared<'l, dyn Ledger>,
    held_bytes: usize,
    peak_held_bytes: usize,
}

impl Default for NestJoinState<'static> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'l> NestJoinState<'l> {
    /// Create empty nest join state using `UnlimitedLedger`.
    pub fn new() -> Self {
        Self::new_with_ledger(Shared::owned(Arc::new(UnlimitedLedger::new())))
    }

    /// Create empty nest join state charging child allocations to `ledger`.
    pub fn new_with_ledger(ledger: Shared<'l, dyn Ledger>) -> Self {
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

impl Drop for NestJoinState<'_> {
    fn drop(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}

/// Blocking duplicate eliminator preserving arrival order with `Ledger` accounting.
pub struct DistinctState<'l> {
    seen: RapidHashSet<HashableKey>,
    rows: Vec<Vec<ScalarValue>>,
    key_cols: Vec<u16>,
    ledger: Shared<'l, dyn Ledger>,
    held_bytes: usize,
    peak_held_bytes: usize,
}

impl<'l> DistinctState<'l> {
    /// Create a distinct state using `UnlimitedLedger`.
    pub fn new(key_cols: Vec<u16>) -> Self {
        Self::new_with_ledger(key_cols, Shared::owned(Arc::new(UnlimitedLedger::new())))
    }

    /// Create a distinct state deduplicating by `key_cols` (empty = whole row), charged to `ledger`.
    pub fn new_with_ledger(key_cols: Vec<u16>, ledger: Shared<'l, dyn Ledger>) -> Self {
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

impl Drop for DistinctState<'_> {
    fn drop(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}

/// Set operation accumulator (`Union`, `UnionAll`, `Intersect`, `Except`) with `Ledger` accounting.
pub struct SetOpState<'l> {
    left: Vec<Vec<ScalarValue>>,
    right: Vec<Vec<ScalarValue>>,
    ledger: Shared<'l, dyn Ledger>,
    held_bytes: usize,
    peak_held_bytes: usize,
}

impl Default for SetOpState<'static> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'l> SetOpState<'l> {
    /// Create empty set op state using `UnlimitedLedger`.
    pub fn new() -> Self {
        Self::new_with_ledger(Shared::owned(Arc::new(UnlimitedLedger::new())))
    }

    /// Create empty set op state charging rows to `ledger`.
    pub fn new_with_ledger(ledger: Shared<'l, dyn Ledger>) -> Self {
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

impl Drop for SetOpState<'_> {
    fn drop(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}

/// Reciprocal Rank Fusion accumulator across two ranked input pipelines with `Ledger` accounting.
pub struct RankFusionState<'l> {
    left: Vec<Vec<ScalarValue>>,
    right: Vec<Vec<ScalarValue>>,
    ledger: Shared<'l, dyn Ledger>,
    held_bytes: usize,
    peak_held_bytes: usize,
}

impl Default for RankFusionState<'static> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'l> RankFusionState<'l> {
    /// Create empty rank fusion state using `UnlimitedLedger`.
    pub fn new() -> Self {
        Self::new_with_ledger(Shared::owned(Arc::new(UnlimitedLedger::new())))
    }

    /// Create empty rank fusion state charging rows to `ledger`.
    pub fn new_with_ledger(ledger: Shared<'l, dyn Ledger>) -> Self {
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

impl Drop for RankFusionState<'_> {
    fn drop(&mut self) {
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
    }
}
