//! Blocking sort (`ExternalSort`) and bounded top-k (`BoundedTopK`).

use core::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

use sagax_core::{Ledger, Result, ScalarValue, SpillHandle, SpillStore};

use super::{KeyedRow, deserialize_keyed_row, row_approx_bytes, serialize_keyed_row};

pub struct ExternalSort {
    ledger: Arc<dyn Ledger>,
    spill: Arc<dyn SpillStore>,
    soft_budget_bytes: usize,
    held_bytes: usize,
    rows: Vec<KeyedRow>,
    spilled_runs: Vec<SpillHandle>,
    seq: usize,
}

impl ExternalSort {
    /// Create a new external sorter charging every buffered row to `ledger`.
    pub fn new(
        ledger: Arc<dyn Ledger>,
        spill: Arc<dyn SpillStore>,
        soft_budget_bytes: usize,
    ) -> Self {
        Self {
            ledger,
            spill,
            soft_budget_bytes: soft_budget_bytes.max(1024),
            held_bytes: 0,
            rows: Vec::new(),
            spilled_runs: Vec::new(),
            seq: 0,
        }
    }

    /// Push a row with its encoded sort key, spilling a sorted run if memory budget is reached.
    pub fn push(&mut self, mut sort_key: Vec<u8>, row: Vec<ScalarValue>) -> Result<()> {
        // Append tie-breaker sequence number to preserve input stability across merges?
        // Wait: standard SQL sort needn't preserve input stability, or we can leave key exact.
        let need = row_approx_bytes(&row) + sort_key.len() + 16;
        let would_exceed = self.held_bytes + need > self.soft_budget_bytes;
        if would_exceed && !self.rows.is_empty() {
            self.spill_current_run()?;
        }
        if self.ledger.try_reserve(need).is_err() {
            if !self.rows.is_empty() {
                self.spill_current_run()?;
            }
            self.ledger.try_reserve(need)?;
        }
        self.held_bytes += need;
        sort_key.reserve(0);
        self.rows.push(KeyedRow { sort_key, row });
        self.seq += 1;
        Ok(())
    }

    fn spill_current_run(&mut self) -> Result<()> {
        self.rows
            .sort_unstable_by(|a, b| a.sort_key.cmp(&b.sort_key));
        let mut buf = Vec::new();
        for kr in &self.rows {
            serialize_keyed_row(kr, &mut buf);
        }
        let handle = self.spill.create_spill()?;
        self.spill.write_spill(handle, &buf)?;
        self.spilled_runs.push(handle);
        self.rows.clear();
        if self.held_bytes > 0 {
            self.ledger.release(self.held_bytes);
            self.held_bytes = 0;
        }
        Ok(())
    }

    /// Sort all rows (merging spilled runs if any) and return the ordered output rows.
    pub fn finish(mut self) -> Result<Vec<Vec<ScalarValue>>> {
        self.rows
            .sort_unstable_by(|a, b| a.sort_key.cmp(&b.sort_key));
        if self.spilled_runs.is_empty() {
            let out = core::mem::take(&mut self.rows)
                .into_iter()
                .map(|kr| kr.row)
                .collect();
            return Ok(out);
        }

        // Load and k-way merge spilled runs together with remaining in-memory rows.
        let mut streams: Vec<std::vec::IntoIter<KeyedRow>> =
            Vec::with_capacity(self.spilled_runs.len() + 1);
        if !self.rows.is_empty() {
            streams.push(core::mem::take(&mut self.rows).into_iter());
        }
        for handle in self.spilled_runs.drain(..) {
            let mut all_bytes = Vec::new();
            let mut offset = 0u64;
            loop {
                let chunk = self.spill.read_spill(handle, offset, 256 * 1024)?;
                if chunk.is_empty() {
                    break;
                }
                offset += chunk.len() as u64;
                all_bytes.extend_from_slice(&chunk);
            }
            self.spill.drop_spill(handle);
            let mut run_rows = Vec::new();
            let mut pos = 0usize;
            while pos < all_bytes.len() {
                run_rows.push(deserialize_keyed_row(&all_bytes, &mut pos)?);
            }
            streams.push(run_rows.into_iter());
        }

        struct MergeEntry {
            kr: KeyedRow,
            stream_idx: usize,
        }
        impl PartialEq for MergeEntry {
            fn eq(&self, other: &Self) -> bool {
                self.kr.sort_key == other.kr.sort_key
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
                // Reverse for min-heap behavior in BinaryHeap.
                other.kr.sort_key.cmp(&self.kr.sort_key)
            }
        }

        let mut heap = BinaryHeap::with_capacity(streams.len());
        for (idx, st) in streams.iter_mut().enumerate() {
            if let Some(first) = st.next() {
                heap.push(MergeEntry {
                    kr: first,
                    stream_idx: idx,
                });
            }
        }
        let mut out = Vec::new();
        while let Some(top) = heap.pop() {
            out.push(top.kr.row);
            if let Some(next) = streams[top.stream_idx].next() {
                heap.push(MergeEntry {
                    kr: next,
                    stream_idx: top.stream_idx,
                });
            }
        }
        Ok(out)
    }
}

impl Drop for ExternalSort {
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

/// Bounded top-k sort holding at most `limit + offset` rows in a max-heap.
pub struct BoundedTopK {
    cap: usize,
    offset: usize,
    heap: BinaryHeap<TopKEntry>,
    seq: u64,
}

#[derive(Clone, Debug)]
struct TopKEntry {
    sort_key: Vec<u8>,
    seq: u64,
    row: Vec<ScalarValue>,
}

impl PartialEq for TopKEntry {
    fn eq(&self, other: &Self) -> bool {
        self.sort_key == other.sort_key && self.seq == other.seq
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
            .then_with(|| self.seq.cmp(&other.seq))
    }
}

impl BoundedTopK {
    /// Create a bounded top-k heap keeping `limit` rows after `offset`.
    pub fn new(limit: usize, offset: usize) -> Self {
        let cap = limit.saturating_add(offset);
        Self {
            cap,
            offset,
            heap: BinaryHeap::with_capacity(cap.min(4096) + 1),
            seq: 0,
        }
    }

    /// Offer one row with its normalized sort key.
    pub fn push(&mut self, sort_key: Vec<u8>, row: Vec<ScalarValue>) {
        if self.cap == 0 {
            return;
        }
        let seq = self.seq;
        self.seq += 1;
        if self.heap.len() < self.cap {
            self.heap.push(TopKEntry { sort_key, seq, row });
        } else if let Some(worst) = self.heap.peek()
            && sort_key < worst.sort_key
        {
            self.heap.pop();
            self.heap.push(TopKEntry { sort_key, seq, row });
        }
    }

    /// Drain sorted rows skipping `offset`.
    pub fn finish(self) -> Vec<Vec<ScalarValue>> {
        let mut items = self.heap.into_sorted_vec();
        if self.offset >= items.len() {
            return Vec::new();
        }
        items.drain(0..self.offset);
        items.into_iter().map(|e| e.row).collect()
    }
}
