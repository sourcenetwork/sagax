//! K-way merge of per-thread sorted runs (bench host code, not part of the engine).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

struct Head {
    key: f64,
    run: usize,
}

impl PartialEq for Head {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Head {}
impl PartialOrd for Head {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Head {
    // Max-heap on the key gives descending output; the run index breaks ties deterministically.
    fn cmp(&self, o: &Self) -> Ordering {
        self.key
            .total_cmp(&o.key)
            .then_with(|| o.run.cmp(&self.run))
    }
}

/// Reusable merge state: the heap and cursors are allocated once for `runs` runs.
pub struct Merger {
    heap: BinaryHeap<Head>,
    next: Vec<usize>,
}

impl Merger {
    /// Merger for up to `runs` runs.
    pub fn new(runs: usize) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(runs),
            next: vec![0; runs],
        }
    }

    /// Merge `runs` runs that are each sorted by key descending, where `key(run, i)` is the
    /// i-th key of a run, calling `emit(run, index)` in global descending key order.
    pub fn merge_desc(
        &mut self,
        runs: usize,
        key: impl Fn(usize, usize) -> Option<f64>,
        mut emit: impl FnMut(usize, usize),
    ) {
        self.heap.clear();
        self.next[..runs].fill(0);
        for run in 0..runs {
            if let Some(k) = key(run, 0) {
                self.heap.push(Head { key: k, run });
            }
        }
        while let Some(Head { run, .. }) = self.heap.pop() {
            let i = self.next[run];
            emit(run, i);
            self.next[run] += 1;
            if let Some(k) = key(run, i + 1) {
                self.heap.push(Head { key: k, run });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn merged(runs: &[&[f64]]) -> Vec<f64> {
        let mut out = Vec::new();
        Merger::new(runs.len()).merge_desc(
            runs.len(),
            |r, i| runs[r].get(i).copied(),
            |r, i| out.push(runs[r][i]),
        );
        out
    }

    #[test]
    fn merges_descending_across_runs() {
        let a = [9.0, 5.0, 1.0];
        let b = [8.0, 7.0];
        let c: [f64; 0] = [];
        let d = [6.0, 4.0, 3.0, 2.0];
        assert_eq!(
            merged(&[&a, &b, &c, &d]),
            [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
        );
    }

    #[test]
    fn single_and_empty_inputs() {
        assert_eq!(merged(&[&[3.0, 2.0]]), [3.0, 2.0]);
        assert!(merged(&[]).is_empty());
    }

    #[test]
    fn equal_keys_keep_every_row_and_state_is_reusable() {
        let a = [2.0, 1.0];
        let b = [2.0, 1.0];
        let mut m = Merger::new(2);
        for _ in 0..2 {
            let mut n = 0;
            m.merge_desc(2, |r, i| [&a, &b][r].get(i).copied(), |_, _| n += 1);
            assert_eq!(n, 4);
        }
    }
}
