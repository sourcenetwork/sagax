//! Bounded top-k ingestion for a single fixed-width sort key: a row is rejected by comparing its
//! rank with the cached rank of the heap's worst key, before any key byte is written. Only an
//! admitted row encodes its key, so the decision equals the byte compare of the generic path.

use sagax_core::{
    KeyRanker, NullOrder, RankKind, Result, SagaxError, ScalarValue, SortDir, f64_order_word,
    i64_order_word,
};
use sagax_data::vector::ColumnData;
use sagax_data::{ColumnVector, DataChunk, SortKeyEncoder};

use crate::blocking::{BoundedTopK, TopKGate};

/// The rank kind of a key column, when its data is fixed-width.
pub(super) fn rank_kind(data: &ColumnData) -> Option<RankKind> {
    match data {
        ColumnData::Int64(_) => Some(RankKind::Int64),
        ColumnData::Float64(_) => Some(RankKind::Float64),
        ColumnData::Timestamp(_) => Some(RankKind::Timestamp),
        _ => None,
    }
}

struct Ranked<'a, 'l> {
    topk: &'a mut BoundedTopK<'l>,
    chunk: &'a DataChunk,
    kind: RankKind,
    dir: SortDir,
    nulls: NullOrder,
    key_buf: &'a mut Vec<u8>,
}

/// The rank at or above which a row is rejected without a call.
#[inline(always)]
fn reject_from(gate: TopKGate) -> u128 {
    match gate {
        TopKGate::Below(t) => t,
        TopKGate::Open | TopKGate::ByKey => u128::MAX,
    }
}

impl Ranked<'_, '_> {
    /// Encode and push one row that passed the rank test; returns the refreshed gate.
    #[inline(never)]
    fn admit(
        &mut self,
        phys: usize,
        key: &ScalarValue,
        rank: u128,
        gate: TopKGate,
    ) -> Result<TopKGate> {
        self.key_buf.clear();
        SortKeyEncoder::encode_one(key, self.dir, self.nulls, self.key_buf);
        if matches!(gate, TopKGate::ByKey) && !self.topk.would_accept(self.key_buf, &[]) {
            return Ok(gate);
        }
        debug_assert!(self.topk.would_accept(self.key_buf, &[]));
        let row: Vec<ScalarValue> = self
            .chunk
            .columns
            .iter()
            // SAFETY: string views in the chunk's columns point into the chunk arena or the host's
            // lent buffers, which live for this feed call; the row copies them out before it
            // returns, and the caller of `feed_ranked` holds the chunk for that long.
            .map(|c| unsafe { c.get_scalar(phys) })
            .collect();
        self.topk
            .push_ranked(self.kind, rank, self.key_buf.clone(), Vec::new(), row)?;
        Ok(self.topk.gate(self.kind))
    }

    fn run<T: Copy>(
        &mut self,
        values: &[T],
        col: &ColumnVector,
        word: impl Fn(T) -> u64,
        scalar: impl Fn(T) -> ScalarValue,
    ) -> Result<()> {
        let ranker = KeyRanker::new(self.dir, self.nulls);
        let mut gate = self.topk.gate(self.kind);
        let mut limit = reject_from(gate);
        let all_valid = col.validity.is_all_valid();
        let sel = &self.chunk.selection;
        let n = sel.len();
        let outside = || SagaxError::Execution("a sort key row lies outside its column".to_owned());
        macro_rules! row {
            ($phys:expr, $v:expr) => {{
                let (phys, v): (usize, T) = ($phys, $v);
                let valid = all_valid || col.validity.is_valid(phys);
                let rank = if valid {
                    ranker.of_word(word(v))
                } else {
                    ranker.null()
                };
                if rank < limit {
                    let key = if valid { scalar(v) } else { ScalarValue::Null };
                    gate = self.admit(phys, &key, rank, gate)?;
                    limit = reject_from(gate);
                }
            }};
        }
        if sel.is_flat() {
            let flat = values.get(..n).ok_or_else(outside)?;
            for (phys, &v) in flat.iter().enumerate() {
                row!(phys, v);
            }
        } else {
            for pos in 0..n {
                let phys = sel.get(pos) as usize;
                let &v = values.get(phys).ok_or_else(outside)?;
                row!(phys, v);
            }
        }
        Ok(())
    }
}

/// Feed one chunk into a bounded top-k whose only key is `col`, a fixed-width column of `kind`.
pub(super) fn feed_ranked(
    topk: &mut BoundedTopK<'_>,
    chunk: &DataChunk,
    col: &ColumnVector,
    kind: RankKind,
    (dir, nulls): (SortDir, NullOrder),
    key_buf: &mut Vec<u8>,
) -> Result<()> {
    let mut r = Ranked {
        topk,
        chunk,
        kind,
        dir,
        nulls,
        key_buf,
    };
    match &col.data {
        ColumnData::Int64(v) => r.run(v, col, i64_order_word, ScalarValue::Int64),
        ColumnData::Float64(v) => r.run(v, col, f64_order_word, ScalarValue::Float64),
        ColumnData::Timestamp(v) => r.run(v, col, i64_order_word, ScalarValue::Timestamp),
        _ => Err(SagaxError::Execution(
            "a sort key column is not fixed-width".to_owned(),
        )),
    }
}
