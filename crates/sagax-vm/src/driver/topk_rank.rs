//! Bounded top-k ingestion for a single fixed-width sort key: a row is rejected by comparing its
//! rank with the cached rank of the heap's worst key, before any key byte is written. Only an
//! admitted row encodes its key, so the decision equals the byte compare of the generic path.

use sagax_core::{
    KeyRanker, NullOrder, RankKind, Result, SagaxError, ScalarValue, SortDir, f64_order_word,
    i64_order_word,
};
use sagax_data::vector::ColumnData;
use sagax_data::{ColumnVector, DataChunk, SortKeyEncoder, ValidityBitmap};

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

/// Rows per reject pass: the candidate bits of one block live in a fixed stack array.
const BLOCK: usize = 1024;
const BLOCK_WORDS: usize = BLOCK / 64;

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

/// One bit per row of `vals` (the rows `base..` of the column), set when the row may be admitted
/// under `limit`: its rank is below `limit`, or the limit is looser than a value's whole class.
/// Returns the word count. The limit splits once into class and word, so a row costs one unsigned
/// 64-bit compare and no branch, and a block with a decided class costs no compare at all.
#[inline(never)]
fn candidates<T: Copy>(
    vals: &[T],
    word: impl Fn(T) -> u64,
    ranker: &KeyRanker,
    limit: u128,
    validity: &ValidityBitmap,
    base: usize,
    out: &mut [u64; BLOCK_WORDS],
) -> usize {
    let words = vals.len().div_ceil(64);
    let flip = ranker.of_word(0) as u64;
    let (class, limit_word) = ((limit >> 64) as u64, limit as u64);
    match class {
        0 => out[..words].fill(0),
        1 => {
            for (o, c) in out.iter_mut().zip(vals.chunks(64)) {
                *o = c.iter().enumerate().fold(0u64, |a, (i, &v)| {
                    a | (u64::from(word(v) ^ flip < limit_word) << i)
                });
            }
        }
        _ => out[..words].fill(u64::MAX),
    }
    if !validity.is_all_valid() {
        let null_passes = if ranker.null() < limit { u64::MAX } else { 0 };
        for (k, o) in out[..words].iter_mut().enumerate() {
            let valid = validity.word(base / 64 + k);
            *o = (*o & valid) | (null_passes & !valid);
        }
    }
    if !vals.len().is_multiple_of(64) {
        out[words - 1] &= (1u64 << (vals.len() % 64)) - 1;
    }
    words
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
        let domain = if sel.is_flat() {
            n
        } else {
            self.chunk.row_count
        };
        // The reject pass reads rows in physical order, so a selection it cannot follow in one
        // sweep (unsorted indices, or sparse enough that the sweep outweighs the rows kept) and
        // a column too short for it take the per-row loop below.
        // vertexia: the sweep covers the whole physical range, so a very sparse selection loses
        // to the per-row loop; it falls back at one row in sixteen, tune from a measurement.
        let sweeps = matches!(gate, TopKGate::Below(_))
            && domain <= values.len()
            && (all_valid || col.validity.len() >= domain)
            && (sel.is_flat()
                || (n * 16 >= domain
                    && sel.indices().is_none_or(|ix| {
                        ix.windows(2).all(|w| w[0] < w[1])
                            && ix.last().is_none_or(|&r| usize::from(r) < domain)
                    })));
        if sweeps {
            let (mut cand, mut chosen) = ([0u64; BLOCK_WORDS], [0u64; BLOCK_WORDS]);
            let (bits, indices) = (sel.bitmap_words(), sel.indices());
            let mut at = 0;
            for base in (0..domain).step_by(BLOCK) {
                let end = (base + BLOCK).min(domain);
                let words = candidates(
                    &values[base..end],
                    &word,
                    &ranker,
                    limit,
                    &col.validity,
                    base,
                    &mut cand,
                );
                if let Some(bits) = bits {
                    for (k, c) in cand[..words].iter_mut().enumerate() {
                        *c &= bits.get(base / 64 + k).copied().unwrap_or(0);
                    }
                } else if let Some(ix) = indices {
                    chosen[..words].fill(0);
                    while let Some(&r) = ix.get(at).filter(|&&r| usize::from(r) < end) {
                        let off = usize::from(r) - base;
                        chosen[off / 64] |= 1u64 << (off % 64);
                        at += 1;
                    }
                    for (c, s) in cand[..words].iter_mut().zip(&chosen) {
                        *c &= s;
                    }
                }
                for (k, &w) in cand[..words].iter().enumerate() {
                    let mut bits = w;
                    while bits != 0 {
                        let phys = base + k * 64 + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let &v = values.get(phys).ok_or_else(outside)?;
                        // The limit may have tightened since the block's reject pass.
                        row!(phys, v);
                    }
                }
            }
        } else if sel.is_flat() {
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

#[cfg(test)]
mod tests {
    use super::*;
    use sagax_core::{DataType, UnlimitedLedger};
    use sagax_data::DEFAULT_CHUNK_CAP;

    /// The per-row loop the sweep replaced: the reference every feed must equal.
    fn feed_reference(
        topk: &mut BoundedTopK<'_>,
        chunk: &DataChunk,
        col: &ColumnVector,
        kind: RankKind,
        (dir, nulls): (SortDir, NullOrder),
    ) -> Result<()> {
        let mut key_buf = Vec::new();
        let mut r = Ranked {
            topk,
            chunk,
            kind,
            dir,
            nulls,
            key_buf: &mut key_buf,
        };
        let ranker = KeyRanker::new(dir, nulls);
        let mut gate = r.topk.gate(kind);
        for pos in 0..chunk.selection.len() {
            let phys = chunk.selection.get(pos) as usize;
            let key = unsafe { col.get_scalar(phys) };
            let rank = match &key {
                ScalarValue::Null => ranker.null(),
                ScalarValue::Int64(v) | ScalarValue::Timestamp(v) => {
                    ranker.of_word(i64_order_word(*v))
                }
                ScalarValue::Float64(v) => ranker.of_word(f64_order_word(*v)),
                _ => return Err(SagaxError::Execution("key".to_owned())),
            };
            if rank < reject_from(gate) {
                gate = r.admit(phys, &key, rank, gate)?;
            }
        }
        Ok(())
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn key(rng: &mut Rng, ty: &DataType, dup: bool) -> ScalarValue {
        let pool = if dup { 6 } else { 1 << 20 };
        let x = rng.below(pool) as i64 - (pool / 2) as i64;
        match ty {
            DataType::Int64 => ScalarValue::Int64(x),
            DataType::Timestamp => ScalarValue::Timestamp(x),
            _ => ScalarValue::Float64(match rng.below(if dup { 12 } else { 40 }) {
                0 => f64::NAN,
                1 => 0.0,
                2 => -0.0,
                3 => f64::INFINITY,
                4 => f64::NEG_INFINITY,
                _ => x as f64 / 7.0,
            }),
        }
    }

    fn chunk_of(
        rng: &mut Rng,
        ty: &DataType,
        rows: usize,
        nulls: bool,
        dup: bool,
        form: u64,
    ) -> DataChunk {
        let mut c = DataChunk::with_schema(std::slice::from_ref(ty), rows);
        for _ in 0..rows {
            if nulls && rng.below(4) == 0 {
                c.columns[0].push_null();
            } else {
                let k = key(rng, ty, dup);
                c.columns[0].push_scalar(&k, &mut c.arena).unwrap();
            }
        }
        c.row_count = rows;
        c.selection.reset_flat(rows);
        match form {
            1 => {
                let ix: Vec<u16> = (0..rows as u16).filter(|_| rng.below(3) != 0).collect();
                c.selection.set_indices(&ix);
            }
            2 => {
                let words: Vec<u64> = (0..rows.div_ceil(64))
                    .map(|_| rng.next() | rng.next())
                    .collect();
                c.selection.set_from_bitmap(&words, rows);
            }
            3 => {
                let ix: Vec<u16> = (0..rows as u16).filter(|_| rng.below(40) == 0).collect();
                c.selection.set_indices(&ix);
            }
            4 => {
                let mut ix: Vec<u16> = (0..rows as u16).collect();
                for i in (1..ix.len()).rev() {
                    ix.swap(i, rng.below(i as u64 + 1) as usize);
                }
                ix.truncate(rows / 2);
                c.selection.set_indices(&ix);
            }
            _ => {}
        }
        c
    }

    fn heap_rows(t: BoundedTopK<'_>) -> Vec<Vec<ScalarValue>> {
        t.finish()
    }

    #[test]
    fn the_sweep_feed_keeps_what_the_per_row_loop_keeps() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let tys = [DataType::Int64, DataType::Float64, DataType::Timestamp];
        let sizes = [1, 63, 64, 65, 1024, DEFAULT_CHUNK_CAP];
        let mut cases = 0;
        for ty in &tys {
            for dir in [SortDir::Asc, SortDir::Desc] {
                for nulls in [NullOrder::NullsFirst, NullOrder::NullsLast] {
                    for limit in [1usize, 25, 5000] {
                        for &has_nulls in &[false, true] {
                            for dup in [false, true] {
                                for form in 0..5u64 {
                                    for &size in &sizes {
                                        let kind = rank_kind(
                                            &ColumnVector::with_capacity(ty.clone(), 1).data,
                                        )
                                        .unwrap();
                                        let mut a = BoundedTopK::new(limit, 0);
                                        let mut b = BoundedTopK::new(limit, 0);
                                        let mut buf = Vec::new();
                                        for _ in 0..4 {
                                            let c =
                                                chunk_of(&mut rng, ty, size, has_nulls, dup, form);
                                            let col = &c.columns[0];
                                            feed_ranked(
                                                &mut a,
                                                &c,
                                                col,
                                                kind,
                                                (dir, nulls),
                                                &mut buf,
                                            )
                                            .unwrap();
                                            feed_reference(&mut b, &c, col, kind, (dir, nulls))
                                                .unwrap();
                                            assert_eq!(
                                                a.gate(kind),
                                                b.gate(kind),
                                                "{ty:?} {dir:?} {nulls:?} limit {limit} nulls {has_nulls} dup {dup} form {form} size {size}"
                                            );
                                        }
                                        // NaN is not equal to itself, so compare the printed rows.
                                        assert_eq!(
                                            format!("{:?}", heap_rows(a)),
                                            format!("{:?}", heap_rows(b))
                                        );
                                        cases += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(cases > 3000);
    }

    #[test]
    fn the_admit_pass_rechecks_a_limit_that_tightens_inside_the_chunk() {
        let ty = DataType::Int64;
        let kind = RankKind::Int64;
        let spec = (SortDir::Asc, NullOrder::NullsLast);
        let mut buf = Vec::new();
        let mut t = BoundedTopK::new_with_ledger(
            2,
            0,
            crate::handle::Shared::owned(std::sync::Arc::new(UnlimitedLedger::new())),
        );
        let mut seed = DataChunk::with_schema(std::slice::from_ref(&ty), 2);
        for v in [1000, 2000] {
            seed.columns[0]
                .push_scalar(&ScalarValue::Int64(v), &mut seed.arena)
                .unwrap();
        }
        seed.row_count = 2;
        seed.selection.reset_flat(2);
        feed_ranked(&mut t, &seed, &seed.columns[0], kind, spec, &mut buf).unwrap();
        // Every row of this chunk beats the limit of 2000 as it stood at the start, but only
        // the rows that still beat the tightened limit may be kept.
        let mut c = DataChunk::with_schema(std::slice::from_ref(&ty), 8);
        for v in [1900, 1800, 1700, 1600, 1500, 1400, 1300, 1200] {
            c.columns[0]
                .push_scalar(&ScalarValue::Int64(v), &mut c.arena)
                .unwrap();
        }
        c.row_count = 8;
        c.selection.reset_flat(8);
        feed_ranked(&mut t, &c, &c.columns[0], kind, spec, &mut buf).unwrap();
        assert_eq!(
            t.finish(),
            vec![
                vec![ScalarValue::Int64(1000)],
                vec![ScalarValue::Int64(1200)]
            ]
        );
    }
}
