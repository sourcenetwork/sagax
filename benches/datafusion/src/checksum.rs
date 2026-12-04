//! Result validation shared by both engines: a row hash folded column by column, summed
//! order-insensitively for unordered queries and position-weighted for ordered ones.
//!
//! Both engines call the same `step`/`fold_bytes`/`mix` functions, so a row hashes to the same
//! value whether it arrives as a typed column batch ([`BatchHasher`]) or as one row ([`RowHasher`]).

const MUL: u64 = 0x9E37_79B9_7F4A_7C15;
const SEED: u64 = 0x2545_F491_4F6C_DD1D;

#[inline]
fn step(h: u64, v: u64) -> u64 {
    h.wrapping_mul(MUL).wrapping_add(v)
}

#[inline]
fn fold_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for c in bytes.chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        h = step(h, u64::from_le_bytes(w));
    }
    step(h, bytes.len() as u64)
}

#[inline]
fn mix(mut h: u64) -> u64 {
    h ^= h >> 32;
    h = h.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 32;
    h = h.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^ (h >> 32)
}

/// Hashes one row cell by cell.
#[derive(Clone, Copy)]
pub struct RowHasher(u64);

impl Default for RowHasher {
    fn default() -> Self {
        Self(SEED)
    }
}

impl RowHasher {
    /// Fold an `i64` cell.
    #[inline]
    pub fn i64(&mut self, v: i64) {
        self.0 = step(self.0, v as u64);
    }

    /// Fold an `f64` cell by its bit pattern.
    #[inline]
    pub fn f64(&mut self, v: f64) {
        self.0 = step(self.0, v.to_bits());
    }

    /// Fold a string cell (bytes then length).
    #[inline]
    pub fn bytes(&mut self, v: &[u8]) {
        self.0 = fold_bytes(self.0, v);
    }

    /// Final mixed row hash.
    #[inline]
    pub fn finish(self) -> u64 {
        mix(self.0)
    }
}

/// Hashes many rows column-major: one running hash per row, one pass per column.
#[derive(Default)]
pub struct BatchHasher {
    rows: Vec<u64>,
}

impl BatchHasher {
    /// Hasher whose per-batch scratch holds `cap` rows without reallocating.
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            rows: Vec::with_capacity(cap),
        }
    }

    /// Start a batch of `n` rows.
    pub fn begin(&mut self, n: usize) {
        self.rows.clear();
        self.rows.resize(n, SEED);
    }

    /// Number of rows in the current batch.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether the current batch has no rows.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Fold one `i64` column (one value per row).
    #[inline]
    pub fn i64s(&mut self, vals: impl Iterator<Item = i64>) {
        for (h, v) in self.rows.iter_mut().zip(vals) {
            *h = step(*h, v as u64);
        }
    }

    /// Fold one `f64` column.
    #[inline]
    pub fn f64s(&mut self, vals: impl Iterator<Item = f64>) {
        for (h, v) in self.rows.iter_mut().zip(vals) {
            *h = step(*h, v.to_bits());
        }
    }

    /// Fold one string column.
    #[inline]
    pub fn strs<'a>(&mut self, vals: impl Iterator<Item = &'a [u8]>) {
        for (h, v) in self.rows.iter_mut().zip(vals) {
            *h = fold_bytes(*h, v);
        }
    }

    /// Order-insensitive sum of the final row hashes.
    pub fn sum(&self) -> u64 {
        self.rows.iter().fold(0u64, |a, &h| a.wrapping_add(mix(h)))
    }
}

/// Final `(rows, checksum)` of one query run, plus ordering violations seen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    /// Output row count.
    pub rows: u64,
    /// Wrapping checksum of the output.
    pub checksum: u64,
    /// Times the sort key increased between consecutive rows (ordered queries only).
    pub order_violations: u64,
}

impl Outcome {
    /// Add another partial outcome (wrapping), for unordered per-partition combines.
    pub fn add(&mut self, o: Outcome) {
        self.rows += o.rows;
        self.checksum = self.checksum.wrapping_add(o.checksum);
        self.order_violations += o.order_violations;
    }

    /// Fold a batch with the order-insensitive sum.
    pub fn add_unordered(&mut self, h: &BatchHasher) {
        self.rows += h.len() as u64;
        self.checksum = self.checksum.wrapping_add(h.sum());
    }

    /// Fold one unordered row hash.
    pub fn add_row_unordered(&mut self, row: RowHasher) {
        self.rows += 1;
        self.checksum = self.checksum.wrapping_add(row.finish());
    }
}

/// Ordered accumulator: weights each row hash by `position + 1` and checks the sort key never
/// increases (descending order).
#[derive(Default)]
pub struct Ordered {
    out: Outcome,
    last: Option<f64>,
}

impl Ordered {
    fn check(&mut self, key: f64) {
        if self.last.is_some_and(|l| key > l) {
            self.out.order_violations += 1;
        }
        self.last = Some(key);
    }

    /// Fold a hashed batch whose sort keys are `keys`.
    pub fn add_batch(&mut self, h: &BatchHasher, keys: impl Iterator<Item = f64>) {
        for (&row, key) in h.rows.iter().zip(keys) {
            self.check(key);
            self.out.rows += 1;
            self.out.checksum = self
                .out
                .checksum
                .wrapping_add(self.out.rows.wrapping_mul(mix(row)));
        }
    }

    /// Fold one row.
    pub fn add_row(&mut self, row: RowHasher, key: f64) {
        self.check(key);
        self.out.rows += 1;
        self.out.checksum = self
            .out
            .checksum
            .wrapping_add(self.out.rows.wrapping_mul(row.finish()));
    }

    /// The accumulated outcome so far.
    pub fn outcome(&self) -> Outcome {
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(i: i64, f: f64, s: &[u8]) -> RowHasher {
        let mut r = RowHasher::default();
        r.i64(i);
        r.f64(f);
        r.bytes(s);
        r
    }

    #[test]
    fn batch_matches_row_hash() {
        let ints = [1i64, -7, 42];
        let floats = [0.5f64, 1e9, -3.0];
        let strs: [&[u8]; 3] = [b"", b"DE", b"a-longer-than-eight-bytes"];
        let mut b = BatchHasher::default();
        b.begin(3);
        b.i64s(ints.iter().copied());
        b.f64s(floats.iter().copied());
        b.strs(strs.iter().copied());
        let expect = (0..3).fold(0u64, |a, i| {
            a.wrapping_add(row(ints[i], floats[i], strs[i]).finish())
        });
        assert_eq!(b.sum(), expect);
    }

    #[test]
    fn unordered_is_permutation_invariant() {
        let a = [row(1, 1.0, b"x"), row(2, 2.0, b"y"), row(3, 3.0, b"z")];
        let mut fwd = Outcome::default();
        let mut rev = Outcome::default();
        a.iter().for_each(|r| fwd.add_row_unordered(*r));
        a.iter().rev().for_each(|r| rev.add_row_unordered(*r));
        assert_eq!(fwd, rev);
        assert_eq!(fwd.rows, 3);
    }

    #[test]
    fn ordered_detects_swap_and_increase() {
        let r = [row(1, 3.0, b"a"), row(2, 2.0, b"b"), row(3, 1.0, b"c")];
        let keys = [3.0, 2.0, 1.0];
        let mut good = Ordered::default();
        r.iter().zip(keys).for_each(|(r, k)| good.add_row(*r, k));
        let good = good.outcome();
        assert_eq!(good.order_violations, 0);

        let mut swapped = Ordered::default();
        swapped.add_row(r[1], 2.0);
        swapped.add_row(r[0], 3.0);
        swapped.add_row(r[2], 1.0);
        let swapped = swapped.outcome();
        assert_eq!(swapped.order_violations, 1);
        assert_ne!(swapped.checksum, good.checksum);
    }

    #[test]
    fn ordered_batch_matches_rows() {
        let ints = [5i64, 4, 3];
        let keys = [9.0f64, 8.0, 7.0];
        let mut b = BatchHasher::default();
        b.begin(3);
        b.i64s(ints.iter().copied());
        b.f64s(keys.iter().copied());
        let mut by_batch = Ordered::default();
        by_batch.add_batch(&b, keys.iter().copied());
        let mut by_row = Ordered::default();
        for i in 0..3 {
            let mut r = RowHasher::default();
            r.i64(ints[i]);
            r.f64(keys[i]);
            by_row.add_row(r, keys[i]);
        }
        assert_eq!(by_batch.outcome(), by_row.outcome());
    }

    #[test]
    fn string_length_and_content_both_matter() {
        assert_ne!(row(0, 0.0, b"ab").finish(), row(0, 0.0, b"ab\0").finish());
        assert_ne!(row(0, 0.0, b"ab").finish(), row(0, 0.0, b"ac").finish());
    }
}
