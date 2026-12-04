//! The one key hash of join, group and partition: rapidhash v3 in its fast configuration (no
//! avalanche, no protection), on a 64-bit word or a byte string, chained across key columns.
//!
//! `hash_word(h, w)` is bit for bit `rapidhash_v3_nano_inline::<false, false>` over the eight
//! little-endian bytes of `w` with `h` as the seed field of the secrets, computed without forming
//! a byte slice; `hash_bytes` is the same function over any byte string. The first key column
//! starts from [`HASH_START`]. Every vector primitive of `sagax-simd` computes these bit for bit,
//! so build, probe, group update and partitioning never disagree. No type tag is mixed: key
//! equality is `total_cmp`, which crosses types only between Int64 and Float64, and a hash of
//! equal values must be equal (see `ScalarValue::key_hash`).

use rapidhash::v3::{RapidSecrets, rapidhash_v3_nano_inline};

/// Seed from which the secrets and the start of the running hash are derived at compile time.
pub const HASH_SEED: u64 = 0x5341_4741_585f_4b48;

/// The seven rapidhash secrets, fixed at compile time from [`HASH_SEED`].
pub const HASH_SECRETS: [u64; 7] = RapidSecrets::seed(HASH_SEED).secrets;

/// The value of the running hash before the first key column is mixed in. The crate premixes a
/// seed only while it builds secrets, so the running hash enters the seed field as it is.
pub const HASH_START: u64 = RapidSecrets::seed(HASH_SEED).seed;

/// The word mixed in place of the value of a NULL key cell.
pub const NULL_WORD: u64 = 0x9e37_79b9_7f4a_7c15;

/// Fold the 128-bit product of `a` and `b` to 64 bits (`lo ^ hi`): the last step of the nano form.
#[inline(always)]
pub const fn mum_xor(a: u64, b: u64) -> u64 {
    let r = (a as u128).wrapping_mul(b as u128);
    (r as u64) ^ ((r >> 64) as u64)
}

/// The two factors whose [`mum_xor`] is `hash_word(h, w)`.
#[inline(always)]
pub const fn word_ab(h: u64, w: u64) -> (u64, u64) {
    (w ^ HASH_SECRETS[1], w ^ (h ^ 8))
}

/// Mix the 64-bit word `w` into the running hash `h`.
#[inline(always)]
pub const fn hash_word(h: u64, w: u64) -> u64 {
    let (a, b) = word_ab(h, w);
    mum_xor(a, b)
}

#[inline(always)]
fn read<const N: usize>(bytes: &[u8], off: usize) -> [u8; N] {
    let mut out = [0u8; N];
    if let Some(src) = bytes.get(off..off + N) {
        out.copy_from_slice(src);
    }
    out
}

/// The two factors whose [`mum_xor`] is `hash_bytes(h, bytes)` for `bytes.len() <= 16`; for a
/// longer string the factors depend on a loop, and this returns the factors of its first 16 bytes
/// (use [`hash_bytes`] for those).
#[inline(always)]
pub fn short_ab(h: u64, bytes: &[u8]) -> (u64, u64) {
    let n = bytes.len();
    let (mut a, mut b, mut seed) = (0u64, 0u64, h);
    if n >= 8 {
        seed ^= n as u64;
        a = u64::from_le_bytes(read(bytes, 0));
        b = u64::from_le_bytes(read(bytes, n - 8));
    } else if n >= 4 {
        seed ^= n as u64;
        a = u64::from(u32::from_le_bytes(read(bytes, 0)));
        b = u64::from(u32::from_le_bytes(read(bytes, n - 4)));
    } else if n > 0 {
        let [first] = read::<1>(bytes, 0);
        let [mid] = read::<1>(bytes, n >> 1);
        let [last] = read::<1>(bytes, n - 1);
        a = (u64::from(first) << 45) | u64::from(last);
        b = u64::from(mid);
    }
    (a ^ HASH_SECRETS[1], b ^ seed)
}

/// Mix the byte string `bytes` into the running hash `h`, at every length by the nano form (two
/// equal values always take the same form).
#[inline]
pub fn hash_bytes(h: u64, bytes: &[u8]) -> u64 {
    if bytes.len() <= 16 {
        let (a, b) = short_ab(h, bytes);
        mum_xor(a, b)
    } else {
        rapidhash_v3_nano_inline::<false, false>(
            bytes,
            &RapidSecrets {
                seed: h,
                secrets: HASH_SECRETS,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn crate_hash(h: u64, bytes: &[u8]) -> u64 {
        rapidhash_v3_nano_inline::<false, false>(
            bytes,
            &RapidSecrets {
                seed: h,
                secrets: HASH_SECRETS,
            },
        )
    }

    #[test]
    fn hash_word_equals_the_crate_function_on_random_words_and_seeds() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for _ in 0..100_000 {
            let (h, w) = (rng.next(), rng.next());
            assert_eq!(hash_word(h, w), crate_hash(h, &w.to_le_bytes()));
        }
        for w in [0, 1, u64::MAX, NULL_WORD] {
            for h in [0, 1, u64::MAX, HASH_START] {
                assert_eq!(hash_word(h, w), crate_hash(h, &w.to_le_bytes()));
            }
        }
    }

    #[test]
    fn hash_bytes_equals_the_crate_function_at_every_length() {
        let mut rng = Rng(0x0fed_cba9_8765_4321);
        let pool: Vec<u8> = (0..300).map(|_| rng.next() as u8).collect();
        for len in 0..=200 {
            for _ in 0..50 {
                let off = (rng.next() % 90) as usize;
                let bytes = &pool[off..off + len];
                let h = rng.next();
                assert_eq!(hash_bytes(h, bytes), crate_hash(h, bytes), "len {len}");
            }
        }
    }

    #[test]
    fn startup_constants_come_from_the_crate_seed() {
        let s = RapidSecrets::seed(HASH_SEED);
        assert_eq!(HASH_START, s.seed);
        assert_eq!(HASH_SECRETS, s.secrets);
    }

    /// Spread of the fold of 1, 2 and 3 key columns over sequential, clustered and random keys:
    /// slot bits, the tag byte and the partition byte (bits below the tag) are each balanced, and
    /// no two keys share a whole hash.
    #[test]
    fn distribution_is_balanced_on_structured_and_random_keys() {
        const N: usize = 1 << 16;
        let mut rng = Rng(0xdead_beef_cafe_f00d);
        type Shape = (&'static str, fn(usize, &mut Rng) -> u64);
        let shapes: [Shape; 3] = [
            ("sequential", |i, _| i as u64),
            ("clustered", |i, _| {
                ((i as u64 / 64) << 32) | (i as u64 % 64)
            }),
            ("random", |_, r| r.next()),
        ];
        for (name, key) in shapes {
            for cols in 1..=3usize {
                let mut slots = vec![0u32; 1 << 12];
                let mut tags = vec![0u32; 256];
                let mut parts = vec![0u32; 256];
                let mut seen = std::collections::HashSet::new();
                for i in 0..N {
                    let mut h = HASH_START;
                    for c in 0..cols {
                        let k = key(i, &mut rng);
                        h = hash_word(
                            h,
                            if c == 0 {
                                k
                            } else {
                                k.rotate_left(17) ^ c as u64
                            },
                        );
                    }
                    slots[(h & 0xfff) as usize] += 1;
                    tags[((h >> 56) as u8).max(1) as usize] += 1;
                    parts[((h >> 48) & 0xff) as usize] += 1;
                    seen.insert(h);
                }
                let max_slot = *slots.iter().max().unwrap_or(&0);
                // mean 16 per slot, 6 sigma is 40 above it.
                assert!(max_slot <= 16 + 40, "{name} x{cols}: slot {max_slot}");
                let (tmax, tmin) = (
                    *tags[2..].iter().max().unwrap_or(&0),
                    *tags[2..].iter().min().unwrap_or(&0),
                );
                // mean 257 per tag, 6 sigma is 96.
                assert!(
                    tmax <= 257 + 100 && tmin >= 257 - 100,
                    "{name} x{cols}: tags {tmin}..{tmax}"
                );
                let (pmax, pmin) = (
                    *parts.iter().max().unwrap_or(&0),
                    *parts.iter().min().unwrap_or(&0),
                );
                assert!(
                    pmax <= 256 + 100 && pmin >= 256 - 100,
                    "{name} x{cols}: partitions {pmin}..{pmax}"
                );
                assert!(
                    seen.len() >= N - 2,
                    "{name} x{cols}: {} distinct of {N}",
                    seen.len()
                );
            }
        }
    }
}
