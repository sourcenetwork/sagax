//! Every tier of every hash primitive equals `ScalarValue::key_hash` per cell, at every length,
//! slice offset, validity bit offset and selection shape.

use sagax_core::{HASH_START, ScalarValue, SimdTier};
use sagax_simd::SimdTable;
use sagax_simd::hash::{RawView, ValidBits};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn tables() -> Vec<SimdTable> {
    [
        SimdTier::Scalar,
        SimdTier::Sse2,
        SimdTier::Avx2,
        SimdTier::Avx512,
        SimdTier::Neon,
        SimdTier::Simd128,
    ]
    .into_iter()
    .filter_map(SimdTable::for_tier)
    .collect()
}

/// A view of `bytes`: inline up to 12 bytes, else prefix and pointer (`bytes` must outlive it).
fn view(bytes: &[u8]) -> RawView {
    let mut raw = [0u8; 16];
    raw[..4].copy_from_slice(&(bytes.len() as u32).to_ne_bytes());
    if bytes.len() <= 12 {
        raw[4..4 + bytes.len()].copy_from_slice(bytes);
    } else {
        raw[4..8].copy_from_slice(&bytes[..4]);
        raw[8..].copy_from_slice(&(bytes.as_ptr() as usize).to_ne_bytes());
    }
    RawView(raw)
}

/// Selection shapes over `n` rows: none, every row, sparse, and one row.
fn selections(n: usize, rng: &mut Rng) -> Vec<Option<Vec<u16>>> {
    let sparse: Vec<u16> = (0..n as u16)
        .filter(|_| rng.next().is_multiple_of(3))
        .collect();
    let mut out = vec![None, Some((0..n as u16).collect()), Some(sparse)];
    if n > 0 {
        out.push(Some(vec![(rng.next() % n as u64) as u16]));
    }
    out
}

/// Expected hashes: the selected rows get `cell(i).key_hash(h)` (NULL when not valid), the others
/// keep their start.
fn expect(
    n: usize,
    h0: &[u64],
    sel: &Option<Vec<u16>>,
    valid: impl Fn(usize) -> bool,
    cell: impl Fn(usize) -> ScalarValue,
) -> Vec<u64> {
    let mut out = h0.to_vec();
    let rows: Vec<usize> = match sel {
        None => (0..n).collect(),
        Some(s) => s.iter().map(|&i| usize::from(i)).collect(),
    };
    for i in rows {
        let v = if valid(i) { cell(i) } else { ScalarValue::Null };
        out[i] = v.key_hash(h0[i]);
    }
    out
}

const I64_EDGES: [i64; 8] = [0, 1, -1, 3, i64::MIN, i64::MAX, 1 << 53, (1 << 53) + 1];
const F64_EDGES: [f64; 14] = [
    0.0,
    -0.0,
    3.0,
    -3.0,
    3.5,
    f64::NAN,
    -f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::MIN_POSITIVE / 2.0,
    9_223_372_036_854_775_808.0,
    -9_223_372_036_854_775_808.0,
    1e300,
    4503599627370495.5,
];

#[test]
fn fixed_width_primitives_equal_key_hash_in_every_tier() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let tables = tables();
    for len in (0..=130).chain([255, 256, 257, 1023, 1024, 1025]) {
        let i64s: Vec<i64> = (0..len)
            .map(|_| {
                let r = rng.next();
                if r.is_multiple_of(3) {
                    I64_EDGES[(r >> 8) as usize % 8]
                } else {
                    r as i64
                }
            })
            .collect();
        let f64s: Vec<f64> = (0..len)
            .map(|_| {
                let r = rng.next();
                match r % 4 {
                    0 => F64_EDGES[(r >> 8) as usize % F64_EDGES.len()],
                    1 => (r as i64 >> 20) as f64,
                    _ => f64::from_bits(r),
                }
            })
            .collect();
        let bools: Vec<u8> = (0..len).map(|_| (rng.next() & 1) as u8).collect();
        let h0: Vec<u64> = (0..len)
            .map(|_| {
                if rng.next().is_multiple_of(5) {
                    HASH_START
                } else {
                    rng.next()
                }
            })
            .collect();
        let bits: Vec<u8> = (0..len / 8 + 3).map(|_| rng.next() as u8).collect();
        for bit_offset in [0usize, 1, 3, 7] {
            let vb = ValidBits {
                bytes: &bits,
                bit_offset,
            };
            let is_valid = |i: usize| vb.get(i);
            for valid in [None, Some(vb)] {
                let ok = |i: usize| valid.is_none() || is_valid(i);
                for sel in selections(len, &mut rng) {
                    let sel_ref = sel.as_deref();
                    for t in &tables {
                        let mut h = h0.clone();
                        (t.hash_i64)(&i64s, valid, sel_ref, &mut h);
                        assert_eq!(
                            h,
                            expect(len, &h0, &sel, ok, |i| ScalarValue::Int64(i64s[i])),
                            "i64 {:?} len {len}",
                            t.tier
                        );
                        let mut h = h0.clone();
                        (t.hash_ts)(&i64s, valid, sel_ref, &mut h);
                        assert_eq!(
                            h,
                            expect(len, &h0, &sel, ok, |i| ScalarValue::Timestamp(i64s[i])),
                            "ts {:?} len {len}",
                            t.tier
                        );
                        let mut h = h0.clone();
                        (t.hash_f64)(&f64s, valid, sel_ref, &mut h);
                        assert_eq!(
                            h,
                            expect(len, &h0, &sel, ok, |i| ScalarValue::Float64(f64s[i])),
                            "f64 {:?} len {len}",
                            t.tier
                        );
                        let mut h = h0.clone();
                        (t.hash_bool)(&bools, valid, sel_ref, &mut h);
                        assert_eq!(
                            h,
                            expect(len, &h0, &sel, ok, |i| ScalarValue::Bool(bools[i] != 0)),
                            "bool {:?} len {len}",
                            t.tier
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn view_primitive_equals_key_hash_in_every_tier() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let tables = tables();
    // Values of length 0 to 40 that share their first 4, 12 and 16 bytes.
    let base: Vec<u8> = (0..64).map(|_| rng.next() as u8).collect();
    for len in (0..=130).chain([1023, 1024, 1025]) {
        let owned: Vec<Vec<u8>> = (0..len)
            .map(|_| {
                let l = (rng.next() % 41) as usize;
                let mut v = base[..l].to_vec();
                if l > 0 && rng.next().is_multiple_of(2) {
                    let at = (rng.next() as usize) % l;
                    v[at] ^= 1;
                }
                v
            })
            .collect();
        let views: Vec<RawView> = owned.iter().map(|b| view(b)).collect();
        let h0: Vec<u64> = (0..len).map(|_| rng.next()).collect();
        let bits: Vec<u8> = (0..len / 8 + 3).map(|_| rng.next() as u8).collect();
        for bit_offset in [0usize, 5] {
            let vb = ValidBits {
                bytes: &bits,
                bit_offset,
            };
            for valid in [None, Some(vb)] {
                let ok = |i: usize| valid.is_none() || vb.get(i);
                for sel in selections(len, &mut rng) {
                    for t in &tables {
                        let mut h = h0.clone();
                        // SAFETY: every long view points into `owned`, which outlives the call.
                        unsafe { (t.hash_view)(&views, valid, sel.as_deref(), &mut h) };
                        let want =
                            expect(len, &h0, &sel, ok, |i| ScalarValue::Bytes(owned[i].clone()));
                        assert_eq!(h, want, "view {:?} len {len}", t.tier);
                    }
                }
            }
        }
    }
}

#[test]
fn equal_keys_of_int_and_float_hash_alike_through_the_primitives() {
    for t in &tables() {
        let (mut a, mut b) = ([HASH_START; 4], [HASH_START; 4]);
        (t.hash_i64)(&[3, 0, -7, 1 << 53], None, None, &mut a);
        (t.hash_f64)(&[3.0, -0.0, -7.0, (1u64 << 53) as f64], None, None, &mut b);
        assert_eq!(a, b, "{:?}", t.tier);
    }
}
