//! Every tier of every aggregate primitive equals a plain fold over the selected valid rows, at
//! every length, slice offset, validity bit offset and selection shape; Float64 forms are
//! bit-equal to the sequential fold; an Int64 sum is exact in `i128`.

use sagax_core::SimdTier;
use sagax_core::types::canon_f64_cmp;
use sagax_simd::SimdTable;
use sagax_simd::agg::{ExtF64, ExtI64, SumF64, SumInt, SumMixed};
use sagax_simd::hash::ValidBits;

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

/// The rows a primitive must visit, in order: selected and valid.
fn visited(n: usize, sel: &Option<Vec<u16>>, valid: Option<ValidBits<'_>>) -> Vec<usize> {
    let all: Vec<usize> = match sel {
        None => (0..n).collect(),
        Some(s) => s.iter().map(|&i| usize::from(i)).collect(),
    };
    all.into_iter()
        .filter(|&r| valid.is_none_or(|v| v.get(r)))
        .collect()
}

fn word(rng: &mut Rng) -> i64 {
    match rng.next() % 5 {
        0 => i64::MAX - (rng.next() % 4) as i64,
        1 => i64::MIN + (rng.next() % 4) as i64,
        2 => (rng.next() % 7) as i64 - 3,
        _ => rng.next() as i64,
    }
}

fn float(rng: &mut Rng) -> f64 {
    match rng.next() % 8 {
        0 => -0.0,
        1 => 0.0,
        2 => f64::NAN,
        3 => (rng.next() % 9) as f64 - 4.0,
        _ => f64::from_bits(rng.next()) * 1e-300 + (rng.next() % 1000) as f64 * 0.1,
    }
}

const GROUPS: usize = 5;

#[test]
fn every_tier_equals_the_plain_fold() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for tbl in tables() {
        let agg = tbl.agg;
        for n in (0..=70usize).chain([127, 128, 129, 1024]) {
            for off in [0usize, 1, 3] {
                let ints: Vec<i64> = (0..n + off).map(|_| word(&mut rng)).collect();
                let flts: Vec<f64> = (0..n + off).map(|_| float(&mut rng)).collect();
                let (ints, flts) = (&ints[off..], &flts[off..]);
                let gids: Vec<u32> = (0..n)
                    .map(|_| (rng.next() % GROUPS as u64) as u32)
                    .collect();
                let bytes: Vec<u8> = (0..n / 8 + 3).map(|_| rng.next() as u8).collect();
                for bit_offset in [0usize, 3, 7] {
                    let vb = Some(ValidBits {
                        bytes: &bytes,
                        bit_offset,
                    });
                    for valid in [None, vb] {
                        for sel in selections(n, &mut rng) {
                            // The bit buffer covers `bit_offset + n` bits for every n above.
                            let rows = visited(n, &sel, valid);
                            let s = sel.as_deref();
                            check_all(&agg, n, ints, flts, &gids, valid, s, &rows);
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_all(
    agg: &sagax_simd::agg::AggPrims,
    n: usize,
    ints: &[i64],
    flts: &[f64],
    gids: &[u32],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    rows: &[usize],
) {
    // Count.
    let mut c = 7i64;
    (agg.count_reduce)(n, valid, sel, &mut c);
    assert_eq!(c, 7 + rows.len() as i64, "count_reduce n {n}");
    let mut cs = vec![1i64; GROUPS];
    (agg.count_grouped)(n, valid, sel, gids, &mut cs).expect("count_grouped");
    let mut want = vec![1i64; GROUPS];
    rows.iter().for_each(|&r| want[gids[r] as usize] += 1);
    assert_eq!(cs, want, "count_grouped n {n}");

    // Int64 Sum: exact i128, and the state is composable over a prior state.
    let mut st = SumInt::default();
    st.add(5);
    (agg.sum_int_reduce)(ints, valid, sel, &mut st);
    let total: i128 = 5 + rows.iter().map(|&r| i128::from(ints[r])).sum::<i128>();
    assert_eq!(st.total(), total, "sum_int_reduce n {n}");
    assert_eq!(st.count, rows.len() as u64);
    let mut sg = vec![SumInt::default(); GROUPS];
    (agg.sum_int_grouped)(ints, valid, sel, gids, &mut sg).expect("sum_int_grouped");
    for (g, s) in sg.iter().enumerate() {
        let w: i128 = rows
            .iter()
            .filter(|&&r| gids[r] as usize == g)
            .map(|&r| i128::from(ints[r]))
            .sum();
        assert_eq!(s.total(), w, "sum_int_grouped n {n} group {g}");
    }

    // Float64 Sum: bit-equal to the sequential fold starting at the prior state.
    let mut fs = SumF64 {
        sum: 0.25,
        count: 1,
    };
    (agg.sum_f64_reduce)(flts, valid, sel, &mut fs);
    let seq = rows.iter().fold(0.25f64, |a, &r| a + flts[r]);
    assert_eq!(bits(fs.sum), bits(seq), "sum_f64_reduce n {n}");
    assert_eq!(fs.count, 1 + rows.len() as u64);
    let mut fg = vec![SumF64::default(); GROUPS];
    (agg.sum_f64_grouped)(flts, valid, sel, gids, &mut fg).expect("sum_f64_grouped");
    for (g, s) in fg.iter().enumerate() {
        let w = rows
            .iter()
            .filter(|&&r| gids[r] as usize == g)
            .fold(0.0f64, |a, &r| a + flts[r]);
        assert_eq!(bits(s.sum), bits(w), "sum_f64_grouped n {n} group {g}");
    }

    // Avg of Int64: f64 in row order.
    let mut av = SumF64::default();
    (agg.avg_int_reduce)(ints, valid, sel, &mut av);
    let seq = rows.iter().fold(0.0f64, |a, &r| a + ints[r] as f64);
    assert_eq!(bits(av.sum), bits(seq), "avg_int_reduce n {n}");
    let mut ag = vec![SumF64::default(); GROUPS];
    (agg.avg_int_grouped)(ints, valid, sel, gids, &mut ag).expect("avg_int_grouped");
    for (g, s) in ag.iter().enumerate() {
        let w = rows
            .iter()
            .filter(|&&r| gids[r] as usize == g)
            .fold(0.0f64, |a, &r| a + ints[r] as f64);
        assert_eq!(bits(s.sum), bits(w), "avg_int_grouped n {n} group {g}");
    }

    // Mixed Sum: both columns feed one state, Int64 first then Float64.
    let mut mx = SumMixed::default();
    (agg.sum_mixed_int_reduce)(ints, valid, sel, &mut mx);
    (agg.sum_mixed_f64_reduce)(flts, valid, sel, &mut mx);
    let mut fl = rows.iter().fold(0.0f64, |a, &r| a + ints[r] as f64);
    fl = rows.iter().fold(fl, |a, &r| a + flts[r]);
    assert_eq!(bits(mx.float), bits(fl), "mixed float n {n}");
    assert_eq!(
        mx.int_total(),
        rows.iter().map(|&r| i128::from(ints[r])).sum::<i128>()
    );
    assert_eq!(mx.has_float, u64::from(!rows.is_empty()));
    assert_eq!(mx.count, 2 * rows.len() as u64);
    let mut mg = vec![SumMixed::default(); GROUPS];
    (agg.sum_mixed_int_grouped)(ints, valid, sel, gids, &mut mg).expect("mixed int");
    (agg.sum_mixed_f64_grouped)(flts, valid, sel, gids, &mut mg).expect("mixed f64");
    for (g, s) in mg.iter().enumerate() {
        let in_g: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|&r| gids[r] as usize == g)
            .collect();
        let f = in_g.iter().fold(0.0f64, |a, &r| a + ints[r] as f64);
        let f = in_g.iter().fold(f, |a, &r| a + flts[r]);
        assert_eq!(bits(s.float), bits(f), "mixed grouped n {n} group {g}");
        assert_eq!(s.has_float, u64::from(!in_g.is_empty()));
    }

    // Min and Max.
    for max in [false, true] {
        let pick_i = |it: &mut dyn Iterator<Item = usize>| {
            it.map(|r| ints[r])
                .reduce(|a, b| if max { a.max(b) } else { a.min(b) })
        };
        let mut e = ExtI64::default();
        if max {
            (agg.max_int_reduce)(ints, valid, sel, &mut e);
        } else {
            (agg.min_int_reduce)(ints, valid, sel, &mut e);
        }
        let want = pick_i(&mut rows.iter().copied());
        assert_eq!(
            (e.valid == 1).then_some(e.val),
            want,
            "ext_int n {n} max {max}"
        );
        let mut eg = vec![ExtI64::default(); GROUPS];
        if max {
            (agg.max_int_grouped)(ints, valid, sel, gids, &mut eg).expect("max_int_grouped");
        } else {
            (agg.min_int_grouped)(ints, valid, sel, gids, &mut eg).expect("min_int_grouped");
        }
        for (g, s) in eg.iter().enumerate() {
            let w = pick_i(&mut rows.iter().copied().filter(|&r| gids[r] as usize == g));
            assert_eq!(
                (s.valid == 1).then_some(s.val),
                w,
                "ext_int grouped group {g}"
            );
        }

        // Float64: the first of equal values wins under the canonical order.
        let pick_f = |it: &mut dyn Iterator<Item = usize>| {
            it.map(|r| flts[r]).reduce(|a, b| {
                let o = canon_f64_cmp(b, a);
                let take = if max { o.is_gt() } else { o.is_lt() };
                if take { b } else { a }
            })
        };
        let mut ef = ExtF64::default();
        if max {
            (agg.max_f64_reduce)(flts, valid, sel, &mut ef);
        } else {
            (agg.min_f64_reduce)(flts, valid, sel, &mut ef);
        }
        let want = pick_f(&mut rows.iter().copied());
        assert_eq!(
            (ef.valid == 1).then_some(ef.val.to_bits()),
            want.map(f64::to_bits),
            "ext_f64 n {n} max {max}"
        );
        let mut efg = vec![ExtF64::default(); GROUPS];
        if max {
            (agg.max_f64_grouped)(flts, valid, sel, gids, &mut efg).expect("max_f64_grouped");
        } else {
            (agg.min_f64_grouped)(flts, valid, sel, gids, &mut efg).expect("min_f64_grouped");
        }
        for (g, s) in efg.iter().enumerate() {
            let w = pick_f(&mut rows.iter().copied().filter(|&r| gids[r] as usize == g));
            assert_eq!(
                (s.valid == 1).then_some(s.val.to_bits()),
                w.map(f64::to_bits),
                "ext_f64 grouped group {g}"
            );
        }
    }
}

#[test]
fn an_int64_sum_keeps_no_f64() {
    // Two values whose f64 sum is inexact and whose total leaves i64: the i128 total is exact.
    let vals = [i64::MAX, i64::MAX, 1, i64::MIN, 3];
    for tbl in tables() {
        let mut st = SumInt::default();
        (tbl.agg.sum_int_reduce)(&vals, None, None, &mut st);
        let want: i128 = vals.iter().map(|&v| i128::from(v)).sum();
        assert_eq!(st.total(), want, "tier {:?}", tbl.tier);
        assert!(st.total() > i128::from(i64::MAX) || vals.len() < 3);

        // A dense run long enough for the vector loop, every value at an extreme.
        let big = vec![i64::MAX; 100_003];
        let mut st = SumInt::default();
        (tbl.agg.sum_int_reduce)(&big, None, None, &mut st);
        assert_eq!(st.total(), i128::from(i64::MAX) * 100_003);
        let small = vec![i64::MIN; 100_003];
        let mut st = SumInt::default();
        (tbl.agg.sum_int_reduce)(&small, None, None, &mut st);
        assert_eq!(st.total(), i128::from(i64::MIN) * 100_003);
    }
}

#[test]
fn a_group_id_outside_the_table_fails_the_call() {
    for tbl in tables() {
        let mut out = vec![SumInt::default(); 2];
        let r = (tbl.agg.sum_int_grouped)(&[1, 2], None, None, &[0, 2], &mut out);
        assert!(r.is_err(), "tier {:?}", tbl.tier);
        let mut counts = vec![0i64; 2];
        assert!((tbl.agg.count_grouped)(2, None, None, &[5, 0], &mut counts).is_err());
    }
}

#[test]
fn a_float_sum_adds_in_row_order_not_pairwise() {
    // Chosen so that any other association gives a different bit pattern.
    let vals = [1e16, 1.0, -1e16, 1.0, 1.0, 1e-3, 3.0, -7.5];
    let seq = vals.iter().fold(0.0f64, |a, &v| a + v);
    for tbl in tables() {
        let mut st = SumF64::default();
        (tbl.agg.sum_f64_reduce)(&vals, None, None, &mut st);
        assert_eq!(bits(st.sum), bits(seq), "tier {:?}", tbl.tier);
    }
}

/// The bits of a sum with every NaN folded to one: which NaN a float add returns is the
/// hardware's choice, so only "is NaN" is compared.
fn bits(x: f64) -> u64 {
    if x.is_nan() {
        f64::NAN.to_bits()
    } else {
        x.to_bits()
    }
}
