//! Every scalar filter kernel and every detected tier's filter kernel equals a plain reference
//! loop over `cmp_i64_op` / `cmp_f64_op`, for all kinds, lengths, edge values and output states.

use sagax_core::SimdTier;
use sagax_simd::scalar::{cmp_f64_op, cmp_i64_op};
use sagax_simd::{CmpKind, SimdTable};

const OPS: [CmpKind; 6] = [
    CmpKind::Eq,
    CmpKind::Ne,
    CmpKind::Lt,
    CmpKind::Le,
    CmpKind::Gt,
    CmpKind::Ge,
];
const LENS: [usize; 15] = [
    0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1_000, 65_535, 65_536, 70_000,
];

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

/// Deterministic mix of edge values, runs of equal values and pseudo random ones.
fn i64_data(len: usize, salt: usize) -> Vec<i64> {
    const EDGE: [i64; 7] = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
    (0..len)
        .map(|i| match (i / 29 + salt) % 5 {
            0 => 5,
            1 => EDGE[(i * 7 + salt) % EDGE.len()],
            2 => (i as i64 * 31 + salt as i64) % 11 - 5,
            3 => 4 + (i % 3) as i64,
            _ => 5 + (i % 2) as i64 - 1,
        })
        .collect()
}

fn f64_data(len: usize, salt: usize) -> Vec<f64> {
    const EDGE: [f64; 10] = [
        f64::NAN,
        -0.0,
        0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN,
        f64::MAX,
        f64::MIN_POSITIVE,
        1.5,
        -1.5,
    ];
    (0..len)
        .map(|i| match (i / 23 + salt) % 4 {
            0 => 1.5,
            1 => EDGE[(i * 3 + salt) % EDGE.len()],
            2 => ((i as i64 * 17 + salt as i64) % 7 - 3) as f64 * 0.5,
            _ => 100.0,
        })
        .collect()
}

fn params_i64() -> [i64; 6] {
    [i64::MIN, -1, 0, 5, i64::MAX, 4]
}

fn params_f64() -> [f64; 7] {
    [
        f64::NAN,
        -0.0,
        0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1.5,
        100.0,
    ]
}

/// Output vectors in the states a caller can hand over.
fn out_states(cands: usize) -> Vec<Vec<u16>> {
    let mut stale = vec![7u16; 100];
    stale.reserve(cands);
    vec![
        Vec::new(),
        stale,
        Vec::with_capacity(cands),
        Vec::with_capacity(cands + 17),
    ]
}

fn ref_idx<T: Copy>(a: &[T], b: &[T], op: CmpKind, f: fn(T, T, CmpKind) -> bool) -> Vec<u16> {
    let n = a.len().min(b.len()).min(u16::MAX as usize);
    (0..n)
        .filter(|&i| f(a[i], b[i], op))
        .map(|i| i as u16)
        .collect()
}

fn ref_bitmap<T: Copy>(
    vals: &[T],
    p: T,
    op: CmpKind,
    words: usize,
    f: fn(T, T, CmpKind) -> bool,
) -> Vec<u64> {
    let mut out = vec![0u64; words];
    for (i, &v) in vals.iter().enumerate() {
        if i / 64 < words && f(v, p, op) {
            out[i / 64] |= 1 << (i % 64);
        }
    }
    out
}

fn ref_selected<T: Copy>(
    vals: &[T],
    sel: &[u16],
    p: T,
    op: CmpKind,
    f: fn(T, T, CmpKind) -> bool,
) -> Vec<u16> {
    sel.iter()
        .copied()
        .filter(|&i| vals.get(i as usize).is_some_and(|&v| f(v, p, op)))
        .collect()
}

fn selections(len: usize) -> Vec<Vec<u16>> {
    let n = len.min(u16::MAX as usize);
    let mut v = vec![vec![]];
    if n > 0 {
        v.push(vec![0, 0, 0]);
        v.push((0..n as u16).collect());
        v.push((0..n as u16).rev().step_by(3).collect());
    }
    // indices at and past the end of the values, duplicates and unordered
    v.push(vec![len.min(65_535) as u16, 65_535, 3, 3, 1, 0]);
    v
}

#[test]
fn i64_param_and_col_kernels_equal_reference() {
    for t in tables() {
        for &len in &LENS {
            let a = i64_data(len, 0);
            let b = i64_data(len, 2);
            for op in OPS {
                for &p in &params_i64() {
                    let want = ref_idx(&a, &vec![p; len], op, cmp_i64_op);
                    for mut out in out_states(len) {
                        (t.filter_i64_param)(&a, op, p, &mut out);
                        assert_eq!(out, want, "param {:?} {op:?} len {len} p {p}", t.tier);
                    }
                }
                let want = ref_idx(&a, &b, op, cmp_i64_op);
                for mut out in out_states(len) {
                    (t.filter_i64_col)(&a, op, &b, &mut out);
                    assert_eq!(out, want, "col {:?} {op:?} len {len}", t.tier);
                }
            }
        }
    }
}

#[test]
fn f64_param_and_col_kernels_equal_reference() {
    for t in tables() {
        for &len in &LENS {
            let a = f64_data(len, 0);
            let b = f64_data(len, 1);
            for op in OPS {
                for &p in &params_f64() {
                    let want = ref_idx(&a, &vec![p; len], op, cmp_f64_op);
                    for mut out in out_states(len) {
                        (t.filter_f64_param)(&a, op, p, &mut out);
                        assert_eq!(out, want, "param {:?} {op:?} len {len} p {p}", t.tier);
                    }
                }
                let want = ref_idx(&a, &b, op, cmp_f64_op);
                for mut out in out_states(len) {
                    (t.filter_f64_col)(&a, op, &b, &mut out);
                    assert_eq!(out, want, "col {:?} {op:?} len {len}", t.tier);
                }
            }
        }
    }
}

#[test]
fn bitmap_kernels_equal_reference_with_oversized_outputs() {
    for t in tables() {
        for &len in &LENS {
            let ai = i64_data(len, 1);
            let af = f64_data(len, 3);
            for op in OPS {
                for extra in [0usize, 1, 3] {
                    let words = len.div_ceil(64) + extra;
                    for &p in &params_i64() {
                        let want = ref_bitmap(&ai, p, op, words, cmp_i64_op);
                        let mut out = vec![u64::MAX; words];
                        (t.filter_i64_param_bitmap)(&ai, op, p, &mut out);
                        assert_eq!(out, want, "i64 bitmap {:?} {op:?} len {len}", t.tier);
                    }
                    for &p in &params_f64() {
                        let want = ref_bitmap(&af, p, op, words, cmp_f64_op);
                        let mut out = vec![u64::MAX; words];
                        (t.filter_f64_param_bitmap)(&af, op, p, &mut out);
                        assert_eq!(out, want, "f64 bitmap {:?} {op:?} len {len}", t.tier);
                    }
                }
                // output shorter than the rows need: only the words that exist are written
                if len > 64 {
                    let words = len.div_ceil(64) - 1;
                    let want = ref_bitmap(&ai, 5, op, words, cmp_i64_op);
                    let mut out = vec![u64::MAX; words];
                    (t.filter_i64_param_bitmap)(&ai, op, 5, &mut out);
                    assert_eq!(out, want, "short i64 bitmap {:?} {op:?} len {len}", t.tier);
                    for p in [1.5, f64::NAN] {
                        let want = ref_bitmap(&af, p, op, words, cmp_f64_op);
                        let mut out = vec![u64::MAX; words];
                        (t.filter_f64_param_bitmap)(&af, op, p, &mut out);
                        assert_eq!(out, want, "short f64 bitmap {:?} {op:?} len {len}", t.tier);
                    }
                }
            }
        }
    }
}

#[test]
fn selected_kernels_equal_reference() {
    for t in tables() {
        for &len in &[0usize, 1, 7, 9, 64, 65, 1_000, 65_535, 70_000] {
            let ai = i64_data(len, 4);
            let af = f64_data(len, 2);
            for sel in selections(len) {
                for op in OPS {
                    for &p in &params_i64() {
                        let want = ref_selected(&ai, &sel, p, op, cmp_i64_op);
                        for mut out in out_states(sel.len()) {
                            (t.filter_i64_selected)(&ai, &sel, op, p, &mut out);
                            assert_eq!(out, want, "sel i64 {:?} {op:?} len {len}", t.tier);
                        }
                    }
                    for &p in &params_f64() {
                        let want = ref_selected(&af, &sel, p, op, cmp_f64_op);
                        for mut out in out_states(sel.len()) {
                            (t.filter_f64_selected)(&af, &sel, op, p, &mut out);
                            assert_eq!(out, want, "sel f64 {:?} {op:?} len {len}", t.tier);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn all_match_and_none_match_runs() {
    for t in tables() {
        for &len in &[17usize, 64, 65, 1_000, 70_000] {
            let same = vec![9i64; len];
            for op in OPS {
                let mut out = Vec::new();
                (t.filter_i64_param)(&same, op, 9, &mut out);
                let all = matches!(op, CmpKind::Eq | CmpKind::Le | CmpKind::Ge);
                let n = len.min(u16::MAX as usize);
                assert_eq!(out.len(), if all { n } else { 0 }, "{:?} {op:?}", t.tier);
                if all {
                    assert!(out.iter().enumerate().all(|(i, &x)| x as usize == i));
                }
            }
        }
    }
}

#[test]
fn col_kernels_with_equal_edge_values_on_both_sides() {
    const F: [f64; 7] = [f64::NAN, -0.0, 0.0, f64::INFINITY, f64::MIN, f64::MAX, 1.5];
    const I: [i64; 4] = [i64::MIN, i64::MAX, 0, -1];
    for t in tables() {
        for len in [1usize, 7, 8, 9, 19, 64, 70] {
            for op in OPS {
                for (e, &fv) in F.iter().enumerate() {
                    // Same edge on both sides everywhere, except one lane that differs.
                    let a = vec![fv; len];
                    for odd in [0, len / 2, len - 1] {
                        let mut b = a.clone();
                        b[odd] = 1.0;
                        let want = ref_idx(&a, &b, op, cmp_f64_op);
                        let mut out = vec![7u16; 2];
                        (t.filter_f64_col)(&a, op, &b, &mut out);
                        assert_eq!(
                            out, want,
                            "f64 col {:?} {op:?} len {len} e {e} odd {odd}",
                            t.tier
                        );
                    }
                }
                for (e, &iv) in I.iter().enumerate() {
                    let a = vec![iv; len];
                    let mut b = a.clone();
                    b[len / 2] = 1;
                    let want = ref_idx(&a, &b, op, cmp_i64_op);
                    let mut out = vec![7u16; 2];
                    (t.filter_i64_col)(&a, op, &b, &mut out);
                    assert_eq!(out, want, "i64 col {:?} {op:?} len {len} e {e}", t.tier);
                }
            }
        }
    }
}
