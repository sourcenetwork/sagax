// Expected behaviour: master plan 2.12 & 6.1 (every available CPU tier matches scalar
// primitive on generated vectors at every length and offset).

use ephyra::{Config, Source};
use sagax::{CmpKind, RawView, ScalarValue, SimdTable, SimdTier, ValidBits};
use sagax_pbt::check_source;

#[test]
fn prop_simd_tiers_equal_scalar() {
    let scalar = SimdTable::scalar();
    let available: Vec<SimdTable> = [
        SimdTier::Sse2,
        SimdTier::Avx2,
        SimdTier::Avx512,
        SimdTier::Neon,
        SimdTier::Simd128,
    ]
    .into_iter()
    .filter_map(SimdTable::for_tier)
    .collect();

    check_source(&Config::default().tests(150), |g: &mut Source| {
        let len = g.int(0usize..=1035);
        let a: Vec<i64> = (0..len).map(|_| g.int(-1000i64..=1000)).collect();
        let b: Vec<i64> = (0..len).map(|_| g.int(-1000i64..=1000)).collect();
        let fa: Vec<f32> = (0..len)
            .map(|_| g.int(-100i32..=100) as f32 * 0.25)
            .collect();
        let fb: Vec<f32> = (0..len)
            .map(|_| g.int(-100i32..=100) as f32 * 0.25)
            .collect();
        let param = g.int(-500i64..=500);
        let ops = [
            CmpKind::Eq,
            CmpKind::Ne,
            CmpKind::Lt,
            CmpKind::Le,
            CmpKind::Gt,
            CmpKind::Ge,
        ];
        let op = *g.pick(&ops);

        let mut s_out = vec![0i64; len];
        let mut s_idx = Vec::new();
        (scalar.add_i64)(&a, &b, &mut s_out);
        (scalar.filter_i64_param)(&a, op, param, &mut s_idx);
        let mut s_sum = sagax::SumInt::default();
        (scalar.agg.sum_int_reduce)(&a, None, None, &mut s_sum);
        let s_dot = (scalar.dot_f32)(&fa, &fb);
        let s_cos = (scalar.cosine_f32)(&fa, &fb);

        for tbl in &available {
            let mut t_out = vec![0i64; len];
            let mut t_idx = Vec::new();
            (tbl.add_i64)(&a, &b, &mut t_out);
            if t_out != s_out {
                return Err(format!("add_i64 mismatch on {:?}", tbl.tier));
            }
            (tbl.filter_i64_param)(&a, op, param, &mut t_idx);
            if t_idx != s_idx {
                return Err(format!("filter_i64_param mismatch on {:?}", tbl.tier));
            }
            let mut t_sum = sagax::SumInt::default();
            (tbl.agg.sum_int_reduce)(&a, None, None, &mut t_sum);
            if t_sum != s_sum {
                return Err(format!("sum_int_reduce mismatch on {:?}", tbl.tier));
            }
            if ((tbl.dot_f32)(&fa, &fb) - s_dot).abs() > 1e-6 {
                return Err(format!("dot_f32 mismatch on {:?}", tbl.tier));
            }
            if ((tbl.cosine_f32)(&fa, &fb) - s_cos).abs() > 1e-6 {
                return Err(format!("cosine_f32 mismatch on {:?}", tbl.tier));
            }
        }
        Ok(())
    })
    .assert_passed();
}

#[test]
fn prop_filter_kernels_equal_reference_loops() {
    use std::cmp::Ordering;

    // Independent statement of the canonical order: -0.0 == 0.0, every NaN equal and greatest.
    fn ord_f64(a: f64, b: f64) -> Ordering {
        match (a.is_nan(), b.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            _ => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
        }
    }
    fn cmp_f64_op(a: f64, b: f64, op: CmpKind) -> bool {
        let o = ord_f64(a, b);
        match op {
            CmpKind::Eq => o == Ordering::Equal,
            CmpKind::Ne => o != Ordering::Equal,
            CmpKind::Lt => o == Ordering::Less,
            CmpKind::Le => o != Ordering::Greater,
            CmpKind::Gt => o == Ordering::Greater,
            CmpKind::Ge => o != Ordering::Less,
        }
    }
    fn cmp_i64_op(a: i64, b: i64, op: CmpKind) -> bool {
        match op {
            CmpKind::Eq => a == b,
            CmpKind::Ne => a != b,
            CmpKind::Lt => a < b,
            CmpKind::Le => a <= b,
            CmpKind::Gt => a > b,
            CmpKind::Ge => a >= b,
        }
    }

    let tables: Vec<SimdTable> = [
        SimdTier::Scalar,
        SimdTier::Sse2,
        SimdTier::Avx2,
        SimdTier::Avx512,
        SimdTier::Neon,
        SimdTier::Simd128,
    ]
    .into_iter()
    .filter_map(SimdTable::for_tier)
    .collect();
    let ops = [
        CmpKind::Eq,
        CmpKind::Ne,
        CmpKind::Lt,
        CmpKind::Le,
        CmpKind::Gt,
        CmpKind::Ge,
    ];
    let specials = [
        f64::NAN,
        -0.0,
        0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1.0,
        -1.0,
    ];

    check_source(&Config::default().tests(150), |g: &mut Source| {
        let len = g.int(0usize..=300);
        let op = *g.pick(&ops);
        let ai: Vec<i64> = (0..len)
            .map(|_| match g.int(0u8..=5) {
                0 => i64::MIN,
                1 => i64::MAX,
                _ => g.int(-4i64..=4),
            })
            .collect();
        let af: Vec<f64> = (0..len)
            .map(|_| {
                if g.int(0u8..=2) == 0 {
                    *g.pick(&specials)
                } else {
                    g.int(-4i32..=4) as f64 * 0.5
                }
            })
            .collect();
        let bi: Vec<i64> = (0..len)
            .map(|i| {
                if g.int(0u8..=2) == 0 {
                    ai[i]
                } else {
                    g.int(-4i64..=4)
                }
            })
            .collect();
        let bf: Vec<f64> = (0..len)
            .map(|i| {
                if g.int(0u8..=2) == 0 {
                    af[i]
                } else {
                    *g.pick(&specials)
                }
            })
            .collect();
        let want_ci: Vec<u16> = (0..len)
            .filter(|&i| cmp_i64_op(ai[i], bi[i], op))
            .map(|i| i as u16)
            .collect();
        let want_cf: Vec<u16> = (0..len)
            .filter(|&i| cmp_f64_op(af[i], bf[i], op))
            .map(|i| i as u16)
            .collect();
        let pi = g.int(-4i64..=4);
        let pf = *g.pick(&specials);
        let sel: Vec<u16> = (0..g.int(0usize..=40))
            .map(|_| g.int(0u16..=(len as u16).saturating_add(3)))
            .collect();
        let words = len.div_ceil(64) + g.int(0usize..=2);

        let want_i: Vec<u16> = (0..len)
            .filter(|&i| cmp_i64_op(ai[i], pi, op))
            .map(|i| i as u16)
            .collect();
        let want_f: Vec<u16> = (0..len)
            .filter(|&i| cmp_f64_op(af[i], pf, op))
            .map(|i| i as u16)
            .collect();
        let want_si: Vec<u16> = sel
            .iter()
            .copied()
            .filter(|&i| ai.get(i as usize).is_some_and(|&v| cmp_i64_op(v, pi, op)))
            .collect();
        let want_sf: Vec<u16> = sel
            .iter()
            .copied()
            .filter(|&i| af.get(i as usize).is_some_and(|&v| cmp_f64_op(v, pf, op)))
            .collect();
        let mut want_bi = vec![0u64; words];
        let mut want_bf = vec![0u64; words];
        for i in 0..len {
            if cmp_i64_op(ai[i], pi, op) {
                want_bi[i / 64] |= 1 << (i % 64);
            }
            if cmp_f64_op(af[i], pf, op) {
                want_bf[i / 64] |= 1 << (i % 64);
            }
        }

        for t in &tables {
            let mut out = vec![9u16; 3];
            (t.filter_i64_col)(&ai, op, &bi, &mut out);
            if out != want_ci {
                return Err(format!("filter_i64_col on {:?}", t.tier));
            }
            (t.filter_f64_col)(&af, op, &bf, &mut out);
            if out != want_cf {
                return Err(format!("filter_f64_col on {:?}", t.tier));
            }
            (t.filter_i64_param)(&ai, op, pi, &mut out);
            if out != want_i {
                return Err(format!("filter_i64_param on {:?}", t.tier));
            }
            (t.filter_f64_param)(&af, op, pf, &mut out);
            if out != want_f {
                return Err(format!("filter_f64_param on {:?}", t.tier));
            }
            (t.filter_i64_selected)(&ai, &sel, op, pi, &mut out);
            if out != want_si {
                return Err(format!("filter_i64_selected on {:?}", t.tier));
            }
            (t.filter_f64_selected)(&af, &sel, op, pf, &mut out);
            if out != want_sf {
                return Err(format!("filter_f64_selected on {:?}", t.tier));
            }
            let mut bm = vec![u64::MAX; words];
            (t.filter_i64_param_bitmap)(&ai, op, pi, &mut bm);
            if bm != want_bi {
                return Err(format!("filter_i64_param_bitmap on {:?}", t.tier));
            }
            (t.filter_f64_param_bitmap)(&af, op, pf, &mut bm);
            if bm != want_bf {
                return Err(format!("filter_f64_param_bitmap on {:?}", t.tier));
            }
        }
        Ok(())
    })
    .assert_passed();
}

/// Every hash primitive of every tier equals the scalar `ScalarValue::key_hash` of each selected
/// cell at lengths 0 to 4,096, any validity bit offset and any selection.
#[test]
fn prop_hash_primitives_equal_key_hash_on_every_tier() {
    let tables: Vec<SimdTable> = [
        SimdTier::Scalar,
        SimdTier::Sse2,
        SimdTier::Avx2,
        SimdTier::Avx512,
        SimdTier::Neon,
        SimdTier::Simd128,
    ]
    .into_iter()
    .filter_map(SimdTable::for_tier)
    .collect();
    let i64_edges = [0i64, 1, -1, 3, i64::MIN, i64::MAX, 1 << 53, (1 << 53) + 1];
    let f64_edges = [
        0.0f64,
        -0.0,
        3.0,
        3.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        9_223_372_036_854_775_808.0,
        -9_223_372_036_854_775_808.0,
    ];

    check_source(&Config::default().tests(120), |g: &mut Source| {
        let len = *g.pick(&[0usize, 1, 63, 64, 65, 1023, 1024, 1025]) + g.int(0usize..=70);
        let ints: Vec<i64> = (0..len)
            .map(|_| {
                if g.int(0u8..=2) == 0 {
                    *g.pick(&i64_edges)
                } else {
                    g.int(-1000i64..=1000)
                }
            })
            .collect();
        let floats: Vec<f64> = (0..len)
            .map(|_| match g.int(0u8..=2) {
                0 => *g.pick(&f64_edges),
                1 => f64::from(g.int(-1000i32..=1000)),
                _ => f64::from(g.int(-1000i32..=1000)) * 0.25,
            })
            .collect();
        let bools: Vec<u8> = (0..len).map(|_| g.int(0u8..=1)).collect();
        let owned: Vec<Vec<u8>> = (0..len)
            .map(|_| {
                let l = g.int(0usize..=24);
                (0..l).map(|i| if i < 4 { 7 } else { g.int(0u8..=3) }).collect()
            })
            .collect();
        let views: Vec<RawView> = owned
            .iter()
            .map(|s| {
                let mut raw = [0u8; 16];
                raw[..4].copy_from_slice(&(s.len() as u32).to_ne_bytes());
                if s.len() <= 12 {
                    raw[4..4 + s.len()].copy_from_slice(s);
                } else {
                    raw[4..8].copy_from_slice(&s[..4]);
                    raw[8..].copy_from_slice(&(s.as_ptr() as usize).to_ne_bytes());
                }
                RawView(raw)
            })
            .collect();
        let h0: Vec<u64> = (0..len).map(|_| g.int(0u64..=u64::MAX)).collect();
        let bytes: Vec<u8> = (0..len / 8 + 2).map(|_| g.int(0u8..=255)).collect();
        let valid = if g.int(0u8..=1) == 0 {
            None
        } else {
            Some(ValidBits {
                bytes: &bytes,
                bit_offset: g.int(0usize..=7),
            })
        };
        let sel: Option<Vec<u16>> = if g.int(0u8..=1) == 0 {
            None
        } else {
            Some((0..len as u16).filter(|_| g.int(0u8..=2) == 0).collect())
        };
        let rows: Vec<usize> = sel
            .as_ref()
            .map_or_else(|| (0..len).collect(), |s| s.iter().map(|&i| usize::from(i)).collect());
        let want = |cell: &dyn Fn(usize) -> ScalarValue| -> Vec<u64> {
            let mut out = h0.clone();
            for &i in &rows {
                let ok = valid.is_none_or(|v| v.get(i));
                out[i] = if ok { cell(i) } else { ScalarValue::Null }.key_hash(h0[i]);
            }
            out
        };
        let w_i64 = want(&|i| ScalarValue::Int64(ints[i]));
        let w_ts = want(&|i| ScalarValue::Timestamp(ints[i]));
        let w_f64 = want(&|i| ScalarValue::Float64(floats[i]));
        let w_bool = want(&|i| ScalarValue::Bool(bools[i] != 0));
        let w_view = want(&|i| ScalarValue::Bytes(owned[i].clone()));
        let sel = sel.as_deref();
        for t in &tables {
            let mut h = h0.clone();
            (t.hash_i64)(&ints, valid, sel, &mut h);
            if h != w_i64 {
                return Err(format!("hash_i64 mismatch on {:?}", t.tier));
            }
            let mut h = h0.clone();
            (t.hash_ts)(&ints, valid, sel, &mut h);
            if h != w_ts {
                return Err(format!("hash_ts mismatch on {:?}", t.tier));
            }
            let mut h = h0.clone();
            (t.hash_f64)(&floats, valid, sel, &mut h);
            if h != w_f64 {
                return Err(format!("hash_f64 mismatch on {:?}", t.tier));
            }
            let mut h = h0.clone();
            (t.hash_bool)(&bools, valid, sel, &mut h);
            if h != w_bool {
                return Err(format!("hash_bool mismatch on {:?}", t.tier));
            }
            let mut h = h0.clone();
            // SAFETY: every long view points into `owned`, which outlives the call.
            unsafe { (t.hash_view)(&views, valid, sel, &mut h) };
            if h != w_view {
                return Err(format!("hash_view mismatch on {:?}", t.tier));
            }
        }
        Ok(())
    })
    .assert_passed();
}
