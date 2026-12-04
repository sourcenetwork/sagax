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

// ---------------------------------------------------------------------------------------------
// Selection-aware primitives (compare and arithmetic): every body of every tier this machine has,
// called directly (whether the gate has it on or off), against the element function mapped over
// the selected rows. Tiers the machine lacks are printed as not run.

mod prims {
    use std::cmp::Ordering;

    use ephyra::{Config, Source};
    use sagax::{
        ArithKind, ArithOut, BitsRef, CmpKind, CmpOut, NumIn, OverflowOp, PrimError,
        PrimErrorKind, Sel, SelOut, SimdTable, SimdTier,
    };
    use sagax_pbt::check_source;

    const TIERS: [SimdTier; 6] = [
        SimdTier::Scalar,
        SimdTier::Sse2,
        SimdTier::Avx2,
        SimdTier::Avx512,
        SimdTier::Neon,
        SimdTier::Simd128,
    ];
    const OPS: [CmpKind; 6] = [
        CmpKind::Eq,
        CmpKind::Ne,
        CmpKind::Lt,
        CmpKind::Le,
        CmpKind::Gt,
        CmpKind::Ge,
    ];
    const ARITH: [ArithKind; 6] = [
        ArithKind::Add,
        ArithKind::Sub,
        ArithKind::Mul,
        ArithKind::Div,
        ArithKind::Rem,
        ArithKind::Neg,
    ];
    const LENS: [usize; 8] = [0, 1, 63, 64, 65, 1023, 1024, 1025];
    const I64_EDGES: [i64; 15] = [
        i64::MIN,
        -1,
        0,
        1,
        (1 << 31) - 1,
        -(1 << 31),
        1 << 31,
        (1 << 50) - 1,
        -(1 << 50),
        1 << 50,
        (1 << 53) - 1,
        1 << 53,
        (1 << 53) + 1,
        i64::MAX - 1,
        i64::MAX,
    ];
    const F64_EDGES: [f64; 10] = [
        0.0,
        -0.0,
        f64::NAN,
        -f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE / 2.0,
        5e-324,
        1.0,
        -1.0,
    ];

    pub fn tables() -> Vec<SimdTable> {
        TIERS.into_iter().filter_map(SimdTable::for_tier).collect()
    }

    /// Print the tiers this machine ran and those it could not.
    pub fn report_tiers() -> Vec<SimdTier> {
        let ran: Vec<SimdTier> = TIERS
            .into_iter()
            .filter(|&t| SimdTable::for_tier(t).is_some())
            .collect();
        let not_run: Vec<SimdTier> = TIERS.into_iter().filter(|t| !ran.contains(t)).collect();
        eprintln!("primitive tiers run: {ran:?}; not run on this machine: {not_run:?}");
        ran
    }

    struct Valid {
        flags: Vec<bool>,
        bytes: Vec<u8>,
        off: u32,
    }

    impl Valid {
        fn make(g: &mut Source, n: usize, all: bool) -> Self {
            if all {
                return Self {
                    flags: vec![true; n],
                    bytes: Vec::new(),
                    off: 0,
                };
            }
            let off = g.int(0u32..=7);
            let p = *g.pick(&[0.05, 0.3, 0.9]);
            let flags: Vec<bool> = (0..n).map(|_| !g.bool_with(p)).collect();
            // Exact-length buffer; the bits below the offset are ones.
            let mut bytes = vec![0u8; (off as usize + n).div_ceil(8)];
            for i in 0..off as usize {
                bytes[i / 8] |= 1 << (i % 8);
            }
            for (r, &f) in flags.iter().enumerate() {
                if f {
                    let q = off as usize + r;
                    bytes[q / 8] |= 1 << (q % 8);
                }
            }
            Self { flags, bytes, off }
        }

        fn bits(&self) -> BitsRef {
            if self.bytes.is_empty() {
                BitsRef::all_ones(self.flags.len() as u32)
            } else {
                BitsRef::from_bytes(&self.bytes, self.off, self.flags.len() as u32)
                    .expect("exact-length window")
            }
        }
    }

    struct SelCase {
        rows: Vec<u16>,
        words: Vec<u64>,
        n: usize,
    }

    impl SelCase {
        fn make(g: &mut Source, n: usize) -> Self {
            let p = *g.pick(&[0.0, 0.1, 0.5, 0.9, 1.0]);
            let rows: Vec<u16> = (0..n as u16).filter(|_| g.bool_with(p)).collect();
            let mut words = vec![0u64; n.div_ceil(64)];
            for &r in &rows {
                words[r as usize / 64] |= 1 << (r % 64);
            }
            Self { rows, words, n }
        }

        fn form(&self, which: u8) -> Sel<'_> {
            match which {
                0 if self.rows.len() == self.n => Sel::All(self.n as u32),
                1 => Sel::Bits(&self.words, self.n as u32),
                _ => Sel::Idx(&self.rows),
            }
        }
    }

    fn words_of(rows: &[usize], n: usize) -> Vec<u64> {
        let mut w = vec![0u64; n.div_ceil(64)];
        for &r in rows {
            w[r / 64] |= 1 << (r % 64);
        }
        w
    }

    /// One random compare case over elements of type `T`.
    #[allow(clippy::too_many_arguments)]
    fn cmp_case<T: Copy + std::fmt::Debug>(
        g: &mut Source,
        tbl: &SimdTable,
        call: &dyn Fn(
            &SimdTable,
            CmpKind,
            NumIn<'_, T>,
            NumIn<'_, T>,
            Sel<'_>,
            CmpOut<'_>,
        ) -> sagax::Result<usize>,
        test: &dyn Fn(T, T, CmpKind) -> bool,
        draw: &dyn Fn(&mut Source) -> T,
        n: usize,
    ) -> Result<(), String> {
        let av: Vec<T> = (0..n).map(|_| draw(g)).collect();
        let bv: Vec<T> = (0..n).map(|_| draw(g)).collect();
        let (sa, sb) = (draw(g), draw(g));
        let (all_a, all_b) = (g.bool(), g.bool());
        let pa = Valid::make(g, n, all_a);
        let pb = Valid::make(g, n, all_b);
        let sel = SelCase::make(g, n);
        let op = *g.pick(&OPS);
        let (a_col, b_col) = *g.pick(&[(true, true), (true, false), (false, true)]);
        let a_in = if a_col {
            NumIn::Col(&av[..], pa.bits())
        } else {
            NumIn::Scalar(sa)
        };
        let b_in = if b_col {
            NumIn::Col(&bv[..], pb.bits())
        } else {
            NumIn::Scalar(sb)
        };
        let valid: Vec<usize> = sel
            .rows
            .iter()
            .map(|&r| r as usize)
            .filter(|&r| (!a_col || pa.flags[r]) && (!b_col || pb.flags[r]))
            .collect();
        let pass: Vec<usize> = valid
            .iter()
            .copied()
            .filter(|&r| {
                test(
                    if a_col { av[r] } else { sa },
                    if b_col { bv[r] } else { sb },
                    op,
                )
            })
            .collect();
        let form = sel.form(g.int(0u8..=2));
        let ctx = format!("{:?} {op:?} n {n} cols {a_col}{b_col}", tbl.tier);
        let wc = n.div_ceil(64);
        match g.int(0u8..=2) {
            0 => {
                let mut idx = vec![0u16; n];
                let k = call(tbl, op, a_in, b_in, form, CmpOut::Filter(SelOut::Idx(&mut idx)))
                    .map_err(|e| e.to_string())?;
                let got: Vec<usize> = idx[..k].iter().map(|&r| r as usize).collect();
                (got == pass).then_some(()).ok_or(format!("idx out, {ctx}"))
            }
            1 => {
                let mut bits = vec![u64::MAX; wc];
                call(tbl, op, a_in, b_in, form, CmpOut::Filter(SelOut::Bits(&mut bits)))
                    .map_err(|e| e.to_string())?;
                (bits == words_of(&pass, n)).then_some(()).ok_or(format!("bits out, {ctx}"))
            }
            _ => {
                let mut vals = vec![u64::MAX; wc];
                let mut vv = vec![u64::MAX; wc];
                call(
                    tbl,
                    op,
                    a_in,
                    b_in,
                    form,
                    CmpOut::Bool {
                        vals: &mut vals,
                        valid: &mut vv,
                    },
                )
                .map_err(|e| e.to_string())?;
                (vals == words_of(&pass, n) && vv == words_of(&valid, n))
                    .then_some(())
                    .ok_or(format!("bool out, {ctx}"))
            }
        }
    }

    fn cmp_f64_test(x: f64, y: f64, op: CmpKind) -> bool {
        // -0.0 is 0.0 and every NaN is one value, above the infinities.
        let canon = |v: f64| {
            if v == 0.0 {
                0.0
            } else if v.is_nan() {
                f64::NAN
            } else {
                v
            }
        };
        let ord = canon(x).total_cmp(&canon(y));
        match op {
            CmpKind::Eq => ord == Ordering::Equal,
            CmpKind::Ne => ord != Ordering::Equal,
            CmpKind::Lt => ord == Ordering::Less,
            CmpKind::Le => ord != Ordering::Greater,
            CmpKind::Gt => ord == Ordering::Greater,
            CmpKind::Ge => ord != Ordering::Less,
        }
    }

    fn draw_i64(g: &mut Source) -> i64 {
        if g.bool() {
            *g.pick(&I64_EDGES)
        } else {
            g.int(-3i64..=3)
        }
    }

    fn draw_f64(g: &mut Source) -> f64 {
        if g.bool() {
            *g.pick(&F64_EDGES)
        } else {
            f64::from(g.int(-3i32..=3))
        }
    }

    fn pick_len(g: &mut Source) -> usize {
        if g.bool() {
            *g.pick(&LENS)
        } else {
            g.int(0usize..=4096)
        }
    }

    #[test]
    fn prop_cmp_primitives_equal_element_functions() {
        report_tiers();
        let tables = tables();
        check_source(&Config::default().tests(150), |g: &mut Source| {
            let n = pick_len(g);
            for t in &tables {
                if g.bool() {
                    cmp_case(
                        g,
                        t,
                        &|t, op, a, b, s, o| t.cmp_i64(op, a, b, s, o),
                        &|x, y, op| sagax_simd_cmp_i64(x, y, op),
                        &draw_i64,
                        n,
                    )?;
                } else {
                    cmp_case(
                        g,
                        t,
                        &|t, op, a, b, s, o| t.cmp_f64(op, a, b, s, o),
                        &cmp_f64_test,
                        &draw_f64,
                        n,
                    )?;
                }
            }
            Ok(())
        })
        .assert_passed();
    }

    fn sagax_simd_cmp_i64(x: i64, y: i64, op: CmpKind) -> bool {
        match op {
            CmpKind::Eq => x == y,
            CmpKind::Ne => x != y,
            CmpKind::Lt => x < y,
            CmpKind::Le => x <= y,
            CmpKind::Gt => x > y,
            CmpKind::Ge => x >= y,
        }
    }

    fn ref_i64(op: ArithKind, a: i64, b: i64) -> Result<i64, PrimErrorKind> {
        match op {
            ArithKind::Add => a.checked_add(b).ok_or(PrimErrorKind::Overflow(OverflowOp::Add)),
            ArithKind::Sub => a.checked_sub(b).ok_or(PrimErrorKind::Overflow(OverflowOp::Sub)),
            ArithKind::Mul => a.checked_mul(b).ok_or(PrimErrorKind::Overflow(OverflowOp::Mul)),
            ArithKind::Div if b == 0 => Err(PrimErrorKind::DivZero),
            ArithKind::Div => a.checked_div(b).ok_or(PrimErrorKind::Overflow(OverflowOp::Div)),
            ArithKind::Rem if b == 0 => Err(PrimErrorKind::RemZero),
            ArithKind::Rem => a.checked_rem(b).ok_or(PrimErrorKind::Overflow(OverflowOp::Rem)),
            ArithKind::Neg => a.checked_neg().ok_or(PrimErrorKind::Overflow(OverflowOp::Neg)),
        }
    }

    fn ref_f64(op: ArithKind, a: f64, b: f64) -> Result<f64, PrimErrorKind> {
        Ok(match op {
            ArithKind::Add => a + b,
            ArithKind::Sub => a - b,
            ArithKind::Mul => a * b,
            ArithKind::Div => a / b,
            ArithKind::Rem => a % b,
            ArithKind::Neg => -a,
        })
    }

    /// One random arithmetic case: errors equal in presence, row and kind; values equal on
    /// active rows; inactive rows read zero.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn arith_case<T: Copy + Default + std::fmt::Debug>(
        g: &mut Source,
        tbl: &SimdTable,
        call: &dyn Fn(
            &SimdTable,
            ArithKind,
            NumIn<'_, T>,
            NumIn<'_, T>,
            Sel<'_>,
            ArithOut<'_, T>,
        ) -> sagax::Result<Option<PrimError>>,
        elem: &dyn Fn(ArithKind, T, T) -> Result<T, PrimErrorKind>,
        same: &dyn Fn(T, T) -> bool,
        draw: &dyn Fn(&mut Source) -> T,
        n: usize,
    ) -> Result<(), String> {
        let av: Vec<T> = (0..n).map(|_| draw(g)).collect();
        let bv: Vec<T> = (0..n).map(|_| draw(g)).collect();
        let (sa, sb) = (draw(g), draw(g));
        let (all_a, all_b) = (g.bool(), g.bool());
        let pa = Valid::make(g, n, all_a);
        let pb = Valid::make(g, n, all_b);
        let sel = SelCase::make(g, n);
        let op = *g.pick(&ARITH);
        let (a_col, b_col) = if op == ArithKind::Neg {
            (true, false)
        } else {
            *g.pick(&[(true, true), (true, false), (false, true)])
        };
        let a_in = if a_col {
            NumIn::Col(&av[..], pa.bits())
        } else {
            NumIn::Scalar(sa)
        };
        let b_in = if b_col {
            NumIn::Col(&bv[..], pb.bits())
        } else {
            NumIn::Scalar(sb)
        };
        let mut want = vec![T::default(); n];
        let mut first = None;
        let mut active = Vec::new();
        for &r in &sel.rows {
            let r = r as usize;
            if (a_col && !pa.flags[r]) || (b_col && !pb.flags[r]) {
                continue;
            }
            active.push(r);
            match elem(op, if a_col { av[r] } else { sa }, if b_col { bv[r] } else { sb }) {
                Ok(v) => want[r] = v,
                Err(kind) if first.is_none() => {
                    first = Some(PrimError {
                        row: r as u16,
                        kind,
                    })
                }
                Err(_) => {}
            }
        }
        let ctx = format!("{:?} {op:?} n {n} cols {a_col}{b_col}", tbl.tier);
        let mut vals = vec![T::default(); n];
        let mut valid = vec![u64::MAX; n.div_ceil(64)];
        let got = call(
            tbl,
            op,
            a_in,
            b_in,
            sel.form(g.int(0u8..=2)),
            ArithOut {
                vals: &mut vals,
                valid: &mut valid,
            },
        )
        .map_err(|e| e.to_string())?;
        if got != first {
            return Err(format!("error {got:?} vs {first:?}, {ctx}"));
        }
        if first.is_none() {
            if valid != words_of(&active, n) {
                return Err(format!("validity, {ctx}"));
            }
            if let Some(r) = (0..n).find(|&r| !same(vals[r], want[r])) {
                return Err(format!("row {r}: {:?} vs {:?}, {ctx}", vals[r], want[r]));
            }
        }
        Ok(())
    }

    #[test]
    fn prop_arith_primitives_equal_element_functions() {
        let tables = tables();
        let same_f64 = |x: f64, y: f64| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
        check_source(&Config::default().tests(150), |g: &mut Source| {
            let n = pick_len(g);
            for t in &tables {
                if g.bool() {
                    arith_case(
                        g,
                        t,
                        &|t, op, a, b, s, o| t.arith_i64(op, a, b, s, o),
                        &ref_i64,
                        &|x, y| x == y,
                        &draw_i64,
                        n,
                    )?;
                } else {
                    arith_case(
                        g,
                        t,
                        &|t, op, a, b, s, o| t.arith_f64(op, a, b, s, o),
                        &ref_f64,
                        &same_f64,
                        &draw_f64,
                        n,
                    )?;
                }
            }
            Ok(())
        })
        .assert_passed();
    }
}

/// A tier listed in `CI_TESTED` that this target can have must have run here: a runner that lacks
/// one fails the job instead of passing without it.
#[test]
fn every_ci_tested_tier_of_this_target_ran() {
    let ran = prims::report_tiers();
    let missing: Vec<SimdTier> = sagax::simd_gate::CI_TESTED
        .iter()
        .copied()
        .filter(|&t| sagax::simd_gate::on_this_target(t) && !ran.contains(&t))
        .collect();
    assert!(
        missing.is_empty(),
        "tiers listed in CI_TESTED that did not run on this machine: {missing:?}"
    );
}
