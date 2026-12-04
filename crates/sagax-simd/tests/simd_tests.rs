use sagax_core::SimdTier;
use sagax_simd::agg::SumInt;
use sagax_simd::{CmpKind, SimdTable};

#[test]
fn all_detected_cpu_tiers_match_scalar() {
    let scalar = SimdTable::scalar();
    let tiers = [
        SimdTier::Scalar,
        SimdTier::Sse2,
        SimdTier::Avx2,
        SimdTier::Avx512,
        SimdTier::Neon,
        SimdTier::Simd128,
    ];

    for tier in tiers {
        let Some(table) = SimdTable::for_tier(tier) else {
            continue;
        };
        for len in [0usize, 1, 3, 4, 7, 8, 15, 64, 67, 1024, 1031] {
            let a_i: Vec<i64> = (0..len).map(|i| (i as i64) * 13 - 200).collect();
            let b_i: Vec<i64> = (0..len).map(|i| (i as i64) * 7 + 5).collect();
            let mut out_s = vec![0i64; len];
            let mut out_t = vec![0i64; len];

            (scalar.add_i64)(&a_i, &b_i, &mut out_s);
            (table.add_i64)(&a_i, &b_i, &mut out_t);
            assert_eq!(out_s, out_t, "add_i64 mismatch on {tier:?} len {len}");

            (scalar.sub_i64)(&a_i, &b_i, &mut out_s);
            (table.sub_i64)(&a_i, &b_i, &mut out_t);
            assert_eq!(out_s, out_t, "sub_i64 mismatch on {tier:?} len {len}");

            (scalar.mul_i64)(&a_i, &b_i, &mut out_s);
            (table.mul_i64)(&a_i, &b_i, &mut out_t);
            assert_eq!(out_s, out_t, "mul_i64 mismatch on {tier:?} len {len}");

            let (mut sum_s, mut sum_t) = (SumInt::default(), SumInt::default());
            (scalar.agg.sum_int_reduce)(&a_i, None, None, &mut sum_s);
            (table.agg.sum_int_reduce)(&a_i, None, None, &mut sum_t);
            assert_eq!(sum_s, sum_t, "sum_int_reduce mismatch on {tier:?}");

            for op in [
                CmpKind::Eq,
                CmpKind::Ne,
                CmpKind::Lt,
                CmpKind::Le,
                CmpKind::Gt,
                CmpKind::Ge,
            ] {
                let mut idx_s = Vec::new();
                let mut idx_t = Vec::new();
                (scalar.filter_i64_param)(&a_i, op, 0, &mut idx_s);
                (table.filter_i64_param)(&a_i, op, 0, &mut idx_t);
                assert_eq!(idx_s, idx_t, "filter_i64_param mismatch {op:?} on {tier:?}");

                let words = len.div_ceil(64);
                let mut bm_s = vec![0u64; words];
                let mut bm_t = vec![0u64; words];
                (scalar.filter_i64_param_bitmap)(&a_i, op, 0, &mut bm_s);
                (table.filter_i64_param_bitmap)(&a_i, op, 0, &mut bm_t);
                assert_eq!(
                    bm_s, bm_t,
                    "filter_i64_param_bitmap mismatch {op:?} on {tier:?}"
                );
            }

            let a_f: Vec<f64> = (0..len).map(|i| (i as f64) * 0.5 - 12.25).collect();
            let b_f: Vec<f64> = (0..len).map(|i| (i as f64) * 1.25 + 3.5).collect();
            let mut fout_s = vec![0.0f64; len];
            let mut fout_t = vec![0.0f64; len];
            (scalar.add_f64)(&a_f, &b_f, &mut fout_s);
            (table.add_f64)(&a_f, &b_f, &mut fout_t);
            assert_eq!(fout_s, fout_t);

            (scalar.sub_f64)(&a_f, &b_f, &mut fout_s);
            (table.sub_f64)(&a_f, &b_f, &mut fout_t);
            assert_eq!(fout_s, fout_t);

            (scalar.mul_f64)(&a_f, &b_f, &mut fout_s);
            (table.mul_f64)(&a_f, &b_f, &mut fout_t);
            assert_eq!(fout_s, fout_t);

            let va: Vec<f32> = (0..len).map(|i| ((i % 19) as f32) * 0.25 - 1.5).collect();
            let vb: Vec<f32> = (0..len).map(|i| ((i % 23) as f32) * 0.5 + 0.5).collect();
            let ds = (scalar.dot_f32)(&va, &vb);
            let dt = (table.dot_f32)(&va, &vb);
            assert!((ds - dt).abs() < 1e-6, "dot_f32 diff {ds} vs {dt}");

            let es = (scalar.euclidean_f32)(&va, &vb);
            let et = (table.euclidean_f32)(&va, &vb);
            assert!((es - et).abs() < 1e-6, "euclidean_f32 diff {es} vs {et}");

            let cs = (scalar.cosine_f32)(&va, &vb);
            let ct = (table.cosine_f32)(&va, &vb);
            assert!((cs - ct).abs() < 1e-6, "cosine_f32 diff {cs} vs {ct}");
        }
    }
}
