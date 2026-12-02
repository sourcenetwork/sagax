// Expected behaviour: master plan 2.12 & 6.1 (every available CPU tier matches scalar
// primitive on generated vectors at every length and offset).

use ephyra::{Config, Source};
use sagax::{CmpKind, SimdTable, SimdTier};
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
        let s_sum = (scalar.sum_i64)(&a);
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
            if (tbl.sum_i64)(&a) != s_sum {
                return Err(format!("sum_i64 mismatch on {:?}", tbl.tier));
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
