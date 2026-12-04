//! Real-life vector primitive benchmarks comparing scalar vs detected host CPU SIMD tier
//! (SSE2 / AVX2 / AVX-512 / NEON / wasm32 SIMD128).

use sagax::{CmpKind, RawView, SimdTable, SimdTier, ValidBits};
use sagax_benches::{FastRng, run_bench};

fn main() {
    let scalar = SimdTable::scalar();
    let host = SimdTable::detect(SimdTier::Avx512);
    println!(
        "=== sagax SIMD kernels (scalar vs host tier {:?}) ===",
        host.tier
    );

    let len = 65_536usize;
    let mut rng = FastRng::new(0x1234_5678_9ABC_DEF0);
    let mut i_a = Vec::with_capacity(len);
    let mut f_a = Vec::with_capacity(len);
    let mut f_b = Vec::with_capacity(len);
    let mut f_out = vec![0.0f64; len];
    for _ in 0..len {
        i_a.push((rng.bound(1000) as i64) - 500);
        f_a.push(((rng.bound(10_000) as f64) - 5000.0) * 0.25);
        f_b.push(((rng.bound(10_000) as f64) - 5000.0) * 0.25);
    }

    let mut matched = Vec::with_capacity(len);
    for (label, tbl) in [("scalar", scalar), ("host_simd", host)] {
        let n1: &'static str = Box::leak(format!("filter_i64_param_64k_{label}").into_boxed_str());
        run_bench(n1, len as u64, 50, 100, 10, || {
            matched.clear();
            (tbl.filter_i64_param)(&i_a, CmpKind::Gt, 0, &mut matched);
            matched.len() as u64
        });

        let n2: &'static str = Box::leak(format!("filter_f64_param_64k_{label}").into_boxed_str());
        run_bench(n2, len as u64, 50, 100, 10, || {
            matched.clear();
            (tbl.filter_f64_param)(&f_a, CmpKind::Ge, 125.0, &mut matched);
            matched.len() as u64
        });

        let n3: &'static str = Box::leak(format!("add_f64_64k_{label}").into_boxed_str());
        run_bench(n3, len as u64, 50, 100, 10, || {
            (tbl.add_f64)(&f_a, &f_b, &mut f_out);
            f_out[0].to_bits()
        });

        let n4: &'static str = Box::leak(format!("sum_i64_64k_{label}").into_boxed_str());
        run_bench(n4, len as u64, 50, 200, 20, || (tbl.sum_i64)(&i_a) as u64);

        let n5: &'static str = Box::leak(format!("min_i64_64k_{label}").into_boxed_str());
        run_bench(n5, len as u64, 50, 200, 20, || {
            (tbl.min_i64)(&i_a).unwrap_or(0) as u64
        });
        let n6: &'static str = Box::leak(format!("max_i64_64k_{label}").into_boxed_str());
        run_bench(n6, len as u64, 50, 200, 20, || {
            (tbl.max_i64)(&i_a).unwrap_or(0) as u64
        });
        let n7: &'static str = Box::leak(format!("sum_f64_64k_{label}").into_boxed_str());
        run_bench(n7, len as u64, 50, 200, 20, || {
            (tbl.sum_f64)(&f_a).to_bits()
        });
        let n8: &'static str = Box::leak(format!("min_f64_64k_{label}").into_boxed_str());
        run_bench(n8, len as u64, 50, 200, 20, || {
            (tbl.min_f64)(&f_a).unwrap_or(0.0).to_bits()
        });
        let n9: &'static str = Box::leak(format!("max_f64_64k_{label}").into_boxed_str());
        run_bench(n9, len as u64, 50, 200, 20, || {
            (tbl.max_f64)(&f_a).unwrap_or(0.0).to_bits()
        });
    }

    // 4,096 x 768-dim f32 embedding vector similarity (typical RAG rerank workload).
    let n_vecs = 4_096usize;
    let dim = 768usize;
    let mut query_vec = Vec::with_capacity(dim);
    let mut corpus = Vec::with_capacity(n_vecs * dim);
    for i in 0..dim {
        query_vec.push(((i % 97) as f32) * 0.01 - 0.5);
    }
    for j in 0..(n_vecs * dim) {
        corpus.push((((j * 7 + 3) % 101) as f32) * 0.01 - 0.5);
    }

    for (label, tbl) in [("scalar", scalar), ("host_simd", host)] {
        let nd: &'static str = Box::leak(format!("dot_f32_4096x768d_{label}").into_boxed_str());
        run_bench(nd, n_vecs as u64, 5, 30, 1, || {
            let mut acc = 0.0f64;
            for v in corpus.chunks_exact(dim) {
                acc += (tbl.dot_f32)(&query_vec, v);
            }
            acc.to_bits()
        });
    }

    hash_lines(len, &mut rng);
}

/// One microbench line per hash primitive and tier the machine has: 64k rows, no selection, all
/// valid (`valid10` adds a validity bitmap with 10 percent nulls at bit offset 3). Views are
/// 8 to 40 bytes, so inline, short out-of-line and long values all appear.
fn hash_lines(len: usize, rng: &mut FastRng) {
    let words: Vec<i64> = (0..len).map(|_| rng.bound(1_000_000) as i64).collect();
    let floats: Vec<f64> = words.iter().map(|&w| w as f64 * 0.5).collect();
    let bools: Vec<u8> = (0..len).map(|_| rng.bound(2) as u8).collect();
    let strings: Vec<Vec<u8>> = (0..len)
        .map(|i| format!("key-{:0>width$}", i % 4096, width = 4 + rng.bound(32)).into_bytes())
        .collect();
    let views: Vec<RawView> = strings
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
    let valid_bytes: Vec<u8> = (0..len / 8 + 2)
        .map(|_| (0..8).fold(0u8, |b, k| b | (u8::from(rng.bound(10) != 0) << k)))
        .collect();
    let valid = ValidBits {
        bytes: &valid_bytes,
        bit_offset: 3,
    };
    let mut h = vec![0u64; len];
    for tier in [
        SimdTier::Scalar,
        SimdTier::Sse2,
        SimdTier::Avx2,
        SimdTier::Avx512,
        SimdTier::Neon,
        SimdTier::Simd128,
    ] {
        let Some(tbl) = SimdTable::for_tier(tier) else {
            continue;
        };
        let label = format!("{tier:?}").to_lowercase();
        for (vname, v) in [("", None), ("_valid10", Some(valid))] {
            let n: &'static str = Box::leak(format!("hash_i64_64k{vname}_{label}").into_boxed_str());
            run_bench(n, len as u64, 50, 200, 20, || {
                (tbl.hash_i64)(&words, v, None, &mut h);
                h[len / 2]
            });
            let n: &'static str = Box::leak(format!("hash_f64_64k{vname}_{label}").into_boxed_str());
            run_bench(n, len as u64, 50, 200, 20, || {
                (tbl.hash_f64)(&floats, v, None, &mut h);
                h[len / 2]
            });
            let n: &'static str = Box::leak(format!("hash_ts_64k{vname}_{label}").into_boxed_str());
            run_bench(n, len as u64, 50, 200, 20, || {
                (tbl.hash_ts)(&words, v, None, &mut h);
                h[len / 2]
            });
            let n: &'static str = Box::leak(format!("hash_bool_64k{vname}_{label}").into_boxed_str());
            run_bench(n, len as u64, 50, 200, 20, || {
                (tbl.hash_bool)(&bools, v, None, &mut h);
                h[len / 2]
            });
            let n: &'static str = Box::leak(format!("hash_view_64k{vname}_{label}").into_boxed_str());
            run_bench(n, len as u64, 50, 200, 20, || {
                // SAFETY: every long view points into `strings`, which outlives the run.
                unsafe { (tbl.hash_view)(&views, v, None, &mut h) };
                h[len / 2]
            });
        }
    }
}
