//! Per-primitive microbench per CPU tier: every primitive by tier available, body (indexed from an
//! index selection, block from a bits selection), density (1, 10, 32, 50, 90, 100 percent), chunk
//! size (256, 1,024, 4,096) and validity (all valid; 10 percent null at bit offset 3). Its results
//! fill the gate (`sagax_simd::gate`) and the decisions log; a tier this machine lacks is printed
//! as not available and measured nowhere.

use sagax::{
    ArithKind, ArithOut, BitsRef, CmpKind, CmpOut, InTable, LikeShape, NumIn, Sel, SelOut, SimdTable, SimdTier, StringView,
};
use sagax::{IntCmp, rewrite_int_col};
use sagax_benches::{FastRng, run_bench};

const TIERS: [SimdTier; 6] = [
    SimdTier::Scalar,
    SimdTier::Sse2,
    SimdTier::Avx2,
    SimdTier::Avx512,
    SimdTier::Neon,
    SimdTier::Simd128,
];
const CHUNKS: [usize; 3] = [256, 1024, 4096];
const DENSITIES: [usize; 6] = [1, 10, 32, 50, 90, 100];

/// A validity window of `n` rows at bit offset 3 with 10 percent nulls, in an exact-length buffer.
fn null_bytes(rng: &mut FastRng, n: usize) -> Vec<u8> {
    let off = 3usize;
    let mut bytes = vec![0u8; (off + n).div_ceil(8)];
    for r in 0..n {
        if rng.bound(100) >= 10 {
            let p = off + r;
            bytes[p / 8] |= 1 << (p % 8);
        }
    }
    bytes
}

fn name(prim: &str, tier: SimdTier, n: usize, pct: usize, body: &str, validity: &str) -> &'static str {
    Box::leak(format!("{prim}_{tier:?}_{n}rows_{pct}pct_{body}_{validity}").into_boxed_str())
}

fn main() {
    let mut rng = FastRng::new(0x5eed_0006);
    for tier in TIERS {
        let Some(t) = SimdTable::for_tier(tier) else {
            println!("=== tier {tier:?}: not available on this machine, not measured ===");
            continue;
        };
        println!("=== sagax primitives, tier {tier:?} ===");
        for n in CHUNKS {
            let ai: Vec<i64> = (0..n).map(|_| rng.bound(1000) as i64 - 500).collect();
            let bi: Vec<i64> = (0..n).map(|_| rng.bound(100) as i64 + 1).collect();
            let af: Vec<f64> = ai.iter().map(|&v| v as f64 * 0.25).collect();
            let bf: Vec<f64> = bi.iter().map(|&v| v as f64 * 0.5).collect();
            let bytes = null_bytes(&mut rng, n);
            let validities = [
                ("allvalid", BitsRef::all_ones(n as u32)),
                (
                    "null10at3",
                    BitsRef::from_bytes(&bytes, 3, n as u32).expect("exact-length window"),
                ),
            ];
            // Strings of 3 to 40 bytes that share a 4-byte head, so the compare reads past it.
            let text: Vec<Vec<u8>> = (0..n)
                .map(|_| format!("key-{:0w$}", rng.bound(50), w = 3 + rng.bound(38) as usize).into_bytes())
                .collect();
            // SAFETY: `text` outlives every view and is not modified.
            let views: Vec<StringView> = text.iter().map(|b| unsafe { StringView::from_borrowed(b) }).collect();
            let needle = unsafe { StringView::from_borrowed(b"key-00000000000000000000025") };
            let mut idx_out = vec![0u16; n];
            // IN lists of 4 (a short list), 64 and 1,024 items: the item counts a hashed probe
            // and a linear scan are measured at.
            let in_tables: Vec<(usize, InTable, InTable)> = [4usize, 64, 1024]
                .iter()
                .map(|&k| {
                    let (mut ints, mut strs) = (InTable::default(), InTable::default());
                    ints.reset(k);
                    strs.reset(k);
                    for i in 0..k {
                        ints.insert_word(((i as i64 * 7) % 1000 - 500) as u64);
                        // SAFETY: `text` outlives the tables, which are dropped with this chunk size.
                        unsafe { strs.insert_view(StringView::from_borrowed(&text[i % text.len()])) };
                    }
                    (k, ints, strs)
                })
                .collect();
            let mut vi = vec![0i64; n];
            let mut vf = vec![0f64; n];
            let mut vf2 = vec![0f64; n];
            let mut valid_words2 = vec![0u64; n.div_ceil(64)];
            let mut valid_words = vec![0u64; n.div_ceil(64)];
            let aligned: Vec<u8> = (0..n.div_ceil(8)).map(|_| rng.bound(256) as u8).collect();
            for (vname, offset) in [("aligned", 0u32), ("offset3", 3)] {
                let bytes_b = if offset == 0 { aligned.clone() } else { null_bytes(&mut rng, n) };
                let a_bits = BitsRef::from_bytes(&aligned, 0, n as u32).expect("exact-length window");
                let b_bits = BitsRef::from_bytes(&bytes_b, offset, n as u32).expect("exact-length window");
                run_bench(name("validity_and", tier, n, 100, "block", vname), n as u64, 20, 60, 20, || {
                    t.validity_and(a_bits, b_bits, &mut valid_words).map_or(u64::MAX, |k| k as u64)
                });
            }
            for pct in DENSITIES {
                let rows: Vec<u16> = (0..n as u16).filter(|_| rng.bound(100) < pct).collect();
                let mut words = vec![0u64; n.div_ceil(64)];
                for &r in &rows {
                    words[r as usize / 64] |= 1 << (r % 64);
                }
                run_bench(name("mask_to_idx", tier, n, pct, "block", "allvalid"), n as u64, 20, 60, 20, || {
                    t.mask_to_idx(&words, n, &mut idx_out).map_or(u64::MAX, |k| k as u64)
                });
                let forms = [
                    ("indexed", Sel::Idx(&rows)),
                    ("block", Sel::Bits(&words, n as u32)),
                ];
                for (vname, valid) in validities {
                    for (body, sel) in forms {
                        let items = rows.len().max(1) as u64;
                        run_bench(name("cmp_i64_col_arg", tier, n, pct, body, vname), items, 20, 60, 20, || {
                            t.cmp_i64(
                                CmpKind::Lt,
                                NumIn::Col(&ai, valid),
                                NumIn::Scalar(0),
                                sel,
                                CmpOut::Filter(SelOut::Idx(&mut idx_out)),
                            )
                            .map_or(u64::MAX, |k| k as u64)
                        });
                        run_bench(name("cmp_i64_col_col", tier, n, pct, body, vname), items, 20, 60, 20, || {
                            t.cmp_i64(
                                CmpKind::Lt,
                                NumIn::Col(&ai, valid),
                                NumIn::Col(&bi, BitsRef::all_ones(n as u32)),
                                sel,
                                CmpOut::Filter(SelOut::Idx(&mut idx_out)),
                            )
                            .map_or(u64::MAX, |k| k as u64)
                        });
                        run_bench(name("cmp_f64_col_arg", tier, n, pct, body, vname), items, 20, 60, 20, || {
                            t.cmp_f64(
                                CmpKind::Ge,
                                NumIn::Col(&af, valid),
                                NumIn::Scalar(1.5),
                                sel,
                                CmpOut::Filter(SelOut::Idx(&mut idx_out)),
                            )
                            .map_or(u64::MAX, |k| k as u64)
                        });
                        for (label, op) in [
                            ("add", ArithKind::Add),
                            ("mul", ArithKind::Mul),
                            ("div", ArithKind::Div),
                            ("rem", ArithKind::Rem),
                        ] {
                            run_bench(
                                name(&format!("arith_i64_{label}"), tier, n, pct, body, vname),
                                items,
                                20,
                                60,
                                20,
                                || {
                                    t.arith_i64(
                                        op,
                                        NumIn::Col(&ai, valid),
                                        NumIn::Col(&bi, BitsRef::all_ones(n as u32)),
                                        sel,
                                        ArithOut {
                                            vals: &mut vi,
                                            valid: &mut valid_words,
                                        },
                                    )
                                    .map_or(u64::MAX, |e| u64::from(e.is_some()))
                                },
                            );
                        }
                        for (label, op) in [
                            ("add", ArithKind::Add),
                            ("mul", ArithKind::Mul),
                            ("div", ArithKind::Div),
                            ("rem", ArithKind::Rem),
                        ] {
                            run_bench(
                                name(&format!("arith_f64_{label}"), tier, n, pct, body, vname),
                                items,
                                20,
                                60,
                                20,
                                || {
                                    t.arith_f64(
                                        op,
                                        NumIn::Col(&af, valid),
                                        NumIn::Col(&bf, BitsRef::all_ones(n as u32)),
                                        sel,
                                        ArithOut {
                                            vals: &mut vf,
                                            valid: &mut valid_words,
                                        },
                                    )
                                    .map_or(u64::MAX, |e| u64::from(e.is_some()))
                                },
                            );
                        }
                        for (label, op) in [("eq", CmpKind::Eq), ("lt", CmpKind::Lt)] {
                            run_bench(
                                name(&format!("cmp_view_{label}_col_arg"), tier, n, pct, body, vname),
                                items,
                                20,
                                60,
                                20,
                                || {
                                    t.cmp_view(
                                        op,
                                        NumIn::Col(&views, valid),
                                        NumIn::Scalar(needle),
                                        sel,
                                        CmpOut::Filter(SelOut::Idx(&mut idx_out)),
                                    )
                                    .map_or(u64::MAX, |k| k as u64)
                                },
                            );
                        }
                        run_bench(name("cast_i64_f64", tier, n, pct, body, vname), items, 20, 60, 20, || {
                            t.cast_i64_f64(&ai, valid, sel, &mut vf, &mut valid_words)
                                .map_or(u64::MAX, |c| c as u64)
                        });
                        run_bench(name("mixed_cmp_i64_col_f64_arg", tier, n, pct, body, vname), items, 20, 60, 20, || {
                            let IntCmp::Cmp(kind, c) = rewrite_int_col(CmpKind::Lt, 100.5, false) else {
                                return u64::MAX;
                            };
                            t.cmp_i64(kind, NumIn::Col(&ai, valid), NumIn::Scalar(c), sel, CmpOut::Filter(SelOut::Idx(&mut idx_out)))
                                .map_or(u64::MAX, |c| c as u64)
                        });
                        run_bench(name("mixed_add_i64_col_f64_arg", tier, n, pct, body, vname), items, 20, 60, 20, || {
                            if t.cast_i64_f64(&ai, valid, sel, &mut vf, &mut valid_words).is_err() {
                                return u64::MAX;
                            }
                            t.arith_f64(
                                ArithKind::Add,
                                NumIn::Col(&vf, valid),
                                NumIn::Scalar(0.5),
                                sel,
                                ArithOut { vals: &mut vf2, valid: &mut valid_words2 },
                            )
                            .map_or(u64::MAX, |e| u64::from(e.is_some()))
                        });
                        for (k, ints, strs) in &in_tables {
                            run_bench(
                                name(&format!("in_i64_{k}"), tier, n, pct, body, vname),
                                items,
                                20,
                                60,
                                20,
                                || {
                                    t.in_i64(ints, false, &ai, valid, sel, CmpOut::Filter(SelOut::Idx(&mut idx_out)))
                                        .map_or(u64::MAX, |c| c as u64)
                                },
                            );
                            run_bench(
                                name(&format!("in_view_{k}"), tier, n, pct, body, vname),
                                items,
                                20,
                                60,
                                20,
                                || {
                                    t.in_view(strs, false, &views, valid, sel, CmpOut::Filter(SelOut::Idx(&mut idx_out)))
                                        .map_or(u64::MAX, |c| c as u64)
                                },
                            );
                        }
                        for (label, shape, piece) in [
                            ("prefix", LikeShape::Prefix, &b"key-0"[..]),
                            ("contains", LikeShape::Contains, &b"00025"[..]),
                            ("wildcard", LikeShape::Wildcard, &b"key-%5%"[..]),
                            ("wildcard_ci", LikeShape::WildcardCi, &b"KEY-%5%"[..]),
                        ] {
                            run_bench(
                                name(&format!("like_{label}"), tier, n, pct, body, vname),
                                items,
                                20,
                                60,
                                20,
                                || {
                                    t.like(shape, NumIn::Col(&views, valid), piece, sel, CmpOut::Filter(SelOut::Idx(&mut idx_out)))
                                        .map_or(u64::MAX, |k| k as u64)
                                },
                            );
                        }
                        run_bench(name("cmp_f64_col_col", tier, n, pct, body, vname), items, 20, 60, 20, || {
                            t.cmp_f64(
                                CmpKind::Eq,
                                NumIn::Col(&af, valid),
                                NumIn::Col(&bf, BitsRef::all_ones(n as u32)),
                                sel,
                                CmpOut::Filter(SelOut::Idx(&mut idx_out)),
                            )
                            .map_or(u64::MAX, |k| k as u64)
                        });
                    }
                }
            }
        }
    }
}
