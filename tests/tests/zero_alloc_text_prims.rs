//! Dedicated integration binary asserting that the text primitives and the dialect's vector
//! compare allocate nothing per chunk once warm: the counting allocator is global, so this is the
//! only test of the binary and its cases run one after the other.

use core::alloc::{GlobalAlloc, Layout};
use core::cmp::Ordering;
use core::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::alloc::System;

use sagax_core::types::JsonValue;
use sagax_core::vector::{
    ArgVec, BitsRef, ByteArena, CmpOut, ColRef, NumIn, OutSlots, OutVec, ScalarScratch, Sel,
    SelOut, StringView,
};
use sagax_core::{Dialect, ParamValue, StandardDialect, std_func};
use sagax_simd::text::InTable;

struct CountingAlloc;

thread_local! {
    /// Set on the thread that measures. The test harness allocates on its own thread while a
    /// test runs, so a process-wide switch would count that as the measured code's.
    static COUNTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
static ALLOC_OPS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.try_with(std::cell::Cell::get).unwrap_or(false) {
            ALLOC_OPS.fetch_add(1, AtomicOrdering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

const ROWS: usize = 1024;
const CHUNKS: usize = 64;

/// Allocations `f` makes over `CHUNKS` calls after one warm-up call.
fn allocs(mut f: impl FnMut()) -> u64 {
    f();
    ALLOC_OPS.store(0, AtomicOrdering::Relaxed);
    COUNTING.with(|c| c.set(true));
    for _ in 0..CHUNKS {
        f();
    }
    COUNTING.with(|c| c.set(false));
    ALLOC_OPS.load(AtomicOrdering::Relaxed)
}

fn strings() -> Vec<String> {
    (0..ROWS)
        .map(|i| format!("key-{:06}-{}", i % 97, "x".repeat(i % 20)))
        .collect()
}

#[test]
fn text_primitives_allocate_nothing_per_chunk() {
    let text = strings();
    // SAFETY: `text` outlives every view and is never modified.
    let views: Vec<StringView> = text
        .iter()
        .map(|s| unsafe { StringView::from_borrowed(s.as_bytes()) })
        .collect();
    let valid = BitsRef::all_ones(ROWS as u32);
    let dialect = StandardDialect::new();

    // The default `compare_vec` on a String column, flat and bits selections.
    let col = ArgVec::Col(ColRef::Str(&views, valid));
    let arg = ArgVec::Param(ParamValue::String("key-000050"));
    let bits: Vec<u64> = (0..ROWS / 64)
        .map(|w| 0x5555_5555_5555_5555u64.rotate_left(w as u32))
        .collect();
    let mut scratch = ScalarScratch::default();
    let mut out: Vec<Option<Ordering>> = vec![None; ROWS];
    for (label, sel) in [
        ("flat", Sel::All(ROWS as u32)),
        ("bits", Sel::Bits(&bits, ROWS as u32)),
    ] {
        let n = allocs(|| {
            dialect
                .compare_vec(&col, &arg, sel, &mut scratch, &mut out)
                .unwrap();
        });
        assert_eq!(n, 0, "compare_vec on a String column, {label} selection");
    }

    // IN over Int64 and String columns against a prebuilt table, every output form.
    let ints: Vec<i64> = (0..ROWS as i64).map(|i| i % 211).collect();
    let mut int_tbl = InTable::default();
    int_tbl.reset(64);
    (0..64u64).for_each(|i| int_tbl.insert_word(i * 3));
    let mut str_tbl = InTable::default();
    str_tbl.reset(64);
    // SAFETY: `text` outlives the table and is never modified.
    text[..64]
        .iter()
        .for_each(|s| unsafe { str_tbl.insert_view(StringView::from_borrowed(s.as_bytes())) });
    let simd = sagax_simd::SimdTable::for_tier(sagax_core::SimdTier::Scalar).unwrap();
    let mut idx = vec![0u16; ROWS];
    let mut words = vec![0u64; ROWS / 64];
    let (mut vals, mut ok) = (vec![0u64; ROWS / 64], vec![0u64; ROWS / 64]);
    for (label, sel) in [
        ("flat", Sel::All(ROWS as u32)),
        ("bits", Sel::Bits(&bits, ROWS as u32)),
    ] {
        let n = allocs(|| {
            simd.in_i64(
                &int_tbl,
                true,
                &ints,
                valid,
                sel,
                CmpOut::Filter(SelOut::Idx(&mut idx)),
            )
            .unwrap();
            simd.in_i64(
                &int_tbl,
                false,
                &ints,
                valid,
                sel,
                CmpOut::Filter(SelOut::Bits(&mut words)),
            )
            .unwrap();
            simd.in_view(
                &str_tbl,
                true,
                &views,
                valid,
                sel,
                CmpOut::Bool {
                    vals: &mut vals,
                    valid: &mut ok,
                },
            )
            .unwrap();
        });
        assert_eq!(n, 0, "IN probes, {label} selection");
    }

    // The Int64 to Float64 cast into pooled outputs.
    let (mut fout, mut fok) = (vec![0.0f64; ROWS], vec![0u64; ROWS / 64]);
    for (label, sel) in [
        ("flat", Sel::All(ROWS as u32)),
        ("bits", Sel::Bits(&bits, ROWS as u32)),
    ] {
        let n = allocs(|| {
            simd.cast_i64_f64(&ints, valid, sel, &mut fout, &mut fok)
                .unwrap();
        });
        assert_eq!(n, 0, "Int64 to Float64 cast, {label} selection");
    }

    // An Int64 column against a Float64 argument (rewritten to an integer compare) and the sum of
    // an Int64 column and a Float64 argument (cast into the pooled register, then added).
    let mut sums = vec![0.0f64; ROWS];
    let mut sum_ok = vec![0u64; ROWS / 64];
    for (label, sel) in [
        ("flat", Sel::All(ROWS as u32)),
        ("bits", Sel::Bits(&bits, ROWS as u32)),
    ] {
        let n = allocs(|| {
            for x in [100.5, f64::NAN, -1.0e30] {
                match sagax_simd::mixed::rewrite_int_col(sagax_simd::CmpKind::Lt, x, false) {
                    sagax_simd::mixed::IntCmp::Cmp(k, c) => simd
                        .cmp_i64(
                            k,
                            NumIn::Col(&ints, valid),
                            NumIn::Scalar(c),
                            sel,
                            CmpOut::Filter(SelOut::Idx(&mut idx)),
                        )
                        .unwrap(),
                    sagax_simd::mixed::IntCmp::Const(b) => {
                        let k = if b {
                            sagax_simd::CmpKind::Eq
                        } else {
                            sagax_simd::CmpKind::Ne
                        };
                        simd.cmp_i64(
                            k,
                            NumIn::Col(&ints, valid),
                            NumIn::Col(&ints, valid),
                            sel,
                            CmpOut::Filter(SelOut::Idx(&mut idx)),
                        )
                        .unwrap()
                    }
                };
            }
            simd.cast_i64_f64(&ints, valid, sel, &mut fout, &mut fok)
                .unwrap();
            simd.arith_f64(
                sagax_simd::ArithKind::Add,
                NumIn::Col(&fout, valid),
                NumIn::Scalar(0.5),
                sel,
                sagax_simd::ArithOut {
                    vals: &mut sums,
                    valid: &mut sum_ok,
                },
            )
            .unwrap();
        });
        assert_eq!(n, 0, "mixed compare and sum, {label} selection");
    }

    // The standard dialect's vector functions over String and Json columns, once warm.
    let d = StandardDialect::new();
    let col = ArgVec::Col(ColRef::Str(&views, valid));
    let mut arena = Blocks::default();
    let mut scratch = ScalarScratch::default();
    let (mut lens, mut lens_valid) = (vec![0i64; ROWS], vec![0u64; ROWS / 64]);
    let (mut texts, mut texts_valid) = (vec![StringView::default(); ROWS], vec![0u64; ROWS / 64]);
    let docs: Vec<JsonValue> = (0..ROWS).map(|i| JsonValue::Int((i % 5) as i64)).collect();
    let json = ArgVec::Col(ColRef::Json(&docs, valid));
    let (mut eq, mut eq_valid) = (vec![0u64; ROWS / 64], vec![0u64; ROWS / 64]);
    for (label, sel) in [
        ("flat", Sel::All(ROWS as u32)),
        ("bits", Sel::Bits(&bits, ROWS as u32)),
    ] {
        let n = allocs(|| {
            let mut out = OutVec::new(OutSlots::Int64(&mut lens), &mut lens_valid, &mut arena);
            d.eval_columns(std_func::STR_LEN, &[col], sel, &mut out, &mut scratch)
                .unwrap();
            let mut out = OutVec::new(OutSlots::Bool(&mut eq), &mut eq_valid, &mut arena);
            d.eval_columns(
                std_func::STRICT_EQ_JSON,
                &[json, json],
                sel,
                &mut out,
                &mut scratch,
            )
            .unwrap();
        });
        assert_eq!(n, 0, "standard dialect vector functions, {label} selection");
    }
    // Text results that stay inline write no byte block either.
    let short: Vec<StringView> = (0..ROWS)
        .map(|i| unsafe { StringView::from_borrowed(&b"AbC"[..(i % 3) + 1]) })
        .collect();
    let short_col = ArgVec::Col(ColRef::Str(&short, valid));
    let n = allocs(|| {
        let mut out = OutVec::new(OutSlots::Str(&mut texts), &mut texts_valid, &mut arena);
        d.eval_columns(
            std_func::STR_LOWER,
            &[short_col],
            Sel::All(ROWS as u32),
            &mut out,
            &mut scratch,
        )
        .unwrap();
    });
    assert_eq!(n, 0, "str_lower of inline text");
}

/// Byte blocks for the outputs of the vector functions.
#[derive(Default)]
struct Blocks(Vec<Box<[u8]>>);

impl ByteArena for Blocks {
    fn next_block(&mut self, at_least: usize) -> sagax_core::Result<(*mut u8, usize)> {
        let mut b = vec![0u8; at_least.max(4096)].into_boxed_slice();
        let (ptr, len) = (b.as_mut_ptr(), b.len());
        self.0.push(b);
        Ok((ptr, len))
    }
}
