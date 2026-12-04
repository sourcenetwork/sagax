//! Dedicated integration binary asserting that the text primitives and the dialect's vector
//! compare allocate nothing per chunk once warm: the counting allocator is global, so this is the
//! only test of the binary and its cases run one after the other.

use core::alloc::{GlobalAlloc, Layout};
use core::cmp::Ordering;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::alloc::System;

use sagax_core::vector::{ArgVec, BitsRef, CmpOut, ColRef, ScalarScratch, Sel, SelOut, StringView};
use sagax_simd::text::InTable;
use sagax_core::{Dialect, ParamValue, StandardDialect};

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOC_OPS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(AtomicOrdering::Relaxed) {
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
    COUNTING.store(true, AtomicOrdering::Relaxed);
    for _ in 0..CHUNKS {
        f();
    }
    COUNTING.store(false, AtomicOrdering::Relaxed);
    ALLOC_OPS.load(AtomicOrdering::Relaxed)
}

fn strings() -> Vec<String> {
    (0..ROWS).map(|i| format!("key-{:06}-{}", i % 97, "x".repeat(i % 20))).collect()
}

#[test]
fn text_primitives_allocate_nothing_per_chunk() {
    let text = strings();
    // SAFETY: `text` outlives every view and is never modified.
    let views: Vec<StringView> = text.iter().map(|s| unsafe { StringView::from_borrowed(s.as_bytes()) }).collect();
    let valid = BitsRef::all_ones(ROWS as u32);
    let dialect = StandardDialect::new();

    // The default `compare_vec` on a String column, flat and bits selections.
    let col = ArgVec::Col(ColRef::Str(&views, valid));
    let arg = ArgVec::Param(ParamValue::String("key-000050"));
    let bits: Vec<u64> = (0..ROWS / 64).map(|w| 0x5555_5555_5555_5555u64.rotate_left(w as u32)).collect();
    let mut scratch = ScalarScratch::default();
    let mut out: Vec<Option<Ordering>> = vec![None; ROWS];
    for (label, sel) in [("flat", Sel::All(ROWS as u32)), ("bits", Sel::Bits(&bits, ROWS as u32))] {
        let n = allocs(|| {
            dialect.compare_vec(&col, &arg, sel, &mut scratch, &mut out).unwrap();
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
    text[..64].iter().for_each(|s| unsafe { str_tbl.insert_view(StringView::from_borrowed(s.as_bytes())) });
    let simd = sagax_simd::SimdTable::for_tier(sagax_core::SimdTier::Scalar).unwrap();
    let mut idx = vec![0u16; ROWS];
    let mut words = vec![0u64; ROWS / 64];
    let (mut vals, mut ok) = (vec![0u64; ROWS / 64], vec![0u64; ROWS / 64]);
    for (label, sel) in [("flat", Sel::All(ROWS as u32)), ("bits", Sel::Bits(&bits, ROWS as u32))] {
        let n = allocs(|| {
            simd.in_i64(&int_tbl, true, &ints, valid, sel, CmpOut::Filter(SelOut::Idx(&mut idx))).unwrap();
            simd.in_i64(&int_tbl, false, &ints, valid, sel, CmpOut::Filter(SelOut::Bits(&mut words))).unwrap();
            simd.in_view(&str_tbl, true, &views, valid, sel, CmpOut::Bool { vals: &mut vals, valid: &mut ok }).unwrap();
        });
        assert_eq!(n, 0, "IN probes, {label} selection");
    }

    // The Int64 to Float64 cast into pooled outputs.
    let (mut fout, mut fok) = (vec![0.0f64; ROWS], vec![0u64; ROWS / 64]);
    for (label, sel) in [("flat", Sel::All(ROWS as u32)), ("bits", Sel::Bits(&bits, ROWS as u32))] {
        let n = allocs(|| {
            simd.cast_i64_f64(&ints, valid, sel, &mut fout, &mut fok).unwrap();
        });
        assert_eq!(n, 0, "Int64 to Float64 cast, {label} selection");
    }
}
