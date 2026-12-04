//! A second filter call with an output vector that already has room allocates nothing, on every
//! detected tier. Own test binary: the counting allocator is global.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;

use sagax_core::SimdTier;
use sagax_simd::{CmpKind, SimdTable};

struct CountingAlloc;

static ALLOC_OPS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_OPS.fetch_add(1, Ordering::SeqCst);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_OPS.fetch_add(1, Ordering::SeqCst);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn second_filter_call_with_room_allocates_nothing() {
    let n = 5_000usize;
    let ai: Vec<i64> = (0..n as i64).map(|i| i % 10).collect();
    let af: Vec<f64> = (0..n).map(|i| (i % 10) as f64).collect();
    let sel: Vec<u16> = (0..n as u16).collect();
    let mut idx: Vec<u16> = Vec::new();
    let mut words = vec![0u64; n.div_ceil(64)];

    for tier in [
        SimdTier::Scalar,
        SimdTier::Sse2,
        SimdTier::Avx2,
        SimdTier::Avx512,
        SimdTier::Neon,
        SimdTier::Simd128,
    ] {
        let Some(t) = SimdTable::for_tier(tier) else {
            continue;
        };
        for op in [CmpKind::Eq, CmpKind::Lt, CmpKind::Ge] {
            // first calls size the vector; the measured calls must find the room already there
            (t.filter_i64_param)(&ai, op, 4, &mut idx);
            (t.filter_i64_selected)(&ai, &sel, op, 4, &mut idx);
            (t.filter_f64_selected)(&af, &sel, op, 4.0, &mut idx);
            (t.filter_f64_param)(&af, op, 4.0, &mut idx);
            (t.filter_i64_col)(&ai, op, &ai, &mut idx);
            (t.filter_f64_col)(&af, op, &af, &mut idx);
            let before = ALLOC_OPS.load(Ordering::SeqCst);
            (t.filter_i64_param)(&ai, op, 4, &mut idx);
            (t.filter_f64_param)(&af, op, 4.0, &mut idx);
            (t.filter_i64_col)(&ai, op, &ai, &mut idx);
            (t.filter_f64_col)(&af, op, &af, &mut idx);
            (t.filter_i64_selected)(&ai, &sel, op, 4, &mut idx);
            (t.filter_f64_selected)(&af, &sel, op, 4.0, &mut idx);
            (t.filter_i64_param_bitmap)(&ai, op, 4, &mut words);
            (t.filter_f64_param_bitmap)(&af, op, 4.0, &mut words);
            assert_eq!(
                ALLOC_OPS.load(Ordering::SeqCst),
                before,
                "{tier:?} {op:?} allocated on a warm call"
            );
        }
    }
}
