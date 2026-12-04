//! A warm selection allocates nothing in the bits form: setting the words, filtering them in
//! place, listing the rows and converting to indices all reuse capacity. Own test binary: the
//! counting allocator is global.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;

use sagax_data::SelectionVector;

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
fn a_warm_bits_selection_allocates_nothing() {
    let domain = 1024usize;
    let words: Vec<u64> = (0..domain / 64)
        .map(|w| 0x9e37_79b9_7f4a_7c15u64.rotate_left(w as u32))
        .collect();
    let mut sel = SelectionVector::new_flat(domain);
    let mut rows: Vec<u16> = Vec::with_capacity(domain);
    let cycle = |sel: &mut SelectionVector, rows: &mut Vec<u16>| {
        sel.set_from_bitmap(&words, domain);
        sel.filter_in_place(|r| r % 3 != 0);
        sel.materialize_into(rows);
        sel.ensure_indices();
        sel.reset_flat(domain);
    };
    // The first cycle sizes the buffers; the measured ones must find the room already there.
    cycle(&mut sel, &mut rows);
    let before = ALLOC_OPS.load(Ordering::SeqCst);
    for _ in 0..50 {
        cycle(&mut sel, &mut rows);
    }
    assert_eq!(ALLOC_OPS.load(Ordering::SeqCst), before);
}
