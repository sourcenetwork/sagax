//! A warm run lends its arena per chunk and allocates nothing: the block list keeps its
//! capacity and the pages come back from the pool.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;
use std::sync::Arc;

use sagax_core::{Ledger, UnlimitedLedger};
use sagax_data::kept::RunMemory;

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
            ALLOC_OPS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

const LONG: &[u8] = b"a value well past the twelve byte inline limit";
static BIG: [u8; 40_000] = [7; 40_000];

fn chunks(mem: &mut RunMemory, n: usize) {
    for _ in 0..n {
        let mut arena = mem.lend_arena().unwrap();
        for _ in 0..500 {
            arena.view(LONG).unwrap();
        }
        for _ in 0..3 {
            arena.view(&BIG).unwrap();
        }
        mem.reclaim_arena(arena).unwrap();
    }
}

#[test]
fn a_warm_lent_arena_allocates_nothing_per_chunk() {
    let ledger: Arc<dyn Ledger> = Arc::new(UnlimitedLedger::new());
    let mut mem = RunMemory::default();
    mem.bind(&ledger).unwrap();
    chunks(&mut mem, 2);
    mem.end_run(usize::MAX);
    mem.bind(&ledger).unwrap();
    ALLOC_OPS.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(true));
    chunks(&mut mem, 100);
    mem.end_run(usize::MAX);
    COUNTING.with(|c| c.set(false));
    assert_eq!(ALLOC_OPS.load(Ordering::SeqCst), 0);
}
