//! Allocation accounting for the SAGAX-side bench code on one warmed run, mirroring
//! `tests/tests/zero_alloc_hot_hit.rs`. Own binary so the counting allocator is global.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use sagax_vs_datafusion::config::Query;
use sagax_vs_datafusion::data::Dataset;
use sagax_vs_datafusion::sagax_side::views::views;
use sagax_vs_datafusion::sagax_side::{SagaxSide, Tier};

struct Counting;

static ON: AtomicBool = AtomicBool::new(false);
static OPS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if ON.load(Ordering::Relaxed) {
            OPS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if ON.load(Ordering::Relaxed) {
            OPS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocs_of_warm_run(q: Query, rows: usize) -> (u64, u64) {
    let ds = Dataset::generate(rows, 1024, 1);
    let (ov, cv) = (views(&ds.orders).unwrap(), views(&ds.customers).unwrap());
    let side = SagaxSide::new(Tier::Interpreter, &ov, &cv).unwrap();
    let p = side.prepare(q, 1).unwrap();
    side.session(&p, |s| {
        let warm = s.run().unwrap();
        OPS.store(0, Ordering::SeqCst);
        ON.store(true, Ordering::SeqCst);
        let out = s.run().unwrap();
        ON.store(false, Ordering::SeqCst);
        assert_eq!(out, warm);
        (OPS.load(Ordering::SeqCst), out.rows)
    })
}

/// The bench code (sinks, feed, views, state reuse) allocates nothing, and neither does the engine
/// per page: the count of a warm run must not depend on the number of pages.
#[test]
fn warm_single_thread_filter_run_allocation_count_does_not_grow_with_pages() {
    let (few, rows_few) = allocs_of_warm_run(Query::Filter, 8 * 1024);
    let (many, rows_many) = allocs_of_warm_run(Query::Filter, 32 * 1024);
    assert!(rows_few > 0 && rows_many > rows_few);
    assert_eq!(few, many, "engine allocations grew with the page count");
    assert_eq!(many, 0, "engine allocations per warm run");
}
