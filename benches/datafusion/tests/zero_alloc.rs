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

fn allocs_of_warm_run(q: Query) -> (u64, u64) {
    let ds = Dataset::generate(32 * 1024, 1024, 1);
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

/// The bench code (sinks, feed, views, state reuse) allocates nothing. The remaining
/// allocations all come from the engine, found with allocation backtraces:
/// per run (2): `crates/sagax/src/engine.rs:792` via `dissemination.rs:22` and
/// `sagax-cache/src/heuristic.rs:38` (plan heuristic bookkeeping), and
/// `sagax-vm/src/driver/scratch.rs:117` via `sagax-core/src/types.rs:547` (the `String`
/// parameter is copied into an owned `ScalarValue` at run start).
/// Per page (8 each): `sagax-vm/src/driver/decode.rs:340` and `stages.rs:74` rebuild a
/// `DataChunk` (`sagax-data/src/vector.rs:69-72`, one `Vec` per column and its validity), and
/// `decode.rs:714` allocates a selection bitmap (`sagax-data/src/bitmap.rs:66`).
#[test]
fn warm_single_thread_filter_run_allocates_only_inside_the_engine() {
    let (ops, rows) = allocs_of_warm_run(Query::Filter);
    assert!(rows > 0);
    let pages = 32;
    assert_eq!(ops, 2 + 8 * pages, "engine allocation count changed");
}
