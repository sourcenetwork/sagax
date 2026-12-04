//! Allocation accounting for the SAGAX-side bench code on one warmed run, mirroring
//! `tests/tests/zero_alloc_hot_hit.rs`. Own binary so the counting allocator is global.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use sagax_vs_datafusion::config::Query;
use sagax_vs_datafusion::data::Dataset;
use sagax_vs_datafusion::sagax_side::views::views;
use sagax_vs_datafusion::sagax_side::{SagaxSide, Tier};

/// The counter is global, so the tests of this binary take turns.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (few, rows_few) = allocs_of_warm_run(Query::Filter, 8 * 1024);
    let (many, rows_many) = allocs_of_warm_run(Query::Filter, 32 * 1024);
    assert!(rows_few > 0 && rows_many > rows_few);
    assert_eq!(few, many, "engine allocations grew with the page count");
    assert_eq!(many, 0, "engine allocations per warm run");
}

fn allocs_of_warm_requests(q: Query, requests: usize) -> (u64, u64) {
    let ds = Dataset::generate(2048, 1024, 1);
    let (ov, cv) = (views(&ds.orders).unwrap(), views(&ds.customers).unwrap());
    let keys: Vec<String> = (0..requests)
        .map(|i| ds.id(i * 7 % 2048).unwrap())
        .collect();
    let side = SagaxSide::new(Tier::Interpreter, &ov, &cv).unwrap();
    let p = side.prepare_request(q, &keys).unwrap();
    let mut s = side.requests(&p, &keys);
    let warm = s.run(requests).unwrap();
    OPS.store(0, Ordering::SeqCst);
    ON.store(true, Ordering::SeqCst);
    let out = s.run(requests).unwrap();
    ON.store(false, Ordering::SeqCst);
    assert_eq!(out, warm);
    (OPS.load(Ordering::SeqCst), out.rows)
}

/// A warm lookup or filter request sample allocates nothing, bench code and engine alike.
#[test]
fn warm_lookup_and_filter_request_samples_allocate_nothing() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for q in [Query::ReqPoint, Query::ReqFilter] {
        let (few, rows_few) = allocs_of_warm_requests(q, 10);
        let (many, rows_many) = allocs_of_warm_requests(q, 40);
        assert!(rows_few > 0 && rows_many > rows_few, "{q:?}");
        assert_eq!((few, many), (0, 0), "{q:?}: allocations of warm requests");
    }
}

/// The top-k operator allocates inside the engine on every request (the sinks do not): the count
/// is the same per request, so it grows linearly with the sample and not otherwise.
#[test]
fn warm_topk_request_allocations_are_a_constant_per_request() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (few, _) = allocs_of_warm_requests(Query::ReqTopk, 10);
    let (many, _) = allocs_of_warm_requests(Query::ReqTopk, 40);
    assert_eq!(few * 4, many, "allocations per request are not constant");
}
