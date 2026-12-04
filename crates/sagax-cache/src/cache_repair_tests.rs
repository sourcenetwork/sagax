//! The queue counters, the seeding claim of a class and the compile claims of a plan with no
//! stage.

use super::tests::{
    fill, fill_compiles, one_stage_plan, record, requested, small_cache, timed_compile,
};
use super::*;
use sagax_jit::KernelClass;

#[test]
fn a_refused_push_leaves_the_counts_at_the_length_of_the_queue() {
    let cache = small_cache();
    fill(&cache);
    let len = cache.jobs_len.load(Ordering::Relaxed);
    assert!(cache.enqueue_job(CacheJob::EvictStalePins).is_err());
    assert_eq!(cache.jobs_len.load(Ordering::Relaxed), len);
    let mut held = 0;
    while cache.dequeue_job().is_some() {
        held += 1;
    }
    assert_eq!(held, len, "the count equals the queue's length");
    fill_compiles(&cache);
    let len = cache.compiles_len.load(Ordering::Relaxed);
    assert!(cache.enqueue_compile(record(b"refused")).is_err());
    assert_eq!(cache.compiles_len.load(Ordering::Relaxed), len);
    while cache.dequeue_compile().is_some() {}
    assert_eq!(cache.compiles_len.load(Ordering::Relaxed), 0);
}

#[test]
fn the_scan_of_the_compile_queue_is_bounded_by_the_queue_not_by_a_corrupt_count() {
    let cache = small_cache();
    let _a = requested(&cache, b"a", 10, 0);
    let _b = requested(&cache, b"b", 20, 0);
    let _c = requested(&cache, b"c", 30, 0);
    // A count that wrapped below zero reads as a huge length: the scan still ends.
    cache.compiles_len.store(usize::MAX, Ordering::Relaxed);
    assert!(cache.pick_hottest().is_some());
}

#[test]
fn only_the_first_request_of_a_class_with_no_average_skips_the_estimate() {
    let cache = small_cache();
    let first = record(b"first");
    first.set_native_plan(one_stage_plan());
    let second = record(b"second");
    second.set_native_plan(one_stage_plan());
    assert!(
        cache.earns_compile(&first),
        "the first request seeds the class"
    );
    assert!(
        !cache.earns_compile(&second),
        "a second request waits for the average the first one starts"
    );
    cache.release_seeding(first.native_plan().unwrap());
    assert!(
        cache.earns_compile(&second),
        "a released claim is free again"
    );
    // Once a compile is timed the claim no longer matters.
    timed_compile(&cache, KernelClass::MultiFilter, 1_000);
    assert!(
        !cache.earns_compile(&first),
        "no call sampled, the estimate decides"
    );
}
