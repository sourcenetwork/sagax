//! Unit tests for [`QueryCache`] lifecycle, queues, compile gating, and `close`.

use sagax_core::{
    BYTECODE_VERSION, CappedLedger, Dialect, Digest32, NoopNotifier, SampleCounts, StandardDialect,
    cycles,
};
use sagax_data::LayoutRegistry;
use sagax_data::native::{NativePlan, NativeStage};
use sagax_jit::{CodeTag, KernelClass};
use sagax_plan::PlanKey;
use sagax_vm::BytecodeProgram;

use super::*;
use crate::record::{DiskCodeLoc, PlanCode, RecordPins};

pub(super) fn record(key: &[u8]) -> Arc<PlanRecord> {
    let program = Arc::new(BytecodeProgram {
        version: BYTECODE_VERSION,
        param_types: Vec::new(),
        pipelines: Vec::new(),
        num_buffers: 0,
        num_join_tables: 0,
        num_nest_states: 0,
        num_set_states: 0,
        num_rf_states: 0,
        num_ops: 0,
        final_schema: Vec::new(),
        has_access_gate: false,
    });
    Arc::new(PlanRecord::new(
        PlanKey::from_bytes(key),
        Box::new([]),
        program,
        0,
        RecordPins {
            dialect: Arc::new(StandardDialect::new()),
            layouts: Arc::new(LayoutRegistry::new()),
        },
    ))
}

/// A directory cache over a fresh path, and the path.
fn dir_cache(tag: &str) -> (QueryCache, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "sagax_cache_close_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let seg = 32 * 1024;
    let cache = QueryCache::open(
        CacheConfig::dir(&dir)
            .max_bytes(4 * seg as u64)
            .max_memory(1024 * 1024)
            .segment_size(seg)
            .build()
            .unwrap(),
        Arc::new(CappedLedger::new(1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap();
    (cache, dir)
}

#[test]
fn close_releases_the_directory_lock_before_it_returns() {
    let (cache, dir) = dir_cache("lock");
    // While it is open the directory is locked: a second cache over it is refused.
    assert!(matches!(
        QueryCache::open(
            CacheConfig::dir(&dir)
                .max_bytes(4 * 32 * 1024)
                .max_memory(1024 * 1024)
                .segment_size(32 * 1024)
                .build()
                .unwrap(),
            Arc::new(CappedLedger::new(1024 * 1024)),
            Arc::new(NoopNotifier),
            None,
        ),
        Err(SagaxError::DirectoryLocked(_))
    ));
    cache.close().unwrap();
    assert!(cache.is_closed());
    // No sleep, no retry: the next open, with the closed cache still alive, succeeds.
    let reopened = QueryCache::open(
        CacheConfig::dir(&dir)
            .max_bytes(4 * 32 * 1024)
            .max_memory(1024 * 1024)
            .segment_size(32 * 1024)
            .build()
            .unwrap(),
        Arc::new(CappedLedger::new(1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    );
    assert!(reopened.is_ok(), "the directory stayed locked after close");
    drop(cache);
    reopened.unwrap().close().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn close_is_idempotent_and_refuses_later_work() {
    let (cache, dir) = dir_cache("idem");
    cache.close().unwrap();
    cache.close().unwrap();
    assert!(cache.is_closed());
    assert!(matches!(cache.ensure_open(), Err(SagaxError::CacheClosed)));
    let dialect: Arc<dyn Dialect> = Arc::new(StandardDialect::default());
    assert!(!cache.run_job(None, 1, &dialect, &Arc::new(LayoutRegistry::new())));
    drop(cache);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn close_returns_indexed_plan_ledger_bytes_before_returning() {
    let ledger = Arc::new(CappedLedger::new(1024 * 1024));
    let cache = QueryCache::open(
        CacheConfig::memory()
            .max_memory(1024 * 1024)
            .build()
            .unwrap(),
        Arc::clone(&ledger) as Arc<dyn Ledger>,
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap();
    assert_eq!(ledger.used_bytes(), 0);
    let _rec = cache.register_or_get(record(b"plan_ledger"));
    assert!(ledger.used_bytes() > 0);
    assert!(cache.metrics().memory_bytes > 0);
    cache.close().unwrap();
    assert_eq!(
        ledger.used_bytes(),
        0,
        "close must release indexed plan ledger bytes before returning"
    );
    assert_eq!(cache.metrics().memory_bytes, 0);
    assert_eq!(cache.metrics().index_len, 0);
}

#[test]
fn reentrant_close_from_ledger_release_does_not_deadlock() {
    use std::sync::Mutex;

    struct ReentrantLedger {
        inner: CappedLedger,
        cache: Mutex<Option<Arc<QueryCache>>>,
        reentered: AtomicBool,
    }

    impl Ledger for ReentrantLedger {
        fn try_reserve(&self, bytes: usize) -> Result<()> {
            self.inner.try_reserve(bytes)
        }

        fn release(&self, bytes: usize) {
            self.inner.release(bytes);
            if !self.reentered.swap(true, Ordering::AcqRel)
                && let Some(c) = self.cache.lock().unwrap().as_ref().cloned()
            {
                c.close().expect("reentrant close must succeed");
            }
        }

        fn used_bytes(&self) -> usize {
            self.inner.used_bytes()
        }

        fn limit_bytes(&self) -> Option<usize> {
            self.inner.limit_bytes()
        }
    }

    let ledger = Arc::new(ReentrantLedger {
        inner: CappedLedger::new(1024 * 1024),
        cache: Mutex::new(None),
        reentered: AtomicBool::new(false),
    });
    let cache = Arc::new(
        QueryCache::open(
            CacheConfig::memory()
                .max_memory(1024 * 1024)
                .build()
                .unwrap(),
            Arc::clone(&ledger) as Arc<dyn Ledger>,
            Arc::new(NoopNotifier),
            None,
        )
        .unwrap(),
    );
    *ledger.cache.lock().unwrap() = Some(Arc::clone(&cache));

    let _rec = cache.register_or_get(record(b"reentrant_plan"));
    assert!(ledger.used_bytes() > 0);
    cache.close().unwrap();
    assert!(ledger.reentered.load(Ordering::Acquire));
    assert_eq!(ledger.used_bytes(), 0);
    *ledger.cache.lock().unwrap() = None;
}

#[cfg(unix)]
#[test]
fn close_with_more_than_1024_copied_mappings_leaks_zero_ledger_bytes() {
    use crate::record::{LoadedKernel, SegmentMapping};
    use sagax_jit::ExecutableMapping;

    let ledger = Arc::new(CappedLedger::new(256 * 1024 * 1024));
    let cache = QueryCache::open(
        CacheConfig::memory()
            .max_memory(64 * 1024 * 1024)
            .load_mode(LoadMode::Copied)
            .build()
            .unwrap(),
        Arc::clone(&ledger) as Arc<dyn Ledger>,
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap();

    // Minimal valid stub bytes (never executed here, only mapped/unmapped to exercise >1024
    // mappings overflowing the fast ring of `ReleaseQueue` during `close`).
    let stub = [0xC3u8; 16];
    let page = sagax_jit::loader::os_page_size() as usize;
    let count = 1100usize;
    for i in 0..count {
        let key = format!("overflow_plan_{i:04}");
        let rec = cache.register_or_get(record(key.as_bytes()));
        ledger.try_reserve(page).unwrap();
        let map = ExecutableMapping::from_copied_bytes(&stub).unwrap();
        let seg_map = Arc::new(SegmentMapping::new_with_copied(
            map,
            0,
            page,
            Arc::clone(&ledger) as Arc<dyn Ledger>,
            Arc::clone(&cache.release_queue),
        ));
        rec.publish_kernel(LoadedKernel::new(
            seg_map,
            stub.len(),
            CodeTag::current("", "", ""),
            Box::new([]),
        ))
        .unwrap();
    }
    assert!(ledger.used_bytes() >= count * page);
    cache.close().unwrap();
    drain_until_uncharged(&cache, &ledger);
    assert_eq!(
        ledger.used_bytes(),
        0,
        "all >1024 mappings and plan records must be drained and refunded on close"
    );
}

#[cfg(unix)]
#[test]
fn a_kernel_with_an_entry_outside_its_code_is_not_published() {
    use crate::record::{EntryRef, LoadedKernel, ReleaseQueue, SegmentMapping};
    use sagax_data::native::InputForm;
    use sagax_jit::ExecutableMapping;

    let map = ExecutableMapping::from_copied_bytes(&[0xC3u8; 8]).unwrap();
    let seg_map = Arc::new(SegmentMapping::new(
        map,
        0,
        None,
        Arc::new(ReleaseQueue::new(4)),
    ));
    let entry = |offset| EntryRef {
        op_index: 0,
        class: KernelClass::MultiFilter,
        form: InputForm::LentBatch,
        offset,
    };
    let kernel = |entries| {
        LoadedKernel::new(
            Arc::clone(&seg_map),
            8,
            CodeTag::current("", "", ""),
            entries,
        )
    };
    let rec = record(b"entries");
    assert!(matches!(
        rec.publish_kernel(kernel(Box::new([entry(0), entry(8)]))),
        Err(SagaxError::JitLoad(_))
    ));
    assert!(
        rec.native_slot.load().is_none(),
        "refused code is not published"
    );
    rec.publish_kernel(kernel(Box::new([entry(0), entry(7)])))
        .unwrap();
    assert!(rec.native_slot.load().is_some());
}

#[test]
fn a_dropped_verify_requeue_lets_a_later_run_ask_again() {
    let cache = QueryCache::open(
        CacheConfig::memory()
            .max_memory(1024 * 1024)
            .job_queue_cap(16)
            .build()
            .unwrap(),
        Arc::new(CappedLedger::new(1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap();
    let rec = record(b"verify");
    rec.disk_loc.store_some(DiskCodeLoc {
        segment_id: 1,
        code_offset: 0,
        code_len: 0,
        code_digest: Digest32([0; 32]),
        code_tag: CodeTag::current("", "", ""),
        entries: Box::new([]),
        verified: false,
    });
    assert!(rec.try_claim_verify());
    // Another job holds the store and the queue is full: the deferral cannot be queued.
    let StoreAcquire::Acquired(_held) = cache.try_acquire_store() else {
        panic!("expected open idle store");
    };
    while cache
        .enqueue_job(CacheJob::AddRecord(record(b"filler")))
        .is_ok()
    {}
    cache.handle_verify_disk(Arc::clone(&rec), None);
    assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 1);
    assert!(
        rec.try_claim_verify(),
        "the dropped request must release its claim"
    );
}

pub(super) fn small_cache() -> QueryCache {
    QueryCache::open(
        CacheConfig::memory()
            .max_memory(1024 * 1024)
            .job_queue_cap(16)
            .load_mode(LoadMode::Copied)
            .build()
            .unwrap(),
        Arc::new(CappedLedger::new(1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap()
}

pub(super) fn fill(cache: &QueryCache) {
    while cache.enqueue_job(CacheJob::EvictStalePins).is_ok() {}
}

fn drain(cache: &QueryCache) {
    while cache.dequeue_job().is_some() {}
}

/// Fill the compile queue with requests of records that hold no claim.
pub(super) fn fill_compiles(cache: &QueryCache) {
    while cache.enqueue_compile(record(b"filler")).is_ok() {}
}

fn drain_compiles(cache: &QueryCache) {
    while cache.dequeue_compile().is_some() {}
}

pub(super) fn one_stage_plan() -> NativePlan {
    NativePlan {
        entries: Box::new([NativeStage::new(0, KernelClass::MultiFilter)]),
    }
}

fn kernel() -> PlanCode {
    PlanCode {
        tag: CodeTag::current("", "", ""),
        code: Vec::new(),
        entries: Box::new([]),
    }
}

#[test]
fn a_full_queue_counts_the_drop_of_every_request_and_a_later_run_asks_again() {
    let cache = small_cache();
    // A compile request.
    let rec = record(b"compile");
    rec.set_native_plan(one_stage_plan());
    fill_compiles(&cache);
    assert!(!cache.request_compile(Arc::clone(&rec)));
    assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 1);
    drain_compiles(&cache);
    assert!(
        cache.request_compile(Arc::clone(&rec)),
        "a later run must be able to ask again"
    );
    drain_compiles(&cache);

    // A disk check.
    let rec = record(b"verify");
    fill(&cache);
    assert!(!cache.request_verify_disk(&rec));
    assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 2);
    drain(&cache);
    assert!(cache.request_verify_disk(&rec));
    drain(&cache);

    // An add and a stale-pin pass.
    fill(&cache);
    assert!(!cache.submit_add(record(b"add")));
    assert!(!cache.submit_evict_stale());
    assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 4);
}

#[test]
fn a_dropped_stale_tag_recompile_or_persist_clears_the_claim_and_the_start() {
    let cache = small_cache();
    let rec = record(b"stale");
    assert!(rec.try_claim_compile() && rec.try_start_compile());
    fill(&cache);
    assert!(!cache.push_job(CacheJob::RecompileStaleTag(Arc::clone(&rec))));
    assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 1);
    assert!(
        rec.try_claim_compile() && rec.try_start_compile(),
        "a dropped recompile must leave the plan free to ask and compile again"
    );
    assert!(!cache.push_job(CacheJob::PersistAndLoad {
        record: Arc::clone(&rec),
        kernel: kernel(),
    }));
    assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 2);
    assert!(rec.try_claim_compile() && rec.try_start_compile());
}

#[test]
fn a_persist_batch_that_cannot_be_requeued_is_counted_and_releases_its_claim() {
    let cache = small_cache();
    let rec = record(b"persist");
    assert!(rec.try_claim_compile() && rec.try_start_compile());
    // The store is busy and the queue is full: the batch goes back nowhere.
    let StoreAcquire::Acquired(_held) = cache.try_acquire_store() else {
        panic!("expected open idle store");
    };
    fill(&cache);
    cache.handle_persist_and_load(vec![(Arc::clone(&rec), kernel())]);
    assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 1);
    assert!(rec.try_claim_compile() && rec.try_start_compile());
}

#[test]
fn the_estimate_scales_the_sampled_cycles_by_every_call_over_the_sampled_calls() {
    let cache = small_cache();
    let rec = record(b"estimate");
    assert_eq!(rec.estimated_cycles(), None, "no call sampled yet");
    assert_eq!(cache.estimated_ns(&rec), None);
    // Two runs: 10 calls with 2 timed at 300 cycles, then 6 calls with 1 timed at 100.
    let tick = cache.epoch();
    rec.record_run(
        10,
        SampleCounts {
            kernel_calls: 10,
            sampled_calls: 2,
            sampled_cycles: 300,
        },
        tick,
    );
    rec.record_run(
        6,
        SampleCounts {
            kernel_calls: 6,
            sampled_calls: 1,
            sampled_cycles: 100,
        },
        tick,
    );
    // 400 sampled cycles * 16 calls / 3 sampled calls.
    assert_eq!(rec.estimated_cycles(), Some(400 * 16 / 3));
    // The products overflow u64 and stay exact in u128.
    let big = record(b"big");
    big.record_run(
        1,
        SampleCounts {
            kernel_calls: u64::MAX,
            sampled_calls: u64::MAX,
            sampled_cycles: u64::MAX / 2,
        },
        tick,
    );
    assert_eq!(big.estimated_cycles(), Some(u64::MAX / 2));
}

#[test]
fn cycles_become_nanoseconds_by_the_ratio_the_jobs_summed() {
    let cache = small_cache();
    if counter_hz() != 0 {
        // The counter states its frequency: no job ratio is read.
        assert_eq!(
            cache.cycles_to_ns(counter_hz()),
            Some(1_000_000_000),
            "one second of counter cycles"
        );
        return;
    }
    assert_eq!(cache.cycles_to_ns(1_000), None, "no job has run");
    cache.job_ns.store(500, Ordering::Relaxed);
    cache.job_cycles.store(1_000, Ordering::Relaxed);
    assert_eq!(cache.cycles_to_ns(4_000), Some(2_000));
}

#[test]
fn a_job_that_ran_adds_its_time_and_cycles_to_the_sums() {
    let cache = small_cache();
    let (d, l) = (
        Arc::new(StandardDialect::new()) as Arc<dyn Dialect>,
        Arc::new(LayoutRegistry::new()),
    );
    assert!(!cache.run_job(None, 1, &d, &l), "no job queued");
    assert_eq!(cache.job_cycles.load(Ordering::Relaxed), 0);
    assert!(cache.push_job(CacheJob::AddRecord(record(b"timed"))));
    assert!(cache.run_job(None, 1, &d, &l));
    if cycles() != 0 {
        assert!(cache.job_cycles.load(Ordering::Relaxed) > 0);
    }
}

/// A record with a one-stage plan that has run `cost` ns of interpreter time, requested.
pub(super) fn requested(
    cache: &QueryCache,
    key: &[u8],
    cost: u64,
    use_count: u64,
) -> Arc<PlanRecord> {
    let rec = record(key);
    rec.set_native_plan(one_stage_plan());
    // One call, timed: its cycles are the plan's whole interpreter time.
    rec.counts.kernel_calls.store(1, Ordering::Relaxed);
    rec.counts.sampled_calls.store(1, Ordering::Relaxed);
    rec.counts.sampled_cycles.store(cost, Ordering::Relaxed);
    rec.counts.use_count.store(use_count, Ordering::Relaxed);
    assert!(rec.try_claim_compile());
    assert!(cache.push_compile_request(Arc::clone(&rec)));
    rec
}

/// One compile of `class` that took `ns`, as `handle_compile_job` records it.
pub(super) fn timed_compile(cache: &QueryCache, class: KernelClass, ns: u64) {
    cache.compile_ns_sum[class.index()].fetch_add(ns, Ordering::Relaxed);
    cache.compile_ns_cnt[class.index()].fetch_add(1, Ordering::Relaxed);
}

/// Make `rec` look like a plan the interpreter has spent `ns` nanoseconds on, whatever the
/// target's counter: one timed call, with the clock set to one nanosecond per cycle.
pub(super) fn spent(cache: &QueryCache, rec: &PlanRecord, ns: u64) {
    let ratio = counter_hz() == 0;
    if ratio {
        cache.job_ns.store(1_000, Ordering::Relaxed);
        cache.job_cycles.store(1_000, Ordering::Relaxed);
    }
    let hz = counter_hz();
    let cycles = if ratio {
        ns
    } else {
        u64::try_from(u128::from(ns) * u128::from(hz) / 1_000_000_000).unwrap_or(u64::MAX)
    };
    rec.counts.kernel_calls.store(1, Ordering::Relaxed);
    rec.counts.sampled_calls.store(1, Ordering::Relaxed);
    rec.counts.sampled_cycles.store(cycles, Ordering::Relaxed);
}

#[test]
fn the_expected_compile_time_is_the_sum_of_the_class_averages() {
    let cache = small_cache();
    let plan = NativePlan {
        entries: Box::new([
            NativeStage::new(0, KernelClass::MultiFilter),
            NativeStage::new(1, KernelClass::LayoutDecode),
        ]),
    };
    assert_eq!(
        cache.expected_compile_ns(&plan),
        None,
        "no seed, no compile yet"
    );
    timed_compile(&cache, KernelClass::MultiFilter, 300);
    timed_compile(&cache, KernelClass::MultiFilter, 100);
    assert_eq!(
        cache.expected_compile_ns(&plan),
        None,
        "one class still unknown"
    );
    timed_compile(&cache, KernelClass::LayoutDecode, 50);
    assert_eq!(cache.expected_compile_ns(&plan), Some(200 + 50));
    assert_eq!(cache.expected_compile_ns(&NativePlan::default()), Some(0));
}

#[test]
fn a_plan_asks_at_the_first_run_end_where_the_estimate_passes_and_not_before() {
    let cache = small_cache();
    let rec = record(b"earns");
    assert!(!cache.earns_compile(&rec), "no plan selected yet");
    rec.set_native_plan(one_stage_plan());
    assert!(
        cache.earns_compile(&rec),
        "first compile of the class in this process: asked without the test"
    );
    timed_compile(&cache, KernelClass::MultiFilter, 1_000);
    assert!(
        !cache.earns_compile(&rec),
        "known compile time, no sampled call"
    );
    spent(&cache, &rec, 999);
    assert!(
        !cache.earns_compile(&rec),
        "999 ns spent against a 1000 ns compile"
    );
    spent(&cache, &rec, 1_000);
    assert!(
        cache.earns_compile(&rec),
        "the estimate passes the expected time"
    );
}

#[test]
fn a_plan_with_no_entry_never_asks() {
    let cache = small_cache();
    let rec = record(b"empty");
    rec.set_native_plan(NativePlan::default());
    spent(&cache, &rec, u64::MAX / 4);
    assert!(!cache.earns_compile(&rec));
}

#[test]
fn waiting_requests_are_compiled_in_order_of_their_current_estimates() {
    let cache = small_cache();
    // The frozen `use_count + rows_processed` of the old push would order these cold, warm,
    // hot; their estimates order them hot, cold, warm.
    let cold = requested(&cache, b"cold", 500, 9_000);
    let warm = requested(&cache, b"warm", 100, 1_000);
    let hot = requested(&cache, b"hot", 900, 1);
    let mut order = Vec::new();
    while let Some(rec) = cache.pick_hottest() {
        order.push(if Arc::ptr_eq(&rec, &cold) {
            "cold"
        } else if Arc::ptr_eq(&rec, &warm) {
            "warm"
        } else {
            assert!(Arc::ptr_eq(&rec, &hot));
            "hot"
        });
    }
    assert_eq!(order, ["hot", "cold", "warm"]);
    assert!(!cache.run_compile_request(None), "the queue is empty");
}

#[test]
fn a_push_back_into_a_full_queue_releases_the_claim_counts_the_drop_and_a_later_run_asks_again() {
    let cache = small_cache();
    let first = requested(&cache, b"first", 10, 0);
    let second = requested(&cache, b"second", 20, 0);
    // A worker fills the queue while the scan holds one request: the push-back finds it full.
    let held = cache.dequeue_compile().unwrap();
    fill_compiles(&cache);
    assert!(cache.compile_requests.is_full());
    assert!(!cache.push_compile_request(Arc::clone(&held)));
    assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 1);
    assert!(
        held.try_claim_compile(),
        "the drop released the claim, so the plan asks again"
    );
    drop((first, second));
}

#[test]
fn job_status_counts_queued_requests_and_moves_jobs_run() {
    let cache = small_cache();
    assert_eq!(cache.job_status(), JobStatus::default());
    assert!(cache.submit_add(record(b"add")));
    let _ = requested(&cache, b"asks", 1, 0);
    let st = cache.job_status();
    assert_eq!((st.queued, st.compiles_waiting, st.jobs_run), (1, 1, 0));
    let (d, l) = (
        Arc::new(StandardDialect::new()) as Arc<dyn Dialect>,
        Arc::new(LayoutRegistry::new()),
    );
    // Turn 0 tries the job queue first, turn 1 the compile queue: both run, in that order.
    assert!(cache.run_job(None, 1, &d, &l));
    assert_eq!(cache.job_status().queued, 0);
    assert_eq!(cache.job_status().compiles_waiting, 1);
    assert!(cache.run_job(None, 1, &d, &l));
    let st = cache.job_status();
    assert_eq!((st.queued, st.compiles_waiting, st.jobs_run), (0, 0, 2));
    assert!(!cache.run_job(None, 1, &d, &l));
    assert_eq!(
        cache.job_status().jobs_run,
        2,
        "no job ran, so the count stays"
    );
}

#[test]
fn neither_queue_starves_the_other() {
    let cache = small_cache();
    let (d, l) = (
        Arc::new(StandardDialect::new()) as Arc<dyn Dialect>,
        Arc::new(LayoutRegistry::new()),
    );
    for i in 0..4u8 {
        assert!(cache.submit_add(record(&[i])));
        let _ = requested(&cache, &[b'r', i], 1, 0);
    }
    let mut seen = Vec::new();
    for _ in 0..8 {
        let before = cache.job_status();
        assert!(cache.run_job(None, 1, &d, &l));
        let after = cache.job_status();
        seen.push(after.queued < before.queued);
    }
    // Alternating turns: a job from the job queue, then a compile request, and so on.
    assert_eq!(seen, [true, false, true, false, true, false, true, false]);
}

#[test]
fn store_guard_panic_hands_off_cleanly_so_close_never_hangs() {
    let (cache, dir) = dir_cache("panic_handoff");
    let cache = Arc::new(cache);
    let entered = Arc::new(AtomicBool::new(false));
    let release_panic = Arc::new(AtomicBool::new(false));

    let c1 = Arc::clone(&cache);
    let e1 = Arc::clone(&entered);
    let r1 = Arc::clone(&release_panic);
    let holder = std::thread::spawn(move || {
        let StoreAcquire::Acquired(_guard) = c1.try_acquire_store() else {
            panic!("expected open idle store");
        };
        e1.store(true, Ordering::Release);
        while !r1.load(Ordering::Acquire) {
            core::hint::spin_loop();
        }
        panic!("simulated background store job panic");
    });

    while !entered.load(Ordering::Acquire) {
        std::thread::yield_now();
    }

    // Hand the close off; it must return at once without waiting for the holder.
    let outcome = cache.close().unwrap();
    assert_eq!(outcome, CloseOutcome::HandedOff);
    assert!(
        !cache.is_closed(),
        "is_closed must wait for the final state"
    );

    release_panic.store(true, Ordering::Release);
    assert!(holder.join().is_err(), "holder thread should have panicked");
    assert!(cache.is_closed());
    // Directory lock must be released so a second cache can open immediately.
    let reopened = QueryCache::open(
        CacheConfig::dir(&dir)
            .max_bytes(4 * 32 * 1024)
            .max_memory(1024 * 1024)
            .segment_size(32 * 1024)
            .build()
            .unwrap(),
        Arc::new(CappedLedger::new(1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    );
    assert!(reopened.is_ok());
    reopened.unwrap().close().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A job panics with a close handed to it, and the host's ledger panics too while the job's guard
/// finishes that close. The second panic must not leave the guard's drop: that aborts the process.
#[test]
fn a_ledger_panic_while_an_unwinding_job_finishes_the_close_does_not_abort() {
    struct PanickingRelease(AtomicBool);
    impl Ledger for PanickingRelease {
        fn try_reserve(&self, _bytes: usize) -> Result<()> {
            Ok(())
        }
        fn release(&self, _bytes: usize) {
            if self.0.swap(false, Ordering::AcqRel) {
                panic!("simulated ledger panic");
            }
        }
        fn used_bytes(&self) -> usize {
            0
        }
        fn limit_bytes(&self) -> Option<usize> {
            None
        }
    }

    let (first, dir) = dir_cache("double_panic");
    first.close().unwrap();
    let ledger = Arc::new(PanickingRelease(AtomicBool::new(false)));
    let config = CacheConfig::dir(&dir)
        .max_bytes(4 * 32 * 1024)
        .max_memory(1024 * 1024)
        .segment_size(32 * 1024)
        .build()
        .unwrap();
    let cache = QueryCache::open(
        config,
        Arc::clone(&ledger) as Arc<dyn Ledger>,
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap();
    cache.register_or_get(record(b"charged"));

    let job = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let StoreAcquire::Acquired(_guard) = cache.try_acquire_store() else {
            panic!("expected an open idle store");
        };
        assert_eq!(cache.close().unwrap(), CloseOutcome::HandedOff);
        ledger.0.store(true, Ordering::Release);
        panic!("simulated job panic");
    }));
    assert_eq!(
        job.unwrap_err().downcast_ref::<&str>(),
        Some(&"simulated job panic"),
        "the job's own panic is the one that goes on"
    );
    assert!(
        !ledger.0.load(Ordering::Acquire),
        "the ledger never panicked"
    );
    assert!(cache.is_closed());
    drop(open_dir_cache(&dir).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn store_guard_panic_without_closer_poisons_store_and_close_still_releases_lock() {
    let (cache, dir) = dir_cache("poison");
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let StoreAcquire::Acquired(_guard) = cache.try_acquire_store() else {
            panic!("expected open idle store");
        };
        panic!("simulated store panic without concurrent close");
    }));
    assert!(res.is_err());
    assert_eq!(cache.store_state.load(Ordering::Acquire), STORE_POISONED);
    assert!(
        matches!(cache.try_acquire_store(), StoreAcquire::Closed),
        "a poisoned store must never be silently reused"
    );
    assert_eq!(cache.metrics().store_poisoned_refusals, 1);
    cache.close().unwrap();
    assert_eq!(cache.store_state.load(Ordering::Acquire), STORE_CLOSED);
    let reopened = QueryCache::open(
        CacheConfig::dir(&dir)
            .max_bytes(4 * 32 * 1024)
            .max_memory(1024 * 1024)
            .segment_size(32 * 1024)
            .build()
            .unwrap(),
        Arc::new(CappedLedger::new(1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    );
    assert!(
        reopened.is_ok(),
        "close must release DirLock on poisoned store"
    );
    reopened.unwrap().close().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dropping_a_cache_returns_its_plan_memory_to_the_ledger() {
    let ledger = Arc::new(CappedLedger::new(1024 * 1024));
    let cache = QueryCache::open(
        CacheConfig::memory()
            .max_memory(1024 * 1024)
            .build()
            .unwrap(),
        Arc::clone(&ledger) as Arc<dyn Ledger>,
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap();
    for i in 0..8u8 {
        cache.register_or_get(record(&[i]));
    }
    assert!(ledger.used_bytes() > 0);
    drop(cache);
    assert_eq!(ledger.used_bytes(), 0);
}

/// Drain the cache's releases until `ledger` is empty, for at most five seconds. A reader pinned on
/// another thread (the other tests of this process) can hold a release back for a moment.
fn drain_until_uncharged(cache: &QueryCache, ledger: &CappedLedger) {
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    while ledger.used_bytes() != 0 && Instant::now() < deadline {
        cache.drain_releases();
        std::thread::yield_now();
    }
}

fn open_dir_cache(dir: &std::path::Path) -> Result<QueryCache> {
    QueryCache::open(
        CacheConfig::dir(dir)
            .max_bytes(4 * 32 * 1024)
            .max_memory(1024 * 1024)
            .segment_size(32 * 1024)
            .build()?,
        Arc::new(CappedLedger::new(1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
}

#[cfg(unix)]
#[test]
fn close_called_by_the_ledger_inside_a_store_job_returns() {
    use std::sync::{OnceLock, Weak};

    struct Closing {
        inner: CappedLedger,
        cache: OnceLock<Weak<QueryCache>>,
        armed: AtomicBool,
    }
    impl Ledger for Closing {
        fn try_reserve(&self, bytes: usize) -> Result<()> {
            if self.armed.swap(false, Ordering::AcqRel)
                && let Some(cache) = self.cache.get().and_then(Weak::upgrade)
            {
                let _ = cache.close();
            }
            self.inner.try_reserve(bytes)
        }
        fn release(&self, bytes: usize) {
            self.inner.release(bytes);
        }
        fn used_bytes(&self) -> usize {
            self.inner.used_bytes()
        }
        fn limit_bytes(&self) -> Option<usize> {
            self.inner.limit_bytes()
        }
    }
    let page = sagax_jit::loader::os_page_size() as usize;
    let seg = 8 * page;
    let dir = std::env::temp_dir().join(format!("sagax_cache_reenter_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let ledger = Arc::new(Closing {
        inner: CappedLedger::new(4 * 1024 * 1024),
        cache: OnceLock::new(),
        armed: AtomicBool::new(false),
    });
    let cache = Arc::new(
        QueryCache::open(
            CacheConfig::dir(&dir)
                .max_bytes(4 * seg as u64)
                .max_memory(1024 * 1024)
                .segment_size(seg)
                .load_mode(LoadMode::Copied)
                .build()
                .unwrap(),
            Arc::clone(&ledger) as Arc<dyn Ledger>,
            Arc::new(NoopNotifier),
            None,
        )
        .unwrap(),
    );
    let _ = ledger.cache.set(Arc::downgrade(&cache));
    let rec = record(b"reenter");
    let code = PlanCode {
        tag: CodeTag::current("", "", ""),
        code: vec![0xC3; 16],
        entries: Box::new([]),
    };
    ledger.armed.store(true, Ordering::Release);
    let (tx, rx) = std::sync::mpsc::channel();
    let c = Arc::clone(&cache);
    let job = std::thread::spawn(move || {
        c.handle_persist_and_load(vec![(rec, code)]);
        let _ = tx.send(());
    });
    let returned = rx.recv_timeout(std::time::Duration::from_secs(5)).is_ok();
    assert!(
        !ledger.armed.load(Ordering::Acquire),
        "the job never reached the ledger"
    );
    assert!(
        returned,
        "close() inside a store job waits for its own thread"
    );
    job.join().unwrap();
    // The handed-off close finished on the job thread when its StoreGuard dropped.
    assert!(cache.is_closed());
    match open_dir_cache(&dir) {
        Ok(reopened) => assert_eq!(reopened.close().unwrap(), CloseOutcome::Closed),
        Err(e) => panic!("directory lock was not released: {e}"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn close_frees_code_that_an_idle_job_thread_trimmed() {
    use crate::record::{LoadedKernel, SegmentMapping};
    use sagax_core::{CollectionId, DataType, FieldId};
    use sagax_data::{
        FieldEncoding, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec,
    };
    use sagax_jit::ExecutableMapping;
    use std::sync::mpsc;

    let page = sagax_jit::loader::os_page_size() as usize;
    let ledger = Arc::new(CappedLedger::new(16 * 1024 * 1024));
    let cache = Arc::new(
        QueryCache::open(
            CacheConfig::memory()
                .max_memory(1024 * 1024)
                .load_mode(LoadMode::Copied)
                .build()
                .unwrap(),
            Arc::clone(&ledger) as Arc<dyn Ledger>,
            Arc::new(NoopNotifier),
            None,
        )
        .unwrap(),
    );
    let rec = cache.register_or_get(record(b"trimmed"));
    ledger.try_reserve(page).unwrap();
    rec.publish_kernel(LoadedKernel::new(
        Arc::new(SegmentMapping::new_with_copied(
            ExecutableMapping::from_copied_bytes(&[0xC3u8; 16]).unwrap(),
            0,
            page,
            Arc::clone(&ledger) as Arc<dyn Ledger>,
            Arc::clone(&cache.release_queue),
        )),
        16,
        CodeTag::current("", "", ""),
        Box::new([]),
    ))
    .unwrap();
    drop(rec);
    // Pins differing from the record's make it a stale-pin eviction candidate for the job.
    let mut layouts = LayoutRegistry::new();
    layouts.register(LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(77)),
        encoding: LayoutEncoding::FixedTuple,
        fields: vec![LayoutField {
            field_id: FieldId(0),
            wire_tag: 1,
            data_type: DataType::Int64,
            encoding: FieldEncoding::FixedI64Le,
        }],
    });
    let new_layouts = Arc::new(layouts);
    let dialect: Arc<dyn Dialect> = Arc::new(StandardDialect::new());
    assert!(cache.submit_evict_stale());

    let (trimmed_tx, trimmed_rx) = mpsc::channel();
    let (quit_tx, quit_rx) = mpsc::channel::<()>();
    let c = Arc::clone(&cache);
    let job = std::thread::spawn(move || {
        // Registering the record queued a job of its own ahead of the trim: run until none is left.
        while c.run_job(None, 1, &dialect, &new_layouts) {}
        trimmed_tx.send(c.index.is_empty()).unwrap();
        let _ = quit_rx.recv();
    });
    let trimmed = trimmed_rx.recv().unwrap();
    assert!(trimmed, "the stale-pin job must trim the record");
    // The job thread is idle but alive.
    drain_until_uncharged(&cache, &ledger);
    let after = ledger.used_bytes();
    drop(quit_tx);
    job.join().unwrap();
    assert_eq!(
        after, 0,
        "the job thread must not keep retired code mapped after trimming the plan"
    );
    cache.close().unwrap();
}

#[test]
fn is_closed_is_true_only_once_the_directory_lock_is_free() {
    let (cache, dir) = dir_cache("is_closed_lock");
    let cache = Arc::new(cache);
    let StoreAcquire::Acquired(guard) = cache.try_acquire_store() else {
        panic!("expected an open idle store");
    };
    let (tx, rx) = std::sync::mpsc::channel();
    let c = Arc::clone(&cache);
    let closer = std::thread::spawn(move || {
        let outcome = c.close();
        let _ = tx.send(outcome);
    });
    let outcome = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("close must return without waiting for a job holding the store");
    assert_eq!(outcome.unwrap(), CloseOutcome::HandedOff);
    assert!(
        !cache.is_closed(),
        "is_closed must stay false while the job holds the store"
    );
    assert!(matches!(
        open_dir_cache(&dir),
        Err(SagaxError::DirectoryLocked(_))
    ));
    drop(guard);
    closer.join().unwrap();
    assert!(cache.is_closed());
    let reopened = open_dir_cache(&dir);
    assert!(
        reopened.is_ok(),
        "is_closed was true while the directory was locked"
    );
    reopened.unwrap().close().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn is_closed_reopen_succeeds_in_a_loop() {
    let dir = std::env::temp_dir().join(format!("sagax_cache_reopen_loop_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut last = open_dir_cache(&dir).unwrap();
    for cycle in 0..200 {
        last.close().unwrap();
        assert!(last.is_closed(), "cycle {cycle}: is_closed must be final");
        last = match open_dir_cache(&dir) {
            Ok(next) => next,
            Err(e) => panic!("cycle {cycle}: reopen after is_closed failed: {e}"),
        };
    }
    last.close().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(all(feature = "jit", target_os = "linux"))]
#[test]
fn a_full_disk_cache_evicts_one_segment_per_write() {
    let page = sagax_jit::loader::os_page_size() as usize;
    let seg = 8 * page;
    let dir = std::env::temp_dir().join(format!("sagax_cache_cap_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mode = probe_load_mode_with_reason(Some(dir.as_path())).0;
    assert_eq!(
        mode,
        LoadMode::FromFile,
        "this directory cannot map files executable: the probe proves nothing here"
    );
    let ledger: Arc<dyn Ledger> = Arc::new(CappedLedger::new(1024 * 1024));
    let queue = Arc::new(ReleaseQueue::new(16));
    let mut store = SegmentStore::open(
        CacheConfig::dir(&dir)
            .max_bytes(4 * seg as u64)
            .max_memory(1024 * 1024)
            .segment_size(seg)
            .load_mode(LoadMode::FromFile)
            .build()
            .unwrap(),
        Arc::new(OsFileOps),
        LoadMode::FromFile,
        Arc::clone(&queue),
        Arc::new(AtomicU64::new(0)),
    )
    .unwrap();
    let mut report = Vec::new();
    for i in 0..40u32 {
        let rec = record(format!("cap{i}").as_bytes());
        let code = PlanCode {
            tag: CodeTag::current("", "", ""),
            code: vec![0xC3; 64],
            entries: Box::new([]),
        };
        let before = store.evicted_segments();
        let written = store
            .write_batch(&[(rec, code)], &ledger, &|_: &[u8]| false)
            .map(drop);
        let evicted = store.evicted_segments() - before;
        if written.is_err() || evicted > 0 {
            report.push(format!(
                "write {i}: evicted {evicted} segments, result {written:?}"
            ));
        }
        queue.drain_all();
    }
    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        report
            .iter()
            .all(|l| l.contains("evicted 1 segments, result Ok")),
        "a full disk cache must evict one segment and take the write: {report:?}"
    );
}

#[test]
fn first_open_of_a_new_directory_picks_the_same_load_mode_as_the_second() {
    let dir = std::env::temp_dir().join(format!(
        "sagax_cache_fresh_mode_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        !dir.exists(),
        "the directory must not exist before the first open"
    );
    let first = open_dir_cache(&dir).unwrap();
    let first_mode = first.load_mode();
    first.close().unwrap();
    let second = open_dir_cache(&dir).unwrap();
    let second_mode = second.load_mode();
    second.close().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(first_mode, second_mode);
}
