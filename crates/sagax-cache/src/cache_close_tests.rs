//! Unit tests for [`QueryCache`] close handoff, directory lock release, eviction, and load mode.

use super::super::*;
use super::{dir_cache, drain_until_uncharged, open_dir_cache, record};
use crate::record::PlanCode;
use sagax_core::{CappedLedger, Dialect, NoopNotifier, StandardDialect};
use sagax_jit::CodeTag;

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
