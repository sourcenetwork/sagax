//! Closing an engine releases its cache directory: the `.sgax` lock is free the moment `close`
//! returns, the directory may be opened again in the same process, any run in flight across
//! `close` finishes cleanly without SIGSEGV, dropping an older closed engine never disturbs a
//! newer engine's mappings, copied code and ledger bytes are released before `close` returns,
//! `close` hands off to an in-flight store job without waiting, and anything that outlives
//! `close` is refused with `SagaxError::CacheClosed`.

mod common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, mpsc};
use std::time::Duration;

/// Coordinates tests that assert synchronous `kovan` reclamation during `close()` (shared read)
/// against tests that deliberately block a thread while pinning the process-global `kovan` epoch
/// across blocking channel waits (exclusive write).
static KOVAN_EPOCH_GATE: RwLock<()> = RwLock::new(());

use sagax::{
    ArtifactOrigin, BinaryOp, CacheConfig, CappedLedger, CloseOutcome, CollectionId, CompilePolicy,
    DataType, Engine, ExecutionKnobs, Expr, FieldId, FileOps, Ledger, LoadMode, MemoryRowSink,
    OsFileOps, ParamValue, PlanNode, PlanSpec, ReferenceEvaluator, ResumeInput, RowEntry, RowPage,
    RowSink, SagaxError, ScalarValue, SinkStatus, Step, Workspace,
};

fn unique_tmp(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "sagax_close_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// Shared directory cache config with four segments, optional explicit load mode, and optional
/// warm-on-open recovery.
fn dir_config(dir: &Path, load_mode: Option<LoadMode>, warm_on_open: bool) -> CacheConfig {
    let seg = 64 * 1024;
    let mut b = CacheConfig::dir(dir)
        .max_bytes(4 * seg as u64)
        .max_memory(4 * 1024 * 1024)
        .segment_size(seg)
        .warm_on_open(warm_on_open);
    if let Some(m) = load_mode {
        b = b.load_mode(m);
    }
    b.build().unwrap()
}

/// Multi-predicate filter over `Collection(1)` (DFV\x01 rows) that compiles to a native
/// `MultiFilter` kernel under `CompilePolicy::FirstRun` + `force_jit_multi_filter(true)`.
fn native_filter_spec() -> PlanSpec {
    PlanSpec {
        param_types: vec![
            DataType::Int64,
            DataType::Float64,
            DataType::Bool,
            DataType::String,
        ],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(1), FieldId(2), FieldId(3), FieldId(4), FieldId(5)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: vec![
                    Expr::Binary {
                        op: BinaryOp::Ge,
                        left: Box::new(Expr::Column(1)),
                        right: Box::new(Expr::Param(0)),
                    },
                    Expr::Binary {
                        op: BinaryOp::Le,
                        left: Box::new(Expr::Column(2)),
                        right: Box::new(Expr::Param(1)),
                    },
                    Expr::Binary {
                        op: BinaryOp::Eq,
                        left: Box::new(Expr::Column(3)),
                        right: Box::new(Expr::Param(2)),
                    },
                    Expr::Binary {
                        op: BinaryOp::Eq,
                        left: Box::new(Expr::Column(4)),
                        right: Box::new(Expr::Param(3)),
                    },
                ],
            }),
            exprs: vec![Expr::Column(0), Expr::Column(4)],
        },
    }
}

fn native_params() -> [ParamValue<'static>; 4] {
    [
        ParamValue::Int64(20),
        ParamValue::Float64(100.0),
        ParamValue::Bool(true),
        ParamValue::String("US"),
    ]
}

fn reference_rows(
    fx: &common::TestFixture,
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
) -> Vec<Vec<ScalarValue>> {
    let host = fx.host();
    ReferenceEvaluator::new(&*fx.dialect, &host)
        .eval(spec, params, Some(&host.kept_rows))
        .unwrap()
}

fn engine_on(
    fx: &common::TestFixture,
    dir: &Path,
    load_mode: Option<LoadMode>,
    warm_on_open: bool,
    ledger: Option<Arc<dyn Ledger>>,
) -> Engine {
    engine_on_knobs(
        fx,
        dir,
        load_mode,
        warm_on_open,
        ledger,
        ExecutionKnobs::default(),
    )
}

fn engine_on_knobs(
    fx: &common::TestFixture,
    dir: &Path,
    load_mode: Option<LoadMode>,
    warm_on_open: bool,
    ledger: Option<Arc<dyn Ledger>>,
    knobs: ExecutionKnobs,
) -> Engine {
    let mut b = Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(dir_config(dir, load_mode, warm_on_open))
        .compile_policy(CompilePolicy::FirstRun)
        .force_jit_multi_filter(true)
        // `native_calls` counts generated row walks, not filters: compile the walk too.
        .measure_native(&[sagax::KernelClass::LayoutWalk])
        .knobs(knobs);
    if let Some(l) = ledger {
        b = b.ledger(l);
    }
    b.build().unwrap()
}

/// Drain a closed engine until `ledger` is down to `bytes`, for at most five seconds. A reader pinned
/// on another thread (the other tests of this process) can hold a release back for a moment.
fn drain_to(engine: &Engine, ledger: &CappedLedger, bytes: usize) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while ledger.used_bytes() != bytes && std::time::Instant::now() < deadline {
        engine.run_job();
        std::thread::yield_now();
    }
}

/// Seed `dir` using an earlier engine so compiled native code is persisted in `.sgax` segments on
/// disk before the engine under test opens `dir`.
fn seed_directory(
    fx: &common::TestFixture,
    dir: &Path,
    load_mode: Option<LoadMode>,
    bytes: &[u8],
    params: &[ParamValue<'_>],
    expected: &[Vec<ScalarValue>],
) {
    let seeder = engine_on(fx, dir, load_mode, false, None);
    let mut ws = seeder.workspace();
    let rows = common::drive_engine(&seeder, &mut ws, bytes, params, fx, 8);
    assert_eq!(rows, expected);
    while seeder.run_job() {}
    let prep = seeder.prepare(&mut ws, bytes).unwrap();
    if seeder.metrics().load_mode != LoadMode::InterpreterOnly {
        assert!(
            prep.has_native_code(),
            "seeder must persist native code for {:?}",
            seeder.metrics().load_mode
        );
    }
    drop(prep);
    seeder.close().unwrap();
}

#[test]
fn the_directory_lock_is_free_as_soon_as_close_returns() {
    let fx = common::TestFixture::build(8);
    let dir = unique_tmp("lock_free");
    let engine = engine_on(&fx, &dir, None, false, None);
    assert!(!engine.is_closed());

    assert!(matches!(
        Engine::builder()
            .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::clone(&fx.layouts))
            .cache(dir_config(&dir, None, false))
            .build(),
        Err(SagaxError::DirectoryLocked(_))
    ));

    engine.close().unwrap();
    assert!(engine.is_closed());

    // No sleep and no retry: the very next open, with the closed engine still alive, succeeds.
    let reopened = engine_on(&fx, &dir, None, false, None);
    assert!(!reopened.is_closed());

    reopened.close().unwrap();
    drop((engine, reopened));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_closed_engine_refuses_all_entry_points_and_returns_ledger_bytes() {
    let _epoch_gate = KOVAN_EPOCH_GATE.read().unwrap();
    let fx = common::TestFixture::build(24);
    let dir = unique_tmp("refuse_all");
    let ledger = Arc::new(CappedLedger::new(8 * 1024 * 1024));
    let baseline = ledger.used_bytes();
    assert_eq!(baseline, 0);

    let engine = engine_on(
        &fx,
        &dir,
        None,
        false,
        Some(Arc::clone(&ledger) as Arc<dyn Ledger>),
    );
    let spec = native_filter_spec();
    let bytes = common::encode_spec(&spec);
    let params = native_params();

    let mut ws = engine.workspace();
    let rows = common::drive_engine(&engine, &mut ws, &bytes, &params, &fx, 8);
    assert_eq!(rows, reference_rows(&fx, &spec, &params));
    while engine.run_job() {}

    // Export an artifact before close so we can verify `import_plan_artifact` after close.
    let artifacts = engine.export_hot_plans(1, true);
    assert!(
        !artifacts.is_empty(),
        "expected at least one exported hot plan"
    );
    let artifact = artifacts[0].clone();

    let kept = engine.prepare(&mut ws, &bytes).unwrap().keep();
    assert!(
        ledger.used_bytes() > baseline,
        "cached plan must reserve memory ledger bytes before close"
    );

    // Populate workspace plan_scratch so `prepare_workspace` exercises its own `ensure_open` path.
    ws.plan_builder(&spec.param_types)
        .unwrap()
        .finish_node(&spec.root)
        .unwrap();

    engine.close().unwrap();
    // Recycle/drop workspace scratch so only cache ledger accounting is measured.
    drop(ws);

    drain_to(&engine, &ledger, baseline);
    assert_eq!(
        ledger.used_bytes(),
        baseline,
        "memory ledger must return to its pre-plan value after close"
    );

    let mut ws = engine.workspace();
    ws.plan_builder(&spec.param_types)
        .unwrap()
        .finish_node(&spec.root)
        .unwrap();
    assert!(matches!(
        engine.prepare(&mut ws, &bytes),
        Err(SagaxError::CacheClosed)
    ));
    assert!(matches!(
        engine.prepare_workspace(&mut ws),
        Err(SagaxError::CacheClosed)
    ));
    // `run_job` may still return true here: it also releases memory a reader held back.
    let jobs_run = engine.job_status().jobs_run;
    engine.run_job();
    assert_eq!(
        engine.job_status().jobs_run,
        jobs_run,
        "a closed engine runs no job"
    );
    assert!(matches!(
        kept.start_in_workspace(&mut ws, &params),
        Err(SagaxError::CacheClosed)
    ));
    let entry = RowEntry {
        key: b"k",
        value: fx.dfv_user_blobs[0].as_slice(),
        doc_id: Some(b"d"),
        deleted: false,
        version: 1,
    };
    assert!(matches!(
        kept.eval_single_doc(&mut ws, &params, &entry),
        Err(SagaxError::CacheClosed)
    ));
    assert!(matches!(
        engine.import_plan_artifact(&artifact, ArtifactOrigin::TrustedSelf, true),
        Err(SagaxError::CacheClosed)
    ));

    drop((kept, engine));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_plan_kept_past_close_is_refused_rather_than_a_panic() {
    let fx = common::TestFixture::build(8);
    let dir = unique_tmp("kept_plan");
    let bytes = common::encode_spec(&native_filter_spec());
    let params = native_params();

    let kept = {
        let engine = engine_on(&fx, &dir, None, false, None);
        let mut ws = engine.workspace();
        let kept = engine.prepare(&mut ws, &bytes).unwrap().keep();
        engine.close().unwrap();
        kept
    };
    let reopened = engine_on(&fx, &dir, None, false, None);

    let mut ws = Workspace::new();
    assert!(matches!(
        kept.start_in_workspace(&mut ws, &params),
        Err(SagaxError::CacheClosed)
    ));
    let entry = RowEntry {
        key: &[],
        value: &[],
        doc_id: None,
        deleted: false,
        version: 0,
    };
    assert!(matches!(
        kept.eval_single_doc(&mut ws, &params, &entry),
        Err(SagaxError::CacheClosed)
    ));

    reopened.close().unwrap();
    drop((kept, reopened));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn close_is_idempotent_and_a_memory_cache_closes_too() {
    let fx = common::TestFixture::build(4);
    let dir = unique_tmp("idempotent");
    let engine = engine_on(&fx, &dir, None, false, None);
    engine.close().unwrap();
    engine.close().unwrap();
    assert!(engine.is_closed());
    drop(engine);

    let memory = Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    memory.close().unwrap();
    memory.close().unwrap();
    assert!(memory.is_closed());

    drop(memory);
    let _ = std::fs::remove_dir_all(&dir);
}

fn check_paused_run_across_close(tag: &str, load_mode: Option<LoadMode>) {
    let fx = common::TestFixture::build(32);
    let dir = unique_tmp(tag);
    let spec = native_filter_spec();
    let bytes = common::encode_spec(&spec);
    let params = native_params();
    let expected = reference_rows(&fx, &spec, &params);

    // Seed the directory so the engine under test loads its compiled native code from disk.
    seed_directory(&fx, &dir, load_mode, &bytes, &params, &expected);

    let engine_a = engine_on(&fx, &dir, load_mode, true, None);
    while engine_a.run_job() {}
    let mut ws_a = engine_a.workspace();
    let prep_a = engine_a.prepare(&mut ws_a, &bytes).unwrap();
    if engine_a.metrics().load_mode != LoadMode::InterpreterOnly {
        assert!(
            prep_a.has_native_code(),
            "engine A must load native code from the seeded directory"
        );
    }

    let mut run = prep_a.start_in_workspace(&mut ws_a, &params).unwrap();
    let mut sink = MemoryRowSink::default();
    let page_size = 4usize;

    // First resume asks for page 0.
    let req0 = match run.resume(None, 256, &mut sink).unwrap() {
        Step::NeedPage(req) => req,
        other => panic!("expected NeedPage(0), got {other:?}"),
    };
    assert_eq!(req0.cursor, 0);

    // Deliver page 0 and drive until the run pauses again at NeedPage(1).
    let page0_entries: Vec<RowEntry<'_>> = fx.dfv_user_blobs[0..page_size]
        .iter()
        .enumerate()
        .map(|(off, b)| RowEntry {
            key: b"k",
            value: b.as_slice(),
            doc_id: Some(b"d"),
            deleted: false,
            version: (off + 1) as u64,
        })
        .collect();
    let next_cursor = loop {
        match run
            .resume(
                Some(ResumeInput::Page(RowPage {
                    page_id: 1,
                    entries: &page0_entries,
                })),
                256,
                &mut sink,
            )
            .unwrap()
        {
            Step::Yield => {}
            Step::NeedPage(req) => break req.cursor,
            other => panic!("expected NeedPage after first page, got {other:?}"),
        }
    };
    assert_eq!(next_cursor, 1);

    // Close Engine A while `run` is paused mid-flight at `NeedPage(1)`.
    engine_a.close().unwrap();

    // Directory lock is released immediately even while `run` is still live.
    let engine_b = engine_on(&fx, &dir, load_mode, true, None);
    while engine_b.run_job() {}

    // Resume the paused run to completion: must return the exact right rows and never SIGSEGV.
    let mut cursor = next_cursor;
    loop {
        let start = (cursor as usize) * page_size;
        if start >= fx.dfv_user_blobs.len() {
            match run
                .resume(
                    Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    }),
                    256,
                    &mut sink,
                )
                .unwrap()
            {
                Step::Yield => {}
                Step::Done => break,
                other => panic!("expected Done on EOF, got {other:?}"),
            }
        } else {
            let end = (start + page_size).min(fx.dfv_user_blobs.len());
            let entries: Vec<RowEntry<'_>> = fx.dfv_user_blobs[start..end]
                .iter()
                .enumerate()
                .map(|(off, b)| RowEntry {
                    key: b"k",
                    value: b.as_slice(),
                    doc_id: Some(b"d"),
                    deleted: false,
                    version: (start + off + 1) as u64,
                })
                .collect();
            loop {
                match run
                    .resume(
                        Some(ResumeInput::Page(RowPage {
                            page_id: cursor + 1,
                            entries: &entries,
                        })),
                        256,
                        &mut sink,
                    )
                    .unwrap()
                {
                    Step::Yield => {}
                    Step::NeedPage(req) => {
                        cursor = req.cursor;
                        break;
                    }
                    Step::Done => {
                        cursor = fx.dfv_user_blobs.len() as u64;
                        break;
                    }
                    other => panic!("unexpected step: {other:?}"),
                }
            }
            if cursor as usize >= fx.dfv_user_blobs.len() {
                break;
            }
        }
    }
    assert_eq!(
        sink.rows, expected,
        "paused run across close must produce exact reference rows"
    );
    run.recycle_into(&mut ws_a);
    drop(prep_a);
    drop(engine_a);

    // Engine B also runs cleanly after Engine A drops.
    let mut ws_b = engine_b.workspace();
    let rows_b = common::drive_engine(&engine_b, &mut ws_b, &bytes, &params, &fx, 8);
    assert_eq!(rows_b, expected);
    engine_b.close().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn run_paused_at_need_page_across_close_finishes_with_exact_rows() {
    check_paused_run_across_close("paused_default", None);
    check_paused_run_across_close("paused_copied", Some(LoadMode::Copied));
}

fn check_close_reopen_drop_closed_engine(tag: &str, load_mode: Option<LoadMode>) {
    let fx = common::TestFixture::build(32);
    let dir = unique_tmp(tag);
    let spec = native_filter_spec();
    let bytes = common::encode_spec(&spec);
    let params = native_params();
    let expected = reference_rows(&fx, &spec, &params);

    // Seed disk segments so both A and B load compiled code from disk.
    seed_directory(&fx, &dir, load_mode, &bytes, &params, &expected);

    let engine_a = engine_on(&fx, &dir, load_mode, true, None);
    while engine_a.run_job() {}
    let mut ws_a = engine_a.workspace();
    let prep_a = engine_a.prepare(&mut ws_a, &bytes).unwrap();
    if engine_a.metrics().load_mode != LoadMode::InterpreterOnly {
        assert!(prep_a.has_native_code());
    }
    drop(prep_a);
    assert_eq!(
        common::drive_engine(&engine_a, &mut ws_a, &bytes, &params, &fx, 8),
        expected
    );

    // Close A, keep A alive, reopen same dir as B with native code loaded from disk.
    engine_a.close().unwrap();

    let engine_b = engine_on(&fx, &dir, load_mode, true, None);
    while engine_b.run_job() {}
    let mut ws_b = engine_b.workspace();
    let prep_b = engine_b.prepare(&mut ws_b, &bytes).unwrap();
    if engine_b.metrics().load_mode != LoadMode::InterpreterOnly {
        assert!(
            prep_b.has_native_code(),
            "engine B must load native code from disk"
        );
    }
    drop(prep_b);
    assert_eq!(
        common::drive_engine(&engine_b, &mut ws_b, &bytes, &params, &fx, 8),
        expected
    );

    // Now drop closed Engine A: must NEVER unmap Engine B's remapped code!
    drop(ws_a);
    drop(engine_a);

    let prep_b_after = engine_b.prepare(&mut ws_b, &bytes).unwrap();
    if engine_b.metrics().load_mode != LoadMode::InterpreterOnly {
        assert!(prep_b_after.has_native_code());
    }
    drop(prep_b_after);
    assert_eq!(
        common::drive_engine(&engine_b, &mut ws_b, &bytes, &params, &fx, 8),
        expected,
        "engine B must still execute native code cleanly after closed engine A drops"
    );

    engine_b.close().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn close_reopen_then_drop_closed_engine_keeps_new_engine_native_code_intact() {
    check_close_reopen_drop_closed_engine("drop_after_reopen_default", None);
    check_close_reopen_drop_closed_engine("drop_after_reopen_copied", Some(LoadMode::Copied));
}

#[test]
fn copied_code_unmaps_and_returns_ledger_bytes_after_close() {
    let _epoch_gate = KOVAN_EPOCH_GATE.read().unwrap();
    let fx = common::TestFixture::build(24);
    let dir = unique_tmp("copied_unmap");
    let spec = native_filter_spec();
    let bytes = common::encode_spec(&spec);
    let params = native_params();
    let expected = reference_rows(&fx, &spec, &params);

    let ledger = Arc::new(CappedLedger::new(8 * 1024 * 1024));
    let engine_a = engine_on(
        &fx,
        &dir,
        Some(LoadMode::Copied),
        false,
        Some(Arc::clone(&ledger) as Arc<dyn Ledger>),
    );
    assert_eq!(engine_a.metrics().load_mode, LoadMode::Copied);

    let mut ws = engine_a.workspace();
    assert_eq!(
        common::drive_engine(&engine_a, &mut ws, &bytes, &params, &fx, 8),
        expected
    );
    while engine_a.run_job() {}
    let prep = engine_a.prepare(&mut ws, &bytes).unwrap();
    assert!(prep.has_native_code(), "copied native code must be loaded");
    drop(prep);
    drop(ws);

    assert!(
        ledger.used_bytes() > 0,
        "copied code and plan record must charge the ledger"
    );

    // Close Engine A while keeping Engine A alive!
    engine_a.close().unwrap();

    // `MappingRelease::drop` unmaps `ExecutableMapping` before releasing its RAII ledger grant,
    // so `ledger.used_bytes() == 0` here proves both plan bytes and copied executable pages were
    // unmapped and refunded while the closed engine is still alive.
    drain_to(&engine_a, &ledger, 0);
    assert_eq!(
        ledger.used_bytes(),
        0,
        "copied code mapping and plan bytes must return to the ledger once closed"
    );

    // Engine B reopens cleanly and executes copied native code while closed Engine A still lives.
    let engine_b = engine_on(&fx, &dir, Some(LoadMode::Copied), true, None);
    while engine_b.run_job() {}
    let mut ws_b = engine_b.workspace();
    let prep_b = engine_b.prepare(&mut ws_b, &bytes).unwrap();
    assert!(prep_b.has_native_code());
    drop(prep_b);
    assert_eq!(
        common::drive_engine(&engine_b, &mut ws_b, &bytes, &params, &fx, 8),
        expected
    );

    drop(engine_a);
    assert_eq!(
        common::drive_engine(&engine_b, &mut ws_b, &bytes, &params, &fx, 8),
        expected
    );
    engine_b.close().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Fault-injecting `FileOps` that pauses the first `write_at` call until released, proving
/// `Engine::close` hands off to an in-flight background store job and returns without waiting,
/// after which the job's guard finishes the close on its own thread.
struct BlockingWriteFileOps {
    armed: AtomicBool,
    entered: Mutex<Option<mpsc::Sender<()>>>,
    release: Mutex<Option<mpsc::Receiver<()>>>,
    write_finished: Arc<AtomicBool>,
}

impl FileOps for BlockingWriteFileOps {
    fn create_preallocated(&self, path: &Path, size: u64) -> sagax::Result<()> {
        OsFileOps.create_preallocated(path, size)
    }

    fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> sagax::Result<()> {
        let was_armed = self.armed.swap(false, Ordering::AcqRel);
        if was_armed {
            if let Some(tx) = self.entered.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.release.lock().unwrap().take() {
                let _ = rx.recv();
            }
        }
        let res = OsFileOps.write_at(path, offset, data);
        if was_armed {
            self.write_finished.store(true, Ordering::Release);
        }
        res
    }

    fn sync_file(&self, path: &Path) -> sagax::Result<()> {
        OsFileOps.sync_file(path)
    }

    fn read_at(&self, path: &Path, offset: u64, len: usize) -> sagax::Result<Vec<u8>> {
        OsFileOps.read_at(path, offset, len)
    }

    fn file_len(&self, path: &Path) -> sagax::Result<u64> {
        OsFileOps.file_len(path)
    }

    fn remove_file(&self, path: &Path) -> sagax::Result<()> {
        OsFileOps.remove_file(path)
    }
}

#[test]
fn close_hands_off_in_flight_background_store_job_then_releases_lock() {
    let fx = common::TestFixture::build(24);
    let dir = unique_tmp("busy_store");
    let spec = native_filter_spec();
    let bytes = common::encode_spec(&spec);
    let params = native_params();
    let expected = reference_rows(&fx, &spec, &params);

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let write_finished = Arc::new(AtomicBool::new(false));
    let blocking_ops = Arc::new(BlockingWriteFileOps {
        armed: AtomicBool::new(true),
        entered: Mutex::new(Some(entered_tx)),
        release: Mutex::new(Some(release_rx)),
        write_finished: Arc::clone(&write_finished),
    });

    let engine = Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(dir_config(&dir, None, false))
        .file_ops(blocking_ops)
        .compile_policy(CompilePolicy::FirstRun)
        .force_jit_multi_filter(true)
        .build()
        .unwrap();

    if engine.metrics().load_mode == LoadMode::InterpreterOnly {
        engine.close().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }

    // Queue add + compile + disk persist jobs by running the plan once.
    let mut ws = engine.workspace();
    assert_eq!(
        common::drive_engine(&engine, &mut ws, &bytes, &params, &fx, 8),
        expected
    );

    // Drive background jobs on a worker thread until the store is held inside `write_at`.
    let bg_engine = engine.clone();
    let bg_handle = std::thread::spawn(move || while bg_engine.run_job() {});

    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("background job must enter SegmentStore::write_at");

    // Start `close()` on another thread while the background job holds the store. It must
    // hand off and return at once, not wait for the paused write.
    let (close_done_tx, close_done_rx) = mpsc::channel();
    let close_engine = engine.clone();
    let finished_at_close = Arc::clone(&write_finished);
    let close_handle = std::thread::spawn(move || {
        let res = close_engine.close();
        let saw_finished = finished_at_close.load(Ordering::Acquire);
        let _ = close_done_tx.send((res, saw_finished));
    });

    let (outcome, saw_finished) = close_done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("close() must return without waiting for the in-flight store job");
    assert_eq!(
        outcome.unwrap(),
        CloseOutcome::HandedOff,
        "close() must hand off to the store job holding the store"
    );
    assert!(!saw_finished, "the background write had not finished yet");
    assert!(
        !engine.is_closed(),
        "is_closed must stay false until the handed-off close finishes"
    );
    assert!(matches!(
        Engine::builder()
            .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::clone(&fx.layouts))
            .cache(dir_config(&dir, None, false))
            .build(),
        Err(SagaxError::DirectoryLocked(_))
    ));

    // Release the background store write; its guard finishes the close on its own thread.
    release_tx.send(()).unwrap();
    bg_handle.join().unwrap();
    close_handle.join().unwrap();
    assert!(engine.is_closed());

    let reopened = engine_on(&fx, &dir, None, true, None);
    while reopened.run_job() {}
    let mut ws_b = reopened.workspace();
    assert_eq!(
        common::drive_engine(&reopened, &mut ws_b, &bytes, &params, &fx, 8),
        expected
    );

    reopened.close().unwrap();
    drop((ws, engine, reopened));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Sink that pauses on the first emitted row (inside `QueryRun::resume` while the native-slot
/// kovan guard is actively held), proving concurrent `close()` + immediate directory reopen never
/// unmaps an active reader's code.
struct BlockingRowSink {
    entered: Option<mpsc::Sender<()>>,
    release: Option<mpsc::Receiver<()>>,
    rows: Vec<Vec<ScalarValue>>,
}

impl RowSink for BlockingRowSink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        if let Some(tx) = self.entered.take() {
            let _ = tx.send(());
        }
        if let Some(rx) = self.release.take() {
            let _ = rx.recv();
        }
        self.rows.push(row.to_vec());
        Ok(SinkStatus::Ok)
    }
}

#[test]
fn active_native_reader_inside_resume_survives_concurrent_close_and_reopen() {
    let _epoch_gate = KOVAN_EPOCH_GATE.write().unwrap();
    let fx = Arc::new(common::TestFixture::build(32));
    let dir = unique_tmp("active_resume");
    let spec = native_filter_spec();
    let bytes = common::encode_spec(&spec);
    let params = native_params();
    let expected = reference_rows(&fx, &spec, &params);
    assert!(!expected.is_empty());

    seed_directory(&fx, &dir, None, &bytes, &params, &expected);

    let ledger = Arc::new(CappedLedger::new(8 * 1024 * 1024));
    let engine_a = engine_on(
        &fx,
        &dir,
        None,
        true,
        Some(Arc::clone(&ledger) as Arc<dyn Ledger>),
    );
    while engine_a.run_job() {}
    let mut ws_check = engine_a.workspace();
    let kept_a = engine_a.prepare(&mut ws_check, &bytes).unwrap().keep();
    if engine_a.metrics().load_mode != LoadMode::InterpreterOnly {
        assert!(kept_a.has_native_code());
    }
    drop(ws_check);

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let fx_worker = Arc::clone(&fx);
    let reader_handle = std::thread::spawn(move || {
        let mut ws = Workspace::new();
        let params = native_params();
        let mut run = kept_a.start_in_workspace(&mut ws, &params).unwrap();
        let mut sink = BlockingRowSink {
            entered: Some(entered_tx),
            release: Some(release_rx),
            rows: Vec::new(),
        };
        let entries: Vec<RowEntry<'_>> = fx_worker
            .dfv_user_blobs
            .iter()
            .enumerate()
            .map(|(i, b)| RowEntry {
                key: b"k",
                value: b.as_slice(),
                doc_id: Some(b"d"),
                deleted: false,
                version: (i + 1) as u64,
            })
            .collect();
        let mut sent = false;
        loop {
            let input = sent.then_some(ResumeInput::Page(RowPage {
                page_id: 1,
                entries: &entries,
            }));
            match run.resume(input, 256, &mut sink).unwrap() {
                Step::NeedPage(req) if req.cursor == 0 => sent = true,
                Step::NeedPage(_) => {
                    while !matches!(
                        run.resume(
                            Some(ResumeInput::DecodedRows {
                                rows: Vec::new(),
                                eof: true,
                            }),
                            256,
                            &mut sink,
                        )
                        .unwrap(),
                        Step::Done
                    ) {}
                    break;
                }
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected step {other:?}"),
            }
        }
        run.recycle_into(&mut ws);
        sink.rows
    });

    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("worker must pause inside BlockingRowSink::emit_row");

    // Close Engine A while the worker actively holds the native-slot kovan guard, then immediately
    // reopen the same directory as Engine B and execute a query.
    engine_a.close().unwrap();
    let engine_b = engine_on(&fx, &dir, None, true, None);
    while engine_b.run_job() {}
    let mut ws_b = engine_b.workspace();
    assert_eq!(
        common::drive_engine(&engine_b, &mut ws_b, &bytes, &params, &fx, 8),
        expected
    );

    // Release the active reader on Engine A: must finish cleanly with exact rows (no SIGSEGV).
    release_tx.send(()).unwrap();
    assert_eq!(reader_handle.join().unwrap(), expected);

    // Late deferred releases drain cleanly via `run_job()` / `close()` / `drop()`.
    while engine_a.run_job() {}
    engine_a.close().unwrap();
    drain_to(&engine_a, &ledger, 0);
    drop(engine_a);
    assert_eq!(
        ledger.used_bytes(),
        0,
        "late releases after active reader exit must return all ledger bytes"
    );

    assert_eq!(
        common::drive_engine(&engine_b, &mut ws_b, &bytes, &params, &fx, 8),
        expected
    );
    engine_b.close().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}


/// A paused run across `close` with at least two chunks left after `close`: the run must keep
/// producing the reference rows after the close, with native code unavailable while closed and
/// native code running again on resume in the reopened engine's mode.
fn check_run_paused_with_two_chunks_left_after_close(tag: &str, load_mode: Option<LoadMode>) {
    let fx = common::TestFixture::build(32);
    let dir = unique_tmp(tag);
    let spec = native_filter_spec();
    let bytes = common::encode_spec(&spec);
    let params = native_params();
    let expected = reference_rows(&fx, &spec, &params);

    seed_directory(&fx, &dir, load_mode, &bytes, &params, &expected);

    let knobs = ExecutionKnobs {
        chunk_cap: 8,
        ..Default::default()
    };
    let engine_a = engine_on_knobs(&fx, &dir, load_mode, true, None, knobs);
    while engine_a.run_job() {}
    let mut ws_a = engine_a.workspace();
    let prep_a = engine_a.prepare(&mut ws_a, &bytes).unwrap();
    if engine_a.metrics().load_mode != LoadMode::InterpreterOnly {
        assert!(
            prep_a.has_native_code(),
            "engine A must load native code from the seeded directory"
        );
    }

    let mut run = prep_a.start_in_workspace(&mut ws_a, &params).unwrap();
    let mut sink = MemoryRowSink::default();
    let page_size = 12usize;
    let entries: Vec<RowEntry<'_>> = fx.dfv_user_blobs
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: b"k",
            value: b.as_slice(),
            doc_id: Some(b"d"),
            deleted: false,
            version: (i + 1) as u64,
        })
        .collect();

    // Ask for the first page, deliver it, and get the next cursor; then close while at least
    // 20 rows (two 8-row native chunks with chunk_cap 8) remain undelivered.
    let first = run.resume(None, 256, &mut sink).unwrap();
    match first {
        Step::NeedPage(req) if req.cursor == 0 => {}
        other => panic!("expected NeedPage(0), got {other:?}"),
    }
    let page0 = &entries[..page_size.min(entries.len())];
    let mut cursor = loop {
        match run
            .resume(
                Some(ResumeInput::Page(RowPage {
                    page_id: 1,
                    entries: page0,
                })),
                256,
                &mut sink,
            )
            .unwrap()
        {
            Step::Yield => {}
            Step::NeedPage(req) => break req.cursor,
            Step::Done => {
                panic!("test requires more than one page of rows to pause with chunks left")
            }
            other => panic!("unexpected first page step {other:?}"),
        }
    };

    let calls_before_close = run.stats().native_calls;
    if engine_a.metrics().load_mode != LoadMode::InterpreterOnly {
        assert!(
            calls_before_close > 0,
            "the first page before close must run native code (at least one chunk)"
        );
    }
    engine_a.close().unwrap();
    assert!(engine_a.is_closed());

    // Resume to completion across the close: must still equal the reference rows.
    loop {
        let start = (cursor as usize) * page_size;
        if start >= entries.len() {
            match run
                .resume(
                    Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    }),
                    256,
                    &mut sink,
                )
                .unwrap()
            {
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected EOF step {other:?}"),
            }
        } else {
            let end = (start + page_size).min(entries.len());
            loop {
                match run
                    .resume(
                        Some(ResumeInput::Page(RowPage {
                            page_id: cursor + 1,
                            entries: &entries[start..end],
                        })),
                        256,
                        &mut sink,
                    )
                    .unwrap()
                {
                    Step::Yield => {}
                    Step::NeedPage(req) => {
                        cursor = req.cursor;
                        break;
                    }
                    Step::Done => {
                        cursor = u64::MAX;
                        break;
                    }
                    other => panic!("unexpected step {other:?}"),
                }
            }
            if cursor == u64::MAX {
                break;
            }
        }
    }
    assert_eq!(
        sink.rows, expected,
        "a run paused with chunks left after close must still produce exact rows"
    );
    assert_eq!(
        run.stats().native_calls,
        calls_before_close,
        "no native call may run after close cleared the slot"
    );
    run.recycle_into(&mut ws_a);
    drop(prep_a);
    drop(engine_a);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn run_paused_with_two_chunks_left_after_close_finishes_interpreted_with_exact_rows() {
    check_run_paused_with_two_chunks_left_after_close("two_chunks_default", None);
    check_run_paused_with_two_chunks_left_after_close(
        "two_chunks_copied",
        Some(LoadMode::Copied),
    );
}


#[cfg(target_os = "linux")]
#[test]
fn run_paused_with_two_chunks_left_after_close_from_file() {
    check_run_paused_with_two_chunks_left_after_close(
        "two_chunks_from_file",
        Some(LoadMode::FromFile),
    );
}
