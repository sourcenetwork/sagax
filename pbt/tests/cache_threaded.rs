// Threaded cache property test: random interleavings of prepare, run, job, close, reopen and
// drop across four or more threads. Assertions: rows equal the reference, the ledger returns to
// zero, mappings and descriptors return to their baseline, and native code ran at least once.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;

use ephyra::{Config, Source};
use sagax::{
    CacheConfig, CappedLedger, CompilePolicy, Engine, Ledger, MemoryRowSink, ResumeInput, RowEntry,
    RowPage, ScalarValue, StandardDialect, Step, Workspace, encode_plan,
};
use sagax_pbt::{
    SampleHost, borrow_params, check_source, gen_filter_plan, gen_rows, sample_catalog,
};

struct PlanCase {
    bytes: Vec<u8>,
    params: Vec<ScalarValue>,
    expected: Vec<Vec<ScalarValue>>,
}

fn open_engine(
    cat: &Arc<sagax::MemoryCatalog>,
    dia: &Arc<StandardDialect>,
    layouts: &Arc<sagax::LayoutRegistry>,
    cfg: &CacheConfig,
    ledger: &Arc<CappedLedger>,
) -> sagax::Result<Engine> {
    Engine::builder()
        .catalog(Arc::clone(cat) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(dia) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(layouts))
        .ledger(Arc::clone(ledger) as Arc<dyn Ledger>)
        .cache(cfg.clone())
        .compile_policy(CompilePolicy::FirstRun)
        .force_jit_multi_filter(true)
        // `native_calls` counts generated row walks, not filters: compile the walk too.
        .measure_native(&[sagax::KernelClass::LayoutWalk])
        .build()
}

/// As [`open_engine`], or `None` while another thread's close still holds the directory. A lock
/// that is never released fails the opens at the end of the property.
fn try_open_engine(
    cat: &Arc<sagax::MemoryCatalog>,
    dia: &Arc<StandardDialect>,
    layouts: &Arc<sagax::LayoutRegistry>,
    cfg: &CacheConfig,
    ledger: &Arc<CappedLedger>,
) -> Result<Option<Engine>, String> {
    match open_engine(cat, dia, layouts, cfg, ledger) {
        Ok(engine) => Ok(Some(engine)),
        Err(sagax::SagaxError::DirectoryLocked(_)) => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

fn drive_query_run(
    run: sagax::QueryRun<'_>,
    host: &SampleHost,
    page_size: usize,
) -> Result<Vec<Vec<ScalarValue>>, String> {
    drive_query_run_counted(run, host, page_size).map(|(rows, _)| rows)
}

fn drive_query_run_counted(
    mut run: sagax::QueryRun<'_>,
    host: &SampleHost,
    page_size: usize,
) -> Result<(Vec<Vec<ScalarValue>>, u64), String> {
    let ps = page_size.max(1);
    let entries: Vec<RowEntry<'_>> = host
        .encoded
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: i as u64,
        })
        .collect();
    let mut sink = MemoryRowSink::default();
    let mut current: Option<RowPage<'_>> = None;
    let mut eof_answer: Option<ResumeInput<'_>> = None;
    loop {
        let input = eof_answer.take().or_else(|| current.map(ResumeInput::Page));
        match run
            .resume(input, 64, &mut sink)
            .map_err(|e| e.to_string())?
        {
            Step::NeedPage(req) => {
                let start = (req.cursor as usize) * ps;
                if start >= entries.len() {
                    current = None;
                    eof_answer = Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                } else {
                    let end = (start + ps).min(entries.len());
                    current = Some(RowPage {
                        page_id: req.cursor + 1,
                        entries: &entries[start..end],
                    });
                }
            }
            Step::Yield => {}
            Step::Done => return Ok((sink.rows, run.stats().native_calls)),
            other => return Err(format!("unexpected step {other:?}")),
        }
    }
}

#[cfg(target_os = "linux")]
fn mapping_count() -> usize {
    std::fs::read_to_string("/proc/self/maps")
        .map(|s| s.lines().count())
        .unwrap_or(0)
}

#[cfg(target_os = "macos")]
fn mapping_count() -> usize {
    unsafe extern "C" {
        fn mach_task_self() -> u32;
        fn mach_vm_region(
            target_task: u32,
            address: *mut u64,
            size: *mut u64,
            flavor: i32,
            info: *mut u8,
            info_count: *mut u32,
            object_name: *mut u32,
        ) -> i32;
    }
    const VM_REGION_BASIC_INFO_64: i32 = 9;
    let task = unsafe { mach_task_self() };
    let mut address: u64 = 0;
    let mut count = 0usize;
    let mut info = [0u8; 256];
    loop {
        let mut size: u64 = 0;
        let mut info_count: u32 = 9;
        let mut object_name: u32 = 0;
        let rc = unsafe {
            mach_vm_region(
                task,
                &mut address,
                &mut size,
                VM_REGION_BASIC_INFO_64,
                info.as_mut_ptr(),
                &mut info_count,
                &mut object_name,
            )
        };
        if rc != 0 {
            break;
        }
        count += 1;
        address = address.saturating_add(size);
        if count > 200_000 {
            break;
        }
    }
    count
}

#[cfg(all(unix, not(target_os = "macos"), not(target_os = "linux")))]
fn mapping_count() -> usize {
    0
}

#[cfg(unix)]
fn descriptor_count() -> usize {
    std::fs::read_dir("/dev/fd").map(|d| d.count()).unwrap_or(0)
}

#[cfg(not(unix))]
fn descriptor_count() -> usize {
    0
}

/// Set by any case that ran native code: a random plan may have none, the whole property may not.
static NATIVE_RAN: AtomicBool = AtomicBool::new(false);

#[test]
fn prop_cache_threaded_interleavings_match_reference() {
    check_source(&Config::default().tests(32), |g: &mut Source| {
        let dir = std::env::temp_dir().join(format!(
            "sagax_pbt_threaded_{}_{}",
            std::process::id(),
            g.int(0u64..=1_000_000)
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let seg_size = 64 * 1024;
        let max_bytes = (4 * seg_size) as u64;
        let cfg = CacheConfig::dir(&dir)
            .segment_size(seg_size)
            .max_bytes(max_bytes)
            .max_memory(2 * 1024 * 1024)
            .warm_on_open(true)
            .build()
            .map_err(|e| e.to_string())?;

        let cat = Arc::new(sample_catalog(1));
        let dia = Arc::new(StandardDialect::new());
        let rows = gen_rows(g, 24);
        let host = Arc::new(SampleHost::new(rows));
        let layouts = host.registry();

        let num_plans = g.int(2usize..=3);
        let mut cases = Vec::with_capacity(num_plans);
        for _ in 0..num_plans {
            let (spec, params): (sagax::PlanSpec, Vec<ScalarValue>) = gen_filter_plan(g);
            let mut bytes = Vec::new();
            encode_plan(&spec, &mut bytes).map_err(|e| e.to_string())?;
            let borrowed = borrow_params(&params);
            let expected = sagax::ReferenceEvaluator::new(&*dia, &*host)
                .eval(&spec, &borrowed, None)
                .map_err(|e| e.to_string())?;
            cases.push(PlanCase {
                bytes,
                params,
                expected,
            });
        }
        let cases = Arc::new(cases);

        let ledger = Arc::new(CappedLedger::new(32 * 1024 * 1024));
        let engine = Arc::new(Mutex::new(Some(
            open_engine(&cat, &dia, &layouts, &cfg, &ledger).map_err(|e| e.to_string())?,
        )));
        let workers = g.int(4usize..=6);
        let steps = g.int(30usize..=60);
        let barrier = Arc::new(Barrier::new(workers + 1));
        let completed = Arc::new(AtomicU64::new(0));
        let failure: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        // Warm up once on the main thread so at least one plan compiles and native runs.
        {
            let guard = engine.lock().unwrap();
            let eng = guard.as_ref().ok_or("engine closed")?;
            let mut ws = eng.workspace();
            let c = &cases[0];
            let prep = eng.prepare(&mut ws, &c.bytes).map_err(|e| e.to_string())?;
            let params = borrow_params(&c.params);
            let run = prep
                .start_in_workspace(&mut ws, &params)
                .map_err(|e| e.to_string())?;
            let got = drive_query_run(run, &*host, 4)?;
            if got != c.expected {
                return Err("warmup result mismatch".into());
            }
            let _ = eng.run_job();
        }

        let baseline_maps = mapping_count();
        let baseline_fds = descriptor_count();

        let mut handles = Vec::new();
        for t in 0..workers {
            let engine = Arc::clone(&engine);
            let cases = Arc::clone(&cases);
            let host = Arc::clone(&host);
            let cat = Arc::clone(&cat);
            let dia = Arc::clone(&dia);
            let layouts = Arc::clone(&layouts);
            let cfg = cfg.clone();
            let ledger = Arc::clone(&ledger);
            let completed = Arc::clone(&completed);
            let failure = Arc::clone(&failure);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                let mut ws = Workspace::new();
                let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ ((t as u64 + 1) * 0x1000_0001);
                for _ in 0..steps {
                    if failure.lock().unwrap().is_some() {
                        break;
                    }
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let op = seed % 6;
                    let res: Result<(), String> = (|| {
                        match op {
                            0 | 1 => {
                                // Clone the open engine out of the lock and run concurrently.
                                let eng = engine.lock().unwrap().clone();
                                let Some(eng) = eng else {
                                    return Ok(());
                                };
                                let c = &cases[(seed >> 8) as usize % cases.len()];
                                let Ok(prep) = eng.prepare(&mut ws, &c.bytes) else {
                                    return Ok(());
                                };
                                let params = borrow_params(&c.params);
                                let run = match prep.start_in_workspace(&mut ws, &params) {
                                    Ok(r) => r,
                                    Err(sagax::SagaxError::CacheClosed) => return Ok(()),
                                    Err(e) => return Err(e.to_string()),
                                };
                                let (got, calls) = drive_query_run_counted(run, &*host, 4)?;
                                if got != c.expected {
                                    return Err("threaded result mismatch".into());
                                }
                                if calls > 0 {
                                    NATIVE_RAN.store(true, Ordering::Release);
                                }
                                let _ = eng.run_job();
                            }
                            2 => {
                                let eng = engine.lock().unwrap().clone();
                                if let Some(eng) = eng {
                                    for _ in 0..4 {
                                        if !eng.run_job() {
                                            break;
                                        }
                                    }
                                }
                            }
                            3 => {
                                // Close the current engine and wait for a handed-off close by
                                // draining jobs on this thread until `is_closed` is true.
                                let eng = engine.lock().unwrap().take();
                                if let Some(eng) = eng {
                                    eng.close().map_err(|e| e.to_string())?;
                                    while !eng.is_closed() {
                                        let _ = eng.run_job();
                                    }
                                }
                            }
                            4 => {
                                // Reopen the directory if it is closed.
                                let mut guard = engine.lock().unwrap();
                                if guard.is_none() {
                                    *guard = try_open_engine(&cat, &dia, &layouts, &cfg, &ledger)?;
                                    if let Some(eng) = guard.as_ref() {
                                        for _ in 0..8 {
                                            if !eng.run_job() {
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {
                                // Drop a closed engine and reopen on a fresh one.
                                let eng = engine.lock().unwrap().take();
                                if let Some(eng) = eng {
                                    eng.close().map_err(|e| e.to_string())?;
                                    while !eng.is_closed() {
                                        let _ = eng.run_job();
                                    }
                                    drop(eng);
                                }
                                let mut guard = engine.lock().unwrap();
                                if guard.is_none() {
                                    *guard = try_open_engine(&cat, &dia, &layouts, &cfg, &ledger)?;
                                }
                            }
                        }
                        Ok(())
                    })();
                    if let Err(e) = res {
                        let mut f = failure.lock().unwrap();
                        if f.is_none() {
                            *f = Some(e);
                        }
                        break;
                    }
                    completed.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }
        barrier.wait();
        for h in handles {
            if h.join().is_err() {
                return Err("worker thread panicked".into());
            }
        }
        if let Some(e) = failure.lock().unwrap().take() {
            return Err(e);
        }
        if completed.load(Ordering::Relaxed) == 0 {
            return Err("no operations completed".into());
        }

        // Restore an open, idle engine long enough to force compile + native code and touch the
        // engine once more, then close and drop it.
        {
            let mut guard = engine.lock().unwrap();
            if guard.is_none() {
                *guard = Some(
                    open_engine(&cat, &dia, &layouts, &cfg, &ledger).map_err(|e| e.to_string())?,
                );
            }
            if let Some(eng) = guard.as_ref() {
                let mut ws = eng.workspace();
                let c = &cases[0];
                let prep = eng.prepare(&mut ws, &c.bytes).map_err(|e| e.to_string())?;
                let params = borrow_params(&c.params);
                for _ in 0..16 {
                    let run = prep
                        .start_in_workspace(&mut ws, &params)
                        .map_err(|e| e.to_string())?;
                    let (got, calls) = drive_query_run_counted(run, &*host, 4)?;
                    if got != c.expected {
                        return Err("final run mismatch".into());
                    }
                    if calls > 0 {
                        NATIVE_RAN.store(true, Ordering::Release);
                    }
                    let _ = eng.run_job();
                }
                while eng.run_job() {}
                if prep.has_native_code() {
                    let run = prep
                        .start_in_workspace(&mut ws, &params)
                        .map_err(|e| e.to_string())?;
                    let (got, calls) = drive_query_run_counted(run, &*host, 4)?;
                    if got != c.expected {
                        return Err("final native run mismatch".into());
                    }
                    if calls > 0 {
                        NATIVE_RAN.store(true, Ordering::Release);
                    }
                }
                eng.close().map_err(|e| e.to_string())?;
                while eng.run_job() {}
                if !eng.is_closed() {
                    return Err("engine must be closed after close".into());
                }
            }
            *guard = None;
        }
        drop(engine);
        if ledger.used_bytes() != 0 {
            return Err(format!(
                "ledger leaked {} bytes after all engines dropped",
                ledger.used_bytes()
            ));
        }
        // Final state: an engine opens and closes cleanly, and mappings/fds return to baseline
        // (within a small margin for unrelated runtime allocations).
        {
            let eng =
                open_engine(&cat, &dia, &layouts, &cfg, &ledger).map_err(|e| e.to_string())?;
            eng.close().map_err(|e| e.to_string())?;
            assert!(eng.is_closed());
        }
        let final_maps = mapping_count();
        let final_fds = descriptor_count();
        if baseline_maps > 0 && final_maps > baseline_maps + 64 {
            return Err(format!(
                "mappings grew: baseline {baseline_maps}, final {final_maps}"
            ));
        }
        if baseline_fds > 0 && final_fds > baseline_fds + 16 {
            return Err(format!(
                "descriptors grew: baseline {baseline_fds}, final {final_fds}"
            ));
        }
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    })
    .assert_passed();
    assert!(
        NATIVE_RAN.load(Ordering::Acquire),
        "no case ran native code"
    );
}
