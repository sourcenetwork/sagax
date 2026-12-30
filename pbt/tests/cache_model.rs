// Expected behaviour: master plan 2.6 & 6.1 (random sequence of add, find, close, reopen,
// drop-closed, and paused runs across close keeps disk bytes <= max_bytes, memory bytes <=
// max_memory, every answer matching the reference evaluator, and zero crashes).

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    BinaryOp, CacheConfig, CappedLedger, CollectionId, CompilePolicy, DataType, Engine, Expr,
    FieldId, KeptPlan, Ledger, MemoryRowSink, ParamValue, PlanNode, PlanSpec, QueryRun,
    ReferenceEvaluator, ResumeInput, RowEntry, RowPage, SagaxError, ScalarValue, StandardDialect,
    Step, Workspace, encode_plan,
};
use sagax_pbt::{
    SampleHost, borrow_params, check_source, gen_filter_plan, gen_rows, sample_catalog,
};

#[test]
fn prop_cache_model_bounds_and_reopen() {
    check_source(&Config::default().tests(15), |g: &mut Source| {
        let dir = std::env::temp_dir().join(format!(
            "sagax_pbt_model_{}_{}",
            std::process::id(),
            g.int(0u64..=1_000_000)
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let seg_size = 32 * 1024;
        let max_bytes = (4 * seg_size) as u64;
        let max_mem = 4096u64;

        let cfg = CacheConfig::dir(&dir)
            .segment_size(seg_size)
            .max_bytes(max_bytes)
            .max_memory(max_mem)
            .build()
            .map_err(|e| e.to_string())?;

        let cat = Arc::new(sample_catalog(1));
        let dia = Arc::new(StandardDialect::new());

        {
            let engine = Engine::builder()
                .catalog(Arc::clone(&cat) as Arc<dyn sagax::Catalog>)
                .dialect(Arc::clone(&dia) as Arc<dyn sagax::Dialect>)
                .cache(cfg.clone())
                .compile_policy(CompilePolicy::FirstRun)
                .build()
                .map_err(|e| e.to_string())?;
            let mut ws = engine.workspace();

            for _ in 0..12 {
                let col = g.pick(&[1u16, 2u16]);
                let ops = [BinaryOp::Eq, BinaryOp::Gt, BinaryOp::Lt];
                let op = *g.pick(&ops);
                let node = PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1), FieldId(2)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: vec![Expr::Binary {
                        op,
                        left: Box::new(Expr::Column(*col)),
                        right: Box::new(Expr::Param(0)),
                    }],
                };
                let pty = if *col == 1 {
                    DataType::Int64
                } else {
                    DataType::Float64
                };
                ws.plan_builder(&[pty])
                    .map_err(|e| e.to_string())?
                    .finish_node(&node)
                    .map_err(|e| e.to_string())?;
                let pb = ws.plan_bytes().to_vec();
                let _ = engine.prepare(&mut ws, &pb).map_err(|e| e.to_string())?;
                while engine.run_job() {}

                let m = engine.metrics();
                if m.cache.memory_bytes > max_mem {
                    return Err(format!(
                        "memory_bytes {} exceeded max_memory {}",
                        m.cache.memory_bytes, max_mem
                    ));
                }
                if m.cache.disk_bytes > max_bytes {
                    return Err(format!(
                        "disk_bytes {} exceeded max_bytes {}",
                        m.cache.disk_bytes, max_bytes
                    ));
                }
            }
        }

        // Reopen and drain recovery jobs cleanly.
        let reopened = Engine::builder()
            .catalog(cat)
            .dialect(dia)
            .cache(cfg)
            .build()
            .map_err(|e| e.to_string())?;
        while reopened.run_job() {}
        if reopened.metrics().cache.disk_bytes > max_bytes {
            return Err("reopened disk_bytes exceeded max_bytes".to_owned());
        }
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    })
    .assert_passed();
}

struct PlanCase {
    bytes: Vec<u8>,
    params: Vec<ScalarValue>,
    expected: Vec<Vec<ScalarValue>>,
}

fn drive_query_run(
    mut run: QueryRun<'_>,
    host: &SampleHost,
    page_size: usize,
) -> std::result::Result<Vec<Vec<ScalarValue>>, String> {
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
            Step::Done => return Ok(sink.rows),
            other => return Err(format!("unexpected step {other:?}")),
        }
    }
}

fn open_dir_engine(
    cat: &Arc<sagax::MemoryCatalog>,
    dia: &Arc<StandardDialect>,
    layouts: &Arc<sagax::LayoutRegistry>,
    cfg: &CacheConfig,
    ledger: &Arc<CappedLedger>,
) -> std::result::Result<Engine, String> {
    Engine::builder()
        .catalog(Arc::clone(cat) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(dia) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(layouts))
        .ledger(Arc::clone(ledger) as Arc<dyn Ledger>)
        .cache(cfg.clone())
        .compile_policy(CompilePolicy::FirstRun)
        .force_jit_multi_filter(true)
        .build()
        .map_err(|e| e.to_string())
}

#[test]
fn prop_cache_close_reopen_and_in_flight_interleavings() {
    check_source(&Config::default().tests(20), |g: &mut Source| {
        let dir = std::env::temp_dir().join(format!(
            "sagax_pbt_close_{}_{}",
            std::process::id(),
            g.int(0u64..=1_000_000)
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let seg_size = 64 * 1024;
        let max_bytes = (4 * seg_size) as u64;
        let max_mem = 2 * 1024 * 1024u64;
        let cfg = CacheConfig::dir(&dir)
            .segment_size(seg_size)
            .max_bytes(max_bytes)
            .max_memory(max_mem)
            .warm_on_open(true)
            .build()
            .map_err(|e| e.to_string())?;

        let cat = Arc::new(sample_catalog(1));
        let dia = Arc::new(StandardDialect::new());
        let rows = gen_rows(g, 24);
        let host = SampleHost::new(rows);
        let layouts = host.registry();

        let num_plans = g.int(2usize..=4);
        let mut cases = Vec::with_capacity(num_plans);
        for _ in 0..num_plans {
            let (spec, params): (PlanSpec, Vec<ScalarValue>) = gen_filter_plan(g);
            let mut bytes = Vec::new();
            encode_plan(&spec, &mut bytes).map_err(|e| e.to_string())?;
            let borrowed = borrow_params(&params);
            let expected = ReferenceEvaluator::new(&*dia, &host)
                .eval(&spec, &borrowed, None)
                .map_err(|e| e.to_string())?;
            cases.push(PlanCase {
                bytes,
                params,
                expected,
            });
        }

        let ledger = Arc::new(CappedLedger::new(32 * 1024 * 1024));
        let mut active: Option<Engine> =
            Some(open_dir_engine(&cat, &dia, &layouts, &cfg, &ledger)?);
        let mut closed_engines: Vec<Engine> = Vec::new();
        // (kept plan, case index, belongs_to_closed_engine)
        let mut kept_plans: Vec<(KeptPlan, usize, bool)> = Vec::new();
        let mut ws = Workspace::new();

        let steps = g.int(12usize..=24);
        for _ in 0..steps {
            let op = g.index(7);
            match op {
                // 0: Prepare, run, optionally keep a handle.
                0 => {
                    let Some(eng) = active.as_ref() else {
                        continue;
                    };
                    let ci = g.index(cases.len());
                    let c = &cases[ci];
                    let prep = eng.prepare(&mut ws, &c.bytes).map_err(|e| e.to_string())?;
                    let params = borrow_params(&c.params);
                    let run = prep
                        .start_in_workspace(&mut ws, &params)
                        .map_err(|e| e.to_string())?;
                    let got = drive_query_run(run, &host, 4)?;
                    if got != c.expected {
                        return Err(format!("result mismatch on plan {ci}"));
                    }
                    if g.bool() && kept_plans.len() < 8 {
                        kept_plans.push((prep.keep(), ci, false));
                    }
                }
                // 1: Drain some or all background jobs on active engine.
                1 => {
                    let Some(eng) = active.as_ref() else {
                        continue;
                    };
                    let n = g.int(1usize..=8);
                    for _ in 0..n {
                        if !eng.run_job() {
                            break;
                        }
                    }
                    let m = eng.metrics();
                    if m.cache.memory_bytes > max_mem {
                        return Err(format!(
                            "memory_bytes {} exceeded max_memory {}",
                            m.cache.memory_bytes, max_mem
                        ));
                    }
                    if m.cache.disk_bytes > max_bytes {
                        return Err(format!(
                            "disk_bytes {} exceeded max_bytes {}",
                            m.cache.disk_bytes, max_bytes
                        ));
                    }
                }
                // 2: Close active engine WITHOUT dropping it (separate from Drop).
                2 => {
                    if let Some(eng) = active.take() {
                        let _ = eng.close().map_err(|e| e.to_string())?;
                        // A handed-off close runs on a job thread; this single-threaded model
                        // has no job running, so `close` finishes on this thread.
                        if !eng.is_closed() {
                            return Err("is_closed must be true after close".to_owned());
                        }
                        if eng.run_job() {
                            return Err("closed engine must run no job".to_owned());
                        }
                        let c = &cases[0];
                        if !matches!(eng.prepare(&mut ws, &c.bytes), Err(SagaxError::CacheClosed)) {
                            return Err("prepare on closed engine must return CacheClosed".into());
                        }
                        for item in &mut kept_plans {
                            item.2 = true;
                        }
                        closed_engines.push(eng);
                    }
                }
                // 3: Reopen same directory while closed engine handles are still alive.
                3 => {
                    if active.is_none() {
                        let eng = open_dir_engine(&cat, &dia, &layouts, &cfg, &ledger)?;
                        if g.bool() {
                            while eng.run_job() {}
                        }
                        active = Some(eng);
                    }
                }
                // 4: Drop an older closed engine while active engine is open and running.
                4 => {
                    if !closed_engines.is_empty() {
                        let idx = g.index(closed_engines.len());
                        let old = closed_engines.swap_remove(idx);
                        drop(old);
                        if let Some(eng) = active.as_ref() {
                            let ci = g.index(cases.len());
                            let c = &cases[ci];
                            let prep = eng.prepare(&mut ws, &c.bytes).map_err(|e| e.to_string())?;
                            let params = borrow_params(&c.params);
                            let run = prep
                                .start_in_workspace(&mut ws, &params)
                                .map_err(|e| e.to_string())?;
                            let got = drive_query_run(run, &host, 5)?;
                            if got != c.expected {
                                return Err("result mismatch after dropping closed engine".into());
                            }
                        }
                    }
                }
                // 5: Pause a live run at NeedPage, close its engine (kept alive), optionally
                // reopen dir as a new active engine, then resume the paused run to Done.
                5 => {
                    let Some(eng) = active.take() else {
                        continue;
                    };
                    let ci = g.index(cases.len());
                    let c = &cases[ci];
                    // Warm native code before pausing when possible.
                    let prep = eng.prepare(&mut ws, &c.bytes).map_err(|e| e.to_string())?;
                    let params: Vec<ParamValue<'_>> = borrow_params(&c.params);
                    let _ = drive_query_run(
                        prep.start_in_workspace(&mut ws, &params)
                            .map_err(|e| e.to_string())?,
                        &host,
                        4,
                    )?;
                    while eng.run_job() {}

                    let prep = eng.prepare(&mut ws, &c.bytes).map_err(|e| e.to_string())?;
                    let mut run = prep
                        .start_in_workspace(&mut ws, &params)
                        .map_err(|e| e.to_string())?;
                    let mut sink = MemoryRowSink::default();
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
                    let page_size = 3usize;
                    let first_step = run.resume(None, 64, &mut sink).map_err(|e| e.to_string())?;
                    let mut next_cursor = match first_step {
                        Step::NeedPage(req) => req.cursor,
                        Step::Done => {
                            if sink.rows != c.expected {
                                return Err("early Done mismatch".into());
                            }
                            drop(run);
                            drop(prep);
                            active = Some(eng);
                            continue;
                        }
                        other => return Err(format!("unexpected first step {other:?}")),
                    };

                    // Deliver page 0 if data exists so native code runs before `close()`.
                    if !entries.is_empty() {
                        let end = page_size.min(entries.len());
                        loop {
                            match run
                                .resume(
                                    Some(ResumeInput::Page(RowPage {
                                        page_id: 1,
                                        entries: &entries[0..end],
                                    })),
                                    64,
                                    &mut sink,
                                )
                                .map_err(|e| e.to_string())?
                            {
                                Step::Yield => {}
                                Step::NeedPage(req) => {
                                    next_cursor = req.cursor;
                                    break;
                                }
                                Step::Done => {
                                    next_cursor = u64::MAX;
                                    break;
                                }
                                other => return Err(format!("unexpected mid step {other:?}")),
                            }
                        }
                    }

                    // Close `eng` while `run` is paused!
                    let _ = eng.close().map_err(|e| e.to_string())?;
                    for item in &mut kept_plans {
                        item.2 = true;
                    }

                    // Optionally reopen directory immediately while `run` is still paused.
                    let reopened = if g.bool() {
                        let b = open_dir_engine(&cat, &dia, &layouts, &cfg, &ledger)?;
                        while b.run_job() {}
                        Some(b)
                    } else {
                        None
                    };

                    // Finish paused `run` to Done.
                    if next_cursor != u64::MAX {
                        let mut cursor = next_cursor;
                        loop {
                            let start = (cursor as usize) * page_size;
                            if start >= entries.len() {
                                match run
                                    .resume(
                                        Some(ResumeInput::DecodedRows {
                                            rows: Vec::new(),
                                            eof: true,
                                        }),
                                        64,
                                        &mut sink,
                                    )
                                    .map_err(|e| e.to_string())?
                                {
                                    Step::Yield => {}
                                    Step::Done => break,
                                    other => return Err(format!("unexpected eof step {other:?}")),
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
                                            64,
                                            &mut sink,
                                        )
                                        .map_err(|e| e.to_string())?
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
                                        other => {
                                            return Err(format!(
                                                "unexpected resume step {other:?}"
                                            ));
                                        }
                                    }
                                }
                                if cursor == u64::MAX {
                                    break;
                                }
                            }
                        }
                    }

                    if sink.rows != c.expected {
                        return Err("paused run across close produced wrong rows".into());
                    }
                    drop(run);
                    drop(prep);
                    closed_engines.push(eng);
                    active = reopened;
                }
                // 6: Exercise a kept plan (from either an open or a closed engine).
                _ => {
                    if kept_plans.is_empty() {
                        continue;
                    }
                    let idx = g.index(kept_plans.len());
                    let (kept, ci, is_closed) = &kept_plans[idx];
                    let c = &cases[*ci];
                    let params = borrow_params(&c.params);
                    if *is_closed {
                        if !matches!(
                            kept.start_in_workspace(&mut ws, &params),
                            Err(SagaxError::CacheClosed)
                        ) {
                            return Err(
                                "kept plan from closed engine must return CacheClosed".into()
                            );
                        }
                        if let Some(blob) = host.encoded.first() {
                            let entry = RowEntry {
                                key: &[],
                                value: blob,
                                doc_id: None,
                                deleted: false,
                                version: 0,
                            };
                            if !matches!(
                                kept.eval_single_doc(&mut ws, &params, &entry),
                                Err(SagaxError::CacheClosed)
                            ) {
                                return Err(
                                    "eval_single_doc on closed kept plan must return CacheClosed"
                                        .into(),
                                );
                            }
                        }
                    } else {
                        let run = kept
                            .start_in_workspace(&mut ws, &params)
                            .map_err(|e| e.to_string())?;
                        let got = drive_query_run(run, &host, 4)?;
                        if got != c.expected {
                            return Err("kept plan produced wrong rows".into());
                        }
                    }
                }
            }
        }

        drop(ws);
        drop(kept_plans);
        drop(active);
        drop(closed_engines);
        if ledger.used_bytes() != 0 {
            return Err(format!(
                "ledger leaked {} bytes after all engines and handles dropped",
                ledger.used_bytes()
            ));
        }
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    })
    .assert_passed();
}
