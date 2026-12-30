//! Integration tests for `AccessGate` disk cache persistence / cross-identity sharing
//! (Category 5) and native JIT tier with shadow checking across `Page`, `MaskedPage`, and
//! `Batch` inputs (Category 6).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use sagax::{
    AccessGateMode, BinaryOp, CacheConfig, Catalog, CollectionId, CollectionSchema, ColumnBatch,
    ColumnBufferRef, CompilePolicy, DataType, Engine, Expr, FieldEncoding, FieldId, FieldSchema,
    KernelClass, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec,
    LoadMode, MemoryCatalog, MemoryRowSink, ParamValue, PlanNode, PlanSpec, ResumeInput, RowEntry,
    RowPage, ScalarValue, ShadowConfig, StandardDialect, Step, Workspace, encode_plan,
};

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_cache_dir(tag: &str) -> std::path::PathBuf {
    let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "sagax-access-gate-{tag}-{}-{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn build_catalog_and_layout() -> (Arc<dyn Catalog>, Arc<LayoutRegistry>, LayoutSpec) {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "Doc".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(0),
                name: "score".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(1),
                name: "bucket".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(2),
                name: "doc_key".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
        ],
    });
    let spec = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::DefraDfv1(vec![
            "score".to_owned(),
            "bucket".to_owned(),
            "doc_key".to_owned(),
        ]),
        fields: vec![
            LayoutField {
                field_id: FieldId(0),
                wire_tag: 0,
                data_type: DataType::Int64,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(1),
                wire_tag: 1,
                data_type: DataType::Int64,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(2),
                wire_tag: 2,
                data_type: DataType::Int64,
                encoding: FieldEncoding::DefraCborScalar,
            },
        ],
    };
    let mut layouts = LayoutRegistry::new();
    layouts.register(spec.clone());
    (Arc::new(catalog), Arc::new(layouts), spec)
}

fn encode_docs(spec: &LayoutSpec, count: usize) -> Vec<Vec<u8>> {
    (0..count as i64)
        .map(|i| {
            let mut buf = Vec::new();
            LayoutEncoder::encode_row(
                spec,
                &[
                    ScalarValue::Int64(i),
                    ScalarValue::Int64(i % 10),
                    ScalarValue::Int64(i + 1),
                ],
                &mut buf,
            )
            .unwrap();
            buf
        })
        .collect()
}

fn ints(rows: &[Vec<ScalarValue>]) -> Vec<i64> {
    rows.iter()
        .map(|r| match r[0] {
            ScalarValue::Int64(v) => v,
            ref other => panic!("expected Int64, got {other:?}"),
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn drive_row_plan<F>(
    engine: &Engine,
    ws: &mut Workspace,
    plan_bytes: &[u8],
    params: &[ParamValue<'_>],
    entries: &[RowEntry<'_>],
    mode: AccessGateMode,
    pre_mask: bool,
    mut allow: F,
) -> (Vec<Vec<ScalarValue>>, u64)
where
    F: FnMut(u64) -> bool,
{
    let prep = engine.prepare(ws, plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(ws, params).unwrap();
    run.set_access_mode(mode).unwrap();
    let mut sink = MemoryRowSink::new();
    let mut sent = false;
    let mut pre_mask_words = vec![0u64; entries.len().div_ceil(64)];
    if pre_mask {
        for (i, e) in entries.iter().enumerate() {
            if allow(e.version) {
                pre_mask_words[i / 64] |= 1u64 << (i % 64);
            }
        }
    }
    let mut mask_buf = Vec::new();
    let mut step = run.resume(None, 1_000_000, &mut sink).unwrap();
    loop {
        match step {
            Step::Done => break,
            Step::Yield => {
                let page = RowPage {
                    page_id: 1,
                    entries,
                };
                let inp = if pre_mask {
                    ResumeInput::MaskedPage {
                        page,
                        mask: &pre_mask_words,
                    }
                } else {
                    ResumeInput::Page(page)
                };
                step = run.resume(Some(inp), 1_000_000, &mut sink).unwrap();
            }
            Step::NeedPage(_) => {
                let (pid, slice) = if !sent {
                    sent = true;
                    (1u64, entries)
                } else {
                    (2u64, &[][..])
                };
                let page = RowPage {
                    page_id: pid,
                    entries: slice,
                };
                let inp = if pre_mask && !slice.is_empty() {
                    ResumeInput::MaskedPage {
                        page,
                        mask: &pre_mask_words,
                    }
                } else {
                    ResumeInput::Page(page)
                };
                step = run.resume(Some(inp), 1_000_000, &mut sink).unwrap();
            }
            Step::NeedAccessMask(req) => {
                let ids = run.pending_access_ids();
                assert_eq!(ids.len(), req.row_count);
                mask_buf.clear();
                mask_buf.resize(ids.len().div_ceil(64), 0);
                for (i, &id) in ids.iter().enumerate() {
                    if allow(id) {
                        mask_buf[i / 64] |= 1u64 << (i % 64);
                    }
                }
                step = run
                    .resume(
                        Some(ResumeInput::AccessMask(&mask_buf)),
                        1_000_000,
                        &mut sink,
                    )
                    .unwrap();
            }
            other => panic!("unexpected step: {other:?}"),
        }
    }
    let native_calls = run.stats().native_calls;
    run.recycle_into(ws);
    (sink.rows, native_calls)
}

/// Category 5: Disk cache persistence and one compiled plan shared across two different identities.
#[test]
fn disk_cache_reload_and_shared_plan_across_identities() {
    let dir = fresh_cache_dir("disk-reload");
    let (catalog, layouts, spec) = build_catalog_and_layout();
    let raw = encode_docs(&spec, 2048);
    let entries: Vec<RowEntry<'_>> = raw
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: (i + 1) as u64,
        })
        .collect();

    // Scan -> Filter(score >= p0 AND bucket < p1) -> AccessGate(_version) -> Project(score)
    let plan = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1)],
                        reverse: false,
                        include_meta: true,
                    }),
                    predicates: vec![
                        Expr::Binary {
                            op: BinaryOp::Ge,
                            left: Box::new(Expr::Column(0)),
                            right: Box::new(Expr::Param(0)),
                        },
                        Expr::Binary {
                            op: BinaryOp::Lt,
                            left: Box::new(Expr::Column(1)),
                            right: Box::new(Expr::Param(1)),
                        },
                    ],
                }),
                id_col: 4,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let params = [ParamValue::Int64(100), ParamValue::Int64(5)];

    let expected_for = |allow: &dyn Fn(u64) -> bool| -> Vec<i64> {
        (0..2048i64)
            .filter(|&i| i >= 100 && (i % 10) < 5 && allow((i + 1) as u64))
            .collect()
    };
    let id_a = |sid: u64| sid.is_multiple_of(2);
    let id_b = |sid: u64| sid.is_multiple_of(3);

    // Engine 1: compile, persist to disk, verify two identities share the 1 compiled plan.
    {
        let engine1 = Engine::builder()
            .catalog(Arc::clone(&catalog))
            .dialect(Arc::new(StandardDialect::new()))
            .layouts(Arc::clone(&layouts))
            .compile_policy(CompilePolicy::FirstRun)
            .measure_native(&[KernelClass::LayoutWalk, KernelClass::FilterLoop])
            .force_jit_multi_filter(true)
            .cache(
                CacheConfig::dir(&dir)
                    .max_memory(8 * 1024 * 1024)
                    .max_bytes(32 * 1024 * 1024)
                    .build()
                    .unwrap(),
            )
            .build()
            .unwrap();
        let mut ws = engine1.workspace();
        let _ = engine1.prepare(&mut ws, &plan_bytes).unwrap();
        while engine1.run_job() {}

        let (rows_a1, _) = drive_row_plan(
            &engine1,
            &mut ws,
            &plan_bytes,
            &params,
            &entries,
            AccessGateMode::Filter,
            false,
            id_a,
        );
        assert_eq!(ints(&rows_a1), expected_for(&id_a));
        while engine1.run_job() {}

        let (rows_b1, _) = drive_row_plan(
            &engine1,
            &mut ws,
            &plan_bytes,
            &params,
            &entries,
            AccessGateMode::Filter,
            false,
            id_b,
        );
        assert_eq!(ints(&rows_b1), expected_for(&id_b));
        assert_eq!(
            engine1.metrics().cache.index_len,
            1,
            "two identities must share a single compiled plan entry"
        );
        engine1.close().unwrap();
    }

    // Engine 2: reopen from the same disk cache directory, reload, and run both identities.
    {
        let engine2 = Engine::builder()
            .catalog(Arc::clone(&catalog))
            .dialect(Arc::new(StandardDialect::new()))
            .layouts(Arc::clone(&layouts))
            .compile_policy(CompilePolicy::FirstRun)
            .measure_native(&[KernelClass::LayoutWalk, KernelClass::FilterLoop])
            .force_jit_multi_filter(true)
            .cache(
                CacheConfig::dir(&dir)
                    .max_memory(8 * 1024 * 1024)
                    .max_bytes(32 * 1024 * 1024)
                    .build()
                    .unwrap(),
            )
            .build()
            .unwrap();
        // Drain disk recovery jobs BEFORE prepare so the recovered record (with disk_loc) is
        // already in the index, ensuring the first run triggers verify-from-disk rather than a
        // fresh compile.
        while engine2.run_job() {}
        let mut ws = engine2.workspace();
        let _ = engine2.prepare(&mut ws, &plan_bytes).unwrap();
        while engine2.run_job() {}

        // First run triggers verify-from-disk; subsequent runs execute natively.
        let (rows_a2, _) = drive_row_plan(
            &engine2,
            &mut ws,
            &plan_bytes,
            &params,
            &entries,
            AccessGateMode::Filter,
            false,
            id_a,
        );
        assert_eq!(ints(&rows_a2), expected_for(&id_a));
        while engine2.run_job() {}

        let (rows_a_reloaded, native_a) = drive_row_plan(
            &engine2,
            &mut ws,
            &plan_bytes,
            &params,
            &entries,
            AccessGateMode::Filter,
            true,
            id_a,
        );
        let (rows_b_reloaded, native_b) = drive_row_plan(
            &engine2,
            &mut ws,
            &plan_bytes,
            &params,
            &entries,
            AccessGateMode::Filter,
            false,
            id_b,
        );
        assert_eq!(ints(&rows_a_reloaded), expected_for(&id_a));
        assert_eq!(ints(&rows_b_reloaded), expected_for(&id_b));
        assert_eq!(engine2.metrics().cache.index_len, 1);

        let prep = engine2.prepare(&mut ws, &plan_bytes).unwrap();
        if engine2.metrics().load_mode != LoadMode::InterpreterOnly {
            assert!(
                engine2.metrics().cache.disk_verifications > 0,
                "reopened engine must verify and reload native code from disk (metrics: {:?})",
                engine2.metrics().cache
            );
            assert!(
                prep.has_native_code(),
                "reloaded gated plan must load native code"
            );
            assert!(native_a > 0 || native_b > 0, "native tier must execute");
        }
        engine2.close().unwrap();
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Category 6: Native JIT tier with shadow checking (`sample_every = 1`) for `Page`,
/// `MaskedPage`, AND `Batch` inputs.
#[test]
fn native_jit_with_shadow_checking_for_page_masked_page_and_batch() {
    let (catalog, layouts, spec) = build_catalog_and_layout();
    let count = 2048usize; // 2 full chunks of 1,024 rows
    let raw = encode_docs(&spec, count);
    let entries: Vec<RowEntry<'_>> = raw
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: (i + 1) as u64,
        })
        .collect();

    let engine = Engine::builder()
        .catalog(Arc::clone(&catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(layouts)
        .compile_policy(CompilePolicy::FirstRun)
        .measure_native(&[KernelClass::LayoutWalk, KernelClass::FilterLoop])
        .force_jit_multi_filter(true)
        .shadow(ShadowConfig { sample_every: 1 })
        .cache(
            CacheConfig::memory()
                .max_memory(8 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();

    // 1. Row-page plan (Page + MaskedPage) with 2-predicate Filter + AccessGate(_version).
    let row_plan = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1)],
                        reverse: false,
                        include_meta: true,
                    }),
                    predicates: vec![
                        Expr::Binary {
                            op: BinaryOp::Ge,
                            left: Box::new(Expr::Column(0)),
                            right: Box::new(Expr::Param(0)),
                        },
                        Expr::Binary {
                            op: BinaryOp::Lt,
                            left: Box::new(Expr::Column(1)),
                            right: Box::new(Expr::Param(1)),
                        },
                    ],
                }),
                id_col: 4,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut row_bytes = Vec::new();
    encode_plan(&row_plan, &mut row_bytes).unwrap();
    let params = [ParamValue::Int64(50), ParamValue::Int64(6)];
    let allow = |sid: u64| !sid.is_multiple_of(3);
    let expected: Vec<i64> = (0..count as i64)
        .filter(|&i| i >= 50 && (i % 10) < 6 && allow((i + 1) as u64))
        .collect();

    let mut ws = engine.workspace();
    // Insert into cache index, warm run, then compile native code.
    let _ = engine.prepare(&mut ws, &row_bytes).unwrap();
    while engine.run_job() {}
    let (warm, _) = drive_row_plan(
        &engine,
        &mut ws,
        &row_bytes,
        &params,
        &entries,
        AccessGateMode::Filter,
        false,
        allow,
    );
    assert_eq!(ints(&warm), expected);
    while engine.run_job() {}

    // Native + shadow run on `Page`.
    let (page_rows, page_native) = drive_row_plan(
        &engine,
        &mut ws,
        &row_bytes,
        &params,
        &entries,
        AccessGateMode::Filter,
        false,
        allow,
    );
    assert_eq!(ints(&page_rows), expected);

    // Native + shadow run on `MaskedPage`.
    let (masked_rows, masked_native) = drive_row_plan(
        &engine,
        &mut ws,
        &row_bytes,
        &params,
        &entries,
        AccessGateMode::Filter,
        true,
        allow,
    );
    assert_eq!(ints(&masked_rows), expected);

    // 2. ColumnBatch plan (no row layout registered -> InputForm::LentBatch; gate on FieldId(2) `doc_key`).
    let batch_engine = Engine::builder()
        .catalog(Arc::clone(&catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .compile_policy(CompilePolicy::FirstRun)
        .measure_native(&[KernelClass::FilterLoop])
        .force_jit_multi_filter(true)
        .shadow(ShadowConfig { sample_every: 1 })
        .cache(
            CacheConfig::memory()
                .max_memory(8 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let batch_plan = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1), FieldId(2)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: vec![
                        Expr::Binary {
                            op: BinaryOp::Ge,
                            left: Box::new(Expr::Column(0)),
                            right: Box::new(Expr::Param(0)),
                        },
                        Expr::Binary {
                            op: BinaryOp::Lt,
                            left: Box::new(Expr::Column(1)),
                            right: Box::new(Expr::Param(1)),
                        },
                    ],
                }),
                id_col: 2,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut batch_bytes = Vec::new();
    encode_plan(&batch_plan, &mut batch_bytes).unwrap();

    let scores: Vec<i64> = (0..count as i64).collect();
    let buckets: Vec<i64> = (0..count as i64).map(|i| i % 10).collect();
    let doc_keys: Vec<i64> = (0..count as i64).map(|i| i + 1).collect();
    let col_refs = [
        (
            FieldId(0),
            ColumnBufferRef::Int64 {
                values: &scores,
                validity: &[],
            },
        ),
        (
            FieldId(1),
            ColumnBufferRef::Int64 {
                values: &buckets,
                validity: &[],
            },
        ),
        (
            FieldId(2),
            ColumnBufferRef::Int64 {
                values: &doc_keys,
                validity: &[],
            },
        ),
    ];

    let run_batch = |ws: &mut Workspace| -> (Vec<Vec<ScalarValue>>, u64) {
        let prep = batch_engine.prepare(ws, &batch_bytes).unwrap();
        let mut run = prep.start_in_workspace(ws, &params).unwrap();
        let mut sink = MemoryRowSink::new();
        let mut fed = 0usize;
        let mut cur: Option<ColumnBatch<'_>> = None;
        let mut mask_buf = Vec::new();
        let mut step = run.resume(None, 1_000_000, &mut sink).unwrap();
        loop {
            match step {
                Step::Done => break,
                Step::Yield => {
                    step = run
                        .resume(cur.map(ResumeInput::Batch), 1_000_000, &mut sink)
                        .unwrap();
                }
                Step::NeedPage(_) => {
                    let b = ColumnBatch {
                        columns: &col_refs,
                        len: if fed == 0 { count } else { 0 },
                    };
                    fed += 1;
                    cur = Some(b);
                    step = run
                        .resume(Some(ResumeInput::Batch(b)), 1_000_000, &mut sink)
                        .unwrap();
                }
                Step::NeedAccessMask(req) => {
                    let ids = run.pending_access_ids();
                    assert_eq!(ids.len(), req.row_count);
                    mask_buf.clear();
                    mask_buf.resize(ids.len().div_ceil(64), 0);
                    for (i, &id) in ids.iter().enumerate() {
                        if allow(id) {
                            mask_buf[i / 64] |= 1u64 << (i % 64);
                        }
                    }
                    step = run
                        .resume(
                            Some(ResumeInput::AccessMask(&mask_buf)),
                            1_000_000,
                            &mut sink,
                        )
                        .unwrap();
                }
                other => panic!("unexpected step: {other:?}"),
            }
        }
        let nc = run.stats().native_calls;
        run.recycle_into(ws);
        (sink.rows, nc)
    };

    // Insert into cache index, warm run, then compile native filter for Batch plan.
    let mut batch_ws = batch_engine.workspace();
    let _ = batch_engine.prepare(&mut batch_ws, &batch_bytes).unwrap();
    while batch_engine.run_job() {}
    let (batch_warm, _) = run_batch(&mut batch_ws);
    assert_eq!(ints(&batch_warm), expected);
    while batch_engine.run_job() {}

    // Native + shadow run on `Batch` (multi-chunk with NeedAccessMask pauses!).
    let (batch_rows, batch_native) = run_batch(&mut batch_ws);
    assert_eq!(ints(&batch_rows), expected);

    assert_eq!(
        engine.metrics().shadow_mismatches,
        0,
        "shadow mode must report zero mismatches across Page and MaskedPage"
    );
    assert_eq!(
        batch_engine.metrics().shadow_mismatches,
        0,
        "shadow mode must report zero mismatches on Batch"
    );

    if engine.metrics().load_mode != LoadMode::InterpreterOnly {
        assert!(
            page_native > 0,
            "native tier must run on gated Page input (native_calls={page_native})"
        );
        assert!(
            masked_native > 0,
            "native tier must run on gated MaskedPage input (native_calls={masked_native})"
        );
    }
    if batch_engine.metrics().load_mode != LoadMode::InterpreterOnly {
        assert!(
            batch_native > 0,
            "native tier must run on gated Batch input (native_calls={batch_native})"
        );
    }
}

/// Shadow replay under sink backpressure (`MemoryRowSink::with_yield_every(1)`) with `AccessGate`
/// must replay every `SinkStatus::Full` at the same row boundary and report zero mismatches.
#[test]
fn shadow_replay_with_sink_backpressure_and_access_gate() {
    let (catalog, layouts, spec) = build_catalog_and_layout();
    let count = 512usize;
    let raw = encode_docs(&spec, count);
    let entries: Vec<RowEntry<'_>> = raw
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: (i + 1) as u64,
        })
        .collect();

    let engine = Engine::builder()
        .catalog(catalog)
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(layouts)
        .compile_policy(CompilePolicy::FirstRun)
        .measure_native(&[KernelClass::LayoutWalk, KernelClass::FilterLoop])
        .force_jit_multi_filter(true)
        .shadow(ShadowConfig { sample_every: 1 })
        .cache(
            CacheConfig::memory()
                .max_memory(16 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();

    let plan = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1)],
                        reverse: false,
                        include_meta: true,
                    }),
                    predicates: vec![Expr::Binary {
                        op: BinaryOp::Ge,
                        left: Box::new(Expr::Column(0)),
                        right: Box::new(Expr::Param(0)),
                    }],
                }),
                id_col: 4,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let params = [ParamValue::Int64(480)];
    let allow = |sid: u64| sid.is_multiple_of(3);
    let expected: Vec<i64> = (480..count as i64)
        .filter(|&i| allow((i + 1) as u64))
        .collect();

    let mut ws = engine.workspace();
    let _ = engine.prepare(&mut ws, &plan_bytes).unwrap();
    while engine.run_job() {}
    let (warm, _) = drive_row_plan(
        &engine,
        &mut ws,
        &plan_bytes,
        &params,
        &entries,
        AccessGateMode::Filter,
        false,
        allow,
    );
    assert_eq!(ints(&warm), expected);
    while engine.run_job() {}

    // Run with sink backpressure yielding on every single emitted row under shadow sampling.
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
    run.set_access_mode(AccessGateMode::Filter).unwrap();
    let mut sink = MemoryRowSink::with_yield_every(1);
    let mut fed = 0usize;
    let mut cur: Option<RowPage<'_>> = None;
    let mut mask_buf = Vec::new();
    let mut step = run.resume(None, 1_000_000, &mut sink).unwrap();
    loop {
        match step {
            Step::Done => break,
            Step::Yield => {
                step = run
                    .resume(cur.map(ResumeInput::Page), 1_000_000, &mut sink)
                    .unwrap();
            }
            Step::NeedPage(_) => {
                let slice: &[RowEntry<'_>] = if fed == 0 { &entries } else { &[] };
                fed += 1;
                let page = RowPage {
                    page_id: fed as u64,
                    entries: slice,
                };
                cur = Some(page);
                step = run
                    .resume(Some(ResumeInput::Page(page)), 1_000_000, &mut sink)
                    .unwrap();
            }
            Step::NeedAccessMask(req) => {
                let ids = run.pending_access_ids();
                assert_eq!(ids.len(), req.row_count);
                mask_buf.clear();
                mask_buf.resize(ids.len().div_ceil(64), 0);
                for (i, &id) in ids.iter().enumerate() {
                    if allow(id) {
                        mask_buf[i / 64] |= 1u64 << (i % 64);
                    }
                }
                step = run
                    .resume(
                        Some(ResumeInput::AccessMask(&mask_buf)),
                        1_000_000,
                        &mut sink,
                    )
                    .unwrap();
            }
            other => panic!("unexpected step: {other:?}"),
        }
    }
    let native_calls = run.stats().native_calls;
    run.recycle_into(&mut ws);

    assert_eq!(ints(&sink.rows), expected);
    if engine.metrics().load_mode != LoadMode::InterpreterOnly {
        assert!(
            native_calls > 0,
            "native tier must run during shadow backpressure check"
        );
    }
    assert_eq!(
        engine.metrics().shadow_mismatches,
        0,
        "shadow replay must preserve SinkStatus::Full backpressure without false mismatches"
    );
}

/// Finding 4: importing bytecode whose `AccessGate` stages differ from the plan (stripped,
/// altered `id_col`, or extra gate) must never execute ungated for any `ArtifactOrigin`.
#[test]
fn imported_bytecode_with_altered_gates_is_rejected() {
    use sagax::{ArtifactOrigin, BytecodeProgram, PlanArtifact, SagaxError, StageOp};

    let (catalog, layouts, spec) = build_catalog_and_layout();
    let raw = encode_docs(&spec, 4);
    let entries: Vec<RowEntry<'_>> = raw
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: (i + 1) as u64,
        })
        .collect();
    let build = || {
        Engine::builder()
            .catalog(Arc::clone(&catalog))
            .dialect(Arc::new(StandardDialect::new()))
            .layouts(Arc::clone(&layouts))
            .cache(
                CacheConfig::memory()
                    .max_memory(8 * 1024 * 1024)
                    .build()
                    .unwrap(),
            )
            .build()
            .unwrap()
    };
    let plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0)],
                    reverse: false,
                    include_meta: true,
                }),
                id_col: 3,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let source = build();
    let mut ws = source.workspace();
    let _ = source.prepare(&mut ws, &plan_bytes).unwrap();
    while source.run_job() {}
    let exported = source.export_hot_plans(0, true).remove(0);

    // Build two tampered bytecode variants: (a) gate stripped, (b) id_col changed to 0.
    let mut stripped_prog =
        BytecodeProgram::decode(exported.bytecode_bytes.as_deref().unwrap()).unwrap();
    for pipe in &mut stripped_prog.pipelines {
        pipe.stages
            .retain(|s| !matches!(s, StageOp::AccessGate { .. }));
    }
    let mut stripped_bytes = Vec::new();
    stripped_prog.encode(&mut stripped_bytes).unwrap();

    let mut altered_prog =
        BytecodeProgram::decode(exported.bytecode_bytes.as_deref().unwrap()).unwrap();
    for pipe in &mut altered_prog.pipelines {
        for st in &mut pipe.stages {
            if let StageOp::AccessGate { id_col, .. } = st {
                *id_col = 0;
            }
        }
    }
    let mut altered_bytes = Vec::new();
    altered_prog.encode(&mut altered_bytes).unwrap();

    for (label, tampered) in [("stripped", stripped_bytes), ("altered_col", altered_bytes)] {
        let artifact = PlanArtifact::build(
            exported.plan_key.clone(),
            exported.plan_bytes.clone(),
            Some(tampered),
            None,
            None,
        );

        for origin in [ArtifactOrigin::TrustedSelf, ArtifactOrigin::LocalNode] {
            let target = build();
            let err = target
                .import_plan_artifact(&artifact, origin, false)
                .unwrap_err();
            assert!(
                matches!(err, SagaxError::BytecodeVerify(_)),
                "{label} {origin:?} must fail BytecodeVerify, got {err:?}"
            );
        }

        // RemotePeer ignores remote bytecode and lowers locally from `plan_bytes`, keeping the gate.
        let target = build();
        target
            .import_plan_artifact(&artifact, ArtifactOrigin::RemotePeer, false)
            .unwrap();
        while target.run_job() {}
        let mut ws = target.workspace();
        let (rows, _) = drive_row_plan(
            &target,
            &mut ws,
            &plan_bytes,
            &[],
            &entries,
            AccessGateMode::Filter,
            false,
            |_| false,
        );
        assert!(
            rows.is_empty(),
            "{label} RemotePeer must enforce the plan's gate"
        );
    }
}
