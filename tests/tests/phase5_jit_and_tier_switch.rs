mod common;

use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, DataType, Engine, Expr, FieldId, MemoryRowSink,
    ParamValue, PlanNode, PlanSpec, ReferenceEvaluator, ResumeInput, RowEntry, RowPage,
    ScalarValue, ShadowConfig, Step,
};

/// The multi-filter plan over 20 users with shadow checks on and the native tier compiled eagerly.
fn tier_switch_setup(
    params: &[ParamValue<'_>],
) -> (common::TestFixture, Engine, Vec<u8>, Vec<Vec<ScalarValue>>) {
    tier_switch_setup_with(params, sagax::ExecutionKnobs::default())
}

fn tier_switch_setup_with(
    params: &[ParamValue<'_>],
    knobs: sagax::ExecutionKnobs,
) -> (common::TestFixture, Engine, Vec<u8>, Vec<Vec<ScalarValue>>) {
    tier_switch_setup_sampled(params, knobs, 1)
}

fn tier_switch_setup_sampled(
    params: &[ParamValue<'_>],
    knobs: sagax::ExecutionKnobs,
    sample_every: u64,
) -> (common::TestFixture, Engine, Vec<u8>, Vec<Vec<ScalarValue>>) {
    let fx = common::TestFixture::build(20);
    let eng = Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .compile_policy(sagax::CompilePolicy::FirstRun)
        .force_jit_multi_filter(true)
        .shadow(ShadowConfig { sample_every })
        .knobs(knobs)
        .build()
        .unwrap();

    // Mixed Int64 + Float64 + Bool + String multi-filter across Collection(1).
    let spec = PlanSpec {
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
    };
    let bytes = common::encode_spec(&spec);
    let ref_host = fx.host();
    let expected = ReferenceEvaluator::new(&*fx.dialect, &ref_host)
        .eval(&spec, params, None)
        .unwrap();

    (fx, eng, bytes, expected)
}

#[test]
fn mid_query_bidirectional_tier_switch_and_shadow_mismatch_disable() {
    let params = [
        ParamValue::Int64(20),
        ParamValue::Float64(18.0),
        ParamValue::Bool(true),
        ParamValue::String("US"),
    ];
    let (fx, eng, bytes, expected) = tier_switch_setup(&params);
    let mut ws = eng.workspace();
    let _ = eng.prepare(&mut ws, &bytes).unwrap();
    while eng.run_job() {}

    // First run warms interpreter stats and schedules compile.
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut run1 = prep.start_in_workspace(&mut ws, &params).unwrap();
    let mut sink1 = MemoryRowSink::default();

    // Feed first half of rows in Interpreter mode.
    let e1: Vec<RowEntry<'_>> = fx.dfv_user_blobs[..10]
        .iter()
        .map(|b| RowEntry {
            key: b"k",
            value: b,
            doc_id: Some(b"d"),
            deleted: false,
            version: 1,
        })
        .collect();
    assert!(matches!(
        run1.resume(None, 64, &mut sink1).unwrap(),
        Step::NeedPage(_)
    ));
    let step = run1
        .resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 1,
                entries: &e1,
            })),
            64,
            &mut sink1,
        )
        .unwrap();
    assert!(matches!(step, Step::NeedPage(_)));
    let e2: Vec<RowEntry<'_>> = fx.dfv_user_blobs[10..]
        .iter()
        .map(|b| RowEntry {
            key: b"k",
            value: b,
            doc_id: Some(b"d"),
            deleted: false,
            version: 2,
        })
        .collect();
    let _ = run1
        .resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 2,
                entries: &e2,
            })),
            64,
            &mut sink1,
        )
        .unwrap();
    let _ = run1
        .resume(
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true,
            }),
            64,
            &mut sink1,
        )
        .unwrap();
    assert_eq!(sink1.rows, expected);
    run1.recycle_into(&mut ws);

    // Compile native MultiFilter in background while inactive.
    while eng.run_job() {}
    assert!(prep.has_native_code());

    // Start a run with native active -> check ShadowConfig runs without mismatch -> then trigger
    // mid-query downgrade cleanly via `report_shadow_mismatch` on second page.
    let prep2 = eng.prepare(&mut ws, &bytes).unwrap();
    let mut run2 = prep2.start_in_workspace(&mut ws, &params).unwrap();
    let mut sink2 = MemoryRowSink::default();
    assert!(matches!(
        run2.resume(None, 64, &mut sink2).unwrap(),
        Step::NeedPage(_)
    ));
    let _ = run2
        .resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 1,
                entries: &e1,
            })),
            64,
            &mut sink2,
        )
        .unwrap();
    // Simulate mid-query native disablement -> next resume downgrades seamlessly to Interpreter.
    run2.report_shadow_mismatch();
    // The run borrows its plan, so a second handle to the same record is asked.
    let hits = ws.metrics().hits;
    assert!(!eng.prepare(&mut ws, &bytes).unwrap().has_native_code());
    assert_eq!(
        ws.metrics().hits,
        hits + 1,
        "the plan was found, not lowered again"
    );
    assert_eq!(eng.metrics().shadow_mismatches, 1);

    let _ = run2
        .resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 2,
                entries: &e2,
            })),
            64,
            &mut sink2,
        )
        .unwrap();
    let _ = run2
        .resume(
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true,
            }),
            64,
            &mut sink2,
        )
        .unwrap();
    assert_eq!(sink2.rows, expected);
    run2.recycle_into(&mut ws);
}

/// A sink that accepts every row and answers `Full` after each, so a run stops inside a chunk.
#[derive(Default)]
struct FullEveryRow {
    rows: Vec<Vec<ScalarValue>>,
}

impl sagax::RowSink for FullEveryRow {
    fn emit_chunk(&mut self, _chunk: &sagax::DataChunk) -> sagax::Result<Option<usize>> {
        Ok(None)
    }

    fn emit_row(&mut self, row: &[ScalarValue]) -> sagax::Result<sagax::SinkStatus> {
        self.rows.push(row.to_vec());
        Ok(sagax::SinkStatus::Full)
    }
}

#[test]
fn tier_switch_between_calls_with_a_chunk_held() {
    // Loose bounds so most of the 20 users are kept.
    let params = [
        ParamValue::Int64(0),
        ParamValue::Float64(1e9),
        ParamValue::Bool(true),
        ParamValue::String("US"),
    ];
    let (fx, eng, bytes, expected) = tier_switch_setup(&params);
    assert!(
        expected.len() >= 3,
        "the plan must keep enough rows to stop inside a chunk"
    );
    let mut ws = eng.workspace();
    let _ = eng.prepare(&mut ws, &bytes).unwrap();
    while eng.run_job() {}
    let entries: Vec<RowEntry<'_>> = fx
        .dfv_user_blobs
        .iter()
        .map(|b| RowEntry {
            key: b"k",
            value: b,
            doc_id: Some(b"d"),
            deleted: false,
            version: 1,
        })
        .collect();
    // A first run warms the interpreter stats so the native tier compiles in the background.
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut warm = prep.start_in_workspace(&mut ws, &params).unwrap();
    let mut warm_sink = MemoryRowSink::default();
    assert!(matches!(
        warm.resume(None, 64, &mut warm_sink).unwrap(),
        Step::NeedPage(_)
    ));
    let page = RowPage {
        page_id: 1,
        entries: &entries,
    };
    assert!(matches!(
        warm.resume(Some(ResumeInput::Page(page)), 64, &mut warm_sink)
            .unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        warm.resume(
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true
            }),
            64,
            &mut warm_sink
        )
        .unwrap(),
        Step::Done
    ));
    warm.recycle_into(&mut ws);
    while eng.run_job() {}
    assert!(prep.has_native_code());
    let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
    let mut sink = FullEveryRow::default();
    assert!(matches!(
        run.resume(None, 64, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    // The sink is full after every row, so each call leaves the chunk held with rows to go.
    assert!(matches!(
        run.resume(Some(ResumeInput::Page(page)), 64, &mut sink)
            .unwrap(),
        Step::Yield
    ));
    assert_eq!(sink.rows.len(), 1);
    // The native tier is disabled between calls, with the chunk still held.
    run.report_shadow_mismatch();
    // The run borrows its plan, so a second handle to the same record is asked.
    let hits = ws.metrics().hits;
    assert!(!eng.prepare(&mut ws, &bytes).unwrap().has_native_code());
    assert_eq!(
        ws.metrics().hits,
        hits + 1,
        "the plan was found, not lowered again"
    );
    let mut yields = 1;
    loop {
        match run
            .resume(Some(ResumeInput::Page(page)), 64, &mut sink)
            .unwrap()
        {
            Step::Yield => yields += 1,
            Step::NeedPage(_) => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    assert!(
        yields >= expected.len() - 1,
        "every kept row but the last stops the call"
    );
    assert!(matches!(
        run.resume(
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true
            }),
            64,
            &mut sink
        )
        .unwrap(),
        Step::Done
    ));
    assert_eq!(sink.rows, expected);
    run.recycle_into(&mut ws);
}

#[test]
fn host_protocol_error_is_not_a_shadow_mismatch() {
    let params = [
        ParamValue::Int64(0),
        ParamValue::Float64(1e9),
        ParamValue::Bool(true),
        ParamValue::String("US"),
    ];
    let (fx, eng, bytes, _) = tier_switch_setup(&params);
    let mut ws = eng.workspace();
    let _ = eng.prepare(&mut ws, &bytes).unwrap();
    while eng.run_job() {}
    let mut entries: Vec<RowEntry<'_>> = fx
        .dfv_user_blobs
        .iter()
        .map(|b| RowEntry {
            key: b"k",
            value: b,
            doc_id: Some(b"d"),
            deleted: false,
            version: 1,
        })
        .collect();
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut warm = prep.start_in_workspace(&mut ws, &params).unwrap();
    let mut warm_sink = MemoryRowSink::default();
    assert!(matches!(
        warm.resume(None, 64, &mut warm_sink).unwrap(),
        Step::NeedPage(_)
    ));
    let page = RowPage {
        page_id: 1,
        entries: &entries,
    };
    assert!(matches!(
        warm.resume(Some(ResumeInput::Page(page)), 64, &mut warm_sink)
            .unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        warm.resume(
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true
            }),
            64,
            &mut warm_sink
        )
        .unwrap(),
        Step::Done
    ));
    warm.recycle_into(&mut ws);
    while eng.run_job() {}
    assert!(prep.has_native_code());
    let before = eng.metrics().shadow_mismatches;

    let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
    let mut sink = FullEveryRow::default();
    assert!(matches!(
        run.resume(None, 64, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run.resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 1,
                entries: &entries
            })),
            64,
            &mut sink
        )
        .unwrap(),
        Step::Yield
    ));
    // Another page at the same address with the same id: the host broke the contract.
    entries.rotate_left(1);
    let r = run.resume(
        Some(ResumeInput::Page(RowPage {
            page_id: 1,
            entries: &entries,
        })),
        64,
        &mut sink,
    );
    assert!(matches!(r, Err(sagax::SagaxError::Protocol(_))), "{r:?}");
    assert_eq!(eng.metrics().shadow_mismatches, before);
    assert!(prep.has_native_code(), "native stays enabled");
}

/// A budget stop in the middle of a page, then a host contract error: the run is over and returns
/// the same error to every later call, the error is neither a shadow mismatch nor the end of
/// native code, and the next run on the workspace completes.
fn protocol_error_ends_the_run(wrong: Option<u64>) {
    let params = [
        ParamValue::Int64(0),
        ParamValue::Float64(1e9),
        ParamValue::Bool(true),
        ParamValue::String("US"),
    ];
    // Chunks of 4 rows, so a budget of 4 stops the run in the middle of the page.
    let knobs = sagax::ExecutionKnobs {
        chunk_cap: 4,
        ..sagax::ExecutionKnobs::default()
    };
    let (fx, eng, bytes, _) = tier_switch_setup_with(&params, knobs);
    let mut ws = eng.workspace();
    let _ = eng.prepare(&mut ws, &bytes).unwrap();
    while eng.run_job() {}
    let entries: Vec<RowEntry<'_>> = fx
        .dfv_user_blobs
        .iter()
        .map(|b| RowEntry {
            key: b"k",
            value: b,
            doc_id: Some(b"d"),
            deleted: false,
            version: 1,
        })
        .collect();
    let page = |page_id| {
        ResumeInput::Page(RowPage {
            page_id,
            entries: &entries,
        })
    };
    let end = || ResumeInput::DecodedRows {
        rows: Vec::new(),
        eof: true,
    };
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut warm = prep.start_in_workspace(&mut ws, &params).unwrap();
    let mut warm_sink = MemoryRowSink::default();
    assert!(matches!(
        warm.resume(None, 64, &mut warm_sink).unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        warm.resume(Some(page(1)), 64, &mut warm_sink).unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        warm.resume(Some(end()), 64, &mut warm_sink).unwrap(),
        Step::Done
    ));
    warm.recycle_into(&mut ws);
    while eng.run_job() {}
    assert!(prep.has_native_code());
    let before = eng.metrics().shadow_mismatches;

    let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
    let mut sink = MemoryRowSink::default();
    assert!(matches!(
        run.resume(None, 4, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run.resume(Some(page(1)), 4, &mut sink).unwrap(),
        Step::Yield
    ));
    let bad = run.resume(wrong.map(page), 4, &mut sink);
    assert!(
        matches!(bad, Err(sagax::SagaxError::Protocol(_))),
        "{bad:?}"
    );
    // The run is over: the right page now gets the same error, and the call after it too.
    let first = bad.unwrap_err().to_string();
    for input in [Some(page(1)), None, Some(end())] {
        let again = run
            .resume(input, 4, &mut sink)
            .expect_err("a failed run is over");
        assert!(matches!(again, sagax::SagaxError::Protocol(_)), "{again:?}");
        assert_eq!(again.to_string(), first);
    }
    assert_eq!(eng.metrics().shadow_mismatches, before);
    assert!(prep.has_native_code(), "native stays enabled");
    run.recycle_into(&mut ws);

    // A new run on the same workspace completes.
    let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
    let mut sink = MemoryRowSink::default();
    assert!(matches!(
        run.resume(None, 4, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    let mut done = false;
    for _ in 0..100 {
        match run.resume(Some(page(1)), 4, &mut sink).unwrap() {
            Step::Yield => {}
            Step::NeedPage(_) => {
                assert!(matches!(
                    run.resume(Some(end()), 4, &mut sink).unwrap(),
                    Step::Done
                ));
                done = true;
                break;
            }
            Step::Done => {
                done = true;
                break;
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    assert!(done, "the next run finishes");
    assert_eq!(eng.metrics().shadow_mismatches, before);
    run.recycle_into(&mut ws);
}

#[test]
fn protocol_error_for_no_input_ends_the_run_and_is_not_a_shadow_mismatch() {
    protocol_error_ends_the_run(None);
}

#[test]
fn protocol_error_for_another_page_ends_the_run_and_is_not_a_shadow_mismatch() {
    protocol_error_ends_the_run(Some(2));
}

struct NullFallback;

impl sagax::FallbackDecoder for NullFallback {
    fn decode_fallback(
        &self,
        _layout_id: sagax::LayoutId,
        _entry: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> sagax::Result<Vec<ScalarValue>> {
        Ok(vec![ScalarValue::Null; wanted.len()])
    }
}

#[test]
fn native_layout_decode_fallback_increments_fallback_decodes() {
    let fx = common::TestFixture::build(4);
    let eng = Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .fallback_decoder(Arc::new(NullFallback))
        .cache(
            CacheConfig::memory()
                .max_memory(2 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .compile_policy(sagax::CompilePolicy::FirstRun)
        .build()
        .unwrap();
    let spec = PlanSpec {
        param_types: vec![],
        root: PlanNode::Scan {
            collection: CollectionId(3),
            projection: vec![FieldId(20), FieldId(21)],
            reverse: false,
            include_meta: false,
        },
    };
    let bytes = common::encode_spec(&spec);
    let mut ws = eng.workspace();
    let _ = eng.prepare(&mut ws, &bytes).unwrap();
    while eng.run_job() {}
    let _ = common::drive_engine(&eng, &mut ws, &bytes, &[], &fx, 10);
    while eng.run_job() {}

    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
    let mut sink = MemoryRowSink::default();
    // Feed one valid row + one truncated row (triggers guard code 1 -> FallbackDecoder fallback).
    let truncated = vec![0u8; 4];
    let entries = [
        RowEntry {
            key: b"1",
            value: &fx.fixed_blobs[0],
            doc_id: Some(b"1"),
            deleted: false,
            version: 1,
        },
        RowEntry {
            key: b"2",
            value: &truncated,
            doc_id: Some(b"2"),
            deleted: false,
            version: 2,
        },
    ];
    assert!(matches!(
        run.resume(None, 64, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    let _ = run
        .resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 1,
                entries: &entries,
            })),
            64,
            &mut sink,
        )
        .unwrap();
    let _ = run
        .resume(
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true,
            }),
            64,
            &mut sink,
        )
        .unwrap();
    assert_eq!(sink.rows.len(), 2);
    assert_eq!(
        sink.rows[0],
        vec![ScalarValue::Int64(1), ScalarValue::Int64(10)]
    );
    assert_eq!(sink.rows[1], vec![ScalarValue::Null, ScalarValue::Null]);
    assert!(run.stats().fallback_decodes >= 1);
}

/// Records whether the host sink saw a chunk: a sampled run reaches it only through `emit_row`,
/// because the shadow proxy keeps the default `emit_chunk`.
#[derive(Default)]
struct ChunkWatch {
    chunk_calls: usize,
}

impl sagax::RowSink for ChunkWatch {
    fn emit_chunk(&mut self, _chunk: &sagax::DataChunk) -> sagax::Result<Option<usize>> {
        self.chunk_calls += 1;
        Ok(None)
    }

    fn emit_row(&mut self, _row: &[ScalarValue]) -> sagax::Result<sagax::SinkStatus> {
        Ok(sagax::SinkStatus::Ok)
    }
}

/// Run the plan to completion natively on `ws` and say whether the shadow sampled the run.
fn native_run_was_sampled(
    prep: &sagax::PreparedPlan<'_>,
    ws: &mut sagax::Workspace,
    params: &[ParamValue<'_>],
    entries: &[RowEntry<'_>],
) -> bool {
    let mut run = prep.start_in_workspace(ws, params).unwrap();
    let mut sink = ChunkWatch::default();
    assert!(matches!(
        run.resume(None, 64, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    let page = RowPage {
        page_id: 1,
        entries,
    };
    assert!(matches!(
        run.resume(Some(ResumeInput::Page(page)), 64, &mut sink)
            .unwrap(),
        Step::NeedPage(_)
    ));
    let eof = ResumeInput::DecodedRows {
        rows: Vec::new(),
        eof: true,
    };
    assert!(matches!(
        run.resume(Some(eof), 64, &mut sink).unwrap(),
        Step::Done
    ));
    run.recycle_into(ws);
    sink.chunk_calls == 0
}

#[test]
fn shadow_sampling_counts_native_runs_per_workspace() {
    let params = [
        ParamValue::Int64(0),
        ParamValue::Float64(1e9),
        ParamValue::Bool(true),
        ParamValue::String("US"),
    ];
    let (fx, eng, bytes, _) =
        tier_switch_setup_sampled(&params, sagax::ExecutionKnobs::default(), 3);
    let entries: Vec<RowEntry<'_>> = fx
        .dfv_user_blobs
        .iter()
        .map(|b| RowEntry {
            key: b"k",
            value: b,
            doc_id: Some(b"d"),
            deleted: false,
            version: 1,
        })
        .collect();
    let mut ws_a = eng.workspace();
    let prep = eng.prepare(&mut ws_a, &bytes).unwrap();
    while eng.run_job() {}
    // A first run warms the interpreter stats so the native tier compiles in the background.
    native_run_was_sampled(&prep, &mut ws_a, &params, &entries);
    while eng.run_job() {}
    assert!(prep.has_native_code());

    // The warm run was interpreted and counted nothing, so these are workspace A's runs 0 to 3.
    let a: Vec<bool> = (0..4)
        .map(|_| native_run_was_sampled(&prep, &mut ws_a, &params, &entries))
        .collect();
    assert_eq!(a, [true, false, false, true]);
    let mut ws_b = eng.workspace();
    assert!(
        native_run_was_sampled(&prep, &mut ws_b, &params, &entries),
        "a fresh workspace samples its first native run"
    );
}
