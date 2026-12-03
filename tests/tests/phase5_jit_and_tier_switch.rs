mod common;

use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, DataType, Engine, Expr, FieldId, MemoryRowSink,
    ParamValue, PlanNode, PlanSpec, ReferenceEvaluator, ResumeInput, RowEntry, RowPage,
    ScalarValue, ShadowConfig, Step,
};

#[test]
fn mid_query_bidirectional_tier_switch_and_shadow_mismatch_disable() {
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
        .compile_threshold_ns(1)
        .force_jit_multi_filter(true)
        .shadow(ShadowConfig { sample_every: 1 })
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
    let params = [
        ParamValue::Int64(20),
        ParamValue::Float64(18.0),
        ParamValue::Bool(true),
        ParamValue::String("US"),
    ];
    let ref_host = fx.host();
    let expected = ReferenceEvaluator::new(&*fx.dialect, &ref_host)
        .eval(&spec, &params, None)
        .unwrap();

    let mut ws = eng.workspace();
    let _ = eng.prepare(&mut ws, &bytes).unwrap();
    while eng.run_job() {}

    // First run warms interpreter stats and schedules compile.
    let mut prep = eng.prepare(&mut ws, &bytes).unwrap();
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
    let mut inp = Some(ResumeInput::Page(RowPage {
        page_id: 1,
        entries: &e1,
    }));
    let step = run1.resume(inp.take(), 64, &mut sink1).unwrap();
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
    let mut prep2 = eng.prepare(&mut ws, &bytes).unwrap();
    let mut run2 = prep2.start_in_workspace(&mut ws, &params).unwrap();
    let mut sink2 = MemoryRowSink::default();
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
    assert!(!prep2.has_native_code());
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
        .compile_threshold_ns(1)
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

    let mut prep = eng.prepare(&mut ws, &bytes).unwrap();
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
