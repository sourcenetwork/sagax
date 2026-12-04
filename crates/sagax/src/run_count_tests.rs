//! A single-document request ends like a run: it adds its call and its row to the record and,
//! once the record has spent enough interpreter time, asks for native code.

use core::sync::atomic::Ordering;
use std::sync::Arc;

use crate::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataType, Engine, Expr, FieldEncoding,
    FieldId, FieldSchema, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry,
    LayoutSpec, MemoryCatalog, ParamValue, PlanNode, PlanSpec, RowEntry, ScalarValue,
    StandardDialect, Workspace,
};

fn field(id: u32, tag: u32, name: &str) -> (FieldSchema, LayoutField) {
    (
        FieldSchema {
            id: FieldId(id),
            name: name.to_owned(),
            data_type: DataType::Int64,
            nullable: true,
        },
        LayoutField {
            field_id: FieldId(id),
            wire_tag: tag,
            data_type: DataType::Int64,
            encoding: FieldEncoding::DefraCborScalar,
        },
    )
}

/// An engine over one two-column collection, the canonical bytes of `age >= $0` over it, and one
/// encoded row.
fn setup(threshold_ns: u64) -> (Engine, Vec<u8>, Vec<u8>) {
    let (age_schema, age_layout) = field(1, 1, "age");
    let (score_schema, score_layout) = field(2, 2, "score");
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(9),
        name: "Docs".to_owned(),
        fields: vec![age_schema, score_schema],
    });
    let layout = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(9)),
        encoding: LayoutEncoding::DefraDfv1(vec!["age".to_owned(), "score".to_owned()]),
        fields: vec![age_layout, score_layout],
    };
    let mut layouts = LayoutRegistry::new();
    layouts.register(layout.clone());
    let engine = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .compile_threshold_ns(threshold_ns)
        .force_jit_multi_filter(true)
        .build()
        .unwrap();
    let spec = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(9),
                projection: vec![FieldId(1), FieldId(2)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Ge,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    };
    let mut bytes = Vec::new();
    crate::encode_plan(&spec, &mut bytes).unwrap();
    let mut raw = Vec::new();
    LayoutEncoder::encode_row(
        &layout,
        &[ScalarValue::Int64(3), ScalarValue::Int64(7)],
        &mut raw,
    )
    .unwrap();
    (engine, bytes, raw)
}

fn entry(raw: &[u8]) -> RowEntry<'_> {
    RowEntry {
        key: &[],
        value: raw,
        doc_id: None,
        deleted: false,
        version: 1,
    }
}

/// The plan, prepared and indexed, so runs borrow the shared record.
fn indexed<'e>(engine: &'e Engine, ws: &mut Workspace, bytes: &[u8]) -> crate::PreparedPlan<'e> {
    let _ = engine.prepare(ws, bytes).unwrap();
    while engine.run_job() {}
    engine.prepare(ws, bytes).unwrap()
}

#[test]
fn a_single_document_request_adds_one_run_and_its_row_to_the_record() {
    let (engine, bytes, raw) = setup(u64::MAX);
    let mut ws = engine.workspace();
    let prep = indexed(&engine, &mut ws, &bytes);
    let params = [ParamValue::Int64(2)];
    for n in 1..=3u64 {
        assert!(
            prep.eval_single_doc(&mut ws, &params, &entry(&raw))
                .unwrap()
        );
        let counts = &prep.record.counts;
        assert_eq!(counts.use_count.load(Ordering::Relaxed), n);
        assert_eq!(counts.rows_processed.load(Ordering::Relaxed), n);
    }
}

#[test]
fn a_plan_run_often_over_one_row_asks_for_a_compile() {
    // One call over one row is estimated at 225 ns, so the fifth call passes 1,000 ns.
    let (engine, bytes, raw) = setup(1_000);
    let mut ws = engine.workspace();
    let prep = indexed(&engine, &mut ws, &bytes);
    let params = [ParamValue::Int64(2)];
    for call in 1..=5 {
        assert!(
            !prep.record.compile_requested.load(Ordering::Acquire),
            "no request before call {call}"
        );
        assert!(
            prep.eval_single_doc(&mut ws, &params, &entry(&raw))
                .unwrap()
        );
    }
    assert!(
        prep.record.compile_requested.load(Ordering::Acquire),
        "five calls over one row must have asked for native code"
    );
}

#[test]
fn a_single_document_request_adds_one_kernel_call() {
    let (engine, bytes, raw) = setup(u64::MAX);
    let mut ws = engine.workspace();
    let prep = indexed(&engine, &mut ws, &bytes);
    let params = [ParamValue::Int64(2)];
    for n in 1..=20u64 {
        assert!(
            prep.eval_single_doc(&mut ws, &params, &entry(&raw))
                .unwrap()
        );
        let counts = &prep.record.counts;
        assert_eq!(counts.kernel_calls.load(Ordering::Relaxed), n);
        let sampled = counts.sampled_calls.load(Ordering::Relaxed);
        assert!(sampled <= n);
        if !sagax_vm::gate::SAMPLING {
            assert_eq!(sampled, 0, "a target without a native tier counts no sample");
        }
    }
    if sagax_vm::gate::SAMPLING {
        // Twenty calls at a mean gap of SAMPLE_PERIOD (8) are timed at least once.
        assert!(prep.record.counts.sampled_calls.load(Ordering::Relaxed) > 0);
        assert!(prep.record.estimated_cycles().is_some());
    }
}

#[test]
fn a_run_of_n_interpreted_resumes_adds_n_kernel_calls() {
    let (engine, bytes, raw) = setup(u64::MAX);
    let mut ws = engine.workspace();
    let prep = indexed(&engine, &mut ws, &bytes);
    let params = [ParamValue::Int64(2)];
    let mut sink = sagax_vm::MemoryRowSink::default();
    let first = [entry(&raw)];
    let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
    let (mut calls, mut pages) = (0u64, 0u64);
    let mut current: Option<crate::RowPage<'_>> = None;
    loop {
        calls += 1;
        match run
            .resume(current.map(crate::ResumeInput::Page), 1_000, &mut sink)
            .unwrap()
        {
            crate::Step::Done => break,
            crate::Step::NeedPage(_) => {
                let entries: &[RowEntry<'_>] = if pages == 0 { &first } else { &[] };
                pages += 1;
                current = Some(crate::RowPage {
                    page_id: pages,
                    entries,
                });
            }
            crate::Step::Yield => {}
            other => panic!("unexpected step {other:?}"),
        }
    }
    drop(run);
    assert_eq!(
        prep.record.counts.kernel_calls.load(Ordering::Relaxed),
        calls,
        "every resume of a run without native code is a kernel call"
    );
}
