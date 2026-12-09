//! A single-document request ends like a run: it adds its call and its row to the record and,
//! once the record has earned it, asks for native code.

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
fn setup(interpreter_only: bool) -> (Engine, Vec<u8>, Vec<u8>) {
    setup_with(interpreter_only, crate::CompilePolicy::Averages, &[])
}

/// As [`setup`], with a compile policy and the classes `measure_native` turns on.
fn setup_with(
    interpreter_only: bool,
    policy: crate::CompilePolicy,
    measured: &[crate::KernelClass],
) -> (Engine, Vec<u8>, Vec<u8>) {
    setup_ledger(interpreter_only, policy, measured, None)
}

/// As [`setup_with`], over `ledger` when there is one.
pub(crate) fn setup_ledger(
    interpreter_only: bool,
    policy: crate::CompilePolicy,
    measured: &[crate::KernelClass],
    ledger: Option<Arc<dyn crate::Ledger>>,
) -> (Engine, Vec<u8>, Vec<u8>) {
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
    let mut builder = Engine::builder();
    if let Some(ledger) = ledger {
        builder = builder.ledger(ledger);
    }
    let engine = builder
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(layouts))
        .cache(
            if interpreter_only {
                CacheConfig::memory()
                    .max_memory(4 * 1024 * 1024)
                    .load_mode(crate::LoadMode::InterpreterOnly)
            } else {
                CacheConfig::memory().max_memory(4 * 1024 * 1024)
            }
            .build()
            .unwrap(),
        )
        .force_jit_multi_filter(true)
        .compile_policy(policy)
        .measure_native(measured)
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

pub(crate) fn entry(raw: &[u8]) -> RowEntry<'_> {
    RowEntry {
        key: &[],
        value: raw,
        doc_id: None,
        deleted: false,
        version: 1,
    }
}

/// The plan, prepared and indexed, so runs borrow the shared record.
pub(crate) fn indexed<'e>(
    engine: &'e Engine,
    ws: &mut Workspace,
    bytes: &[u8],
) -> crate::PreparedPlan<'e> {
    let _ = engine.prepare(ws, bytes).unwrap();
    while engine.run_job() {}
    engine.prepare(ws, bytes).unwrap()
}

#[test]
fn a_single_document_request_adds_one_run_and_its_row_to_the_record() {
    let (engine, bytes, raw) = setup(true);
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

#[cfg(feature = "jit")]
#[test]
fn a_one_row_run_earns_a_request_at_its_first_run_end() {
    // No class has been compiled in this process and none has a seed, so the plan's expected
    // compile time is not known and its first run end asks without the estimate test.
    let (engine, bytes, raw) = setup(false);
    let mut ws = engine.workspace();
    let prep = indexed(&engine, &mut ws, &bytes);
    let params = [ParamValue::Int64(2)];
    assert!(
        !prep.record.compile_requested.load(Ordering::Acquire),
        "no request before a run"
    );
    assert!(
        prep.eval_single_doc(&mut ws, &params, &entry(&raw))
            .unwrap()
    );
    assert!(
        prep.record.compile_requested.load(Ordering::Acquire),
        "one call over one row must have asked for native code"
    );
}

#[test]
fn a_single_document_request_adds_one_kernel_call() {
    let (engine, bytes, raw) = setup(true);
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
            assert_eq!(
                sampled, 0,
                "a target without a native tier counts no sample"
            );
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
    let (engine, bytes, raw) = setup(true);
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

#[test]
fn a_chunk_of_one_row_is_wide_only_for_a_plan_with_an_entry_that_needs_no_more() {
    use sagax_data::native::{KernelClass, NativePlan, NativeStage};
    let entry = |min_rows| NativeStage {
        min_rows,
        ..NativeStage::new(0, KernelClass::FilterLoop)
    };
    let plan = |min_rows| NativePlan {
        entries: Box::new([entry(min_rows)]),
    };
    assert!(!crate::run::one_row_is_wide(None), "no plan selected");
    assert!(!crate::run::one_row_is_wide(Some(&NativePlan::default())));
    assert!(crate::run::one_row_is_wide(Some(&plan(1))));
    assert!(
        !crate::run::one_row_is_wide(Some(&plan(256))),
        "a floor above one row"
    );
}

#[test]
fn measure_native_selects_a_walk_stage_with_the_gate_empty() {
    let (engine, bytes, _) = setup_with(
        false,
        crate::CompilePolicy::Averages,
        &[crate::KernelClass::LayoutWalk],
    );
    let mut ws = engine.workspace();
    let prep = indexed(&engine, &mut ws, &bytes);
    let plan = prep
        .record
        .native_plan()
        .expect("the add job selected a plan");
    assert!(
        plan.entries
            .iter()
            .any(|s| s.class == crate::KernelClass::LayoutWalk),
        "{plan:?}"
    );
    let (plain, bytes, _) = setup(false);
    let mut ws = plain.workspace();
    let prep = indexed(&plain, &mut ws, &bytes);
    let plan = prep
        .record
        .native_plan()
        .expect("the add job selected a plan");
    assert!(
        plan.entries
            .iter()
            .all(|s| s.class != crate::KernelClass::LayoutWalk),
        "the tables are empty, so no walk stage without measure_native: {plan:?}"
    );
}

#[cfg(feature = "jit")]
#[test]
fn first_run_asks_at_the_end_of_the_first_run_and_not_before() {
    let (engine, bytes, raw) = setup_with(false, crate::CompilePolicy::FirstRun, &[]);
    let mut ws = engine.workspace();
    let prep = indexed(&engine, &mut ws, &bytes);
    let params = [ParamValue::Int64(2)];
    let mut sink = sagax_vm::MemoryRowSink::default();
    let first = [entry(&raw)];
    let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
    let mut pages = 0u64;
    let mut current: Option<crate::RowPage<'_>> = None;
    loop {
        assert!(
            !prep.record.compile_requested.load(Ordering::Acquire),
            "no request before the run ends"
        );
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
    assert!(prep.record.compile_requested.load(Ordering::Acquire));
}

#[cfg(feature = "jit")]
#[test]
fn a_single_document_call_that_holds_native_code_is_not_counted_as_an_interpreted_call() {
    let walk = [crate::KernelClass::LayoutWalk];
    let (engine, bytes, raw) = setup_with(false, crate::CompilePolicy::FirstRun, &walk);
    let mut ws = engine.workspace();
    let prep = indexed(&engine, &mut ws, &bytes);
    let params = [ParamValue::Int64(2)];
    prep.eval_single_doc(&mut ws, &params, &entry(&raw))
        .unwrap();
    while engine.run_job() {}
    assert!(prep.has_native_code());
    let before = prep.record.counts.kernel_calls.load(Ordering::Relaxed);
    let sampled = prep.record.counts.sampled_calls.load(Ordering::Relaxed);
    for _ in 0..20 {
        prep.eval_single_doc(&mut ws, &params, &entry(&raw))
            .unwrap();
    }
    let counts = &prep.record.counts;
    assert_eq!(counts.kernel_calls.load(Ordering::Relaxed), before);
    assert_eq!(counts.sampled_calls.load(Ordering::Relaxed), sampled);
}

#[cfg(feature = "jit")]
#[test]
fn a_single_document_request_of_a_plan_with_code_makes_native_calls() {
    let walk = [crate::KernelClass::LayoutWalk];
    let (engine, bytes, raw) = setup_with(false, crate::CompilePolicy::FirstRun, &walk);
    let mut ws = engine.workspace();
    let prep = indexed(&engine, &mut ws, &bytes);
    let params = [ParamValue::Int64(2)];
    let interpreted = prep
        .eval_single_doc(&mut ws, &params, &entry(&raw))
        .unwrap();
    assert_eq!(ws.scratch.as_ref().map(|s| s.native_calls()), Some(0));
    while engine.run_job() {}
    assert!(
        prep.has_native_code(),
        "the first run asked and the job compiled the walk"
    );
    let native = prep
        .eval_single_doc(&mut ws, &params, &entry(&raw))
        .unwrap();
    assert_eq!(
        native, interpreted,
        "the generated walk answers as the interpreter does"
    );
    let calls = ws.scratch.as_ref().map(|s| s.native_calls());
    assert!(calls.is_some_and(|c| c >= 1), "native calls: {calls:?}");
    // A row the predicate rejects is rejected the same way through the walk.
    let none = [ParamValue::Int64(100)];
    assert!(!prep.eval_single_doc(&mut ws, &none, &entry(&raw)).unwrap());
}
