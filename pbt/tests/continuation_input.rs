// Continuation inside an input, cases an input swap or the run start can break: a different page
// at the same address, a reused batch column array, a page or batch on the first call and a sink
// `Full` on the last row after a limit. Output equals what the host's own rows give.
use std::sync::Arc;

use sagax::{
    CappedLedger, CollectionId, ColumnBatch, ExecutionKnobs, Expr, FieldId, MemoryRowSink,
    MemorySpillStore, NativeHooks, PipelineDriver, PlanLowerer, PlanNode, PlanSpec, Result,
    ResumeInput, RowEntry, RowPage, ScalarValue, SimdTable, StandardDialect, Step,
};
use sagax_pbt::{OwnedColumns, SampleHost, borrow_params, sample_catalog};

fn driver<'p>(
    prog: &Arc<sagax::BytecodeProgram>,
    params: &'p [sagax::ParamValue<'p>],
    host: &SampleHost,
    cap: usize,
) -> Result<PipelineDriver<'p>> {
    PipelineDriver::new(
        Arc::clone(prog),
        params,
        Arc::new(StandardDialect::new()),
        host.registry(),
        None,
        Arc::new(CappedLedger::new(8 * 1024 * 1024)),
        Arc::new(MemorySpillStore::new()),
        SimdTable::scalar(),
        ExecutionKnobs {
            chunk_cap: cap,
            ..ExecutionKnobs::default()
        },
        NativeHooks::default(),
        65536,
    )
}

fn long_rows(tag: char, n: usize) -> Vec<Vec<ScalarValue>> {
    (0..n)
        .map(|i| {
            vec![
                ScalarValue::String(format!("{tag}{tag}{tag}-long-string-value-{i:04}")),
                ScalarValue::Int64(i as i64),
                ScalarValue::Float64(i as f64),
                ScalarValue::Bool(true),
            ]
        })
        .collect()
}

fn project_plan() -> PlanSpec {
    PlanSpec {
        param_types: Vec::new(),
        root: PlanNode::Project {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
                reverse: false,
                include_meta: false,
            }),
            exprs: vec![Expr::Column(0)],
        },
    }
}

fn entries(host: &SampleHost) -> Vec<RowEntry<'_>> {
    host.encoded
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: i as u64,
        })
        .collect()
}

fn firsts(sink: &MemoryRowSink) -> Vec<String> {
    sink.rows
        .iter()
        .map(|r| match &r[0] {
            ScalarValue::String(s) => s.clone(),
            other => format!("{other:?}"),
        })
        .collect()
}

fn lower(plan: &PlanSpec) -> Arc<sagax::BytecodeProgram> {
    Arc::new(PlanLowerer::lower(plan, &sample_catalog(1), &StandardDialect::new()).expect("lower"))
}

fn rows_of(n: usize, tag: char) -> Vec<String> {
    (0..n)
        .map(|i| format!("{tag}{tag}{tag}-long-string-value-{i:04}"))
        .collect()
}

/// Finish the run: feed an end marker at a page request, pass `input` again on every other call.
fn finish<'a>(
    d: &mut PipelineDriver<'_>,
    sink: &mut MemoryRowSink,
    input: impl Fn() -> ResumeInput<'a>,
) {
    for _ in 0..200 {
        match d.resume(Some(input()), 100, sink).expect("resume") {
            Step::NeedPage(_) => {
                let end = ResumeInput::DecodedRows {
                    rows: Vec::new(),
                    eof: true,
                };
                assert!(matches!(d.resume(Some(end), 100, sink), Ok(Step::Done)));
                return;
            }
            Step::Done => return,
            _ => {}
        }
    }
    panic!("run did not finish");
}

#[test]
fn page_at_same_address_with_other_bytes_is_a_protocol_error() {
    let host_a = SampleHost::new(long_rows('A', 12));
    let host_b = SampleHost::new(long_rows('B', 12));
    let prog = lower(&project_plan());
    let mut ents: Vec<RowEntry<'_>> = entries(&host_a);
    let mut d = driver(&prog, &[], &host_a, 4).expect("driver");
    let mut sink = MemoryRowSink::with_yield_every(1);
    assert!(matches!(
        d.resume(None, 100, &mut sink),
        Ok(Step::NeedPage(_))
    ));
    let first = d.resume(
        Some(ResumeInput::Page(RowPage {
            page_id: 7,
            entries: &ents,
        })),
        100,
        &mut sink,
    );
    assert!(matches!(first, Ok(Step::Yield)));
    for (e, b) in ents.iter_mut().zip(&host_b.encoded) {
        e.value = b;
    }
    let again = d.resume(
        Some(ResumeInput::Page(RowPage {
            page_id: 7,
            entries: &ents,
        })),
        100,
        &mut sink,
    );
    assert!(
        matches!(again, Err(sagax::SagaxError::Protocol(_))),
        "{again:?}"
    );
}

#[test]
fn batch_with_swapped_column_buffers_is_a_protocol_error() {
    let a = OwnedColumns::from_rows(&long_rows('A', 12));
    let b = OwnedColumns::from_rows(&long_rows('B', 12));
    let host = SampleHost::new(long_rows('A', 1));
    let prog = lower(&project_plan());
    let mut refs = a.as_refs();
    let refs_b = b.as_refs();
    let mut d = driver(&prog, &[], &host, 4).expect("driver");
    let mut sink = MemoryRowSink::with_yield_every(1);
    assert!(matches!(
        d.resume(None, 100, &mut sink),
        Ok(Step::NeedPage(_))
    ));
    let r = d.resume(
        Some(ResumeInput::Batch(ColumnBatch {
            columns: &refs,
            len: a.len,
        })),
        100,
        &mut sink,
    );
    assert!(matches!(r, Ok(Step::Yield)));
    // The column array keeps its address while the buffers behind it change.
    refs.clone_from_slice(&refs_b);
    let r = d.resume(
        Some(ResumeInput::Batch(ColumnBatch {
            columns: &refs,
            len: a.len,
        })),
        100,
        &mut sink,
    );
    assert!(matches!(r, Err(sagax::SagaxError::Protocol(_))), "{r:?}");
    assert_eq!(firsts(&sink), rows_of(1, 'A'));
}

#[test]
fn first_call_page_runs_without_a_page_request() {
    let host = SampleHost::new(long_rows('A', 3));
    let ents = entries(&host);
    let prog = lower(&project_plan());
    let mut d = driver(&prog, &[], &host, 4).expect("driver");
    let mut sink = MemoryRowSink::new();
    finish(&mut d, &mut sink, || {
        ResumeInput::Page(RowPage {
            page_id: 1,
            entries: &ents,
        })
    });
    assert_eq!(firsts(&sink), rows_of(3, 'A'));
}

#[test]
fn first_call_batch_runs_without_a_page_request() {
    let cols = OwnedColumns::from_rows(&long_rows('A', 3));
    let refs = cols.as_refs();
    let host = SampleHost::new(long_rows('A', 1));
    let prog = lower(&project_plan());
    let mut d = driver(&prog, &[], &host, 4).expect("driver");
    let mut sink = MemoryRowSink::new();
    finish(&mut d, &mut sink, || {
        ResumeInput::Batch(ColumnBatch {
            columns: &refs,
            len: cols.len,
        })
    });
    assert_eq!(firsts(&sink), rows_of(3, 'A'));
}

fn limit_case(root: PlanNode) {
    let host = SampleHost::new(long_rows('A', 12));
    let ents = entries(&host);
    let plan = PlanSpec {
        param_types: vec![sagax::DataType::Int64, sagax::DataType::Int64],
        root,
    };
    let params = vec![ScalarValue::Int64(5), ScalarValue::Int64(0)];
    let p_refs = borrow_params(&params);
    let prog = lower(&plan);
    let mut d = driver(&prog, &p_refs, &host, 64).expect("driver");
    let mut sink = MemoryRowSink::with_yield_every(5);
    let page = RowPage {
        page_id: 1,
        entries: &ents,
    };
    assert!(matches!(
        d.resume(None, 100, &mut sink),
        Ok(Step::NeedPage(_))
    ));
    assert!(matches!(
        d.resume(Some(ResumeInput::Page(page)), 100, &mut sink),
        Ok(Step::Yield)
    ));
    let last = d.resume(Some(ResumeInput::Page(page)), 100, &mut sink);
    assert!(matches!(last, Ok(Step::Done)), "{last:?}");
    assert_eq!(firsts(&sink), rows_of(5, 'A'));
}

#[test]
fn full_on_last_row_after_limit_finishes() {
    let scan = || PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(0), FieldId(1)],
        reverse: false,
        include_meta: false,
    };
    limit_case(PlanNode::Limit {
        input: Box::new(scan()),
        limit_param: 0,
        offset_param: 1,
    });
    limit_case(PlanNode::Limit {
        input: Box::new(PlanNode::Project {
            input: Box::new(scan()),
            exprs: vec![Expr::Column(0)],
        }),
        limit_param: 0,
        offset_param: 1,
    });
}

fn key_lookup_plan() -> PlanSpec {
    PlanSpec {
        param_types: vec![sagax::DataType::String],
        root: PlanNode::KeyLookup {
            collection: CollectionId(1),
            key_param: 0,
            projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
        },
    }
}

#[test]
fn first_call_page_on_a_key_lookup_is_a_protocol_error() {
    let host = SampleHost::new(long_rows('A', 3));
    let ents = entries(&host);
    let params = vec![ScalarValue::String("k1".to_owned())];
    let p_refs = borrow_params(&params);
    let prog = lower(&key_lookup_plan());
    let mut d = driver(&prog, &p_refs, &host, 4).expect("driver");
    let mut sink = MemoryRowSink::new();
    let r = d.resume(
        Some(ResumeInput::Page(RowPage {
            page_id: 1,
            entries: &ents,
        })),
        100,
        &mut sink,
    );
    assert!(matches!(r, Err(sagax::SagaxError::Protocol(_))), "{r:?}");
    assert!(sink.rows.is_empty());
}

#[test]
fn first_call_batch_on_a_key_lookup_runs() {
    let cols = OwnedColumns::from_rows(&long_rows('A', 3));
    let refs = cols.as_refs();
    let host = SampleHost::new(long_rows('A', 1));
    let params = vec![ScalarValue::String("k1".to_owned())];
    let p_refs = borrow_params(&params);
    let prog = lower(&key_lookup_plan());
    let mut d = driver(&prog, &p_refs, &host, 4).expect("driver");
    let mut sink = MemoryRowSink::new();
    finish(&mut d, &mut sink, || {
        ResumeInput::Batch(ColumnBatch {
            columns: &refs,
            len: cols.len,
        })
    });
    assert_eq!(firsts(&sink), rows_of(3, 'A'));
}
