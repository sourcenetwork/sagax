// Expected behaviour: master plan 2.4 (a call is bounded by a work budget in rows). Rows read
// back from a sort run, a group table or an output buffer are charged to the budget when they are
// taken, a sink `Full` resumes the drain at the row after it, and the output equals the reference.

use std::sync::Arc;

use sagax::{
    AggSpec, AggregateKind, CappedLedger, CollectionId, DataType, ExecutionKnobs, Expr, FieldId,
    MemorySpillStore, NativeHooks, NullOrder, ParamValue, PipelineDriver, PlanLowerer, PlanNode,
    PlanSpec, ReferenceEvaluator, Result, ResumeInput, RowEntry, RowPage, RowSink, ScalarValue,
    SimdTable, SinkStatus, SortDir, SortKeySpec, StandardDialect, Step,
};
use sagax_pbt::{SampleHost, sample_catalog};

/// Sink that answers `Full` once, after its `full_at`-th row.
struct OnceFullSink {
    rows: Vec<Vec<ScalarValue>>,
    full_at: Option<usize>,
}

impl RowSink for OnceFullSink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        self.rows.push(row.to_vec());
        if self.full_at == Some(self.rows.len()) {
            return Ok(SinkStatus::Full);
        }
        Ok(SinkStatus::Ok)
    }
}

/// `n` rows with distinct ids and distinct ages in a scrambled order.
fn host(n: i64) -> SampleHost {
    SampleHost::new(
        (0..n)
            .map(|i| {
                vec![
                    ScalarValue::String(format!("d{i:03}")),
                    ScalarValue::Int64((i * 37) % n),
                    ScalarValue::Float64(i as f64),
                    ScalarValue::Bool(true),
                ]
            })
            .collect(),
    )
}

fn scan() -> PlanNode {
    PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(0), FieldId(1)],
        reverse: false,
        include_meta: false,
    }
}

fn sort_plan() -> PlanSpec {
    PlanSpec {
        param_types: Vec::new(),
        root: PlanNode::Sort {
            input: Box::new(scan()),
            keys: vec![SortKeySpec {
                expr: Expr::Column(1),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsFirst,
            }],
            prefix_sorted_len: 0,
        },
    }
}

/// Sorted by age with no limit and an `offset` parameter: the merge drops the offset rows.
fn topk_offset_plan() -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::TopK {
            input: Box::new(scan()),
            keys: vec![SortKeySpec {
                expr: Expr::Column(1),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsFirst,
            }],
            limit_param: 0,
            offset_param: 1,
        },
    }
}

fn group_plan() -> PlanSpec {
    PlanSpec {
        param_types: Vec::new(),
        root: PlanNode::Aggregate {
            input: Box::new(scan()),
            group_by: vec![Expr::Column(0)],
            aggs: vec![AggSpec {
                kind: AggregateKind::Sum,
                expr: Some(Expr::Column(1)),
                filter: None,
            }],
            keep_group_members: false,
        },
    }
}

/// Run `plan` over `host` as one page, giving the call that carries the page `1000` rows of
/// budget and every other call `budget`. Returns the rows each call emitted, in call order, and
/// the rows in total.
fn run(
    plan: &PlanSpec,
    host: &SampleHost,
    budget: usize,
    full_at: Option<usize>,
) -> (Vec<usize>, Vec<Vec<ScalarValue>>) {
    run_with(plan, &[], host, budget, full_at)
}

fn run_with(
    plan: &PlanSpec,
    params: &[ParamValue<'_>],
    host: &SampleHost,
    budget: usize,
    full_at: Option<usize>,
) -> (Vec<usize>, Vec<Vec<ScalarValue>>) {
    let dialect = StandardDialect::new();
    let prog =
        Arc::new(PlanLowerer::lower(plan, &sample_catalog(1), &dialect).expect("the plan lowers"));
    let mut d = PipelineDriver::new(
        prog,
        params,
        Arc::new(StandardDialect::new()),
        host.registry(),
        None,
        Arc::new(CappedLedger::new(8 * 1024 * 1024)),
        Arc::new(MemorySpillStore::new()),
        SimdTable::scalar(),
        ExecutionKnobs {
            chunk_cap: 4,
            ..ExecutionKnobs::default()
        },
        NativeHooks::default(),
        65536,
    )
    .expect("the driver builds");
    let all: Vec<RowEntry<'_>> = host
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
    let page = RowPage {
        page_id: 1,
        entries: &all,
    };
    let mut sink = OnceFullSink {
        rows: Vec::new(),
        full_at,
    };
    let mut per_call = Vec::new();
    let mut input = None;
    for _ in 0..10_000 {
        let before = sink.rows.len();
        let b = if matches!(input, Some(ResumeInput::Page(_))) {
            1000
        } else {
            budget
        };
        let step = d.resume(input.take(), b, &mut sink).expect("resume");
        per_call.push(sink.rows.len() - before);
        match step {
            Step::NeedPage(req) if req.cursor == 0 => input = Some(ResumeInput::Page(page)),
            Step::NeedPage(_) => {
                input = Some(ResumeInput::DecodedRows {
                    rows: Vec::new(),
                    eof: true,
                });
            }
            Step::Yield => {}
            Step::Done => return (per_call, sink.rows),
            other => panic!("unexpected step {other:?}"),
        }
    }
    panic!("run did not finish");
}

fn reference(plan: &PlanSpec, host: &SampleHost) -> Vec<Vec<ScalarValue>> {
    reference_with(plan, &[], host)
}

fn reference_with(
    plan: &PlanSpec,
    params: &[ParamValue<'_>],
    host: &SampleHost,
) -> Vec<Vec<ScalarValue>> {
    ReferenceEvaluator::new(&StandardDialect::new(), host)
        .eval(plan, params, None)
        .expect("the reference evaluates")
}

fn key(row: &[ScalarValue]) -> String {
    format!("{:?}", row[0])
}

/// Calls that read rows back from the sort or group state and emitted none: the drain took at
/// most the budget of rows per call.
fn drain_calls_before_output(per_call: &[usize]) -> usize {
    per_call.iter().skip(2).take_while(|&&n| n == 0).count()
}

#[test]
fn the_sort_merge_drain_is_charged_and_resumes_where_it_stopped() {
    let host = host(100);
    let (per_call, rows) = run(&sort_plan(), &host, 10, None);
    assert_eq!(rows, reference(&sort_plan(), &host));
    assert!(
        drain_calls_before_output(&per_call) >= 10,
        "100 rows read at 10 a call need 10 calls: {per_call:?}"
    );
}

#[test]
fn the_group_finalize_drain_is_charged_and_resumes_where_it_stopped() {
    let host = host(100);
    let (per_call, mut rows) = run(&group_plan(), &host, 10, None);
    let mut want = reference(&group_plan(), &host);
    rows.sort_by_key(|r| key(r));
    want.sort_by_key(|r| key(r));
    assert_eq!(rows, want);
    assert!(
        drain_calls_before_output(&per_call) >= 10,
        "100 groups read at 10 a call need 10 calls: {per_call:?}"
    );
}

#[test]
fn the_buffer_drain_charges_a_chunk_once_and_resumes_after_a_full_sink() {
    let host = host(32);
    let (per_call, rows) = run(&sort_plan(), &host, 8, Some(2));
    assert_eq!(rows, reference(&sort_plan(), &host));
    // Budget 8, chunk 4: two chunks a call. The call after the `Full` finishes the two rows of
    // the chunk it already paid for, then pays for two more.
    let emitting: Vec<usize> = per_call.into_iter().filter(|&n| n > 0).collect();
    assert_eq!(emitting, [2, 10, 8, 8, 4]);
}

/// Rows the first call that emits anything emitted: the call that finished the merge.
fn first_emitting(per_call: &[usize]) -> usize {
    per_call.iter().copied().find(|&n| n > 0).unwrap_or(0)
}

#[test]
fn the_call_that_finishes_a_merge_pays_for_the_rows_it_read() {
    let host = host(95);
    let (per_call, rows) = run(&sort_plan(), &host, 10, None);
    assert_eq!(rows, reference(&sort_plan(), &host));
    // The last merge call reads 5 rows and leaves 5 of budget: two chunks of 4.
    assert_eq!(first_emitting(&per_call), 8, "{per_call:?}");
}

#[test]
fn rows_skipped_by_an_offset_are_charged_as_read() {
    let host = host(99);
    let params = [ParamValue::Int64(-1), ParamValue::Int64(94)];
    let (per_call, rows) = run_with(&topk_offset_plan(), &params, &host, 10, None);
    assert_eq!(rows, reference_with(&topk_offset_plan(), &params, &host));
    // The finishing call reads 9 rows (4 skipped, 5 kept) and leaves 1 of budget: one chunk.
    assert_eq!(first_emitting(&per_call), 4, "{per_call:?}");
}
