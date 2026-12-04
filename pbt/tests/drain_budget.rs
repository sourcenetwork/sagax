// Expected behaviour: master plan 2.4 (a call is bounded by a work budget in rows). Rows read
// back from a sort run, a group table or an output buffer are charged to the budget when they are
// taken, a sink `Full` resumes the drain at the row after it, and the output equals the reference.

use std::sync::Arc;

use sagax::{
    AggSpec, AggregateKind, BinaryOp, CappedLedger, CollectionId, DataType, ExecutionKnobs, Expr,
    FieldId, IndexId, IndexSchema, MemorySpillStore, NativeHooks, NullOrder, ParamValue,
    PipelineDriver, PlanLowerer, PlanNode, PlanSpec, ReferenceEvaluator, Result, ResumeInput,
    RowEntry, RowPage, RowSink, ScalarValue, SimdTable, SinkStatus, SortDir, SortKeySpec,
    StandardDialect, Step,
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

/// How a run feeds the driver.
#[derive(Clone, Copy)]
struct Cfg {
    /// Budget of every call, except the one that carries a page.
    budget: usize,
    full_at: Option<usize>,
    chunk_cap: usize,
    soft_spill: usize,
    /// Hand the rows over once as an owned `DecodedRows` input instead of as a page.
    owned: bool,
}

impl Cfg {
    fn new(budget: usize) -> Self {
        Self {
            budget,
            full_at: None,
            chunk_cap: 4,
            soft_spill: 65536,
            owned: false,
        }
    }
}

/// Run `plan` over `host`. With a page, the call that carries the page gets `1000` rows of budget
/// and every other call `budget`. Returns the rows each call emitted, in call order, and the
/// rows in total.
fn run(
    plan: &PlanSpec,
    host: &SampleHost,
    budget: usize,
    full_at: Option<usize>,
) -> (Vec<usize>, Vec<Vec<ScalarValue>>) {
    let cfg = Cfg {
        full_at,
        ..Cfg::new(budget)
    };
    run_with(plan, &[], host, cfg)
}

fn run_with(
    plan: &PlanSpec,
    params: &[ParamValue<'_>],
    host: &SampleHost,
    cfg: Cfg,
) -> (Vec<usize>, Vec<Vec<ScalarValue>>) {
    let dialect = StandardDialect::new();
    let mut catalog = sample_catalog(1);
    catalog.insert_index(IndexSchema {
        id: IndexId(1),
        collection: CollectionId(1),
        name: "idx_id".to_owned(),
        key_fields: vec![FieldId(0)],
        unique: true,
    });
    let prog = Arc::new(PlanLowerer::lower(plan, &catalog, &dialect).expect("the plan lowers"));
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
            chunk_cap: cfg.chunk_cap,
            ..ExecutionKnobs::default()
        },
        NativeHooks::default(),
        cfg.soft_spill,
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
        full_at: cfg.full_at,
    };
    let mut per_call = Vec::new();
    let mut input = None;
    for _ in 0..100_000 {
        let before = sink.rows.len();
        let b = if matches!(input, Some(ResumeInput::Page(_))) {
            1000
        } else {
            cfg.budget
        };
        let step = d.resume(input.take(), b, &mut sink).expect("resume");
        per_call.push(sink.rows.len() - before);
        match step {
            Step::NeedPage(req) if req.cursor == 0 && cfg.owned => {
                input = Some(ResumeInput::DecodedRows {
                    rows: host.rows.iter().map(|r| r[..2].to_vec()).collect(),
                    eof: true,
                });
            }
            Step::NeedPage(req) if req.cursor == 0 => input = Some(ResumeInput::Page(page)),
            Step::NeedPage(_) => {
                input = Some(ResumeInput::DecodedRows {
                    rows: Vec::new(),
                    eof: true,
                });
            }
            Step::NeedKeys(k) => {
                let answers = k
                    .keys
                    .iter()
                    .filter_map(|key| {
                        let row = host.rows.iter().find(|r| &r[0] == key)?;
                        Some((key.clone(), row.clone()))
                    })
                    .collect();
                input = Some(ResumeInput::Keys(answers));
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
fn the_call_that_finishes_a_group_finalize_pays_for_the_groups_it_read() {
    let host = host(95);
    let (per_call, mut rows) = run(&group_plan(), &host, 10, None);
    let mut want = reference(&group_plan(), &host);
    rows.sort_by_key(|r| key(r));
    want.sort_by_key(|r| key(r));
    assert_eq!(rows, want);
    assert_eq!(first_emitting(&per_call), 8, "{per_call:?}");
}

#[test]
fn rows_skipped_by_an_offset_are_charged_as_read() {
    let host = host(99);
    let params = [ParamValue::Int64(-1), ParamValue::Int64(94)];
    let (per_call, rows) = run_with(&topk_offset_plan(), &params, &host, Cfg::new(10));
    assert_eq!(rows, reference_with(&topk_offset_plan(), &params, &host));
    // The finishing call reads 9 rows (4 skipped, 5 kept) and leaves 1 of budget: one chunk.
    assert_eq!(first_emitting(&per_call), 4, "{per_call:?}");
}

/// A projection that swaps the two columns, so it is a real stage and not elided.
fn project_over(input: PlanNode) -> PlanSpec {
    PlanSpec {
        param_types: Vec::new(),
        root: PlanNode::Project {
            input: Box::new(input),
            exprs: vec![Expr::Column(1), Expr::Column(0)],
        },
    }
}

fn sort_node() -> PlanNode {
    match sort_plan().root {
        node @ PlanNode::Sort { .. } => node,
        other => other,
    }
}

fn group_node() -> PlanNode {
    group_plan().root
}

/// An index scan that fetches its documents: a delivered batch asks for all its keys at once.
fn index_docs_plan() -> PlanSpec {
    PlanSpec {
        param_types: Vec::new(),
        root: PlanNode::IndexScan {
            collection: CollectionId(1),
            index: IndexId(1),
            key_fields: vec![FieldId(0)],
            reverse: false,
            bound_params: None,
            fetch_docs: true,
        },
    }
}

/// An inner join on the unique id column: each probe row matches at most one build row, so a
/// call emits no more rows than it read.
fn join_plan() -> PlanSpec {
    PlanSpec {
        param_types: Vec::new(),
        root: PlanNode::HashJoin {
            left: Box::new(scan()),
            right: Box::new(scan()),
            left_keys: vec![Expr::Column(0)],
            right_keys: vec![Expr::Column(0)],
            on_filter: None,
            kind: sagax::JoinKind::Inner,
        },
    }
}

fn sorted(mut rows: Vec<Vec<ScalarValue>>) -> Vec<Vec<ScalarValue>> {
    rows.sort_by_key(|r| format!("{r:?}"));
    rows
}

/// Every call emits at most `budget + chunk_cap - 1` rows: a plan whose every admitted row emits
/// at most one row shows the work of a call through its output.
fn assert_bounded(per_call: &[usize], cfg: Cfg, what: &str) {
    let limit = cfg.budget + cfg.chunk_cap - 1;
    let most = per_call.iter().copied().max().unwrap_or(0);
    assert!(
        most <= limit,
        "{what}: a call emitted {most} rows, limit {limit} (budget {}, chunk {}): {per_call:?}",
        cfg.budget,
        cfg.chunk_cap
    );
}

#[test]
fn a_call_stays_within_budget_and_one_chunk_at_every_charge_site() {
    let host = host(300);
    let cases: Vec<(&str, PlanSpec, bool)> = vec![
        (
            "owned rows",
            PlanSpec {
                param_types: Vec::new(),
                root: scan(),
            },
            true,
        ),
        ("index docs", index_docs_plan(), true),
        ("sort", sort_plan(), true),
        ("group", group_plan(), false),
        ("project over sort", project_over(sort_node()), true),
        ("project over group", project_over(group_node()), false),
        ("spilled join", join_plan(), false),
    ];
    for (what, plan, ordered) in &cases {
        let want = reference(plan, &host);
        for budget in [1usize, 3, 10, 13, 40] {
            for chunk_cap in [1usize, 4, 7] {
                for owned in [true, false] {
                    if !owned && matches!(*what, "owned rows" | "index docs") {
                        continue;
                    }
                    let cfg = Cfg {
                        chunk_cap,
                        soft_spill: 64,
                        owned,
                        ..Cfg::new(budget)
                    };
                    let (per_call, rows) = run_with(plan, &[], &host, cfg);
                    let (got, want) = if *ordered {
                        (rows, want.clone())
                    } else {
                        (sorted(rows), sorted(want.clone()))
                    };
                    assert_eq!(got, want, "{what}");
                    // A page call carries its own budget of 1000, so only owned rows are bounded
                    // on every call.
                    if owned {
                        assert_bounded(&per_call, cfg, what);
                    }
                }
            }
        }
    }
}

#[test]
fn a_spilled_join_drain_is_charged_and_resumes_where_it_stopped() {
    let host = host(400);
    let cfg = Cfg {
        soft_spill: 64,
        owned: true,
        ..Cfg::new(10)
    };
    let (per_call, rows) = run_with(&join_plan(), &[], &host, cfg);
    assert_eq!(sorted(rows), sorted(reference(&join_plan(), &host)));
    assert_bounded(&per_call, cfg, "spilled join");
    assert!(per_call.len() >= 40, "400 rows at 10 a call: {per_call:?}");
}

#[test]
fn a_spilled_join_stopped_by_a_full_sink_mid_partition_resumes_without_loss() {
    let host = host(400);
    for k in [1, 5, 37, 120, 333] {
        let cfg = Cfg {
            soft_spill: 64,
            owned: true,
            full_at: Some(k),
            ..Cfg::new(10)
        };
        let (_, rows) = run_with(&join_plan(), &[], &host, cfg);
        assert_eq!(
            sorted(rows),
            sorted(reference(&join_plan(), &host)),
            "full_at {k}"
        );
    }
}

#[test]
fn a_buffer_feeding_later_stages_is_drained_a_chunk_at_a_time() {
    let host = host(400);
    let plan = project_over(group_node());
    let cfg = Cfg {
        owned: true,
        ..Cfg::new(10)
    };
    let (per_call, rows) = run_with(&plan, &[], &host, cfg);
    assert_eq!(sorted(rows), sorted(reference(&plan, &host)));
    assert_bounded(&per_call, cfg, "project over group");
}

#[test]
fn a_keys_answer_is_admitted_a_chunk_at_a_time() {
    let host = host(60);
    let ids: Vec<String> = (0..60).map(|i| format!("d{i:03}")).collect();
    let items: Vec<ScalarValue> = ids.iter().map(|s| ScalarValue::String(s.clone())).collect();
    let params = [ParamValue::List(&items)];
    let plan = PlanSpec {
        param_types: vec![DataType::List(Box::new(DataType::String))],
        root: PlanNode::KeyLookup {
            collection: CollectionId(1),
            key_param: 0,
            projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
        },
    };
    let cfg = Cfg::new(10);
    let (per_call, rows) = run_with(&plan, &params, &host, cfg);
    assert_eq!(rows, host.rows);
    assert_bounded(&per_call, cfg, "keys");
}

/// Like `host`, with a null age (the join key) on every 25th row.
fn host_with_null_keys(n: i64) -> SampleHost {
    SampleHost::new(
        (0..n)
            .map(|i| {
                vec![
                    ScalarValue::String(format!("d{i:03}")),
                    if i % 25 == 0 {
                        ScalarValue::Null
                    } else {
                        ScalarValue::Int64((i * 37) % n)
                    },
                    ScalarValue::Float64(i as f64),
                    ScalarValue::Bool(true),
                ]
            })
            .collect(),
    )
}

/// Outer join on age of the ids below `d200` with the ids above `d050`: rows are left over on
/// both sides, and the null keys match nothing.
fn outer_join_plan(kind: sagax::JoinKind) -> PlanSpec {
    let side = |op, param| PlanNode::Filter {
        input: Box::new(scan()),
        predicates: vec![Expr::Binary {
            op,
            left: Box::new(Expr::Column(0)),
            right: Box::new(Expr::Param(param)),
        }],
    };
    PlanSpec {
        param_types: vec![DataType::String, DataType::String],
        root: PlanNode::HashJoin {
            left: Box::new(side(BinaryOp::Lt, 0)),
            right: Box::new(side(BinaryOp::Gt, 1)),
            left_keys: vec![Expr::Column(1)],
            right_keys: vec![Expr::Column(1)],
            on_filter: None,
            kind,
        },
    }
}

#[test]
fn the_unmatched_rows_of_an_outer_join_are_admitted_a_chunk_at_a_time() {
    let host = host_with_null_keys(300);
    let params = [ParamValue::String("d200"), ParamValue::String("d050")];
    for kind in [sagax::JoinKind::Right, sagax::JoinKind::Full] {
        let plan = outer_join_plan(kind);
        let want = sorted(reference_with(&plan, &params, &host));
        for soft_spill in [64usize, 65536] {
            for (budget, chunk_cap) in [(1usize, 1usize), (3, 4), (10, 7), (10, 4)] {
                let cfg = Cfg {
                    chunk_cap,
                    soft_spill,
                    owned: true,
                    ..Cfg::new(budget)
                };
                let (per_call, rows) = run_with(&plan, &params, &host, cfg);
                assert_eq!(sorted(rows), want, "{kind:?} spill {soft_spill}");
                assert_bounded(&per_call, cfg, "outer join");
            }
        }
    }
}
