// Expected behaviour: a stage that makes several rows of one (Unnest) gives the stages after it
// chunks of at most the chunk cap, however many rows one input chunk becomes. A count and a sum,
// a sort, a hash join probe (spilled in some cases) and the plain rows match ReferenceEvaluator
// where the fan-out of one chunk crosses 1,024 rows (the chunk cap) and 65,536 rows (what a
// selection vector can address), at any chunk cap and work budget.

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    AggSpec, AggregateKind, CappedLedger, CollectionId, CollectionSchema, DataType as T,
    ExecutionKnobs, Expr, FieldId, FieldSchema, HostStepId, IndexId, JoinKind, LayoutRegistry,
    Ledger, MemoryCatalog, MemoryRowSink, MemorySpillStore, NativeHooks, NullOrder, PipelineDriver,
    PlanLowerer, PlanNode, PlanSpec, ReferenceEvaluator, ReferenceHost, Result, ResumeInput,
    RunStats, ScalarValue, SimdTable, SortDir, SortKeySpec, SourceId, StandardDialect, Step,
    UnnestMode,
};
use sagax_pbt::check_source;

const DOCS: CollectionId = CollectionId(1);
const RIGHT: CollectionId = CollectionId(2);
const PAGE: usize = 250;
const LEDGER: usize = 256 * 1024 * 1024;

type Rows = Vec<Vec<ScalarValue>>;

fn int(v: i64) -> ScalarValue {
    ScalarValue::Int64(v)
}

fn catalog() -> MemoryCatalog {
    let field = |id: u32, name: &str, data_type| FieldSchema {
        id: FieldId(id),
        name: name.to_owned(),
        data_type,
        nullable: false,
    };
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: DOCS,
        name: "docs".to_owned(),
        fields: vec![
            field(0, "id", T::Int64),
            field(1, "items", T::List(Box::new(T::Int64))),
        ],
    });
    cat.insert_collection(CollectionSchema {
        id: RIGHT,
        name: "right".to_owned(),
        fields: vec![field(0, "k", T::Int64), field(1, "v", T::Int64)],
    });
    cat
}

struct Host {
    docs: Rows,
    right: Rows,
}

impl ReferenceHost for Host {
    fn scan_collection(
        &self,
        collection: CollectionId,
        projection: &[FieldId],
        _reverse: bool,
        _include_meta: bool,
    ) -> Result<Rows> {
        let rows = if collection == DOCS {
            &self.docs
        } else {
            &self.right
        };
        Ok(rows
            .iter()
            .map(|r| projection.iter().map(|f| r[f.0 as usize].clone()).collect())
            .collect())
    }

    fn scan_index(
        &self,
        _collection: CollectionId,
        _index: IndexId,
        _key_fields: &[FieldId],
        _reverse: bool,
        _bounds: Option<(&ScalarValue, &ScalarValue)>,
        _fetch_docs: bool,
    ) -> Result<Rows> {
        Ok(Vec::new())
    }

    fn lookup_keys(
        &self,
        _collection: CollectionId,
        _keys: &[ScalarValue],
        _projection: &[FieldId],
    ) -> Result<Vec<(ScalarValue, Vec<ScalarValue>)>> {
        Ok(Vec::new())
    }

    fn host_source(&self, _source_id: SourceId) -> Result<Rows> {
        Ok(Vec::new())
    }

    fn host_step(&self, _step_id: HostStepId, rows: &[Vec<ScalarValue>]) -> Result<Rows> {
        Ok(vec![vec![]; rows.len()])
    }
}

fn scan(collection: CollectionId) -> PlanNode {
    PlanNode::Scan {
        collection,
        projection: vec![FieldId(0), FieldId(1)],
        reverse: false,
        include_meta: false,
    }
}

fn plan(root: PlanNode) -> PlanSpec {
    PlanSpec {
        param_types: Vec::new(),
        root,
    }
}

/// Documents whose lists hold `counts[i]` distinct values each, numbered from 0 across all of
/// them, and a build side holding every `stride`th of those values.
fn host(counts: &[usize], stride: usize) -> Host {
    let mut next = 0i64;
    let docs: Rows = counts
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let list = (0..n as i64).map(|k| int(next + k)).collect();
            next += n as i64;
            vec![int(i as i64), ScalarValue::List(list)]
        })
        .collect();
    let right = (0..next)
        .step_by(stride)
        .map(|v| vec![int(v), int(v * 3)])
        .collect();
    Host { docs, right }
}

/// The plans over the unnested lists: a count and a sum, a sort, the rows, and a sorted hash join
/// probe of the given kind.
fn plans(kind: JoinKind) -> Vec<(&'static str, PlanSpec)> {
    let unnest = || PlanNode::Unnest {
        input: Box::new(scan(DOCS)),
        col_idx: 1,
        mode: UnnestMode::List,
    };
    let by_item = |input| PlanNode::Sort {
        input: Box::new(input),
        keys: vec![SortKeySpec {
            expr: Expr::Column(1),
            dir: SortDir::Asc,
            nulls: NullOrder::NullsLast,
        }],
        prefix_sorted_len: 0,
    };
    vec![
        (
            "count and sum",
            plan(PlanNode::Aggregate {
                input: Box::new(unnest()),
                group_by: vec![],
                aggs: vec![
                    AggSpec {
                        kind: AggregateKind::Count,
                        expr: None,
                        filter: None,
                    },
                    AggSpec {
                        kind: AggregateKind::Sum,
                        expr: Some(Expr::Column(1)),
                        filter: None,
                    },
                ],
                keep_group_members: false,
            }),
        ),
        ("sort", plan(by_item(unnest()))),
        ("rows", plan(unnest())),
        (
            "hash join probe",
            plan(by_item(PlanNode::HashJoin {
                left: Box::new(unnest()),
                right: Box::new(scan(RIGHT)),
                left_keys: vec![Expr::Column(1)],
                right_keys: vec![Expr::Column(0)],
                on_filter: None,
                kind,
            })),
        ),
    ]
}

/// Run `plan` over `host` in `chunk_cap`-row chunks with `budget` rows per call.
fn run(
    plan: &PlanSpec,
    host: &Host,
    chunk_cap: usize,
    budget: usize,
    soft_budget: usize,
) -> std::result::Result<(Rows, RunStats), String> {
    let cat = catalog();
    let dialect = Arc::new(StandardDialect::new());
    let prog = Arc::new(PlanLowerer::lower(plan, &cat, &*dialect).map_err(|e| e.to_string())?);
    let ledger: Arc<dyn Ledger> = Arc::new(CappedLedger::new(LEDGER));
    let mut driver = PipelineDriver::new(
        prog,
        &[],
        dialect as Arc<dyn sagax::Dialect>,
        Arc::new(LayoutRegistry::new()),
        None,
        Arc::clone(&ledger),
        Arc::new(MemorySpillStore::new()),
        SimdTable::scalar(),
        ExecutionKnobs {
            chunk_cap,
            ..ExecutionKnobs::default()
        },
        NativeHooks::default(),
        soft_budget,
    )
    .map_err(|e| e.to_string())?;
    let mut sink = MemoryRowSink::new();
    let mut step = driver
        .resume(None, budget, &mut sink)
        .map_err(|e| e.to_string())?;
    loop {
        let next = match step {
            Step::NeedPage(req) => {
                let rows = if req.collection == Some(DOCS) {
                    &host.docs
                } else {
                    &host.right
                };
                let at = (req.cursor as usize * PAGE).min(rows.len());
                let end = (at + PAGE).min(rows.len());
                driver.resume(
                    Some(ResumeInput::DecodedRows {
                        rows: rows[at..end].to_vec(),
                        eof: end == rows.len(),
                    }),
                    budget,
                    &mut sink,
                )
            }
            Step::Yield => driver.resume(None, budget, &mut sink),
            Step::Done => break,
            other => return Err(format!("unexpected step {other:?}")),
        };
        step = next.map_err(|e| e.to_string())?;
    }
    let stats = driver.stats().clone();
    drop(driver);
    if ledger.used_bytes() != 0 {
        return Err(format!("ledger leaked {} bytes", ledger.used_bytes()));
    }
    Ok((sink.rows, stats))
}

/// Every plan over `host` against the reference.
fn check(
    host: &Host,
    kind: JoinKind,
    chunk_cap: usize,
    budget: usize,
    soft_budget: usize,
) -> std::result::Result<u64, String> {
    let dialect = StandardDialect::new();
    let mut spilled = 0;
    for (name, plan) in plans(kind) {
        let expected = ReferenceEvaluator::new(&dialect, host)
            .eval(&plan, &[], None)
            .map_err(|e| e.to_string())?;
        let (got, stats) = run(&plan, host, chunk_cap, budget, soft_budget)?;
        let total: usize = host
            .docs
            .iter()
            .map(|r| match &r[1] {
                ScalarValue::List(l) => l.len(),
                _ => 0,
            })
            .sum();
        if got != expected {
            return Err(format!(
                "{name} ({kind:?}) over {} docs and {total} rows, cap {chunk_cap}, budget {budget}: {} rows, want {}",
                host.docs.len(),
                got.len(),
                expected.len()
            ));
        }
        if stats.max_blocking_chunk_rows > chunk_cap as u64 {
            return Err(format!(
                "{name}: a blocking sink took a chunk of {} rows at cap {chunk_cap}",
                stats.max_blocking_chunk_rows
            ));
        }
        spilled += stats.spill_bytes;
    }
    Ok(spilled)
}

/// One document whose list is exactly at, just under and just over the chunk cap. (Unnest copies
/// the document once per value, so one list of tens of thousands of values is slow to unnest,
/// for the reference and the engine alike: the widest chunks below are made of many documents.)
#[test]
fn one_row_that_expands_past_the_chunk_cap_matches_the_reference() {
    for n in [1usize, 1023, 1024, 1025, 2048, 6_000] {
        let h = host(&[n], 7);
        check(&h, JoinKind::Inner, 1024, 256, 8 << 20).unwrap();
    }
}

/// One page of documents whose lists make a chunk of exactly 65,535, 65,536 and 65,537 rows (the
/// rows a selection vector can address) and one well past it.
#[test]
fn a_chunk_at_the_edge_of_65536_rows_matches_the_reference() {
    for total in [65_535usize, 65_536, 65_537, 90_000] {
        let mut counts = vec![280; total / 280];
        counts.push(total % 280);
        let h = host(&counts, 7);
        check(&h, JoinKind::Inner, 1024, 256, 8 << 20).unwrap();
    }
}

/// The build side is too big for the budget, so the probe of a chunk of 70,000 rows runs
/// against a spilled table.
#[test]
fn a_wide_probe_over_a_spilled_build_side_matches_the_reference() {
    let mut counts = vec![280; 250];
    counts.push(0);
    let h = host(&counts, 1);
    for kind in [JoinKind::Inner, JoinKind::Left, JoinKind::Full] {
        let spilled = check(&h, kind, 1024, 1 << 20, 256 * 1024).unwrap();
        assert!(spilled > 0, "{kind:?}: the build side spilled");
    }
}

#[test]
fn prop_fan_out_of_any_width_matches_reference() {
    check_source(&Config::default().tests(30), |g: &mut Source| {
        // The rows one input page makes: well under, over the chunk cap, or over 65,536.
        let (docs, per_doc, caps): (usize, (usize, usize), &[usize]) = match g.index(10) {
            0..=3 => (g.int(0usize..=30), (0, 20), &[1, 7, 64, 1024]),
            4..=7 => (g.int(2usize..=40), (30, 200), &[7, 64, 300, 1024]),
            _ => (g.int(150usize..=250), (300, 450), &[256, 1024]),
        };
        let counts: Vec<usize> = (0..docs).map(|_| g.int(per_doc.0..=per_doc.1)).collect();
        let h = host(&counts, g.int(1usize..=9));
        let kind = *g.pick(&[
            JoinKind::Inner,
            JoinKind::Left,
            JoinKind::Semi,
            JoinKind::Anti,
        ]);
        let chunk_cap = *g.pick(caps);
        let budget = *g.pick(&[1usize, 7, 256, 1 << 20]);
        let soft_budget = *g.pick(&[256 * 1024, 8 << 20]);
        check(&h, kind, chunk_cap, budget, soft_budget).map(|_| ())
    })
    .assert_passed();
}
