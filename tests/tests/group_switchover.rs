//! The aggregate on the group table equals the reference evaluator, order and first keys
//! included, for every key shape, every aggregate with and without a FILTER, an empty ungrouped
//! input, a budget that forces a spill, and a finalize resumed with a small budget.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use sagax::{
    AggSpec, AggregateKind, BinaryOp, CacheConfig, CollectionId, Engine, Expr, FieldId,
    MemoryRowSink, MemorySpillStore, PlanNode, PlanSpec, ResumeInput, SpillHandle, SpillStore,
    Step,
};

/// A spill store that counts the bytes written.
#[derive(Default)]
struct CountingSpill {
    inner: MemorySpillStore,
    written: AtomicU64,
}

impl SpillStore for CountingSpill {
    fn create_spill(&self) -> sagax::Result<SpillHandle> {
        self.inner.create_spill()
    }

    fn write_spill(&self, handle: SpillHandle, bytes: &[u8]) -> sagax::Result<()> {
        self.written.fetch_add(bytes.len() as u64, Ordering::SeqCst);
        self.inner.write_spill(handle, bytes)
    }

    fn read_spill(
        &self,
        handle: SpillHandle,
        offset: u64,
        max_len: usize,
    ) -> sagax::Result<Vec<u8>> {
        self.inner.read_spill(handle, offset, max_len)
    }

    fn drop_spill(&self, handle: SpillHandle) {
        self.inner.drop_spill(handle);
    }
}

fn engine(fx: &common::TestFixture, budget: usize, spill: Arc<CountingSpill>) -> Engine {
    Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .spill_store(spill as Arc<dyn SpillStore>)
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .soft_spill_budget(budget)
        .build()
        .unwrap()
}

/// The users' id (column 0), age (1), score (2), active (3) and region (4).
fn scan() -> PlanNode {
    PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(1), FieldId(2), FieldId(3), FieldId(4), FieldId(5)],
        reverse: false,
        include_meta: false,
    }
}

fn agg(kind: AggregateKind, col: Option<u16>, filter: Option<Expr>) -> AggSpec {
    AggSpec {
        kind,
        expr: col.map(Expr::Column),
        filter,
    }
}

fn aggregate(group_by: Vec<Expr>, aggs: Vec<AggSpec>) -> PlanSpec {
    PlanSpec {
        param_types: vec![],
        root: PlanNode::Aggregate {
            input: Box::new(scan()),
            group_by,
            aggs,
            keep_group_members: false,
        },
    }
}

/// Every aggregate over the age, score and region columns, the second Count and the Sum taking
/// only the active users.
fn all_aggs() -> Vec<AggSpec> {
    let active = || Some(Expr::Column(3));
    vec![
        agg(AggregateKind::Count, None, None),
        agg(AggregateKind::Count, Some(1), None),
        agg(AggregateKind::CountDistinct, Some(1), None),
        agg(AggregateKind::Sum, Some(1), None),
        agg(AggregateKind::Sum, Some(2), None),
        agg(AggregateKind::Avg, Some(2), None),
        agg(AggregateKind::Min, Some(1), None),
        agg(AggregateKind::Max, Some(2), None),
        agg(AggregateKind::Min, Some(4), None),
        agg(AggregateKind::Max, Some(4), None),
        agg(AggregateKind::Count, Some(1), active()),
        agg(AggregateKind::Sum, Some(1), active()),
    ]
}

fn run(eng: &Engine, spec: &PlanSpec, fx: &common::TestFixture) -> Vec<Vec<sagax::ScalarValue>> {
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(spec);
    common::drive_engine(eng, &mut ws, &bytes, &[], fx, 64)
}

fn reference(spec: &PlanSpec, fx: &common::TestFixture) -> Vec<Vec<sagax::ScalarValue>> {
    sagax::ReferenceEvaluator::new(&*fx.dialect, &fx.host())
        .eval(spec, &[], None)
        .unwrap()
}

#[test]
fn every_key_shape_and_aggregate_equals_the_reference_in_arrival_order() {
    let fx = common::TestFixture::build(3000);
    let eng = engine(&fx, 64 << 20, Arc::new(CountingSpill::default()));
    let shapes: Vec<(&str, Vec<Expr>)> = vec![
        ("ungrouped", vec![]),
        ("int key with nulls", vec![Expr::Column(1)]),
        ("float key with negative zero", vec![Expr::Column(2)]),
        ("bool key", vec![Expr::Column(3)]),
        ("string key", vec![Expr::Column(4)]),
        ("int and string key", vec![Expr::Column(1), Expr::Column(4)]),
        ("unique int key", vec![Expr::Column(0)]),
        (
            "computed key",
            vec![Expr::Binary {
                op: BinaryOp::Add,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Column(1)),
            }],
        ),
    ];
    for (name, group_by) in shapes {
        let spec = aggregate(group_by, all_aggs());
        assert_eq!(run(&eng, &spec, &fx), reference(&spec, &fx), "{name}");
    }
}

#[test]
fn an_ungrouped_aggregate_over_no_input_emits_its_one_row() {
    let fx = common::TestFixture::build(0);
    let eng = engine(&fx, 64 << 20, Arc::new(CountingSpill::default()));
    let spec = aggregate(vec![], all_aggs());
    let got = run(&eng, &spec, &fx);
    assert_eq!(got.len(), 1);
    assert_eq!(got, reference(&spec, &fx));
    let grouped = aggregate(vec![Expr::Column(4)], all_aggs());
    assert!(run(&eng, &grouped, &fx).is_empty());
}

#[test]
fn a_budget_that_forces_a_spill_keeps_the_reference_order() {
    let fx = common::TestFixture::build(120_000);
    let spill = Arc::new(CountingSpill::default());
    let eng = engine(&fx, 1 << 20, Arc::clone(&spill));
    let spec = aggregate(
        vec![Expr::Column(0)],
        vec![
            agg(AggregateKind::Count, None, None),
            agg(AggregateKind::Sum, Some(1), None),
            agg(AggregateKind::Max, Some(4), None),
            agg(AggregateKind::CountDistinct, Some(1), None),
        ],
    );
    assert_eq!(run(&eng, &spec, &fx), reference(&spec, &fx));
    assert!(
        spill.written.load(Ordering::SeqCst) > 0,
        "the budget must force the table to spill"
    );
}

#[test]
fn finalize_resumed_with_a_small_budget_returns_within_budget_plus_a_chunk() {
    const BUDGET: usize = 100;
    const CHUNK: usize = 1024;
    let fx = common::TestFixture::build(6000);
    let eng = engine(&fx, 64 << 20, Arc::new(CountingSpill::default()));
    let spec = aggregate(
        vec![Expr::Column(0)],
        vec![agg(AggregateKind::Count, None, None)],
    );
    let want = reference(&spec, &fx);
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(&spec);
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
    let mut sink = MemoryRowSink::default();
    let mut inp = None;
    let (mut yields, mut most) = (0usize, 0usize);
    loop {
        let before = sink.rows.len();
        let step = run.resume(inp.take(), BUDGET, &mut sink).unwrap();
        most = most.max(sink.rows.len() - before);
        match step {
            Step::NeedPage(req) => {
                let s = (req.cursor as usize) * 500;
                let e = (s + 500).min(fx.users_rows.len());
                let rows = if s >= fx.users_rows.len() {
                    Vec::new()
                } else {
                    fx.users_rows[s..e]
                        .iter()
                        .map(|r| r[..5].to_vec())
                        .collect()
                };
                inp = Some(ResumeInput::DecodedRows {
                    rows,
                    eof: e >= fx.users_rows.len(),
                });
            }
            Step::Yield => yields += 1,
            Step::Done => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    assert!(yields > 0, "the finalize must yield");
    assert!(
        most <= BUDGET + CHUNK,
        "a call emitted {most} rows, more than the budget and a chunk"
    );
    assert_eq!(sink.rows, want);
}
