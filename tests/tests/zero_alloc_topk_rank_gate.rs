//! A warm bounded top-k over lent batches whose later batches hold no admitted row allocates the
//! same number of times for 4 batches as for 32: a rejected row costs no allocation. Each run's
//! rows are also checked against the reference evaluator.

mod common;

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;
use std::sync::Arc;

use sagax::Expr;
use sagax::{
    CacheConfig, CollectionId, CollectionSchema, ColumnBatch, ColumnBufferRef, DataType, Engine,
    FieldId, FieldSchema, MemoryCatalog, MemoryRowSink, NullOrder, ParamValue, PlanNode, PlanSpec,
    ReferenceEvaluator, ResumeInput, RowSink, ScalarValue, SinkStatus, SortDir, SortKeySpec,
    StandardDialect, Step, Workspace,
};

struct CountingAlloc;

thread_local! {
    /// Set on the thread that measures. The test harness allocates on its own thread while a
    /// test runs, so a process-wide switch would count that as the measured code's.
    static COUNTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
static ALLOC_OPS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.try_with(std::cell::Cell::get).unwrap_or(false) {
            ALLOC_OPS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

const PER: usize = 1024;
const MAX_BATCHES: usize = 32;
const LIMIT: i64 = 10;

/// Counts emitted rows without allocating.
#[derive(Default)]
struct CountSink(u64);

impl RowSink for CountSink {
    fn emit_row(&mut self, _row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.0 += 1;
        Ok(SinkStatus::Ok)
    }
}

fn plan() -> PlanNode {
    PlanNode::TopK {
        input: Box::new(PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(1), FieldId(2)],
            reverse: false,
            include_meta: false,
        }),
        keys: vec![SortKeySpec {
            expr: Expr::Column(0),
            dir: SortDir::Asc,
            nulls: NullOrder::NullsFirst,
        }],
        limit_param: 0,
        offset_param: 1,
    }
}

/// The first batch holds the smallest keys; every later batch holds keys worse than all of them.
fn keys(batches: usize) -> Vec<i64> {
    (0..batches * PER)
        .map(|i| {
            if i < PER {
                (i % 100) as i64
            } else {
                100_000 + i as i64
            }
        })
        .collect()
}

fn run_once(
    engine: &Engine,
    ws: &mut Workspace,
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
    batches: usize,
    sink: &mut dyn RowSink,
    count: bool,
) -> u64 {
    let ks = keys(batches);
    let ids: Vec<i64> = (0..(batches * PER) as i64).collect();
    let cols: Vec<_> = (0..batches)
        .map(|b| {
            let (lo, hi) = (b * PER, (b + 1) * PER);
            [
                (
                    FieldId(1),
                    ColumnBufferRef::Int64 {
                        values: &ks[lo..hi],
                        validity: &[],
                    },
                ),
                (
                    FieldId(2),
                    ColumnBufferRef::Int64 {
                        values: &ids[lo..hi],
                        validity: &[],
                    },
                ),
            ]
        })
        .collect();
    let pb = ws.plan_builder(&spec.param_types).unwrap();
    let _ = pb.finish_node(&spec.root).unwrap();
    let prepared = engine.prepare_workspace(ws).unwrap();
    let mut run = prepared.start_in_workspace(ws, params).unwrap();
    let mut fed = 0usize;
    let mut inp = None;
    ALLOC_OPS.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(count));
    loop {
        match run.resume(inp.take(), 1 << 20, sink).unwrap() {
            Step::NeedPage(_) if fed < batches => {
                inp = Some(ResumeInput::Batch(ColumnBatch {
                    columns: &cols[fed],
                    len: PER,
                }));
                fed += 1;
            }
            Step::NeedPage(_) => {
                inp = Some(ResumeInput::DecodedRows {
                    rows: Vec::new(),
                    eof: true,
                });
            }
            Step::Yield => {}
            Step::Done => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    COUNTING.with(|c| c.set(false));
    run.recycle_into(ws);
    ALLOC_OPS.load(Ordering::SeqCst)
}

#[test]
fn warm_topk_rejection_allocations_do_not_grow_with_batches() {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "T".to_owned(),
        fields: [1u32, 2]
            .into_iter()
            .map(|i| FieldSchema {
                id: FieldId(i),
                name: format!("c{i}"),
                data_type: DataType::Int64,
                nullable: false,
            })
            .collect(),
    });
    let engine = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let spec = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: plan(),
    };
    let params = [ParamValue::Int64(LIMIT), ParamValue::Int64(0)];
    let mut ws = engine.workspace();

    // Rows against the reference evaluator.
    for batches in [4usize, MAX_BATCHES] {
        let mut host = common::FixtureHost::default();
        host.col_schemas
            .insert(CollectionId(1), vec![FieldId(1), FieldId(2)]);
        host.collections.insert(
            CollectionId(1),
            keys(batches)
                .into_iter()
                .enumerate()
                .map(|(i, k)| vec![ScalarValue::Int64(k), ScalarValue::Int64(i as i64)])
                .collect(),
        );
        let want = ReferenceEvaluator::new(&StandardDialect::new(), &host)
            .eval(&spec, &params, None)
            .unwrap();
        let mut got = MemoryRowSink::default();
        run_once(&engine, &mut ws, &spec, &params, batches, &mut got, false);
        assert_eq!(got.rows, want, "{batches} batches");
    }

    let mut sink = CountSink::default();
    for _ in 0..3 {
        run_once(
            &engine,
            &mut ws,
            &spec,
            &params,
            MAX_BATCHES,
            &mut sink,
            false,
        );
    }
    let few = run_once(&engine, &mut ws, &spec, &params, 4, &mut sink, true);
    let many = run_once(
        &engine,
        &mut ws,
        &spec,
        &params,
        MAX_BATCHES,
        &mut sink,
        true,
    );
    eprintln!("top-k allocation ops: 4 batches = {few}, 32 batches = {many}");
    assert_eq!(few, many, "allocations must not grow with rejected batches");
}
