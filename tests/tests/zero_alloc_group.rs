//! A warm grouped or ungrouped aggregate allocates the same for 4 pages as for 32, for DFV1 pages
//! of 256 documents and for lent column batches, and asks the ledger the same number of times:
//! neither grows with the rows read. Keys of Int64, a 40 byte String and both, an aggregate
//! filter (an evaluated column), Count, Sum, Avg, Min, Max (String Min and Max included) and
//! Count Distinct.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;
use std::sync::Arc;

use sagax::{
    AggSpec, AggregateKind, BinaryOp, CacheConfig, CollectionId, CollectionSchema, ColumnBatch,
    ColumnBufferRef, DataType, Engine, Expr, FieldEncoding, FieldId, FieldSchema, LayoutEncoder,
    LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec, Ledger, MemoryCatalog,
    ParamValue, PlanNode, ResumeInput, RowEntry, RowPage, RowSink, ScalarValue, SinkStatus,
    StandardDialect, Step, UnlimitedLedger,
};

struct CountingAlloc;

thread_local! {
    /// Set on the thread that measures. The test harness allocates on its own thread while a
    /// test runs, so a process-wide switch would count that as the measured code's.
    static COUNTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
static ALLOC_OPS: AtomicU64 = AtomicU64::new(0);
/// The counter is global, so the tests of this binary run one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

/// A ledger that counts the reservations asked of it.
struct CountingLedger {
    inner: UnlimitedLedger,
    reserves: AtomicU64,
}

impl Ledger for CountingLedger {
    fn try_reserve(&self, bytes: usize) -> sagax::Result<()> {
        self.reserves.fetch_add(1, Ordering::SeqCst);
        self.inner.try_reserve(bytes)
    }

    fn release(&self, bytes: usize) {
        self.inner.release(bytes);
    }

    fn used_bytes(&self) -> usize {
        self.inner.used_bytes()
    }
}

#[derive(Default)]
struct RowCount {
    rows: u64,
}

impl RowSink for RowCount {
    fn emit_row(&mut self, _row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows += 1;
        Ok(SinkStatus::Ok)
    }
}

const PAGE_DOCS: usize = 256;
const COLL: CollectionId = CollectionId(1);
const FIELDS: usize = 10;

fn ty(i: usize) -> DataType {
    if i == 1 || i == 5 {
        DataType::String
    } else {
        DataType::Int64
    }
}

/// Field 0: `doc % 100`; 1: a short string of 50 values; 5: a 40 byte string of 70 values;
/// every other: the document number.
fn value(i: usize, doc: usize) -> ScalarValue {
    match i {
        0 => ScalarValue::Int64((doc % 100) as i64),
        1 => ScalarValue::String(format!("g{:03}", doc % 50)),
        5 => ScalarValue::String(format!("{:0>40}", doc % 70)),
        _ => ScalarValue::Int64(doc as i64),
    }
}

fn layout() -> LayoutSpec {
    LayoutSpec {
        id: LayoutId::CollectionValue(COLL),
        encoding: LayoutEncoding::DefraDfv1((0..FIELDS).map(|i| format!("f{i}")).collect()),
        fields: (0..FIELDS)
            .map(|i| LayoutField {
                field_id: FieldId(i as u32),
                wire_tag: i as u32 + 1,
                data_type: ty(i),
                encoding: FieldEncoding::DefraCborScalar,
            })
            .collect(),
    }
}

fn agg(kind: AggregateKind, col: Option<u16>) -> AggSpec {
    AggSpec {
        kind,
        expr: col.map(Expr::Column),
        filter: None,
    }
}

/// The columns of the scan: 0 `doc % 100`, 1 the short string, 2 the 40 byte string, 3 the
/// document number.
fn aggregate(group_by: Vec<Expr>, aggs: Vec<AggSpec>) -> PlanNode {
    PlanNode::Aggregate {
        input: Box::new(PlanNode::Scan {
            collection: COLL,
            projection: vec![FieldId(0), FieldId(1), FieldId(5), FieldId(2)],
            reverse: false,
            include_meta: false,
        }),
        group_by,
        aggs,
        keep_group_members: false,
    }
}

fn numeric_aggs() -> Vec<AggSpec> {
    vec![
        agg(AggregateKind::Count, None),
        agg(AggregateKind::Sum, Some(3)),
        agg(AggregateKind::Avg, Some(3)),
        agg(AggregateKind::Min, Some(3)),
        agg(AggregateKind::Max, Some(3)),
    ]
}

fn shapes() -> Vec<(&'static str, PlanNode)> {
    let mut string_aggs = numeric_aggs();
    string_aggs.push(agg(AggregateKind::Min, Some(2)));
    string_aggs.push(agg(AggregateKind::Max, Some(2)));
    string_aggs.push(agg(AggregateKind::CountDistinct, Some(1)));
    let filtered = vec![
        agg(AggregateKind::Count, None),
        AggSpec {
            kind: AggregateKind::Sum,
            expr: Some(Expr::Column(3)),
            filter: Some(Expr::Binary {
                op: BinaryOp::Lt,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }),
        },
    ];
    vec![
        ("int key", aggregate(vec![Expr::Column(0)], numeric_aggs())),
        (
            "string40 key",
            aggregate(vec![Expr::Column(2)], string_aggs),
        ),
        (
            "int and string40 key",
            aggregate(
                vec![Expr::Column(0), Expr::Column(2)],
                vec![
                    agg(AggregateKind::Count, None),
                    agg(AggregateKind::Sum, Some(3)),
                ],
            ),
        ),
        ("filtered", aggregate(vec![Expr::Column(1)], filtered)),
        (
            "ungrouped",
            aggregate(
                vec![],
                vec![
                    agg(AggregateKind::Count, None),
                    agg(AggregateKind::Sum, Some(3)),
                    agg(AggregateKind::Avg, Some(3)),
                    agg(AggregateKind::Min, Some(2)),
                    agg(AggregateKind::Max, Some(2)),
                    agg(AggregateKind::CountDistinct, Some(0)),
                ],
            ),
        ),
    ]
}

fn dfv_engine(ledger: Arc<dyn Ledger>) -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: COLL,
        name: "Docs".to_owned(),
        fields: (0..FIELDS)
            .map(|i| FieldSchema {
                id: FieldId(i as u32),
                name: format!("f{i}"),
                data_type: ty(i),
                nullable: true,
            })
            .collect(),
    });
    let mut reg = LayoutRegistry::new();
    reg.register(layout());
    Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(reg))
        .ledger(ledger)
        .cache(
            CacheConfig::memory()
                .max_memory(8 << 20)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap()
}

/// Run `root` over `pages` DFV pages of 256 documents, returning the allocations it made when
/// `count` is set, and the rows it emitted.
fn run_pages(
    engine: &Engine,
    ws: &mut sagax::Workspace,
    root: &PlanNode,
    entries: &[RowEntry<'_>],
    pages: usize,
    count: bool,
) -> (u64, u64) {
    let params = [ParamValue::Int64(50)];
    let pb = ws.plan_builder(&[DataType::Int64]).unwrap();
    let _ = pb.finish_node(root).unwrap();
    let prepared = engine.prepare_workspace(ws).unwrap();
    let mut run = prepared.start_in_workspace(ws, &params).unwrap();
    let mut sink = RowCount::default();
    let mut fed = 0usize;
    let mut page: Option<RowPage<'_>> = None;
    ALLOC_OPS.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(count));
    loop {
        match run
            .resume(page.map(ResumeInput::Page), 1 << 20, &mut sink)
            .unwrap()
        {
            Step::NeedPage(_) => {
                let e: &[RowEntry<'_>] = if fed < pages { entries } else { &[] };
                fed += 1;
                page = Some(RowPage {
                    page_id: fed as u64,
                    entries: e,
                });
            }
            Step::Yield => {}
            Step::Done => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    COUNTING.with(|c| c.set(false));
    run.recycle_into(ws);
    (ALLOC_OPS.load(Ordering::SeqCst), sink.rows)
}

fn encoded_docs() -> Vec<Vec<u8>> {
    let spec = layout();
    (0..PAGE_DOCS)
        .map(|doc| {
            let vals: Vec<ScalarValue> = (0..FIELDS).map(|i| value(i, doc)).collect();
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&spec, &vals, &mut raw).unwrap();
            raw
        })
        .collect()
}

#[test]
fn warm_aggregate_over_row_pages_allocates_and_reserves_the_same_for_4_and_32_pages() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let raw = encoded_docs();
    let entries: Vec<RowEntry<'_>> = raw
        .iter()
        .enumerate()
        .map(|(i, r)| RowEntry {
            key: &[],
            value: r,
            doc_id: None,
            deleted: false,
            version: i as u64 + 1,
        })
        .collect();
    for (name, root) in shapes() {
        let ledger = Arc::new(CountingLedger {
            inner: UnlimitedLedger::new(),
            reserves: AtomicU64::new(0),
        });
        let engine = dfv_engine(Arc::clone(&ledger) as Arc<dyn Ledger>);
        let mut ws = engine.workspace();
        for _ in 0..5 {
            run_pages(&engine, &mut ws, &root, &entries, 32, false);
        }
        let before = ledger.reserves.load(Ordering::SeqCst);
        let (few, rows_few) = run_pages(&engine, &mut ws, &root, &entries, 4, true);
        let mid = ledger.reserves.load(Ordering::SeqCst);
        let (many, rows_many) = run_pages(&engine, &mut ws, &root, &entries, 32, true);
        let after = ledger.reserves.load(Ordering::SeqCst);
        eprintln!(
            "{name}: allocations 4 pages = {few}, 32 pages = {many}; reservations {} and {}",
            mid - before,
            after - mid
        );
        assert!(
            rows_few > 0 && rows_few == rows_many,
            "{name}: the groups come out"
        );
        assert_eq!(few, many, "{name}: allocations must not grow with pages");
        assert_eq!(
            mid - before,
            after - mid,
            "{name}: ledger reservations must not grow with pages"
        );
    }
}

fn batch_engine() -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: COLL,
        name: "Batch".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(1),
                name: "k".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(2),
                name: "v".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(3),
                name: "f".to_owned(),
                data_type: DataType::Float64,
                nullable: false,
            },
        ],
    });
    Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .cache(
            CacheConfig::memory()
                .max_memory(4 << 20)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap()
}

#[test]
fn warm_aggregate_over_lent_batches_allocates_the_same_for_4_and_32_batches() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let engine = batch_engine();
    let root = PlanNode::Aggregate {
        input: Box::new(PlanNode::Scan {
            collection: COLL,
            projection: vec![FieldId(1), FieldId(2), FieldId(3)],
            reverse: false,
            include_meta: false,
        }),
        group_by: vec![Expr::Column(0)],
        aggs: vec![
            agg(AggregateKind::Count, None),
            agg(AggregateKind::Sum, Some(1)),
            agg(AggregateKind::Avg, Some(2)),
            agg(AggregateKind::Min, Some(1)),
            agg(AggregateKind::Max, Some(2)),
        ],
        keep_group_members: false,
    };
    let keys: Vec<i64> = (0..1000).map(|i| i % 250).collect();
    let vals: Vec<i64> = (0..1000).collect();
    let floats: Vec<f64> = (0..1000).map(|i| f64::from(i) * 0.5).collect();
    let cols = [
        (
            FieldId(1),
            ColumnBufferRef::Int64 {
                values: &keys,
                validity: &[],
            },
        ),
        (
            FieldId(2),
            ColumnBufferRef::Int64 {
                values: &vals,
                validity: &[],
            },
        ),
        (
            FieldId(3),
            ColumnBufferRef::Float64 {
                values: &floats,
                validity: &[],
            },
        ),
    ];
    let mut ws = engine.workspace();
    let mut once = |batches: usize, count: bool| -> u64 {
        let pb = ws.plan_builder(&[]).unwrap();
        let _ = pb.finish_node(&root).unwrap();
        let prepared = engine.prepare_workspace(&mut ws).unwrap();
        let mut run = prepared.start_in_workspace(&mut ws, &[]).unwrap();
        let mut sink = RowCount::default();
        let mut fed = 0usize;
        let mut inp = None;
        ALLOC_OPS.store(0, Ordering::SeqCst);
        COUNTING.with(|c| c.set(count));
        loop {
            match run.resume(inp.take(), 1 << 20, &mut sink).unwrap() {
                Step::NeedPage(_) => {
                    inp = Some(if fed < batches {
                        ResumeInput::Batch(ColumnBatch {
                            columns: &cols,
                            len: 1000,
                        })
                    } else {
                        ResumeInput::DecodedRows {
                            rows: Vec::new(),
                            eof: true,
                        }
                    });
                    fed += 1;
                }
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        COUNTING.with(|c| c.set(false));
        run.recycle_into(&mut ws);
        assert_eq!(sink.rows, 250, "one row per group");
        ALLOC_OPS.load(Ordering::SeqCst)
    };
    for _ in 0..5 {
        once(32, false);
    }
    let few = once(4, true);
    let many = once(32, true);
    eprintln!("lent batches: 4 batches = {few}, 32 batches = {many}");
    assert_eq!(few, many, "allocations must not grow with batches");
}
