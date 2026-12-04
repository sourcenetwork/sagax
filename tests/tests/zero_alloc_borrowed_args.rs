//! Dedicated integration binary asserting that query arguments are borrowed for the whole run:
//! starting a warm run and running it allocates the same number of times for an `IN` list of 10
//! strings as for one of 1,000, whatever the sizes of the String and Bytes arguments, and that
//! the rows equal the reference evaluator's. A second test checks the dialect paths (a function
//! call and a cast of an argument): the reference's rows, and one owned copy of an argument per
//! run however many chunks it reads.
mod common;

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;
use std::sync::{Arc, Mutex};

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, ColumnBatch, ColumnBufferRef, DataChunk,
    DataType, Engine, Expr, FieldEncoding, FieldId, FieldSchema, LayoutEncoding, LayoutField,
    LayoutId, LayoutRegistry, LayoutSpec, MemoryCatalog, MemoryRowSink, ParamValue, PlanNode,
    PlanSpec, ReferenceEvaluator, ResumeInput, RowSink, ScalarValue, SinkStatus, StandardDialect,
    Step, std_func,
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

/// The counters are process-wide, so the counting tests run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const DOCS: CollectionId = CollectionId(9);
const NAME: FieldId = FieldId(3);
const BLOB: FieldId = FieldId(4);
const ROWS: usize = 1024;

#[derive(Default)]
struct ChunkSink {
    rows: u64,
}

impl RowSink for ChunkSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        let n = chunk.selection.len();
        self.rows += n as u64;
        Ok(Some(n))
    }

    fn emit_row(&mut self, _row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows += 1;
        Ok(SinkStatus::Ok)
    }
}

/// Names of the form `document-number-0007`, long enough to live outside their views.
fn name(i: usize) -> String {
    format!("document-number-{i:04}")
}

fn blob(i: usize) -> Vec<u8> {
    format!("blob-{:03}", i % 500).into_bytes()
}

fn field(id: FieldId, name: &str, ty: DataType) -> (FieldSchema, LayoutField) {
    (
        FieldSchema {
            id,
            name: name.to_owned(),
            data_type: ty.clone(),
            nullable: true,
        },
        LayoutField {
            field_id: id,
            wire_tag: id.0,
            data_type: ty,
            encoding: FieldEncoding::DefraCborScalar,
        },
    )
}

fn col(c: u16) -> Expr {
    Expr::Column(c)
}

fn bin(op: BinaryOp, l: Expr, r: Expr) -> Expr {
    Expr::Binary {
        op,
        left: Box::new(l),
        right: Box::new(r),
    }
}

fn scan() -> PlanNode {
    PlanNode::Scan {
        collection: DOCS,
        projection: vec![NAME, BLOB],
        reverse: false,
        include_meta: false,
    }
}

fn engine() -> Engine {
    let (name_schema, name_layout) = field(NAME, "name", DataType::String);
    let (blob_schema, blob_layout) = field(BLOB, "blob", DataType::Bytes);
    let layout = LayoutSpec {
        id: LayoutId::CollectionValue(DOCS),
        encoding: LayoutEncoding::DefraDfv1(vec!["name".to_owned(), "blob".to_owned()]),
        fields: vec![name_layout, blob_layout],
    };
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: DOCS,
        name: "Docs".to_owned(),
        fields: vec![name_schema, blob_schema],
    });
    let mut layouts = LayoutRegistry::new();
    layouts.register(layout);
    Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap()
}

fn reference(spec: &PlanSpec, rows: usize, params: &[ParamValue<'_>]) -> Vec<Vec<ScalarValue>> {
    let mut host = common::FixtureHost::default();
    host.col_schemas.insert(DOCS, vec![NAME, BLOB]);
    host.collections.insert(
        DOCS,
        (0..rows)
            .map(|i| vec![ScalarValue::String(name(i)), ScalarValue::Bytes(blob(i))])
            .collect(),
    );
    ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(spec, params, None)
        .unwrap()
}

/// One lent batch of `rows` rows of `name` and `blob`, fed once, then the end of input.
struct Data {
    offsets: Vec<i32>,
    bytes: Vec<u8>,
    blob_offsets: Vec<i32>,
    blob_bytes: Vec<u8>,
}

impl Data {
    fn new(rows: usize) -> Self {
        let mut d = Self {
            offsets: vec![0],
            bytes: Vec::new(),
            blob_offsets: vec![0],
            blob_bytes: Vec::new(),
        };
        for i in 0..rows {
            d.bytes.extend_from_slice(name(i).as_bytes());
            d.offsets.push(d.bytes.len() as i32);
            d.blob_bytes.extend_from_slice(&blob(i));
            d.blob_offsets.push(d.blob_bytes.len() as i32);
        }
        d
    }

    fn cols(&self) -> [(FieldId, ColumnBufferRef<'_>); 2] {
        [
            (
                NAME,
                ColumnBufferRef::Utf8 {
                    offsets: &self.offsets,
                    data: &self.bytes,
                    validity: &[],
                },
            ),
            (
                BLOB,
                ColumnBufferRef::Binary {
                    offsets: &self.blob_offsets,
                    data: &self.blob_bytes,
                    validity: &[],
                },
            ),
        ]
    }
}

/// A list of `n` names, the first `n` of a fixed stride so every size has hits and misses.
fn list(n: usize) -> Vec<ScalarValue> {
    let mut items: Vec<ScalarValue> = (0..n)
        .map(|i| ScalarValue::String(name(i * 3 % ROWS)))
        .collect();
    items.push(ScalarValue::Null);
    items
}

/// `name IN $0 AND name >= $1 AND blob >= $2`, forwarding both columns.
fn borrow_spec() -> PlanSpec {
    PlanSpec {
        param_types: vec![
            DataType::List(Box::new(DataType::String)),
            DataType::String,
            DataType::Bytes,
        ],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Filter {
                input: Box::new(scan()),
                predicates: vec![
                    Expr::InList {
                        expr: Box::new(col(0)),
                        list_param: 0,
                    },
                    bin(BinaryOp::Ge, col(0), Expr::Param(1)),
                    bin(BinaryOp::Ge, col(1), Expr::Param(2)),
                ],
            }),
            exprs: vec![col(0), col(1)],
        },
    }
}

#[test]
fn starting_and_running_with_borrowed_arguments_does_not_allocate_per_argument_size() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let engine = engine();
    let spec = borrow_spec();
    let data = Data::new(ROWS);
    let cols = data.cols();
    let long_text = "document-number-0100".repeat(50);
    let long_bytes = b"blob-100".repeat(50);

    let mut ws = engine.workspace();
    {
        let pb = ws.plan_builder(&spec.param_types).unwrap();
        let _ = pb.finish_node(&spec.root).unwrap();
    }
    let _ = engine.prepare_workspace(&mut ws).unwrap();
    while engine.run_job() {}

    let mut chunk_sink = ChunkSink::default();
    let mut mem_sink = MemoryRowSink::default();
    // The allocations of `start_in_workspace` plus the run, and the rows when `collect`.
    let mut run_once =
        |params: &[ParamValue<'_>], count: bool, collect: bool| -> (u64, Vec<Vec<ScalarValue>>) {
            let pb = ws.plan_builder(&spec.param_types).unwrap();
            let _ = pb.finish_node(&spec.root).unwrap();
            let prepared = engine.prepare_workspace(&mut ws).unwrap();
            let sink: &mut dyn RowSink = if collect {
                &mut mem_sink
            } else {
                &mut chunk_sink
            };
            ALLOC_OPS.store(0, Ordering::SeqCst);
            COUNTING.with(|c| c.set(count));
            let mut run = prepared.start_in_workspace(&mut ws, params).unwrap();
            let mut fed = false;
            let mut current: Option<ColumnBatch<'_>> = None;
            loop {
                match run
                    .resume(current.map(ResumeInput::Batch), 1 << 20, &mut *sink)
                    .unwrap()
                {
                    Step::NeedPage(_) => {
                        let len = if fed { 0 } else { ROWS };
                        fed = true;
                        current = Some(ColumnBatch {
                            columns: &cols,
                            len,
                        });
                    }
                    Step::Yield => {}
                    Step::Done => break,
                    other => panic!("unexpected {other:?}"),
                }
            }
            COUNTING.with(|c| c.set(false));
            let ops = ALLOC_OPS.load(Ordering::SeqCst);
            run.recycle_into(&mut ws);
            (ops, core::mem::take(&mut mem_sink.rows))
        };

    let small = list(10);
    let large = list(1_000);
    let cases: [(&str, Vec<ParamValue<'_>>); 4] = [
        (
            "10 items",
            vec![
                ParamValue::List(&small),
                ParamValue::String("document-number-0100"),
                ParamValue::Bytes(b"blob-100"),
            ],
        ),
        (
            "1,000 items",
            vec![
                ParamValue::List(&large),
                ParamValue::String("document-number-0100"),
                ParamValue::Bytes(b"blob-100"),
            ],
        ),
        (
            "1,000 items, long String and Bytes",
            vec![
                ParamValue::List(&large),
                ParamValue::String(&long_text[..20]),
                ParamValue::Bytes(&long_bytes[..8]),
            ],
        ),
        (
            "1,000 items, longer String and Bytes",
            vec![
                ParamValue::List(&large),
                ParamValue::String(&long_text),
                ParamValue::Bytes(&long_bytes),
            ],
        ),
    ];

    // Values first: every case equals the reference evaluator, in order.
    for (label, params) in &cases {
        let (_, got) = run_once(params, false, true);
        assert_eq!(got, reference(&spec, ROWS, params), "{label}");
    }
    assert!(!run_once(&cases[1].1, false, true).1.is_empty());

    for _ in 0..3 {
        for (_, params) in &cases {
            run_once(params, false, false);
        }
    }
    let counts: Vec<(&str, u64)> = cases
        .iter()
        .map(|(label, params)| (*label, run_once(params, true, false).0))
        .collect();
    eprintln!("allocation ops of start and run: {counts:?}");
    let first = counts[0].1;
    for (label, ops) in &counts {
        assert_eq!(
            *ops, first,
            "{label}: allocations must not grow with the size of an argument"
        );
    }
}

/// `concat(name, $0)`, `CAST($0 AS Bytes)` and `CAST($1 AS String)` over every row.
fn dialect_spec() -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::String, DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(scan()),
            exprs: vec![
                Expr::Call {
                    func: std_func::STR_CONCAT,
                    args: vec![col(0), Expr::Param(0)],
                },
                Expr::Cast {
                    expr: Box::new(Expr::Param(0)),
                    target: DataType::Bytes,
                },
                Expr::Cast {
                    expr: Box::new(Expr::Param(1)),
                    target: DataType::String,
                },
            ],
        },
    }
}

#[test]
fn dialect_paths_equal_the_reference_and_copy_an_argument_once_per_run() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let engine = engine();
    let spec = dialect_spec();
    let params = [ParamValue::String("-suffix"), ParamValue::Int64(42)];
    let data = Data::new(ROWS);
    let cols = data.cols();

    let mut ws = engine.workspace();
    {
        let pb = ws.plan_builder(&spec.param_types).unwrap();
        let _ = pb.finish_node(&spec.root).unwrap();
    }
    let _ = engine.prepare_workspace(&mut ws).unwrap();
    while engine.run_job() {}

    // `chunks` lent batches of `rows` rows each: the rows and the copies made for dialect calls.
    let mut run_batches =
        |chunks: usize, rows: usize, params: &[ParamValue<'_>]| -> (Vec<Vec<ScalarValue>>, u64) {
            let pb = ws.plan_builder(&spec.param_types).unwrap();
            let _ = pb.finish_node(&spec.root).unwrap();
            let prepared = engine.prepare_workspace(&mut ws).unwrap();
            let mut run = prepared.start_in_workspace(&mut ws, params).unwrap();
            let mut sink = MemoryRowSink::default();
            let mut fed = 0usize;
            let mut current: Option<ColumnBatch<'_>> = None;
            loop {
                match run
                    .resume(current.map(ResumeInput::Batch), 1 << 20, &mut sink)
                    .unwrap()
                {
                    Step::NeedPage(_) => {
                        let len = if fed < chunks { rows } else { 0 };
                        fed += 1;
                        current = Some(ColumnBatch {
                            columns: &cols,
                            len,
                        });
                    }
                    Step::Yield => {}
                    Step::Done => break,
                    other => panic!("unexpected {other:?}"),
                }
            }
            let fills = run.param_cache_fills();
            run.recycle_into(&mut ws);
            (sink.rows, fills)
        };

    // One batch of every row is several chunks; a second run over the same batch twice reads the
    // same rows again, so its rows are the reference's rows twice.
    let (rows, fills) = run_batches(1, ROWS, &params);
    assert_eq!(rows, reference(&spec, ROWS, &params));
    assert_eq!(fills, 1, "the String argument is copied once for its slot");

    let (rows, fills) = run_batches(3, ROWS, &params);
    let once = reference(&spec, ROWS, &params);
    assert_eq!(rows, [once.clone(), once.clone(), once].concat());
    assert_eq!(fills, 1, "more chunks must not copy the argument again");

    // A later run with a different String argument must not read the earlier run's cached copy.
    let other = [ParamValue::String("-other"), ParamValue::Int64(42)];
    let (rows, fills) = run_batches(1, ROWS, &other);
    assert_eq!(rows, reference(&spec, ROWS, &other));
    assert_eq!(fills, 1);
}

/// `$0 = $1` reaches the generic row loop with a heap argument on both sides; each argument is
/// copied once for the whole run.
#[test]
fn an_argument_only_comparison_matches_the_reference_and_copies_each_argument_once() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let engine = engine();
    let spec = PlanSpec {
        param_types: vec![DataType::String, DataType::String],
        root: PlanNode::Project {
            input: Box::new(scan()),
            exprs: vec![Expr::Binary {
                op: BinaryOp::Eq,
                left: Box::new(Expr::Param(0)),
                right: Box::new(Expr::Param(1)),
            }],
        },
    };
    let data = Data::new(ROWS);
    let cols = data.cols();
    let mut ws = engine.workspace();
    for params in [
        [ParamValue::String("same"), ParamValue::String("same")],
        [ParamValue::String("one"), ParamValue::String("two")],
    ] {
        let pb = ws.plan_builder(&spec.param_types).unwrap();
        let _ = pb.finish_node(&spec.root).unwrap();
        let prepared = engine.prepare_workspace(&mut ws).unwrap();
        let mut run = prepared.start_in_workspace(&mut ws, &params).unwrap();
        let mut sink = MemoryRowSink::default();
        let mut fed = false;
        let mut current: Option<ColumnBatch<'_>> = None;
        loop {
            match run
                .resume(current.map(ResumeInput::Batch), 1 << 20, &mut sink)
                .unwrap()
            {
                Step::NeedPage(_) => {
                    let len = if fed { 0 } else { ROWS };
                    fed = true;
                    current = Some(ColumnBatch {
                        columns: &cols,
                        len,
                    });
                }
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(sink.rows, reference(&spec, ROWS, &params));
        assert_eq!(run.param_cache_fills(), 2);
        run.recycle_into(&mut ws);
    }
}
