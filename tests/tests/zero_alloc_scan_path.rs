//! Dedicated integration binary asserting that a warm row-page scan and a warm lent batch through
//! a Filter and a column-dropping Project allocate the same number of times for 4 pages as for 32
//! pages, so the scan path allocates nothing per chunk or per row. Every measured run is also
//! checked against the reference evaluator for its row count and column sum. The lent batch with
//! validity buffers has its counts printed, not asserted. A sink that answers `Full` every 7 rows
//! under a small budget stops runs inside a page over and over; its warm runs allocate the same
//! for 4 pages as for 32 and nothing at all.

mod common;

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;
use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CheckedBatch, CollectionId, CollectionSchema, ColumnBatch,
    ColumnBufferRef, ColumnData, DataChunk, DataType, Engine, Expr, FieldEncoding, FieldId,
    FieldSchema, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec,
    MemoryCatalog, MemoryRowSink, ParamValue, PlanNode, ReferenceEvaluator, ResumeInput, RowEntry,
    RowPage, RowSink, ScalarValue, SinkStatus, StandardDialect, Step, Workspace,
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

const PAGE_DOCS: usize = 256;

type Cols<'a> = [(FieldId, ColumnBufferRef<'a>)];

#[derive(Default)]
struct ChunkSink {
    rows: u64,
    sum: i64,
}

impl RowSink for ChunkSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        let n = chunk.selection.len();
        self.rows += n as u64;
        if let Some(col) = chunk.columns.first()
            && let ColumnData::Int64(values) = &col.data
        {
            for pos in 0..n {
                let r = chunk.selection.get(pos) as usize;
                if col.validity.is_valid(r) {
                    self.sum = self.sum.wrapping_add(values[r]);
                }
            }
        }
        Ok(Some(n))
    }

    fn emit_row(&mut self, row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows += 1;
        if let Some(ScalarValue::Int64(v)) = row.first() {
            self.sum = self.sum.wrapping_add(*v);
        }
        Ok(SinkStatus::Ok)
    }
}

/// Takes rows one at a time and answers `Full` on every seventh, so a run stops inside a page.
#[derive(Default)]
struct FullEverySeventh {
    rows: u64,
    since_full: u32,
}

impl RowSink for FullEverySeventh {
    fn emit_chunk(&mut self, _chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        Ok(None)
    }

    fn emit_row(&mut self, _row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows += 1;
        self.since_full += 1;
        if self.since_full == 7 {
            self.since_full = 0;
            return Ok(SinkStatus::Full);
        }
        Ok(SinkStatus::Ok)
    }
}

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

#[test]
fn warm_scan_allocation_counts_do_not_grow_with_pages() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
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
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();

    // Filter on age, forward only score: the Project changes the schema without computing.
    let plan_root = PlanNode::Project {
        input: Box::new(PlanNode::Filter {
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
        }),
        exprs: vec![Expr::Column(1)],
    };

    let encoded: Vec<Vec<u8>> = (0..PAGE_DOCS as i64)
        .map(|i| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(
                &layout,
                &[ScalarValue::Int64(i % 4), ScalarValue::Int64(i)],
                &mut raw,
            )
            .unwrap();
            raw
        })
        .collect();
    let entries: Vec<RowEntry<'_>> = encoded
        .iter()
        .enumerate()
        .map(|(i, raw)| RowEntry {
            key: &[],
            value: raw,
            doc_id: None,
            deleted: false,
            version: i as u64 + 1,
        })
        .collect();

    let ages: Vec<i64> = (0..32 * PAGE_DOCS as i64).map(|i| i % 4).collect();
    let scores: Vec<i64> = (0..32 * PAGE_DOCS as i64).collect();
    let cols = [
        (
            FieldId(1),
            ColumnBufferRef::Int64 {
                values: &ages,
                validity: &[],
            },
        ),
        (
            FieldId(2),
            ColumnBufferRef::Int64 {
                values: &scores,
                validity: &[],
            },
        ),
    ];

    let mut ws = engine.workspace();
    {
        let pb = ws.plan_builder(&[DataType::Int64]).unwrap();
        let _ = pb.finish_node(&plan_root).unwrap();
    }
    let _ = engine.prepare_workspace(&mut ws).unwrap();
    while engine.run_job() {}

    let params = [ParamValue::Int64(2)];
    let run = |ws: &mut Workspace,
               pages,
               cols: Option<&Cols<'_>>,
               sink: &mut dyn RowSink,
               count: bool| {
        run_pages(
            &engine,
            ws,
            &plan_root,
            &params,
            &entries,
            pages,
            cols,
            sink,
            count,
            1 << 20,
        )
    };
    let reference = |rows: Vec<Vec<ScalarValue>>| {
        let mut host = common::FixtureHost::default();
        host.col_schemas
            .insert(CollectionId(9), vec![FieldId(1), FieldId(2)]);
        host.collections.insert(CollectionId(9), rows);
        let spec = sagax::PlanSpec {
            param_types: vec![DataType::Int64],
            root: plan_root.clone(),
        };
        ReferenceEvaluator::new(&StandardDialect::new(), &host)
            .eval(&spec, &params, None)
            .expect("reference eval")
    };
    let pair = |i: i64| vec![ScalarValue::Int64(i % 4), ScalarValue::Int64(i)];

    // Row count and column sum of a reference result.
    let fold = |rows: &[Vec<ScalarValue>]| {
        rows.iter()
            .fold((0u64, 0i64), |(n, sum), row| match row.first() {
                Some(ScalarValue::Int64(v)) => (n + 1, sum.wrapping_add(*v)),
                _ => (n + 1, sum),
            })
    };
    let row_docs = |pages: usize| -> Vec<_> {
        (0..pages)
            .flat_map(|_| (0..PAGE_DOCS as i64).map(pair))
            .collect()
    };
    let lent_docs =
        |pages: usize| -> Vec<_> { (0..(pages * PAGE_DOCS) as i64).map(pair).collect() };
    // Row pages: every page repeats the same 256 documents.
    for pages in [4usize, 32] {
        let mut got = MemoryRowSink::default();
        run(&mut ws, pages, None, &mut got, false);
        assert_eq!(got.rows, reference(row_docs(pages)), "row pages {pages}");
    }
    // Lent batch without validity.
    for pages in [4usize, 32] {
        let mut got = MemoryRowSink::default();
        run(&mut ws, pages, Some(&cols), &mut got, false);
        assert_eq!(got.rows, reference(lent_docs(pages)), "lent batch {pages}");
    }

    // One counted run through the chunk sink, its output checked against `docs`.
    let measure = |ws: &mut Workspace,
                   sink: &mut ChunkSink,
                   pages: usize,
                   cols: Option<&Cols<'_>>,
                   expected: (u64, i64),
                   label: &str| {
        let before = (sink.rows, sink.sum);
        let ops = run(ws, pages, cols, sink, true);
        let got = (sink.rows - before.0, sink.sum.wrapping_sub(before.1));
        assert_eq!(got, expected, "{label}: rows and sum against the reference");
        ops
    };
    let mut sink = ChunkSink::default();
    // Warm-up runs size every pooled buffer for the largest input.
    for _ in 0..3 {
        run(&mut ws, 32, None, &mut sink, false);
    }
    let exp = |docs: Vec<_>| fold(&reference(docs));
    let few = measure(&mut ws, &mut sink, 4, None, exp(row_docs(4)), "row pages 4");
    let many = measure(
        &mut ws,
        &mut sink,
        32,
        None,
        exp(row_docs(32)),
        "row pages 32",
    );
    eprintln!("scan path allocation ops: 4 pages = {few}, 32 pages = {many}");
    assert_eq!(few, many, "allocations must not grow with the page count");

    for _ in 0..3 {
        run(&mut ws, 32, Some(&cols), &mut sink, false);
    }
    let lent_few = measure(
        &mut ws,
        &mut sink,
        4,
        Some(&cols),
        exp(lent_docs(4)),
        "lent 4",
    );
    let lent_many = measure(
        &mut ws,
        &mut sink,
        32,
        Some(&cols),
        exp(lent_docs(32)),
        "lent 32",
    );
    eprintln!("lent batch allocation ops: 4 pages = {lent_few}, 32 pages = {lent_many}");
    assert_eq!(lent_few, lent_many, "lent batch allocations must not grow");

    // Lent columns carrying validity buffers with NULLs.
    let n = 32 * PAGE_DOCS;
    let age_valid = |i: usize| !i.is_multiple_of(7);
    let score_valid = |i: usize| !i.is_multiple_of(5);
    let bitmap = |f: &dyn Fn(usize) -> bool| {
        let mut b = vec![0u8; n.div_ceil(8)];
        (0..n)
            .filter(|&i| f(i))
            .for_each(|i| b[i / 8] |= 1 << (i % 8));
        b
    };
    let (age_bits, score_bits) = (bitmap(&age_valid), bitmap(&score_valid));
    let vcols = [
        (
            FieldId(1),
            ColumnBufferRef::Int64 {
                values: &ages,
                validity: &age_bits,
            },
        ),
        (
            FieldId(2),
            ColumnBufferRef::Int64 {
                values: &scores,
                validity: &score_bits,
            },
        ),
    ];
    let nullable = |i: usize| {
        let cell = |ok: bool, v: i64| {
            if ok {
                ScalarValue::Int64(v)
            } else {
                ScalarValue::Null
            }
        };
        vec![
            cell(age_valid(i), i as i64 % 4),
            cell(score_valid(i), i as i64),
        ]
    };
    for pages in [4usize, 32] {
        let mut got = MemoryRowSink::default();
        run(&mut ws, pages, Some(&vcols), &mut got, false);
        let docs: Vec<_> = (0..pages * PAGE_DOCS).map(nullable).collect();
        assert_eq!(got.rows, reference(docs), "lent validity {pages}");
    }
    for _ in 0..3 {
        run(&mut ws, 32, Some(&vcols), &mut sink, false);
    }
    let nul = |pages: usize| fold(&reference((0..pages * PAGE_DOCS).map(nullable).collect()));
    let null_few = measure(
        &mut ws,
        &mut sink,
        4,
        Some(&vcols),
        nul(4),
        "lent validity 4",
    );
    let null_many = measure(
        &mut ws,
        &mut sink,
        32,
        Some(&vcols),
        nul(32),
        "lent validity 32",
    );
    eprintln!("lent validity allocation ops: 4 pages = {null_few}, 32 pages = {null_many}");
    if null_few == null_many {
        assert_eq!(null_few, lent_few, "validity must not add allocations");
    }

    // A sink that is full every 7 rows and a budget of 5: every page is left and re-entered many
    // times. Row pages keep their cursor in the driver, so a warm run allocates nothing.
    let mut cut = FullEverySeventh::default();
    let cut_run = |ws: &mut Workspace, sink: &mut FullEverySeventh, pages: usize| {
        let before = sink.rows;
        let ops = run_pages(
            &engine, ws, &plan_root, &params, &entries, pages, None, sink, true, 5,
        );
        (ops, sink.rows - before)
    };
    for _ in 0..3 {
        cut_run(&mut ws, &mut cut, 32);
    }
    let (cut_few, rows_few) = cut_run(&mut ws, &mut cut, 4);
    let (cut_many, rows_many) = cut_run(&mut ws, &mut cut, 32);
    let kept = fold(&reference(row_docs(4))).0;
    assert_eq!(rows_few, kept, "stopped runs keep every row, 4 pages");
    assert_eq!(rows_many, kept * 8, "stopped runs keep every row, 32 pages");
    eprintln!("stopped scan allocation ops: 4 pages = {cut_few}, 32 pages = {cut_many}");
    assert_eq!(
        cut_few, cut_many,
        "stopping inside a page must not allocate per stop"
    );
    assert_eq!(
        cut_many, 0,
        "a warm run stopped inside pages allocates nothing"
    );
}

#[allow(clippy::too_many_arguments)]
fn run_pages(
    engine: &Engine,
    ws: &mut Workspace,
    plan_root: &PlanNode,
    params: &[ParamValue<'_>],
    entries: &[RowEntry<'_>],
    pages: usize,
    cols: Option<&Cols<'_>>,
    sink: &mut dyn RowSink,
    count: bool,
    budget: usize,
) -> u64 {
    let pb = ws.plan_builder(&[DataType::Int64]).unwrap();
    let _ = pb.finish_node(plan_root).unwrap();
    let prepared = engine.prepare_workspace(ws).unwrap();
    let mut run = prepared.start_in_workspace(ws, params).unwrap();
    let mut fed = 0usize;
    let mut batch: Option<ColumnBatch<'_>> = None;
    let mut page: Option<RowPage<'_>> = None;
    ALLOC_OPS.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(count));
    loop {
        let input = batch
            .map(ResumeInput::Batch)
            .or_else(|| page.map(ResumeInput::Page));
        match run.resume(input, budget, sink).unwrap() {
            Step::NeedPage(_) if cols.is_some() => {
                let len = if fed == 0 { pages * PAGE_DOCS } else { 0 };
                fed += 1;
                batch = Some(ColumnBatch {
                    columns: cols.unwrap_or(&[]),
                    len,
                });
            }
            Step::NeedPage(_) => {
                let entries: &[RowEntry<'_>] = if fed < pages { entries } else { &[] };
                fed += 1;
                page = Some(RowPage {
                    page_id: fed as u64,
                    entries,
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

/// Takes a chunk whole, counting the selected rows, the sum of the age column and the bytes of
/// the valid strings (the chunk is the name and the age).
#[derive(Default)]
struct StringChunkSink {
    rows: u64,
    age_sum: i64,
    str_bytes: u64,
}

impl RowSink for StringChunkSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        let n = chunk.selection.len();
        self.rows += n as u64;
        if let [names, ages] = chunk.columns.as_slice()
            && let (ColumnData::String(views), ColumnData::Int64(values)) =
                (&names.data, &ages.data)
        {
            for pos in 0..n {
                let r = chunk.selection.get(pos) as usize;
                if names.validity.is_valid(r) {
                    self.str_bytes += u64::from(views[r].len());
                }
                if ages.validity.is_valid(r) {
                    self.age_sum = self.age_sum.wrapping_add(values[r]);
                }
            }
        }
        Ok(Some(n))
    }

    fn emit_row(&mut self, _row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows += 1;
        Ok(SinkStatus::Ok)
    }
}

/// A warm run over a lent batch of `Int64`, `Float64` and `String` columns with validity buffers,
/// through a filter on all three and a schema-changing project, allocates nothing, for any batch
/// length and also when a sink stops the run inside the batch over and over.
#[test]
fn warm_lent_batch_with_nulls_allocates_nothing() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut catalog = MemoryCatalog::new(1);
    let field = |id: u32, name: &str, data_type: DataType| FieldSchema {
        id: FieldId(id),
        name: name.to_owned(),
        data_type,
        nullable: true,
    };
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(5),
        name: "Docs".to_owned(),
        fields: vec![
            field(1, "age", DataType::Int64),
            field(2, "score", DataType::Float64),
            field(3, "name", DataType::String),
        ],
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
    let param_types = [DataType::Int64, DataType::String];
    let plan_root = PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(5),
                projection: vec![FieldId(1), FieldId(2), FieldId(3)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![
                Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(0)),
                    right: Box::new(Expr::Param(0)),
                },
                Expr::Unary {
                    op: sagax::UnaryOp::IsNotNull,
                    expr: Box::new(Expr::Column(1)),
                },
                Expr::Binary {
                    op: BinaryOp::Ne,
                    left: Box::new(Expr::Column(2)),
                    right: Box::new(Expr::Param(1)),
                },
            ],
        }),
        exprs: vec![Expr::Column(2), Expr::Column(0)],
    };

    const ROWS: usize = 8192;
    let n = 4 * ROWS;
    let ages: Vec<i64> = (0..n as i64).map(|i| i % 10).collect();
    let scores: Vec<f64> = (0..n).map(|i| i as f64 * 0.5).collect();
    let names: Vec<String> = (0..n)
        .map(|i| {
            if i % 3 == 0 {
                format!("a_name_longer_than_the_inline_view_{i}")
            } else {
                format!("s{}", i % 50)
            }
        })
        .collect();
    let mut offsets = vec![0i32];
    let mut data = Vec::new();
    for s in &names {
        data.extend_from_slice(s.as_bytes());
        offsets.push(data.len() as i32);
    }
    let bitmap = |f: &dyn Fn(usize) -> bool| {
        let mut b = vec![0u8; n.div_ceil(8)];
        (0..n)
            .filter(|&i| f(i))
            .for_each(|i| b[i / 8] |= 1 << (i % 8));
        b
    };
    let (age_ok, score_ok, name_ok) = (
        |i: usize| !i.is_multiple_of(11),
        |i: usize| !i.is_multiple_of(5),
        |i: usize| !i.is_multiple_of(7),
    );
    let (age_bits, score_bits, name_bits) = (bitmap(&age_ok), bitmap(&score_ok), bitmap(&name_ok));
    let cols = [
        (
            FieldId(1),
            ColumnBufferRef::Int64 {
                values: &ages,
                validity: &age_bits,
            },
        ),
        (
            FieldId(2),
            ColumnBufferRef::Float64 {
                values: &scores,
                validity: &score_bits,
            },
        ),
        (
            FieldId(3),
            ColumnBufferRef::Utf8 {
                offsets: &offsets,
                data: &data,
                validity: &name_bits,
            },
        ),
    ];
    let params = [ParamValue::Int64(3), ParamValue::String("s7")];
    let expected = |rows: usize| {
        let kept = (0..rows).filter(|&i| {
            age_ok(i) && ages[i] >= 3 && score_ok(i) && name_ok(i) && names[i] != "s7"
        });
        kept.fold((0u64, 0i64, 0u64), |(c, a, b), i| {
            (c + 1, a + ages[i], b + names[i].len() as u64)
        })
    };

    let mut ws = engine.workspace();
    // The stopped runs hand rows to the sink one at a time, and an owned string per row is the
    // copy `emit_row` keeps for now, so they project the fixed-width age only; the string
    // columns are still read by the filter.
    let age_only = match &plan_root {
        PlanNode::Project { input, .. } => PlanNode::Project {
            input: input.clone(),
            exprs: vec![Expr::Column(0)],
        },
        other => other.clone(),
    };
    let run_once = |ws: &mut Workspace,
                    plan: &PlanNode,
                    rows: usize,
                    sink: &mut dyn RowSink,
                    budget: usize,
                    checked: bool| {
        let pb = ws.plan_builder(&param_types).unwrap();
        let _ = pb.finish_node(plan).unwrap();
        let prepared = engine.prepare_workspace(ws).unwrap();
        let mut run = prepared.start_in_workspace(ws, &params).unwrap();
        let mut batch: Option<ColumnBatch<'_>> = None;
        let mut proof: Option<CheckedBatch<'_>> = None;
        let mut fed = 0;
        ALLOC_OPS.store(0, Ordering::SeqCst);
        COUNTING.with(|c| c.set(true));
        loop {
            let input = if checked {
                proof.map(ResumeInput::CheckedBatch)
            } else {
                batch.map(ResumeInput::Batch)
            };
            match run.resume(input, budget, sink).unwrap() {
                Step::NeedPage(_) => {
                    let b = ColumnBatch {
                        columns: &cols,
                        len: if fed == 0 { rows } else { 0 },
                    };
                    batch = Some(b);
                    if checked {
                        proof = Some(b.checked().unwrap());
                    }
                    fed += 1;
                }
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        COUNTING.with(|c| c.set(false));
        run.recycle_into(ws);
        ALLOC_OPS.load(Ordering::SeqCst)
    };

    // (a) a whole-chunk sink, 8,192 rows and four times as many.
    let mut sink = StringChunkSink::default();
    for _ in 0..3 {
        run_once(&mut ws, &plan_root, n, &mut sink, 1 << 20, false);
    }
    for rows in [ROWS, n] {
        let mut got = StringChunkSink::default();
        let ops = run_once(&mut ws, &plan_root, rows, &mut got, 1 << 20, false);
        let (c, a, b) = expected(rows);
        assert_eq!(
            (got.rows, got.age_sum, got.str_bytes),
            (c, a, b),
            "{rows} rows"
        );
        assert_eq!(ops, 0, "a warm lent batch of {rows} rows allocated");
    }

    // (c) a sink that is full every 7 rows and a budget of 5.
    let mut cut = FullEverySeventh::default();
    for _ in 0..3 {
        run_once(&mut ws, &age_only, ROWS, &mut cut, 5, false);
    }
    let mut counts = Vec::new();
    for rows in [ROWS, n] {
        let before = cut.rows;
        counts.push(run_once(&mut ws, &age_only, rows, &mut cut, 5, false));
        assert_eq!(
            cut.rows - before,
            expected(rows).0,
            "stopped run, {rows} rows"
        );
    }
    assert_eq!(counts, [0, 0], "a warm lent batch stopped inside allocated");

    // (d) the same runs over a batch the host checked once.
    for _ in 0..3 {
        run_once(&mut ws, &plan_root, n, &mut sink, 1 << 20, true);
    }
    for rows in [ROWS, n] {
        let mut got = StringChunkSink::default();
        let ops = run_once(&mut ws, &plan_root, rows, &mut got, 1 << 20, true);
        let (c, a, b) = expected(rows);
        assert_eq!(
            (got.rows, got.age_sum, got.str_bytes),
            (c, a, b),
            "checked, {rows} rows"
        );
        assert_eq!(ops, 0, "a warm checked batch of {rows} rows allocated");
    }
    for _ in 0..3 {
        run_once(&mut ws, &age_only, ROWS, &mut cut, 5, true);
    }
    let before = cut.rows;
    let ops = run_once(&mut ws, &age_only, n, &mut cut, 5, true);
    assert_eq!(cut.rows - before, expected(n).0, "checked stopped run");
    assert_eq!(ops, 0, "a warm checked batch stopped inside allocated");
}

/// A warm row-page scan whose layout walk is generated code allocates the same for 4 pages as for
/// 32, so the walk adds no allocation per chunk or per row.
#[test]
fn warm_scan_with_the_layout_walk_loaded_allocates_nothing_per_page() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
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
        .compile_policy(sagax::CompilePolicy::FirstRun)
        .measure_native(&[sagax::KernelClass::LayoutWalk])
        .build()
        .unwrap();
    let plan_root = PlanNode::Filter {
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
    };
    let encoded: Vec<Vec<u8>> = (0..PAGE_DOCS as i64)
        .map(|i| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(
                &layout,
                &[ScalarValue::Int64(i % 4), ScalarValue::Int64(i)],
                &mut raw,
            )
            .unwrap();
            raw
        })
        .collect();
    let entries: Vec<RowEntry<'_>> = encoded
        .iter()
        .enumerate()
        .map(|(i, raw)| RowEntry {
            key: &[],
            value: raw,
            doc_id: None,
            deleted: false,
            version: i as u64 + 1,
        })
        .collect();
    let params = [ParamValue::Int64(2)];
    let mut ws = engine.workspace();
    let run = |ws: &mut Workspace, pages, count| {
        let mut sink = ChunkSink::default();
        let allocs = run_pages(
            &engine,
            ws,
            &plan_root,
            &params,
            &entries,
            pages,
            None,
            &mut sink,
            count,
            1 << 20,
        );
        (allocs, sink.rows)
    };
    // The first run asks for the walk; the job compiles it; a warm-up run loads it.
    let _ = run(&mut ws, 4, false);
    while engine.run_job() {}
    let _ = run(&mut ws, 4, false);
    let (few, few_rows) = run(&mut ws, 4, true);
    let (many, many_rows) = run(&mut ws, 32, true);
    assert_eq!(
        few_rows * 8,
        many_rows,
        "the walk keeps the rows the filter keeps"
    );
    assert_eq!(few, many, "allocations per run must not grow with pages");
}
