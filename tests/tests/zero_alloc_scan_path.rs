//! Dedicated integration binary asserting that a warm row-page scan through a Filter and a
//! column-dropping Project allocates the same number of times for 4 pages as for 32 pages, so the
//! scan path allocates nothing per chunk or per row.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::alloc::System;
use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, ColumnBatch, ColumnBufferRef, DataChunk,
    DataType, Engine, Expr, FieldEncoding, FieldId, FieldSchema, LayoutEncoder, LayoutEncoding,
    LayoutField, LayoutId, LayoutRegistry, LayoutSpec, MemoryCatalog, ParamValue, PlanNode,
    ResumeInput, RowEntry, RowPage, RowSink, ScalarValue, SinkStatus, StandardDialect, Step,
};

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOC_OPS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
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
fn warm_row_page_scan_allocation_count_does_not_grow_with_pages() {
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
        .compile_threshold_ns(u64::MAX)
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
    let mut sink = ChunkSink::default();
    let mut run_pages = |pages: usize, count: bool, lent: bool| -> (u64, u64) {
        let pb = ws.plan_builder(&[DataType::Int64]).unwrap();
        let _ = pb.finish_node(&plan_root).unwrap();
        let mut prepared = engine.prepare_workspace(&mut ws).unwrap();
        let mut run = prepared.start_in_workspace(&mut ws, &params).unwrap();
        ALLOC_OPS.store(0, Ordering::SeqCst);
        COUNTING.store(count, Ordering::SeqCst);
        let mut fed = 0usize;
        let rows_before = sink.rows;
        let mut inp = None;
        loop {
            match run.resume(inp.take(), 1 << 20, &mut sink).unwrap() {
                Step::NeedPage(_) if lent => {
                    let len = if fed == 0 { pages * PAGE_DOCS } else { 0 };
                    fed += 1;
                    inp = Some(ResumeInput::Batch(ColumnBatch {
                        columns: &cols,
                        len,
                    }));
                }
                Step::NeedPage(_) => {
                    let page: &[RowEntry<'_>] = if fed < pages { &entries } else { &[] };
                    fed += 1;
                    inp = Some(ResumeInput::Page(RowPage {
                        page_id: fed as u64,
                        entries: page,
                    }));
                }
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        COUNTING.store(false, Ordering::SeqCst);
        run.recycle_into(&mut ws);
        (ALLOC_OPS.load(Ordering::SeqCst), sink.rows - rows_before)
    };

    // Warm-up runs size every pooled buffer for the largest input.
    for _ in 0..3 {
        run_pages(32, false, false);
    }
    let (few, few_rows) = run_pages(4, true, false);
    let (many, many_rows) = run_pages(32, true, false);
    assert_eq!(few_rows, 4 * PAGE_DOCS as u64 / 2, "half the rows pass");
    assert_eq!(many_rows, 32 * PAGE_DOCS as u64 / 2, "half the rows pass");
    eprintln!("scan path allocation ops: 4 pages = {few}, 32 pages = {many}");
    assert_eq!(few, many, "allocations must not grow with the page count");

    for _ in 0..3 {
        run_pages(32, false, true);
    }
    let (lent_few, _) = run_pages(4, true, true);
    let (lent_many, _) = run_pages(32, true, true);
    eprintln!("lent batch allocation ops: 4 pages = {lent_few}, 32 pages = {lent_many}");
    // Columns without validity buffers only; a validity slice still allocates until the lent step.
    assert_eq!(lent_few, lent_many, "lent batch allocations must not grow");
}
