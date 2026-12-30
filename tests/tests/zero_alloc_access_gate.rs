//! Dedicated counting-allocator integration test verifying that pausing on
//! `Step::NeedAccessMask` with >12-byte strings (100-byte and 600-byte payloads) performs
//! zero heap allocations after warm-up across both 4 pages and 32 pages (Category 7).

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;
use std::sync::Arc;

use sagax::{
    AccessGateMode, CacheConfig, CollectionId, CollectionSchema, ColumnData, DataChunk, DataType,
    Engine, Expr, FieldEncoding, FieldId, FieldSchema, LayoutEncoder, LayoutEncoding, LayoutField,
    LayoutId, LayoutRegistry, LayoutSpec, LoadMode, MemoryCatalog, PlanNode, PlanSpec, ResumeInput,
    RowEntry, RowPage, RowSink, ScalarValue, SinkStatus, StandardDialect, Step, Workspace,
    encode_plan,
};

struct CountingAlloc;

thread_local! {
    static COUNTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
static ALLOC_OPS: AtomicU64 = AtomicU64::new(0);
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

const PAGE_DOCS: usize = 1024;

#[derive(Default)]
struct CountingStringSink {
    rows: u64,
    str_bytes: u64,
}

impl RowSink for CountingStringSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        let n = chunk.selection.len();
        self.rows += n as u64;
        if let Some(col) = chunk.columns.first()
            && let ColumnData::String(views) = &col.data
        {
            for pos in 0..n {
                let r = chunk.selection.get(pos) as usize;
                if col.validity.is_valid(r) {
                    self.str_bytes += u64::from(views[r].len());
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

fn measure_long_string_gate(payload_len: usize, page_docs: usize, retained_bytes: usize) {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "Notes".to_owned(),
        fields: vec![FieldSchema {
            id: FieldId(0),
            name: "body".to_owned(),
            data_type: DataType::String,
            nullable: false,
        }],
    });
    let spec = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::DefraDfv1(vec!["body".to_owned()]),
        fields: vec![LayoutField {
            field_id: FieldId(0),
            wire_tag: 0,
            data_type: DataType::String,
            encoding: FieldEncoding::DefraCborScalar,
        }],
    };
    let mut layouts = LayoutRegistry::new();
    layouts.register(spec.clone());
    let engine = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(layouts))
        .workspace_retained_bytes(retained_bytes)
        .cache(
            CacheConfig::memory()
                .max_memory(8 * 1024 * 1024)
                .load_mode(LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();

    let payload = "x".repeat(payload_len);
    let encoded: Vec<Vec<u8>> = (0..page_docs)
        .map(|_| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&spec, &[ScalarValue::String(payload.clone())], &mut raw)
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
            version: (i + 1) as u64,
        })
        .collect();

    let plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0)],
                    reverse: false,
                    include_meta: true,
                }),
                id_col: 3,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let mut ws = engine.workspace();
    let _ = engine.prepare(&mut ws, &plan_bytes).unwrap();
    while engine.run_job() {}

    // Reusable stack mask buffer (16 words = 1,024 bits): keep every even id (or bit 0 if 1 row).
    let mut mask_buf = [0u64; PAGE_DOCS / 64];

    let mut run_once = |ws: &mut Workspace, pages: usize, count_allocs: bool| -> (u64, u64, u64) {
        let prep = engine.prepare(ws, &plan_bytes).unwrap();
        let mut run = prep.start_in_workspace(ws, &[]).unwrap();
        run.set_access_mode(AccessGateMode::Filter).unwrap();
        let mut sink = CountingStringSink::default();
        let mut fed = 0usize;
        let mut cur_page: Option<RowPage<'_>> = None;
        let mut answer_mask = false;

        ALLOC_OPS.store(0, Ordering::SeqCst);
        COUNTING.with(|c| c.set(count_allocs));
        loop {
            let inp = if answer_mask {
                answer_mask = false;
                Some(ResumeInput::AccessMask(&mask_buf[..page_docs.div_ceil(64)]))
            } else {
                cur_page.map(ResumeInput::Page)
            };
            match run.resume(inp, 1_000_000, &mut sink).unwrap() {
                Step::NeedPage(_) => {
                    let slice: &[RowEntry<'_>] = if fed < pages { &entries } else { &[] };
                    fed += 1;
                    cur_page = Some(RowPage {
                        page_id: fed as u64,
                        entries: slice,
                    });
                }
                Step::NeedAccessMask(req) => {
                    let ids = run.pending_access_ids();
                    assert_eq!(ids.len(), req.row_count);
                    mask_buf.fill(0);
                    for (i, &id) in ids.iter().enumerate() {
                        if page_docs == 1 || id.is_multiple_of(2) {
                            mask_buf[i / 64] |= 1u64 << (i % 64);
                        }
                    }
                    answer_mask = true;
                }
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected step: {other:?}"),
            }
        }
        COUNTING.with(|c| c.set(false));
        run.recycle_into(ws);
        (ALLOC_OPS.load(Ordering::SeqCst), sink.rows, sink.str_bytes)
    };

    // Warm up workspace and pooled chunk arenas.
    for _ in 0..3 {
        let _ = run_once(&mut ws, 4, false);
    }

    let expected_per_page = if page_docs == 1 { 1 } else { page_docs / 2 };
    let (ops4, rows4, bytes4) = run_once(&mut ws, 4, true);
    let (ops32, rows32, bytes32) = run_once(&mut ws, 32, true);
    assert_eq!(rows4, (4 * expected_per_page) as u64);
    assert_eq!(bytes4, rows4 * payload_len as u64);
    assert_eq!(rows32, (32 * expected_per_page) as u64);
    assert_eq!(bytes32, rows32 * payload_len as u64);
    eprintln!(
        "access gate {payload_len}B x {page_docs} docs/page alloc ops: 4 pages = {ops4}, 32 pages = {ops32}"
    );
    assert_eq!(
        ops4, 0,
        "{payload_len}B strings must perform 0 allocs over 4 warm pages (got {ops4})"
    );
    assert_eq!(
        ops32, 0,
        "{payload_len}B strings must perform 0 allocs over 32 warm pages (got {ops32})"
    );
}

#[test]
fn warm_access_gate_with_long_strings_allocates_nothing() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    measure_long_string_gate(100, PAGE_DOCS, 1024 * 1024);
    measure_long_string_gate(600, PAGE_DOCS, 1024 * 1024);
    // 1,024 x 2,000B = ~2 MiB per chunk; retained_bytes must cover one chunk under Contract P copy.
    measure_long_string_gate(2_000, PAGE_DOCS, 4 * 1024 * 1024);
    // Single-string payload at PAGE_MAX (1 MiB) fits within the default 1 MiB retained cap.
    measure_long_string_gate(1024 * 1024, 1, 1024 * 1024);
}
