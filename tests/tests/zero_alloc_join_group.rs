//! A warm hash join allocates the same for a probe of N pages as for 2N: build 10,240 documents,
//! probe N and 2N pages of 256 documents, for an Int64 key, a 40 byte String key and an
//! (Int64, String) key, over DFV1 row pages and over lent column batches. The difference of the
//! allocation counts (operations and bytes) of the two runs must be 0.
//!
//! The group-by half of this file is added by the group table switch-over, in the same shape.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;
use std::sync::Arc;

use sagax::{
    CacheConfig, CollectionId, CollectionSchema, ColumnBatch, ColumnBufferRef, DataChunk, DataType,
    Engine, Expr, FieldEncoding, FieldId, FieldSchema, JoinKind, LayoutEncoder, LayoutEncoding,
    LayoutField, LayoutId, LayoutRegistry, LayoutSpec, MemoryCatalog, ParamValue, PlanNode,
    ResumeInput, RowEntry, RowPage, RowSink, ScalarValue, SinkStatus, StandardDialect, Step,
};

struct CountingAlloc;

thread_local! {
    /// Set on the thread that measures. The test harness allocates on its own thread while a
    /// test runs, so a process-wide switch would count that as the measured code's.
    static COUNTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
static ALLOC_OPS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
/// The counter is global, so the tests of this binary run one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.try_with(std::cell::Cell::get).unwrap_or(false) {
            ALLOC_OPS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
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
const BUILD_PAGES: usize = 40;
const PROBE_PAGES: usize = 8;
const COLL: CollectionId = CollectionId(1);

fn key_string(doc: usize) -> String {
    format!("{doc:040}")
}

fn ty(i: usize) -> DataType {
    if i == 1 {
        DataType::String
    } else {
        DataType::Int64
    }
}

fn layout() -> LayoutSpec {
    LayoutSpec {
        id: LayoutId::CollectionValue(COLL),
        encoding: LayoutEncoding::DefraDfv1((0..3).map(|i| format!("f{i}")).collect()),
        fields: (0..3)
            .map(|i| LayoutField {
                field_id: FieldId(i as u32),
                wire_tag: i as u32 + 1,
                data_type: ty(i),
                encoding: FieldEncoding::DefraCborScalar,
            })
            .collect(),
    }
}

/// Counts the rows and the bytes the chunk arenas hold; takes every chunk whole.
#[derive(Default)]
struct ChunkSink {
    rows: u64,
}

impl RowSink for ChunkSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        assert!(
            chunk.selection.len() <= 1024,
            "a join output chunk has at most 1,024 rows"
        );
        self.rows += chunk.selection.len() as u64;
        Ok(Some(chunk.selection.len()))
    }

    fn emit_row(&mut self, _row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows += 1;
        Ok(SinkStatus::Ok)
    }
}

/// The self join on the key columns `keys` of the three fields.
fn join_plan(keys: &[u16]) -> PlanNode {
    let scan = || PlanNode::Scan {
        collection: COLL,
        projection: vec![FieldId(0), FieldId(1), FieldId(2)],
        reverse: false,
        include_meta: false,
    };
    let cols = || keys.iter().map(|&k| Expr::Column(k)).collect::<Vec<_>>();
    PlanNode::HashJoin {
        left: Box::new(scan()),
        right: Box::new(scan()),
        left_keys: cols(),
        right_keys: cols(),
        on_filter: None,
        kind: JoinKind::Inner,
    }
}

fn engine() -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: COLL,
        name: "Docs".to_owned(),
        fields: (0..3)
            .map(|i| FieldSchema {
                id: FieldId(i as u32),
                name: format!("f{i}"),
                data_type: ty(i),
                nullable: false,
            })
            .collect(),
    });
    let mut reg = LayoutRegistry::new();
    reg.register(layout());
    Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(reg))
        .cache(
            CacheConfig::memory()
                .max_memory(64 << 20)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap()
}

/// The allocation operations and bytes of the counted run.
type Counts = (u64, u64);

/// Run `root` once: the build pipeline is fed every build page, the probe pipeline `probe_pages`
/// of the same pages. Counts the allocations of the run when `count`.
fn run_pages(
    engine: &Engine,
    ws: &mut sagax::Workspace,
    root: &PlanNode,
    pages: &[Vec<RowEntry<'_>>],
    probe_pages: usize,
    count: bool,
    sink: &mut ChunkSink,
) -> Counts {
    let pb = ws.plan_builder(&[DataType::Int64]).unwrap();
    let _ = pb.finish_node(root).unwrap();
    let prepared = engine.prepare_workspace(ws).unwrap();
    let params = [ParamValue::Int64(0)];
    let mut run = prepared.start_in_workspace(ws, &params).unwrap();
    let mut pipeline = 0usize;
    let mut fed = 0u64;
    let mut page: Option<RowPage<'_>> = None;
    ALLOC_OPS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(count));
    loop {
        match run
            .resume(page.map(ResumeInput::Page), 1 << 20, sink)
            .unwrap()
        {
            Step::NeedPage(req) => {
                let limit = if pipeline == 0 {
                    pages.len()
                } else {
                    probe_pages
                };
                let at = req.cursor as usize;
                fed += 1;
                let entries: &[RowEntry<'_>] = match pages.get(at).filter(|_| at < limit) {
                    Some(e) => e,
                    None => {
                        pipeline += 1;
                        &[]
                    }
                };
                page = Some(RowPage {
                    page_id: fed,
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
    (
        ALLOC_OPS.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

#[test]
fn warm_join_allocations_do_not_grow_with_probe_pages_over_row_pages() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let spec = layout();
    let raw: Vec<Vec<Vec<u8>>> = (0..BUILD_PAGES)
        .map(|p| {
            (0..PAGE_DOCS)
                .map(|d| {
                    let doc = p * PAGE_DOCS + d;
                    let vals = [
                        ScalarValue::Int64(doc as i64),
                        ScalarValue::String(key_string(doc)),
                        ScalarValue::Int64((doc % 7) as i64),
                    ];
                    let mut out = Vec::new();
                    LayoutEncoder::encode_row(&spec, &vals, &mut out).unwrap();
                    out
                })
                .collect()
        })
        .collect();
    let pages: Vec<Vec<RowEntry<'_>>> = raw
        .iter()
        .map(|page| {
            page.iter()
                .enumerate()
                .map(|(i, v)| RowEntry {
                    key: &[],
                    value: v,
                    doc_id: None,
                    deleted: false,
                    version: i as u64 + 1,
                })
                .collect()
        })
        .collect();
    let engine = engine();
    for (name, keys) in [
        ("Int64", &[0u16][..]),
        ("String40", &[1u16][..]),
        ("Int64+String40", &[0u16, 1u16][..]),
    ] {
        let root = join_plan(keys);
        let mut ws = engine.workspace();
        let mut sink = ChunkSink::default();
        for _ in 0..5 {
            run_pages(
                &engine,
                &mut ws,
                &root,
                &pages,
                2 * PROBE_PAGES,
                false,
                &mut sink,
            );
        }
        sink.rows = 0;
        let few = run_pages(
            &engine,
            &mut ws,
            &root,
            &pages,
            PROBE_PAGES,
            true,
            &mut sink,
        );
        assert_eq!(
            sink.rows,
            (PROBE_PAGES * PAGE_DOCS) as u64,
            "{name}: one match per probe row"
        );
        sink.rows = 0;
        let many = run_pages(
            &engine,
            &mut ws,
            &root,
            &pages,
            2 * PROBE_PAGES,
            true,
            &mut sink,
        );
        assert_eq!(
            sink.rows,
            (2 * PROBE_PAGES * PAGE_DOCS) as u64,
            "{name}: one match per probe row"
        );
        eprintln!("join {name} row pages: N = {few:?}, 2N = {many:?}");
        assert_eq!(
            many.0 - few.0,
            0,
            "{name}: allocation operations must not grow with the probe pages"
        );
        assert_eq!(
            many.1 - few.1,
            0,
            "{name}: allocated bytes must not grow with the probe pages"
        );
    }
}

/// The columns of one lent batch of 256 documents.
struct BatchBuf {
    ids: Vec<i64>,
    offsets: Vec<i32>,
    data: Vec<u8>,
    pay: Vec<i64>,
}

fn batch_buf(p: usize) -> BatchBuf {
    let mut b = BatchBuf {
        ids: Vec::new(),
        offsets: vec![0],
        data: Vec::new(),
        pay: Vec::new(),
    };
    for d in 0..PAGE_DOCS {
        let doc = p * PAGE_DOCS + d;
        b.ids.push(doc as i64);
        b.data.extend_from_slice(key_string(doc).as_bytes());
        b.offsets.push(b.data.len() as i32);
        b.pay.push((doc % 7) as i64);
    }
    b
}

#[allow(clippy::type_complexity)] // three buffers per batch, as the engine takes them
fn batch_cols(b: &BatchBuf) -> [(FieldId, ColumnBufferRef<'_>); 3] {
    [
        (
            FieldId(0),
            ColumnBufferRef::Int64 {
                values: &b.ids,
                validity: &[],
            },
        ),
        (
            FieldId(1),
            ColumnBufferRef::Utf8 {
                offsets: &b.offsets,
                data: &b.data,
                validity: &[],
            },
        ),
        (
            FieldId(2),
            ColumnBufferRef::Int64 {
                values: &b.pay,
                validity: &[],
            },
        ),
    ]
}

fn run_batches(
    engine: &Engine,
    ws: &mut sagax::Workspace,
    root: &PlanNode,
    batches: &[[(FieldId, ColumnBufferRef<'_>); 3]],
    probe_batches: usize,
    count: bool,
    sink: &mut ChunkSink,
) -> Counts {
    let pb = ws.plan_builder(&[DataType::Int64]).unwrap();
    let _ = pb.finish_node(root).unwrap();
    let prepared = engine.prepare_workspace(ws).unwrap();
    let params = [ParamValue::Int64(0)];
    let mut run = prepared.start_in_workspace(ws, &params).unwrap();
    let mut pipeline = 0usize;
    let mut current: Option<ColumnBatch<'_>> = None;
    let mut answer: Option<ResumeInput<'_>> = None;
    ALLOC_OPS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(count));
    loop {
        let input = answer.take().or_else(|| current.map(ResumeInput::Batch));
        match run.resume(input, 1 << 20, sink).unwrap() {
            Step::NeedPage(req) => {
                let limit = if pipeline == 0 {
                    batches.len()
                } else {
                    probe_batches
                };
                let at = req.cursor as usize;
                match batches.get(at).filter(|_| at < limit) {
                    Some(cols) => {
                        current = Some(ColumnBatch {
                            columns: cols,
                            len: PAGE_DOCS,
                        });
                    }
                    None => {
                        pipeline += 1;
                        current = None;
                        answer = Some(ResumeInput::DecodedRows {
                            rows: Vec::new(),
                            eof: true,
                        });
                    }
                }
            }
            Step::Yield => {}
            Step::Done => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    COUNTING.with(|c| c.set(false));
    run.recycle_into(ws);
    (
        ALLOC_OPS.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

#[test]
fn warm_join_allocations_do_not_grow_with_probe_batches_over_lent_batches() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let bufs: Vec<BatchBuf> = (0..BUILD_PAGES).map(batch_buf).collect();
    let batches: Vec<[(FieldId, ColumnBufferRef<'_>); 3]> = bufs.iter().map(batch_cols).collect();
    let engine = engine();
    for (name, keys) in [
        ("Int64", &[0u16][..]),
        ("String40", &[1u16][..]),
        ("Int64+String40", &[0u16, 1u16][..]),
    ] {
        let root = join_plan(keys);
        let mut ws = engine.workspace();
        let mut sink = ChunkSink::default();
        for _ in 0..5 {
            run_batches(
                &engine,
                &mut ws,
                &root,
                &batches,
                2 * PROBE_PAGES,
                false,
                &mut sink,
            );
        }
        sink.rows = 0;
        let few = run_batches(
            &engine,
            &mut ws,
            &root,
            &batches,
            PROBE_PAGES,
            true,
            &mut sink,
        );
        assert_eq!(
            sink.rows,
            (PROBE_PAGES * PAGE_DOCS) as u64,
            "{name}: one match per probe row"
        );
        sink.rows = 0;
        let many = run_batches(
            &engine,
            &mut ws,
            &root,
            &batches,
            2 * PROBE_PAGES,
            true,
            &mut sink,
        );
        assert_eq!(
            sink.rows,
            (2 * PROBE_PAGES * PAGE_DOCS) as u64,
            "{name}: one match per probe row"
        );
        eprintln!("join {name} lent batches: N = {few:?}, 2N = {many:?}");
        assert_eq!(
            many.0 - few.0,
            0,
            "{name}: allocation operations must not grow with the probe batches"
        );
        assert_eq!(
            many.1 - few.1,
            0,
            "{name}: allocated bytes must not grow with the probe batches"
        );
    }
}
