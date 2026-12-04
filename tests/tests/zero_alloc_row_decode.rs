//! A warm row-page scan through the staged decode allocates the same for 4 pages as for 32, for
//! DFV1 pages of 256 documents with 3, 10 and 20 fields (5 and 40 byte strings, 1 percent
//! survivors), with 10 legacy rows per page decoded by an allocation-free host fallback, and the
//! chunk arena stays empty.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;
use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataChunk, DataType, Engine, Expr,
    FallbackDecoder, FallbackRow, FieldEncoding, FieldId, FieldSchema, LayoutEncoder,
    LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec, MemoryCatalog, ParamValue,
    PlanNode, ResumeInput, RowEntry, RowPage, RowSink, ScalarValue, SinkStatus, StandardDialect,
    Step,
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
const COLL: CollectionId = CollectionId(1);

fn is_string(i: usize) -> bool {
    i == 1 || i == 5
}

fn ty(i: usize) -> DataType {
    if is_string(i) {
        DataType::String
    } else {
        DataType::Int64
    }
}

fn value(i: usize, doc: usize) -> ScalarValue {
    match i {
        0 => ScalarValue::Int64((doc % 100) as i64),
        1 => ScalarValue::String("abcde".to_owned()),
        5 => ScalarValue::String("x".repeat(40)),
        _ => ScalarValue::Int64(doc as i64),
    }
}

fn layout(n: usize) -> LayoutSpec {
    LayoutSpec {
        id: LayoutId::CollectionValue(COLL),
        encoding: LayoutEncoding::DefraDfv1((0..n).map(|i| format!("f{i}")).collect()),
        fields: (0..n)
            .map(|i| LayoutField {
                field_id: FieldId(i as u32),
                wire_tag: i as u32 + 1,
                data_type: ty(i),
                encoding: FieldEncoding::DefraCborScalar,
            })
            .collect(),
    }
}

/// Decodes the legacy rows (one byte, the document number) into the row without allocating.
struct LegacyFallback;

impl FallbackDecoder for LegacyFallback {
    fn decode_fallback(
        &self,
        _layout_id: LayoutId,
        entry: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> sagax::Result<Vec<ScalarValue>> {
        let doc = entry.value.first().copied().unwrap_or(0) as usize;
        Ok(wanted.iter().map(|f| value(f.0 as usize, doc)).collect())
    }

    fn decode_fallback_into<'p>(
        &self,
        _layout_id: LayoutId,
        entry: &RowEntry<'p>,
        wanted: &[FieldId],
        row: &mut FallbackRow<'_, 'p>,
    ) -> sagax::Result<()> {
        let doc = entry.value.first().copied().unwrap_or(0) as usize;
        for (pos, f) in wanted.iter().enumerate() {
            match f.0 {
                0 => row.set_i64(pos, (doc % 100) as i64)?,
                1 => row.set_str_in_page(pos, "abcde")?,
                5 => row.set_str_in_page(pos, STR40)?,
                _ => row.set_i64(pos, doc as i64)?,
            }
        }
        Ok(())
    }
}

const STR40: &str = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx";

#[derive(Default)]
struct ChunkSink {
    rows: u64,
    arena_bytes: usize,
}

impl RowSink for ChunkSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        self.rows += chunk.selection.len() as u64;
        self.arena_bytes += chunk.arena.capacity_bytes();
        Ok(Some(chunk.selection.len()))
    }

    fn emit_row(&mut self, _row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows += 1;
        Ok(SinkStatus::Ok)
    }
}

fn shape(n: usize, legacy: bool) {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: COLL,
        name: "Docs".to_owned(),
        fields: (0..n)
            .map(|i| FieldSchema {
                id: FieldId(i as u32),
                name: format!("f{i}"),
                data_type: ty(i),
                nullable: true,
            })
            .collect(),
    });
    let spec = layout(n);
    let mut reg = LayoutRegistry::new();
    reg.register(spec.clone());
    let engine = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(reg))
        .fallback_decoder(Arc::new(LegacyFallback))
        .cache(
            CacheConfig::memory()
                .max_memory(8 << 20)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let projection: Vec<FieldId> = if n >= 10 {
        vec![FieldId(0), FieldId(1), FieldId(5)]
    } else {
        vec![FieldId(0), FieldId(1)]
    };
    let root = PlanNode::Filter {
        input: Box::new(PlanNode::Scan {
            collection: COLL,
            projection,
            reverse: false,
            include_meta: false,
        }),
        predicates: vec![Expr::Binary {
            op: BinaryOp::Lt,
            left: Box::new(Expr::Column(0)),
            right: Box::new(Expr::Param(0)),
        }],
    };
    let rows: Vec<Vec<u8>> = (0..PAGE_DOCS)
        .map(|doc| {
            if legacy && doc % 25 == 0 && doc < 250 {
                return vec![doc as u8, 0xFF, 0xFE];
            }
            let vals: Vec<ScalarValue> = (0..n).map(|i| value(i, doc)).collect();
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&spec, &vals, &mut raw).unwrap();
            raw
        })
        .collect();
    let entries: Vec<RowEntry<'_>> = rows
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
    let params = [ParamValue::Int64(1)];
    let mut ws = engine.workspace();
    let mut sink = ChunkSink::default();
    let mut once = |pages: usize, count: bool| -> u64 {
        let pb = ws.plan_builder(&[DataType::Int64]).unwrap();
        let _ = pb.finish_node(&root).unwrap();
        let prepared = engine.prepare_workspace(&mut ws).unwrap();
        let mut run = prepared.start_in_workspace(&mut ws, &params).unwrap();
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
                    let e: &[RowEntry<'_>] = if fed < pages { &entries } else { &[] };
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
        run.recycle_into(&mut ws);
        ALLOC_OPS.load(Ordering::SeqCst)
    };
    for _ in 0..5 {
        once(32, false);
    }
    let few = once(4, true);
    let many = once(32, true);
    eprintln!("row decode f{n} legacy {legacy}: 4 pages = {few}, 32 pages = {many}");
    assert_eq!(
        few, many,
        "f{n} legacy {legacy}: allocations must not grow with pages"
    );
    assert!(sink.rows > 0, "the filter keeps survivors");
    assert_eq!(
        sink.arena_bytes, 0,
        "f{n} legacy {legacy}: the chunk arena stays empty"
    );
    if legacy {
        assert_eq!(
            many, 0,
            "f{n}: the legacy fallback path allocates nothing when warm"
        );
    }
}

#[test]
fn warm_row_decode_allocations_do_not_grow_with_pages() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for n in [3usize, 10, 20] {
        for legacy in [false, true] {
            shape(n, legacy);
        }
    }
}
