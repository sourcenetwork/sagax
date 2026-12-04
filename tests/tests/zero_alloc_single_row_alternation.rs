//! One warm workspace alternating a scan run with a single-document evaluation must allocate
//! nothing per pair: the single-row path must not throw away the scan's pooled chunks.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;
use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, ColumnData, ColumnVector, DataChunk,
    DataType, Engine, Expr, FieldEncoding, FieldId, FieldSchema, IndexId, LayoutEncoder,
    LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec, MemoryCatalog, ParamValue,
    PlanNode, PlanSpec, ReferenceEvaluator, ReferenceHost, ResumeInput, RowEntry, RowPage, RowSink,
    ScalarValue, SinkStatus, SourceId, StandardDialect, Step,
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

#[derive(Default)]
struct ChunkSink {
    rows: Vec<[i64; 2]>,
}

fn int64(col: &ColumnVector) -> sagax::Result<&[i64]> {
    match &col.data {
        ColumnData::Int64(v) => Ok(v),
        other => panic!("expected Int64 column, got {other:?}"),
    }
}

impl RowSink for ChunkSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        let (a, b) = (int64(&chunk.columns[0])?, int64(&chunk.columns[1])?);
        let n = chunk.selection.len();
        for pos in 0..n {
            let r = chunk.selection.get(pos) as usize;
            self.rows.push([a[r], b[r]]);
        }
        Ok(Some(n))
    }

    fn emit_row(&mut self, row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        let ScalarValue::Int64(a) = row[0] else {
            panic!("expected Int64")
        };
        let ScalarValue::Int64(b) = row[1] else {
            panic!("expected Int64")
        };
        self.rows.push([a, b]);
        Ok(SinkStatus::Ok)
    }
}

/// Reference host over one collection of `(age, score)` rows.
struct Rows(Vec<Vec<ScalarValue>>);

impl ReferenceHost for Rows {
    fn scan_collection(
        &self,
        _: CollectionId,
        _: &[FieldId],
        _: bool,
        _: bool,
    ) -> sagax::Result<Vec<Vec<ScalarValue>>> {
        Ok(self.0.clone())
    }
    fn scan_index(
        &self,
        _: CollectionId,
        _: IndexId,
        _: &[FieldId],
        _: bool,
        _: Option<(&ScalarValue, &ScalarValue)>,
        _: bool,
    ) -> sagax::Result<Vec<Vec<ScalarValue>>> {
        Ok(Vec::new())
    }
    fn lookup_keys(
        &self,
        _: CollectionId,
        _: &[ScalarValue],
        _: &[FieldId],
    ) -> sagax::Result<Vec<(ScalarValue, Vec<ScalarValue>)>> {
        Ok(Vec::new())
    }
    fn host_source(&self, _: SourceId) -> sagax::Result<Vec<Vec<ScalarValue>>> {
        Ok(Vec::new())
    }
    fn host_step(
        &self,
        _: sagax::HostStepId,
        _: &[Vec<ScalarValue>],
    ) -> sagax::Result<Vec<Vec<ScalarValue>>> {
        Ok(Vec::new())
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
fn alternating_scan_and_single_doc_allocates_nothing_after_first_pair() {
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

    let spec = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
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
        },
    };
    let mut bytes = Vec::new();
    sagax::encode_plan(&spec, &mut bytes).unwrap();

    let rows: Vec<Vec<ScalarValue>> = (0..64i64)
        .map(|i| vec![ScalarValue::Int64(i % 4), ScalarValue::Int64(i)])
        .collect();
    let encoded: Vec<Vec<u8>> = rows
        .iter()
        .map(|r| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&layout, r, &mut raw).unwrap();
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
    let host = Rows(rows.clone());
    let dialect = StandardDialect::new();
    let expected_rows: Vec<[i64; 2]> = ReferenceEvaluator::new(&dialect, &host)
        .eval(&spec, &params, None)
        .unwrap()
        .iter()
        .map(|r| match (&r[0], &r[1]) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => [*a, *b],
            other => panic!("unexpected row {other:?}"),
        })
        .collect();

    let mut ws = engine.workspace();
    let prepared = engine.prepare(&mut ws, &bytes).unwrap();
    let mut sink = ChunkSink {
        rows: Vec::with_capacity(entries.len()),
    };

    let mut pair = |ws: &mut sagax::Workspace, count: bool| -> u64 {
        sink.rows.clear();
        ALLOC_OPS.store(0, Ordering::SeqCst);
        COUNTING.with(|c| c.set(count));
        let mut run = prepared.start_in_workspace(ws, &params).unwrap();
        let mut fed = false;
        let mut current: Option<RowPage<'_>> = None;
        loop {
            match run
                .resume(current.map(ResumeInput::Page), 1 << 20, &mut sink)
                .unwrap()
            {
                Step::NeedPage(_) => {
                    let page: &[RowEntry<'_>] = if fed { &[] } else { &entries };
                    fed = true;
                    current = Some(RowPage {
                        page_id: 1,
                        entries: page,
                    });
                }
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        run.recycle_into(ws);
        COUNTING.with(|c| c.set(false));
        assert_eq!(sink.rows, expected_rows, "scan rows equal the reference");

        let mut got = Vec::with_capacity(entries.len());
        COUNTING.with(|c| c.set(count));
        for e in &entries {
            got.push(prepared.eval_single_doc(ws, &params, e).unwrap());
        }
        COUNTING.with(|c| c.set(false));
        for (e, r) in got.iter().zip(&rows) {
            let one = Rows(vec![r.clone()]);
            let want = !ReferenceEvaluator::new(&dialect, &one)
                .eval(&spec, &params, None)
                .unwrap()
                .is_empty();
            assert_eq!(*e, want, "single doc equals the reference");
        }
        ALLOC_OPS.load(Ordering::SeqCst)
    };

    for _ in 0..3 {
        pair(&mut ws, false);
    }
    for i in 0..4 {
        let ops = pair(&mut ws, true);
        assert_eq!(ops, 0, "pair {i} allocated {ops} times");
    }
}
