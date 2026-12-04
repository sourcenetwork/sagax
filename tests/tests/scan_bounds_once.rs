//! An index scan builds its key range once per scan, not once per page: the plug is called once,
//! a warm run allocates the same at 4 and at 32 pages, a failing plug fails the run with its
//! own error, and a host holding an earlier request keeps seeing the range it was given.

mod common;

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::alloc::System;
use std::sync::Arc;

use sagax::{
    CacheConfig, CollectionId, CollectionSchema, DataType, Engine, FieldId, FieldSchema, IndexId,
    IndexSchema, KeyBounds, MemoryCatalog, MemoryRowSink, PageRequest, ParamValue, PlanNode,
    PlanSpec, ReferenceEvaluator, ResumeInput, SagaxError, ScalarValue, ScanBound, ScanRange,
    StandardDialect, Step,
};

struct CountingAlloc;

thread_local! {
    /// Counts only the thread under test: other test threads allocate concurrently.
    static COUNTING: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}
static ALLOC_OPS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.try_with(core::cell::Cell::get).unwrap_or(false) {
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

/// Counts its builds and refills the buffers of `out`, so a warm build allocates nothing.
#[derive(Default)]
struct CountingBounds {
    builds: AtomicUsize,
    fail: AtomicBool,
}

fn fill(bound: &mut ScanBound, value: Option<&[ParamValue<'_>]>) {
    match value.and_then(<[_]>::first) {
        Some(ParamValue::Bytes(b)) => {
            let mut buf = match core::mem::replace(bound, ScanBound::Unbounded) {
                ScanBound::Included(v) | ScanBound::Excluded(v) => v,
                ScanBound::Unbounded => Vec::new(),
            };
            buf.clear();
            buf.extend_from_slice(b);
            *bound = ScanBound::Included(buf);
        }
        _ => *bound = ScanBound::Unbounded,
    }
}

impl KeyBounds for CountingBounds {
    fn build_bounds(
        &self,
        _index: IndexId,
        _lower: Option<&ScalarValue>,
        _upper: Option<&ScalarValue>,
        _reverse: bool,
    ) -> sagax::Result<ScanRange> {
        Ok(ScanRange::default())
    }

    fn build_composite_bounds_into(
        &self,
        _index: IndexId,
        lower: Option<&[ParamValue<'_>]>,
        _lower_inclusive: bool,
        upper: Option<&[ParamValue<'_>]>,
        _upper_inclusive: bool,
        reverse: bool,
        out: &mut ScanRange,
    ) -> sagax::Result<()> {
        self.builds.fetch_add(1, Ordering::SeqCst);
        if self.fail.load(Ordering::SeqCst) {
            return Err(SagaxError::Layout("bounds refused".to_owned()));
        }
        fill(&mut out.lower, lower);
        fill(&mut out.upper, upper);
        out.reverse = reverse;
        Ok(())
    }
}

fn plan() -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Bytes, DataType::Bytes],
        root: PlanNode::IndexScan {
            collection: CollectionId(1),
            index: IndexId(1),
            key_fields: vec![FieldId(1)],
            reverse: false,
            bound_params: Some((0, 1)),
            fetch_docs: false,
        },
    }
}

fn engine(bounds: Arc<CountingBounds>) -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "Docs".to_owned(),
        fields: vec![FieldSchema {
            id: FieldId(1),
            name: "id".to_owned(),
            data_type: DataType::Int64,
            nullable: false,
        }],
    });
    catalog.insert_index(IndexSchema {
        id: IndexId(1),
        collection: CollectionId(1),
        name: "idx_id".to_owned(),
        key_fields: vec![FieldId(1)],
        unique: false,
    });
    Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .key_bounds(bounds)
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap()
}

/// Feeds `pages` pages of `per_page` rows each (the last one is the end of the source) and
/// returns the rows, the allocation count of the run and the requests the host saw.
fn run_scan(
    engine: &Engine,
    ws: &mut sagax::Workspace,
    params: &[ParamValue<'_>],
    pages: usize,
    per_page: usize,
    count: bool,
    keep: &mut Vec<PageRequest>,
) -> sagax::Result<(Vec<Vec<ScalarValue>>, u64)> {
    let bytes = common::encode_spec(&plan());
    let mut prepared = engine.prepare(ws, &bytes)?;
    let mut run = prepared.start_in_workspace(ws, params)?;
    let mut sink = MemoryRowSink::default();
    let mut inp = None;
    let mut fed = 0usize;
    ALLOC_OPS.store(0, Ordering::SeqCst);
    COUNTING.set(count);
    let out = loop {
        match run.resume(inp.take(), 1 << 20, &mut sink) {
            Ok(Step::NeedPage(req)) => {
                if !count {
                    keep.push(req);
                }
                fed += 1;
                let rows = if fed <= pages && per_page > 0 {
                    (0..per_page as i64)
                        .map(|i| vec![ScalarValue::Int64(i + 1000 * fed as i64)])
                        .collect()
                } else {
                    Vec::new()
                };
                inp = Some(ResumeInput::DecodedRows {
                    rows,
                    eof: fed >= pages,
                });
            }
            Ok(Step::Yield) => {}
            Ok(Step::Done) => break Ok(()),
            Ok(other) => panic!("unexpected {other:?}"),
            Err(e) => break Err(e),
        }
    };
    COUNTING.set(false);
    let ops = ALLOC_OPS.load(Ordering::SeqCst);
    run.recycle_into(ws);
    out.map(|()| (sink.rows, ops))
}

#[test]
fn index_scan_builds_bounds_once_and_matches_reference() {
    let bounds = Arc::new(CountingBounds::default());
    let engine = engine(Arc::clone(&bounds));
    let mut ws = engine.workspace();
    let params = [ParamValue::Bytes(b"aa"), ParamValue::Bytes(b"zz")];
    let mut keep = Vec::new();

    let (rows, _) = run_scan(&engine, &mut ws, &params, 8, 3, false, &mut keep).unwrap();
    assert_eq!(
        bounds.builds.load(Ordering::SeqCst),
        1,
        "one build per scan"
    );
    assert_eq!(keep.len(), 8);
    for req in &keep {
        assert_eq!(req.range.lower, ScanBound::Included(b"aa".to_vec()));
        assert_eq!(req.range.upper, ScanBound::Included(b"zz".to_vec()));
    }

    let mut host = common::FixtureHost::default();
    host.col_schemas.insert(CollectionId(1), vec![FieldId(1)]);
    host.collections.insert(
        CollectionId(1),
        (1..=8i64)
            .flat_map(|f| (0..3i64).map(move |i| vec![ScalarValue::Int64(i + 1000 * f)]))
            .collect(),
    );
    let want = ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(&plan(), &params, None)
        .expect("reference eval");
    assert_eq!(rows, want);

    // Warm runs: pages without rows isolate the page loop from row handling.
    drop(keep);
    for _ in 0..3 {
        run_scan(&engine, &mut ws, &params, 32, 0, false, &mut Vec::new()).unwrap();
    }
    let few = run_scan(&engine, &mut ws, &params, 4, 0, true, &mut Vec::new())
        .unwrap()
        .1;
    let many = run_scan(&engine, &mut ws, &params, 32, 0, true, &mut Vec::new())
        .unwrap()
        .1;
    assert_eq!(few, many, "allocations must not grow with the page count");
}

#[test]
fn failing_bounds_return_their_error() {
    let bounds = Arc::new(CountingBounds::default());
    bounds.fail.store(true, Ordering::SeqCst);
    let engine = engine(Arc::clone(&bounds));
    let mut ws = engine.workspace();
    let params = [ParamValue::Bytes(b"aa"), ParamValue::Bytes(b"zz")];
    let err = run_scan(&engine, &mut ws, &params, 2, 1, false, &mut Vec::new()).unwrap_err();
    assert!(matches!(err, SagaxError::Layout(m) if m == "bounds refused"));
}

#[test]
fn held_request_keeps_its_range() {
    let bounds = Arc::new(CountingBounds::default());
    let engine = engine(Arc::clone(&bounds));
    let mut ws = engine.workspace();
    let mut keep = Vec::new();
    let first = [ParamValue::Bytes(b"aa"), ParamValue::Bytes(b"bb")];
    run_scan(&engine, &mut ws, &first, 2, 1, false, &mut keep).unwrap();
    let held = keep.remove(0);
    keep.clear();
    let second = [ParamValue::Bytes(b"cc"), ParamValue::Bytes(b"dd")];
    let mut later = Vec::new();
    run_scan(&engine, &mut ws, &second, 2, 1, false, &mut later).unwrap();
    assert_eq!(held.range.lower, ScanBound::Included(b"aa".to_vec()));
    assert_eq!(held.range.upper, ScanBound::Included(b"bb".to_vec()));
    assert_eq!(later[0].range.lower, ScanBound::Included(b"cc".to_vec()));
}
