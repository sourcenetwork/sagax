//! An index scan builds its key range once per scan, not once per page: the plug is called once,
//! a warm run allocates the same at 4 and at 32 pages, a failing plug fails the run with its
//! own error, and a host holding an earlier request keeps seeing the range it was given.

mod common;

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::alloc::System;
use std::sync::Arc;
use std::sync::Mutex;

use sagax::{
    CacheConfig, CollectionId, CollectionSchema, DataType, Engine, FieldId, FieldSchema, IndexId,
    IndexSchema, KeyBounds, MemoryCatalog, MemoryRowSink, PageRequest, ParamValue, PlanNode,
    PlanSpec, ReferenceEvaluator, ResumeInput, SagaxError, ScalarValue, ScanBound, ScanRange,
    StandardDialect, Step,
};

struct CountingAlloc;

thread_local! {
    /// Allocations of the calling thread: other test threads allocate concurrently.
    static ALLOC_OPS: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

fn alloc_ops() -> u64 {
    ALLOC_OPS.with(core::cell::Cell::get)
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOC_OPS.try_with(|c| c.set(c.get() + 1));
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
    /// Allocations inside the latest build, and whether `out` arrived holding a buffer.
    last_allocs: AtomicU64,
    saw_buffer: AtomicUsize,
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
        if matches!(&out.lower, ScanBound::Included(v) if v.capacity() > 0) {
            self.saw_buffer.fetch_add(1, Ordering::SeqCst);
        }
        let before = alloc_ops();
        fill(&mut out.lower, lower);
        fill(&mut out.upper, upper);
        out.reverse = reverse;
        self.last_allocs
            .store(alloc_ops() - before, Ordering::SeqCst);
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
    engine_with(bounds)
}

fn engine_with(bounds: Arc<dyn KeyBounds>) -> Engine {
    engine_opt(Some(bounds))
}

fn engine_opt(bounds: Option<Arc<dyn KeyBounds>>) -> Engine {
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
    for i in 1..=2u32 {
        catalog.insert_index(IndexSchema {
            id: IndexId(i),
            collection: CollectionId(1),
            name: format!("idx_{i}"),
            key_fields: vec![FieldId(1)],
            unique: false,
        });
    }
    let mut builder = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()));
    if let Some(bounds) = bounds {
        builder = builder.key_bounds(bounds);
    }
    builder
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
    run_spec(engine, ws, &plan(), params, pages, per_page, count, keep)
}

fn run_with(
    engine: &Engine,
    ws: &mut sagax::Workspace,
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
    pages: usize,
    keep: &mut Vec<PageRequest>,
) -> sagax::Result<(Vec<Vec<ScalarValue>>, u64)> {
    run_spec(engine, ws, spec, params, pages, 1, false, keep)
}

#[allow(clippy::too_many_arguments)]
fn run_spec(
    engine: &Engine,
    ws: &mut sagax::Workspace,
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
    pages: usize,
    per_page: usize,
    count: bool,
    keep: &mut Vec<PageRequest>,
) -> sagax::Result<(Vec<Vec<ScalarValue>>, u64)> {
    let bytes = common::encode_spec(spec);
    let mut prepared = engine.prepare(ws, &bytes)?;
    let mut run = prepared.start_in_workspace(ws, params)?;
    let mut sink = MemoryRowSink::default();
    let mut inp = None;
    let mut fed = 0usize;
    let start = alloc_ops();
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
    let ops = if count { alloc_ops() - start } else { 0 };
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
    assert_eq!(
        bounds.last_allocs.load(Ordering::SeqCst),
        0,
        "a refilling host allocates nothing on a warm build"
    );
    assert!(bounds.saw_buffer.load(Ordering::SeqCst) >= 3);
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

/// Without a `KeyBounds` plug the driver refills the earlier scan's buffer: no stale bytes may
/// survive into a later scan of the same workspace.
#[test]
fn refill_without_key_bounds_carries_no_stale_bytes() {
    let engine = engine_opt(None);
    let mut ws = engine.workspace();
    let mut keep = Vec::new();
    let first = [ParamValue::Bytes(b"aa"), ParamValue::Bytes(b"bb")];
    run_scan(&engine, &mut ws, &first, 2, 1, false, &mut keep).unwrap();
    assert_eq!(keep[0].range.lower, ScanBound::Included(b"aa".to_vec()));
    keep.clear();
    let second = [ParamValue::Bytes(b"cc"), ParamValue::Bytes(b"dd")];
    run_scan(&engine, &mut ws, &second, 2, 1, false, &mut keep).unwrap();
    assert_eq!(keep.len(), 2);
    for req in &keep {
        assert_eq!(req.range.lower, ScanBound::Included(b"cc".to_vec()));
        assert_eq!(req.range.upper, ScanBound::Included(b"dd".to_vec()));
    }
    keep.clear();
    let third = [ParamValue::Null, ParamValue::Bytes(b"ee")];
    run_scan(&engine, &mut ws, &third, 2, 1, false, &mut keep).unwrap();
    for req in &keep {
        assert_eq!(req.range.lower, ScanBound::Unbounded);
        assert_eq!(req.range.upper, ScanBound::Included(b"ee".to_vec()));
    }
}

/// Implements only `build_bounds`, so the provided `build_composite_bounds_into` runs.
struct PlainBounds {
    builds: AtomicUsize,
    seen: Mutex<Vec<bool>>,
}

impl KeyBounds for PlainBounds {
    fn build_bounds(
        &self,
        _index: IndexId,
        lower: Option<&ScalarValue>,
        upper: Option<&ScalarValue>,
        reverse: bool,
    ) -> sagax::Result<ScanRange> {
        self.builds.fetch_add(1, Ordering::SeqCst);
        let bound = |v: Option<&ScalarValue>| match v {
            Some(ScalarValue::Bytes(b)) => ScanBound::Included(b.to_vec()),
            _ => ScanBound::Unbounded,
        };
        if let Ok(mut s) = self.seen.lock() {
            s.push(reverse);
        }
        Ok(ScanRange {
            lower: bound(lower),
            upper: bound(upper),
            reverse,
        })
    }
}

#[test]
fn default_composite_into_assigns_the_built_range() {
    let plain = Arc::new(PlainBounds {
        builds: AtomicUsize::new(0),
        seen: Mutex::new(Vec::new()),
    });
    let engine = engine_with(Arc::clone(&plain) as Arc<dyn KeyBounds>);
    let mut ws = engine.workspace();
    for (lo, hi) in [(b"aa", b"bb"), (b"cc", b"dd")] {
        let params = [ParamValue::Bytes(lo), ParamValue::Bytes(hi)];
        let mut keep = Vec::new();
        run_scan(&engine, &mut ws, &params, 4, 1, false, &mut keep).unwrap();
        assert_eq!(keep.len(), 4);
        for req in &keep {
            assert_eq!(req.range.lower, ScanBound::Included(lo.to_vec()));
            assert_eq!(req.range.upper, ScanBound::Included(hi.to_vec()));
            assert!(!req.range.reverse);
        }
    }
    assert_eq!(plain.builds.load(Ordering::SeqCst), 2, "one build per scan");
}

#[test]
fn default_composite_into_carries_reverse() {
    let plain = Arc::new(PlainBounds {
        builds: AtomicUsize::new(0),
        seen: Mutex::new(Vec::new()),
    });
    let engine = engine_with(Arc::clone(&plain) as Arc<dyn KeyBounds>);
    let mut ws = engine.workspace();
    let mut spec = plan();
    if let PlanNode::IndexScan { reverse, .. } = &mut spec.root {
        *reverse = true;
    }
    let params = [ParamValue::Bytes(b"aa"), ParamValue::Bytes(b"bb")];
    let mut keep = Vec::new();
    run_with(&engine, &mut ws, &spec, &params, 2, &mut keep).unwrap();
    assert!(keep.iter().all(|r| r.range.reverse));
    // A forward scan after a reverse one must not inherit the flag.
    let mut keep = Vec::new();
    run_with(&engine, &mut ws, &plan(), &params, 2, &mut keep).unwrap();
    assert!(keep.iter().all(|r| !r.range.reverse));
}

fn iscan(index: u32, lo: u16, hi: u16) -> PlanNode {
    PlanNode::IndexScan {
        collection: CollectionId(1),
        index: IndexId(index),
        key_fields: vec![FieldId(1)],
        reverse: false,
        bound_params: Some((lo, hi)),
        fetch_docs: false,
    }
}

#[test]
fn second_scan_of_a_run_gets_its_own_range() {
    let bounds = Arc::new(CountingBounds::default());
    let engine = engine(Arc::clone(&bounds));
    let mut ws = engine.workspace();
    let spec = PlanSpec {
        param_types: vec![DataType::Bytes; 4],
        root: PlanNode::SetOp {
            left: Box::new(iscan(1, 0, 1)),
            right: Box::new(iscan(2, 2, 3)),
            kind: sagax::SetOpKind::UnionAll,
        },
    };
    let params = [
        ParamValue::Bytes(b"aa"),
        ParamValue::Bytes(b"bb"),
        ParamValue::Bytes(b"cc"),
        ParamValue::Bytes(b"dd"),
    ];
    let mut keep = Vec::new();
    run_with(&engine, &mut ws, &spec, &params, 2, &mut keep).unwrap();
    assert!(keep.iter().any(|r| r.index == Some(IndexId(2))));
    for req in &keep {
        let want: (&[u8], &[u8]) = match req.index {
            Some(IndexId(1)) => (b"aa", b"bb"),
            Some(IndexId(2)) => (b"cc", b"dd"),
            _ => panic!("unexpected request"),
        };
        assert_eq!(req.range.lower, ScanBound::Included(want.0.to_vec()));
        assert_eq!(req.range.upper, ScanBound::Included(want.1.to_vec()));
    }
}

#[test]
fn abandoned_run_does_not_leak_its_range() {
    let bounds = Arc::new(CountingBounds::default());
    let engine = engine(Arc::clone(&bounds));
    let mut ws = engine.workspace();
    let bytes = common::encode_spec(&plan());
    let first = [ParamValue::Bytes(b"aa"), ParamValue::Bytes(b"bb")];
    {
        let mut prepared = engine.prepare(&mut ws, &bytes).unwrap();
        let mut run = prepared.start_in_workspace(&mut ws, &first).unwrap();
        let mut sink = MemoryRowSink::default();
        match run.resume(None, 1 << 20, &mut sink).unwrap() {
            Step::NeedPage(req) => {
                assert_eq!(req.range.lower, ScanBound::Included(b"aa".to_vec()))
            }
            other => panic!("unexpected {other:?}"),
        }
        run.recycle_into(&mut ws);
    }
    let second = [ParamValue::Bytes(b"cc"), ParamValue::Bytes(b"dd")];
    let mut later = Vec::new();
    run_scan(&engine, &mut ws, &second, 2, 1, false, &mut later).unwrap();
    assert_eq!(later[0].range.lower, ScanBound::Included(b"cc".to_vec()));
    assert_eq!(later[0].range.upper, ScanBound::Included(b"dd".to_vec()));
}
