//! On a warm workspace the arena that evaluates computed long-string sort keys, lent once per
//! chunk, makes no ledger call: a sort on a computed key costs the ledger what a sort on a plain
//! column costs, at any row count.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::alloc::System;
use std::sync::{Arc, Mutex};

use sagax::{
    CacheConfig, CollectionId, CollectionSchema, ColumnBatch, ColumnBufferRef, DataType, Engine,
    Expr, FieldId, FieldSchema, Ledger, MemoryCatalog, NullOrder, ParamValue, PlanNode,
    ResumeInput, RowSink, ScalarValue, SinkStatus, SortDir, StandardDialect, Step, UnlimitedLedger,
    std_func,
};
use sagax_plan::SortKeySpec;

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

static SERIAL: Mutex<()> = Mutex::new(());

/// Wraps the unlimited ledger and counts every call.
#[derive(Default)]
struct CountingLedger {
    inner: UnlimitedLedger,
    calls: AtomicUsize,
}

impl Ledger for CountingLedger {
    fn try_reserve(&self, bytes: usize) -> sagax::Result<()> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.try_reserve(bytes)
    }

    fn release(&self, bytes: usize) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.release(bytes);
    }

    fn used_bytes(&self) -> usize {
        self.inner.used_bytes()
    }
}

struct CountSink(u64);

impl RowSink for CountSink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.0 += row.len() as u64;
        Ok(SinkStatus::Ok)
    }
}

fn plan(computed: bool) -> PlanNode {
    PlanNode::Sort {
        input: Box::new(PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(1)],
            reverse: false,
            include_meta: false,
        }),
        keys: vec![SortKeySpec {
            expr: if computed {
                Expr::Call {
                    func: std_func::STR_UPPER,
                    args: vec![Expr::Column(0)],
                }
            } else {
                Expr::Column(0)
            },
            dir: SortDir::Asc,
            nulls: NullOrder::NullsLast,
        }],
        prefix_sorted_len: 0,
    }
}

/// (ledger calls, allocations) of the last of two runs over `rows` long strings on one workspace.
fn warm_run_cost(rows: usize, computed: bool, retained: Option<usize>) -> (usize, u64, usize) {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "Docs".to_owned(),
        fields: vec![FieldSchema {
            id: FieldId(1),
            name: "name".to_owned(),
            data_type: DataType::String,
            nullable: false,
        }],
    });
    let ledger = Arc::new(CountingLedger::default());
    let mut builder = Engine::builder();
    if let Some(bytes) = retained {
        builder = builder.workspace_retained_bytes(bytes);
    }
    let engine = builder
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .ledger(Arc::clone(&ledger) as Arc<dyn Ledger>)
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();

    let mut offsets = vec![0i32];
    let mut bytes = Vec::new();
    for i in 0..rows {
        bytes.extend_from_slice(format!("a long document name number {i:08}").as_bytes());
        offsets.push(bytes.len() as i32);
    }
    let cols = [(
        FieldId(1),
        ColumnBufferRef::Utf8 {
            offsets: &offsets,
            data: &bytes,
            validity: &[],
        },
    )];
    let root = plan(computed);
    let mut ws = engine.workspace();
    let one_run = |ws: &mut sagax::Workspace| {
        let pb = ws.plan_builder(&[]).unwrap();
        let _ = pb.finish_node(&root).unwrap();
        let prepared = engine.prepare_workspace(ws).unwrap();
        let mut sink = CountSink(0);
        let mut run = prepared
            .start_in_workspace(ws, &[] as &[ParamValue<'_>])
            .unwrap();
        // A continued batch is passed again on every resume until the run asks for the next page.
        let mut batch = Some(ColumnBatch {
            columns: &cols,
            len: rows,
        });
        let mut inp = None;
        loop {
            let input = inp.take().or_else(|| batch.map(ResumeInput::Batch));
            match run.resume(input, 64, &mut sink).unwrap() {
                Step::NeedPage(_) => {
                    batch = None;
                    inp = Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    })
                }
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        run.recycle_into(ws);
        assert_eq!(sink.0, rows as u64);
    };
    {
        let pb = ws.plan_builder(&[]).unwrap();
        let _ = pb.finish_node(&root).unwrap();
    }
    let _ = engine.prepare_workspace(&mut ws).unwrap();
    while engine.run_job() {}
    one_run(&mut ws);
    one_run(&mut ws);
    let calls = ledger.calls.load(Ordering::Relaxed);
    ALLOC_OPS.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(true));
    one_run(&mut ws);
    COUNTING.with(|c| c.set(false));
    (
        ledger.calls.load(Ordering::Relaxed) - calls,
        ALLOC_OPS.load(Ordering::SeqCst),
        ledger.used_bytes(),
    )
}

#[test]
fn evaluating_long_string_sort_keys_in_the_arena_adds_no_ledger_calls() {
    // Measured delta of a computed key per run, exact: 3 allocations per row plus 20 at 2,000
    // rows and 182 at 20,000 (the remainder grows with the row count, not with the arena). One more
    // allocation per run or per chunk from the lent arena fails it.
    for (rows, extra) in [(2_000, 20), (20_000, 182)] {
        let (plain, plain_allocs, _) = warm_run_cost(rows, false, None);
        let (computed, computed_allocs, _) = warm_run_cost(rows, true, None);
        eprintln!(
            "rows {rows}: plain {plain} computed {computed} allocs {plain_allocs} {computed_allocs}"
        );
        assert_eq!(plain, computed, "the key arena called the ledger");
        assert!(
            computed_allocs <= plain_allocs + 3 * rows as u64 + extra,
            "the key arena allocated per chunk: {computed_allocs} against {plain_allocs}"
        );
    }
}

#[test]
fn the_builder_retention_bounds_the_pages_a_workspace_keeps_charged() {
    let cap = 16 * 1024;
    let (.., kept) = warm_run_cost(20_000, true, None);
    let (.., none) = warm_run_cost(20_000, true, Some(0));
    let (.., capped) = warm_run_cost(20_000, true, Some(cap));
    eprintln!("kept {kept} none {none} capped {capped}");
    assert!(kept > cap, "the run must pool more than the cap: {kept}");
    assert!(none < kept, "retention 0 must keep fewer bytes charged");
    // The run pools one 64 KiB block, more than the cap, so the cap must free it and keep only
    // the non-pooled bytes the workspace holds.
    assert!(
        capped > 0 && capped <= cap,
        "a cap of {cap} must keep at most the cap and the workspace's own bytes: {capped}"
    );
}
