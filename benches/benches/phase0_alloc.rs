//! Phase 0 E7: exact allocation count & latency on a 1-row hot cache hit BEFORE Stage 3 optimization.

use core::alloc::{GlobalAlloc, Layout};
use core::hint::black_box;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::alloc::System;
use std::sync::Arc;
use std::time::Instant;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, ColumnBufferRef, DataType, Engine, Expr, FieldId,
    ParamValue, PlanNode, ResumeInput, RowSink, SinkStatus, StandardDialect, Step,
};
use sagax_benches::DfvUserDataset;

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOC_OPS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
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

#[derive(Default)]
struct NoAllocSink {
    hits: u64,
}

impl RowSink for NoAllocSink {
    fn emit_row(&mut self, row: &[sagax::ScalarValue]) -> sagax::Result<SinkStatus> {
        self.hits += row.len() as u64;
        Ok(SinkStatus::Ok)
    }
}

fn main() {
    let ds = DfvUserDataset::generate(1);
    let dialect = Arc::new(StandardDialect::new());
    let engine = Engine::builder()
        .catalog(Arc::clone(&ds.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&ds.layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(8 * 1024 * 1024)
                .build()
                .expect("mem cache"),
        )
        .compile_threshold_ns(u64::MAX)
        .build()
        .expect("build engine");

    let plan_root = PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1), FieldId(4)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Ge,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        }),
        exprs: vec![Expr::Column(0), Expr::Column(1)],
    };

    let mut ws = engine.workspace();
    let init_bytes = {
        let pb = ws.plan_builder(&[DataType::Int64]).expect("pb");
        pb.finish_node(&plan_root).expect("finish").as_bytes().to_vec()
    };
    let _ = engine.prepare(&mut ws, &init_bytes).expect("warm prep");
    while engine.run_job() {}

    let ages = [42i64];
    let regions = [7i64];
    let cols = [
        (
            FieldId(1),
            ColumnBufferRef::Int64 {
                values: &ages,
                validity: &[],
            },
        ),
        (
            FieldId(4),
            ColumnBufferRef::Int64 {
                values: &regions,
                validity: &[],
            },
        ),
    ];
    let p_refs = [ParamValue::Int64(18)];
    let mut sink = NoAllocSink::default();

    // Warmup one full run using workspace scratch recycling.
    for _ in 0..20 {
        let pb = ws.plan_builder(&[DataType::Int64]).expect("pb");
        let _ = pb.finish_node(&plan_root).expect("finish");
        let mut prepared = engine.prepare_workspace(&mut ws).expect("prep");
        let mut run = prepared.start_in_workspace(&mut ws, &p_refs).expect("start");
        let mut inp = Some(ResumeInput::Batch(sagax::ColumnBatch {
            columns: &cols,
            len: 1,
        }));
        loop {
            match run.resume(inp.take(), 64, &mut sink).expect("resume") {
                Step::NeedPage(_) => {
                    inp = Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                }
                Step::Done => break,
                _ => {}
            }
        }
        run.recycle_into(&mut ws);
    }

    let iters = 1_000u64;

    // 1. Legacy API measurement (pre-optimization baseline path for comparison).
    let plan_bytes_copy = {
        let pb = ws.plan_builder(&[DataType::Int64]).expect("pb");
        pb.finish_node(&plan_root).expect("finish").as_bytes().to_vec()
    };
    ALLOC_OPS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    let t_legacy = Instant::now();
    for _ in 0..iters {
        let mut prepared = engine.prepare(&mut ws, &plan_bytes_copy).expect("prep");
        let mut run = prepared.start(&ws, &p_refs).expect("start");
        let mut inp = Some(ResumeInput::Batch(sagax::ColumnBatch {
            columns: &cols,
            len: 1,
        }));
        loop {
            match run.resume(inp.take(), 64, &mut sink).expect("resume") {
                Step::NeedPage(_) => {
                    inp = Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                }
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected step {other:?}"),
            }
        }
        black_box(run);
    }
    let dt_legacy = t_legacy.elapsed();
    COUNTING.store(false, Ordering::SeqCst);
    let legacy_ops = ALLOC_OPS.load(Ordering::SeqCst);
    let legacy_bytes = ALLOC_BYTES.load(Ordering::SeqCst);

    // 2. Zero-alloc Workspace path: `plan_builder -> prepare_workspace -> start_in_workspace -> resume -> recycle_into`.
    ALLOC_OPS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    let t0 = Instant::now();
    for _ in 0..iters {
        let pb = ws.plan_builder(&[DataType::Int64]).expect("pb");
        let _ = pb.finish_node(&plan_root).expect("finish");
        let prepared = engine.prepare_workspace(&mut ws).expect("prep_ws");
        black_box(prepared);
    }
    let dt_prep = t0.elapsed();
    COUNTING.store(false, Ordering::SeqCst);
    let prep_ops = ALLOC_OPS.load(Ordering::SeqCst);
    let prep_bytes = ALLOC_BYTES.load(Ordering::SeqCst);

    ALLOC_OPS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    let t1 = Instant::now();
    for _ in 0..iters {
        let pb = ws.plan_builder(&[DataType::Int64]).expect("pb");
        let _ = pb.finish_node(&plan_root).expect("finish");
        let mut prepared = engine.prepare_workspace(&mut ws).expect("prep_ws");
        let mut run = prepared
            .start_in_workspace(&mut ws, &p_refs)
            .expect("start_ws");
        let mut inp = Some(ResumeInput::Batch(sagax::ColumnBatch {
            columns: &cols,
            len: 1,
        }));
        loop {
            match run.resume(inp.take(), 64, &mut sink).expect("resume") {
                Step::NeedPage(_) => {
                    inp = Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                }
                Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected step {other:?}"),
            }
        }
        run.recycle_into(&mut ws);
    }
    let dt_full = t1.elapsed();
    COUNTING.store(false, Ordering::SeqCst);
    let full_ops = ALLOC_OPS.load(Ordering::SeqCst);
    let full_bytes = ALLOC_BYTES.load(Ordering::SeqCst);

    println!("=== E7 Allocation Verification (Workspace Scratch Recycling) ===");
    println!(
        "E7 legacy_1row_hit    : {:.1} ns/iter | allocs/iter = {:.2} | bytes/iter = {:.1}",
        dt_legacy.as_secs_f64() * 1e9 / (iters as f64),
        legacy_ops as f64 / (iters as f64),
        legacy_bytes as f64 / (iters as f64),
    );
    println!(
        "E7 ws_prepare_hit_only: {:.1} ns/iter | allocs/iter = {:.2} | bytes/iter = {:.1}",
        dt_prep.as_secs_f64() * 1e9 / (iters as f64),
        prep_ops as f64 / (iters as f64),
        prep_bytes as f64 / (iters as f64),
    );
    println!(
        "E7 ws_full_1row_hit   : {:.1} ns/iter | allocs/iter = {:.2} | bytes/iter = {:.1} | sink_hits={}",
        dt_full.as_secs_f64() * 1e9 / (iters as f64),
        full_ops as f64 / (iters as f64),
        full_bytes as f64 / (iters as f64),
        sink.hits,
    );
    assert_eq!(prep_ops, 0, "prepare_workspace hit must perform 0 allocs");
    assert_eq!(prep_bytes, 0, "prepare_workspace hit must allocate 0 bytes");
    assert_eq!(full_ops, 0, "warm 1-row hot hit must perform 0 allocs");
    assert_eq!(full_bytes, 0, "warm 1-row hot hit must allocate 0 bytes");
}
