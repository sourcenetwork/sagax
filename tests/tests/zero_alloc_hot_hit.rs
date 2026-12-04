//! Dedicated integration binary asserting **0 heap allocations and 0 allocated bytes**
//! on a warm 1-row hot cache hit using `Workspace` pooling.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;
use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, ColumnBatch, ColumnBufferRef, DataType,
    Engine, Expr, FieldId, FieldSchema, MemoryCatalog, ParamValue, PlanNode, ResumeInput, RowSink,
    ScalarValue, SinkStatus, StandardDialect, Step,
};

struct CountingAlloc;

thread_local! {
    /// Set on the thread that measures. The harness reports a finished test from its own thread,
    /// which allocates, so a process-wide switch would count that as the run's.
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

#[derive(Default)]
struct NoAllocSink {
    hits: u64,
}

impl RowSink for NoAllocSink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.hits += row.len() as u64;
        Ok(SinkStatus::Ok)
    }
}

#[test]
fn warm_1row_hot_hit_allocates_zero_heap_bytes() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "Users".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(1),
                name: "age".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(2),
                name: "region".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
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

    let plan_root = PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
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
        exprs: vec![Expr::Column(0), Expr::Column(1)],
    };

    let mut ws = engine.workspace();
    {
        let pb = ws.plan_builder(&[DataType::Int64]).unwrap();
        let _ = pb.finish_node(&plan_root).unwrap();
    }
    let _ = engine.prepare_workspace(&mut ws).unwrap();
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
            FieldId(2),
            ColumnBufferRef::Int64 {
                values: &regions,
                validity: &[],
            },
        ),
    ];
    let params = [ParamValue::Int64(18)];
    let mut sink = NoAllocSink::default();

    for _ in 0..20 {
        let pb = ws.plan_builder(&[DataType::Int64]).unwrap();
        let _ = pb.finish_node(&plan_root).unwrap();
        let prepared = engine.prepare_workspace(&mut ws).unwrap();
        let mut run = prepared.start_in_workspace(&mut ws, &params).unwrap();
        let mut inp = Some(ResumeInput::Batch(ColumnBatch {
            columns: &cols,
            len: 1,
        }));
        loop {
            match run.resume(inp.take(), 64, &mut sink).unwrap() {
                Step::NeedPage(_) => {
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
        run.recycle_into(&mut ws);
    }

    ALLOC_OPS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(true));
    for _ in 0..200 {
        let pb = ws.plan_builder(&[DataType::Int64]).unwrap();
        let _ = pb.finish_node(&plan_root).unwrap();
        let prepared = engine.prepare_workspace(&mut ws).unwrap();
        let mut run = prepared.start_in_workspace(&mut ws, &params).unwrap();
        let mut inp = Some(ResumeInput::Batch(ColumnBatch {
            columns: &cols,
            len: 1,
        }));
        loop {
            match run.resume(inp.take(), 64, &mut sink).unwrap() {
                Step::NeedPage(_) => {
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
        run.recycle_into(&mut ws);
    }
    COUNTING.with(|c| c.set(false));

    assert_eq!(
        ALLOC_OPS.load(Ordering::SeqCst),
        0,
        "expected 0 heap alloc ops"
    );
    assert_eq!(
        ALLOC_BYTES.load(Ordering::SeqCst),
        0,
        "expected 0 allocated bytes"
    );
    assert!(sink.hits > 0);
}

/// A hit on a plan whose native code is loaded: `prepare`, `start`, `resume` and the drop allocate
/// nothing, the tier switch included (the run holds no kernel, so it clones none).
#[test]
fn warm_1row_hit_with_native_code_loaded_allocates_zero_heap_bytes() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "Users".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(1),
                name: "age".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(2),
                name: "region".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
        ],
    });
    let engine = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .compile_policy(sagax::CompilePolicy::FirstRun)
        .force_jit_multi_filter(true)
        .build()
        .unwrap();

    let plan_root = PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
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
        exprs: vec![Expr::Column(0), Expr::Column(1)],
    };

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
            FieldId(2),
            ColumnBufferRef::Int64 {
                values: &regions,
                validity: &[],
            },
        ),
    ];
    let params = [ParamValue::Int64(18)];
    let mut sink = NoAllocSink::default();
    let mut ws = engine.workspace();

    let hit = |ws: &mut sagax::Workspace, sink: &mut NoAllocSink| {
        let pb = ws.plan_builder(&[DataType::Int64]).unwrap();
        let _ = pb.finish_node(&plan_root).unwrap();
        let prepared = engine.prepare_workspace(ws).unwrap();
        let loaded = prepared.has_native_code();
        let mut run = prepared.start_in_workspace(ws, &params).unwrap();
        let mut inp = Some(ResumeInput::Batch(ColumnBatch {
            columns: &cols,
            len: 1,
        }));
        loop {
            match run.resume(inp.take(), 64, sink).unwrap() {
                Step::NeedPage(_) => {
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
        loaded
    };

    // Warm until the plan's code is published, so every counted hit starts with code loaded.
    let mut loaded = false;
    for _ in 0..20 {
        loaded = hit(&mut ws, &mut sink);
        while engine.run_job() {}
        if loaded {
            break;
        }
    }
    assert!(loaded, "the plan never got native code");
    for _ in 0..20 {
        assert!(hit(&mut ws, &mut sink));
    }

    ALLOC_OPS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(true));
    for _ in 0..200 {
        let _ = hit(&mut ws, &mut sink);
    }
    COUNTING.with(|c| c.set(false));

    assert_eq!(
        ALLOC_OPS.load(Ordering::SeqCst),
        0,
        "expected 0 heap alloc ops"
    );
    assert_eq!(
        ALLOC_BYTES.load(Ordering::SeqCst),
        0,
        "expected 0 allocated bytes"
    );
    assert!(sink.hits > 0);
}
