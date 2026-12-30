//! A run holds no kernel between calls: it keeps the generation its stage table was filled from,
//! reads the slot under a guard for one `resume`, and a switch in either direction allocates
//! nothing and does not keep a segment mapping alive.

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, ColumnBatch, ColumnBufferRef, DataChunk,
    DataType, Engine, Expr, FieldId, FieldSchema, MemoryCatalog, ParamValue, PlanNode,
    PreparedPlan, ResumeInput, RowSink, ScalarValue, SinkStatus, StandardDialect, Step, Workspace,
};

thread_local! {
    // Const-initialised cells without a destructor: reading them inside the allocator allocates
    // nothing, and counting on this thread only keeps other tests of the binary out of the count.
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.try_with(Cell::get).unwrap_or(false) {
            let _ = ALLOCS.try_with(|n| n.set(n.get() + 1));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// Counts rows; with `full` set it answers `Full` after each, so a call ends inside the chunk.
#[derive(Default)]
struct CountSink {
    rows: u64,
    full: bool,
}

impl RowSink for CountSink {
    fn emit_chunk(&mut self, _chunk: &DataChunk) -> crate::Result<Option<usize>> {
        Ok(None)
    }

    fn emit_row(&mut self, _row: &[ScalarValue]) -> crate::Result<SinkStatus> {
        self.rows += 1;
        Ok(if self.full {
            SinkStatus::Full
        } else {
            SinkStatus::Ok
        })
    }
}

fn engine() -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "Users".to_owned(),
        fields: (1..=2)
            .map(|i| FieldSchema {
                id: FieldId(i),
                name: format!("f{i}"),
                data_type: DataType::Int64,
                nullable: false,
            })
            .collect(),
    });
    Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .compile_policy(crate::CompilePolicy::FirstRun)
        .force_jit_multi_filter(true)
        .build()
        .unwrap()
}

/// `SELECT f1, f2 WHERE f1 >= $0`.
fn plan() -> PlanNode {
    PlanNode::Project {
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
    }
}

const ROWS: usize = 16;

fn prepare<'e>(engine: &'e Engine, ws: &mut Workspace, plan: &PlanNode) -> PreparedPlan<'e> {
    ws.plan_builder(&[DataType::Int64])
        .unwrap()
        .finish_node(plan)
        .unwrap();
    engine.prepare_workspace(ws).unwrap()
}

/// Run the plan once over `cols` to its end, interpreted or native as the record says.
fn run_once(
    engine: &Engine,
    ws: &mut Workspace,
    plan: &PlanNode,
    params: &[ParamValue<'_>],
    cols: &[(FieldId, ColumnBufferRef<'_>)],
) {
    let prepared = prepare(engine, ws, plan);
    let mut run = prepared.start_in_workspace(ws, params).unwrap();
    // Full after each row: the run holds a chunk at every call, which grows the pooled scratch
    // the counted run then reuses.
    let mut sink = CountSink {
        full: true,
        ..CountSink::default()
    };
    let mut eof = false;
    loop {
        let input = if eof {
            ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true,
            }
        } else {
            ResumeInput::Batch(ColumnBatch {
                columns: cols,
                len: ROWS,
            })
        };
        match run.resume(Some(input), 64, &mut sink).unwrap() {
            Step::NeedPage(_) => eof = true,
            Step::Yield => {}
            Step::Done => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(sink.rows, ROWS as u64);
    run.recycle_into(ws);
}

/// Run and compile until the plan has native code; fail if it never does.
fn warm_native(
    engine: &Engine,
    ws: &mut Workspace,
    plan: &PlanNode,
    params: &[ParamValue<'_>],
    cols: &[(FieldId, ColumnBufferRef<'_>)],
) {
    for _ in 0..20 {
        run_once(engine, ws, plan, params, cols);
        while engine.run_job() {}
        if prepare(engine, ws, plan).has_native_code() {
            return;
        }
    }
    panic!("the plan never got native code");
}

#[test]
fn a_run_that_switches_tier_at_every_resume_allocates_nothing() {
    let engine = engine();
    let mut ws = engine.workspace();
    let plan = plan();
    let ages = [42i64; ROWS];
    let regions = [7i64; ROWS];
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
    warm_native(&engine, &mut ws, &plan, &params, &cols);

    let prepared = prepare(&engine, &mut ws, &plan);
    let record = &prepared.record;
    let saved = (*record.native_slot.load().expect("native code is loaded")).clone();
    let mut run = prepared.start_in_workspace(&mut ws, &params).unwrap();
    let mut sink = CountSink {
        full: true,
        ..CountSink::default()
    };
    ALLOCS.with(|n| n.set(0));
    let (mut resumes, mut eof) = (0u32, false);
    loop {
        // The switch itself is made outside the count: the clone and the retire belong to the
        // job that publishes, not to the run.
        if resumes.is_multiple_of(2) {
            record.native_slot.store_none();
        } else {
            record.publish_kernel(saved.clone()).unwrap();
        }
        let input = if eof {
            ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true,
            }
        } else {
            ResumeInput::Batch(ColumnBatch {
                columns: &cols,
                len: ROWS,
            })
        };
        COUNTING.with(|c| c.set(true));
        let step = run.resume(Some(input), 64, &mut sink).unwrap();
        COUNTING.with(|c| c.set(false));
        resumes += 1;
        match step {
            Step::NeedPage(_) => eof = true,
            Step::Yield => {}
            Step::Done => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    assert!(
        resumes as usize > ROWS,
        "every kept row ends a call, so the run switches at each of them"
    );
    assert_eq!(sink.rows, ROWS as u64);
    assert_eq!(ALLOCS.with(Cell::get), 0, "a switch must not allocate");
    run.recycle_into(&mut ws);
}

#[test]
fn an_evicted_mapping_is_released_while_a_suspended_run_holds_code_from_it() {
    let engine = engine();
    let mut ws = engine.workspace();
    let plan = plan();
    let ages = [42i64; ROWS];
    let regions = [7i64; ROWS];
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
    warm_native(&engine, &mut ws, &plan, &params, &cols);

    let prepared = prepare(&engine, &mut ws, &plan);
    let mapping = Arc::downgrade(&prepared.record.native_slot.load().expect("code").mapping);
    let mut run = prepared.start_in_workspace(&mut ws, &params).unwrap();
    let mut sink = CountSink {
        full: true,
        ..CountSink::default()
    };
    let batch = || {
        ResumeInput::Batch(ColumnBatch {
            columns: &cols,
            len: ROWS,
        })
    };
    // The run is suspended inside a chunk, with the native tier active.
    assert!(matches!(
        run.resume(Some(batch()), 64, &mut sink).unwrap(),
        Step::Yield
    ));
    // What eviction does to a record: the slot is emptied.
    prepared.record.native_slot.store_none();
    let deadline = Instant::now() + Duration::from_secs(5);
    while mapping.strong_count() != 0 {
        assert!(
            Instant::now() < deadline,
            "the suspended run keeps the evicted mapping alive"
        );
        // A read of the slot lets the reclaimer run.
        let _ = prepared.record.native_slot.load();
        kovan::flush();
        std::thread::yield_now();
    }
    // The run continues on the interpreter and finishes with every row.
    let mut eof = false;
    loop {
        let input = if eof {
            ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true,
            }
        } else {
            batch()
        };
        match run.resume(Some(input), 64, &mut sink).unwrap() {
            Step::NeedPage(_) => eof = true,
            Step::Yield => {}
            Step::Done => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(sink.rows, ROWS as u64);
    run.recycle_into(&mut ws);
}
