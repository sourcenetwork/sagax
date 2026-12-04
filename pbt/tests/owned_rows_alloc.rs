// Expected behaviour: master plan 2.4 and the zero-allocation premise. An owned row input longer
// than the budget is admitted a chunk at a time and its rows are moved, never copied: the
// allocations of a run grow with the chunks, not with the rows.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use sagax::{
    BinaryOp, CappedLedger, CollectionId, DataType, ExecutionKnobs, Expr, FieldId,
    MemorySpillStore, NativeHooks, ParamValue, PipelineDriver, PlanLowerer, PlanNode, PlanSpec,
    Result, ResumeInput, RowSink, ScalarValue, SimdTable, SinkStatus, StandardDialect, Step,
};
use sagax_pbt::{SampleHost, sample_catalog};

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

struct Counting;

// SAFETY: every method forwards to the system allocator with the same arguments.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

struct NullSink;

impl RowSink for NullSink {
    fn emit_row(&mut self, _row: &[ScalarValue]) -> Result<SinkStatus> {
        Ok(SinkStatus::Ok)
    }
}

#[test]
fn owned_rows_over_the_budget_are_moved_not_copied() {
    const ROWS: usize = 1000;
    const CAP: usize = 64;
    let host = SampleHost::new(Vec::new());
    let plan = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Lt,
                left: Box::new(Expr::Column(1)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    };
    let params = [ParamValue::Int64(-1)];
    let prog = Arc::new(
        PlanLowerer::lower(&plan, &sample_catalog(1), &StandardDialect::new())
            .expect("the plan lowers"),
    );
    let mut d = PipelineDriver::new(
        prog,
        &params,
        Arc::new(StandardDialect::new()),
        host.registry(),
        None,
        Arc::new(CappedLedger::new(8 * 1024 * 1024)),
        Arc::new(MemorySpillStore::new()),
        SimdTable::scalar(),
        ExecutionKnobs {
            chunk_cap: CAP,
            ..ExecutionKnobs::default()
        },
        NativeHooks::default(),
        65536,
    )
    .expect("the driver builds");
    let rows: Vec<Vec<ScalarValue>> = (0..ROWS as i64)
        .map(|i| {
            vec![
                ScalarValue::String(format!("d{i:04}")),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    let mut sink = NullSink;
    let mut input = None;
    let mut calls = 0usize;
    let mut rows = Some(rows);
    let before = ALLOCS.load(Ordering::Relaxed);
    loop {
        calls += 1;
        match d.resume(input.take(), 100, &mut sink).expect("resume") {
            Step::NeedPage(_) => {
                input = rows
                    .take()
                    .map(|rows| ResumeInput::DecodedRows { rows, eof: true });
            }
            Step::Yield => {}
            Step::Done => break,
            other => panic!("unexpected step {other:?}"),
        }
        assert!(calls < 1000, "run did not finish");
    }
    let allocs = ALLOCS.load(Ordering::Relaxed) - before;
    let chunks = ROWS.div_ceil(CAP);
    // One vector a chunk plus a fixed set-up; a copy of every row would be over a thousand.
    assert!(
        allocs <= 2 * chunks + 64,
        "{allocs} allocations in {calls} calls for {chunks} chunks"
    );
}
