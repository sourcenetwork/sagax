// Expected behaviour: master plan 2.4 and the zero-allocation premise. An owned row input longer
// than the budget is admitted a chunk at a time and its rows are moved, never copied: the
// allocations of a run grow with the chunks, not with the rows.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use sagax::{
    AggSpec, AggregateKind, BinaryOp, CappedLedger, CollectionId, DataType, ExecutionKnobs, Expr,
    FieldId, MemorySpillStore, NativeHooks, ParamValue, PipelineDriver, PlanLowerer, PlanNode,
    PlanSpec, Result, ResumeInput, RowSink, ScalarValue, SimdTable, SinkStatus, StandardDialect,
    Step,
};
use sagax_pbt::{SampleHost, sample_catalog};

const ROWS: usize = 1000;

/// The counter is global: runs that measure it take turns.
static TURN: Mutex<()> = Mutex::new(());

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

/// Allocations of one run of `plan` over `ROWS` owned rows, with `cap` rows to a chunk and
/// `budget` rows to a call, and the number of calls it took.
fn allocs_of(
    plan: &PlanSpec,
    params: &[ParamValue<'_>],
    cap: usize,
    budget: usize,
) -> (usize, usize) {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let host = SampleHost::new(Vec::new());
    let prog = Arc::new(
        PlanLowerer::lower(plan, &sample_catalog(1), &StandardDialect::new())
            .expect("the plan lowers"),
    );
    let mut d = PipelineDriver::new(
        prog,
        params,
        Arc::new(StandardDialect::new()),
        host.registry(),
        None,
        Arc::new(CappedLedger::new(8 * 1024 * 1024)),
        Arc::new(MemorySpillStore::new()),
        SimdTable::scalar(),
        ExecutionKnobs {
            chunk_cap: cap,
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
        match d.resume(input.take(), budget, &mut sink).expect("resume") {
            Step::NeedPage(_) => {
                input = rows
                    .take()
                    .map(|rows| ResumeInput::DecodedRows { rows, eof: true });
            }
            Step::Yield => {}
            Step::Done => break,
            other => panic!("unexpected step {other:?}"),
        }
        assert!(calls < 10_000, "run did not finish");
    }
    (ALLOCS.load(Ordering::Relaxed) - before, calls)
}

fn scan() -> PlanNode {
    PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(0), FieldId(1)],
        reverse: false,
        include_meta: false,
    }
}

#[test]
fn owned_rows_over_the_budget_are_moved_not_copied() {
    let plan = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(scan()),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Lt,
                left: Box::new(Expr::Column(1)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    };
    let (allocs, calls) = allocs_of(&plan, &[ParamValue::Int64(-1)], 64, 100);
    // A fixed set-up and no vector a chunk; a copy of every row would be over a thousand.
    assert!(allocs <= 64, "{allocs} allocations in {calls} calls");
}

#[test]
fn a_buffer_feeding_a_stage_allocates_nothing_a_chunk() {
    let group = PlanNode::Aggregate {
        input: Box::new(scan()),
        group_by: vec![Expr::Column(0)],
        aggs: vec![AggSpec {
            kind: AggregateKind::Sum,
            expr: Some(Expr::Column(1)),
            filter: None,
        }],
        keep_group_members: false,
    };
    let grouped = PlanSpec {
        param_types: Vec::new(),
        root: group.clone(),
    };
    let projected = PlanSpec {
        param_types: Vec::new(),
        root: PlanNode::Project {
            input: Box::new(group),
            exprs: vec![Expr::Column(1), Expr::Column(0)],
        },
    };
    // What the stage over the group buffer adds to the run of the group alone.
    let stage = |cap| {
        allocs_of(&projected, &[], cap, 100).0 as i64 - allocs_of(&grouped, &[], cap, 100).0 as i64
    };
    // 1000 groups: a vector a chunk would add 250 allocations at 4 rows a chunk over 16 at 64.
    let (small, large) = (stage(4), stage(64));
    assert!(
        small <= large + 64,
        "the stage adds {small} allocations at 4 rows a chunk, {large} at 64"
    );
}
