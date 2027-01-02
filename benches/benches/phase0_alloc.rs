//! Phase 0 E7: exact allocation count & latency on a 1-row hot cache hit BEFORE Stage 3 optimization.

use core::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, ColumnBufferRef, DataType, Engine, Expr, FieldId,
    LayoutRegistry, ParamValue, PlanNode, ResumeInput, RowSink, SinkStatus, StandardDialect, Step,
};
use sagax_benches::gate;
use sagax_benches::row_shapes::{self, Kind, PAGE, PlaceholderFallback};
use sagax_benches::{DfvUserDataset, drive_dfv_pages};

// Under the gate the harness installs this allocator itself.
#[cfg(not(feature = "gate"))]
#[global_allocator]
static GLOBAL: gate::CountingAlloc = gate::CountingAlloc;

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
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .expect("mem cache"),
        )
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
        let prepared = engine.prepare_workspace(&mut ws).expect("prep");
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
    let t_legacy = Instant::now();
    let (legacy_ops, legacy_bytes) = gate_case("e7_legacy_1row_hit", iters, |iters| for _ in 0..iters {
        let prepared = engine.prepare(&mut ws, &plan_bytes_copy).expect("prep");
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
    });
    let dt_legacy = t_legacy.elapsed();

    // 2. Zero-alloc Workspace path: `plan_builder -> prepare_workspace -> start_in_workspace -> resume -> recycle_into`.
    let t0 = Instant::now();
    let (prep_ops, prep_bytes) = gate_case("e7_ws_prepare_hit_only", iters, |iters| for _ in 0..iters {
        let pb = ws.plan_builder(&[DataType::Int64]).expect("pb");
        let _ = pb.finish_node(&plan_root).expect("finish");
        let prepared = engine.prepare_workspace(&mut ws).expect("prep_ws");
        black_box(prepared);
    });
    let dt_prep = t0.elapsed();

    let t1 = Instant::now();
    let (full_ops, full_bytes) = gate_case("e7_ws_full_1row_hit", iters, |iters| for _ in 0..iters {
        let pb = ws.plan_builder(&[DataType::Int64]).expect("pb");
        let _ = pb.finish_node(&plan_root).expect("finish");
        let prepared = engine.prepare_workspace(&mut ws).expect("prep_ws");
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
    });
    let dt_full = t1.elapsed();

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

    for n in [3usize, 10, 20] {
        for legacy in [false, true] {
            dfv_row_page_shape(n, legacy);
        }
    }
}

/// Allocations of one warm workspace run over `PAGES` pages of 256 `DFV\x01` documents with `n`
/// fields. The filter keeps 1 percent of the documents (first field below 1 of 0..100) and the
/// projection holds the first field, a 5-byte string and, from 10 fields on, a 40-byte string.
/// With `legacy`, 10 documents per page are legacy blobs decoded by the host fallback.
fn dfv_row_page_shape(n: usize, legacy: bool) {
    let catalog = row_shapes::make_catalog(n);
    let spec = row_shapes::make_spec(Kind::Dfv1, n);
    let mut reg = LayoutRegistry::new();
    reg.register(spec);
    let engine = Engine::builder()
        .catalog(Arc::new(catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::new(StandardDialect::new()) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::new(reg))
        .fallback_decoder(Arc::new(PlaceholderFallback(n)))
        .cache(CacheConfig::memory().max_memory(8 * 1024 * 1024).load_mode(sagax::LoadMode::InterpreterOnly).build().expect("mem cache"))
        .build()
        .expect("build engine");
    let projection: Vec<FieldId> =
        if n >= 10 { vec![FieldId(0), FieldId(1), FieldId(5)] } else { vec![FieldId(0), FieldId(1)] };
    let exprs = (0..projection.len() as u16).map(Expr::Column).collect();
    let plan_root = PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection,
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Lt,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        }),
        exprs,
    };
    let mut rows = row_shapes::make_rows(Kind::Dfv1, n, false, 0);
    if legacy {
        for page in rows.chunks_mut(PAGE) {
            for r in (0..page.len()).step_by(25).take(10) {
                page[r] = row_shapes::legacy_blob();
            }
        }
    }
    let entries = row_shapes::row_entries(&rows);
    let params = [ParamValue::Int64(1)];
    let mut ws = engine.workspace();
    let mut run_once = || {
        let pb = ws.plan_builder(&[DataType::Int64]).expect("pb");
        let _ = pb.finish_node(&plan_root).expect("finish");
        let prepared = engine.prepare_workspace(&mut ws).expect("prep");
        let mut run = prepared.start_in_workspace(&mut ws, &params).expect("start");
        let counts = black_box(drive_dfv_pages(&mut run, &entries, PAGE));
        run.recycle_into(&mut ws);
        counts
    };
    for _ in 0..20 {
        run_once();
    }
    let runs = 100u64;
    let mut matched = 0;
    let name = format!("e7_dfv1_row_page_256/f{n}/legacy{}", u8::from(legacy) * 10);
    let (ops, bytes) = gate_case(&name, runs, |runs| for _ in 0..runs {
        matched = run_once().0;
    });
    println!(
        "E7 dfv1_row_page_256/f{n}/legacy{}: allocs/run = {:.2} | bytes/run = {:.1} | rows matched = {matched}",
        u8::from(legacy) * 10,
        ops as f64 / runs as f64,
        bytes as f64 / runs as f64,
    );
}

/// Runs a measured loop as a gate case, outside the gate `iters` times as written. Returns the
/// allocations and bytes of the loop, both zero when the gate leaves the case out.
fn gate_case(name: &str, iters: u64, body: impl FnOnce(u64)) -> (u64, u64) {
    gate::claim(name).map_or((0, 0), |case| case.measure(iters, body))
}
