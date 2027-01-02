//! Real-life benchmarks for plan encoding, `kovan` wait-free `Engine::prepare` hits,
//! cold misses (`decode -> TypeChecker -> PlanLowerer -> encode`), and 8-thread concurrent hits.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

use sagax::{
    BinaryOp, CacheConfig, Catalog, CollectionId, DataType, Engine, Expr, FieldId, LayoutRegistry,
    PlanNode, StandardDialect,
};
use sagax_benches::{DfvUserDataset, build_user_filter_plan, run_bench};

fn main() {
    println!("=== sagax plan & cache benchmarks ===");
    let ds = DfvUserDataset::generate(16);
    let dialect = Arc::new(StandardDialect::new());

    // 1. Single-pass zero-intermediate-AST PlanBuilder into reused scratch buffer.
    let plan_root = PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(6)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![
                Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                },
                Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(2)),
                    right: Box::new(Expr::Param(1)),
                },
            ],
        }),
        exprs: vec![Expr::Column(0), Expr::Column(1), Expr::Column(2)],
    };
    let engine = Engine::builder()
        .catalog(Arc::clone(&ds.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&ds.layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(32 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .expect("mem cache"),
        )
        .build()
        .expect("build engine");

    let mut ws = engine.workspace();
    run_bench("plan_builder_canonical_encode", 1, 200, 100, 1000, || {
        let pb = ws
            .plan_builder(&[DataType::Int64, DataType::Float64])
            .expect("builder");
        let canonical = pb.finish_node(&plan_root).expect("finish");
        canonical.as_bytes().len() as u64
    });

    // Warm the query cache with 1 plan and pump background add job.
    let canonical_bytes = build_user_filter_plan(0, 1, 2);
    let _ = engine
        .prepare(&mut ws, &canonical_bytes)
        .expect("warmup miss");
    while engine.run_job() {}

    // 2. Single-thread wait-free Engine::prepare cache hit.
    run_bench("engine_prepare_kovan_hit_1t", 1, 1_000, 200, 1_000, || {
        let p = engine
            .prepare(&mut ws, &canonical_bytes)
            .expect("prepare hit");
        p.program().pipelines.len() as u64
    });

    // 3. Cold miss: unique plan shape compiled end-to-end via decode + TypeChecker + Lowerer + encode.
    let mut cold_id = 0usize;
    let cold_plans: Vec<Vec<u8>> = (0..64)
        .map(|k| {
            let mut b = Vec::new();
            let root = PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1), FieldId(4)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: vec![
                    Expr::Binary {
                        op: BinaryOp::Gt,
                        left: Box::new(Expr::Column(1)),
                        right: Box::new(Expr::Param(0)),
                    },
                    Expr::Binary {
                        op: BinaryOp::Eq,
                        left: Box::new(Expr::Column(2)),
                        right: Box::new(Expr::Param((k % 2 + 1) as u16)),
                    },
                ],
            };
            let pb = sagax::PlanBuilder::new(
                &mut b,
                &[DataType::Int64, DataType::Int64, DataType::Int64],
            )
            .expect("cold pb");
            let _ = pb.finish_node(&root).expect("cold finish");
            b
        })
        .collect();
    let cold_engine = Engine::builder()
        .catalog(Arc::clone(&ds.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::new(LayoutRegistry::new()))
        .cache(
            CacheConfig::memory()
                .max_memory(32 * 1024 * 1024)
                .build()
                .expect("cold cache"),
        )
        .build()
        .expect("cold engine");
    run_bench("engine_prepare_cold_miss_full_compile", 1, 5, 30, 1, || {
        // Bump catalog version cleanly per iteration so key is always a true miss!
        cold_id += 1;
        let mut fresh_cat = sagax::MemoryCatalog::new(cold_id as u64 + 10);
        if let Some(col) = ds.catalog.collection(CollectionId(1)) {
            fresh_cat.insert_collection(col.clone());
        }
        cold_engine.update_catalog(Arc::new(fresh_cat));
        let plan = &cold_plans[cold_id % cold_plans.len()];
        let p = cold_engine
            .prepare(&mut ws, plan)
            .expect("cold miss prepare");
        p.program().pipelines.len() as u64
    });

    // 4. 8-thread concurrent wait-free Engine::prepare hits.
    if sagax_benches::gate::excluded("engine_prepare_kovan_hit_8t_concurrent") {
        return;
    }
    let engine = Arc::new(engine);
    let bytes_arc = Arc::new(canonical_bytes);
    let total_ops = Arc::new(AtomicU64::new(0));
    let threads = 8usize;
    let iters_per_thread = 100_000usize;
    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let eng = Arc::clone(&engine);
        let plan = Arc::clone(&bytes_arc);
        let ops = Arc::clone(&total_ops);
        handles.push(thread::spawn(move || {
            let mut lws = eng.workspace();
            let mut sum = 0u64;
            for _ in 0..iters_per_thread {
                let prep = eng.prepare(&mut lws, &plan).expect("8t hit");
                sum = sum.wrapping_add(prep.program().pipelines.len() as u64);
            }
            ops.fetch_add(iters_per_thread as u64, Ordering::Relaxed);
            sum
        }));
    }
    let mut chk = 0u64;
    for h in handles {
        chk = chk.wrapping_add(h.join().expect("join"));
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    let done = total_ops.load(Ordering::Relaxed);
    let rate = (done as f64) / elapsed_s / 1e6;
    println!(
        "{:<48} | total {:6.2} ms | {:.2} M prepares/s ({} ops, chk={})",
        "engine_prepare_kovan_hit_8t_concurrent",
        elapsed_s * 1e3,
        rate,
        done,
        chk,
    );
}
