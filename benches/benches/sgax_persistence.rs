//! Real-life Cranelift native compilation latency and `.sgax` segment persistence +
//! restart recovery benchmarks.

use std::sync::Arc;

use sagax::jit::JitCompiler;
use sagax::{
    BinaryOp, CacheConfig, CollectionId, DataType, Engine, Expr, FieldId, NativeFilterTerm,
    NativeTermKind, PlanBuilder, PlanNode, StandardDialect,
};
use sagax_benches::{DfvUserDataset, run_bench};

fn main() {
    println!("=== sagax Cranelift compile & .sgax persistence benchmarks ===");

    let Ok(comp) = JitCompiler::new() else {
        println!("JitCompiler unavailable on this platform; skipping native benches.");
        return;
    };

    let terms = [
        NativeFilterTerm {
            col_idx: 0,
            op: BinaryOp::Ge,
            param_idx: 0,
            kind: NativeTermKind::Int64,
        },
        NativeFilterTerm {
            col_idx: 1,
            op: BinaryOp::Lt,
            param_idx: 1,
            kind: NativeTermKind::Int64,
        },
        NativeFilterTerm {
            col_idx: 2,
            op: BinaryOp::Eq,
            param_idx: 2,
            kind: NativeTermKind::Int64,
        },
    ];
    run_bench("cranelift_compile_multi_filter_3terms", 1, 2, 15, 1, || {
        let k = comp.compile_multi_filter(&terms).expect("compile mf");
        k.code.len() as u64
    });

    run_bench("cranelift_compile_fixed_decode_6cols", 1, 2, 15, 1, || {
        let k = comp.compile_fixed_decode(6).expect("compile fd");
        k.code.len() as u64
    });

    // `.sgax` segment write + restart recovery benchmark with 16 distinct compiled plans.
    let ds = DfvUserDataset::generate(16);
    let dialect = Arc::new(StandardDialect::new());
    // The gate runs each process in a fresh directory of its own, and needs the same path length
    // on both sides or the bytes allocated for it differ.
    let dir = std::env::temp_dir().join(if sagax_benches::gate::active() {
        "sagax_bench_sgax".to_owned()
    } else {
        format!(
            "sagax_bench_sgax_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        )
    });
    let _ = std::fs::create_dir_all(&dir);

    let cfg = CacheConfig::dir(&dir)
        .max_bytes(16 * 1024 * 1024)
        .max_memory(8 * 1024 * 1024)
        .segment_size(1024 * 1024)
        .warm_on_open(true)
        .build()
        .expect("dir cache");

    let plans: Vec<Vec<u8>> = (0..16)
        .map(|k| {
            let mut b = Vec::new();
            let root = PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(1), FieldId(4), FieldId(5)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: vec![
                    Expr::Binary {
                        op: BinaryOp::Ge,
                        left: Box::new(Expr::Column(0)),
                        right: Box::new(Expr::Param(0)),
                    },
                    Expr::Binary {
                        op: BinaryOp::Eq,
                        left: Box::new(Expr::Column(((k % 2) + 1) as u16)),
                        right: Box::new(Expr::Param(1)),
                    },
                ],
            };
            let pb = PlanBuilder::new(&mut b, &[DataType::Int64, DataType::Int64]).expect("pb");
            let _ = pb.finish_node(&root).expect("finish");
            b
        })
        .collect();

    {
        let eng = Engine::builder()
            .catalog(Arc::clone(&ds.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::clone(&ds.layouts))
            .cache(cfg.clone())
            .compile_policy(sagax::CompilePolicy::FirstRun)
            .build()
            .expect("write engine");
        let mut ws = eng.workspace();
        let col_refs = ds.column_refs();
        let _ = col_refs.len();
        for p in &plans {
            let _ = eng.prepare(&mut ws, p).expect("prep");
            while eng.run_job() {}
            let _ = eng.prepare(&mut ws, p).expect("reprep");
        }
        // Populate native kernels and persist `.sgax` segments once.
        for p in &plans {
            let prep = eng.prepare(&mut ws, p).expect("prep run");
            let mut run = prep
                .start(
                    &ws,
                    &[sagax::ParamValue::Int64(25), sagax::ParamValue::Int64(1)],
                )
                .expect("start");
            let _ = sagax_benches::drive_column_batch(&mut run, &col_refs, ds.len);
            while eng.run_job() {}
        }
        println!("persisted metrics before close: {:?}", eng.metrics());
    }

    run_bench(
        "sgax_restart_recovery_and_verify_16_plans",
        16,
        1,
        8,
        1,
        || {
            let eng = Engine::builder()
                .catalog(Arc::clone(&ds.catalog) as Arc<dyn sagax::Catalog>)
                .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
                .layouts(Arc::clone(&ds.layouts))
                .cache(cfg.clone())
                .build()
                .expect("reopen engine");
            let mut ws = eng.workspace();
            let mut hits = 0u64;
            for p in &plans {
                let prep = eng.prepare(&mut ws, p).expect("reopen hit");
                if prep.has_native_code() {
                    hits += 1;
                }
            }
            hits
        },
    );

    let _ = std::fs::remove_dir_all(&dir);
}
