//! The hot worker's latency while another thread compiles plans and churns the disk cache.
//!
//! This test is alone in its file on purpose: it bounds a wall-clock time, and a test binary runs
//! its tests on concurrent threads. Beside a test that starts many threads, on a machine with two
//! cores, the measuring thread waits for a core longer than the bound and the test fails with
//! nothing wrong in the engine.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use sagax::{
    BinaryOp, CacheConfig, CollectionId, DataType, Engine, Expr, FieldId, MemoryRowSink,
    ParamValue, PlanNode, PlanSpec, ResumeInput, ScalarValue,
};

#[test]
fn pinned_worker_latency_isolation_under_background_compile_and_disk_churn() {
    let fx = Arc::new(common::TestFixture::build(32));
    let dir = std::env::temp_dir().join(format!("sagax_top_p7_iso_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let seg = 32 * 1024;
    let eng = Arc::new(
        Engine::builder()
            .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::clone(&fx.layouts))
            .cache(
                CacheConfig::dir(&dir)
                    .max_bytes(4 * seg as u64)
                    .max_memory(4 * 1024 * 1024)
                    .segment_size(seg)
                    .build()
                    .unwrap(),
            )
            .compile_policy(sagax::CompilePolicy::FirstRun)
            .force_jit_multi_filter(true)
            .build()
            .unwrap(),
    );

    let hot_plan = common::encode_spec(&PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(3),
                projection: vec![FieldId(20), FieldId(21)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Gt,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    });
    let mut warm_ws = eng.workspace();
    let _ = common::drive_engine(
        &eng,
        &mut warm_ws,
        &hot_plan,
        &[ParamValue::Int64(10)],
        &fx,
        64,
    );
    while eng.run_job() {}

    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let eng_bg = Arc::clone(&eng);
    let bg_thread = std::thread::spawn(move || {
        let mut ws = eng_bg.workspace();
        let mut i = 0u64;
        while !stop_bg.load(Ordering::Relaxed) {
            let p = common::encode_spec(&PlanSpec {
                param_types: vec![DataType::Int64],
                root: PlanNode::Limit {
                    input: Box::new(PlanNode::Filter {
                        input: Box::new(PlanNode::Scan {
                            collection: CollectionId(3),
                            projection: vec![FieldId(20), FieldId(21)],
                            reverse: false,
                            include_meta: false,
                        }),
                        predicates: (0..=((i % 3) + 1))
                            .map(|_| Expr::Binary {
                                op: BinaryOp::Ge,
                                left: Box::new(Expr::Column(0)),
                                right: Box::new(Expr::Param(0)),
                            })
                            .collect(),
                    }),
                    limit_param: 0,
                    offset_param: 0,
                },
            });
            let prep = eng_bg.prepare(&mut ws, &p).unwrap();
            let mut run = prep
                .start_in_workspace(&mut ws, &[ParamValue::Int64(1)])
                .unwrap();
            let mut sink = MemoryRowSink::default();
            let _ = run.resume(
                Some(ResumeInput::DecodedRows {
                    rows: vec![vec![ScalarValue::Int64(5), ScalarValue::Int64(50)]],
                    eof: true,
                }),
                10,
                &mut sink,
            );
            run.recycle_into(&mut ws);
            while eng_bg.run_job() {}
            i += 1;
        }
    });

    let mut max_hit = Duration::ZERO;
    for _ in 0..500 {
        let t0 = Instant::now();
        let out = common::drive_engine(
            &eng,
            &mut warm_ws,
            &hot_plan,
            &[ParamValue::Int64(10)],
            &fx,
            64,
        );
        let dt = t0.elapsed();
        if dt > max_hit {
            max_hit = dt;
        }
        assert_eq!(out.len(), 22);
    }
    stop.store(true, Ordering::Relaxed);
    bg_thread.join().unwrap();
    assert!(
        max_hit < Duration::from_millis(50),
        "hot worker stalled under churn: {max_hit:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
