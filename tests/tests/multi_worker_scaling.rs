mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use sagax::{
    BinaryOp, CacheConfig, CollectionId, DataType, Engine, Expr, FieldId, ParamValue, PlanNode,
    PlanSpec,
};

#[test]
fn multi_worker_scaling_1_4_16_64_threads_exact_parity() {
    let fx = Arc::new(common::TestFixture::build(24));
    let spec = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(3),
                projection: vec![FieldId(20), FieldId(21)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Ge,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    };
    let expected = common::assert_three_way_parity(&fx, &spec, &[ParamValue::Int64(10)]);
    let plan_bytes = Arc::new(common::encode_spec(&spec));

    for workers in [1usize, 4, 16, 64] {
        let eng = Arc::new(
            Engine::builder()
                .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
                .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
                .layouts(Arc::clone(&fx.layouts))
                .cache(
                    CacheConfig::memory()
                        .max_memory(8 * 1024 * 1024)
                        .build()
                        .unwrap(),
                )
                .compile_policy(sagax::CompilePolicy::FirstRun)
                .force_jit_multi_filter(true)
                .build()
                .unwrap(),
        );
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let eng_bg = Arc::clone(&eng);
        let bg = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                if !eng_bg.run_job() {
                    std::thread::yield_now();
                }
            }
        });

        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let e = Arc::clone(&eng);
                let pb = Arc::clone(&plan_bytes);
                let f = Arc::clone(&fx);
                let exp = expected.clone();
                std::thread::spawn(move || {
                    let mut ws = e.workspace();
                    for _ in 0..25 {
                        let got =
                            common::drive_engine(&e, &mut ws, &pb, &[ParamValue::Int64(10)], &f, 8);
                        assert_eq!(got, exp);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        bg.join().unwrap();
    }
}
