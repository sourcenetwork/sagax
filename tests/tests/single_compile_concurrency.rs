mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};

use sagax::{
    ArtifactOrigin, BinaryOp, CacheConfig, CollectionId, Engine, Expr, FieldId, ParamValue,
    PlanArtifact, PlanNode, PlanSpec, ReferenceEvaluator,
};

fn build_filter_spec(op: BinaryOp, proj: [u32; 2]) -> PlanSpec {
    PlanSpec {
        param_types: vec![sagax::DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(3),
                projection: vec![FieldId(proj[0]), FieldId(proj[1])],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    }
}

fn eval_ref(fx: &common::TestFixture, spec: &PlanSpec, param: i64) -> sagax::Digest32 {
    let host = fx.host();
    let rows = ReferenceEvaluator::new(&*fx.dialect, &host)
        .eval(spec, &[ParamValue::Int64(param)], None)
        .unwrap();
    common::digest_rows(&rows)
}

#[test]
fn same_query_compiles_at_most_once_across_concurrent_worker_threads() {
    let fx = Arc::new(common::TestFixture::build(32));
    let spec = build_filter_spec(BinaryOp::Gt, [20, 21]);
    let plan_bytes = Arc::new(common::encode_spec(&spec));
    let expected_digest = eval_ref(&fx, &spec, 10);

    let cfg = CacheConfig::memory()
        .max_memory(8 * 1024 * 1024)
        .build()
        .unwrap();

    let engine = Arc::new(
        Engine::builder()
            .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::clone(&fx.layouts))
            .cache(cfg)
            .compile_policy(sagax::CompilePolicy::FirstRun)
            .force_jit_multi_filter(true)
            .build()
            .unwrap(),
    );

    const WORKERS: usize = 16;
    const BG_THREADS: usize = 4;
    let start_barrier = Arc::new(Barrier::new(WORKERS + BG_THREADS));
    let stop_bg = Arc::new(AtomicBool::new(false));

    let mut bg_handles = Vec::with_capacity(BG_THREADS);
    for _ in 0..BG_THREADS {
        let eng = Arc::clone(&engine);
        let b = Arc::clone(&start_barrier);
        let stop = Arc::clone(&stop_bg);
        bg_handles.push(std::thread::spawn(move || {
            b.wait();
            while !stop.load(Ordering::Acquire) {
                if !eng.run_job() {
                    std::thread::yield_now();
                }
            }
            while eng.run_job() {}
        }));
    }

    let mut worker_handles = Vec::with_capacity(WORKERS);
    for _ in 0..WORKERS {
        let eng = Arc::clone(&engine);
        let fx_w = Arc::clone(&fx);
        let plan = Arc::clone(&plan_bytes);
        let b = Arc::clone(&start_barrier);
        worker_handles.push(std::thread::spawn(move || {
            let mut ws = sagax::Workspace::new();
            b.wait();
            let mut last_digest = common::digest_rows(&[]);
            for _ in 0..6 {
                let rows = common::drive_engine(
                    &eng,
                    &mut ws,
                    &plan,
                    &[sagax::ParamValue::Int64(10)],
                    &fx_w,
                    8,
                );
                last_digest = common::digest_rows(&rows);
                assert_eq!(last_digest, expected_digest);
            }
            last_digest
        }));
    }

    for h in worker_handles {
        assert_eq!(h.join().unwrap(), expected_digest);
    }
    stop_bg.store(true, Ordering::Release);
    for h in bg_handles {
        h.join().unwrap();
    }

    let metrics = engine.metrics();
    assert_eq!(
        metrics.cache.index_len, 1,
        "concurrent cold workers must coalesce onto 1 canonical cache entry"
    );
    assert!(
        metrics.cache.compiles <= 1,
        "exact same query compiled {} times across worker threads (must be <= 1)",
        metrics.cache.compiles
    );
    if !matches!(metrics.load_mode, sagax::LoadMode::InterpreterOnly) {
        assert_eq!(
            metrics.cache.compiles, 1,
            "JIT-capable host must compile the shared plan exactly once"
        );
    }

    // A brand-new worker thread appearing later must reuse the compiled plan with ZERO recompiles.
    let compiles_before = metrics.cache.compiles;
    let eng2 = Arc::clone(&engine);
    let fx2 = Arc::clone(&fx);
    let plan2 = Arc::clone(&plan_bytes);
    let later = std::thread::spawn(move || {
        let mut ws = eng2.workspace();
        let prep = eng2.prepare(&mut ws, &plan2).unwrap();
        if !matches!(eng2.metrics().load_mode, sagax::LoadMode::InterpreterOnly) {
            assert!(
                prep.has_native_code(),
                "fresh worker thread must observe compiled native code immediately"
            );
        }
        let rows = common::drive_engine(
            &eng2,
            &mut ws,
            &plan2,
            &[sagax::ParamValue::Int64(10)],
            &fx2,
            8,
        );
        assert_eq!(common::digest_rows(&rows), expected_digest);
    });
    later.join().unwrap();
    while engine.run_job() {}
    assert_eq!(
        engine.metrics().cache.compiles,
        compiles_before,
        "later worker thread must never recompile an already compiled query"
    );
}

#[test]
fn multiple_distinct_queries_concurrent_never_exceed_one_compile_per_plan() {
    let fx = Arc::new(common::TestFixture::build(24));
    let specs = [
        build_filter_spec(BinaryOp::Gt, [20, 21]),
        build_filter_spec(BinaryOp::Ge, [20, 21]),
        build_filter_spec(BinaryOp::Lt, [20, 21]),
        build_filter_spec(BinaryOp::Le, [21, 20]),
        build_filter_spec(BinaryOp::Eq, [20, 21]),
        build_filter_spec(BinaryOp::Ne, [21, 20]),
    ];
    let plans: Arc<Vec<Vec<u8>>> = Arc::new(specs.iter().map(common::encode_spec).collect());
    let expected_digests: Arc<Vec<sagax::Digest32>> =
        Arc::new(specs.iter().map(|s| eval_ref(&fx, s, 8)).collect());

    let engine = Arc::new(
        Engine::builder()
            .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::clone(&fx.layouts))
            .cache(
                CacheConfig::memory()
                    .max_memory(16 * 1024 * 1024)
                    .build()
                    .unwrap(),
            )
            .compile_policy(sagax::CompilePolicy::FirstRun)
            .force_jit_multi_filter(true)
            .build()
            .unwrap(),
    );

    const THREADS: usize = 8;
    let barrier = Arc::new(Barrier::new(THREADS + 2));
    let stop = Arc::new(AtomicBool::new(false));
    let mut bgs = Vec::new();
    for _ in 0..2 {
        let e = Arc::clone(&engine);
        let b = Arc::clone(&barrier);
        let s = Arc::clone(&stop);
        bgs.push(std::thread::spawn(move || {
            b.wait();
            while !s.load(Ordering::Acquire) {
                if !e.run_job() {
                    std::thread::yield_now();
                }
            }
            while e.run_job() {}
        }));
    }

    let mut handles = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        let e = Arc::clone(&engine);
        let fx_t = Arc::clone(&fx);
        let ps = Arc::clone(&plans);
        let ds = Arc::clone(&expected_digests);
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let mut ws = e.workspace();
            b.wait();
            for round in 0..4 {
                for i in 0..ps.len() {
                    let idx = (i + tid + round) % ps.len();
                    let got = common::drive_engine(
                        &e,
                        &mut ws,
                        &ps[idx],
                        &[ParamValue::Int64(8)],
                        &fx_t,
                        8,
                    );
                    assert_eq!(common::digest_rows(&got), ds[idx]);
                }
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    stop.store(true, Ordering::Release);
    for h in bgs {
        h.join().unwrap();
    }

    let m = engine.metrics();
    assert_eq!(m.cache.index_len, plans.len());
    assert!(
        m.cache.compiles <= plans.len() as u64,
        "compiles {} exceeded distinct query count {}",
        m.cache.compiles,
        plans.len()
    );
}

#[test]
fn pinc_peer_import_enqueues_single_compile_once() {
    let fx = common::TestFixture::build(16);
    let plan = common::encode_spec(&build_filter_spec(BinaryOp::Gt, [20, 21]));
    let peer = Engine::builder()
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
        .unwrap();

    let artifact = PlanArtifact::build(
        sagax::PlanKey::from_bytes(&plan),
        plan.clone(),
        None,
        None,
        None,
    );
    let key = peer
        .import_plan_artifact(&artifact, ArtifactOrigin::RemotePeer, true)
        .unwrap();
    while peer.run_job() {}

    // Subsequent worker executions on two threads must reuse the single compiled artifact.
    let p_ref = Arc::new(plan);
    let peer_arc = Arc::new(peer);
    let fx_arc = Arc::new(fx);
    let t1 = {
        let e = Arc::clone(&peer_arc);
        let p = Arc::clone(&p_ref);
        let f = Arc::clone(&fx_arc);
        std::thread::spawn(move || {
            let mut ws = e.workspace();
            let _ = common::drive_engine(&e, &mut ws, &p, &[sagax::ParamValue::Int64(5)], &f, 8);
        })
    };
    let t2 = {
        let e = Arc::clone(&peer_arc);
        let p = Arc::clone(&p_ref);
        let f = Arc::clone(&fx_arc);
        std::thread::spawn(move || {
            let mut ws = e.workspace();
            let _ = common::drive_engine(&e, &mut ws, &p, &[sagax::ParamValue::Int64(5)], &f, 8);
        })
    };
    t1.join().unwrap();
    t2.join().unwrap();
    while peer_arc.run_job() {}

    let m = peer_arc.metrics();
    assert!(!key.as_bytes().is_empty());
    assert_eq!(m.cache.index_len, 1);
    assert!(
        m.cache.compiles <= 1,
        "expected <= 1 compile, got {}",
        m.cache.compiles
    );
}
