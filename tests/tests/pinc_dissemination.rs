mod common;

use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

use sagax::{
    ArtifactOrigin, BinaryOp, CacheConfig, CollectionId, DataType, Expr, FieldId,
    PLAN_ARTIFACT_MAGIC, PLAN_ARTIFACT_VERSION, ParamValue, PlanArtifact, PlanEvent, PlanEventKind,
    PlanNode, PlanSpec, SagaxEngine,
};

#[test]
fn pinc_callback_fires_only_in_run_job_and_supports_remote_and_trusted_import() {
    let fx = common::TestFixture::build(16);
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
    let plan_bytes = common::encode_spec(&spec);

    let events: Arc<Mutex<Vec<(ThreadId, PlanEvent)>>> = Arc::new(Mutex::new(Vec::new()));
    let events_cb = Arc::clone(&events);

    let sender_eng = SagaxEngine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .compile_policy(sagax::CompilePolicy::FirstRun)
        .force_jit_multi_filter(true)
        .on_plan_compiled(move |ev| {
            events_cb
                .lock()
                .unwrap()
                .push((std::thread::current().id(), ev));
        })
        .build()
        .unwrap();

    // Execute query on worker thread: callback MUST NOT fire before run_job runs.
    let mut ws = sender_eng.workspace();
    let _ = common::drive_engine(
        &sender_eng,
        &mut ws,
        &plan_bytes,
        &[ParamValue::Int64(5)],
        &fx,
        8,
    );
    assert!(
        events.lock().unwrap().is_empty(),
        "callback must never fire on query worker thread"
    );

    // Pump background jobs from another thread and verify callback observes that thread.
    let sender_bg = sender_eng.clone();
    let job_tid = std::thread::spawn(move || {
        let tid = std::thread::current().id();
        while sender_bg.run_job() {}
        tid
    })
    .join()
    .unwrap();

    // Run once more + pump to trigger hot compilation event too.
    let _ = common::drive_engine(
        &sender_eng,
        &mut ws,
        &plan_bytes,
        &[ParamValue::Int64(5)],
        &fx,
        8,
    );
    while sender_eng.run_job() {}

    let captured = events.lock().unwrap();
    assert!(
        captured
            .iter()
            .any(|(tid, ev)| *tid == job_tid && ev.kind == PlanEventKind::Lowered),
        "expected Lowered callback inside job thread"
    );
    assert!(
        captured
            .iter()
            .any(|(_, ev)| ev.kind == PlanEventKind::Compiled),
        "expected Compiled callback after hot threshold"
    );

    // Export hot plans and verify canonical envelope serialization & tamper rejection.
    let exported = sender_eng.export_hot_plans(1, true);
    assert_eq!(exported.len(), 1);
    let art = &exported[0];
    assert_eq!(art.version, PLAN_ARTIFACT_VERSION);
    let wire = art.encode();
    assert!(wire.starts_with(&PLAN_ARTIFACT_MAGIC));
    let decoded = PlanArtifact::decode(&wire).unwrap();
    assert_eq!(decoded, *art);
    assert!(
        sender_eng
            .export_plan_by_key(&art.plan_key, false)
            .is_some()
    );

    let mut tampered = wire.clone();
    tampered[12] ^= 0xFF;
    assert!(PlanArtifact::decode(&tampered).is_err());

    // Simulate PINC transfer to a fresh peer node under D12 (RemotePeer ignores corrupt remote bytecode).
    let mut untrusted_remote = decoded.clone();
    untrusted_remote.bytecode_bytes = Some(b"CORRUPT_REMOTE_BYTECODE".to_vec());
    let receiver_eng = SagaxEngine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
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
    // Recompute digest for mutated envelope simulating peer payload carrying arbitrary bytecode.
    let remote_art = PlanArtifact::build(
        untrusted_remote.plan_key,
        untrusted_remote.plan_bytes,
        untrusted_remote.bytecode_bytes,
        untrusted_remote.code_tag,
        None,
    );
    let imported_key = receiver_eng
        .import_plan_artifact(&remote_art, ArtifactOrigin::RemotePeer, true)
        .unwrap();
    while receiver_eng.run_job() {}
    assert!(
        receiver_eng
            .export_plan_by_key(&imported_key, false)
            .is_some()
    );

    let mut rws = receiver_eng.workspace();
    let expected = common::assert_three_way_parity(&fx, &spec, &[ParamValue::Int64(5)]);
    let got = common::drive_engine(
        &receiver_eng,
        &mut rws,
        &plan_bytes,
        &[ParamValue::Int64(5)],
        &fx,
        8,
    );
    assert_eq!(got, expected);
    assert!(rws.metrics().hits >= 1);
}

#[test]
fn trusted_self_keyed_mac_import_and_rejection_without_key() {
    let fx = common::TestFixture::build(8);
    let spec = PlanSpec {
        param_types: vec![],
        root: PlanNode::Scan {
            collection: CollectionId(3),
            projection: vec![FieldId(20), FieldId(21)],
            reverse: false,
            include_meta: false,
        },
    };
    let plan_bytes = common::encode_spec(&spec);
    let ikey = [0xABu8; 32];

    let eng_a = SagaxEngine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(2 * 1024 * 1024)
                .integrity_key(ikey)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let mut ws = eng_a.workspace();
    let _ = common::drive_engine(&eng_a, &mut ws, &plan_bytes, &[], &fx, 8);
    while eng_a.run_job() {}

    let exported = eng_a.export_hot_plans(1, true);
    assert_eq!(exported.len(), 1);
    assert!(exported[0].keyed_mac);
    let wire = exported[0].encode();
    let decoded = PlanArtifact::decode(&wire).unwrap();

    // Peer WITHOUT matching integrity key rejects keyed artifact cleanly.
    let unkeyed = SagaxEngine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .cache(
            CacheConfig::memory()
                .max_memory(2 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    assert!(
        unkeyed
            .import_plan_artifact(&decoded, ArtifactOrigin::TrustedSelf, false)
            .is_err()
    );

    // Peer WITH matching integrity key accepts TrustedSelf bytecode directly.
    let keyed_peer = SagaxEngine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(2 * 1024 * 1024)
                .integrity_key(ikey)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    assert!(
        keyed_peer
            .import_plan_artifact(&decoded, ArtifactOrigin::TrustedSelf, false)
            .is_ok()
    );
    while keyed_peer.run_job() {}
    let mut pws = keyed_peer.workspace();
    let got = common::drive_engine(&keyed_peer, &mut pws, &plan_bytes, &[], &fx, 8);
    assert_eq!(got.len(), 8);
}
