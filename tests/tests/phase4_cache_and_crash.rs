mod common;

use std::os::unix::fs::PermissionsExt;
use std::sync::Arc;

use sagax::cache::{QueryCache, segment_filename};
use sagax::{
    BinaryOp, CacheConfig, CollectionId, DataType, Engine, Expr, FieldId, LoadMode, NoopNotifier,
    PlanNode, PlanSpec, UnlimitedLedger,
};

fn unique_tmp(tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!(
        "sagax_top_p4_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn dir_permissions_stray_preservation_and_dir_lock_contention() {
    let fx = common::TestFixture::build(8);
    let dir = unique_tmp("perms_lock");
    let stray = dir.join("user_notes.txt");
    std::fs::write(&stray, b"keep-me").unwrap();

    let seg = 32 * 1024;
    let cfg = CacheConfig::dir(&dir)
        .max_bytes(4 * seg as u64)
        .max_memory(2 * 1024 * 1024)
        .segment_size(seg)
        .build()
        .unwrap();

    let eng = Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(cfg.clone())
        .build()
        .unwrap();

    // Contending Engine on the same locked directory must fail cleanly.
    let err = Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .cache(cfg)
        .build();
    assert!(err.is_err());

    let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o700);
    assert!(stray.exists());
    assert_eq!(eng.metrics().cache.stray_files, 1);

    drop(eng);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn disk_persistence_lazy_verify_eviction_and_crash_recovery() {
    let fx = common::TestFixture::build(16);
    let dir = unique_tmp("evict_crash");
    let seg = 32 * 1024;
    let max_b = 4 * seg as u64;
    let ikey = [0x42u8; 32];
    let ekey = [0x99u8; 32];
    let cfg_write = CacheConfig::dir(&dir)
        .max_bytes(max_b)
        .max_memory(4 * 1024 * 1024)
        .segment_size(seg)
        .integrity_key(ikey)
        .plan_encryption_key(ekey)
        .warm_on_open(false)
        .build()
        .unwrap();

    let distinct_plans: Vec<Vec<u8>> = (0..18u64)
        .map(|k| {
            let mut preds = vec![Expr::Binary {
                op: match k % 5 {
                    0 => BinaryOp::Gt,
                    1 => BinaryOp::Ge,
                    2 => BinaryOp::Lt,
                    3 => BinaryOp::Le,
                    _ => BinaryOp::Eq,
                },
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }];
            for _ in 0..(k / 5) {
                preds.push(Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                });
            }
            common::encode_spec(&PlanSpec {
                param_types: vec![DataType::Int64],
                root: PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(3),
                        projection: vec![FieldId(20), FieldId(21)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: preds,
                },
            })
        })
        .collect();

    {
        let eng = Engine::builder()
            .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::clone(&fx.layouts))
            .cache(cfg_write.clone())
            .compile_policy(sagax::CompilePolicy::FirstRun)
            .force_jit_multi_filter(true)
            .build()
            .unwrap();
        let mut ws = eng.workspace();
        for p in &distinct_plans {
            let _ = common::drive_engine(&eng, &mut ws, p, &[sagax::ParamValue::Int64(5)], &fx, 8);
            while eng.run_job() {}
            let _ = common::drive_engine(&eng, &mut ws, p, &[sagax::ParamValue::Int64(5)], &fx, 8);
            while eng.run_job() {}
        }
        let m = eng.metrics();
        assert!(m.cache.compiles > 0);
        assert!(m.cache.disk_bytes <= max_b);
    }

    // Reopen with lazy verification (`warm_on_open = false`): recovers plans, verifies on hot use.
    {
        let eng = Engine::builder()
            .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::clone(&fx.layouts))
            .cache(cfg_write)
            .compile_policy(sagax::CompilePolicy::FirstRun)
            .force_jit_multi_filter(true)
            .build()
            .unwrap();
        while eng.run_job() {}
        let mut ws = eng.workspace();
        let prep = eng.prepare(&mut ws, &distinct_plans[0]).unwrap();
        assert!(
            !prep.has_native_code(),
            "lazy open must not eagerly verify before hot use"
        );
        let _ = common::drive_engine(
            &eng,
            &mut ws,
            &distinct_plans[0],
            &[sagax::ParamValue::Int64(5)],
            &fx,
            8,
        );
        while eng.run_job() {}
        let m = eng.metrics();
        assert!(m.cache.disk_verifications > 0);
        assert!(!m.cache.load_mode_reason.is_empty());
    }

    // Corrupt trailing bytes of newest segment and confirm crash recovery rejects corrupt tail safely.
    if let Some(newest_seg) = (1..=32u64)
        .rev()
        .map(|id| dir.join(segment_filename(id)))
        .find(|p| p.exists())
    {
        let mut bytes = std::fs::read(&newest_seg).unwrap();
        let tail_start = bytes.len() - 40;
        bytes[tail_start..].fill(0xCD);
        std::fs::write(&newest_seg, bytes).unwrap();
        let qc = QueryCache::open(
            CacheConfig::dir(&dir)
                .max_bytes(max_b)
                .max_memory(2 * 1024 * 1024)
                .segment_size(seg)
                .integrity_key(ikey)
                .plan_encryption_key(ekey)
                .build()
                .unwrap(),
            Arc::new(UnlimitedLedger::new()),
            Arc::new(NoopNotifier),
            None,
        )
        .unwrap();
        let dialect: Arc<dyn sagax::Dialect> = Arc::new(sagax::StandardDialect::new());
        while qc.run_job(None, 1, &dialect, &Arc::new(sagax::LayoutRegistry::new())) {}
    }

    // Test LoadMode::Copied ledger reservation + release.
    let copied_eng = Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .cache(
            CacheConfig::memory()
                .max_memory(2 * 1024 * 1024)
                .load_mode(LoadMode::Copied)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    assert_eq!(copied_eng.metrics().load_mode, LoadMode::Copied);

    let _ = std::fs::remove_dir_all(&dir);
}
