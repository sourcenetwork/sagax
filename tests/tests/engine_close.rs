//! Closing an engine releases its cache directory: the `.sgax` lock is free the moment `close`
//! returns, the directory may be opened again in the same process, and anything that outlives the
//! close - the engine itself or a plan kept from it - is refused with a typed error.

mod common;

use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, DataType, Engine, Expr, FieldId, ParamValue, PlanNode,
    PlanSpec, SagaxError, Workspace,
};

fn unique_tmp(tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!(
        "sagax_close_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// The directory cache configuration these tests share: four segments, so it validates.
fn dir_config(dir: &std::path::Path) -> CacheConfig {
    let seg = 32 * 1024;
    CacheConfig::dir(dir)
        .max_bytes(4 * seg as u64)
        .max_memory(2 * 1024 * 1024)
        .segment_size(seg)
        .build()
        .unwrap()
}

/// A filter-over-scan plan with one `Int64` parameter, as `kept_plan.rs` uses.
fn filter_spec() -> PlanSpec {
    PlanSpec {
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
    }
}

/// An engine over `dir` with the shared fixture's catalog, dialect and layouts.
fn engine_on(fx: &common::TestFixture, dir: &std::path::Path) -> Engine {
    Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(dir_config(dir))
        .build()
        .unwrap()
}

#[test]
fn the_directory_lock_is_free_as_soon_as_close_returns() {
    let fx = common::TestFixture::build(8);
    let dir = unique_tmp("lock_free");
    let engine = engine_on(&fx, &dir);
    assert!(!engine.is_closed());

    // While it is open the directory is locked, as opening it twice in one process shows today.
    assert!(matches!(
        Engine::builder()
            .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::clone(&fx.layouts))
            .cache(dir_config(&dir))
            .build(),
        Err(SagaxError::DirectoryLocked(_))
    ));

    engine.close().unwrap();
    assert!(engine.is_closed());

    // No sleep and no retry: the very next open, with the closed engine still alive, succeeds.
    let reopened = engine_on(&fx, &dir);
    assert!(!reopened.is_closed());

    reopened.close().unwrap();
    drop((engine, reopened));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_closed_engine_refuses_prepare_and_runs_no_job() {
    let fx = common::TestFixture::build(8);
    let dir = unique_tmp("refuse_prepare");
    let engine = engine_on(&fx, &dir);
    let bytes = common::encode_spec(&filter_spec());

    let mut ws = engine.workspace();
    engine.prepare(&mut ws, &bytes).unwrap();
    engine.close().unwrap();

    let mut ws = engine.workspace();
    assert!(matches!(
        engine.prepare(&mut ws, &bytes),
        Err(SagaxError::CacheClosed)
    ));
    assert!(!engine.run_job(), "a closed engine runs no job");

    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_plan_kept_past_close_is_refused_rather_than_a_panic() {
    let fx = common::TestFixture::build(8);
    let dir = unique_tmp("kept_plan");
    let bytes = common::encode_spec(&filter_spec());

    // The kept plan owns an engine handle, so it holds the cache directory open too.
    let kept = {
        let engine = engine_on(&fx, &dir);
        let mut ws = engine.workspace();
        let kept = engine.prepare(&mut ws, &bytes).unwrap().keep();
        engine.close().unwrap();
        kept
    };
    // The directory is open again while a kept plan from the closed engine still lives.
    let reopened = engine_on(&fx, &dir);

    let mut ws = Workspace::new();
    let params = [ParamValue::Int64(5)];
    assert!(matches!(
        kept.start_in_workspace(&mut ws, &params),
        Err(SagaxError::CacheClosed)
    ));
    let entry = sagax::RowEntry {
        key: &[],
        value: &[],
        doc_id: None,
        deleted: false,
        version: 0,
    };
    assert!(matches!(
        kept.eval_single_doc(&mut ws, &params, &entry),
        Err(SagaxError::CacheClosed)
    ));

    reopened.close().unwrap();
    drop((kept, reopened));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn close_is_idempotent_and_a_memory_cache_closes_too() {
    let fx = common::TestFixture::build(4);
    let dir = unique_tmp("idempotent");
    let engine = engine_on(&fx, &dir);
    engine.close().unwrap();
    engine.close().unwrap();
    assert!(engine.is_closed());
    drop(engine);

    // A cache with no directory has no lock to release, and closes the same way.
    let memory = Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    memory.close().unwrap();
    memory.close().unwrap();
    assert!(memory.is_closed());

    drop(memory);
    let _ = std::fs::remove_dir_all(&dir);
}
