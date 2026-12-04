//! A generated decode runs only on the pipeline and projection it was compiled for: a sorted hash
//! join whose build and probe scans read one collection through different projections returns the
//! interpreter's rows on every run after its code loads, under the default policy and under
//! `FirstRun` with the generated walk measured.

mod common;

use std::sync::Arc;

use sagax::{
    CacheConfig, CollectionId, CompilePolicy, Engine, Expr, FieldId, JoinKind, KernelClass,
    LoadMode, NullOrder, PlanNode, PlanSpec, ReferenceEvaluator, ScalarValue, SortDir, SortKeySpec,
};

type Rows = Vec<Vec<ScalarValue>>;

fn scan(fields: &[u32]) -> PlanNode {
    PlanNode::Scan {
        collection: CollectionId(1),
        projection: fields.iter().map(|&f| FieldId(f)).collect(),
        reverse: false,
        include_meta: false,
    }
}

fn sorted_join(left: &[u32], right: &[u32]) -> PlanSpec {
    PlanSpec {
        param_types: vec![],
        root: PlanNode::Sort {
            input: Box::new(PlanNode::HashJoin {
                left: Box::new(scan(left)),
                right: Box::new(scan(right)),
                left_keys: vec![Expr::Column(0)],
                right_keys: vec![Expr::Column(0)],
                on_filter: None,
                kind: JoinKind::Inner,
            }),
            keys: vec![SortKeySpec {
                expr: Expr::Column(0),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsFirst,
            }],
            prefix_sorted_len: 0,
        },
    }
}

fn engine(
    fx: &common::TestFixture,
    native: bool,
    first_run: bool,
    measured: &[KernelClass],
) -> Engine {
    let mut cache = CacheConfig::memory().max_memory(64 * 1024 * 1024);
    if !native {
        cache = cache.load_mode(LoadMode::InterpreterOnly);
    }
    let mut b = Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .cache(cache.build().unwrap())
        .measure_native(measured);
    if first_run {
        b = b.compile_policy(CompilePolicy::FirstRun);
    }
    b.build().unwrap()
}

/// The rows of the run after the plan's code loaded, on a fresh workspace when `fresh`.
fn run_twice(
    fx: &common::TestFixture,
    spec: &PlanSpec,
    native: bool,
    first_run: bool,
    measured: &[KernelClass],
    fresh: bool,
) -> Rows {
    let eng = engine(fx, native, first_run, measured);
    let bytes = common::encode_spec(spec);
    let mut ws = eng.workspace();
    let _ = eng.prepare(&mut ws, &bytes).unwrap();
    while eng.run_job() {}
    let _ = common::drive_engine(&eng, &mut ws, &bytes, &[], fx, 64);
    while eng.run_job() {}
    if fresh {
        ws = eng.workspace();
    }
    common::drive_engine(&eng, &mut ws, &bytes, &[], fx, 64)
}

fn check(left: &[u32], right: &[u32], first_run: bool, measured: &[KernelClass], fresh: bool) {
    let fx = common::TestFixture::build(300);
    let spec = sorted_join(left, right);
    let host = fx.host();
    let expected = ReferenceEvaluator::new(&*fx.dialect, &host)
        .eval(&spec, &[], Some(&host.kept_rows))
        .expect("reference eval");
    let interpreted = run_twice(&fx, &spec, false, false, &[], false);
    let native = run_twice(&fx, &spec, true, first_run, measured, fresh);
    assert_eq!(
        interpreted, expected,
        "the interpreter diverged from the reference"
    );
    assert_eq!(
        native, expected,
        "the native run diverged from the reference"
    );
}

#[test]
fn a_walk_built_for_the_probe_does_not_run_on_the_build_scan() {
    check(&[1, 2], &[1, 5], true, &[KernelClass::LayoutWalk], false);
}

#[test]
fn a_wider_probe_walk_does_not_write_past_the_build_scans_slot_table() {
    check(
        &[1, 2, 3, 4],
        &[1, 5],
        true,
        &[KernelClass::LayoutWalk],
        true,
    );
}

#[test]
fn a_tagged_decode_built_for_one_scan_does_not_run_on_another_under_the_default_policy() {
    check(&[2], &[1, 2], false, &[], false);
}

#[test]
fn a_tagged_decode_built_for_one_scan_does_not_run_on_another_under_first_run() {
    check(&[2], &[1, 2], true, &[], false);
}
