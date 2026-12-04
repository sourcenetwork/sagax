//! Hash join and group-by tables hash every insert and probe with one function, and no native
//! code is compiled for a join build: the key hash kernel is gone.

mod common;

use std::sync::Arc;

use sagax::{
    AggSpec, AggregateKind, CacheConfig, CollectionId, Engine, Expr, FieldId, JoinKind, NullOrder,
    PlanNode, PlanSpec, SortDir, SortKeySpec,
};

/// Users self-join on id; the string build column keeps the build pipeline off FixedDecode.
fn join() -> PlanNode {
    join_of(&[1, 2])
}

/// The self-join whose probe side reads `left`.
fn join_of(left: &[u32]) -> PlanNode {
    PlanNode::HashJoin {
        left: Box::new(PlanNode::Scan {
            collection: CollectionId(1),
            projection: left.iter().map(|&f| FieldId(f)).collect(),
            reverse: false,
            include_meta: false,
        }),
        right: Box::new(PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(1), FieldId(5)],
            reverse: false,
            include_meta: false,
        }),
        left_keys: vec![Expr::Column(0)],
        right_keys: vec![Expr::Column(0)],
        on_filter: None,
        kind: JoinKind::Inner,
    }
}

fn sorted(input: PlanNode, cols: &[u16]) -> PlanNode {
    PlanNode::Sort {
        input: Box::new(input),
        keys: cols
            .iter()
            .map(|&c| SortKeySpec {
                expr: Expr::Column(c),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsFirst,
            })
            .collect(),
        prefix_sorted_len: 0,
    }
}

#[test]
fn hash_join_matches_the_reference() {
    let fx = common::TestFixture::build(3000);
    let spec = PlanSpec {
        param_types: vec![],
        root: sorted(join(), &[0, 3]),
    };
    let rows = common::assert_three_way_parity(&fx, &spec, &[]);
    assert_eq!(rows.len(), 3000);
}

#[test]
fn group_by_has_one_group_per_key() {
    let fx = common::TestFixture::build(3000);
    let spec = PlanSpec {
        param_types: vec![],
        root: sorted(
            PlanNode::Aggregate {
                input: Box::new(join()),
                group_by: vec![Expr::Column(1)],
                keep_group_members: false,
                aggs: vec![AggSpec {
                    kind: AggregateKind::Count,
                    expr: None,
                    filter: None,
                }],
            },
            &[0],
        ),
    };
    common::assert_three_way_parity(&fx, &spec, &[]);
}

/// Run the sorted join to its end under `FirstRun` and report whether its plan holds code after
/// the jobs finish.
fn join_has_native_code(left: &[u32]) -> bool {
    let fx = common::TestFixture::build(300);
    let eng = Engine::builder()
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
        .build()
        .unwrap();
    let spec = PlanSpec {
        param_types: vec![],
        root: sorted(join_of(left), &[0, 3]),
    };
    let bytes = common::encode_spec(&spec);
    let mut ws = eng.workspace();
    let _ = eng.prepare(&mut ws, &bytes).unwrap();
    while eng.run_job() {}
    // Run to the end so the policy has every chance to ask for code, then let the jobs finish.
    let rows = common::drive_engine(&eng, &mut ws, &bytes, &[], &fx, 64);
    assert_eq!(rows.len(), 300);
    while eng.run_job() {}
    eng.prepare(&mut ws, &bytes).unwrap().has_native_code()
}

#[test]
fn no_native_code_is_compiled_for_a_join_build() {
    // The probe reads a string column, so no decode fits it and the build has none either.
    assert!(!join_has_native_code(&[1, 3]));
}
