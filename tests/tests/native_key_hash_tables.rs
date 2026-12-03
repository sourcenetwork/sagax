//! Hash join and group-by tables must hash every insert and probe with one function, whether or
//! not the native KeyHash kernel is loaded.

mod common;

use sagax::{
    AggSpec, AggregateKind, CollectionId, Expr, FieldId, JoinKind, NullOrder, PlanNode, PlanSpec,
    SortDir, SortKeySpec,
};

/// Users self-join on id; the string build column keeps the build pipeline off FixedDecode so the
/// compile heuristic picks KeyHash.
fn join() -> PlanNode {
    PlanNode::HashJoin {
        left: Box::new(PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(1), FieldId(2)],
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
fn hash_join_matches_with_native_key_hash() {
    let fx = common::TestFixture::build(3000);
    let spec = PlanSpec {
        param_types: vec![],
        root: sorted(join(), &[0, 3]),
    };
    let rows = common::assert_three_way_parity(&fx, &spec, &[]);
    assert_eq!(rows.len(), 3000);
}

#[test]
fn group_by_has_one_group_per_key_with_native_key_hash() {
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
