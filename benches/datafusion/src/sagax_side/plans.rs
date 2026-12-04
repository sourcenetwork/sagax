//! Canonical plan bytes for the queries and the host-combine plans of the N-thread runs.

use sagax::{
    AggSpec, AggregateKind, BinaryOp, DataType, Expr, FieldId, JoinKind, NullOrder, ParamValue,
    PlanNode, PlanSpec, SortDir, SortKeySpec, encode_plan,
};

use super::views::{CUSTOMERS, ORDERS, PARTIALS};
use crate::Error;
use crate::config::Query;

fn scan(collection: sagax::CollectionId, fields: &[u32]) -> Box<PlanNode> {
    Box::new(PlanNode::Scan {
        collection,
        projection: fields.iter().map(|&f| FieldId(f)).collect(),
        reverse: false,
        include_meta: false,
    })
}

fn col(i: u16) -> Expr {
    Expr::Column(i)
}

fn agg(kind: AggregateKind, expr: Option<Expr>) -> AggSpec {
    AggSpec {
        kind,
        expr,
        filter: None,
    }
}

fn cmp(op: BinaryOp, c: u16, param: u16) -> Expr {
    Expr::Binary {
        op,
        left: Box::new(col(c)),
        right: Box::new(Expr::Param(param)),
    }
}

fn sort_keys() -> Vec<SortKeySpec> {
    vec![SortKeySpec {
        expr: col(3),
        dir: SortDir::Desc,
        nulls: NullOrder::NullsLast,
    }]
}

fn orders_sort_input() -> Box<PlanNode> {
    scan(ORDERS, &[1, 2, 3, 4])
}

/// Role of a plan inside one query run.
#[derive(Clone, Copy, Debug)]
pub enum Role {
    /// The plan each thread runs over its page range (the whole query for one thread).
    Main,
    /// Group-by combine: SUM the per-thread partials and divide for AVG.
    GroupbyFinal,
}

/// Plan for `q` in `role`; `threads > 1` switches group-by to its partial form.
pub fn spec(q: Query, role: Role, threads: usize) -> PlanSpec {
    let (param_types, root) = match (q, role) {
        (Query::Filter | Query::ReqFilter, _) => (
            vec![DataType::Int64, DataType::Float64, DataType::String],
            PlanNode::Project {
                input: Box::new(PlanNode::Filter {
                    input: scan(ORDERS, &[0, 2, 3, 5]),
                    predicates: vec![
                        cmp(BinaryOp::Ge, 1, 0),
                        cmp(BinaryOp::Ge, 2, 1),
                        cmp(BinaryOp::Eq, 3, 2),
                    ],
                }),
                exprs: vec![col(0), col(1), col(2)],
            },
        ),
        (Query::ReqOne | Query::ReqPoint, _) => (
            vec![DataType::String],
            PlanNode::Project {
                input: Box::new(PlanNode::Filter {
                    input: scan(ORDERS, &[0, 2, 3]),
                    predicates: vec![cmp(BinaryOp::Eq, 0, 0)],
                }),
                exprs: vec![col(0), col(1), col(2)],
            },
        ),
        (Query::Groupby, Role::Main) => {
            let mut aggs = vec![
                agg(AggregateKind::Count, None),
                agg(AggregateKind::Sum, Some(col(1))),
            ];
            if threads == 1 {
                aggs.push(agg(AggregateKind::Avg, Some(col(1))));
            }
            (
                vec![],
                PlanNode::Aggregate {
                    input: scan(ORDERS, &[2, 3]),
                    group_by: vec![col(0)],
                    aggs,
                    keep_group_members: false,
                },
            )
        }
        (Query::Groupby, Role::GroupbyFinal) => (
            vec![],
            PlanNode::Project {
                input: Box::new(PlanNode::Aggregate {
                    input: scan(PARTIALS, &[0, 1, 2]),
                    group_by: vec![col(0)],
                    aggs: vec![
                        agg(AggregateKind::Sum, Some(col(1))),
                        agg(AggregateKind::Sum, Some(col(2))),
                    ],
                    keep_group_members: false,
                }),
                exprs: vec![
                    col(0),
                    col(1),
                    col(2),
                    Expr::Binary {
                        op: BinaryOp::Div,
                        left: Box::new(col(2)),
                        right: Box::new(col(1)),
                    },
                ],
            },
        ),
        (Query::Join, _) => (
            vec![],
            PlanNode::HashJoin {
                left: scan(ORDERS, &[1, 2, 3]),
                right: scan(CUSTOMERS, &[0, 1]),
                left_keys: vec![col(0)],
                right_keys: vec![col(0)],
                on_filter: None,
                kind: JoinKind::Inner,
            },
        ),
        (Query::Sort, _) => (
            vec![],
            PlanNode::Sort {
                input: orders_sort_input(),
                keys: sort_keys(),
                prefix_sorted_len: 0,
            },
        ),
        (Query::Topk | Query::ReqTopk, _) => (
            vec![DataType::Int64, DataType::Int64],
            PlanNode::TopK {
                input: orders_sort_input(),
                keys: sort_keys(),
                limit_param: 0,
                offset_param: 1,
            },
        ),
    };
    PlanSpec { param_types, root }
}

/// Canonical bytes of [`spec`].
pub fn bytes(q: Query, role: Role, threads: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    encode_plan(&spec(q, role, threads), &mut out)?;
    Ok(out)
}

const FILTER_PARAMS: [ParamValue<'static>; 3] = [
    ParamValue::Int64(500),
    ParamValue::Float64(40000.0),
    ParamValue::String("DE"),
];
const TOPK_PARAMS: [ParamValue<'static>; 2] = [ParamValue::Int64(50), ParamValue::Int64(0)];
const REQ_TOPK_PARAMS: [ParamValue<'static>; 2] = [ParamValue::Int64(25), ParamValue::Int64(0)];

/// Parameter values matching `spec(q, ..).param_types`; the lookups take the id of each request
/// instead, so theirs is empty here.
pub fn params(q: Query) -> &'static [ParamValue<'static>] {
    match q {
        Query::Filter | Query::ReqFilter => &FILTER_PARAMS,
        Query::Topk => &TOPK_PARAMS,
        Query::ReqTopk => &REQ_TOPK_PARAMS,
        _ => &[],
    }
}
