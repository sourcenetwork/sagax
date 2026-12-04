mod common;

use sagax::{BinaryOp, CollectionId, DataType, Expr, FieldId, ParamValue, PlanNode, PlanSpec};

fn bin(op: BinaryOp, l: Expr, r: Expr) -> Expr {
    Expr::Binary {
        op,
        left: Box::new(l),
        right: Box::new(r),
    }
}

/// `CASE WHEN id = $0 THEN id WHEN $1 / (id - $0) > $0 THEN id ELSE $1 END`: the second
/// condition divides by zero on the row the first arm takes.
#[test]
fn case_later_condition_runs_only_on_undecided_rows() {
    let fx = common::TestFixture::build(24);
    let case = Expr::Case {
        when_then: vec![
            (
                bin(BinaryOp::Eq, Expr::Column(0), Expr::Param(0)),
                Expr::Column(0),
            ),
            (
                bin(
                    BinaryOp::Gt,
                    bin(
                        BinaryOp::Div,
                        Expr::Param(1),
                        bin(BinaryOp::Sub, Expr::Column(0), Expr::Param(0)),
                    ),
                    Expr::Param(0),
                ),
                Expr::Column(0),
            ),
        ],
        else_expr: Box::new(Expr::Param(1)),
    };
    let spec = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1)],
                reverse: false,
                include_meta: false,
            }),
            exprs: vec![case],
        },
    };
    let rows =
        common::assert_three_way_parity(&fx, &spec, &[ParamValue::Int64(3), ParamValue::Int64(10)]);
    assert_eq!(rows.len(), 24);
}

fn scan() -> PlanNode {
    PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(1)],
        reverse: false,
        include_meta: false,
    }
}

fn two_arm_case(second: Expr) -> Expr {
    Expr::Case {
        when_then: vec![
            (
                bin(BinaryOp::Eq, Expr::Column(0), Expr::Param(0)),
                Expr::Param(1),
            ),
            (second, Expr::Column(0)),
        ],
        else_expr: Box::new(Expr::Param(1)),
    }
}

/// A CASE inside a second predicate of a Filter runs under the first predicate's selection.
#[test]
fn case_in_a_second_filter_predicate() {
    let fx = common::TestFixture::build(24);
    let case = two_arm_case(bin(
        BinaryOp::Gt,
        bin(
            BinaryOp::Div,
            Expr::Param(1),
            bin(BinaryOp::Sub, Expr::Column(0), Expr::Param(0)),
        ),
        Expr::Param(0),
    ));
    let spec = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(scan()),
            predicates: vec![
                bin(BinaryOp::Ne, Expr::Column(0), Expr::Param(0)),
                bin(BinaryOp::Ge, case, Expr::Param(0)),
            ],
        },
    };
    common::assert_three_way_parity(&fx, &spec, &[ParamValue::Int64(3), ParamValue::Int64(10)]);
}

/// An infallible second condition whose value differs from the first arm's on overlapping rows,
/// and a fallible one that succeeds on every row.
#[test]
fn case_later_condition_overlapping_rows() {
    let fx = common::TestFixture::build(24);
    let params = [ParamValue::Int64(3), ParamValue::Int64(10)];
    for second in [
        bin(BinaryOp::Ge, Expr::Column(0), Expr::Param(0)),
        bin(
            BinaryOp::Gt,
            bin(BinaryOp::Add, Expr::Column(0), Expr::Param(1)),
            Expr::Param(0),
        ),
    ] {
        let spec = PlanSpec {
            param_types: vec![DataType::Int64, DataType::Int64],
            root: PlanNode::Project {
                input: Box::new(scan()),
                exprs: vec![two_arm_case(second)],
            },
        };
        let rows = common::assert_three_way_parity(&fx, &spec, &params);
        assert_eq!(rows.len(), 24);
    }
}
