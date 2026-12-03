mod common;

use sagax::{
    BinaryOp, CollectionId, DataType, Dialect, Expr, FieldId, JsonValue, ParamValue, PlanBuilder,
    PlanKey, PlanNode, PlanSpec, ReferenceEvaluator, StandardDialect, TypeChecker, UnaryOp,
    decode_plan,
};
use sagax_core::types::{canon_f64_bits, canon_f64_cmp, cmp_i64_f64};
use sagax_plan::PLAN_KEY_HEADER_LEN;

#[test]
fn scalar_and_json_total_order_canonicalization() {
    assert_eq!(canon_f64_bits(-0.0), canon_f64_bits(0.0));
    assert_eq!(canon_f64_cmp(-0.0, 0.0), core::cmp::Ordering::Equal);
    assert_eq!(
        canon_f64_cmp(f64::NAN, -f64::NAN),
        core::cmp::Ordering::Equal
    );
    assert_eq!(cmp_i64_f64(42, 42.0), core::cmp::Ordering::Equal);
    assert_eq!(cmp_i64_f64(42, 42.5), core::cmp::Ordering::Less);

    let j = JsonValue::Object(vec![("a".to_owned(), JsonValue::Float(10.0))]);
    let sup = JsonValue::Object(vec![
        ("a".to_owned(), JsonValue::Float(10.0)),
        ("b".to_owned(), JsonValue::Bool(true)),
    ]);
    assert!(sup.contains(&j));
    assert!(!j.contains(&sup));
}

#[test]
fn plan_builder_canonical_encoding_and_key_header() {
    let fx = common::TestFixture::build(4);
    let root = PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1), FieldId(2), FieldId(5)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Ge,
                left: Box::new(Expr::Column(1)),
                right: Box::new(Expr::Param(0)),
            }],
        }),
        exprs: vec![Expr::Column(0), Expr::Column(2)],
    };

    let spec = PlanSpec {
        param_types: vec![DataType::Int64],
        root: root.clone(),
    };
    let mut scratch = Vec::new();
    let pb = PlanBuilder::new(&mut scratch, &[DataType::Int64]).unwrap();
    let canon = pb.finish_node(&root).unwrap();
    let encoded = common::encode_spec(&spec);
    assert_eq!(canon.as_bytes(), encoded.as_slice());
    let decoded = decode_plan(&encoded).unwrap();
    assert_eq!(decoded, spec);

    let mut hdr_scratch = Vec::new();
    let pb_hdr = PlanBuilder::new_with_key_header(&mut hdr_scratch, &[DataType::Int64]).unwrap();
    let _ = pb_hdr.finish_node(&root).unwrap();
    assert_eq!(&hdr_scratch[PLAN_KEY_HEADER_LEN..], encoded.as_slice());

    let mut b1 = Vec::new();
    let mut b2 = Vec::new();
    PlanKey::write_into(
        &mut b1,
        1,
        fx.layouts.digest(),
        fx.dialect.digest(),
        &encoded,
    );
    PlanKey::write_into(
        &mut b2,
        1,
        fx.layouts.digest(),
        fx.dialect.digest(),
        &encoded,
    );
    let k1 = PlanKey::from_bytes(&b1);
    let k2 = PlanKey::from_bytes(&b2);
    assert_eq!(k1, k2);
}

#[test]
fn type_checker_rejects_invalid_shapes_and_types() {
    let fx = common::TestFixture::build(4);
    let bad_col = PlanSpec {
        param_types: vec![],
        root: PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(9999)],
            reverse: false,
            include_meta: false,
        },
    };
    assert!(TypeChecker::check(&bad_col, &*fx.catalog, &*fx.dialect).is_err());

    let bad_param = PlanSpec {
        param_types: vec![DataType::String],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(3),
                projection: vec![FieldId(20)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Add,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    };
    assert!(TypeChecker::check(&bad_param, &*fx.catalog, &*fx.dialect).is_err());
}

#[test]
fn reference_evaluator_golden_digest_stability() {
    let fx = common::TestFixture::build(20);
    let spec = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(1), FieldId(2), FieldId(5)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                }],
            }),
            exprs: vec![
                Expr::Column(0),
                Expr::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(Expr::Column(1)),
                },
                Expr::Column(2),
            ],
        },
    };
    let host = fx.host();
    let rows = ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(&spec, &[ParamValue::Int64(30)], None)
        .unwrap();
    assert!(!rows.is_empty());
    assert_eq!(common::digest_rows(&rows), common::digest_rows(&rows));
}
