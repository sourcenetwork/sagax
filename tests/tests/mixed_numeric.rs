//! An Int64 column against a Float64 argument, and mixed arithmetic, answer exactly as the
//! reference evaluator does: no row is rounded through a float before a compare, so `2^53 + 1` is
//! above `2.0^53`, NaN is above every integer and the infinities are outside every integer.

mod common;

use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataType, Engine, Expr, FieldId,
    FieldSchema, MemoryCatalog, MemoryRowSink, ParamValue, PlanNode, PlanSpec, ReferenceEvaluator,
    ResumeInput, ScalarValue, StandardDialect, Step,
};

const EDGES: [i64; 14] = [
    i64::MIN,
    i64::MIN + 1,
    -(1 << 53) - 1,
    -(1 << 53),
    -2,
    -1,
    0,
    1,
    2,
    (1 << 53) - 1,
    1 << 53,
    (1 << 53) + 1,
    i64::MAX - 1,
    i64::MAX,
];

fn rows() -> Vec<Vec<ScalarValue>> {
    // Every edge repeated past a word boundary, with a NULL between them.
    (0..200)
        .map(|i| {
            if i % 17 == 5 {
                vec![ScalarValue::Null]
            } else {
                vec![ScalarValue::Int64(EDGES[i % EDGES.len()])]
            }
        })
        .collect()
}

fn catalog() -> Arc<MemoryCatalog> {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "T".to_owned(),
        fields: vec![FieldSchema {
            id: FieldId(1),
            name: "c0".to_owned(),
            data_type: DataType::Int64,
            nullable: true,
        }],
    });
    Arc::new(catalog)
}

fn bin(op: BinaryOp, left: Expr, right: Expr) -> Expr {
    Expr::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
    }
}

fn spec(predicate: Expr, params: usize) -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Float64; params],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![predicate],
        },
    }
}

fn reference(spec: &PlanSpec, params: &[ParamValue<'_>]) -> sagax::Result<Vec<Vec<ScalarValue>>> {
    let mut host = common::FixtureHost::default();
    host.col_schemas.insert(CollectionId(1), vec![FieldId(1)]);
    host.collections.insert(CollectionId(1), rows());
    ReferenceEvaluator::new(&StandardDialect::new(), &host).eval(spec, params, None)
}

fn engine_run(spec: &PlanSpec, params: &[ParamValue<'_>]) -> sagax::Result<Vec<Vec<ScalarValue>>> {
    let eng = Engine::builder()
        .catalog(catalog() as Arc<dyn sagax::Catalog>)
        .dialect(Arc::new(StandardDialect::new()))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()?,
        )
        .build()?;
    let mut ws = eng.workspace();
    let prep = eng.prepare(&mut ws, &common::encode_spec(spec))?;
    let mut run = prep.start_in_workspace(&mut ws, params)?;
    let mut sink = MemoryRowSink::default();
    let mut sent = false;
    let mut input = None;
    loop {
        match run.resume(input.take(), 4096, &mut sink)? {
            Step::NeedPage(_) => {
                input = Some(ResumeInput::DecodedRows {
                    rows: if sent { Vec::new() } else { rows() },
                    eof: sent,
                });
                sent = true;
            }
            Step::Yield => {}
            Step::Done => return Ok(sink.rows),
            other => panic!("unexpected step {other:?}"),
        }
    }
}

const FLOATS: [f64; 16] = [
    0.0,
    -0.0,
    0.5,
    -0.5,
    2.0,
    9_007_199_254_740_992.0,
    -9_007_199_254_740_992.0,
    9_007_199_254_740_994.0,
    9_223_372_036_854_775_808.0,
    -9_223_372_036_854_775_808.0,
    -9_223_372_036_854_777_856.0,
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    1.5,
    -1.5,
];

const COMPARES: [BinaryOp; 6] = [
    BinaryOp::Eq,
    BinaryOp::Ne,
    BinaryOp::Lt,
    BinaryOp::Le,
    BinaryOp::Gt,
    BinaryOp::Ge,
];

#[test]
fn an_int_column_against_a_float_argument_matches_the_reference_on_both_sides() {
    for x in FLOATS {
        for op in COMPARES {
            for param_left in [false, true] {
                let (l, r) = if param_left {
                    (Expr::Param(0), Expr::Column(0))
                } else {
                    (Expr::Column(0), Expr::Param(0))
                };
                let spec = spec(bin(op, l, r), 1);
                let params = [ParamValue::Float64(x)];
                assert_eq!(
                    engine_run(&spec, &params).unwrap(),
                    reference(&spec, &params).unwrap(),
                    "{op:?} {x:?} param_left {param_left}"
                );
            }
        }
    }
}

#[test]
fn mixed_arithmetic_matches_the_reference() {
    // `(c0 op1 p0) > p1` over every arithmetic operator the primitives cover.
    for op in [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div] {
        for (p0, p1) in [(0.5, 10.0), (-2.0, -1.0e15), (9_007_199_254_740_992.0, 0.0)] {
            let sum = bin(op, Expr::Column(0), Expr::Param(0));
            let spec = spec(bin(BinaryOp::Gt, sum, Expr::Param(1)), 2);
            let params = [ParamValue::Float64(p0), ParamValue::Float64(p1)];
            assert_eq!(
                engine_run(&spec, &params).unwrap(),
                reference(&spec, &params).unwrap(),
                "{op:?} {p0} {p1}"
            );
        }
    }
}
