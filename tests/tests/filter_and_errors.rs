//! A filter's AND returns an error for exactly the rows the written predicate fails on.
//!
//! An AND evaluates its right side when the left side is NULL (master plan 2.12: "the same rows
//! fail as in the written order"), so lowering may split it into filter parts only where the
//! right side cannot return an error.

mod common;

use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataType, Engine, Expr, FieldId,
    FieldSchema, MemoryCatalog, MemoryRowSink, ParamValue, PlanLowerer, PlanNode, PlanSpec,
    ReferenceEvaluator, ResumeInput, ScalarValue, StandardDialect, Step,
};
use sagax_vm::bytecode::{PipelineSource, StageOp};

const N: i64 = 3000;

fn catalog() -> Arc<MemoryCatalog> {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "T".to_owned(),
        fields: [1u32, 2]
            .into_iter()
            .map(|i| FieldSchema {
                id: FieldId(i),
                name: format!("c{i}"),
                data_type: DataType::Int64,
                nullable: false,
            })
            .collect(),
    });
    Arc::new(catalog)
}

/// Column 0 counts up; column 1 is zero on every hundredth row, so `c0 % c1` fails there.
fn rows() -> Vec<Vec<ScalarValue>> {
    (0..N)
        .map(|i| vec![ScalarValue::Int64(i), ScalarValue::Int64(i % 100)])
        .collect()
}

fn bin(op: BinaryOp, left: Expr, right: Expr) -> Expr {
    Expr::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
    }
}

/// `c0 % c1 >= 0`: fails with a remainder by zero wherever `c1` is zero.
fn fails_on_zero() -> Expr {
    bin(
        BinaryOp::Ge,
        bin(BinaryOp::Rem, Expr::Column(0), Expr::Column(1)),
        Expr::Param(0),
    )
}

fn spec(predicate: Expr) -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1), FieldId(2)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![predicate],
        },
    }
}

fn reference(spec: &PlanSpec) -> sagax::Result<Vec<Vec<ScalarValue>>> {
    let mut host = common::FixtureHost::default();
    host.col_schemas
        .insert(CollectionId(1), vec![FieldId(1), FieldId(2)]);
    host.collections.insert(CollectionId(1), rows());
    ReferenceEvaluator::new(&StandardDialect::new(), &host).eval(
        spec,
        &[ParamValue::Int64(0)],
        None,
    )
}

fn engine_run(spec: &PlanSpec) -> sagax::Result<Vec<Vec<ScalarValue>>> {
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
    let mut run = prep.start_in_workspace(&mut ws, &[ParamValue::Int64(0)])?;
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

fn filter_parts(spec: &PlanSpec) -> usize {
    let program = PlanLowerer::lower(spec, &*catalog(), &StandardDialect::new()).unwrap();
    let pipe = &program.pipelines[0];
    assert!(matches!(pipe.source, PipelineSource::Scan { .. }));
    match &pipe.stages[0] {
        StageOp::Filter { predicates, .. } => predicates.len(),
        other => panic!("expected a filter stage, got {other:?}"),
    }
}

#[test]
fn null_left_side_still_fails_on_the_right_side() {
    // The left side is NULL on every row, so the reference evaluates the right side everywhere.
    let null_left = bin(BinaryOp::Lt, Expr::Null(DataType::Int64), Expr::Column(0));
    let spec = spec(bin(BinaryOp::And, null_left, fails_on_zero()));
    let want = reference(&spec);
    let got = engine_run(&spec);
    let (Err(want), Err(got)) = (&want, &got) else {
        panic!("expected both to fail, reference {want:?}, engine {got:?}");
    };
    assert_eq!(
        core::mem::discriminant(want),
        core::mem::discriminant(got),
        "reference {want:?}, engine {got:?}"
    );
    assert_eq!(filter_parts(&spec), 1);
}

#[test]
fn false_left_side_skips_the_right_side() {
    // The left side is FALSE exactly where the right side would fail.
    let nonzero = bin(BinaryOp::Ne, Expr::Column(1), Expr::Param(0));
    let spec = spec(bin(BinaryOp::And, nonzero, fails_on_zero()));
    let want = reference(&spec).unwrap();
    assert_eq!(want.len() as i64, N - N / 100);
    assert_eq!(engine_run(&spec).unwrap(), want);
}

#[test]
fn an_and_that_cannot_fail_is_split_into_parts() {
    let a = bin(BinaryOp::Ge, Expr::Column(0), Expr::Param(0));
    let b = bin(BinaryOp::Ne, Expr::Column(1), Expr::Param(0));
    let c = bin(BinaryOp::Lt, Expr::Column(1), Expr::Column(0));
    let all = spec(bin(
        BinaryOp::And,
        bin(BinaryOp::And, a.clone(), b.clone()),
        c.clone(),
    ));
    assert_eq!(filter_parts(&all), 3);
    assert_eq!(engine_run(&all).unwrap(), reference(&all).unwrap());

    // A part that can fail on the left of an AND keeps the split: parts after it see only the
    // rows it kept, exactly as the AND does.
    let fail_first = spec(bin(BinaryOp::And, fails_on_zero(), a.clone()));
    assert_eq!(filter_parts(&fail_first), 2);

    // The same part on the right joins what stands before it: (a AND b) AND fails.
    let fail_last = spec(bin(
        BinaryOp::And,
        bin(BinaryOp::And, a, b),
        fails_on_zero(),
    ));
    assert_eq!(filter_parts(&fail_last), 1);
}
