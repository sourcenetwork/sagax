// Expected behaviour: a Project that forwards a numeric input column as a plain `Column(c)` still
// lets every other expression of the same projection read `c` (duplicates, arithmetic, compares,
// IsNull), on row-page and columnar input, matching the reference evaluator. Numeric-only schema
// so the zero-alloc column forward is enabled.

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    BinaryOp, CappedLedger, CollectionId, DataType, ExecutionKnobs, Expr, FieldId, MemoryRowSink,
    MemorySpillStore, NativeHooks, PipelineDriver, PlanLowerer, PlanNode, PlanSpec,
    ReferenceEvaluator, ScalarValue, SimdTable, SimdTier, StandardDialect, UnaryOp,
};
use sagax_pbt::{
    OwnedColumns, SampleHost, borrow_params, check_source, drive_column_batches, drive_row_pages,
    gen_rows, sample_catalog,
};

/// One random expression over projected columns `0` (Int64 age) and `1` (Float64 score).
fn gen_expr(g: &mut Source) -> Expr {
    let c = g.int(0u16..=1);
    let cmp = *g.pick(&[
        BinaryOp::Eq,
        BinaryOp::Ne,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Gt,
        BinaryOp::Ge,
    ]);
    let bin = |op, right| Expr::Binary {
        op,
        left: Box::new(Expr::Column(c)),
        right: Box::new(right),
    };
    match g.int(0u8..=5) {
        0 | 1 => Expr::Column(c),
        2 => bin(cmp, Expr::Column(c)),
        3 => bin(cmp, Expr::Param(c)),
        4 => {
            let op = if c == 0 {
                *g.pick(&[BinaryOp::Add, BinaryOp::Sub])
            } else {
                *g.pick(&[BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul])
            };
            bin(op, Expr::Column(c))
        }
        _ => Expr::Unary {
            op: if g.bool() {
                UnaryOp::IsNull
            } else {
                UnaryOp::IsNotNull
            },
            expr: Box::new(Expr::Column(c)),
        },
    }
}

#[test]
fn prop_project_forwarded_columns_match_reference() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());
    check_source(&Config::default().tests(120), |g: &mut Source| {
        let rows = gen_rows(g, 32);
        let cols = OwnedColumns::from_rows(&rows);
        let host = SampleHost::new(rows);
        let mut exprs: Vec<Expr> = (0..g.int(2usize..=6)).map(|_| gen_expr(g)).collect();
        if !exprs.iter().any(|e| matches!(e, Expr::Column(_))) {
            exprs.push(Expr::Column(g.int(0u16..=1)));
        }
        let spec = PlanSpec {
            param_types: vec![DataType::Int64, DataType::Float64],
            root: PlanNode::Project {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(1), FieldId(2)],
                    reverse: false,
                    include_meta: false,
                }),
                exprs,
            },
        };
        let param_vals = vec![
            ScalarValue::Int64(g.int(-100i64..=100)),
            ScalarValue::Float64(f64::from(g.int(-200i32..=200)) * 0.25),
        ];
        let params = borrow_params(&param_vals);
        let expected = ReferenceEvaluator::new(&*dialect, &host)
            .eval(&spec, &params, None)
            .map_err(|e| e.to_string())?;
        let prog = Arc::new(PlanLowerer::lower(&spec, &cat, &*dialect).map_err(|e| e.to_string())?);
        for columnar in [false, true] {
            let mut driver = PipelineDriver::new(
                Arc::clone(&prog),
                &params,
                Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
                host.registry(),
                None,
                Arc::new(CappedLedger::new(4 * 1024 * 1024)),
                Arc::new(MemorySpillStore::new()),
                SimdTable::detect(SimdTier::Avx512),
                ExecutionKnobs::default(),
                NativeHooks::default(),
                65536,
            )
            .map_err(|e| e.to_string())?;
            let mut sink = MemoryRowSink::new();
            if columnar {
                drive_column_batches(&mut driver, &cols, 8, 128, &mut sink)
            } else {
                drive_row_pages(&mut driver, &host, 8, 128, &mut sink)
            }
            .map_err(|e| e.to_string())?;
            if sink.rows != expected {
                let path = if columnar { "ColumnBatch" } else { "row pages" };
                return Err(format!(
                    "{path} diverged\n  expected: {expected:?}\n  got:      {:?}",
                    sink.rows
                ));
            }
        }
        Ok(())
    })
    .assert_passed();
}
