// Expected behaviour: master plan 2.12 & 6.1 (results never depend on chunk size,
// filter evaluation order, selection representation, or compaction threshold).

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    BinaryOp, CappedLedger, CollectionId, DataType, ExecutionKnobs, Expr, FieldId, MemoryRowSink,
    MemorySpillStore, NativeHooks, PipelineDriver, PlanLowerer, PlanNode, PlanSpec,
    ReferenceEvaluator, ScalarValue, SelectionMode, SimdTable, SimdTier, StandardDialect,
    UnaryOp,
};
use sagax_pbt::{
    SampleHost, borrow_params, check_source, drive_row_pages, gen_filter_plan, gen_rows,
    sample_catalog,
};

#[test]
fn prop_choices_do_not_affect_results() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());

    check_source(&Config::default().tests(80), |g: &mut Source| {
        let rows = gen_rows(g, 40);
        let host = SampleHost::new(rows);
        let (plan, params) = gen_filter_plan(g);
        let p_refs = borrow_params(&params);
        let prog = Arc::new(PlanLowerer::lower(&plan, &cat, &*dialect).map_err(|e| e.to_string())?);

        let knobs_a = ExecutionKnobs {
            chunk_cap: *g.pick(&[2usize, 7, 16, 1024]),
            compact_threshold: 0.0,
            bitmap_threshold: 1.0,
            selection_mode: SelectionMode::Indices,
        };
        let knobs_b = ExecutionKnobs {
            chunk_cap: *g.pick(&[3usize, 11, 256, 4096]),
            compact_threshold: 0.9,
            bitmap_threshold: 0.1,
            selection_mode: SelectionMode::Bitmap,
        };

        let mut d_a = PipelineDriver::new(
            Arc::clone(&prog),
            &p_refs,
            Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
            host.registry(),
            None,
            Arc::new(CappedLedger::new(4 * 1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            knobs_a,
            NativeHooks::default(),
            65536,
        )
        .map_err(|e| e.to_string())?;
        let mut s_a = MemoryRowSink::new();
        drive_row_pages(&mut d_a, &host, 13, 100, &mut s_a).map_err(|e| e.to_string())?;

        let mut d_b = PipelineDriver::new(
            prog,
            &p_refs,
            dialect.clone(),
            host.registry(),
            None,
            Arc::new(CappedLedger::new(4 * 1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            SimdTable::scalar(),
            knobs_b,
            NativeHooks::default(),
            65536,
        )
        .map_err(|e| e.to_string())?;
        let mut s_b = MemoryRowSink::new();
        drive_row_pages(&mut d_b, &host, 5, 100, &mut s_b).map_err(|e| e.to_string())?;

        if s_a.rows != s_b.rows {
            return Err("adaptive execution choices changed output".to_owned());
        }
        Ok(())
    })
    .assert_passed();
}

// Expected behaviour: master plan 2.12 (the parts of a filter are reordered while it runs, a part
// that can fail is never moved and no part moves across it; the form each part writes is chosen
// per chunk; the answer never depends on a choice): filters of several parts, fallible ones among
// plain ones, over many chunks, with every form the knobs can force, on every tier the machine
// has, equal the reference evaluator's rows, and its errors by presence.

/// Projected columns: `0` age (Int64), `1` score (Float64), `2` active (Bool). Arguments: `0`
/// Int64 divisor, `1` Float64, `2` Int64.
fn gen_part(g: &mut Source) -> Expr {
    let bin = |op, l, r| Expr::Binary {
        op,
        left: Box::new(l),
        right: Box::new(r),
    };
    let cmp = *g.pick(&[
        BinaryOp::Eq,
        BinaryOp::Ne,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Gt,
        BinaryOp::Ge,
    ]);
    match g.int(0u8..=5) {
        0 => bin(cmp, Expr::Column(0), Expr::Param(2)),
        1 => bin(cmp, Expr::Column(1), Expr::Param(1)),
        2 => bin(
            cmp,
            bin(BinaryOp::Add, Expr::Column(0), Expr::Param(2)),
            Expr::Param(2),
        ),
        // Fallible: the divisor argument can be zero.
        3 => bin(
            cmp,
            bin(BinaryOp::Div, Expr::Column(0), Expr::Param(0)),
            Expr::Param(2),
        ),
        4 => bin(
            cmp,
            bin(BinaryOp::Rem, Expr::Column(0), Expr::Param(0)),
            Expr::Param(2),
        ),
        _ => Expr::Unary {
            op: if g.bool() {
                UnaryOp::IsNull
            } else {
                UnaryOp::IsNotNull
            },
            expr: Box::new(Expr::Column(if g.bool() { 0 } else { 1 })),
        },
    }
}

#[test]
fn prop_filter_parts_fallible_and_plain_match_reference_under_every_choice() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());
    let tiers: Vec<SimdTable> = [
        SimdTier::Scalar,
        SimdTier::Sse2,
        SimdTier::Avx2,
        SimdTier::Avx512,
        SimdTier::Neon,
        SimdTier::Simd128,
    ]
    .into_iter()
    .filter_map(SimdTable::for_tier)
    .collect();

    check_source(&Config::default().tests(200), |g: &mut Source| {
        let rows = gen_rows(g, 900);
        let host = SampleHost::new(rows);
        let spec = PlanSpec {
            param_types: vec![DataType::Int64, DataType::Float64, DataType::Int64],
            root: PlanNode::Project {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(1), FieldId(2), FieldId(3)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: (0..g.int(1usize..=4)).map(|_| gen_part(g)).collect(),
                }),
                exprs: vec![Expr::Column(0), Expr::Column(1)],
            },
        };
        let param_vals = vec![
            match g.int(0u8..=9) {
                0 => ScalarValue::Null,
                1..=3 => ScalarValue::Int64(0),
                4 => ScalarValue::Int64(-1),
                _ => ScalarValue::Int64(g.int(1i64..=7)),
            },
            ScalarValue::Float64(f64::from(g.int(-40i32..=40)) * 0.5),
            ScalarValue::Int64(g.int(-30i64..=30)),
        ];
        let params = borrow_params(&param_vals);
        let expected = ReferenceEvaluator::new(&*dialect, &host).eval(&spec, &params, None);
        let prog = Arc::new(PlanLowerer::lower(&spec, &cat, &*dialect).map_err(|e| e.to_string())?);
        let knobs = ExecutionKnobs {
            chunk_cap: *g.pick(&[1usize, 7, 63, 64, 65, 256, 1024]),
            compact_threshold: *g.pick(&[0.0f64, 0.25, 0.9]),
            bitmap_threshold: *g.pick(&[0.1f64, 0.32, 1.0]),
            selection_mode: *g.pick(&[SelectionMode::Indices, SelectionMode::Bitmap]),
        };
        let simd = *g.pick(&tiers);
        let mut driver = PipelineDriver::new(
            prog,
            &params,
            Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
            host.registry(),
            None,
            Arc::new(CappedLedger::new(4 * 1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            simd,
            knobs,
            NativeHooks::default(),
            65536,
        )
        .map_err(|e| e.to_string())?;
        let mut sink = MemoryRowSink::new();
        let got = drive_row_pages(&mut driver, &host, 900, 1000, &mut sink);
        match (&expected, &got) {
            (Ok(want), Ok(())) if *want == sink.rows => Ok(()),
            (Err(a), Err(b)) if core::mem::discriminant(a) == core::mem::discriminant(b) => Ok(()),
            _ => Err(format!(
                "tier {:?}, knobs {knobs:?} diverged\n  plan: {spec:?}\n  params: {param_vals:?}\n  expected {:?}\n  got {got:?} / {} rows",
                simd.tier,
                expected.as_ref().map(Vec::len),
                sink.rows.len()
            )),
        }
    })
    .assert_passed();
}
