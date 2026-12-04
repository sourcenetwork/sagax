// Expected behaviour: master plan 2.5 & 6 (interpreter matches ReferenceEvaluator
// on generated plans and random data including nulls and extreme values).

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    BinaryOp, CacheConfig, CappedLedger, CollectionId, DataType, Engine, ExecutionKnobs, Expr,
    FieldId, ListPredKind, MemoryRowSink, MemorySpillStore, NativeHooks, PipelineDriver,
    PlanLowerer, PlanNode, PlanSpec, ReferenceEvaluator, RowEntry, ScalarValue, SelectionMode,
    SimdTable, SimdTier, StandardDialect, UnaryOp, std_func,
};
use sagax_pbt::{
    OwnedColumns, SampleHost, borrow_params, check_source, drive_column_batches, drive_row_pages,
    gen_filter_plan, gen_rows, sample_catalog,
};

#[test]
fn prop_interpreter_matches_reference_evaluator() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());

    check_source(&Config::default().tests(120), |g: &mut Source| {
        let rows = gen_rows(g, 32);
        let host = SampleHost::new(rows);
        let (plan, params) = gen_filter_plan(g);

        let ref_eval = ReferenceEvaluator::new(&*dialect, &host);
        let p_refs = borrow_params(&params);
        let expected = ref_eval
            .eval(&plan, &p_refs, None)
            .map_err(|e| e.to_string())?;

        let prog = Arc::new(PlanLowerer::lower(&plan, &cat, &*dialect).map_err(|e| e.to_string())?);
        let mut driver = PipelineDriver::new(
            prog,
            &p_refs,
            Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
            host.registry(),
            None,
            Arc::new(CappedLedger::new(4 * 1024 * 1024)),
            Arc::new(MemorySpillStore::new()),
            SimdTable::detect(sagax::SimdTier::Avx512),
            ExecutionKnobs::default(),
            NativeHooks::default(),
            64 * 1024,
        )
        .map_err(|e| e.to_string())?;

        let mut sink = MemoryRowSink::new();
        drive_row_pages(&mut driver, &host, 8, 64, &mut sink).map_err(|e| e.to_string())?;
        if sink.rows != expected {
            return Err(format!(
                "interpreter mismatch: got {:?}, expected {:?}",
                sink.rows, expected
            ));
        }
        Ok(())
    })
    .assert_passed();
}

// Expected behaviour: master plan 2.5 and 2.12 (borrowed column and argument operands, pooled
// registers): expressions over columns and arguments, with NULLs, overflow, division by zero and
// random selections, give the reference evaluator's rows, order and errors, over many chunks, on
// row pages and on a lent column batch.

/// Projected columns: `0` age (Int64), `1` score (Float64), `2` active (Bool). Arguments:
/// `0` Int64, `1` Float64, `2` Bool, `3` Int64 list.
fn gen_int(g: &mut Source, depth: u32) -> Expr {
    if depth == 0 || g.bool_with(0.3) {
        return match g.int(0u8..=3) {
            0 | 1 => Expr::Column(0),
            2 => Expr::Param(0),
            _ => Expr::Null(DataType::Int64),
        };
    }
    if g.bool_with(0.15) {
        return gen_case(g, depth - 1, gen_int);
    }
    if g.bool_with(0.15) {
        return Expr::Unary {
            op: UnaryOp::Neg,
            expr: Box::new(gen_int(g, depth - 1)),
        };
    }
    let op = *g.pick(&[
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Rem,
    ]);
    Expr::Binary {
        op,
        left: Box::new(gen_int(g, depth - 1)),
        right: Box::new(gen_int(g, depth - 1)),
    }
}

/// A `CASE` of one to three arms whose conditions and values may fail. Often the first arm takes
/// the rows where `c0 = p0` and a later condition divides by `c0 - p0`, which is zero exactly on
/// those rows, so a condition run over a row an earlier arm decided shows as an error the
/// reference lacks.
fn gen_case(g: &mut Source, depth: u32, value: fn(&mut Source, u32) -> Expr) -> Expr {
    let mut when_then: Vec<(Expr, Expr)> = (0..g.int(1usize..=3))
        .map(|_| (gen_bool(g, depth), value(g, depth)))
        .collect();
    if g.bool_with(0.4) {
        let first = Expr::Binary {
            op: BinaryOp::Eq,
            left: Box::new(Expr::Column(0)),
            right: Box::new(Expr::Param(0)),
        };
        let divisor = Expr::Binary {
            op: BinaryOp::Sub,
            left: Box::new(Expr::Column(0)),
            right: Box::new(Expr::Param(0)),
        };
        let later = Expr::Binary {
            op: BinaryOp::Gt,
            left: Box::new(Expr::Binary {
                op: BinaryOp::Div,
                left: Box::new(Expr::Param(0)),
                right: Box::new(divisor),
            }),
            right: Box::new(Expr::Param(0)),
        };
        when_then.truncate(1);
        let v = value(g, depth);
        when_then[0].0 = first;
        when_then.push((later, v));
    }
    Expr::Case {
        when_then,
        else_expr: Box::new(value(g, depth)),
    }
}

/// `ANY`, `ALL` or `NONE` of the list argument over a predicate on each item (column `0` of the
/// item schema) that may fail.
fn gen_list_pred(g: &mut Source) -> Expr {
    let operand = |g: &mut Source| match g.int(0u8..=2) {
        0 => Expr::Column(0),
        1 => Expr::Param(0),
        _ => Expr::Null(DataType::Int64),
    };
    let arith = Expr::Binary {
        op: *g.pick(&[BinaryOp::Add, BinaryOp::Rem, BinaryOp::Div]),
        left: Box::new(Expr::Column(0)),
        right: Box::new(operand(g)),
    };
    Expr::ListPred {
        kind: *g.pick(&[ListPredKind::Any, ListPredKind::All, ListPredKind::None]),
        list_expr: Box::new(Expr::Param(3)),
        item_pred: Box::new(Expr::Binary {
            op: *g.pick(&[BinaryOp::Eq, BinaryOp::Lt, BinaryOp::Ge]),
            left: Box::new(arith),
            right: Box::new(operand(g)),
        }),
    }
}

fn gen_float(g: &mut Source, depth: u32) -> Expr {
    if depth == 0 || g.bool_with(0.3) {
        return match g.int(0u8..=3) {
            0 | 1 => Expr::Column(1),
            2 => Expr::Param(1),
            _ => Expr::Null(DataType::Float64),
        };
    }
    if g.bool_with(0.15) {
        return Expr::Unary {
            op: UnaryOp::Neg,
            expr: Box::new(gen_float(g, depth - 1)),
        };
    }
    let op = *g.pick(&[BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div]);
    Expr::Binary {
        op,
        left: Box::new(gen_float(g, depth - 1)),
        right: Box::new(gen_float(g, depth - 1)),
    }
}

fn gen_bool(g: &mut Source, depth: u32) -> Expr {
    if depth == 0 || g.bool_with(0.2) {
        return match g.int(0u8..=2) {
            0 => Expr::Column(2),
            1 => Expr::Param(2),
            _ => Expr::Null(DataType::Bool),
        };
    }
    let cmp = *g.pick(&[
        BinaryOp::Eq,
        BinaryOp::Ne,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Gt,
        BinaryOp::Ge,
    ]);
    let bin = |op, l, r| Expr::Binary {
        op,
        left: Box::new(l),
        right: Box::new(r),
    };
    match g.int(0u8..=8) {
        0 | 1 => bin(cmp, gen_int(g, depth - 1), gen_int(g, depth - 1)),
        2 => bin(cmp, gen_float(g, depth - 1), gen_float(g, depth - 1)),
        3 => bin(
            *g.pick(&[BinaryOp::And, BinaryOp::Or]),
            gen_bool(g, depth - 1),
            gen_bool(g, depth - 1),
        ),
        4 => Expr::Unary {
            op: UnaryOp::Not,
            expr: Box::new(gen_bool(g, depth - 1)),
        },
        5 => Expr::Unary {
            op: if g.bool() {
                UnaryOp::IsNull
            } else {
                UnaryOp::IsNotNull
            },
            expr: Box::new(if g.bool() {
                gen_int(g, depth - 1)
            } else {
                gen_float(g, depth - 1)
            }),
        },
        6 => bin(BinaryOp::Eq, gen_bool(g, depth - 1), gen_bool(g, depth - 1)),
        7 => gen_list_pred(g),
        _ => gen_case(g, depth - 1, gen_bool),
    }
}

fn gen_any(g: &mut Source) -> Expr {
    match g.int(0u8..=3) {
        0 => gen_int(g, 3),
        1 => gen_float(g, 3),
        2 => gen_bool(g, 3),
        _ => Expr::Column(g.int(0u16..=2)),
    }
}

/// Bit-exact row equality, so a NaN result compares equal to itself.
fn same(a: &[Vec<ScalarValue>], b: &[Vec<ScalarValue>]) -> bool {
    let cell = |x: &ScalarValue, y: &ScalarValue| match (x, y) {
        (ScalarValue::Float64(p), ScalarValue::Float64(q)) => p.to_bits() == q.to_bits(),
        _ => x == y,
    };
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(r, s)| r.len() == s.len() && r.iter().zip(s).all(|(x, y)| cell(x, y)))
}

/// A random Project over an optional Filter of the operand columns and arguments.
fn gen_operand_plan(g: &mut Source) -> PlanSpec {
    let mut node = PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(1), FieldId(2), FieldId(3)],
        reverse: false,
        include_meta: false,
    };
    if g.bool_with(0.6) {
        node = PlanNode::Filter {
            input: Box::new(node),
            predicates: (0..g.int(1usize..=2))
                .map(|_| gen_bool(g, 3))
                .collect(),
        };
    }
    PlanSpec {
        param_types: vec![
            DataType::Int64,
            DataType::Float64,
            DataType::Bool,
            DataType::List(Box::new(DataType::Int64)),
        ],
        root: PlanNode::Project {
            input: Box::new(node),
            exprs: (0..g.int(1usize..=4)).map(|_| gen_any(g)).collect(),
        },
    }
}

/// Random arguments for the operand plans: extremes, NULLs and small values.
fn gen_operand_params(g: &mut Source) -> Vec<ScalarValue> {
    let extremes = [i64::MIN, i64::MAX, 0, 1, -1, i64::MAX / 2];
    vec![
        match g.int(0u8..=9) {
            0 => ScalarValue::Null,
            1..=3 => ScalarValue::Int64(*g.pick(&extremes)),
            _ => ScalarValue::Int64(g.int(-50i64..=50)),
        },
        if g.bool_with(0.1) {
            ScalarValue::Null
        } else {
            ScalarValue::Float64(f64::from(g.int(-40i32..=40)) * 0.5)
        },
        if g.bool_with(0.1) {
            ScalarValue::Null
        } else {
            ScalarValue::Bool(g.bool())
        },
        if g.bool_with(0.1) {
            ScalarValue::Null
        } else {
            ScalarValue::List(
                (0..g.int(0usize..=6))
                    .map(|_| match g.int(0u8..=5) {
                        0 => ScalarValue::Null,
                        _ => ScalarValue::Int64(g.int(-3i64..=3)),
                    })
                    .collect(),
            )
        },
    ]
}

#[test]
fn prop_operand_expressions_match_reference_over_many_chunks() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());
    check_source(&Config::default().tests(150), |g: &mut Source| {
        // More rows than one chunk holds, so the pooled registers are reused across chunks.
        let rows = gen_rows(g, 2500);
        let cols = OwnedColumns::from_rows(&rows);
        let host = SampleHost::new(rows);
        let spec = gen_operand_plan(g);
        let param_vals = gen_operand_params(g);
        let params = borrow_params(&param_vals);
        let expected = ReferenceEvaluator::new(&*dialect, &host).eval(&spec, &params, None);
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
                SimdTable::detect(sagax::SimdTier::Avx512),
                ExecutionKnobs::default(),
                NativeHooks::default(),
                64 * 1024,
            )
            .map_err(|e| e.to_string())?;
            let mut sink = MemoryRowSink::new();
            let got = if columnar {
                drive_column_batches(&mut driver, &cols, 8, 512, &mut sink)
            } else {
                drive_row_pages(&mut driver, &host, 700, 512, &mut sink)
            };
            let path = if columnar { "ColumnBatch" } else { "row pages" };
            match (&expected, &got) {
                (Ok(want), Ok(())) if same(want, &sink.rows) => {}
                (Err(a), Err(b)) if core::mem::discriminant(a) == core::mem::discriminant(b) => {}
                _ => {
                    let at = expected.as_ref().ok().and_then(|want| {
                        want.iter()
                            .zip(&sink.rows)
                            .position(|(w, g)| !same(&[w.clone()], &[g.clone()]))
                            .map(|i| (i, want[i].clone(), sink.rows[i].clone()))
                    });
                    return Err(format!(
                        "{path} diverged at {at:?}\n  plan: {spec:?}\n  params: {param_vals:?}\n  expected {} rows: {:?}\n  got: {got:?} / {} rows",
                        expected.as_ref().map_or(0, Vec::len),
                        expected.as_ref().err(),
                        sink.rows.len()
                    ));
                }
            }
        }
        Ok(())
    })
    .assert_passed();
}

// Expected behaviour: master plan 2.12 (a primitive works on the selected rows whose operands are
// valid and nothing else): Div, Rem, Neg and overflowing arithmetic whose failing rows are
// unselected or NULL raise no error, and a failing selected row raises the reference's error,
// whatever the chunk size, the selection form the knobs force and the CPU tier of the table.

#[test]
fn prop_numeric_primitives_match_reference_under_every_chunk_form_and_tier() {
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
        let rows = gen_rows(g, 700);
        let host = SampleHost::new(rows);
        let spec = gen_operand_plan(g);
        let param_vals = gen_operand_params(g);
        let params = borrow_params(&param_vals);
        let expected = ReferenceEvaluator::new(&*dialect, &host).eval(&spec, &params, None);
        let prog = Arc::new(PlanLowerer::lower(&spec, &cat, &*dialect).map_err(|e| e.to_string())?);
        let knobs = ExecutionKnobs {
            chunk_cap: *g.pick(&[1usize, 7, 63, 64, 65, 1024]),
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
            64 * 1024,
        )
        .map_err(|e| e.to_string())?;
        let mut sink = MemoryRowSink::new();
        let got = drive_row_pages(&mut driver, &host, 700, 512, &mut sink);
        match (&expected, &got) {
            (Ok(want), Ok(())) if same(want, &sink.rows) => Ok(()),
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

// Expected behaviour: master plan 2.12 (parameter tables built once per run): IN over String and
// Int64 lists and LIKE over a pattern argument give the reference evaluator's rows, order and
// errors over many chunks, and single-document evaluation follows the arguments as they change.

/// Projected columns: `0` id (String), `1` age (Int64). Arguments: `0` String list, `1` pattern,
/// `2` Int64 list.
fn gen_in_like_param_types() -> Vec<DataType> {
    vec![
        DataType::List(Box::new(DataType::String)),
        DataType::String,
        DataType::List(Box::new(DataType::Int64)),
    ]
}

fn gen_in_like_params(g: &mut Source, rows: &[Vec<ScalarValue>]) -> Vec<ScalarValue> {
    let strings = if g.bool_with(0.08) {
        ScalarValue::Null
    } else {
        let n = g.int(0usize..=40);
        ScalarValue::List(
            (0..n)
                .map(|_| match g.int(0u8..=9) {
                    0 => ScalarValue::Null,
                    1..=5 if !rows.is_empty() => rows[g.index(rows.len())][0].clone(),
                    6 => ScalarValue::String(String::new()),
                    7 => ScalarValue::String(format!(
                        "long_doc_identifier_prefix_{}",
                        g.int(0u8..=9)
                    )),
                    _ => ScalarValue::String(format!("d{}", g.int(0u16..=60))),
                })
                .collect(),
        )
    };
    let patterns = [
        "d1%",
        "%1",
        "%1%",
        "d_",
        "%",
        "",
        "long%",
        "%_prefix_%",
        "D1%",
        "d\\%",
        "_1_",
        "%d%1%",
        "d12",
        "LONG_DOC%",
    ];
    let pattern = if g.bool_with(0.08) {
        ScalarValue::Null
    } else {
        ScalarValue::String((*g.pick(&patterns)).to_owned())
    };
    let ints = if g.bool_with(0.08) {
        ScalarValue::Null
    } else {
        let n = g.int(0usize..=30);
        ScalarValue::List(
            (0..n)
                .map(|_| {
                    if g.bool_with(0.1) {
                        ScalarValue::Null
                    } else {
                        ScalarValue::Int64(g.int(-20i64..=20))
                    }
                })
                .collect(),
        )
    };
    vec![strings, pattern, ints]
}

fn gen_in_like_pred(g: &mut Source, depth: u32) -> Expr {
    let in_ids = || Expr::InList {
        expr: Box::new(Expr::Column(0)),
        list_param: 0,
    };
    match g.int(0u8..=7) {
        0 => in_ids(),
        1 => Expr::Like {
            expr: Box::new(Expr::Column(0)),
            pattern_param: 1,
            case_insensitive: g.bool(),
        },
        2 => Expr::InList {
            expr: Box::new(Expr::Column(1)),
            list_param: 2,
        },
        3 if depth > 0 => Expr::Unary {
            op: UnaryOp::Not,
            expr: Box::new(gen_in_like_pred(g, depth - 1)),
        },
        4 if depth > 0 => Expr::Binary {
            op: *g.pick(&[BinaryOp::And, BinaryOp::Or]),
            left: Box::new(gen_in_like_pred(g, depth - 1)),
            right: Box::new(gen_in_like_pred(g, depth - 1)),
        },
        _ => in_ids(),
    }
}

#[test]
fn prop_in_and_like_match_reference_over_many_chunks() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());
    check_source(&Config::default().tests(150), |g: &mut Source| {
        let mut rows = gen_rows(g, 2500);
        // Texts that hold the wildcard characters themselves.
        let wild = ["%", "%1", "d%1", "d1%x", "d_", "%%", "long%doc_prefix_1"];
        for row in &mut rows {
            if let ScalarValue::String(s) = &mut row[0]
                && g.bool_with(0.1)
            {
                (*g.pick(&wild)).clone_into(s);
            }
        }
        let cols = OwnedColumns::from_rows(&rows);
        let param_vals = gen_in_like_params(g, &rows);
        let host = SampleHost::new(rows);
        let mut node = PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(0), FieldId(1)],
            reverse: false,
            include_meta: false,
        };
        if g.bool_with(0.7) {
            node = PlanNode::Filter {
                input: Box::new(node),
                predicates: (0..g.int(1usize..=2))
                    .map(|_| gen_in_like_pred(g, 2))
                    .collect(),
            };
        }
        let spec = PlanSpec {
            param_types: gen_in_like_param_types(),
            root: PlanNode::Project {
                input: Box::new(node),
                exprs: (0..g.int(1usize..=3))
                    .map(|_| {
                        if g.bool_with(0.3) {
                            Expr::Column(g.int(0u16..=1))
                        } else {
                            gen_in_like_pred(g, 2)
                        }
                    })
                    .collect(),
            },
        };
        let params = borrow_params(&param_vals);
        let expected = ReferenceEvaluator::new(&*dialect, &host).eval(&spec, &params, None);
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
                SimdTable::detect(sagax::SimdTier::Avx512),
                ExecutionKnobs::default(),
                NativeHooks::default(),
                64 * 1024,
            )
            .map_err(|e| e.to_string())?;
            let mut sink = MemoryRowSink::new();
            let got = if columnar {
                drive_column_batches(&mut driver, &cols, 8, 512, &mut sink)
            } else {
                drive_row_pages(&mut driver, &host, 700, 512, &mut sink)
            };
            let path = if columnar { "ColumnBatch" } else { "row pages" };
            // Two argument lists and one pattern in both case modes: independent of the chunk count.
            if driver.param_table_builds() > 4 {
                return Err(format!(
                    "{path} built {} parameter tables for one run\n  plan: {spec:?}",
                    driver.param_table_builds()
                ));
            }
            match (&expected, &got) {
                (Ok(want), Ok(())) if same(want, &sink.rows) => {}
                (Err(a), Err(b)) if core::mem::discriminant(a) == core::mem::discriminant(b) => {}
                _ => {
                    return Err(format!(
                        "{path} diverged\n  plan: {spec:?}\n  params: {param_vals:?}\n  expected: {:?} / {} rows\n  got: {got:?} / {} rows",
                        expected.as_ref().err(),
                        expected.as_ref().map_or(0, Vec::len),
                        sink.rows.len()
                    ));
                }
            }
        }
        Ok(())
    })
    .assert_passed();
}

/// Rewrite every string of `vals` in place with another string of the same length, so the
/// argument storage keeps its address and length while its content changes.
fn rewrite_in_place(vals: &mut [ScalarValue], g: &mut Source) {
    fn swap_text(s: &mut String, g: &mut Source) {
        let flip = g.bool();
        // Map each ASCII letter or digit to another of the same width.
        let text: String = s
            .chars()
            .map(|c| match c {
                'd' if flip => 'e',
                'e' if flip => 'd',
                '1'..='8' if flip => char::from(c as u8 + 1),
                _ => c,
            })
            .collect();
        s.clear();
        s.push_str(&text);
    }
    for v in vals {
        match v {
            ScalarValue::String(s) => swap_text(s, g),
            ScalarValue::List(items) => rewrite_in_place(items, g),
            ScalarValue::Int64(i) => *i = i.wrapping_add(g.int(0i64..=1)),
            _ => {}
        }
    }
}

#[test]
fn prop_single_row_filter_follows_changing_arguments() {
    let cat = Arc::new(sample_catalog(1));
    let dialect = Arc::new(StandardDialect::new());
    check_source(&Config::default().tests(60), |g: &mut Source| {
        let rows = gen_rows(g, 24);
        let mut param_vals = gen_in_like_params(g, &rows);
        let host = SampleHost::new(rows);
        let spec = PlanSpec {
            param_types: gen_in_like_param_types(),
            root: PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: (0..g.int(1usize..=2))
                    .map(|_| gen_in_like_pred(g, 1))
                    .collect(),
            },
        };
        let mut bytes = Vec::new();
        sagax::encode_plan(&spec, &mut bytes).map_err(|e| e.to_string())?;
        let engine = Engine::builder()
            .catalog(cat.clone())
            .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
            .layouts(host.registry())
            .cache(
                CacheConfig::memory()
                    .max_memory(1024 * 1024)
                    .build()
                    .map_err(|e| e.to_string())?,
            )
            .build()
            .map_err(|e| e.to_string())?;
        let mut ws = engine.workspace();
        let prep = engine.prepare(&mut ws, &bytes).map_err(|e| e.to_string())?;

        // Arguments unchanged over the sequence, then rewritten in place, twice.
        for phase in 0..3 {
            if phase > 0 {
                rewrite_in_place(&mut param_vals, g);
            }
            let params = borrow_params(&param_vals);
            for (i, row) in host.rows.iter().enumerate() {
                let one = SampleHost::new(vec![row.clone()]);
                let want = ReferenceEvaluator::new(&*dialect, &one).eval(&spec, &params, None);
                let entry = RowEntry {
                    key: &[],
                    value: &host.encoded[i],
                    doc_id: None,
                    deleted: false,
                    version: i as u64 + 1,
                };
                let got = prep.eval_single_doc(&mut ws, &params, &entry);
                match (&want, &got) {
                    (Ok(w), Ok(m)) if w.is_empty() != *m => {}
                    (Err(a), Err(b)) if core::mem::discriminant(a) == core::mem::discriminant(b) => {}
                    _ => {
                        return Err(format!(
                            "phase {phase} row {i} diverged\n  plan: {spec:?}\n  params: {param_vals:?}\n  expected {want:?}, got {got:?}"
                        ));
                    }
                }
            }
        }
        Ok(())
    })
    .assert_passed();
}

#[test]
fn single_doc_switching_programs_uses_each_programs_list() {
    let cat = Arc::new(sample_catalog(1));
    let dialect = Arc::new(StandardDialect::new());
    let host = SampleHost::new(vec![vec![
        ScalarValue::String("d1".to_owned()),
        ScalarValue::Int64(1),
        ScalarValue::Float64(0.0),
        ScalarValue::Bool(true),
    ]]);
    let spec = |extra: bool| {
        let mut predicates = vec![Expr::InList {
            expr: Box::new(Expr::Column(0)),
            list_param: 0,
        }];
        if extra {
            predicates.push(Expr::Unary {
                op: UnaryOp::IsNotNull,
                expr: Box::new(Expr::Column(1)),
            });
        }
        PlanSpec {
            param_types: vec![DataType::List(Box::new(DataType::String))],
            root: PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates,
            },
        }
    };
    let engine = Engine::builder()
        .catalog(cat)
        .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
        .layouts(host.registry())
        .cache(
            CacheConfig::memory()
                .max_memory(1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let mut ws = engine.workspace();
    let (mut bytes_a, mut bytes_b) = (Vec::new(), Vec::new());
    sagax::encode_plan(&spec(false), &mut bytes_a).unwrap();
    sagax::encode_plan(&spec(true), &mut bytes_b).unwrap();
    let prep_a = engine.prepare(&mut ws, &bytes_a).unwrap();
    let prep_b = engine.prepare(&mut ws, &bytes_b).unwrap();
    let list_a = vec![ScalarValue::List(vec![ScalarValue::String(
        "d1".to_owned(),
    )])];
    let list_b = vec![ScalarValue::List(vec![ScalarValue::String(
        "zz".to_owned(),
    )])];
    let (pa, pb) = (borrow_params(&list_a), borrow_params(&list_b));
    let entry = RowEntry {
        key: &[],
        value: &host.encoded[0],
        doc_id: None,
        deleted: false,
        version: 1,
    };
    for _ in 0..2 {
        assert!(prep_a.eval_single_doc(&mut ws, &pa, &entry).unwrap());
        assert!(
            !prep_b.eval_single_doc(&mut ws, &pb, &entry).unwrap(),
            "program B read program A's IN table"
        );
    }
}

/// Arguments of every type: `0` String, `1` Bytes, `2` Timestamp, `3` Float64, `4` Bool, `5` Json,
/// `6` FixedVector(2), `7` List(String).
fn gen_every_type_param_types() -> Vec<DataType> {
    vec![
        DataType::String,
        DataType::Bytes,
        DataType::Timestamp,
        DataType::Float64,
        DataType::Bool,
        DataType::Json,
        DataType::FixedVector(2),
        DataType::List(Box::new(DataType::String)),
    ]
}

fn gen_every_type_params(g: &mut Source) -> Vec<ScalarValue> {
    let nullable = |g: &mut Source, v: ScalarValue| {
        if g.bool_with(0.1) {
            ScalarValue::Null
        } else {
            v
        }
    };
    let text = format!("arg_{}", g.int(0u8..=3));
    let bytes = vec![g.int(0u8..=3); g.int(0usize..=20)];
    let ts = g.int(-5i64..=5);
    let f = g.int(-3i64..=3) as f64 / 2.0;
    let b = g.bool();
    let json = sagax::JsonValue::object(vec![(
        format!("k{}", g.int(0u8..=2)),
        sagax::JsonValue::Int(g.int(0i64..=2)),
    )]);
    let vec2 = vec![g.int(0i64..=2) as f32, 1.0];
    let list = (0..g.int(0usize..=4))
        .map(|_| ScalarValue::String(format!("d{}", g.int(0u8..=5))))
        .collect();
    vec![
        nullable(g, ScalarValue::String(text)),
        nullable(g, ScalarValue::Bytes(bytes)),
        nullable(g, ScalarValue::Timestamp(ts)),
        nullable(g, ScalarValue::Float64(f)),
        nullable(g, ScalarValue::Bool(b)),
        nullable(g, ScalarValue::Json(json)),
        nullable(g, ScalarValue::FixedVector(vec2)),
        nullable(g, ScalarValue::List(list)),
    ]
}

/// An expression that reads an argument of some type through a path that hands it to a dialect
/// (a function call, a cast, a comparison of two arguments) or reads it in place.
fn gen_every_type_expr(g: &mut Source) -> Expr {
    let p = Expr::Param;
    let same = |op: BinaryOp, slot: u16| Expr::Binary {
        op,
        left: Box::new(Expr::Param(slot)),
        right: Box::new(Expr::Param(slot)),
    };
    match g.int(0u8..=14) {
        0 => Expr::Call {
            func: std_func::STR_CONCAT,
            args: vec![Expr::Column(0), p(0)],
        },
        1 => Expr::Cast {
            expr: Box::new(p(0)),
            target: DataType::Bytes,
        },
        2 => Expr::Cast {
            expr: Box::new(p(1)),
            target: DataType::String,
        },
        3 => Expr::Binary {
            op: *g.pick(&[BinaryOp::Eq, BinaryOp::Lt, BinaryOp::Ge]),
            left: Box::new(Expr::Column(0)),
            right: Box::new(p(0)),
        },
        4 => same(*g.pick(&[BinaryOp::Eq, BinaryOp::Lt]), 1),
        5 => same(BinaryOp::Eq, 2),
        6 => same(*g.pick(&[BinaryOp::Eq, BinaryOp::Gt]), 3),
        7 => same(BinaryOp::And, 4),
        8 => same(BinaryOp::Eq, 5),
        9 => same(BinaryOp::Eq, 6),
        10 => same(BinaryOp::Eq, 7),
        11 => Expr::Binary {
            op: BinaryOp::Add,
            left: Box::new(Expr::Column(1)),
            right: Box::new(Expr::Cast {
                expr: Box::new(p(2)),
                target: DataType::Int64,
            }),
        },
        12 => p(0),
        13 => p(5),
        _ => p(7),
    }
}

#[test]
fn prop_arguments_of_every_type_match_reference_over_many_chunks() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());
    check_source(&Config::default().tests(150), |g: &mut Source| {
        let rows = gen_rows(g, 700);
        let cols = OwnedColumns::from_rows(&rows);
        let param_vals = gen_every_type_params(g);
        let host = SampleHost::new(rows);
        let spec = PlanSpec {
            param_types: gen_every_type_param_types(),
            root: PlanNode::Project {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1)],
                    reverse: false,
                    include_meta: false,
                }),
                exprs: (0..g.int(1usize..=3))
                    .map(|_| gen_every_type_expr(g))
                    .collect(),
            },
        };
        let params = borrow_params(&param_vals);
        let expected = ReferenceEvaluator::new(&*dialect, &host).eval(&spec, &params, None);
        let prog = PlanLowerer::lower(&spec, &cat, &*dialect).map_err(|e| e.to_string())?;
        let prog = Arc::new(prog);
        for columnar in [false, true] {
            let mut driver = PipelineDriver::new(
                Arc::clone(&prog),
                &params,
                Arc::clone(&dialect) as Arc<dyn sagax::Dialect>,
                host.registry(),
                None,
                Arc::new(CappedLedger::new(4 * 1024 * 1024)),
                Arc::new(MemorySpillStore::new()),
                SimdTable::detect(sagax::SimdTier::Avx512),
                ExecutionKnobs::default(),
                NativeHooks::default(),
                64 * 1024,
            )
            .map_err(|e| e.to_string())?;
            let mut sink = MemoryRowSink::new();
            let got = if columnar {
                drive_column_batches(&mut driver, &cols, 8, 256, &mut sink)
            } else {
                drive_row_pages(&mut driver, &host, 300, 256, &mut sink)
            };
            // One owned copy per argument, however many chunks the run reads.
            if driver.param_cache_fills() > param_vals.len() as u64 {
                return Err(format!(
                    "{} argument copies for {} arguments\n  plan: {spec:?}",
                    driver.param_cache_fills(),
                    param_vals.len()
                ));
            }
            match (&expected, &got) {
                (Ok(want), Ok(())) if same(want, &sink.rows) => {}
                (Err(a), Err(b)) if core::mem::discriminant(a) == core::mem::discriminant(b) => {}
                _ => {
                    return Err(format!(
                        "diverged (columnar = {columnar})\n  plan: {spec:?}\n  params: {param_vals:?}\n  expected: {:?} / {} rows\n  got: {got:?} / {} rows",
                        expected.as_ref().err(),
                        expected.as_ref().map_or(0, Vec::len),
                        sink.rows.len()
                    ));
                }
            }
        }
        Ok(())
    })
    .assert_passed();
}
