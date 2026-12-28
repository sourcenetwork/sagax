// Expected behaviour: master plan 5 & 6.1 (randomized Sort, TopK, Aggregate, HashJoin
// across Inner/Left/Right/Full/Semi/Anti, Distinct, SetOp, and RankFusion under tight
// CappedLedger + MemorySpillStore budgets match ReferenceEvaluator without leaks).

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    AggSpec, AggregateKind, BinaryOp, CappedLedger, CollectionId, DataType, ExecutionKnobs, Expr,
    FieldId, JoinKind, Ledger, MemoryRowSink, MemorySpillStore, NativeHooks, NullOrder, ParamValue,
    PipelineDriver, PlanLowerer, PlanNode, PlanSpec, ReferenceEvaluator, RunStats, ScalarValue,
    SetOpKind, SimdTable, SortDir, SortKeySpec, StandardDialect,
};
use sagax_pbt::{SampleHost, check_source, drive_row_pages, gen_rows, sample_catalog};

fn run_driver_plan(
    plan: &PlanSpec,
    params: &[ParamValue<'_>],
    host: &SampleHost,
    cat: &sagax::MemoryCatalog,
    dialect: &Arc<StandardDialect>,
    soft_budget: usize,
) -> std::result::Result<Vec<Vec<ScalarValue>>, String> {
    run_driver_with_knobs(
        plan,
        params,
        host,
        cat,
        dialect,
        ExecutionKnobs::default(),
        soft_budget,
        5,
        64,
    )
    .map(|(rows, _)| rows)
}

#[allow(clippy::too_many_arguments)]
fn run_driver_with_knobs(
    plan: &PlanSpec,
    params: &[ParamValue<'_>],
    host: &SampleHost,
    cat: &sagax::MemoryCatalog,
    dialect: &Arc<StandardDialect>,
    knobs: ExecutionKnobs,
    soft_budget: usize,
    page_size: usize,
    row_budget: usize,
) -> std::result::Result<(Vec<Vec<ScalarValue>>, RunStats), String> {
    let prog = Arc::new(PlanLowerer::lower(plan, cat, &**dialect).map_err(|e| e.to_string())?);
    let ledger: Arc<dyn Ledger> = Arc::new(CappedLedger::new(8 * 1024 * 1024));
    let mut driver = PipelineDriver::new(
        prog,
        params,
        Arc::clone(dialect) as Arc<dyn sagax::Dialect>,
        host.registry(),
        None,
        Arc::clone(&ledger),
        Arc::new(MemorySpillStore::new()),
        SimdTable::scalar(),
        knobs,
        NativeHooks::default(),
        soft_budget,
    )
    .map_err(|e| e.to_string())?;
    let mut sink = MemoryRowSink::new();
    drive_row_pages(&mut driver, host, page_size, row_budget, &mut sink)
        .map_err(|e| e.to_string())?;
    let stats = driver.stats().clone();
    drop(driver);
    if ledger.used_bytes() != 0 {
        return Err(format!("ledger leaked {} bytes", ledger.used_bytes()));
    }
    Ok((sink.rows, stats))
}

#[test]
fn prop_blocking_operators_match_reference_under_spill_budget() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());

    check_source(&Config::default().tests(45), |g: &mut Source| {
        let rows = gen_rows(g, 28);
        let host = SampleHost::new(rows);
        let soft_budget = g.int(256usize..=2048);

        // 1. TopK
        let k_limit = g.int(-2i64..=8);
        let k_off = g.int(0i64..=3);
        let topk_plan = PlanSpec {
            param_types: vec![DataType::Int64, DataType::Int64],
            root: PlanNode::TopK {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1)],
                    reverse: false,
                    include_meta: false,
                }),
                keys: vec![
                    SortKeySpec {
                        expr: Expr::Column(1),
                        dir: SortDir::Desc,
                        nulls: NullOrder::NullsLast,
                    },
                    SortKeySpec {
                        expr: Expr::Column(0),
                        dir: SortDir::Asc,
                        nulls: NullOrder::NullsFirst,
                    },
                ],
                limit_param: 0,
                offset_param: 1,
            },
        };
        let topk_params = [ParamValue::Int64(k_limit), ParamValue::Int64(k_off)];
        let exp_topk = ReferenceEvaluator::new(&*dialect, &host)
            .eval(&topk_plan, &topk_params, None)
            .map_err(|e| e.to_string())?;
        let got_topk =
            run_driver_plan(&topk_plan, &topk_params, &host, &cat, &dialect, soft_budget)?;
        if got_topk != exp_topk {
            return Err("TopK mismatch".to_owned());
        }

        // 2. HashJoin across all 6 join kinds wrapped in deterministic Sort.
        let jkind = *g.pick(&[
            JoinKind::Inner,
            JoinKind::Left,
            JoinKind::Right,
            JoinKind::Full,
            JoinKind::Semi,
            JoinKind::Anti,
        ]);
        let mut join_keys = vec![
            SortKeySpec {
                expr: Expr::Column(0),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsFirst,
            },
            SortKeySpec {
                expr: Expr::Column(1),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsFirst,
            },
        ];
        if matches!(
            jkind,
            JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full
        ) {
            join_keys.push(SortKeySpec {
                expr: Expr::Column(2),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsFirst,
            });
            join_keys.push(SortKeySpec {
                expr: Expr::Column(3),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsFirst,
            });
        }
        let join_plan = PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Sort {
                input: Box::new(PlanNode::HashJoin {
                    left: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(3)],
                        reverse: false,
                        include_meta: false,
                    }),
                    right: Box::new(PlanNode::Filter {
                        input: Box::new(PlanNode::Scan {
                            collection: CollectionId(1),
                            projection: vec![FieldId(0), FieldId(1)],
                            reverse: false,
                            include_meta: false,
                        }),
                        predicates: vec![Expr::Binary {
                            op: BinaryOp::Ge,
                            left: Box::new(Expr::Column(1)),
                            right: Box::new(Expr::Param(0)),
                        }],
                    }),
                    left_keys: vec![Expr::Column(0)],
                    right_keys: vec![Expr::Column(0)],
                    on_filter: None,
                    kind: jkind,
                }),
                keys: join_keys,
                prefix_sorted_len: 0,
            },
        };
        let jp = [ParamValue::Int64(g.int(-20i64..=20))];
        let exp_join = ReferenceEvaluator::new(&*dialect, &host)
            .eval(&join_plan, &jp, None)
            .map_err(|e| e.to_string())?;
        let got_join = run_driver_plan(&join_plan, &jp, &host, &cat, &dialect, soft_budget)?;
        if got_join != exp_join {
            return Err(format!("HashJoin {jkind:?} mismatch"));
        }

        // 3. Distinct + SetOp (Union, UnionAll, Intersect, Except) sorted deterministically.
        let skind = *g.pick(&[
            SetOpKind::Union,
            SetOpKind::UnionAll,
            SetOpKind::Intersect,
            SetOpKind::Except,
        ]);
        let set_plan = PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Sort {
                input: Box::new(PlanNode::Distinct {
                    input: Box::new(PlanNode::SetOp {
                        left: Box::new(PlanNode::Scan {
                            collection: CollectionId(1),
                            projection: vec![FieldId(0)],
                            reverse: false,
                            include_meta: false,
                        }),
                        right: Box::new(PlanNode::Project {
                            input: Box::new(PlanNode::Filter {
                                input: Box::new(PlanNode::Scan {
                                    collection: CollectionId(1),
                                    projection: vec![FieldId(0), FieldId(1)],
                                    reverse: false,
                                    include_meta: false,
                                }),
                                predicates: vec![Expr::Binary {
                                    op: BinaryOp::Lt,
                                    left: Box::new(Expr::Column(1)),
                                    right: Box::new(Expr::Param(0)),
                                }],
                            }),
                            exprs: vec![Expr::Column(0)],
                        }),
                        kind: skind,
                    }),
                    key_cols: vec![0],
                }),
                keys: vec![SortKeySpec {
                    expr: Expr::Column(0),
                    dir: SortDir::Asc,
                    nulls: NullOrder::NullsFirst,
                }],
                prefix_sorted_len: 0,
            },
        };
        let sp = [ParamValue::Int64(g.int(-50i64..=50))];
        let exp_set = ReferenceEvaluator::new(&*dialect, &host)
            .eval(&set_plan, &sp, None)
            .map_err(|e| e.to_string())?;
        let got_set = run_driver_plan(&set_plan, &sp, &host, &cat, &dialect, soft_budget)?;
        if got_set != exp_set {
            return Err(format!("SetOp {skind:?} mismatch"));
        }

        // 4. Ungrouped & grouped Aggregate with CountDistinct + Sum.
        let agg_plan = PlanSpec {
            param_types: vec![],
            root: PlanNode::Sort {
                input: Box::new(PlanNode::Aggregate {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(3), FieldId(1)],
                        reverse: false,
                        include_meta: false,
                    }),
                    group_by: vec![Expr::Column(0)],
                    aggs: vec![
                        AggSpec {
                            kind: AggregateKind::CountDistinct,
                            expr: Some(Expr::Column(1)),
                            filter: None,
                        },
                        AggSpec {
                            kind: AggregateKind::Sum,
                            expr: Some(Expr::Column(1)),
                            filter: None,
                        },
                    ],
                    keep_group_members: false,
                }),
                keys: vec![SortKeySpec {
                    expr: Expr::Column(0),
                    dir: SortDir::Asc,
                    nulls: NullOrder::NullsFirst,
                }],
                prefix_sorted_len: 0,
            },
        };
        let exp_agg = ReferenceEvaluator::new(&*dialect, &host).eval(&agg_plan, &[], None);
        let got_agg = run_driver_plan(&agg_plan, &[], &host, &cat, &dialect, soft_budget);
        match (exp_agg, got_agg) {
            (Ok(e), Ok(g)) if e == g => {}
            (Err(_), Err(_)) => {}
            (Ok(_), Err(e)) => return Err(format!("Reference Ok but driver Err: {e}")),
            (Err(e), Ok(_)) => return Err(format!("Reference Err ({e}) but driver Ok")),
            (Ok(_), Ok(_)) => return Err("Aggregate CountDistinct+Sum mismatch".to_owned()),
        }
        Ok(())
    })
    .assert_passed();
}

/// Generate `n` rows matching `sample_catalog` with controlled `age` in `0..100` so a single
/// threshold parameter sweeps selectivity across the full 0%..100% range, including sparse packing.
fn gen_pack_rows(g: &mut Source, max_rows: usize) -> Vec<Vec<ScalarValue>> {
    let n = g.int(1usize..=max_rows);
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let id = if g.bool_with(0.35) {
            format!("long_packed_row_id_{i:04}_{}", g.int(0u32..=999))
        } else {
            format!("r{i}")
        };
        let age = if g.bool_with(0.1) {
            ScalarValue::Null
        } else {
            ScalarValue::Int64(g.int(0i64..=99))
        };
        let score = if g.bool_with(0.1) {
            ScalarValue::Null
        } else {
            ScalarValue::Float64((g.int(-200i32..=200) as f64) * 0.5)
        };
        let active = if g.bool_with(0.1) {
            ScalarValue::Null
        } else {
            ScalarValue::Bool(g.bool())
        };
        rows.push(vec![ScalarValue::String(id), age, score, active]);
    }
    rows
}

fn asc_keys(cols: &[u16]) -> Vec<SortKeySpec> {
    cols.iter()
        .map(|&c| SortKeySpec {
            expr: Expr::Column(c),
            dir: SortDir::Asc,
            nulls: NullOrder::NullsFirst,
        })
        .collect()
}

#[test]
fn prop_sparse_pack_blocking_ops_match_reference() {
    let cat = sample_catalog(1);
    let dialect = Arc::new(StandardDialect::new());

    check_source(&Config::default().tests(80), |g: &mut Source| {
        let chunk_cap = *g.pick(&[1usize, 3, 7, 9, 16, 31, 60, 64, 256, 1024, 2048]);
        let compact_threshold = *g.pick(&[0.0f64, 0.15, 0.25, 0.4, 0.6, 0.9, 1.0]);
        let knobs = ExecutionKnobs {
            chunk_cap,
            compact_threshold,
            ..ExecutionKnobs::default()
        };
        // Exercise >1,024 rows on large-cap trials so the 1,024 clamp and cap-crossing packs fire.
        let max_rows = if chunk_cap >= 1024 && g.bool_with(0.35) {
            1_200
        } else {
            240
        };
        let rows = gen_pack_rows(g, max_rows);
        let host = SampleHost::new(rows);
        let page_size = g.int(1usize..=250);
        let row_budget = *g.pick(&[1usize, 7, 32, 128, 256, 4096]);
        let op_kind = g.index(6);
        let soft_budget = if op_kind >= 2 {
            // Spilled hash joins require enough memory for at least two partition pages.
            *g.pick(&[256 * 1024usize, 512 * 1024, 1024 * 1024])
        } else {
            *g.pick(&[512usize, 2048, 8192, 64 * 1024])
        };
        let selectivity = g.int(0i64..=100);
        let eff_cap = knobs.effective_chunk_cap() as u64;

        let scan_all = || PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(0), FieldId(1), FieldId(3)],
            reverse: false,
            include_meta: false,
        };
        let filter_col = |input, col: u16, param: u16| PlanNode::Filter {
            input: Box::new(input),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Lt,
                left: Box::new(Expr::Column(col)),
                right: Box::new(Expr::Param(param)),
            }],
        };
        match op_kind {
            0 => {
                // Sparse Filter -> Sort
                let plan = PlanSpec {
                    param_types: vec![DataType::Int64],
                    root: PlanNode::Sort {
                        input: Box::new(filter_col(scan_all(), 1, 0)),
                        keys: asc_keys(&[1, 0, 2]),
                        prefix_sorted_len: 0,
                    },
                };
                let params = [ParamValue::Int64(selectivity)];
                let exp = ReferenceEvaluator::new(&*dialect, &host)
                    .eval(&plan, &params, None)
                    .map_err(|e| e.to_string())?;
                let (got, stats) = run_driver_with_knobs(
                    &plan,
                    &params,
                    &host,
                    &cat,
                    &dialect,
                    knobs,
                    soft_budget,
                    page_size,
                    row_budget,
                )?;
                if got != exp {
                    return Err(format!(
                        "Filter->Sort mismatch (cap={chunk_cap}, thr={compact_threshold}, sel={selectivity})"
                    ));
                }
                if stats.max_blocking_chunk_rows > eff_cap {
                    return Err(format!(
                        "Filter->Sort blocking chunk {} > effective cap {eff_cap}",
                        stats.max_blocking_chunk_rows
                    ));
                }
            }
            1 => {
                // Sparse Filter -> Aggregate (grouped or ungrouped)
                let grouped = g.bool();
                let agg = PlanNode::Aggregate {
                    input: Box::new(filter_col(scan_all(), 1, 0)),
                    group_by: if grouped { vec![Expr::Column(2)] } else { vec![] },
                    aggs: vec![
                        AggSpec {
                            kind: AggregateKind::Count,
                            expr: None,
                            filter: None,
                        },
                        AggSpec {
                            kind: AggregateKind::Sum,
                            expr: Some(Expr::Column(1)),
                            filter: None,
                        },
                    ],
                    keep_group_members: false,
                };
                let root = if grouped {
                    PlanNode::Sort {
                        input: Box::new(agg),
                        keys: asc_keys(&[0]),
                        prefix_sorted_len: 0,
                    }
                } else {
                    agg
                };
                let plan = PlanSpec {
                    param_types: vec![DataType::Int64],
                    root,
                };
                let params = [ParamValue::Int64(selectivity)];
                let exp = ReferenceEvaluator::new(&*dialect, &host)
                    .eval(&plan, &params, None)
                    .map_err(|e| e.to_string())?;
                let (got, stats) = run_driver_with_knobs(
                    &plan,
                    &params,
                    &host,
                    &cat,
                    &dialect,
                    knobs,
                    soft_budget,
                    page_size,
                    row_budget,
                )?;
                if got != exp {
                    return Err(format!(
                        "Filter->Aggregate(grouped={grouped}) mismatch (cap={chunk_cap}, thr={compact_threshold}, sel={selectivity})"
                    ));
                }
                if stats.max_blocking_chunk_rows > eff_cap {
                    return Err(format!(
                        "Filter->Aggregate blocking chunk {} > effective cap {eff_cap}",
                        stats.max_blocking_chunk_rows
                    ));
                }
            }
            2 => {
                // Filtered HashJoin build side -> Sort
                let jkind = *g.pick(&[
                    JoinKind::Inner,
                    JoinKind::Left,
                    JoinKind::Right,
                    JoinKind::Full,
                ]);
                let plan = PlanSpec {
                    param_types: vec![DataType::Int64],
                    root: PlanNode::Sort {
                        input: Box::new(PlanNode::HashJoin {
                            left: Box::new(PlanNode::Scan {
                                collection: CollectionId(1),
                                projection: vec![FieldId(0), FieldId(1)],
                                reverse: false,
                                include_meta: false,
                            }),
                            right: Box::new(filter_col(
                                PlanNode::Scan {
                                    collection: CollectionId(1),
                                    projection: vec![FieldId(0), FieldId(1)],
                                    reverse: false,
                                    include_meta: false,
                                },
                                1,
                                0,
                            )),
                            left_keys: vec![Expr::Column(0)],
                            right_keys: vec![Expr::Column(0)],
                            on_filter: None,
                            kind: jkind,
                        }),
                        keys: asc_keys(&[0, 1, 2, 3]),
                        prefix_sorted_len: 0,
                    },
                };
                let params = [ParamValue::Int64(selectivity)];
                let exp = ReferenceEvaluator::new(&*dialect, &host)
                    .eval(&plan, &params, None)
                    .map_err(|e| e.to_string())?;
                let (got, stats) = run_driver_with_knobs(
                    &plan,
                    &params,
                    &host,
                    &cat,
                    &dialect,
                    knobs,
                    soft_budget,
                    page_size,
                    row_budget,
                )?;
                if got != exp {
                    return Err(format!(
                        "FilteredBuild HashJoin({jkind:?}) mismatch (cap={chunk_cap}, thr={compact_threshold}, sel={selectivity})"
                    ));
                }
                if stats.max_blocking_chunk_rows > eff_cap {
                    return Err(format!(
                        "FilteredBuild blocking chunk {} > effective cap {eff_cap}",
                        stats.max_blocking_chunk_rows
                    ));
                }
            }
            3 | 4 => {
                // Right or Full outer join with sparse probe side (so many build rows are
                // unmatched and drained by `finish_joins`) -> sparse Filter -> Sort (including
                // expression key) or Count.
                let jkind = if g.bool() {
                    JoinKind::Right
                } else {
                    JoinKind::Full
                };
                let probe_cut = g.int(0i64..=20);
                let join = PlanNode::HashJoin {
                    left: Box::new(filter_col(
                        PlanNode::Scan {
                            collection: CollectionId(1),
                            projection: vec![FieldId(0), FieldId(1)],
                            reverse: false,
                            include_meta: false,
                        },
                        1,
                        0,
                    )),
                    right: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1)],
                        reverse: false,
                        include_meta: false,
                    }),
                    left_keys: vec![Expr::Column(0)],
                    right_keys: vec![Expr::Column(0)],
                    on_filter: None,
                    kind: jkind,
                };
                // Filter on build column 3 (right age) so join-end rows enter the sparse pack.
                let filtered = filter_col(join, 3, 1);
                let use_count = op_kind == 4;
                let root = if use_count {
                    PlanNode::Aggregate {
                        input: Box::new(filtered),
                        group_by: vec![],
                        aggs: vec![AggSpec {
                            kind: AggregateKind::Count,
                            expr: None,
                            filter: None,
                        }],
                        keep_group_members: false,
                    }
                } else {
                    let mut keys = vec![SortKeySpec {
                        expr: Expr::Binary {
                            op: BinaryOp::Add,
                            left: Box::new(Expr::Column(3)),
                            right: Box::new(Expr::Param(1)),
                        },
                        dir: SortDir::Asc,
                        nulls: NullOrder::NullsFirst,
                    }];
                    keys.extend(asc_keys(&[2, 0, 1]));
                    PlanNode::Sort {
                        input: Box::new(filtered),
                        keys,
                        prefix_sorted_len: 0,
                    }
                };
                let plan = PlanSpec {
                    param_types: vec![DataType::Int64, DataType::Int64],
                    root,
                };
                let params = [ParamValue::Int64(probe_cut), ParamValue::Int64(selectivity)];
                let exp = ReferenceEvaluator::new(&*dialect, &host)
                    .eval(&plan, &params, None)
                    .map_err(|e| e.to_string())?;
                let (got, stats) = run_driver_with_knobs(
                    &plan,
                    &params,
                    &host,
                    &cat,
                    &dialect,
                    knobs,
                    soft_budget,
                    page_size,
                    row_budget,
                )?;
                if got != exp {
                    return Err(format!(
                        "JoinEnd({jkind:?}, count={use_count}) mismatch (cap={chunk_cap}, thr={compact_threshold}, probe_cut={probe_cut}, sel={selectivity})"
                    ));
                }
                if stats.max_blocking_chunk_rows > eff_cap {
                    return Err(format!(
                        "JoinEnd blocking chunk {} > effective cap {eff_cap}",
                        stats.max_blocking_chunk_rows
                    ));
                }
            }
            _ => {
                // Chained Right/Full -> Right joins in one pipeline -> sparse Filter -> Sort.
                let first_kind = if g.bool() {
                    JoinKind::Right
                } else {
                    JoinKind::Full
                };
                let probe_cut = g.int(0i64..=15);
                let j1 = PlanNode::HashJoin {
                    left: Box::new(filter_col(
                        PlanNode::Scan {
                            collection: CollectionId(1),
                            projection: vec![FieldId(0), FieldId(1)],
                            reverse: false,
                            include_meta: false,
                        },
                        1,
                        0,
                    )),
                    right: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1)],
                        reverse: false,
                        include_meta: false,
                    }),
                    left_keys: vec![Expr::Column(0)],
                    right_keys: vec![Expr::Column(0)],
                    on_filter: None,
                    kind: first_kind,
                };
                let j2 = PlanNode::HashJoin {
                    left: Box::new(j1),
                    right: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1)],
                        reverse: false,
                        include_meta: false,
                    }),
                    left_keys: vec![Expr::Column(2)],
                    right_keys: vec![Expr::Column(0)],
                    on_filter: None,
                    kind: JoinKind::Right,
                };
                let plan = PlanSpec {
                    param_types: vec![DataType::Int64, DataType::Int64],
                    root: PlanNode::Sort {
                        input: Box::new(filter_col(j2, 5, 1)),
                        keys: asc_keys(&[4, 5, 2, 3, 0, 1]),
                        prefix_sorted_len: 0,
                    },
                };
                let params = [ParamValue::Int64(probe_cut), ParamValue::Int64(selectivity)];
                let exp = ReferenceEvaluator::new(&*dialect, &host)
                    .eval(&plan, &params, None)
                    .map_err(|e| e.to_string())?;
                let (got, stats) = run_driver_with_knobs(
                    &plan,
                    &params,
                    &host,
                    &cat,
                    &dialect,
                    knobs,
                    soft_budget,
                    page_size,
                    row_budget,
                )?;
                if got != exp {
                    return Err(format!(
                        "ChainedJoin({first_kind:?}->Right) mismatch (cap={chunk_cap}, thr={compact_threshold}, probe_cut={probe_cut}, sel={selectivity})"
                    ));
                }
                if stats.max_blocking_chunk_rows > eff_cap {
                    return Err(format!(
                        "ChainedJoin blocking chunk {} > effective cap {eff_cap}",
                        stats.max_blocking_chunk_rows
                    ));
                }
            }
        }
        Ok(())
    })
    .assert_passed();
}
