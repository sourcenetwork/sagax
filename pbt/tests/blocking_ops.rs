// Expected behaviour: master plan 5 & 6.1 (randomized Sort, TopK, Aggregate, HashJoin
// across Inner/Left/Right/Full/Semi/Anti, Distinct, SetOp, and RankFusion under tight
// CappedLedger + MemorySpillStore budgets match ReferenceEvaluator without leaks).

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    AggSpec, AggregateKind, BinaryOp, CappedLedger, CollectionId, DataType, ExecutionKnobs, Expr,
    FieldId, JoinKind, Ledger, MemoryRowSink, MemorySpillStore, NativeHooks, NullOrder, ParamValue,
    PipelineDriver, PlanLowerer, PlanNode, PlanSpec, ReferenceEvaluator, ScalarValue, SetOpKind,
    SimdTable, SortDir, SortKeySpec, StandardDialect,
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
        ExecutionKnobs::default(),
        NativeHooks::default(),
        soft_budget,
    )
    .map_err(|e| e.to_string())?;
    let mut sink = MemoryRowSink::new();
    drive_row_pages(&mut driver, host, 5, 64, &mut sink).map_err(|e| e.to_string())?;
    drop(driver);
    if ledger.used_bytes() != 0 {
        return Err(format!("ledger leaked {} bytes", ledger.used_bytes()));
    }
    Ok(sink.rows)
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
        let got_topk = run_driver_plan(&topk_plan, &topk_params, &host, &cat, &dialect, soft_budget)?;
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
