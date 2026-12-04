mod common;

use std::sync::Arc;

use sagax::{
    AggSpec, AggregateKind, BinaryOp, CacheConfig, CappedLedger, CollectionId, DataType, Engine,
    Expr, FieldId, JoinKind, MemoryRowSink, MemorySpillStore, NullOrder, ParamValue, PlanNode,
    PlanSpec, ScalarValue, SetOpKind, SortDir, SortKeySpec, SourceId, Step, TimeUnit,
};

#[test]
fn external_sort_and_aggregate_spill_under_tight_ledger() {
    let fx = common::TestFixture::build(40);
    let ledger = Arc::new(CappedLedger::new(16 * 1024 * 1024));
    let spill = Arc::new(MemorySpillStore::new());
    let eng = Engine::builder()
        .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::clone(&fx.layouts))
        .ledger(Arc::clone(&ledger) as Arc<dyn sagax::Ledger>)
        .spill_store(Arc::clone(&spill) as Arc<dyn sagax::SpillStore>)
        .cache(
            CacheConfig::memory()
                .max_memory(2 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .soft_spill_budget(4096) // Force k-way sort & 16-partition agg spills!
        .build()
        .unwrap();

    // Sort 40 rows DESC + NullsLast -> verifies streaming merge + spill.
    let sort_spec = PlanSpec {
        param_types: vec![],
        root: PlanNode::Sort {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1), FieldId(2), FieldId(5)],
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
            prefix_sorted_len: 0,
        },
    };
    let ref_host = fx.host();
    let expected_sort = sagax::ReferenceEvaluator::new(&*fx.dialect, &ref_host)
        .eval(&sort_spec, &[], None)
        .unwrap();
    let mut ws = eng.workspace();
    let sort_bytes = common::encode_spec(&sort_spec);
    let got_sort = common::drive_engine(&eng, &mut ws, &sort_bytes, &[], &fx, 10);
    assert_eq!(got_sort, expected_sort);

    // Aggregate Count + CountDistinct + Sum + Avg + Min + Max with tight soft_spill_budget.
    let agg_spec = PlanSpec {
        param_types: vec![],
        root: PlanNode::Sort {
            input: Box::new(PlanNode::Aggregate {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(1), FieldId(2), FieldId(5)],
                    reverse: false,
                    include_meta: false,
                }),
                group_by: vec![Expr::Column(2)],
                aggs: vec![
                    AggSpec {
                        kind: AggregateKind::Count,
                        expr: None,
                        filter: None,
                    },
                    AggSpec {
                        kind: AggregateKind::CountDistinct,
                        expr: Some(Expr::Column(1)),
                        filter: None,
                    },
                    AggSpec {
                        kind: AggregateKind::Sum,
                        expr: Some(Expr::Column(0)),
                        filter: None,
                    },
                    AggSpec {
                        kind: AggregateKind::Avg,
                        expr: Some(Expr::Column(0)),
                        filter: None,
                    },
                    AggSpec {
                        kind: AggregateKind::Min,
                        expr: Some(Expr::Column(0)),
                        filter: None,
                    },
                    AggSpec {
                        kind: AggregateKind::Max,
                        expr: Some(Expr::Column(0)),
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
    let expected_agg = sagax::ReferenceEvaluator::new(&*fx.dialect, &fx.host())
        .eval(&agg_spec, &[], None)
        .unwrap();
    let agg_bytes = common::encode_spec(&agg_spec);
    let got_agg = common::drive_engine(&eng, &mut ws, &agg_bytes, &[], &fx, 10);
    assert_eq!(got_agg, expected_agg);

    // Budget-yielding incremental finalize test.
    let prep = eng.prepare(&mut ws, &sort_bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
    let mut sink = MemoryRowSink::default();
    let mut inp = None;
    let mut yields = 0usize;
    loop {
        match run.resume(inp.take(), 3, &mut sink).unwrap() {
            Step::NeedPage(req) => {
                let s = (req.cursor as usize) * 20;
                if s >= fx.users_rows.len() {
                    inp = Some(sagax::ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                } else {
                    let e = (s + 20).min(fx.users_rows.len());
                    let rows = fx.users_rows[s..e]
                        .iter()
                        .map(|r| vec![r[0].clone(), r[1].clone(), r[4].clone()])
                        .collect();
                    inp = Some(sagax::ResumeInput::DecodedRows {
                        rows,
                        eof: e == fx.users_rows.len(),
                    });
                }
            }
            Step::Yield => yields += 1,
            Step::Done => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    assert!(yields > 0);
    assert_eq!(sink.rows, expected_sort);
}

#[test]
fn hash_joins_nest_join_distinct_set_ops_rank_fusion_and_time_bucket() {
    let fx = common::TestFixture::build(12);

    // All JoinKinds: Inner, Left, Right, Full, Semi, Anti
    for kind in [
        JoinKind::Inner,
        JoinKind::Left,
        JoinKind::Right,
        JoinKind::Full,
        JoinKind::Semi,
        JoinKind::Anti,
    ] {
        let jspec = PlanSpec {
            param_types: vec![],
            root: PlanNode::HashJoin {
                left: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(1), FieldId(5)],
                    reverse: false,
                    include_meta: false,
                }),
                right: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(2),
                        projection: vec![FieldId(10), FieldId(11)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: vec![Expr::Binary {
                        op: BinaryOp::Lt,
                        left: Box::new(Expr::Column(1)),
                        right: Box::new(Expr::Param(0)),
                    }],
                }),
                left_keys: vec![Expr::Column(0)],
                right_keys: vec![Expr::Column(1)],
                on_filter: None,
                kind,
            },
        };
        let mut pspec = jspec;
        pspec.param_types = vec![DataType::Int64];
        common::assert_three_way_parity(&fx, &pspec, &[ParamValue::Int64(9)]);
    }

    // NestJoin with child sort + limit + offset
    let nest_spec = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::NestJoin {
            parent: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1), FieldId(5)],
                reverse: false,
                include_meta: false,
            }),
            child: Box::new(PlanNode::Scan {
                collection: CollectionId(2),
                projection: vec![FieldId(11), FieldId(12)],
                reverse: false,
                include_meta: false,
            }),
            parent_key: Expr::Column(0),
            child_key: Expr::Column(0),
            child_sort: vec![SortKeySpec {
                expr: Expr::Column(1),
                dir: SortDir::Desc,
                nulls: NullOrder::NullsLast,
            }],
            child_limit_param: Some(0),
            child_offset_param: Some(1),
        },
    };
    common::assert_three_way_parity(
        &fx,
        &nest_spec,
        &[ParamValue::Int64(1), ParamValue::Int64(0)],
    );

    // Distinct + SetOp (Union, UnionAll, Intersect, Except)
    let left_scan = PlanNode::Project {
        input: Box::new(PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(5)],
            reverse: false,
            include_meta: false,
        }),
        exprs: vec![Expr::Column(0)],
    };
    let right_scan = PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1), FieldId(5)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Lt,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        }),
        exprs: vec![Expr::Column(1)],
    };
    for skind in [
        SetOpKind::Union,
        SetOpKind::UnionAll,
        SetOpKind::Intersect,
        SetOpKind::Except,
    ] {
        let sspec = PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::SetOp {
                left: Box::new(left_scan.clone()),
                right: Box::new(right_scan.clone()),
                kind: skind,
            },
        };
        common::assert_three_way_parity(&fx, &sspec, &[ParamValue::Int64(6)]);
    }

    // RankFusion with deterministic score DESC, id ASC tiebreak + TimeBucket
    let rf_spec = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::RankFusion {
            left: Box::new(PlanNode::HostSource {
                source_id: SourceId(1),
                schema: vec![DataType::Int64, DataType::Float64],
                has_score: true,
            }),
            right: Box::new(PlanNode::HostSource {
                source_id: SourceId(2),
                schema: vec![DataType::Int64, DataType::Float64],
                has_score: true,
            }),
            id_col: 0,
            score_col: 1,
            k_param: 0,
        },
    };
    let mut host = fx.host();
    host.host_sources.insert(
        SourceId(1),
        vec![
            vec![ScalarValue::Int64(2), ScalarValue::Float64(0.9)],
            vec![ScalarValue::Int64(1), ScalarValue::Float64(0.8)],
        ],
    );
    host.host_sources.insert(
        SourceId(2),
        vec![
            vec![ScalarValue::Int64(1), ScalarValue::Float64(0.9)],
            vec![ScalarValue::Int64(2), ScalarValue::Float64(0.8)],
        ],
    );
    let ref_rf = sagax::ReferenceEvaluator::new(&*fx.dialect, &host)
        .eval(&rf_spec, &[ParamValue::Int64(60)], None)
        .unwrap();
    assert_eq!(ref_rf.len(), 2);
    // Equal fused score -> sorted by id ASC (`1` before `2`)!
    assert_eq!(ref_rf[0][0], ScalarValue::Int64(1));

    // TimeBucket
    let tb_spec = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::HostSource {
                source_id: SourceId(3),
                schema: vec![DataType::Timestamp],
                has_score: false,
            }),
            exprs: vec![Expr::TimeBucket {
                expr: Box::new(Expr::Column(0)),
                unit: TimeUnit::Minute,
                width_param: 0,
            }],
        },
    };
    host.host_sources.insert(
        SourceId(3),
        vec![
            vec![ScalarValue::Timestamp(95_000_000_000)],
            vec![ScalarValue::Timestamp(130_000_000_000)],
        ],
    );
    let tb_rows = sagax::ReferenceEvaluator::new(&*fx.dialect, &host)
        .eval(&tb_spec, &[ParamValue::Int64(1)], None)
        .unwrap();
    assert_eq!(
        tb_rows,
        vec![
            vec![ScalarValue::Timestamp(60_000_000_000)],
            vec![ScalarValue::Timestamp(120_000_000_000)]
        ]
    );
}

#[test]
fn prefixed_sort_preserves_order_past_24b_shared_prefix_and_boundary() {
    let mut h = common::FixtureHost::default();
    let long_a = "shared_24_byte_prefix_AAAA_1".to_owned();
    let long_b = "shared_24_byte_prefix_AAAA_4".to_owned();
    let exact24 = "shared_24_byte_prefix_AA".to_owned();
    let exact25 = "shared_24_byte_prefix_AAZ".to_owned();
    assert_eq!(exact24.len(), 24);
    assert_eq!(exact25.len(), 25);

    let rows = vec![
        vec![
            ScalarValue::String(long_b.clone()),
            ScalarValue::Bool(false),
        ],
        vec![ScalarValue::String(long_a.clone()), ScalarValue::Bool(true)],
        vec![
            ScalarValue::String(exact25.clone()),
            ScalarValue::Bool(false),
        ],
        vec![
            ScalarValue::String(exact24.clone()),
            ScalarValue::Bool(true),
        ],
    ];
    let mut cat = sagax::MemoryCatalog::new(1);
    cat.insert_collection(sagax::CollectionSchema {
        id: CollectionId(1),
        name: "Pref".to_owned(),
        fields: vec![
            sagax::FieldSchema {
                id: FieldId(1),
                name: "k".to_owned(),
                data_type: DataType::String,
                nullable: false,
            },
            sagax::FieldSchema {
                id: FieldId(2),
                name: "b".to_owned(),
                data_type: DataType::Bool,
                nullable: false,
            },
        ],
    });
    h.col_schemas
        .insert(CollectionId(1), vec![FieldId(1), FieldId(2)]);
    h.collections.insert(CollectionId(1), rows.clone());

    let dialect = Arc::new(sagax::StandardDialect::new());
    let eng = Engine::builder()
        .catalog(Arc::new(cat))
        .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
        .cache(
            CacheConfig::memory()
                .max_memory(1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();

    for dir in [SortDir::Asc, SortDir::Desc] {
        let spec = PlanSpec {
            param_types: vec![],
            root: PlanNode::Sort {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(1), FieldId(2)],
                    reverse: false,
                    include_meta: false,
                }),
                keys: vec![
                    SortKeySpec {
                        expr: Expr::Column(0),
                        dir,
                        nulls: NullOrder::NullsFirst,
                    },
                    SortKeySpec {
                        expr: Expr::Column(1),
                        dir: SortDir::Asc,
                        nulls: NullOrder::NullsFirst,
                    },
                ],
                prefix_sorted_len: 0,
            },
        };
        let exp = sagax::ReferenceEvaluator::new(&*dialect, &h)
            .eval(&spec, &[], None)
            .unwrap();
        let bytes = common::encode_spec(&spec);
        let mut ws = eng.workspace();
        let prep = eng.prepare(&mut ws, &bytes).unwrap();
        let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
        let mut sink = MemoryRowSink::default();
        let mut sent = false;
        loop {
            let inp = if !sent {
                sent = true;
                Some(sagax::ResumeInput::DecodedRows {
                    rows: rows.clone(),
                    eof: true,
                })
            } else {
                Some(sagax::ResumeInput::DecodedRows {
                    rows: Vec::new(),
                    eof: true,
                })
            };
            match run.resume(inp, 64, &mut sink).unwrap() {
                Step::NeedPage(_) | Step::Yield => {}
                Step::Done => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(sink.rows, exp, "prefixed sort mismatch dir={dir:?}");
    }
}
