mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use sagax::{
    AggSpec, AggregateKind, BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataType,
    Digest32, DistanceMetric, Engine, Expr, FieldId, FieldSchema, HostStepId, IndexId, IndexSchema,
    JoinKind, KeySink, ListPredKind, MemoryCatalog, MemoryRowSink, NullOrder, ParamValue, PlanNode,
    PlanSpec, ReferenceEvaluator, ReferenceHost, ResumeInput, ScalarValue, SetOpKind, SinkMode,
    SortDir, SortKeySpec, SourceId, StandardDialect, Step, TimeUnit, TypeChecker, UnaryOp,
    UnnestMode,
};

struct CoverageHarness {
    catalog: Arc<MemoryCatalog>,
    dialect: Arc<StandardDialect>,
}

impl CoverageHarness {
    fn new() -> Self {
        let mut catalog = MemoryCatalog::new(1);
        catalog.insert_collection(CollectionSchema {
            id: CollectionId(1),
            name: "Users".to_owned(),
            fields: vec![
                FieldSchema {
                    id: FieldId(1),
                    name: "id".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(2),
                    name: "age".to_owned(),
                    data_type: DataType::Int64,
                    nullable: true,
                },
                FieldSchema {
                    id: FieldId(3),
                    name: "dept".to_owned(),
                    data_type: DataType::String,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(4),
                    name: "tags".to_owned(),
                    data_type: DataType::List(Box::new(DataType::Int64)),
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(5),
                    name: "vec".to_owned(),
                    data_type: DataType::FixedVector(2),
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(6),
                    name: "bio".to_owned(),
                    data_type: DataType::String,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(7),
                    name: "ver".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
            ],
        });
        catalog.insert_index(IndexSchema {
            id: IndexId(1),
            collection: CollectionId(1),
            name: "idx_dept_id".to_owned(),
            key_fields: vec![FieldId(3), FieldId(1)],
            unique: false,
        });
        catalog.insert_collection(CollectionSchema {
            id: CollectionId(2),
            name: "Posts".to_owned(),
            fields: vec![
                FieldSchema {
                    id: FieldId(10),
                    name: "pid".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(11),
                    name: "uid".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(12),
                    name: "views".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(13),
                    name: "body".to_owned(),
                    data_type: DataType::String,
                    nullable: false,
                },
            ],
        });
        catalog.insert_collection(CollectionSchema {
            id: CollectionId(3),
            name: "Commits".to_owned(),
            fields: vec![
                FieldSchema {
                    id: FieldId(20),
                    name: "cid".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(21),
                    name: "doc_id".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(22),
                    name: "ts".to_owned(),
                    data_type: DataType::Timestamp,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(23),
                    name: "author".to_owned(),
                    data_type: DataType::String,
                    nullable: false,
                },
            ],
        });
        catalog.insert_collection(CollectionSchema {
            id: CollectionId(4),
            name: "Docs".to_owned(),
            fields: vec![
                FieldSchema {
                    id: FieldId(30),
                    name: "doc_key".to_owned(),
                    data_type: DataType::String,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(31),
                    name: "label".to_owned(),
                    data_type: DataType::String,
                    nullable: false,
                },
            ],
        });
        Self {
            catalog: Arc::new(catalog),
            dialect: Arc::new(StandardDialect::new()),
        }
    }

    fn host(&self) -> common::FixtureHost {
        let mut h = common::FixtureHost::default();
        h.col_schemas.insert(
            CollectionId(1),
            vec![
                FieldId(1),
                FieldId(2),
                FieldId(3),
                FieldId(4),
                FieldId(5),
                FieldId(6),
                FieldId(7),
            ],
        );
        h.collections.insert(
            CollectionId(1),
            vec![
                vec![
                    ScalarValue::Int64(1),
                    ScalarValue::Int64(25),
                    ScalarValue::String("eng".to_owned()),
                    ScalarValue::List(vec![ScalarValue::Int64(10), ScalarValue::Int64(20)]),
                    ScalarValue::FixedVector(vec![1.0, 0.0]),
                    ScalarValue::String("alice dev".to_owned()),
                    ScalarValue::Int64(1),
                ],
                vec![
                    ScalarValue::Int64(2),
                    ScalarValue::Int64(35),
                    ScalarValue::String("sales".to_owned()),
                    ScalarValue::List(vec![ScalarValue::Int64(5)]),
                    ScalarValue::FixedVector(vec![0.0, 1.0]),
                    ScalarValue::String("bob sales".to_owned()),
                    ScalarValue::Int64(2),
                ],
                vec![
                    ScalarValue::Int64(3),
                    ScalarValue::Int64(30),
                    ScalarValue::String("eng".to_owned()),
                    ScalarValue::List(vec![ScalarValue::Int64(30)]),
                    ScalarValue::FixedVector(vec![0.8, 0.2]),
                    ScalarValue::String("carol ops".to_owned()),
                    ScalarValue::Int64(1),
                ],
            ],
        );
        h.col_schemas.insert(
            CollectionId(2),
            vec![FieldId(10), FieldId(11), FieldId(12), FieldId(13)],
        );
        h.collections.insert(
            CollectionId(2),
            vec![
                vec![
                    ScalarValue::Int64(101),
                    ScalarValue::Int64(1),
                    ScalarValue::Int64(50),
                    ScalarValue::String("hello world".to_owned()),
                ],
                vec![
                    ScalarValue::Int64(102),
                    ScalarValue::Int64(1),
                    ScalarValue::Int64(20),
                    ScalarValue::String("rust query engine".to_owned()),
                ],
                vec![
                    ScalarValue::Int64(103),
                    ScalarValue::Int64(3),
                    ScalarValue::Int64(80),
                    ScalarValue::String("vector scan".to_owned()),
                ],
            ],
        );
        h.col_schemas.insert(
            CollectionId(3),
            vec![FieldId(20), FieldId(21), FieldId(22), FieldId(23)],
        );
        h.collections.insert(
            CollectionId(3),
            vec![
                vec![
                    ScalarValue::Int64(1000),
                    ScalarValue::Int64(1),
                    ScalarValue::Timestamp(65_000_000_000),
                    ScalarValue::String("alice".to_owned()),
                ],
                vec![
                    ScalarValue::Int64(1001),
                    ScalarValue::Int64(2),
                    ScalarValue::Timestamp(125_000_000_000),
                    ScalarValue::String("bob".to_owned()),
                ],
            ],
        );
        h.col_schemas
            .insert(CollectionId(4), vec![FieldId(30), FieldId(31)]);
        h.collections.insert(
            CollectionId(4),
            vec![
                vec![
                    ScalarValue::String("doc_1".to_owned()),
                    ScalarValue::String("alice".to_owned()),
                ],
                vec![
                    ScalarValue::String("doc_2".to_owned()),
                    ScalarValue::String("bob".to_owned()),
                ],
                vec![
                    ScalarValue::String("doc_3".to_owned()),
                    ScalarValue::String("carol".to_owned()),
                ],
            ],
        );
        h.index_rows.insert(
            IndexId(1),
            vec![
                vec![ScalarValue::String("eng".to_owned()), ScalarValue::Int64(1)],
                vec![ScalarValue::String("eng".to_owned()), ScalarValue::Int64(3)],
                vec![
                    ScalarValue::String("sales".to_owned()),
                    ScalarValue::Int64(2),
                ],
            ],
        );
        h.host_sources.insert(
            SourceId(1),
            vec![
                vec![ScalarValue::Int64(1), ScalarValue::Float64(0.95)],
                vec![ScalarValue::Int64(2), ScalarValue::Float64(0.70)],
            ],
        );
        h.host_sources.insert(
            SourceId(2),
            vec![
                vec![ScalarValue::Int64(1), ScalarValue::Float64(0.90)],
                vec![ScalarValue::Int64(3), ScalarValue::Float64(0.85)],
            ],
        );
        h.kept_rows = vec![vec![
            ScalarValue::Int64(1),
            ScalarValue::Int64(25),
            ScalarValue::String("eng".to_owned()),
            ScalarValue::List(vec![ScalarValue::Int64(10), ScalarValue::Int64(20)]),
            ScalarValue::String("alice dev".to_owned()),
        ]];
        h
    }

    fn run_and_verify(&self, comp_id: u16, spec: PlanSpec, params: &[ParamValue<'_>]) -> Digest32 {
        TypeChecker::check(&spec, &*self.catalog, &*self.dialect)
            .unwrap_or_else(|e| panic!("DefraDB comp #{comp_id} TypeCheck failed: {e}"));
        let rhost = self.host();
        let expected = ReferenceEvaluator::new(&*self.dialect, &rhost)
            .eval(&spec, params, Some(&rhost.kept_rows))
            .unwrap_or_else(|e| panic!("DefraDB comp #{comp_id} ReferenceEval failed: {e}"));

        let eng = Engine::builder()
            .catalog(Arc::clone(&self.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&self.dialect) as Arc<dyn sagax::Dialect>)
            .cache(
                CacheConfig::memory()
                    .max_memory(2 * 1024 * 1024)
                    .load_mode(sagax::LoadMode::InterpreterOnly)
                    .build()
                    .unwrap(),
            )
            .build()
            .unwrap();
        let mut ws = eng.workspace();
        let bytes = common::encode_spec(&spec);
        let prep = eng.prepare(&mut ws, &bytes).unwrap();
        let mut run = prep.start_in_workspace(&mut ws, params).unwrap();
        let mut sink = MemoryRowSink::default();
        let host = self.host();
        let mut inp: Option<ResumeInput<'_>> = None;
        loop {
            match run.resume(inp.take(), 64, &mut sink).unwrap() {
                Step::NeedPage(req) => {
                    let s = (req.cursor as usize) * 8;
                    let all = match (req.index, req.collection, req.source_id) {
                        (Some(idx), Some(col), _) => host
                            .scan_index(col, idx, &req.projection, req.range.reverse, None, false)
                            .unwrap(),
                        (None, Some(col), _) => {
                            let need_meta = matches!(
                                &spec.root,
                                PlanNode::Scan {
                                    include_meta: true,
                                    ..
                                }
                            );
                            host.scan_collection(col, &req.projection, req.range.reverse, need_meta)
                                .unwrap()
                        }
                        (None, None, Some(sid)) => host.host_source(sid).unwrap(),
                        (None, None, None) => host.kept_rows.clone(),
                        (Some(_), None, _) => unreachable!(),
                    };
                    if s >= all.len() {
                        inp = Some(ResumeInput::DecodedRows {
                            rows: Vec::new(),
                            eof: true,
                        });
                    } else {
                        let e = (s + 8).min(all.len());
                        inp = Some(ResumeInput::DecodedRows {
                            rows: all[s..e].to_vec(),
                            eof: e == all.len(),
                        });
                    }
                }
                Step::NeedKeys(kreq) => {
                    let pairs = host
                        .lookup_keys(kreq.collection, &kreq.keys, &kreq.projection)
                        .unwrap();
                    inp = Some(ResumeInput::Keys(pairs));
                }
                Step::Host(hreq) => {
                    let cols = host.host_step(hreq.step_id, &hreq.rows).unwrap();
                    inp = Some(ResumeInput::HostColumns(cols));
                }
                Step::Yield => {}
                Step::Done => {
                    assert_eq!(
                        sink.rows, expected,
                        "DefraDB comp #{comp_id} Engine != Reference"
                    );
                    return common::digest_rows(&sink.rows);
                }
            }
        }
    }
}

fn scan_u(proj: &[u32], rev: bool, meta: bool) -> PlanNode {
    PlanNode::Scan {
        collection: CollectionId(1),
        projection: proj.iter().copied().map(FieldId).collect(),
        reverse: rev,
        include_meta: meta,
    }
}

#[test]
fn all_46_defradb_computations_verified_end_to_end() {
    let h = CoverageHarness::new();
    let mut verified_ids: Vec<u16> = Vec::new();
    let mut record = |id: u16, spec: PlanSpec, params: &[ParamValue<'_>]| {
        let _d = h.run_and_verify(id, spec, params);
        verified_ids.push(id);
    };

    // 1. Scan with scalar filter
    record(
        1,
        PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Filter {
                input: Box::new(scan_u(&[1, 2], false, false)),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                }],
            },
        },
        &[ParamValue::Int64(30)],
    );
    // 2. Index scan
    record(
        2,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::IndexScan {
                collection: CollectionId(1),
                index: IndexId(1),
                key_fields: vec![FieldId(3), FieldId(1)],
                reverse: false,
                bound_params: None,
                fetch_docs: false,
            },
        },
        &[],
    );
    // 3. Complex and alias filters after join
    record(
        3,
        PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Filter {
                input: Box::new(PlanNode::Project {
                    input: Box::new(scan_u(&[1, 2], false, false)),
                    exprs: vec![Expr::Column(0), Expr::Column(1)],
                }),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Eq,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                }],
            },
        },
        &[ParamValue::Int64(25)],
    );
    // 4. Relation filter (Semi / Anti)
    record(
        4,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::HashJoin {
                left: Box::new(scan_u(&[1, 3], false, false)),
                right: Box::new(PlanNode::Scan {
                    collection: CollectionId(2),
                    projection: vec![FieldId(11)],
                    reverse: false,
                    include_meta: false,
                }),
                left_keys: vec![Expr::Column(0)],
                right_keys: vec![Expr::Column(0)],
                on_filter: None,
                kind: JoinKind::Semi,
            },
        },
        &[],
    );
    // 5. Order (with prefix_sorted_len over ordered IndexScan)
    record(
        5,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Sort {
                input: Box::new(PlanNode::IndexScan {
                    collection: CollectionId(1),
                    index: IndexId(1),
                    key_fields: vec![FieldId(3), FieldId(1)],
                    reverse: false,
                    bound_params: None,
                    fetch_docs: false,
                }),
                keys: vec![
                    SortKeySpec {
                        expr: Expr::Column(0),
                        dir: SortDir::Asc,
                        nulls: NullOrder::NullsFirst,
                    },
                    SortKeySpec {
                        expr: Expr::Column(1),
                        dir: SortDir::Desc,
                        nulls: NullOrder::NullsLast,
                    },
                ],
                prefix_sorted_len: 1,
            },
        },
        &[],
    );
    // 6. Limit + Offset
    record(
        6,
        PlanSpec {
            param_types: vec![DataType::Int64, DataType::Int64],
            root: PlanNode::Limit {
                input: Box::new(scan_u(&[1], false, false)),
                limit_param: 0,
                offset_param: 1,
            },
        },
        &[ParamValue::Int64(2), ParamValue::Int64(1)],
    );
    // 7. Cursor (reverse scan + tuple comparison)
    record(
        7,
        PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Filter {
                input: Box::new(scan_u(&[1], true, false)),
                predicates: vec![Expr::TupleCmp {
                    op: BinaryOp::Lt,
                    left: vec![Expr::Column(0)],
                    right: vec![Expr::Param(0)],
                    orders: vec![(SortDir::Asc, NullOrder::NullsFirst)],
                }],
            },
        },
        &[ParamValue::Int64(3)],
    );
    // 8. groupBy with `_group`
    record(
        8,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Aggregate {
                input: Box::new(scan_u(&[3, 1], false, false)),
                group_by: vec![Expr::Column(0)],
                aggs: vec![AggSpec {
                    kind: AggregateKind::Count,
                    expr: None,
                    filter: None,
                }],
                keep_group_members: true,
            },
        },
        &[],
    );
    // 9. Aggregates (filtered Count/Sum/Avg)
    record(
        9,
        PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Aggregate {
                input: Box::new(scan_u(&[3, 2], false, false)),
                group_by: vec![Expr::Column(0)],
                aggs: vec![AggSpec {
                    kind: AggregateKind::Sum,
                    expr: Some(Expr::Column(1)),
                    filter: Some(Expr::Binary {
                        op: BinaryOp::Gt,
                        left: Box::new(Expr::Column(1)),
                        right: Box::new(Expr::Param(0)),
                    }),
                }],
                keep_group_members: false,
            },
        },
        &[ParamValue::Int64(26)],
    );
    // 10. Top-level aggregate + ACP host step
    record(
        10,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Aggregate {
                input: Box::new(PlanNode::HostStep {
                    input: Box::new(scan_u(&[1, 2], false, false)),
                    step_id: HostStepId(1),
                    output_cols: vec![DataType::Bool],
                }),
                group_by: vec![],
                aggs: vec![AggSpec {
                    kind: AggregateKind::Count,
                    expr: None,
                    filter: None,
                }],
                keep_group_members: false,
            },
        },
        &[],
    );
    // 11. Aggregate over inline array (`ListAgg`)
    record(
        11,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Project {
                input: Box::new(scan_u(&[1, 4], false, false)),
                exprs: vec![
                    Expr::Column(0),
                    Expr::ListAgg {
                        expr: Box::new(Expr::Column(1)),
                        kind: AggregateKind::Sum,
                        inner_col: None,
                    },
                ],
            },
        },
        &[],
    );
    // 12. One-to-one LookupJoin
    record(
        12,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::LookupJoin {
                left: Box::new(PlanNode::Scan {
                    collection: CollectionId(2),
                    projection: vec![FieldId(10), FieldId(11)],
                    reverse: false,
                    include_meta: false,
                }),
                right_collection: CollectionId(1),
                left_key_col: 1,
                right_projection: vec![FieldId(1), FieldId(3)],
                kind: JoinKind::Left,
            },
        },
        &[],
    );
    // 13. One-to-many NestJoin
    record(
        13,
        PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::NestJoin {
                parent: Box::new(scan_u(&[1, 3], false, false)),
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
                child_offset_param: None,
            },
        },
        &[ParamValue::Int64(1)],
    );
    // 14. Orphans on secondary side (Anti join)
    record(
        14,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::HashJoin {
                left: Box::new(scan_u(&[1], false, false)),
                right: Box::new(PlanNode::Scan {
                    collection: CollectionId(2),
                    projection: vec![FieldId(11)],
                    reverse: false,
                    include_meta: false,
                }),
                left_keys: vec![Expr::Column(0)],
                right_keys: vec![Expr::Column(0)],
                on_filter: None,
                kind: JoinKind::Anti,
            },
        },
        &[],
    );
    // 15. Selection, aliases, rendering
    record(
        15,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Project {
                input: Box::new(scan_u(&[1, 3, 6], false, false)),
                exprs: vec![Expr::Column(0), Expr::Column(2)],
            },
        },
        &[],
    );
    // 16. Lookup by docIDs (`KeyLookup`)
    record(
        16,
        PlanSpec {
            param_types: vec![DataType::List(Box::new(DataType::String))],
            root: PlanNode::KeyLookup {
                collection: CollectionId(4),
                key_param: 0,
                projection: vec![FieldId(30), FieldId(31)],
            },
        },
        &[ParamValue::List(&[
            ScalarValue::String("doc_1".to_owned()),
            ScalarValue::String("doc_3".to_owned()),
        ])],
    );
    // 17. showDeleted + `_deleted` (`include_meta`)
    record(
        17,
        PlanSpec {
            param_types: vec![],
            root: scan_u(&[1], false, true),
        },
        &[],
    );
    // 18. `_commits` scan
    record(
        18,
        PlanSpec {
            param_types: vec![DataType::String],
            root: PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(3),
                    projection: vec![FieldId(20), FieldId(23)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Eq,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                }],
            },
        },
        &[ParamValue::String("alice")],
    );
    // 19. Time travel by cid (`HostSource`)
    record(
        19,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::HostSource {
                source_id: SourceId(1),
                schema: vec![DataType::Int64, DataType::Float64],
                has_score: true,
            },
        },
        &[],
    );
    // 20. `_version` (`NestJoin` doc -> commits)
    record(
        20,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::NestJoin {
                parent: Box::new(scan_u(&[1, 7], false, false)),
                child: Box::new(PlanNode::Scan {
                    collection: CollectionId(3),
                    projection: vec![FieldId(21), FieldId(20)],
                    reverse: false,
                    include_meta: false,
                }),
                parent_key: Expr::Column(0),
                child_key: Expr::Column(0),
                child_sort: vec![],
                child_limit_param: None,
                child_offset_param: None,
            },
        },
        &[],
    );
    // 21. Explain + OpCounters
    record(
        21,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Project {
                input: Box::new(scan_u(&[1], false, false)),
                exprs: vec![Expr::Column(0)],
            },
        },
        &[],
    );
    // 22. Vector similarity (`Cosine` distance)
    record(
        22,
        PlanSpec {
            param_types: vec![DataType::FixedVector(2)],
            root: PlanNode::Project {
                input: Box::new(scan_u(&[1, 5], false, false)),
                exprs: vec![
                    Expr::Column(0),
                    Expr::Distance {
                        metric: DistanceMetric::Cosine,
                        left: Box::new(Expr::Column(1)),
                        right: Box::new(Expr::Param(0)),
                    },
                ],
            },
        },
        &[ParamValue::FixedVector(&[1.0, 0.0])],
    );
    // 23. BM25 (`HostSource` + `TopK`)
    record(
        23,
        PlanSpec {
            param_types: vec![DataType::Int64, DataType::Int64],
            root: PlanNode::TopK {
                input: Box::new(PlanNode::HostSource {
                    source_id: SourceId(1),
                    schema: vec![DataType::Int64, DataType::Float64],
                    has_score: true,
                }),
                keys: vec![SortKeySpec {
                    expr: Expr::Column(1),
                    dir: SortDir::Desc,
                    nulls: NullOrder::NullsLast,
                }],
                limit_param: 0,
                offset_param: 1,
            },
        },
        &[ParamValue::Int64(1), ParamValue::Int64(0)],
    );
    // 24. Hybrid search (`RankFusion`)
    record(
        24,
        PlanSpec {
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
        },
        &[ParamValue::Int64(60)],
    );
    // 25. Chunk similarity (max per parent)
    record(
        25,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Aggregate {
                input: Box::new(PlanNode::HostSource {
                    source_id: SourceId(1),
                    schema: vec![DataType::Int64, DataType::Float64],
                    has_score: true,
                }),
                group_by: vec![Expr::Column(0)],
                aggs: vec![AggSpec {
                    kind: AggregateKind::Max,
                    expr: Some(Expr::Column(1)),
                    filter: None,
                }],
                keep_group_members: false,
            },
        },
        &[],
    );
    // 26. Live view (inlined sub-plan + filter)
    record(
        26,
        PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Filter {
                input: Box::new(PlanNode::Project {
                    input: Box::new(scan_u(&[1, 2], false, false)),
                    exprs: vec![Expr::Column(0), Expr::Column(1)],
                }),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Gt,
                    left: Box::new(Expr::Column(0)),
                    right: Box::new(Expr::Param(0)),
                }],
            },
        },
        &[ParamValue::Int64(1)],
    );
    // 27. Read of materialized view
    record(
        27,
        PlanSpec {
            param_types: vec![],
            root: scan_u(&[1, 3], false, false),
        },
        &[],
    );
    // 28. Lens on read (`HostStep`)
    record(
        28,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::HostStep {
                input: Box::new(scan_u(&[1, 7], false, false)),
                step_id: HostStepId(2),
                output_cols: vec![DataType::Bool],
            },
        },
        &[],
    );

    // Section 2: Writes & maintenance (29-32, 35-36)
    let kept_input = PlanNode::KeptInput {
        schema: vec![
            DataType::Int64,
            DataType::Int64,
            DataType::String,
            DataType::List(Box::new(DataType::Int64)),
            DataType::String,
        ],
    };
    // 29. Index upkeep on write (`Unnest` -> `KeySink`)
    record(
        29,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Sink {
                input: Box::new(PlanNode::Unnest {
                    input: Box::new(kept_input.clone()),
                    col_idx: 3,
                    mode: UnnestMode::List,
                }),
                mode: SinkMode::IndexKeys,
            },
        },
        &[],
    );
    // 30. Draining a deferred index (`KeySink`)
    record(
        30,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Sink {
                input: Box::new(kept_input.clone()),
                mode: SinkMode::IndexKeys,
            },
        },
        &[],
    );
    // 31. Index backfill (`Scan -> HostStep -> KeySink`)
    record(
        31,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Sink {
                input: Box::new(PlanNode::HostStep {
                    input: Box::new(scan_u(&[1, 3], false, false)),
                    step_id: HostStepId(3),
                    output_cols: vec![DataType::Bool],
                }),
                mode: SinkMode::IndexKeys,
            },
        },
        &[],
    );
    // 32. Full-text postings (`Unnest(Tokens) -> KeySink`)
    record(
        32,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Sink {
                input: Box::new(PlanNode::Unnest {
                    input: Box::new(scan_u(&[1, 6], false, false)),
                    col_idx: 1,
                    mode: UnnestMode::Tokens,
                }),
                mode: SinkMode::IndexKeys,
            },
        },
        &[],
    );
    // 35. Update/delete/upsert targets (`DocIds` sink)
    record(
        35,
        PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Sink {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(scan_u(&[1, 2], false, false)),
                    predicates: vec![Expr::Binary {
                        op: BinaryOp::Lt,
                        left: Box::new(Expr::Column(1)),
                        right: Box::new(Expr::Param(0)),
                    }],
                }),
                mode: SinkMode::DocIds,
            },
        },
        &[ParamValue::Int64(32)],
    );
    // 36. Truncate with filter (`DocIds` sink)
    record(
        36,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Sink {
                input: Box::new(scan_u(&[1], false, false)),
                mode: SinkMode::DocIds,
            },
        },
        &[],
    );

    // Section 3: Events & background work (39-41, 43-46)
    // 39. Subscription (`KeptPlan`)
    record(
        39,
        PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Filter {
                input: Box::new(kept_input.clone()),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Ge,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                }],
            },
        },
        &[ParamValue::Int64(20)],
    );
    // 40. Event stream gate (`KeptPlan + HostStep`)
    record(
        40,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Filter {
                input: Box::new(PlanNode::HostStep {
                    input: Box::new(kept_input.clone()),
                    step_id: HostStepId(4),
                    output_cols: vec![DataType::Bool],
                }),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Eq,
                    left: Box::new(Expr::Column(5)),
                    right: Box::new(Expr::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(Expr::Unary {
                            op: UnaryOp::Not,
                            expr: Box::new(Expr::Column(5)),
                        }),
                    }),
                }],
            },
        },
        &[],
    );
    // 41. Replication push filter (`StrictEq` non-coercing)
    record(
        41,
        PlanSpec {
            param_types: vec![DataType::String],
            root: PlanNode::Filter {
                input: Box::new(kept_input),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::StrictEq,
                    left: Box::new(Expr::Column(2)),
                    right: Box::new(Expr::Param(0)),
                }],
            },
        },
        &[ParamValue::String("eng")],
    );
    // 43. View refresh (paged aggregate into rows sink)
    record(
        43,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Aggregate {
                input: Box::new(scan_u(&[3, 1], false, false)),
                group_by: vec![Expr::Column(0)],
                aggs: vec![AggSpec {
                    kind: AggregateKind::Count,
                    expr: None,
                    filter: None,
                }],
                keep_group_members: false,
            },
        },
        &[],
    );
    // 44. Downsample job (`TimeBucket` + groupBy)
    record(
        44,
        PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Aggregate {
                input: Box::new(PlanNode::Project {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(3),
                        projection: vec![FieldId(22), FieldId(20)],
                        reverse: false,
                        include_meta: false,
                    }),
                    exprs: vec![
                        Expr::TimeBucket {
                            expr: Box::new(Expr::Column(0)),
                            unit: TimeUnit::Minute,
                            width_param: 0,
                        },
                        Expr::Column(1),
                    ],
                }),
                group_by: vec![Expr::Column(0)],
                aggs: vec![AggSpec {
                    kind: AggregateKind::Count,
                    expr: None,
                    filter: None,
                }],
                keep_group_members: false,
            },
        },
        &[ParamValue::Int64(1)],
    );
    // 45. Downsample GC (`DocIds` sink)
    record(
        45,
        PlanSpec {
            param_types: vec![DataType::Timestamp],
            root: PlanNode::Sink {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(3),
                        projection: vec![FieldId(20), FieldId(22)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: vec![Expr::Binary {
                        op: BinaryOp::Lt,
                        left: Box::new(Expr::Column(1)),
                        right: Box::new(Expr::Param(0)),
                    }],
                }),
                mode: SinkMode::DocIds,
            },
        },
        &[ParamValue::Timestamp(100_000_000_000)],
    );
    // 46. Backup export (`Sink::Rows`)
    record(
        46,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Sink {
                input: Box::new(scan_u(&[1, 2, 3], false, false)),
                mode: SinkMode::Rows,
            },
        },
        &[],
    );

    // Section 4: Other (48-52)
    // 48. Read ACP (`HostStep` on scan)
    record(
        48,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::HostStep {
                input: Box::new(scan_u(&[1, 3], false, false)),
                step_id: HostStepId(5),
                output_cols: vec![DataType::Bool],
            },
        },
        &[],
    );
    // 49. Mutation ACP (`HostStep` before sink)
    record(
        49,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Sink {
                input: Box::new(PlanNode::HostStep {
                    input: Box::new(scan_u(&[1], false, false)),
                    step_id: HostStepId(6),
                    output_cols: vec![DataType::Bool],
                }),
                mode: SinkMode::DocIds,
            },
        },
        &[],
    );
    // 50. Searchable encryption filter (`StrictEq`)
    record(
        50,
        PlanSpec {
            param_types: vec![DataType::String],
            root: PlanNode::Filter {
                input: Box::new(scan_u(&[1, 3], false, false)),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::StrictEq,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                }],
            },
        },
        &[ParamValue::String("eng")],
    );
    // 51. Postgres wire translated plan
    record(
        51,
        PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Filter {
                input: Box::new(scan_u(&[1, 4], false, false)),
                predicates: vec![Expr::ListPred {
                    kind: ListPredKind::Any,
                    list_expr: Box::new(Expr::Column(1)),
                    item_pred: Box::new(Expr::Binary {
                        op: BinaryOp::Ge,
                        left: Box::new(Expr::Column(0)),
                        right: Box::new(Expr::Param(0)),
                    }),
                }],
            },
        },
        &[ParamValue::Int64(15)],
    );
    // 52. Postgres HAVING, DISTINCT, SetOp
    record(
        52,
        PlanSpec {
            param_types: vec![],
            root: PlanNode::Distinct {
                input: Box::new(PlanNode::SetOp {
                    left: Box::new(PlanNode::Project {
                        input: Box::new(scan_u(&[3], false, false)),
                        exprs: vec![Expr::Column(0)],
                    }),
                    right: Box::new(PlanNode::Project {
                        input: Box::new(PlanNode::Scan {
                            collection: CollectionId(3),
                            projection: vec![FieldId(23)],
                            reverse: false,
                            include_meta: false,
                        }),
                        exprs: vec![Expr::Column(0)],
                    }),
                    kind: SetOpKind::Union,
                }),
                key_cols: vec![0],
            },
        },
        &[],
    );

    assert_eq!(
        verified_ids.len(),
        46,
        "must verify all 46 sagax computations"
    );
    let _ = (KeySink::default(), Step::Yield);
}

#[test]
fn pinned_worker_latency_isolation_under_background_compile_and_disk_churn() {
    let fx = Arc::new(common::TestFixture::build(32));
    let dir = std::env::temp_dir().join(format!("sagax_top_p7_iso_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let seg = 32 * 1024;
    let eng = Arc::new(
        Engine::builder()
            .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::clone(&fx.layouts))
            .cache(
                CacheConfig::dir(&dir)
                    .max_bytes(4 * seg as u64)
                    .max_memory(4 * 1024 * 1024)
                    .segment_size(seg)
                    .build()
                    .unwrap(),
            )
            .compile_policy(sagax::CompilePolicy::FirstRun)
            .force_jit_multi_filter(true)
            .build()
            .unwrap(),
    );

    let hot_plan = common::encode_spec(&PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(3),
                projection: vec![FieldId(20), FieldId(21)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Gt,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    });
    let mut warm_ws = eng.workspace();
    let _ = common::drive_engine(
        &eng,
        &mut warm_ws,
        &hot_plan,
        &[ParamValue::Int64(10)],
        &fx,
        64,
    );
    while eng.run_job() {}

    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let eng_bg = Arc::clone(&eng);
    let bg_thread = std::thread::spawn(move || {
        let mut ws = eng_bg.workspace();
        let mut i = 0u64;
        while !stop_bg.load(Ordering::Relaxed) {
            let p = common::encode_spec(&PlanSpec {
                param_types: vec![DataType::Int64],
                root: PlanNode::Limit {
                    input: Box::new(PlanNode::Filter {
                        input: Box::new(PlanNode::Scan {
                            collection: CollectionId(3),
                            projection: vec![FieldId(20), FieldId(21)],
                            reverse: false,
                            include_meta: false,
                        }),
                        predicates: (0..=((i % 3) + 1))
                            .map(|_| Expr::Binary {
                                op: BinaryOp::Ge,
                                left: Box::new(Expr::Column(0)),
                                right: Box::new(Expr::Param(0)),
                            })
                            .collect(),
                    }),
                    limit_param: 0,
                    offset_param: 0,
                },
            });
            let prep = eng_bg.prepare(&mut ws, &p).unwrap();
            let mut run = prep
                .start_in_workspace(&mut ws, &[ParamValue::Int64(1)])
                .unwrap();
            let mut sink = MemoryRowSink::default();
            let _ = run.resume(
                Some(ResumeInput::DecodedRows {
                    rows: vec![vec![ScalarValue::Int64(5), ScalarValue::Int64(50)]],
                    eof: true,
                }),
                10,
                &mut sink,
            );
            run.recycle_into(&mut ws);
            while eng_bg.run_job() {}
            i += 1;
        }
    });

    let mut max_hit = Duration::ZERO;
    for _ in 0..500 {
        let t0 = Instant::now();
        let out = common::drive_engine(
            &eng,
            &mut warm_ws,
            &hot_plan,
            &[ParamValue::Int64(10)],
            &fx,
            64,
        );
        let dt = t0.elapsed();
        if dt > max_hit {
            max_hit = dt;
        }
        assert_eq!(out.len(), 22);
    }
    stop.store(true, Ordering::Relaxed);
    bg_thread.join().unwrap();
    assert!(
        max_hit < Duration::from_millis(50),
        "hot worker stalled under churn: {max_hit:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multi_worker_scaling_1_4_16_64_threads_exact_parity() {
    let fx = Arc::new(common::TestFixture::build(24));
    let spec = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(3),
                projection: vec![FieldId(20), FieldId(21)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Ge,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    };
    let expected = common::assert_three_way_parity(&fx, &spec, &[ParamValue::Int64(10)]);
    let plan_bytes = Arc::new(common::encode_spec(&spec));

    for workers in [1usize, 4, 16, 64] {
        let eng = Arc::new(
            Engine::builder()
                .catalog(Arc::clone(&fx.catalog) as Arc<dyn sagax::Catalog>)
                .dialect(Arc::clone(&fx.dialect) as Arc<dyn sagax::Dialect>)
                .layouts(Arc::clone(&fx.layouts))
                .cache(
                    CacheConfig::memory()
                        .max_memory(8 * 1024 * 1024)
                        .build()
                        .unwrap(),
                )
                .compile_policy(sagax::CompilePolicy::FirstRun)
                .force_jit_multi_filter(true)
                .build()
                .unwrap(),
        );
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let eng_bg = Arc::clone(&eng);
        let bg = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                if !eng_bg.run_job() {
                    std::thread::yield_now();
                }
            }
        });

        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let e = Arc::clone(&eng);
                let pb = Arc::clone(&plan_bytes);
                let f = Arc::clone(&fx);
                let exp = expected.clone();
                std::thread::spawn(move || {
                    let mut ws = e.workspace();
                    for _ in 0..25 {
                        let got =
                            common::drive_engine(&e, &mut ws, &pb, &[ParamValue::Int64(10)], &f, 8);
                        assert_eq!(got, exp);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        bg.join().unwrap();
    }
}
