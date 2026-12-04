use rapidhash::RapidHashMap;
use sagax_core::{
    AggregateKind, CollectionId, CollectionSchema, DataType, Digest32, FieldId, FieldSchema,
    HostStepId, IndexId, MemoryCatalog, NullOrder, ParamValue, Result, ScalarValue, SortDir,
    SourceId, StandardDialect,
};
use sagax_plan::{
    AggSpec, BinaryOp, Expr, JoinKind, PlanBuilder, PlanKey, PlanNode, PlanSpec,
    ReferenceEvaluator, ReferenceHost, SortKeySpec, TypeChecker, decode_plan, encode_plan,
};

struct TestHost {
    rows: Vec<Vec<ScalarValue>>,
}

impl ReferenceHost for TestHost {
    fn scan_collection(
        &self,
        _collection: CollectionId,
        projection: &[FieldId],
        reverse: bool,
        _include_meta: bool,
    ) -> Result<Vec<Vec<ScalarValue>>> {
        let mut out = Vec::new();
        let iter: Box<dyn Iterator<Item = &Vec<ScalarValue>>> = if reverse {
            Box::new(self.rows.iter().rev())
        } else {
            Box::new(self.rows.iter())
        };
        for r in iter {
            out.push(
                projection
                    .iter()
                    .map(|fid| r[fid.0 as usize].clone())
                    .collect(),
            );
        }
        Ok(out)
    }

    fn scan_index(
        &self,
        collection: CollectionId,
        _index: IndexId,
        key_fields: &[FieldId],
        reverse: bool,
        _bounds: Option<(&ScalarValue, &ScalarValue)>,
        _fetch_docs: bool,
    ) -> Result<Vec<Vec<ScalarValue>>> {
        self.scan_collection(collection, key_fields, reverse, false)
    }

    fn lookup_keys(
        &self,
        _collection: CollectionId,
        keys: &[ScalarValue],
        projection: &[FieldId],
    ) -> Result<Vec<(ScalarValue, Vec<ScalarValue>)>> {
        let mut map = RapidHashMap::default();
        for r in &self.rows {
            if let ScalarValue::String(id) = &r[0] {
                map.insert(id.clone(), r.clone());
            }
        }
        let mut out = Vec::new();
        for k in keys {
            if let ScalarValue::String(id) = k
                && let Some(r) = map.get(id)
            {
                out.push((
                    k.clone(),
                    projection
                        .iter()
                        .map(|fid| r[fid.0 as usize].clone())
                        .collect(),
                ));
            }
        }
        Ok(out)
    }

    fn host_source(&self, _source_id: SourceId) -> Result<Vec<Vec<ScalarValue>>> {
        Ok(self.rows.clone())
    }

    fn host_step(
        &self,
        _step_id: HostStepId,
        rows: &[Vec<ScalarValue>],
    ) -> Result<Vec<Vec<ScalarValue>>> {
        Ok(vec![vec![ScalarValue::Bool(true)]; rows.len()])
    }
}

fn test_catalog() -> MemoryCatalog {
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "users".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(0),
                name: "id".to_owned(),
                data_type: DataType::String,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(1),
                name: "age".to_owned(),
                data_type: DataType::Int64,
                nullable: true,
            },
            FieldSchema {
                id: FieldId(2),
                name: "dept".to_owned(),
                data_type: DataType::String,
                nullable: false,
            },
        ],
    });
    cat
}

#[test]
fn canonical_encoding_roundtrips_and_ignores_param_values() {
    let plan = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Eq,
                left: Box::new(Expr::Column(1)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    };
    let mut scratch1 = Vec::new();
    encode_plan(&plan, &mut scratch1).unwrap();
    let decoded = decode_plan(&scratch1).unwrap();
    assert_eq!(decoded, plan);

    let mut scratch2 = Vec::new();
    let builder = PlanBuilder::new(&mut scratch2, &[DataType::Int64]).unwrap();
    let slice_ref = builder.finish_node(&plan.root).unwrap();
    assert_eq!(slice_ref.as_bytes(), scratch1.as_slice());

    let mut key_buf = Vec::new();
    PlanKey::write_into(
        &mut key_buf,
        1,
        Digest32::of(b"layout"),
        Digest32::of(b"dialect"),
        &scratch1,
    );
    let key = PlanKey::from_bytes(&key_buf);
    assert_eq!(key.catalog_version(), Some(1));
    assert_eq!(key.plan_bytes(), Some(scratch1.as_slice()));
}

#[test]
fn type_checker_rejects_bad_types_and_accepts_valid_plans() {
    let cat = test_catalog();
    let dialect = StandardDialect::new();

    let valid = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Gt,
                left: Box::new(Expr::Column(1)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    };
    let info = TypeChecker::check(&valid, &cat, &dialect).unwrap();
    assert_eq!(info.output_schema, vec![DataType::String, DataType::Int64]);

    let bad = PlanSpec {
        param_types: vec![DataType::String],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Gt,
                left: Box::new(Expr::Column(1)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    };
    assert!(TypeChecker::check(&bad, &cat, &dialect).is_err());
}

#[test]
fn reference_evaluator_runs_filter_group_sort_and_join() {
    let cat = test_catalog();
    let dialect = StandardDialect::new();
    let host = TestHost {
        rows: vec![
            vec![
                ScalarValue::String("u1".to_owned()),
                ScalarValue::Int64(25),
                ScalarValue::String("eng".to_owned()),
            ],
            vec![
                ScalarValue::String("u2".to_owned()),
                ScalarValue::Int64(35),
                ScalarValue::String("eng".to_owned()),
            ],
            vec![
                ScalarValue::String("u3".to_owned()),
                ScalarValue::Int64(19),
                ScalarValue::String("sales".to_owned()),
            ],
        ],
    };

    let plan = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Sort {
            input: Box::new(PlanNode::Aggregate {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(1), FieldId(2)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: vec![Expr::Binary {
                        op: BinaryOp::Ge,
                        left: Box::new(Expr::Column(0)),
                        right: Box::new(Expr::Param(0)),
                    }],
                }),
                group_by: vec![Expr::Column(1)],
                aggs: vec![AggSpec {
                    kind: AggregateKind::Sum,
                    expr: Some(Expr::Column(0)),
                    filter: None,
                }],
                keep_group_members: false,
            }),
            keys: vec![SortKeySpec {
                expr: Expr::Column(0),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsLast,
            }],
            prefix_sorted_len: 0,
        },
    };
    TypeChecker::check(&plan, &cat, &dialect).unwrap();
    let eval = ReferenceEvaluator::new(&dialect, &host);

    let res = eval.eval(&plan, &[ParamValue::Int64(20)], None).unwrap();
    assert_eq!(
        res,
        vec![vec![
            ScalarValue::String("eng".to_owned()),
            ScalarValue::Int64(60)
        ]]
    );

    let lookup_plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::LookupJoin {
            left: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0)],
                reverse: false,
                include_meta: false,
            }),
            right_collection: CollectionId(1),
            left_key_col: 0,
            right_projection: vec![FieldId(1)],
            kind: JoinKind::Inner,
        },
    };
    let joined = eval.eval(&lookup_plan, &[], None).unwrap();
    assert_eq!(joined.len(), 3);
    assert_eq!(joined[1][1], ScalarValue::Int64(35));
}

#[test]
fn like_treats_percent_as_a_wildcard_where_the_text_holds_one() {
    use sagax_plan::reference::like_match;
    for (text, pattern, want) in [
        ("%x", "%", true),
        ("%xabc", "%abc", true),
        ("abc%d", "abc%", true),
        ("%%%", "%%", true),
        ("a%xc", "a%c", true),
        ("a%c", "a%c", true),
        ("a%c", "a_c", true),
        ("a_c", "a_c", true),
        ("%", "_", true),
        ("%", "", false),
        ("abc", "a%d", false),
        ("a%", "a%b", false),
    ] {
        assert_eq!(
            like_match(text, pattern, false),
            want,
            "{text:?} LIKE {pattern:?}"
        );
        assert_eq!(
            like_match(text, pattern, true),
            want,
            "{text:?} ILIKE {pattern:?}"
        );
    }
}
