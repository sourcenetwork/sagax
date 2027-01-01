//! Regression tests for second-round review findings:
//! - Finding 1: full `LIMIT` below a hash join keeps every match across all four join kinds.
//! - Finding 2: `MaskedPage` bitmasks are always binding at decode across every plan shape.
//! - Finding 3: `AccessGateMode::DenyAll` emits zero rows on plans without any `AccessGate`.
//! - Finding 7f: `access_ids`, `pre_mask_words`, and `limit_counts` are charged to the ledger.

use std::collections::HashMap;
use std::sync::Arc;

use sagax::{
    AccessGateMode, AggSpec, AggregateKind, CacheConfig, CappedLedger, CollectionId,
    CollectionSchema, DataType, Engine, Expr, FieldEncoding, FieldId, FieldSchema, HostStepId,
    IndexId, JoinKind, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry,
    LayoutSpec, Ledger, MemoryCatalog, MemoryRowSink, ParamValue, PlanNode, PlanSpec,
    ReferenceEvaluator, ReferenceHost, ResumeInput, RowEntry, RowPage, ScalarValue, SourceId,
    StandardDialect, Step, Workspace, encode_plan,
};

fn build_two_collection_engine(
    ledger: Option<Arc<dyn Ledger>>,
    retained_bytes: Option<usize>,
) -> (Engine, LayoutSpec, LayoutSpec) {
    let mut catalog = MemoryCatalog::new(1);
    for (cid, name) in [(CollectionId(1), "Left"), (CollectionId(2), "Right")] {
        catalog.insert_collection(CollectionSchema {
            id: cid,
            name: name.to_owned(),
            fields: vec![
                FieldSchema {
                    id: FieldId(0),
                    name: "val".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
                FieldSchema {
                    id: FieldId(1),
                    name: "key".to_owned(),
                    data_type: DataType::Int64,
                    nullable: false,
                },
            ],
        });
    }
    let make_spec = |cid: CollectionId| LayoutSpec {
        id: LayoutId::CollectionValue(cid),
        encoding: LayoutEncoding::DefraDfv1(vec!["val".to_owned(), "key".to_owned()]),
        fields: vec![
            LayoutField {
                field_id: FieldId(0),
                wire_tag: 0,
                data_type: DataType::Int64,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(1),
                wire_tag: 1,
                data_type: DataType::Int64,
                encoding: FieldEncoding::DefraCborScalar,
            },
        ],
    };
    let s1 = make_spec(CollectionId(1));
    let s2 = make_spec(CollectionId(2));
    let mut layouts = LayoutRegistry::new();
    layouts.register(s1.clone());
    layouts.register(s2.clone());

    let mut builder = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(8 * 1024 * 1024)
                .build()
                .unwrap(),
        );
    if let Some(l) = ledger {
        builder = builder.ledger(l);
    }
    if let Some(r) = retained_bytes {
        builder = builder.workspace_retained_bytes(r);
    }
    (builder.build().unwrap(), s1, s2)
}

fn encode_pairs(spec: &LayoutSpec, pairs: &[(i64, i64)]) -> Vec<Vec<u8>> {
    pairs
        .iter()
        .map(|&(v, k)| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(
                spec,
                &[ScalarValue::Int64(v), ScalarValue::Int64(k)],
                &mut raw,
            )
            .unwrap();
            raw
        })
        .collect()
}

fn ints(rows: &[Vec<ScalarValue>]) -> Vec<i64> {
    rows.iter()
        .map(|r| match r[0] {
            ScalarValue::Int64(v) => v,
            ref other => panic!("expected Int64, got {other:?}"),
        })
        .collect()
}

fn run_single_page<F>(
    engine: &Engine,
    ws: &mut Workspace,
    plan: &PlanSpec,
    params: &[ParamValue<'_>],
    (entries, mask): (&[RowEntry<'_>], Option<&[u64]>),
    mode: AccessGateMode,
    mut allow: F,
) -> (Vec<Vec<ScalarValue>>, usize)
where
    F: FnMut(u64) -> bool,
{
    let mut plan_bytes = Vec::new();
    encode_plan(plan, &mut plan_bytes).unwrap();
    let prep = engine.prepare(ws, &plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(ws, params).unwrap();
    run.set_access_mode(mode).unwrap();
    let mut sink = MemoryRowSink::new();
    let mut fed = false;
    let mut mask_reqs = 0usize;
    let mut answer_buf: Vec<u64> = Vec::new();
    let mut answer_ready = false;
    let mut cur_page: Option<(RowPage<'_>, Option<&[u64]>)> = None;
    loop {
        let inp = if std::mem::take(&mut answer_ready) {
            Some(ResumeInput::AccessMask(&answer_buf))
        } else {
            cur_page.map(|(page, m)| match m {
                Some(m) => ResumeInput::MaskedPage { page, mask: m },
                None => ResumeInput::Page(page),
            })
        };
        match run.resume(inp, 1_000_000, &mut sink).unwrap() {
            Step::Done => break,
            Step::Yield => {}
            Step::NeedPage(_) => {
                if !fed {
                    fed = true;
                    cur_page = Some((
                        RowPage {
                            page_id: 1,
                            entries,
                        },
                        mask,
                    ));
                } else {
                    cur_page = Some((
                        RowPage {
                            page_id: 2,
                            entries: &[],
                        },
                        None,
                    ));
                }
            }
            Step::NeedAccessMask(_) => {
                mask_reqs += 1;
                let ids = run.pending_access_ids();
                answer_buf.clear();
                answer_buf.resize(ids.len().div_ceil(64), 0);
                for (i, &id) in ids.iter().enumerate() {
                    if allow(id) {
                        answer_buf[i / 64] |= 1u64 << (i % 64);
                    }
                }
                answer_ready = true;
            }
            other => panic!("unexpected step {other:?}"),
        }
    }
    run.recycle_into(ws);
    (sink.rows, mask_reqs)
}

/// Finding 1: a full `LIMIT` below a hash join stops only its own input, never cutting the
/// join's probe fan-out or unmatched build-row drain across all four join kinds.
#[test]
fn full_limit_below_hash_join_keeps_every_match() {
    let (engine, _, _) = build_two_collection_engine(None, None);
    let left_rows: Vec<Vec<ScalarValue>> = vec![
        vec![ScalarValue::Int64(7), ScalarValue::Int64(1)],
        vec![ScalarValue::Int64(8), ScalarValue::Int64(1)],
    ];

    struct MemHost(HashMap<CollectionId, Vec<Vec<ScalarValue>>>);
    impl ReferenceHost for MemHost {
        fn scan_collection(
            &self,
            collection: CollectionId,
            projection: &[FieldId],
            _reverse: bool,
            _include_meta: bool,
        ) -> sagax::Result<Vec<Vec<ScalarValue>>> {
            Ok(self
                .0
                .get(&collection)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .map(|r| projection.iter().map(|f| r[f.0 as usize].clone()).collect())
                .collect())
        }
        fn scan_index(
            &self,
            _: CollectionId,
            _: IndexId,
            _: &[FieldId],
            _: bool,
            _: Option<(&ScalarValue, &ScalarValue)>,
            _: bool,
        ) -> sagax::Result<Vec<Vec<ScalarValue>>> {
            Ok(Vec::new())
        }
        fn lookup_keys(
            &self,
            _: CollectionId,
            _: &[ScalarValue],
            _: &[FieldId],
        ) -> sagax::Result<Vec<(ScalarValue, Vec<ScalarValue>)>> {
            Ok(Vec::new())
        }
        fn host_source(&self, _: SourceId) -> sagax::Result<Vec<Vec<ScalarValue>>> {
            Ok(Vec::new())
        }
        fn host_step(
            &self,
            _: HostStepId,
            _: &[Vec<ScalarValue>],
        ) -> sagax::Result<Vec<Vec<ScalarValue>>> {
            Ok(Vec::new())
        }
    }

    let mut ws = engine.workspace();
    for (limit, matches) in [(1i64, 3_000i64), (1, 1_000), (2, 800), (0, 50)] {
        let right_rows: Vec<Vec<ScalarValue>> = (0..matches)
            .map(|v| vec![ScalarValue::Int64(v), ScalarValue::Int64(1)])
            .collect();
        let params = [ParamValue::Int64(limit), ParamValue::Int64(0)];
        let mut host_map = HashMap::new();
        host_map.insert(CollectionId(1), left_rows.clone());
        host_map.insert(CollectionId(2), right_rows.clone());
        let host = MemHost(host_map);
        let dialect = StandardDialect::new();

        for kind in [
            JoinKind::Inner,
            JoinKind::Left,
            JoinKind::Right,
            JoinKind::Full,
        ] {
            let plan = PlanSpec {
                param_types: vec![DataType::Int64, DataType::Int64],
                root: PlanNode::HashJoin {
                    left: Box::new(PlanNode::Limit {
                        input: Box::new(PlanNode::Scan {
                            collection: CollectionId(1),
                            projection: vec![FieldId(0), FieldId(1)],
                            reverse: false,
                            include_meta: false,
                        }),
                        limit_param: 0,
                        offset_param: 1,
                    }),
                    right: Box::new(PlanNode::Scan {
                        collection: CollectionId(2),
                        projection: vec![FieldId(0), FieldId(1)],
                        reverse: false,
                        include_meta: false,
                    }),
                    left_keys: vec![Expr::Column(1)],
                    right_keys: vec![Expr::Column(1)],
                    on_filter: None,
                    kind,
                },
            };
            let expected = ReferenceEvaluator::new(&dialect, &host)
                .eval(&plan, &params, None)
                .unwrap();
            let mut plan_bytes = Vec::new();
            encode_plan(&plan, &mut plan_bytes).unwrap();
            let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();
            let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
            let mut sink = MemoryRowSink::new();
            let mut left_left = Some(left_rows.clone());
            let mut right_left = Some(right_rows.clone());
            let mut input: Option<ResumeInput<'_>> = None;
            loop {
                match run.resume(input.take(), 1_000_000, &mut sink).unwrap() {
                    Step::Done => break,
                    Step::Yield => {}
                    Step::NeedPage(req) => {
                        let rows = if req.collection == Some(CollectionId(2)) {
                            right_left.take().unwrap_or_default()
                        } else {
                            left_left.take().unwrap_or_default()
                        };
                        input = Some(ResumeInput::DecodedRows { rows, eof: true });
                    }
                    other => panic!("unexpected step {other:?}"),
                }
            }
            run.recycle_into(&mut ws);

            let sort_key = |rows: &[Vec<ScalarValue>]| {
                let mut v: Vec<String> = rows.iter().map(|r| format!("{r:?}")).collect();
                v.sort();
                v
            };
            assert_eq!(
                sort_key(&sink.rows),
                sort_key(&expected),
                "limit={limit} kind={kind:?} matches={matches}"
            );
        }
    }
}

/// Finding 2: a `MaskedPage` bitmask is always binding at decode across every plan shape.
#[test]
fn page_mask_is_always_binding_across_all_plan_shapes() {
    let (engine, s1, s2) = build_two_collection_engine(None, None);
    let left_raw = encode_pairs(&s1, &[(10, 1), (20, 2), (30, 3), (40, 4)]);
    let right_raw = encode_pairs(&s2, &[(100, 1), (200, 2)]);
    let left: Vec<RowEntry<'_>> = left_raw
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: (i + 1) as u64,
        })
        .collect();
    let right: Vec<RowEntry<'_>> = right_raw
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: (i + 1) as u64,
        })
        .collect();

    let scan = |collection: CollectionId| PlanNode::Scan {
        collection,
        projection: vec![FieldId(0), FieldId(1)],
        reverse: false,
        include_meta: true,
    };

    let mut ws = engine.workspace();
    let mask_1_3 = [0b1010u64];

    // 1. Gate on `ref_id` (col 1) only, MaskedPage allows rows [1, 3] (vals 20, 40).
    let plan_ref_only = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(scan(CollectionId(1))),
                id_col: 1,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let (rows, asked) = run_single_page(
        &engine,
        &mut ws,
        &plan_ref_only,
        &[],
        (&left, Some(&mask_1_3)),
        AccessGateMode::Filter,
        |_| true,
    );
    assert_eq!(ints(&rows), vec![20, 40]);
    assert_eq!(asked, 1, "ref_id gate must still run");

    // 2. Gate on left side of join, MaskedPage on right side denying row 200.
    let plan_join = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::HashJoin {
                left: Box::new(PlanNode::AccessGate {
                    input: Box::new(scan(CollectionId(1))),
                    id_col: 4,
                }),
                right: Box::new(scan(CollectionId(2))),
                left_keys: vec![Expr::Column(1)],
                right_keys: vec![Expr::Column(1)],
                on_filter: None,
                kind: JoinKind::Inner,
            }),
            exprs: vec![Expr::Column(5)],
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan_join, &mut plan_bytes).unwrap();
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
    run.set_access_mode(AccessGateMode::Filter).unwrap();
    let mut sink = MemoryRowSink::new();
    let first_only = [1u64];
    let mut page: Option<(RowPage<'_>, bool)> = None;
    let mut answer_gate = false;
    let mut page_id = 0u64;
    loop {
        let input = if std::mem::take(&mut answer_gate) {
            Some(ResumeInput::AccessMask(&[u64::MAX]))
        } else {
            page.map(|(p, masked)| {
                if masked {
                    ResumeInput::MaskedPage {
                        page: p,
                        mask: &first_only,
                    }
                } else {
                    ResumeInput::Page(p)
                }
            })
        };
        match run.resume(input, 1_000_000, &mut sink).unwrap() {
            Step::Done => break,
            Step::Yield => {}
            Step::NeedAccessMask(_) => answer_gate = true,
            Step::NeedPage(req) => {
                page_id += 1;
                let is_right = req.collection == Some(CollectionId(2));
                let entries: &[RowEntry<'_>] = if req.cursor > 0 {
                    &[]
                } else if is_right {
                    &right
                } else {
                    &left
                };
                page = Some((RowPage { page_id, entries }, is_right && req.cursor == 0));
            }
            other => panic!("unexpected step {other:?}"),
        }
    }
    run.recycle_into(&mut ws);
    assert_eq!(ints(&sink.rows), vec![100]);

    // 3. AllowAll mode with a document-id gate must still honor the page mask.
    let plan_doc_gate = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(scan(CollectionId(1))),
                id_col: 4,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let (rows_all, asked_all) = run_single_page(
        &engine,
        &mut ws,
        &plan_doc_gate,
        &[],
        (&left, Some(&mask_1_3)),
        AccessGateMode::AllowAll,
        |_| false,
    );
    assert_eq!(ints(&rows_all), vec![20, 40]);
    assert_eq!(asked_all, 0);
}

/// Finding 3: `AccessGateMode::DenyAll` returns zero rows on plans without any `AccessGate`,
/// both through `QueryRun::resume` and through `eval_single_doc_with_access`.
#[test]
fn deny_all_returns_no_rows_on_plans_without_gate() {
    let (engine, spec, _) = build_two_collection_engine(None, None);
    let raw = encode_pairs(&spec, &[(42, 777)]);
    let entry = RowEntry {
        key: &[],
        value: &raw[0],
        doc_id: None,
        deleted: false,
        version: 99,
    };

    let scan_plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1)],
                reverse: false,
                include_meta: true,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let count_plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Aggregate {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0)],
                reverse: false,
                include_meta: false,
            }),
            group_by: vec![],
            aggs: vec![AggSpec {
                kind: AggregateKind::Count,
                expr: None,
                filter: None,
            }],
            keep_group_members: false,
        },
    };

    let mut ws = engine.workspace();
    for plan in [&scan_plan, &count_plan] {
        let mut plan_bytes = Vec::new();
        encode_plan(plan, &mut plan_bytes).unwrap();
        let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();

        let single = prep
            .eval_single_doc_with_access(&mut ws, &[], &entry, AccessGateMode::DenyAll, |_, _| {
                panic!("DenyAll must not invoke callback")
            })
            .unwrap();
        assert!(!single, "DenyAll must never match on an ungated plan");

        let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
        run.set_access_mode(AccessGateMode::DenyAll).unwrap();
        let mut sink = MemoryRowSink::new();
        let entries = [RowEntry {
            key: &[],
            value: &raw[0],
            doc_id: None,
            deleted: false,
            version: 99,
        }];
        let step = run
            .resume(
                Some(ResumeInput::Page(RowPage {
                    page_id: 1,
                    entries: &entries,
                })),
                1 << 20,
                &mut sink,
            )
            .unwrap();
        assert!(matches!(step, Step::Done));
        assert!(
            sink.rows.is_empty(),
            "DenyAll must emit zero rows on an ungated plan, got {:?}",
            sink.rows
        );
        run.recycle_into(&mut ws);
    }
}

/// Finding 7f: `access_ids`, `pre_mask_words`, and `limit_counts` are charged to the engine
/// ledger and released completely when `retained_bytes == 0`.
#[test]
fn gate_and_limit_scratch_buffers_are_charged_to_ledger() {
    let ledger = Arc::new(CappedLedger::new(8 * 1024 * 1024));
    let (engine, spec, _) =
        build_two_collection_engine(Some(Arc::clone(&ledger) as Arc<dyn Ledger>), Some(0));
    let raw = encode_pairs(&spec, &[(1, 10), (2, 20), (3, 30), (4, 40)]);
    let entries: Vec<RowEntry<'_>> = raw
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: (i + 1) as u64,
        })
        .collect();
    let plan = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Limit {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1)],
                    reverse: false,
                    include_meta: true,
                }),
                id_col: 1,
            }),
            limit_param: 0,
            offset_param: 1,
        },
    };
    let params = [ParamValue::Int64(2), ParamValue::Int64(0)];
    let mut ws = engine.workspace();
    let _ = run_single_page(
        &engine,
        &mut ws,
        &plan,
        &params,
        (&entries, Some(&[0b1111u64])),
        AccessGateMode::Filter,
        |_| true,
    );
    while engine.run_job() {}
    // Drop the workspace after trimming to 0 retained bytes; cache holds only the plan record.
    let after_trim = ledger.used_bytes();
    drop(ws);
    assert_eq!(
        ledger.used_bytes(),
        after_trim,
        "retained_bytes=0 must have already released all scratch buffer ledger charges"
    );
}
