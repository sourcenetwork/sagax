//! Regression tests for adversarial review findings on `AccessGate`, `MaskedPage`,
//! stacked `Limit` stages, fan-out bounds, ledger retention, and single-doc unnest masks.

use std::sync::Arc;

use sagax::{
    AccessGateMode, AggSpec, AggregateKind, CacheConfig, CappedLedger, CollectionId,
    CollectionSchema, DataType, Engine, ExecutionKnobs, Expr, FieldEncoding, FieldId, FieldSchema,
    LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec, Ledger,
    MemoryCatalog, MemoryRowSink, NullOrder, ParamValue, PlanNode, PlanSpec, ResumeInput, RowEntry,
    RowPage, ScalarValue, SortDir, SortKeySpec, StandardDialect, Step, UnnestMode, encode_plan,
    std_func,
};

fn make_engine(
    catalog: Arc<MemoryCatalog>,
    layouts: Arc<LayoutRegistry>,
    knobs: Option<ExecutionKnobs>,
) -> Engine {
    let mut b = Engine::builder()
        .catalog(catalog)
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(layouts)
        .cache(
            CacheConfig::memory()
                .max_memory(8 * 1024 * 1024)
                .build()
                .unwrap(),
        );
    if let Some(k) = knobs {
        b = b.knobs(k);
    }
    b.build().unwrap()
}

fn build_scan_env() -> (Arc<MemoryCatalog>, Arc<LayoutRegistry>, LayoutSpec) {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "docs".into(),
        fields: vec![
            FieldSchema {
                id: FieldId(0),
                name: "val".into(),
                data_type: DataType::Int64,
                nullable: true,
            },
            FieldSchema {
                id: FieldId(1),
                name: "label".into(),
                data_type: DataType::String,
                nullable: true,
            },
            FieldSchema {
                id: FieldId(2),
                name: "tags".into(),
                data_type: DataType::List(Box::new(DataType::Int64)),
                nullable: true,
            },
        ],
    });
    let spec = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::DefraDfv1(vec![
            "val".to_owned(),
            "label".to_owned(),
            "tags".to_owned(),
        ]),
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
                data_type: DataType::String,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(2),
                wire_tag: 2,
                data_type: DataType::List(Box::new(DataType::Int64)),
                encoding: FieldEncoding::DefraCborScalar,
            },
        ],
    };
    let mut layouts = LayoutRegistry::new();
    layouts.register(spec.clone());
    (Arc::new(catalog), Arc::new(layouts), spec)
}

fn encode_val_label_rows(spec: &LayoutSpec, rows: &[(Option<i64>, &str)]) -> Vec<Vec<u8>> {
    rows.iter()
        .map(|(v, s)| {
            let sv = match v {
                Some(n) => ScalarValue::Int64(*n),
                None => ScalarValue::Null,
            };
            let mut buf = Vec::new();
            LayoutEncoder::encode_row(
                spec,
                &[sv, ScalarValue::String((*s).to_owned()), ScalarValue::Null],
                &mut buf,
            )
            .unwrap();
            buf
        })
        .collect()
}

fn ints(rows: &[Vec<ScalarValue>]) -> Vec<i64> {
    rows.iter()
        .map(|r| match &r[0] {
            ScalarValue::Int64(v) => *v,
            other => panic!("expected Int64, got {other:?}"),
        })
        .collect()
}

fn drive_scan(
    engine: &Engine,
    plan: &PlanSpec,
    params: &[ParamValue<'_>],
    entries: &[RowEntry<'_>],
    pre_mask: Option<&[u64]>,
    mode: AccessGateMode,
    allow: impl Fn(u64) -> bool,
) -> (Vec<Vec<ScalarValue>>, usize, usize) {
    let mut plan_bytes = Vec::new();
    encode_plan(plan, &mut plan_bytes).unwrap();
    let mut ws = engine.workspace();
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, params).unwrap();
    run.set_access_mode(mode).unwrap();
    let mut sink = MemoryRowSink::new();
    let mut pages_asked = 0usize;
    let mut masks_asked = 0usize;
    let mut fed = 0usize;
    let mut cur_slice: Option<&[RowEntry<'_>]> = None;
    let mut mask_buf = Vec::new();
    let mut step = run.resume(None, 1_000_000, &mut sink).unwrap();
    loop {
        match step {
            Step::Done => break,
            Step::Yield => {
                let inp = cur_slice.map(|slice| {
                    let page = RowPage {
                        page_id: fed as u64,
                        entries: slice,
                    };
                    match pre_mask {
                        Some(m) if !slice.is_empty() => ResumeInput::MaskedPage { page, mask: m },
                        _ => ResumeInput::Page(page),
                    }
                });
                step = run.resume(inp, 1_000_000, &mut sink).unwrap();
            }
            Step::NeedPage(_) => {
                pages_asked += 1;
                let slice: &[RowEntry<'_>] = if fed == 0 { entries } else { &[] };
                fed += 1;
                cur_slice = Some(slice);
                let page = RowPage {
                    page_id: fed as u64,
                    entries: slice,
                };
                let inp = match pre_mask {
                    Some(m) if !slice.is_empty() => ResumeInput::MaskedPage { page, mask: m },
                    _ => ResumeInput::Page(page),
                };
                step = run.resume(Some(inp), 1_000_000, &mut sink).unwrap();
            }
            Step::NeedAccessMask(req) => {
                masks_asked += 1;
                let ids = run.pending_access_ids();
                assert_eq!(ids.len(), req.row_count);
                mask_buf.clear();
                mask_buf.resize(ids.len().div_ceil(64), 0);
                for (i, &id) in ids.iter().enumerate() {
                    if allow(id) {
                        mask_buf[i / 64] |= 1u64 << (i % 64);
                    }
                }
                step = run
                    .resume(
                        Some(ResumeInput::AccessMask(&mask_buf)),
                        1_000_000,
                        &mut sink,
                    )
                    .unwrap();
            }
            other => panic!("unexpected step: {other:?}"),
        }
    }
    run.recycle_into(&mut ws);
    (sink.rows, pages_asked, masks_asked)
}

/// P0.1: Sparse packing before a blocking sink (`Sort`) must detect >12-byte strings inside
/// `List<String>` columns so the pack flushes before the stage arena resets.
#[test]
fn sparse_packing_preserves_long_strings_inside_list_columns() {
    let (catalog, layouts, _) = build_scan_env();
    let engine = make_engine(
        catalog,
        layouts,
        Some(ExecutionKnobs {
            chunk_cap: 8,
            ..ExecutionKnobs::default()
        }),
    );

    let plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Sort {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::KeptInput {
                    schema: vec![DataType::Int64, DataType::List(Box::new(DataType::String))],
                }),
                id_col: 0,
            }),
            keys: vec![SortKeySpec {
                expr: Expr::Column(0),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsLast,
            }],
            prefix_sorted_len: 0,
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let mut ws = engine.workspace();
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
    run.set_access_mode(AccessGateMode::Filter).unwrap();

    let rows: Vec<Vec<ScalarValue>> = (0..16i64)
        .map(|i| {
            let s = format!("long_item_{i:02}!");
            assert_eq!(s.len(), 13);
            vec![
                ScalarValue::Int64(i),
                ScalarValue::List(vec![ScalarValue::String(s)]),
            ]
        })
        .collect();

    let mut sink = MemoryRowSink::new();
    let mut fed = false;
    let mut step = run.resume(None, 1_000_000, &mut sink).unwrap();
    loop {
        match step {
            Step::Done => break,
            Step::Yield => step = run.resume(None, 1_000_000, &mut sink).unwrap(),
            Step::NeedPage(_) => {
                let batch = if !fed {
                    fed = true;
                    rows.clone()
                } else {
                    Vec::new()
                };
                step = run
                    .resume(
                        Some(ResumeInput::DecodedRows {
                            rows: batch,
                            eof: true,
                        }),
                        1_000_000,
                        &mut sink,
                    )
                    .unwrap();
            }
            Step::NeedAccessMask(req) => {
                assert_eq!(req.row_count, 8);
                // Keep only the first row of each 8-row chunk (row 0 and row 8).
                step = run
                    .resume(Some(ResumeInput::AccessMask(&[1u64])), 1_000_000, &mut sink)
                    .unwrap();
            }
            other => panic!("unexpected step: {other:?}"),
        }
    }
    run.recycle_into(&mut ws);

    assert_eq!(sink.rows.len(), 2);
    assert_eq!(
        sink.rows[0],
        vec![
            ScalarValue::Int64(0),
            ScalarValue::List(vec![ScalarValue::String("long_item_00!".to_owned())]),
        ]
    );
    assert_eq!(
        sink.rows[1],
        vec![
            ScalarValue::Int64(8),
            ScalarValue::List(vec![ScalarValue::String("long_item_08!".to_owned())]),
        ]
    );
}

/// P0.2: Stacked `Limit` stages must keep independent `(seen, emitted)` counters.
#[test]
fn stacked_limit_stages_keep_independent_counters() {
    let (catalog, layouts, spec) = build_scan_env();
    let engine = make_engine(catalog, layouts, None);

    let raw = encode_val_label_rows(
        &spec,
        &[
            (Some(0), "a"),
            (Some(10), "b"),
            (Some(20), "c"),
            (Some(30), "d"),
            (Some(40), "e"),
        ],
    );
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

    // Case 1: Scan -> Limit(2) -> AccessGate(_version != 1) -> Limit(1) => [10], not [].
    let plan1 = PlanSpec {
        param_types: vec![
            DataType::Int64,
            DataType::Int64,
            DataType::Int64,
            DataType::Int64,
        ],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Limit {
                input: Box::new(PlanNode::AccessGate {
                    input: Box::new(PlanNode::Limit {
                        input: Box::new(PlanNode::Scan {
                            collection: CollectionId(1),
                            projection: vec![FieldId(0)],
                            reverse: false,
                            include_meta: true,
                        }),
                        limit_param: 0,
                        offset_param: 1,
                    }),
                    id_col: 3,
                }),
                limit_param: 2,
                offset_param: 3,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let params1 = [
        ParamValue::Int64(2),
        ParamValue::Int64(0),
        ParamValue::Int64(1),
        ParamValue::Int64(0),
    ];
    let (rows1, _, _) = drive_scan(
        &engine,
        &plan1,
        &params1,
        &entries,
        None,
        AccessGateMode::Filter,
        |sid| sid != 1,
    );
    assert_eq!(ints(&rows1), vec![10]);

    // Case 2: Limit(10, offset=2, Limit(5, offset=0, Scan)) => 3 rows ([20, 30, 40]), not 5.
    let plan2 = PlanSpec {
        param_types: vec![
            DataType::Int64,
            DataType::Int64,
            DataType::Int64,
            DataType::Int64,
        ],
        root: PlanNode::Limit {
            input: Box::new(PlanNode::Limit {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0)],
                    reverse: false,
                    include_meta: false,
                }),
                limit_param: 0,
                offset_param: 1,
            }),
            limit_param: 2,
            offset_param: 3,
        },
    };
    let params2 = [
        ParamValue::Int64(5),
        ParamValue::Int64(0),
        ParamValue::Int64(10),
        ParamValue::Int64(2),
    ];
    let (rows2, _, _) = drive_scan(
        &engine,
        &plan2,
        &params2,
        &entries,
        None,
        AccessGateMode::Filter,
        |_| true,
    );
    assert_eq!(ints(&rows2), vec![20, 30, 40]);
}

/// Finding 5: `Unnest` over one chunk producing more than `u16::MAX` elements must stream
/// bounded chunks and return every element without refusing.
#[test]
fn unnest_fanout_past_u16_max_returns_every_element() {
    let (catalog, layouts, _) = build_scan_env();
    let engine = make_engine(catalog, layouts, None);

    let plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Unnest {
            input: Box::new(PlanNode::KeptInput {
                schema: vec![DataType::List(Box::new(DataType::Int64))],
            }),
            col_idx: 0,
            mode: UnnestMode::List,
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let mut ws = engine.workspace();
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();

    for per_doc in [63i64, 64, 65] {
        let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
        let mut sink = MemoryRowSink::new();
        let mut docs: Vec<Vec<ScalarValue>> = (0..1_024i64)
            .map(|d| {
                vec![ScalarValue::List(
                    (0..per_doc)
                        .map(|k| ScalarValue::Int64(d * per_doc + k))
                        .collect(),
                )]
            })
            .collect();
        let mut input: Option<ResumeInput<'_>> = None;
        loop {
            match run.resume(input.take(), 1_000_000, &mut sink).unwrap() {
                Step::Done => break,
                Step::Yield => {}
                Step::NeedPage(_) => {
                    input = Some(ResumeInput::DecodedRows {
                        rows: std::mem::take(&mut docs),
                        eof: true,
                    });
                }
                other => panic!("unexpected step {other:?}"),
            }
        }
        run.recycle_into(&mut ws);
        let total = 1_024 * per_doc;
        assert_eq!(sink.rows.len(), total as usize);
        assert_eq!(ints(&sink.rows), (0..total).collect::<Vec<i64>>());
    }
}

/// P1.1: Cross-pipeline `MaskedPage` parity (`Scan -> TopK(3 DESC) -> AccessGate(_version)`)
/// and `AllowAll` consistency across `AccessGate(Sort(Scan))` vs `Sort(AccessGate(Scan))`.
#[test]
fn cross_pipeline_masked_page_parity_and_allow_all_consistency() {
    let (catalog, layouts, spec) = build_scan_env();
    let engine = make_engine(catalog, layouts, None);

    // 5 rows with vals [10, 20, 30, 40, 50] and versions [1, 2, 3, 4, 5].
    // Allow even versions (2, 4 => vals 20, 40). Top 3 DESC are [50, 40, 30] -> wait:
    // if rows are [50 (v=1 denied), 40 (v=2 allowed), 30 (v=3 denied), 20 (v=4 allowed), 10 (v=5 allowed)]:
    // Top 3 DESC = [50, 40, 30]; then AccessGate keeps only [40].
    // Or with vals [10(v1 ok), 20(v2 ok), 30(v3 deny), 40(v4 ok), 50(v5 deny)]:
    // Top 3 DESC = [50(v5), 40(v4), 30(v3)] -> gate keeps [40]!
    // And with vals [10(v1 deny), 20(v2 ok), 40(v3 ok), 50(v4 deny)]:
    // Top 3 DESC = [50(v4), 40(v3), 20(v2)] -> gate keeps [40, 20]!
    let raw = encode_val_label_rows(
        &spec,
        &[
            (Some(10), "a"),
            (Some(20), "b"),
            (Some(40), "c"),
            (Some(50), "d"),
        ],
    );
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
    let allow = |sid: u64| sid == 2 || sid == 3;
    let mask = [0b0110u64]; // allows entries 1 (v=2, val=20) and 2 (v=3, val=40)

    let topk_plan = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::TopK {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0)],
                        reverse: false,
                        include_meta: true,
                    }),
                    keys: vec![SortKeySpec {
                        expr: Expr::Column(0),
                        dir: SortDir::Desc,
                        nulls: NullOrder::NullsLast,
                    }],
                    limit_param: 0,
                    offset_param: 1,
                }),
                id_col: 3,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let topk_params = [ParamValue::Int64(3), ParamValue::Int64(0)];

    let (plain, _, _) = drive_scan(
        &engine,
        &topk_plan,
        &topk_params,
        &entries,
        None,
        AccessGateMode::Filter,
        allow,
    );
    let (masked, _, _) = drive_scan(
        &engine,
        &topk_plan,
        &topk_params,
        &entries,
        Some(&mask),
        AccessGateMode::Filter,
        allow,
    );
    assert_eq!(ints(&plain), vec![40, 20]);
    assert_eq!(
        ints(&masked),
        vec![40, 20],
        "MaskedPage must defer to downstream TopK->AccessGate"
    );

    // AllowAll + MaskedPage must agree between AccessGate(Sort(Scan)) and Sort(AccessGate(Scan)).
    let gate_above_sort = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Sort {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0)],
                        reverse: false,
                        include_meta: true,
                    }),
                    keys: vec![SortKeySpec {
                        expr: Expr::Column(0),
                        dir: SortDir::Asc,
                        nulls: NullOrder::NullsLast,
                    }],
                    prefix_sorted_len: 0,
                }),
                id_col: 3,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let sort_above_gate = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Sort {
                input: Box::new(PlanNode::AccessGate {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0)],
                        reverse: false,
                        include_meta: true,
                    }),
                    id_col: 3,
                }),
                keys: vec![SortKeySpec {
                    expr: Expr::Column(0),
                    dir: SortDir::Asc,
                    nulls: NullOrder::NullsLast,
                }],
                prefix_sorted_len: 0,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };

    let (above_rows, _, _) = drive_scan(
        &engine,
        &gate_above_sort,
        &[],
        &entries,
        Some(&mask),
        AccessGateMode::AllowAll,
        allow,
    );
    let (below_rows, _, _) = drive_scan(
        &engine,
        &sort_above_gate,
        &[],
        &entries,
        Some(&mask),
        AccessGateMode::AllowAll,
        allow,
    );
    // AllowAll + MaskedPage honors the binding page mask in both plan shapes.
    assert_eq!(ints(&above_rows), vec![20, 40]);
    assert_eq!(ints(&below_rows), vec![20, 40]);
}

/// P1.2: After `Limit` reaches its cap on an owned input, remaining unconsumed rows must not be
/// requeued or evaluated (preventing a trailing divide-by-zero in `Project`).
#[test]
fn owned_input_limit_termination_does_not_requeue_or_eval_trailing_rows() {
    let (catalog, layouts, _) = build_scan_env();
    let engine = make_engine(
        catalog,
        layouts,
        Some(ExecutionKnobs {
            chunk_cap: 1,
            ..ExecutionKnobs::default()
        }),
    );

    let plan = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64, DataType::Int64],
        root: PlanNode::AccessGate {
            input: Box::new(PlanNode::Limit {
                input: Box::new(PlanNode::Project {
                    input: Box::new(PlanNode::KeptInput {
                        schema: vec![DataType::Int64, DataType::Int64],
                    }),
                    exprs: vec![
                        Expr::Column(0),
                        Expr::Call {
                            func: std_func::CHECKED_DIV_I64,
                            args: vec![Expr::Param(2), Expr::Column(1)],
                        },
                    ],
                }),
                limit_param: 0,
                offset_param: 1,
            }),
            id_col: 0,
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let params = [
        ParamValue::Int64(1),
        ParamValue::Int64(0),
        ParamValue::Int64(1),
    ];

    let mut ws = engine.workspace();
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
    run.set_access_mode(AccessGateMode::Filter).unwrap();
    let mut sink = MemoryRowSink::new();
    let mut step = run.resume(None, 1_000_000, &mut sink).unwrap();
    assert!(matches!(step, Step::NeedPage(_)));

    // Row 2 has divisor=0; Limit(1) terminates after Row 1, so Row 2 must never be evaluated.
    step = run
        .resume(
            Some(ResumeInput::DecodedRows {
                rows: vec![
                    vec![ScalarValue::Int64(7), ScalarValue::Int64(1)],
                    vec![ScalarValue::Int64(8), ScalarValue::Int64(0)],
                ],
                eof: true,
            }),
            1_000_000,
            &mut sink,
        )
        .unwrap();
    let Step::NeedAccessMask(req) = step else {
        panic!("expected NeedAccessMask, got {step:?}");
    };
    assert_eq!(req.row_count, 1);
    assert_eq!(run.pending_access_ids(), &[7]);

    step = run
        .resume(Some(ResumeInput::AccessMask(&[1u64])), 1_000_000, &mut sink)
        .unwrap();
    assert!(matches!(step, Step::Done));
    run.recycle_into(&mut ws);

    assert_eq!(
        sink.rows,
        vec![vec![ScalarValue::Int64(7), ScalarValue::Int64(1)]]
    );
}

/// P1.5: Pooled chunk arenas are bound to the engine ledger and trimmed to an aggregate
/// `workspace_retained_bytes` cap across all chunk slots at run end.
#[test]
fn multi_gate_workspace_retained_bytes_enforces_aggregate_ledger_cap() {
    let (catalog, layouts, spec) = build_scan_env();
    let ledger = Arc::new(CappedLedger::new(32 * 1024 * 1024));
    let retained_cap = 64 * 1024usize;
    let engine = Engine::builder()
        .catalog(catalog)
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(layouts)
        .ledger(Arc::clone(&ledger) as Arc<dyn Ledger>)
        .workspace_retained_bytes(retained_cap)
        .cache(
            CacheConfig::memory()
                .max_memory(8 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();

    let big_label = "x".repeat(400);
    let rows_data: Vec<(Option<i64>, &str)> =
        (0..512i64).map(|i| (Some(i), big_label.as_str())).collect();
    let raw = encode_val_label_rows(&spec, &rows_data);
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

    // Two AccessGate stages in one pipeline, each compacting >12-byte strings into its own arena.
    let plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::AccessGate {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1)],
                    reverse: false,
                    include_meta: true,
                }),
                id_col: 4,
            }),
            id_col: 0,
        },
    };

    let (out, _, masks) = drive_scan(
        &engine,
        &plan,
        &[],
        &entries,
        None,
        AccessGateMode::Filter,
        |_| true,
    );
    assert_eq!(out.len(), 512);
    assert!(masks >= 2);
    // After the run ends and returns its scratch to the workspace, idle pooled arena bytes charged
    // to the ledger must not exceed the aggregate `workspace_retained_bytes` cap.
    let after = ledger.used_bytes();
    assert!(
        after <= retained_cap,
        "ledger retained {after} bytes across multi-gate pools, exceeding aggregate cap {retained_cap}"
    );
}

/// P1.6: `LIMIT 0` (without an earlier `HostStep` or fallible stage) short-circuits before
/// scanning or requesting masks, while still finalizing blocking sinks like `COUNT(*) -> 0`.
#[test]
fn limit_zero_short_circuits_before_scanning_and_preserves_aggregates() {
    let (catalog, layouts, spec) = build_scan_env();
    let engine = make_engine(catalog, layouts, None);

    let raw = encode_val_label_rows(&spec, &[(Some(1), "a"), (Some(2), "b")]);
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

    let scan_gate_lim0 = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Limit {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0)],
                    reverse: false,
                    include_meta: true,
                }),
                id_col: 3,
            }),
            limit_param: 0,
            offset_param: 1,
        },
    };
    let params = [ParamValue::Int64(0), ParamValue::Int64(0)];
    let (rows, pages, masks) = drive_scan(
        &engine,
        &scan_gate_lim0,
        &params,
        &entries,
        None,
        AccessGateMode::Filter,
        |_| true,
    );
    assert!(rows.is_empty());
    assert_eq!(pages, 0, "LIMIT 0 must not request any pages");
    assert_eq!(masks, 0, "LIMIT 0 must not request any access masks");

    // Blocking aggregate COUNT(*) over LIMIT 0 must still emit [0] without scanning.
    let count_over_lim0 = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Aggregate {
            input: Box::new(scan_gate_lim0.root),
            group_by: vec![],
            aggs: vec![AggSpec {
                kind: AggregateKind::Count,
                expr: None,
                filter: None,
            }],
            keep_group_members: false,
        },
    };
    let (agg_rows, agg_pages, agg_masks) = drive_scan(
        &engine,
        &count_over_lim0,
        &params,
        &entries,
        None,
        AccessGateMode::Filter,
        |_| true,
    );
    assert_eq!(ints(&agg_rows), vec![0]);
    assert_eq!(agg_pages, 0);
    assert_eq!(agg_masks, 0);
}

/// P2: `eval_single_doc_with_access` must handle `Unnest` fan-out > 64 rows (multi-word masks)
/// including 65 and 129 rows where only the final word has a bit set.
#[test]
fn eval_single_doc_with_access_handles_unnest_fanout_over_64_rows() {
    let (catalog, layouts, spec) = build_scan_env();
    let engine = make_engine(catalog, layouts, None);

    // Scan(label: String) -> Unnest(Tokens) -> Project(STR_LEN(token)) -> AccessGate(0)
    let plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::AccessGate {
            input: Box::new(PlanNode::Project {
                input: Box::new(PlanNode::Unnest {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(1)],
                        reverse: false,
                        include_meta: false,
                    }),
                    col_idx: 0,
                    mode: UnnestMode::Tokens,
                }),
                exprs: vec![Expr::Call {
                    func: std_func::STR_LEN,
                    args: vec![Expr::Column(0)],
                }],
            }),
            id_col: 0,
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let mut ws = engine.workspace();
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();

    for fanout in [65usize, 129usize] {
        // Distinct token lengths 1..=fanout produce distinct candidate IDs 1..=fanout.
        let text: String = (1..=fanout)
            .map(|len| "a".repeat(len))
            .collect::<Vec<_>>()
            .join(" ");
        let mut bytes = Vec::new();
        LayoutEncoder::encode_row(
            &spec,
            &[
                ScalarValue::Null,
                ScalarValue::String(text),
                ScalarValue::Null,
            ],
            &mut bytes,
        )
        .unwrap();
        let entry = RowEntry {
            key: &[],
            value: &bytes,
            doc_id: None,
            deleted: false,
            version: 1,
        };
        let target = fanout as u64;
        let matched = prep
            .eval_single_doc_with_access(&mut ws, &[], &entry, AccessGateMode::Filter, |req, id| {
                assert_eq!(req.row_count, fanout);
                Ok(id == target)
            })
            .unwrap();
        assert!(
            matched,
            "fanout {fanout} with only final-word id {target} allowed must match"
        );

        let denied = prep
            .eval_single_doc_with_access(&mut ws, &[], &entry, AccessGateMode::Filter, |_, _| {
                Ok(false)
            })
            .unwrap();
        assert!(!denied, "fanout {fanout} with all denied must not match");
    }
}
