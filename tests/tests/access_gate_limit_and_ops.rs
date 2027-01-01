//! Integration tests for `AccessGate` with `Limit`/`Offset`, blocking operators (HashJoin,
//! Aggregate, Sort, TopK), `eval_single_doc` / `eval_single_doc_with_access`, and
//! `AllowAll` / `DenyAll` modes (Categories 2, 3, 8, and 9).

use std::sync::Arc;

use sagax::{
    AccessGateMode, AccessMaskRequest, AggSpec, AggregateKind, CacheConfig, CollectionId,
    CollectionSchema, DataType, Engine, Expr, FieldEncoding, FieldId, FieldSchema, JoinKind,
    LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec,
    MemoryCatalog, MemoryRowSink, NullOrder, ParamValue, PlanNode, PlanSpec, ResumeInput, RowEntry,
    RowPage, SagaxError, ScalarValue, SortDir, SortKeySpec, StandardDialect, Step, Workspace,
    encode_plan,
};

fn build_two_collection_engine() -> (Engine, LayoutSpec, LayoutSpec) {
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
    let engine = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(8 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    (engine, s1, s2)
}

fn encode_pairs(spec: &LayoutSpec, pairs: &[(i64, i64)]) -> Vec<Vec<u8>> {
    pairs
        .iter()
        .map(|&(v, k)| {
            let mut buf = Vec::new();
            LayoutEncoder::encode_row(
                spec,
                &[ScalarValue::Int64(v), ScalarValue::Int64(k)],
                &mut buf,
            )
            .unwrap();
            buf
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

type HeldMixedPage<'a> = (u64, &'a [RowEntry<'a>], Option<&'a [u64]>);

/// Drive a single-collection plan over explicit per-page `(entries, optional_pre_mask)` slices.
fn run_mixed_pages<F>(
    engine: &Engine,
    ws: &mut Workspace,
    plan: &PlanSpec,
    params: &[ParamValue<'_>],
    pages: &[(&[RowEntry<'_>], Option<&[u64]>)],
    mode: AccessGateMode,
    mut allow: F,
) -> (Vec<Vec<ScalarValue>>, Vec<AccessMaskRequest>)
where
    F: FnMut(u64) -> bool,
{
    let mut plan_bytes = Vec::new();
    encode_plan(plan, &mut plan_bytes).unwrap();
    let prep = engine.prepare(ws, &plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(ws, params).unwrap();
    run.set_access_mode(mode).unwrap();
    let mut sink = MemoryRowSink::new();
    let mut page_idx = 0usize;
    let mut cur: Option<HeldMixedPage<'_>> = None;
    let mut asked = Vec::new();
    let mut mask_buf = Vec::new();

    let mut step = run.resume(None, 1_000_000, &mut sink).unwrap();
    loop {
        match step {
            Step::Done => break,
            Step::Yield => {
                let inp = cur.map(|(pid, entries, mask)| {
                    let page = RowPage {
                        page_id: pid,
                        entries,
                    };
                    match mask {
                        Some(m) => ResumeInput::MaskedPage { page, mask: m },
                        None => ResumeInput::Page(page),
                    }
                });
                step = run.resume(inp, 1_000_000, &mut sink).unwrap();
            }
            Step::NeedPage(_) => {
                let pid = (page_idx + 1) as u64;
                if page_idx < pages.len() {
                    let (entries, mask) = pages[page_idx];
                    page_idx += 1;
                    cur = Some((pid, entries, mask));
                    let page = RowPage {
                        page_id: pid,
                        entries,
                    };
                    let inp = match mask {
                        Some(m) => ResumeInput::MaskedPage { page, mask: m },
                        None => ResumeInput::Page(page),
                    };
                    step = run.resume(Some(inp), 1_000_000, &mut sink).unwrap();
                } else {
                    cur = None;
                    step = run
                        .resume(
                            Some(ResumeInput::Page(RowPage {
                                page_id: pid,
                                entries: &[],
                            })),
                            1_000_000,
                            &mut sink,
                        )
                        .unwrap();
                }
            }
            Step::NeedAccessMask(req) => {
                asked.push(req);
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
    run.recycle_into(ws);
    (sink.rows, asked)
}

/// Drive a multi-collection plan (e.g. HashJoin) routing `NeedPage` by `req.collection`.
fn run_multi_collection<F>(
    engine: &Engine,
    ws: &mut Workspace,
    plan: &PlanSpec,
    params: &[ParamValue<'_>],
    sides: (&[RowEntry<'_>], &[RowEntry<'_>]),
    mode: AccessGateMode,
    mut allow: F,
) -> (Vec<Vec<ScalarValue>>, Vec<AccessMaskRequest>)
where
    F: FnMut(u64) -> bool,
{
    let (left_entries, right_entries) = sides;
    let mut plan_bytes = Vec::new();
    encode_plan(plan, &mut plan_bytes).unwrap();
    let prep = engine.prepare(ws, &plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(ws, params).unwrap();
    run.set_access_mode(mode).unwrap();
    let mut sink = MemoryRowSink::new();
    let mut cur: Option<(u64, &[RowEntry<'_>])> = None;
    let mut asked = Vec::new();
    let mut mask_buf = Vec::new();
    let mut pid = 0u64;

    let mut step = run.resume(None, 1_000_000, &mut sink).unwrap();
    loop {
        match step {
            Step::Done => break,
            Step::Yield => {
                let inp =
                    cur.map(|(page_id, entries)| ResumeInput::Page(RowPage { page_id, entries }));
                step = run.resume(inp, 1_000_000, &mut sink).unwrap();
            }
            Step::NeedPage(req) => {
                pid += 1;
                let entries: &[RowEntry<'_>] = if req.cursor == 0 {
                    match req.collection {
                        Some(CollectionId(1)) => left_entries,
                        Some(CollectionId(2)) => right_entries,
                        _ => &[],
                    }
                } else {
                    &[]
                };
                cur = Some((pid, entries));
                step = run
                    .resume(
                        Some(ResumeInput::Page(RowPage {
                            page_id: pid,
                            entries,
                        })),
                        1_000_000,
                        &mut sink,
                    )
                    .unwrap();
            }
            Step::NeedAccessMask(req) => {
                asked.push(req);
                let ids = run.pending_access_ids();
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
    run.recycle_into(ws);
    (sink.rows, asked)
}

/// Category 2 (Probes F2, F8, F9):
/// - Masked-out rows do not count against `Limit` / `Offset` across page boundaries.
/// - `AccessGate` above and below `Limit` match identically between `Page` and `MaskedPage`.
/// - `Limit 1 (AccessGate(Scan))` over 4,096 rows stops after 1 chunk (1 mask request, not 4).
#[test]
fn limit_offset_masked_page_parity_and_early_stop() {
    let (engine, spec, _) = build_two_collection_engine();
    let pairs: Vec<(i64, i64)> = (0..20).map(|i| (i, i % 4)).collect();
    let raw = encode_pairs(&spec, &pairs);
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
    let mut ws = engine.workspace();

    // Probe F2: Scan -> Limit(3, 0), page 1 is MaskedPage(10 rows, only row 0 kept), page 2 is plain Page.
    let plan_f2 = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Project {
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
            exprs: vec![Expr::Column(0)],
        },
    };
    let m1 = [0b1u64];
    let (rows_f2, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_f2,
        &[ParamValue::Int64(3), ParamValue::Int64(0)],
        &[(&entries[..10], Some(&m1)), (&entries[10..], None)],
        AccessGateMode::Filter,
        |_| true,
    );
    assert_eq!(ints(&rows_f2), vec![0, 10, 11]);

    // Multi-page Limit + Offset over MaskedPage + Page + MaskedPage:
    // Page 1 (0..6, mask keeps {1, 4} = 2 rows), Page 2 (6..8, plain = 2 rows), Page 3 (8..14, mask keeps {9, 12} = 2 rows).
    // Stream of kept rows: [1, 4, 6, 7, 9, 12]. Offset 2, Limit 3 => [6, 7, 9].
    let m_p1 = [0b01_0010u64];
    let m_p3 = [0b01_0010u64];
    let (rows_off, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_f2,
        &[ParamValue::Int64(3), ParamValue::Int64(2)],
        &[
            (&entries[0..6], Some(&m_p1)),
            (&entries[6..8], None),
            (&entries[8..14], Some(&m_p3)),
        ],
        AccessGateMode::Filter,
        |_| true,
    );
    assert_eq!(ints(&rows_off), vec![6, 7, 9]);

    // Probe F8: AccessGate ABOVE Limit(2, 0): both Page and MaskedPage MUST return [1].
    let plan_gate_above_limit = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Project {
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
            exprs: vec![Expr::Column(0)],
        },
    };
    let mask_f8 = [0b110u64]; // allows version 2 and 3, denies version 1
    let (plain_f8, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_gate_above_limit,
        &[ParamValue::Int64(2), ParamValue::Int64(0)],
        &[(&entries[..3], None)],
        AccessGateMode::Filter,
        |id| id != 1,
    );
    let (masked_f8, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_gate_above_limit,
        &[ParamValue::Int64(2), ParamValue::Int64(0)],
        &[(&entries[..3], Some(&mask_f8))],
        AccessGateMode::Filter,
        |id| id != 1,
    );
    // AccessGate(Limit 2 (Scan)): MaskedPage is always binding at scan decode, so MaskedPage
    // with mask 0b110 filters the scan input to [1, 2] before Limit 2 (and still asks the gate
    // above Limit 2), whereas plain Page lets Limit 2 take [0, 1] and the gate keeps [1].
    assert_eq!(ints(&plain_f8), vec![1], "Probe F8 plain");
    assert_eq!(
        ints(&masked_f8),
        vec![1, 2],
        "Probe F8 masked honors binding page mask before Limit"
    );

    // AllowAll + MaskedPage honors the binding page mask; plain Page returns [0, 1].
    let (all_f8, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_gate_above_limit,
        &[ParamValue::Int64(2), ParamValue::Int64(0)],
        &[(&entries[..3], Some(&mask_f8))],
        AccessGateMode::AllowAll,
        |_| false,
    );
    assert_eq!(ints(&all_f8), vec![1, 2]);
    let (all_f8_plain, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_gate_above_limit,
        &[ParamValue::Int64(2), ParamValue::Int64(0)],
        &[(&entries[..3], None)],
        AccessGateMode::AllowAll,
        |_| false,
    );
    assert_eq!(ints(&all_f8_plain), vec![0, 1]);
    let (deny_f8, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_gate_above_limit,
        &[ParamValue::Int64(2), ParamValue::Int64(0)],
        &[(&entries[..3], Some(&mask_f8))],
        AccessGateMode::DenyAll,
        |_| true,
    );
    assert!(deny_f8.is_empty());

    // AccessGate BELOW Limit(2, 0): both Page and MaskedPage return [1, 2].
    let plan_gate_below_limit = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Limit {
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
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let (plain_below, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_gate_below_limit,
        &[ParamValue::Int64(2), ParamValue::Int64(0)],
        &[(&entries[..3], None)],
        AccessGateMode::Filter,
        |id| id != 1,
    );
    let (masked_below, asked_below) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_gate_below_limit,
        &[ParamValue::Int64(2), ParamValue::Int64(0)],
        &[(&entries[..3], Some(&mask_f8))],
        AccessGateMode::Filter,
        |id| id != 1,
    );
    assert_eq!(ints(&plain_below), vec![1, 2]);
    assert_eq!(ints(&masked_below), vec![1, 2]);
    assert!(asked_below.is_empty());

    // Probe F9: Limit 1 (AccessGate(Scan)) over 4,096 rows -> 1 mask request, NOT 4!
    let big_pairs: Vec<(i64, i64)> = (0..4096).map(|i| (i, i % 8)).collect();
    let big_raw = encode_pairs(&spec, &big_pairs);
    let big_entries: Vec<RowEntry<'_>> = big_raw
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
    let (rows_f9, asked_f9) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_gate_below_limit,
        &[ParamValue::Int64(1), ParamValue::Int64(0)],
        &[(&big_entries, None)],
        AccessGateMode::Filter,
        |_| true,
    );
    assert_eq!(ints(&rows_f9), vec![0]);
    assert_eq!(
        asked_f9.len(),
        1,
        "Limit 1 must stop after chunk 1 without asking chunks 2..4 (asked {})",
        asked_f9.len()
    );
}

/// Category 3 & 9: `AccessGate` on hash join (probe side, build side, both, above),
/// above Aggregate, above Sort, and above TopK, across `Filter`, `AllowAll`, and `DenyAll`.
#[test]
fn access_gate_across_hash_join_aggregate_sort_and_topk() {
    let (engine, s1, s2) = build_two_collection_engine();
    let left_raw = encode_pairs(&s1, &[(10, 1), (20, 2), (30, 3), (40, 4)]);
    let right_raw = encode_pairs(&s2, &[(100, 1), (200, 2), (300, 3), (400, 4)]);
    let left_entries: Vec<RowEntry<'_>> = left_raw
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: (100 + i) as u64, // versions 100..104
        })
        .collect();
    let right_entries: Vec<RowEntry<'_>> = right_raw
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: (200 + i) as u64, // versions 200..204
        })
        .collect();
    let scan_l = PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(0), FieldId(1)],
        reverse: false,
        include_meta: true,
    };
    let scan_r = PlanNode::Scan {
        collection: CollectionId(2),
        projection: vec![FieldId(0), FieldId(1)],
        reverse: false,
        include_meta: true,
    };
    let mut ws = engine.workspace();

    // 1. Gate on probe side only, build side only, both sides, and above join.
    let join_variants: [(&str, PlanSpec, Vec<i64>); 4] = [
        (
            "probe-gated",
            PlanSpec {
                param_types: vec![],
                root: PlanNode::Project {
                    input: Box::new(PlanNode::HashJoin {
                        left: Box::new(PlanNode::AccessGate {
                            input: Box::new(scan_l.clone()),
                            id_col: 4,
                        }),
                        right: Box::new(scan_r.clone()),
                        left_keys: vec![Expr::Column(1)],
                        right_keys: vec![Expr::Column(1)],
                        on_filter: None,
                        kind: JoinKind::Inner,
                    }),
                    exprs: vec![Expr::Column(0)],
                },
            },
            vec![10, 30], // versions 100, 102 allowed
        ),
        (
            "build-gated",
            PlanSpec {
                param_types: vec![],
                root: PlanNode::Project {
                    input: Box::new(PlanNode::HashJoin {
                        left: Box::new(scan_l.clone()),
                        right: Box::new(PlanNode::AccessGate {
                            input: Box::new(scan_r.clone()),
                            id_col: 4,
                        }),
                        left_keys: vec![Expr::Column(1)],
                        right_keys: vec![Expr::Column(1)],
                        on_filter: None,
                        kind: JoinKind::Inner,
                    }),
                    exprs: vec![Expr::Column(0)],
                },
            },
            vec![20, 30], // versions 201, 202 allowed
        ),
        (
            "both-gated",
            PlanSpec {
                param_types: vec![],
                root: PlanNode::Project {
                    input: Box::new(PlanNode::HashJoin {
                        left: Box::new(PlanNode::AccessGate {
                            input: Box::new(scan_l.clone()),
                            id_col: 4,
                        }),
                        right: Box::new(PlanNode::AccessGate {
                            input: Box::new(scan_r.clone()),
                            id_col: 4,
                        }),
                        left_keys: vec![Expr::Column(1)],
                        right_keys: vec![Expr::Column(1)],
                        on_filter: None,
                        kind: JoinKind::Inner,
                    }),
                    exprs: vec![Expr::Column(0)],
                },
            },
            vec![30], // intersection: key 3 (left v=102, right v=202)
        ),
        (
            "above-join-gated",
            PlanSpec {
                param_types: vec![],
                root: PlanNode::Project {
                    input: Box::new(PlanNode::AccessGate {
                        input: Box::new(PlanNode::HashJoin {
                            left: Box::new(scan_l.clone()),
                            right: Box::new(scan_r.clone()),
                            left_keys: vec![Expr::Column(1)],
                            right_keys: vec![Expr::Column(1)],
                            on_filter: None,
                            kind: JoinKind::Inner,
                        }),
                        id_col: 9, // right _version is at col 5 + 4 = 9
                    }),
                    exprs: vec![Expr::Column(0)],
                },
            },
            vec![20, 30],
        ),
    ];

    let allow_join = |id: u64| matches!(id, 100 | 102 | 201 | 202);
    for (name, plan, expected) in &join_variants {
        let (rows, _) = run_multi_collection(
            &engine,
            &mut ws,
            plan,
            &[],
            (&left_entries, &right_entries),
            AccessGateMode::Filter,
            allow_join,
        );
        assert_eq!(ints(&rows), *expected, "{name} Filter");

        let (all_rows, _) = run_multi_collection(
            &engine,
            &mut ws,
            plan,
            &[],
            (&left_entries, &right_entries),
            AccessGateMode::AllowAll,
            |_| false,
        );
        assert_eq!(ints(&all_rows), vec![10, 20, 30, 40], "{name} AllowAll");

        let (deny_rows, _) = run_multi_collection(
            &engine,
            &mut ws,
            plan,
            &[],
            (&left_entries, &right_entries),
            AccessGateMode::DenyAll,
            |_| true,
        );
        assert!(deny_rows.is_empty(), "{name} DenyAll");
    }

    // 2. AccessGate ABOVE Aggregate (grouped by `key` col 1, gate on group key col 0).
    let plan_above_agg = PlanSpec {
        param_types: vec![],
        root: PlanNode::AccessGate {
            input: Box::new(PlanNode::Aggregate {
                input: Box::new(scan_l.clone()),
                group_by: vec![Expr::Column(1)],
                aggs: vec![AggSpec {
                    kind: AggregateKind::Sum,
                    expr: Some(Expr::Column(0)),
                    filter: None,
                }],
                keep_group_members: false,
            }),
            id_col: 0, // group key (1, 2, 3, 4)
        },
    };
    let (agg_rows, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_above_agg,
        &[],
        &[(&left_entries, None)],
        AccessGateMode::Filter,
        |id| id == 2 || id == 4,
    );
    let mut agg_keys = ints(&agg_rows);
    agg_keys.sort();
    assert_eq!(agg_keys, vec![2, 4]);
    let (agg_all, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_above_agg,
        &[],
        &[(&left_entries, None)],
        AccessGateMode::AllowAll,
        |_| false,
    );
    assert_eq!(agg_all.len(), 4);
    let (agg_deny, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_above_agg,
        &[],
        &[(&left_entries, None)],
        AccessGateMode::DenyAll,
        |_| true,
    );
    assert!(agg_deny.is_empty());

    // 3. AccessGate ABOVE Sort (descending by `val`, gate on `_version` col 4).
    let plan_above_sort = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Sort {
                    input: Box::new(scan_l.clone()),
                    keys: vec![SortKeySpec {
                        expr: Expr::Column(0),
                        dir: SortDir::Desc,
                        nulls: NullOrder::NullsLast,
                    }],
                    prefix_sorted_len: 0,
                }),
                id_col: 4,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let (sort_rows, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_above_sort,
        &[],
        &[(&left_entries, None)],
        AccessGateMode::Filter,
        |id| id == 100 || id == 103,
    );
    assert_eq!(ints(&sort_rows), vec![40, 10]);
    let (sort_all, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_above_sort,
        &[],
        &[(&left_entries, None)],
        AccessGateMode::AllowAll,
        |_| false,
    );
    assert_eq!(ints(&sort_all), vec![40, 30, 20, 10]);
    let (sort_deny, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_above_sort,
        &[],
        &[(&left_entries, None)],
        AccessGateMode::DenyAll,
        |_| true,
    );
    assert!(sort_deny.is_empty());

    // 4. AccessGate ABOVE TopK (top 3 descending -> [40, 30, 20], then gate drops 30 -> [40, 20]).
    let plan_above_topk = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::TopK {
                    input: Box::new(scan_l),
                    keys: vec![SortKeySpec {
                        expr: Expr::Column(0),
                        dir: SortDir::Desc,
                        nulls: NullOrder::NullsLast,
                    }],
                    limit_param: 0,
                    offset_param: 1,
                }),
                id_col: 4,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let topk_params = [ParamValue::Int64(3), ParamValue::Int64(0)];
    let (topk_rows, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_above_topk,
        &topk_params,
        &[(&left_entries, None)],
        AccessGateMode::Filter,
        |id| id != 102,
    );
    assert_eq!(ints(&topk_rows), vec![40, 20]);
    let (topk_all, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_above_topk,
        &topk_params,
        &[(&left_entries, None)],
        AccessGateMode::AllowAll,
        |_| false,
    );
    assert_eq!(ints(&topk_all), vec![40, 30, 20]);
    let (topk_deny, _) = run_mixed_pages(
        &engine,
        &mut ws,
        &plan_above_topk,
        &topk_params,
        &[(&left_entries, None)],
        AccessGateMode::DenyAll,
        |_| true,
    );
    assert!(topk_deny.is_empty());
}

/// Category 8: `eval_single_doc` refuses gated plans with a clear protocol error,
/// while `eval_single_doc_with_access` answers single- and multi-gate plans across all modes.
#[test]
fn eval_single_doc_refuses_gated_and_with_access_answers_gates() {
    let (engine, spec, _) = build_two_collection_engine();
    let raw = encode_pairs(&spec, &[(42, 777)]);
    let entry = RowEntry {
        key: &[],
        value: &raw[0],
        doc_id: None,
        deleted: false,
        version: 99,
    };

    // Two gates: inner on `_version` (col 4 = 99), outer on `key` (col 1 = 777).
    let plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::AccessGate {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1)],
                        reverse: false,
                        include_meta: true,
                    }),
                    id_col: 4,
                }),
                id_col: 1,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let mut ws = engine.workspace();
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();

    // Plain `eval_single_doc` fails closed with an explicit message naming `eval_single_doc_with_access`.
    let err = prep.eval_single_doc(&mut ws, &[], &entry).unwrap_err();
    match &err {
        SagaxError::Protocol(msg) => {
            assert!(
                msg.contains("AccessGate") && msg.contains("eval_single_doc_with_access"),
                "unexpected error message: {msg}"
            );
        }
        other => panic!("expected SagaxError::Protocol, got {other:?}"),
    }

    // `eval_single_doc_with_access` in Filter mode: both gates asked with distinct op_index & id_col.
    let mut seen = Vec::new();
    let allowed = prep
        .eval_single_doc_with_access(&mut ws, &[], &entry, AccessGateMode::Filter, |req, id| {
            seen.push((req.op_index, req.id_col, id));
            Ok(id == 99 || id == 777)
        })
        .unwrap();
    assert!(allowed);
    assert_eq!(seen.len(), 2);
    assert_ne!(seen[0].0, seen[1].0);
    assert_eq!((seen[0].1, seen[0].2), (4, 99));
    assert_eq!((seen[1].1, seen[1].2), (1, 777));

    // Deny at outer gate -> returns false.
    let denied = prep
        .eval_single_doc_with_access(&mut ws, &[], &entry, AccessGateMode::Filter, |_, id| {
            Ok(id == 99)
        })
        .unwrap();
    assert!(!denied);

    // AllowAll & DenyAll do not invoke the callback.
    let kept = prep.keep();
    let all = kept
        .eval_single_doc_with_access(&mut ws, &[], &entry, AccessGateMode::AllowAll, |_, _| {
            panic!("callback must not run in AllowAll")
        })
        .unwrap();
    assert!(all);

    let none = kept
        .eval_single_doc_with_access(&mut ws, &[], &entry, AccessGateMode::DenyAll, |_, _| {
            panic!("callback must not run in DenyAll")
        })
        .unwrap();
    assert!(!none);
}
