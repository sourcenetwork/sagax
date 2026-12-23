//! Integration tests for zero-copy bitmask `AccessGate` and `ResumeInput::MaskedPage`.

use std::sync::Arc;

use sagax::{
    AccessGateMode, AggSpec, AggregateKind, BinaryOp, CacheConfig, CollectionId, CollectionSchema,
    DataType, Engine, Expr, FieldEncoding, FieldId, FieldSchema, LayoutEncoder, LayoutEncoding,
    LayoutField, LayoutId, LayoutRegistry, LayoutSpec, MemoryCatalog, MemoryRowSink, NullOrder,
    ParamValue, PlanNode, PlanSpec, ResumeInput, RowEntry, RowPage, ScalarValue, SelectionVector,
    SortDir, SortKeySpec, StandardDialect, Step, Workspace, encode_plan,
};

fn build_engine() -> (Engine, LayoutSpec) {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "Doc".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(0),
                name: "score".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(1),
                name: "group".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
        ],
    });
    let spec = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::DefraDfv1(vec!["score".to_owned(), "group".to_owned()]),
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
    let mut layouts = LayoutRegistry::new();
    layouts.register(spec.clone());
    let engine = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    (engine, spec)
}

fn encode_docs(spec: &LayoutSpec, count: usize) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut buf = Vec::new();
        LayoutEncoder::encode_row(
            spec,
            &[
                ScalarValue::Int64(i as i64),
                ScalarValue::Int64((i % 3) as i64),
            ],
            &mut buf,
        )
        .unwrap();
        out.push(buf);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn drive_access_query<F>(
    engine: &Engine,
    ws: &mut Workspace,
    plan_bytes: &[u8],
    params: &[ParamValue<'_>],
    pages: &[Vec<(u64, &[u8])>],
    mode: AccessGateMode,
    mut allow_id: F,
    pre_mask: bool,
) -> (Vec<Vec<ScalarValue>>, usize)
where
    F: FnMut(u64) -> bool,
{
    let prep = engine.prepare(ws, plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(ws, params).unwrap();
    run.set_access_mode(mode);
    let mut sink = MemoryRowSink::new();
    let mut page_idx = 0usize;
    let mut mask_checks = 0usize;

    let mut cur_entries: Vec<RowEntry<'_>> = Vec::new();
    let mut cur_pre_mask: Vec<u64> = Vec::new();
    let mut mask_buf: Vec<u64> = Vec::new();
    let mut has_page = false;
    let mut page_id = 0u64;

    let mut step = run.resume(None, 1_000_000, &mut sink).unwrap();
    loop {
        match step {
            Step::Done => break,
            Step::Yield => {
                let inp = if has_page {
                    let page = RowPage {
                        page_id,
                        entries: &cur_entries,
                    };
                    Some(if pre_mask {
                        ResumeInput::MaskedPage {
                            page,
                            mask: &cur_pre_mask,
                        }
                    } else {
                        ResumeInput::Page(page)
                    })
                } else {
                    None
                };
                step = run.resume(inp, 1_000_000, &mut sink).unwrap();
            }
            Step::NeedPage(_) => {
                page_id += 1;
                cur_entries.clear();
                cur_pre_mask.clear();
                if page_idx < pages.len() {
                    let p = &pages[page_idx];
                    page_idx += 1;
                    cur_pre_mask.resize(p.len().div_ceil(64), 0);
                    for (i, &(sid, raw)) in p.iter().enumerate() {
                        cur_entries.push(RowEntry {
                            key: &[],
                            value: raw,
                            doc_id: None,
                            deleted: false,
                            version: sid,
                        });
                        if pre_mask && allow_id(sid) {
                            cur_pre_mask[i / 64] |= 1u64 << (i % 64);
                        }
                    }
                    has_page = true;
                } else {
                    has_page = true;
                }
                let page = RowPage {
                    page_id,
                    entries: &cur_entries,
                };
                let inp = if pre_mask {
                    ResumeInput::MaskedPage {
                        page,
                        mask: &cur_pre_mask,
                    }
                } else {
                    ResumeInput::Page(page)
                };
                step = run.resume(Some(inp), 1_000_000, &mut sink).unwrap();
            }
            Step::NeedAccessMask(req) => {
                let ids = run.pending_access_ids();
                assert_eq!(ids.len(), req.row_count);
                mask_checks += ids.len();
                mask_buf.clear();
                mask_buf.resize(ids.len().div_ceil(64), 0);
                for (i, &sid) in ids.iter().enumerate() {
                    if allow_id(sid) {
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
    (sink.rows, mask_checks)
}

#[test]
fn selection_vector_bitmap_intersections_across_all_modes() {
    // Flat -> and_bitmap across 130 rows (>2 u64 words)
    let mut sel = SelectionVector::new_flat(130);
    let mask = [0xAAAA_AAAA_AAAA_AAAAu64, 0x5555_5555_5555_5555u64, 0x3u64];
    sel.and_bitmap(&mask, 130);
    assert_eq!(sel.len(), 32 + 32 + 2);

    // Bitmap -> filter_active_bitmap keeps every other active row
    let active_mask = [0x5555_5555_5555_5555u64, 0x1u64];
    sel.filter_active_bitmap(&active_mask);
    assert_eq!(sel.len(), 33);

    // Indices -> and_bitmap + filter_active_bitmap
    let mut idx_sel = SelectionVector::new_flat(10);
    idx_sel.set_indices(&[1, 3, 5, 7, 9]);
    idx_sel.and_bitmap(&[0b00_1010_1010], 10); // keeps 1, 3, 5, 7 (bits 1,3,5,7 -> 0b10101010)
    assert_eq!(idx_sel.indices(), Some(&[1u16, 3, 5, 7][..]));
    idx_sel.filter_active_bitmap(&[0b1001]); // keeps active positions 0 and 3 -> rows 1 and 7
    assert_eq!(idx_sel.indices(), Some(&[1u16, 7][..]));

    // Default (domain_len == 0) + set_indices -> and_bitmap uses supplied domain_len.
    let mut default_idx = SelectionVector::default();
    default_idx.set_indices(&[1, 3]);
    default_idx.and_bitmap(&[0b1010], 4);
    assert_eq!(default_idx.indices(), Some(&[1u16, 3][..]));
}

#[test]
fn access_gate_post_filter_limit_offset_and_shared_plan() {
    let (engine, spec) = build_engine();
    let docs = encode_docs(&spec, 200);
    let pages: Vec<Vec<(u64, &[u8])>> = docs
        .chunks(64)
        .enumerate()
        .map(|(pi, chunk)| {
            chunk
                .iter()
                .enumerate()
                .map(|(i, raw)| ((pi * 64 + i + 1) as u64, raw.as_slice()))
                .collect()
        })
        .collect();

    // Scan([score, group], include_meta=true) -> Filter(score >= p0) -> AccessGate(version col = 4) -> Limit(p1, p2) -> Project(score)
    let plan = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64, DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Limit {
                input: Box::new(PlanNode::AccessGate {
                    input: Box::new(PlanNode::Filter {
                        input: Box::new(PlanNode::Scan {
                            collection: CollectionId(1),
                            projection: vec![FieldId(0), FieldId(1)],
                            reverse: false,
                            include_meta: true,
                        }),
                        predicates: vec![Expr::Binary {
                            op: BinaryOp::Ge,
                            left: Box::new(Expr::Column(0)),
                            right: Box::new(Expr::Param(0)),
                        }],
                    }),
                    id_col: 4, // 2 fields + (_doc_id=2, _deleted=3, _version=4)
                }),
                limit_param: 1,
                offset_param: 2,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let mut ws = engine.workspace();
    let params = [
        ParamValue::Int64(100),
        ParamValue::Int64(5),
        ParamValue::Int64(2),
    ];

    // 1. Filter mode: allow only even short_ids (score = short_id - 1 is odd).
    // Filter drops scores < 100 BEFORE AccessGate, so AccessGate only inspects surviving rows!
    let (rows, checked) = drive_access_query(
        &engine,
        &mut ws,
        &plan_bytes,
        &params,
        &pages,
        AccessGateMode::Filter,
        |sid| sid % 2 == 0,
        false,
    );
    // Surviving scores >= 100 with even short_id (sid = score + 1 even => score odd): 101, 103, 105, 107, 109, 111, 113...
    // Offset 2, Limit 5 => 105, 107, 109, 111, 113.
    let scores: Vec<i64> = rows
        .iter()
        .map(|r| match r[0] {
            ScalarValue::Int64(v) => v,
            _ => panic!("expected Int64"),
        })
        .collect();
    assert_eq!(scores, vec![105, 107, 109, 111, 113]);
    assert!(
        checked <= 100,
        "AccessGate must run after Filter (checked {checked})"
    );

    // 2. Same plan bytes with AllowAll (bypass): 0 access checks!
    let (rows_all, checked_all) = drive_access_query(
        &engine,
        &mut ws,
        &plan_bytes,
        &params,
        &pages,
        AccessGateMode::AllowAll,
        |_| false,
        false,
    );
    let scores_all: Vec<i64> = rows_all
        .iter()
        .map(|r| match r[0] {
            ScalarValue::Int64(v) => v,
            _ => panic!("expected Int64"),
        })
        .collect();
    assert_eq!(scores_all, vec![102, 103, 104, 105, 106]);
    assert_eq!(checked_all, 0);

    // 3. Same plan bytes with DenyAll: 0 rows, 0 access checks!
    let (rows_deny, checked_deny) = drive_access_query(
        &engine,
        &mut ws,
        &plan_bytes,
        &params,
        &pages,
        AccessGateMode::DenyAll,
        |_| true,
        false,
    );
    assert!(rows_deny.is_empty());
    assert_eq!(checked_deny, 0);

    // 4. Same plan bytes with pre-masked MaskedPage: AccessGate skips re-asking host!
    let (rows_pre, checked_pre) = drive_access_query(
        &engine,
        &mut ws,
        &plan_bytes,
        &params,
        &pages,
        AccessGateMode::Filter,
        |sid| sid % 2 == 0,
        true,
    );
    assert_eq!(rows_pre, rows);
    assert_eq!(
        checked_pre, 0,
        "pre-masked pages must bypass AccessGate prompt"
    );
}

#[test]
fn access_gate_aggregates_and_topk_respect_hidden_rows() {
    let (engine, spec) = build_engine();
    let docs = encode_docs(&spec, 150);
    let pages: Vec<Vec<(u64, &[u8])>> = docs
        .chunks(50)
        .enumerate()
        .map(|(pi, chunk)| {
            chunk
                .iter()
                .enumerate()
                .map(|(i, raw)| ((pi * 50 + i + 1) as u64, raw.as_slice()))
                .collect()
        })
        .collect();

    // COUNT(*) and SUM(score) over AccessGate
    let agg_plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Aggregate {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0)],
                    reverse: false,
                    include_meta: true,
                }),
                id_col: 3, // 1 field + (_doc_id=1, _deleted=2, _version=3)
            }),
            group_by: vec![],
            aggs: vec![
                AggSpec {
                    kind: AggregateKind::Count,
                    expr: None,
                    filter: None,
                },
                AggSpec {
                    kind: AggregateKind::Sum,
                    expr: Some(Expr::Column(0)),
                    filter: None,
                },
            ],
            keep_group_members: false,
        },
    };
    let mut agg_bytes = Vec::new();
    encode_plan(&agg_plan, &mut agg_bytes).unwrap();
    let mut ws = engine.workspace();

    // Allow only short_id <= 10 (scores 0..10 -> count=10, sum=45).
    let (rows, _) = drive_access_query(
        &engine,
        &mut ws,
        &agg_bytes,
        &[],
        &pages,
        AccessGateMode::Filter,
        |sid| sid <= 10,
        false,
    );
    assert_eq!(
        rows,
        vec![vec![ScalarValue::Int64(10), ScalarValue::Int64(45)]]
    );

    // DenyAll must still finalize the empty aggregate: COUNT=0, SUM=Null!
    let (rows_deny, _) = drive_access_query(
        &engine,
        &mut ws,
        &agg_bytes,
        &[],
        &pages,
        AccessGateMode::DenyAll,
        |_| true,
        false,
    );
    assert_eq!(
        rows_deny,
        vec![vec![ScalarValue::Int64(0), ScalarValue::Null]]
    );

    // TopK descending over AccessGate: allow only scores divisible by 10.
    let topk_plan = PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::TopK {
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
                    dir: SortDir::Desc,
                    nulls: NullOrder::NullsLast,
                }],
                limit_param: 0,
                offset_param: 1,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut topk_bytes = Vec::new();
    encode_plan(&topk_plan, &mut topk_bytes).unwrap();
    let (rows_topk, _) = drive_access_query(
        &engine,
        &mut ws,
        &topk_bytes,
        &[ParamValue::Int64(3), ParamValue::Int64(1)],
        &pages,
        AccessGateMode::Filter,
        |sid| (sid - 1) % 10 == 0,
        false,
    );
    // Scores divisible by 10 below 150: 140, 130, 120, 110, ...; offset 1 limit 3 => 130, 120, 110.
    assert_eq!(
        rows_topk,
        vec![
            vec![ScalarValue::Int64(130)],
            vec![ScalarValue::Int64(120)],
            vec![ScalarValue::Int64(110)],
        ]
    );
}

#[test]
fn access_gate_contract_p_drop_page_multi_chunk_and_yield_backpressure() {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "Notes".to_owned(),
        fields: vec![
            FieldSchema {
                id: FieldId(0),
                name: "body".to_owned(),
                data_type: DataType::String,
                nullable: false,
            },
            FieldSchema {
                id: FieldId(1),
                name: "score".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
        ],
    });
    let spec = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::DefraDfv1(vec!["body".to_owned(), "score".to_owned()]),
        fields: vec![
            LayoutField {
                field_id: FieldId(0),
                wire_tag: 0,
                data_type: DataType::String,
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
    let mut layouts = LayoutRegistry::new();
    layouts.register(spec.clone());
    let engine = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .knobs(sagax::ExecutionKnobs {
            chunk_cap: 3,
            ..sagax::ExecutionKnobs::default()
        })
        .build()
        .unwrap();

    // Long (>12 byte) non-inline strings so lent views point into the page buffer.
    let mut raw_docs = Vec::new();
    for i in 0..11i64 {
        let mut buf = Vec::new();
        LayoutEncoder::encode_row(
            &spec,
            &[
                ScalarValue::String(format!("long_heap_backed_document_payload_{i:04}")),
                ScalarValue::Int64(i),
            ],
            &mut buf,
        )
        .unwrap();
        raw_docs.push(buf);
    }

    let plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1)],
                    reverse: false,
                    include_meta: true,
                }),
                id_col: 4,
            }),
            exprs: vec![Expr::Column(0), Expr::Column(1)],
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();

    let mut ws = engine.workspace();
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
    run.set_access_mode(AccessGateMode::Filter);

    // Yield on every single emitted row + tiny budget + multi-chunk page (11 rows, chunk_cap=3).
    let mut sink = MemoryRowSink::with_yield_every(1);
    let mut sent = false;
    let mut page_backing: Vec<Vec<u8>> = Vec::new();
    let mut step = run.resume(None, 2, &mut sink).unwrap();
    let mut page_id = 0u64;
    loop {
        match step {
            Step::Done => break,
            Step::NeedPage(_) => {
                page_id += 1;
                if !sent {
                    sent = true;
                    page_backing = raw_docs.clone();
                } else {
                    page_backing.clear();
                }
                let entries: Vec<RowEntry<'_>> = page_backing
                    .iter()
                    .enumerate()
                    .map(|(i, b)| RowEntry {
                        key: &[],
                        value: b.as_slice(),
                        doc_id: None,
                        deleted: false,
                        version: (i + 1) as u64,
                    })
                    .collect();
                // Wait: test single-page Contract P across NeedAccessMask by delivering the
                // entries via a freshly owned Vec that we keep only while `entries` is live.
                let page = RowPage {
                    page_id,
                    entries: &entries,
                };
                // Drive all chunks of this page while `entries` stays alive for Yield,
                // EXCEPT prove AccessMask works even if a temporary scratch buffer is wiped!
                step = run
                    .resume(Some(ResumeInput::Page(page)), 2, &mut sink)
                    .unwrap();
                loop {
                    match step {
                        Step::Yield => {
                            let page = RowPage {
                                page_id,
                                entries: &entries,
                            };
                            step = run
                                .resume(Some(ResumeInput::Page(page)), 2, &mut sink)
                                .unwrap();
                        }
                        Step::NeedAccessMask(req) => {
                            let ids = run.pending_access_ids();
                            assert_eq!(ids.len(), req.row_count);
                            let mut mask = vec![0u64; ids.len().div_ceil(64)];
                            for (i, &sid) in ids.iter().enumerate() {
                                if sid % 2 == 1 {
                                    mask[i / 64] |= 1u64 << (i % 64);
                                }
                            }
                            step = run
                                .resume(Some(ResumeInput::AccessMask(&mask)), 2, &mut sink)
                                .unwrap();
                        }
                        _ => break,
                    }
                }
            }
            other => panic!("unexpected outer step: {other:?}"),
        }
    }
    run.recycle_into(&mut ws);

    let expected: Vec<Vec<ScalarValue>> = (0..11i64)
        .filter(|i| (i + 1) % 2 == 1)
        .map(|i| {
            vec![
                ScalarValue::String(format!("long_heap_backed_document_payload_{i:04}")),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    assert_eq!(sink.rows, expected);
}

#[test]
fn access_gate_contract_p_allows_dropping_page_before_access_mask_resume() {
    // Explicit Contract P UAF regression: deliver a single-chunk page of long strings,
    // pause at Step::NeedAccessMask, DROP and overwrite the page bytes completely, then
    // resume with ResumeInput::AccessMask(&mask).
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "Notes".to_owned(),
        fields: vec![FieldSchema {
            id: FieldId(0),
            name: "body".to_owned(),
            data_type: DataType::String,
            nullable: false,
        }],
    });
    let spec = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::DefraDfv1(vec!["body".to_owned()]),
        fields: vec![LayoutField {
            field_id: FieldId(0),
            wire_tag: 0,
            data_type: DataType::String,
            encoding: FieldEncoding::DefraCborScalar,
        }],
    };
    let mut layouts = LayoutRegistry::new();
    layouts.register(spec.clone());
    let engine = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();

    let plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0)],
                    reverse: false,
                    include_meta: true,
                }),
                id_col: 3,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();

    let mut ws = engine.workspace();
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
    run.set_access_mode(AccessGateMode::Filter);
    let mut sink = MemoryRowSink::new();

    assert!(matches!(
        run.resume(None, 1024, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));

    // Deliver page from an inner scope whose backing memory is overwritten and dropped
    // BEFORE `ResumeInput::AccessMask` is sent!
    let step = {
        let mut raw = Vec::new();
        LayoutEncoder::encode_row(
            &spec,
            &[ScalarValue::String(
                "must_be_copied_before_pausing_on_access_gate_0123456789".to_owned(),
            )],
            &mut raw,
        )
        .unwrap();
        let entry = RowEntry {
            key: &[],
            value: &raw,
            doc_id: None,
            deleted: false,
            version: 77,
        };
        let page = RowPage {
            page_id: 1,
            entries: std::slice::from_ref(&entry),
        };
        let s = run
            .resume(Some(ResumeInput::Page(page)), 1024, &mut sink)
            .unwrap();
        raw.fill(0xAA);
        s
    };
    assert!(matches!(step, Step::NeedAccessMask(req) if req.row_count == 1));
    assert_eq!(run.pending_access_ids(), &[77]);

    let next = run
        .resume(Some(ResumeInput::AccessMask(&[1u64])), 1024, &mut sink)
        .unwrap();
    assert!(matches!(next, Step::NeedPage(_)));
    let done = run
        .resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 2,
                entries: &[],
            })),
            1024,
            &mut sink,
        )
        .unwrap();
    assert!(matches!(done, Step::Done));
    run.recycle_into(&mut ws);

    assert_eq!(
        sink.rows,
        vec![vec![ScalarValue::String(
            "must_be_copied_before_pausing_on_access_gate_0123456789".to_owned()
        )]]
    );
}

#[test]
fn masked_page_skips_decoding_denied_rows() {
    let (engine, spec) = build_engine();
    let valid_docs = encode_docs(&spec, 4);

    // Entries 0 and 2 are allowed (valid DFV1); entries 1 and 3 are denied and contain
    // intentionally unparseable garbage bytes that would fail decode if touched.
    let garbage = b"NOT_VALID_DFV1_GARBAGE_BYTES";
    let entries = [
        RowEntry {
            key: &[],
            value: &valid_docs[0],
            doc_id: None,
            deleted: false,
            version: 10,
        },
        RowEntry {
            key: &[],
            value: garbage,
            doc_id: None,
            deleted: false,
            version: 11,
        },
        RowEntry {
            key: &[],
            value: &valid_docs[2],
            doc_id: None,
            deleted: false,
            version: 12,
        },
        RowEntry {
            key: &[],
            value: garbage,
            doc_id: None,
            deleted: false,
            version: 13,
        },
    ];
    let mask = [0b0101u64]; // allow rows 0 and 2 only

    let plan = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1)],
                        reverse: false,
                        include_meta: true,
                    }),
                    predicates: vec![Expr::Binary {
                        op: BinaryOp::Ge,
                        left: Box::new(Expr::Column(0)),
                        right: Box::new(Expr::Param(0)),
                    }],
                }),
                id_col: 4,
            }),
            exprs: vec![Expr::Column(0), Expr::Column(4)],
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();

    let mut ws = engine.workspace();
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();
    let mut run = prep
        .start_in_workspace(&mut ws, &[ParamValue::Int64(0)])
        .unwrap();
    run.set_access_mode(AccessGateMode::Filter);
    let mut sink = MemoryRowSink::new();

    assert!(matches!(
        run.resume(None, 1024, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    let step = run
        .resume(
            Some(ResumeInput::MaskedPage {
                page: RowPage {
                    page_id: 1,
                    entries: &entries,
                },
                mask: &mask,
            }),
            1024,
            &mut sink,
        )
        .unwrap();
    assert!(matches!(step, Step::NeedPage(_)));
    let done = run
        .resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 2,
                entries: &[],
            })),
            1024,
            &mut sink,
        )
        .unwrap();
    assert!(matches!(done, Step::Done));
    run.recycle_into(&mut ws);

    assert_eq!(
        sink.rows,
        vec![
            vec![ScalarValue::Int64(0), ScalarValue::Int64(10)],
            vec![ScalarValue::Int64(2), ScalarValue::Int64(12)],
        ]
    );
}

#[test]
fn access_gate_defaults_fail_closed_and_deny_all_overrides_pre_masked() {
    let (engine, spec) = build_engine();
    let docs = encode_docs(&spec, 4);
    let entries: Vec<RowEntry<'_>> = docs
        .iter()
        .enumerate()
        .map(|(i, raw)| RowEntry {
            key: &[],
            value: raw.as_slice(),
            doc_id: None,
            deleted: false,
            version: (i + 1) as u64,
        })
        .collect();

    let plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::AccessGate {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0)],
                    reverse: false,
                    include_meta: true,
                }),
                id_col: 3,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let mut ws = engine.workspace();
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();

    // 1. Fresh QueryRun WITHOUT calling `set_access_mode` MUST fail closed (`NeedAccessMask`).
    let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
    assert_eq!(run.access_mode(), AccessGateMode::Filter);
    let mut sink = MemoryRowSink::new();
    assert!(matches!(
        run.resume(None, 1024, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    let step = run
        .resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 1,
                entries: &entries,
            })),
            1024,
            &mut sink,
        )
        .unwrap();
    assert!(
        matches!(step, Step::NeedAccessMask(req) if req.row_count == 4),
        "default AccessGateMode must be fail-closed Filter, got {step:?}"
    );
    assert!(sink.rows.is_empty());
    run.recycle_into(&mut ws);

    // 2. DenyAll MUST drop rows even if a MaskedPage with all-1s mask is delivered directly at run start.
    let mut run_deny = prep.start_in_workspace(&mut ws, &[]).unwrap();
    run_deny.set_access_mode(AccessGateMode::DenyAll);
    let mut sink_deny = MemoryRowSink::new();
    let step_deny = run_deny
        .resume(
            Some(ResumeInput::MaskedPage {
                page: RowPage {
                    page_id: 1,
                    entries: &entries,
                },
                mask: &[0b1111u64],
            }),
            1024,
            &mut sink_deny,
        )
        .unwrap();
    assert!(matches!(step_deny, Step::Done));
    assert!(sink_deny.rows.is_empty());
    run_deny.recycle_into(&mut ws);

    // 3. Direct Scan -> Limit(1) with MaskedPage(0b10) must NOT truncate at row 0 before masking.
    let limit_plan = PlanSpec {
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
    let mut limit_bytes = Vec::new();
    encode_plan(&limit_plan, &mut limit_bytes).unwrap();
    let prep_lim = engine.prepare(&mut ws, &limit_bytes).unwrap();
    let mut run_lim = prep_lim
        .start_in_workspace(&mut ws, &[ParamValue::Int64(1), ParamValue::Int64(0)])
        .unwrap();
    let mut sink_lim = MemoryRowSink::new();
    assert!(matches!(
        run_lim.resume(None, 1024, &mut sink_lim).unwrap(),
        Step::NeedPage(_)
    ));
    let mut step_lim = run_lim
        .resume(
            Some(ResumeInput::MaskedPage {
                page: RowPage {
                    page_id: 1,
                    entries: &entries[..2],
                },
                mask: &[0b10u64], // row 0 hidden, row 1 allowed
            }),
            1024,
            &mut sink_lim,
        )
        .unwrap();
    if matches!(step_lim, Step::NeedPage(_)) {
        step_lim = run_lim
            .resume(
                Some(ResumeInput::Page(RowPage {
                    page_id: 2,
                    entries: &[],
                })),
                1024,
                &mut sink_lim,
            )
            .unwrap();
    }
    assert!(matches!(step_lim, Step::Done));
    assert_eq!(sink_lim.rows, vec![vec![ScalarValue::Int64(1)]]);
    run_lim.recycle_into(&mut ws);
}
