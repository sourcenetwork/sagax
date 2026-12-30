//! Integration tests for zero-copy bitmask `AccessGate` and `ResumeInput::MaskedPage`:
//! core gating, multi-gate pipelines & gate identification, >64-row masks and short-mask
//! protocol errors, Contract P drop/UAF safety, and `AllowAll` / `DenyAll` modes.

use std::sync::Arc;

use sagax::{
    AccessGateMode, AccessMaskRequest, CacheConfig, CollectionId, CollectionSchema, DataType,
    Engine, Expr, FieldEncoding, FieldId, FieldSchema, LayoutEncoder, LayoutEncoding, LayoutField,
    LayoutId, LayoutRegistry, LayoutSpec, MemoryCatalog, MemoryRowSink, ParamValue, PlanNode,
    PlanSpec, ResumeInput, RowEntry, RowPage, SagaxError, ScalarValue, SelectionVector,
    StandardDialect, Step, Workspace, encode_plan,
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
                name: "ref_id".to_owned(),
                data_type: DataType::Int64,
                nullable: false,
            },
        ],
    });
    let spec = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::DefraDfv1(vec!["score".to_owned(), "ref_id".to_owned()]),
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

fn encode_docs_with_ref(spec: &LayoutSpec, count: usize, ref_base: i64) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut buf = Vec::new();
        LayoutEncoder::encode_row(
            spec,
            &[
                ScalarValue::Int64(i as i64),
                ScalarValue::Int64(ref_base + i as i64),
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
) -> (Vec<Vec<ScalarValue>>, Vec<AccessMaskRequest>, usize)
where
    F: FnMut(u64) -> bool,
{
    let prep = engine.prepare(ws, plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(ws, params).unwrap();
    run.set_access_mode(mode).unwrap();
    let mut sink = MemoryRowSink::new();
    let mut page_idx = 0usize;
    let mut asked: Vec<AccessMaskRequest> = Vec::new();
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
                asked.push(req);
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
    (sink.rows, asked, mask_checks)
}

fn ints(rows: &[Vec<ScalarValue>]) -> Vec<i64> {
    rows.iter()
        .map(|r| match r[0] {
            ScalarValue::Int64(v) => v,
            ref other => panic!("expected Int64, got {other:?}"),
        })
        .collect()
}

#[test]
fn selection_vector_bitmap_intersections_across_all_modes() {
    let mut sel = SelectionVector::new_flat(130);
    let mask = [0xAAAA_AAAA_AAAA_AAAAu64, 0x5555_5555_5555_5555u64, 0x3u64];
    sel.and_bitmap(&mask, 130);
    assert_eq!(sel.len(), 32 + 32 + 2);

    let active_mask = [0x5555_5555_5555_5555u64, 0x1u64];
    sel.filter_active_bitmap(&active_mask);
    assert_eq!(sel.len(), 33);

    let mut idx_sel = SelectionVector::new_flat(10);
    idx_sel.set_indices(&[1, 3, 5, 7, 9]);
    idx_sel.and_bitmap(&[0b00_1010_1010], 10);
    assert_eq!(idx_sel.indices(), Some(&[1u16, 3, 5, 7][..]));
    idx_sel.filter_active_bitmap(&[0b1001]);
    assert_eq!(idx_sel.indices(), Some(&[1u16, 7][..]));

    let mut default_idx = SelectionVector::default();
    default_idx.set_indices(&[1, 3]);
    default_idx.and_bitmap(&[0b1010], 4);
    assert_eq!(default_idx.indices(), Some(&[1u16, 3][..]));
}

/// Category 1 (Probes F1 & F6): Two gates in one pipeline (both orders), `Page` vs `MaskedPage`
/// produce identical rows, and `AccessMaskRequest` identifies each distinct gate.
#[test]
fn two_gates_in_one_pipeline_page_vs_masked_and_gate_identity() {
    let (engine, spec) = build_engine();
    let docs = encode_docs_with_ref(&spec, 4, 10);
    let pages: Vec<Vec<(u64, &[u8])>> = vec![
        docs.iter()
            .enumerate()
            .map(|(i, raw)| ((i + 1) as u64, raw.as_slice()))
            .collect(),
    ];

    // Inner gate on `_version` (col 4), outer gate on `ref_id` (col 1).
    let plan_inner_version = PlanSpec {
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
    let mut bytes_a = Vec::new();
    encode_plan(&plan_inner_version, &mut bytes_a).unwrap();

    // Reversed order: inner gate on `ref_id` (col 1), outer gate on `_version` (col 4).
    let plan_outer_version = PlanSpec {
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
                    id_col: 1,
                }),
                id_col: 4,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut bytes_b = Vec::new();
    encode_plan(&plan_outer_version, &mut bytes_b).unwrap();

    let allow = |id: u64| id <= 4 || id == 11 || id == 12;
    let mut ws = engine.workspace();

    for (label, plan_bytes) in [
        ("version-then-ref", &bytes_a),
        ("ref-then-version", &bytes_b),
    ] {
        let (plain, asked_plain, _) = drive_access_query(
            &engine,
            &mut ws,
            plan_bytes,
            &[],
            &pages,
            AccessGateMode::Filter,
            allow,
            false,
        );
        let (masked, asked_masked, _) = drive_access_query(
            &engine,
            &mut ws,
            plan_bytes,
            &[],
            &pages,
            AccessGateMode::Filter,
            allow,
            true,
        );
        assert_eq!(ints(&plain), vec![1, 2], "{label} plain");
        assert_eq!(ints(&masked), vec![1, 2], "{label} masked");
        assert_eq!(asked_plain.len(), 2, "{label} plain must ask both gates");
        assert_ne!(
            asked_plain[0].op_index, asked_plain[1].op_index,
            "{label} gates must have distinct op_index"
        );
        assert_ne!(
            asked_plain[0].id_col, asked_plain[1].id_col,
            "{label} gates must report distinct id_col"
        );
        assert_eq!(
            asked_masked.len(),
            1,
            "{label} masked must skip only the _version gate and still ask the ref_id gate"
        );
        assert_eq!(asked_masked[0].id_col, 1, "{label} remaining gate is col 1");

        // AllowAll & DenyAll on two-gate pipeline.
        // Plain Page + AllowAll returns all rows without asking any gates.
        let (all_rows, all_asked, _) = drive_access_query(
            &engine,
            &mut ws,
            plan_bytes,
            &[],
            &pages,
            AccessGateMode::AllowAll,
            |_| false,
            false,
        );
        assert_eq!(ints(&all_rows), vec![0, 1, 2, 3], "{label} AllowAll plain");
        assert!(all_asked.is_empty(), "{label} AllowAll plain asks no gates");

        // MaskedPage + AllowAll still honors the host's binding page mask while skipping gates.
        let (masked_all_rows, masked_all_asked, _) = drive_access_query(
            &engine,
            &mut ws,
            plan_bytes,
            &[],
            &pages,
            AccessGateMode::AllowAll,
            |id| id == 1 || id == 3,
            true,
        );
        assert_eq!(
            ints(&masked_all_rows),
            vec![0, 2],
            "{label} AllowAll with MaskedPage must honor the page mask"
        );
        assert!(
            masked_all_asked.is_empty(),
            "{label} AllowAll masked asks no gates"
        );

        let (deny_rows, deny_asked, _) = drive_access_query(
            &engine,
            &mut ws,
            plan_bytes,
            &[],
            &pages,
            AccessGateMode::DenyAll,
            |_| true,
            true,
        );
        assert!(deny_rows.is_empty(), "{label} DenyAll");
        assert!(deny_asked.is_empty(), "{label} DenyAll asks no gates");
    }

    // Two gates on the SAME `_version` column: MaskedPage skips ONLY the first gate.
    let plan_dup_version = PlanSpec {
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
                id_col: 4,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut bytes_dup = Vec::new();
    encode_plan(&plan_dup_version, &mut bytes_dup).unwrap();
    let (rows_dup, asked_dup, _) = drive_access_query(
        &engine,
        &mut ws,
        &bytes_dup,
        &[],
        &pages,
        AccessGateMode::Filter,
        |id| id == 2 || id == 4,
        true,
    );
    assert_eq!(ints(&rows_dup), vec![1, 3]);
    assert_eq!(
        asked_dup.len(),
        1,
        "second gate on _version must NOT be skipped by MaskedPage"
    );
}

/// Category 4: Masks > 64 rows (all-zero word, all-one word, alternating word, partial last word)
/// and short mask protocol errors on both `MaskedPage` and `AccessMask`.
#[test]
fn masks_over_64_rows_and_short_mask_errors() {
    let (engine, spec) = build_engine();
    let total = 200usize; // 4 u64 words: [0..64], [64..128], [128..192], [192..200] (partial 8 bits)
    let docs = encode_docs_with_ref(&spec, total, 1000);
    let pages: Vec<Vec<(u64, &[u8])>> = vec![
        docs.iter()
            .enumerate()
            .map(|(i, raw)| ((i + 1) as u64, raw.as_slice()))
            .collect(),
    ];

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

    // Word 0 (0..64): all-zero; Word 1 (64..128): all-one;
    // Word 2 (128..192): even indices; Word 3 (192..200): rows 192, 195, 199.
    let allow = |sid: u64| {
        let i = (sid - 1) as usize;
        if i < 64 {
            false
        } else if i < 128 {
            true
        } else if i < 192 {
            i.is_multiple_of(2)
        } else {
            matches!(i, 192 | 195 | 199)
        }
    };
    let expected: Vec<i64> = (0..total as i64)
        .filter(|&i| allow((i + 1) as u64))
        .collect();

    let (plain, _, _) = drive_access_query(
        &engine,
        &mut ws,
        &plan_bytes,
        &[],
        &pages,
        AccessGateMode::Filter,
        allow,
        false,
    );
    let (masked, asked_masked, _) = drive_access_query(
        &engine,
        &mut ws,
        &plan_bytes,
        &[],
        &pages,
        AccessGateMode::Filter,
        allow,
        true,
    );
    assert_eq!(ints(&plain), expected);
    assert_eq!(ints(&masked), expected);
    assert!(asked_masked.is_empty());

    // Short MaskedPage bitmask (65 entries need 2 words, only 1 supplied) -> SagaxError::Protocol.
    let entries65: Vec<RowEntry<'_>> = docs[..65]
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
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
    let mut sink = MemoryRowSink::new();
    assert!(matches!(
        run.resume(None, 1024, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    let err = run
        .resume(
            Some(ResumeInput::MaskedPage {
                page: RowPage {
                    page_id: 1,
                    entries: &entries65,
                },
                mask: &[u64::MAX], // 1 word for 65 rows -> too short!
            }),
            1024,
            &mut sink,
        )
        .unwrap_err();
    assert!(
        matches!(err, SagaxError::Protocol(_)),
        "expected Protocol error for short MaskedPage mask, got {err:?}"
    );
    run.recycle_into(&mut ws);

    // Short ResumeInput::AccessMask (65 rows need 2 words, only 1 supplied) -> SagaxError::Protocol,
    // and the failed run ends permanently (every later resume returns the same error).
    let mut run2 = prep.start_in_workspace(&mut ws, &[]).unwrap();
    let mut sink2 = MemoryRowSink::new();
    assert!(matches!(
        run2.resume(None, 1024, &mut sink2).unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run2.resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 1,
                entries: &entries65,
            })),
            1024,
            &mut sink2,
        )
        .unwrap(),
        Step::NeedAccessMask(req) if req.row_count == 65
    ));
    let err2 = run2
        .resume(Some(ResumeInput::AccessMask(&[u64::MAX])), 1024, &mut sink2)
        .unwrap_err();
    assert!(
        matches!(err2, SagaxError::Protocol(_)),
        "expected Protocol error for short AccessMask, got {err2:?}"
    );
    assert!(
        run2.pending_access_ids().is_empty(),
        "failed run clears pending_access_ids"
    );
    let err2_again = run2
        .resume(
            Some(ResumeInput::AccessMask(&[0u64, 1u64])),
            1024,
            &mut sink2,
        )
        .unwrap_err();
    assert!(
        matches!(err2_again, SagaxError::Protocol(_)),
        "failed run must keep returning its error on later resume, got {err2_again:?}"
    );
    assert!(sink2.rows.is_empty());
    run2.recycle_into(&mut ws);

    // Fresh run with a valid 2-word mask keeps only row 64 (bit 0 of word 1).
    let mut run3 = prep.start_in_workspace(&mut ws, &[]).unwrap();
    let mut sink3 = MemoryRowSink::new();
    assert!(matches!(
        run3.resume(None, 1024, &mut sink3).unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run3.resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 1,
                entries: &entries65,
            })),
            1024,
            &mut sink3,
        )
        .unwrap(),
        Step::NeedAccessMask(req) if req.row_count == 65
    ));
    assert!(matches!(
        run3.resume(
            Some(ResumeInput::AccessMask(&[0u64, 1u64])),
            1024,
            &mut sink3,
        )
        .unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run3.resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 2,
                entries: &[],
            })),
            1024,
            &mut sink3,
        )
        .unwrap(),
        Step::Done
    ));
    assert_eq!(ints(&sink3.rows), vec![64]);
    run3.recycle_into(&mut ws);
}
