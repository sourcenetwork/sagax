//! Integration tests for `AccessGate` Contract P safety, fail-closed `MaskedPage` decode skip,
//! mid-run `set_access_mode` refusal, NULL ID stats, and flat-preserving bitmap intersections.

use std::sync::Arc;

use sagax::{
    AccessGateMode, BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataType, Engine, Expr,
    FieldEncoding, FieldId, FieldSchema, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId,
    LayoutRegistry, LayoutSpec, MemoryCatalog, MemoryRowSink, ParamValue, PlanNode, PlanSpec,
    ResumeInput, RowEntry, RowPage, SagaxError, ScalarValue, SelectionVector, StandardDialect,
    Step, encode_plan,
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

#[test]
fn access_gate_post_filter_skips_decoding_denied_rows_and_fails_closed() {
    let (engine, spec) = build_engine();
    let valid_docs = encode_docs_with_ref(&spec, 4, 100);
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

    // Default mode is fail-closed Filter; MaskedPage skips decoding garbage entries 1 and 3.
    let mut run = prep
        .start_in_workspace(&mut ws, &[ParamValue::Int64(0)])
        .unwrap();
    assert_eq!(run.access_mode(), AccessGateMode::Filter);
    let mut sink = MemoryRowSink::new();
    assert!(matches!(
        run.resume(None, 1024, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run.resume(
            Some(ResumeInput::MaskedPage {
                page: RowPage {
                    page_id: 1,
                    entries: &entries,
                },
                mask: &[0b0101u64],
            }),
            1024,
            &mut sink,
        )
        .unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run.resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 2,
                entries: &[],
            })),
            1024,
            &mut sink,
        )
        .unwrap(),
        Step::Done
    ));
    assert_eq!(
        sink.rows,
        vec![
            vec![ScalarValue::Int64(0), ScalarValue::Int64(10)],
            vec![ScalarValue::Int64(2), ScalarValue::Int64(12)],
        ]
    );
    run.recycle_into(&mut ws);

    // DenyAll drops rows even when MaskedPage supplies an all-1s mask.
    let mut run_deny = prep
        .start_in_workspace(&mut ws, &[ParamValue::Int64(0)])
        .unwrap();
    run_deny.set_access_mode(AccessGateMode::DenyAll).unwrap();
    let mut sink_deny = MemoryRowSink::new();
    assert!(matches!(
        run_deny
            .resume(
                Some(ResumeInput::MaskedPage {
                    page: RowPage {
                        page_id: 1,
                        entries: &entries[..1],
                    },
                    mask: &[1u64],
                }),
                1024,
                &mut sink_deny,
            )
            .unwrap(),
        Step::Done
    ));
    assert!(sink_deny.rows.is_empty());
    run_deny.recycle_into(&mut ws);
}

#[test]
fn access_gate_contract_p_drop_page_before_resume() {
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
    let mut sink = MemoryRowSink::new();
    assert!(matches!(
        run.resume(None, 1024, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));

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
        let s = run
            .resume(
                Some(ResumeInput::Page(RowPage {
                    page_id: 1,
                    entries: std::slice::from_ref(&entry),
                })),
                1024,
                &mut sink,
            )
            .unwrap();
        raw.fill(0xAA);
        s
    };
    assert!(matches!(step, Step::NeedAccessMask(req) if req.row_count == 1));
    assert_eq!(run.pending_access_ids(), &[77]);
    assert!(matches!(
        run.resume(Some(ResumeInput::AccessMask(&[1u64])), 1024, &mut sink)
            .unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run.resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 2,
                entries: &[],
            })),
            1024,
            &mut sink,
        )
        .unwrap(),
        Step::Done
    ));
    run.recycle_into(&mut ws);
    assert_eq!(
        sink.rows,
        vec![vec![ScalarValue::String(
            "must_be_copied_before_pausing_on_access_gate_0123456789".to_owned()
        )]]
    );
}

/// Changing `AccessGateMode` after the first `resume` must fail with `SagaxError::Protocol`.
#[test]
fn set_access_mode_rejected_after_first_resume() {
    let (engine, _) = build_engine();
    let plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::AccessGate {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0)],
                reverse: false,
                include_meta: true,
            }),
            id_col: 3,
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let mut ws = engine.workspace();
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
    run.set_access_mode(AccessGateMode::Filter).unwrap();
    let mut sink = MemoryRowSink::new();
    let step = run.resume(None, 1_000_000, &mut sink).unwrap();
    assert!(matches!(step, Step::NeedPage(_)));

    let err = run.set_access_mode(AccessGateMode::AllowAll).unwrap_err();
    assert!(
        matches!(err, SagaxError::Protocol(_)),
        "expected Protocol error changing access mode mid-run, got {err:?}"
    );
}

/// `AccessGate` operator input stats (`rows_in`) must include rows dropped due to NULL IDs
/// before `Step::NeedAccessMask` pauses.
#[test]
fn access_gate_op_stats_include_dropped_null_ids() {
    let (engine, spec) = build_engine();
    let rows_raw: Vec<Vec<u8>> = [None, Some(10i64), None, Some(20i64)]
        .into_iter()
        .map(|v| {
            let mut buf = Vec::new();
            LayoutEncoder::encode_row(
                &spec,
                &[
                    v.map_or(ScalarValue::Null, ScalarValue::Int64),
                    ScalarValue::String("ok".to_owned()),
                ],
                &mut buf,
            )
            .unwrap();
            buf
        })
        .collect();
    let entries: Vec<RowEntry<'_>> = rows_raw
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
        param_types: vec![],
        root: PlanNode::AccessGate {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0)],
                reverse: false,
                include_meta: false,
            }),
            id_col: 0,
        },
    };
    let mut plan_bytes = Vec::new();
    encode_plan(&plan, &mut plan_bytes).unwrap();
    let mut ws = engine.workspace();
    let prep = engine.prepare(&mut ws, &plan_bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
    run.set_access_mode(AccessGateMode::Filter).unwrap();
    let mut sink = MemoryRowSink::new();
    let mut fed = false;
    let mut gate_op_idx = None;
    let mut step = run.resume(None, 1_000_000, &mut sink).unwrap();
    loop {
        match step {
            Step::Done => break,
            Step::Yield => step = run.resume(None, 1_000_000, &mut sink).unwrap(),
            Step::NeedPage(_) => {
                let slice: &[RowEntry<'_>] = if !fed {
                    fed = true;
                    &entries
                } else {
                    &[]
                };
                step = run
                    .resume(
                        Some(ResumeInput::Page(RowPage {
                            page_id: 1,
                            entries: slice,
                        })),
                        1_000_000,
                        &mut sink,
                    )
                    .unwrap();
            }
            Step::NeedAccessMask(req) => {
                gate_op_idx = Some(req.op_index as usize);
                assert_eq!(req.row_count, 2);
                assert_eq!(run.pending_access_ids(), &[10, 20]);
                step = run
                    .resume(
                        Some(ResumeInput::AccessMask(&[0b01u64])),
                        1_000_000,
                        &mut sink,
                    )
                    .unwrap();
            }
            other => panic!("unexpected step: {other:?}"),
        }
    }
    let op = &run.stats().operators[gate_op_idx.unwrap()];
    assert_eq!(
        op.rows_in, 4,
        "AccessGate rows_in must include the 2 NULL-id rows dropped before pausing"
    );
    assert_eq!(op.rows_out, 1);
    run.recycle_into(&mut ws);
}

#[test]
fn all_ones_bitmap_preserves_flat_selection() {
    let mut sel = SelectionVector::new_flat(130);
    sel.filter_active_bitmap(&[u64::MAX, u64::MAX, 0b11]);
    assert!(
        sel.is_flat(),
        "all-ones filter_active_bitmap must stay flat"
    );
    assert_eq!(sel.len(), 130);

    sel.and_bitmap(&[u64::MAX, u64::MAX, 0b11], 130);
    assert!(sel.is_flat(), "all-ones and_bitmap must stay flat");
    assert_eq!(sel.len(), 130);
}
