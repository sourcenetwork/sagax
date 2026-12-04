//! Property-based tests (proptest) covering `DefraDfv1` zero-copy staged decode,
//! `BoundedTopK::would_accept`, borrowed-key/vectorized `ExternalHashGroupBy`,
//! and PINC `PlanArtifact` wire serialization & tamper rejection.

use std::sync::Arc;

use proptest::prelude::*;
use sagax::{
    AggSpec, AggregateKind, BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataChunk,
    DataType, Expr, FieldEncoding, FieldId, FieldSchema, LayoutDecoder, LayoutEncoder,
    LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec, MemoryCatalog, NullOrder,
    PLAN_ARTIFACT_MAGIC, ParamValue, PlanArtifact, PlanKey, PlanNode, PlanSpec, ReferenceEvaluator,
    ReferenceHost, RowEntry, RowPage, RowSink, SagaxEngine, ScalarValue, SelectionVector,
    SinkStatus, SortDir, SortKeyEncoder, SortKeySpec, StandardDialect, Step,
};
use sagax_data::vector::ColumnData;
use sagax_vm::blocking::BoundedTopK;

#[derive(Clone, Debug)]
struct Dfv1TestRow {
    id: i64,
    score: Option<f64>,
    active: bool,
    tag: Option<String>,
    bio: String,
    flag: i64,
}

fn dfv1_row_strategy() -> impl Strategy<Value = Dfv1TestRow> {
    (
        any::<i64>(),
        prop::option::of(-10_000.0f64..10_000.0f64),
        any::<bool>(),
        prop::option::of("[a-z0-9]{0,16}"),
        "[a-zA-Z0-9 _-]{0,36}",
        -500i64..500i64,
    )
        .prop_map(|(id, score, active, tag, bio, flag)| Dfv1TestRow {
            id,
            score,
            active,
            tag,
            bio,
            flag,
        })
}

fn dfv1_test_spec() -> LayoutSpec {
    let names = vec![
        "id".to_owned(),
        "score".to_owned(),
        "active".to_owned(),
        "tag".to_owned(),
        "bio".to_owned(),
        "flag".to_owned(),
    ];
    LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(9)),
        encoding: LayoutEncoding::DefraDfv1(names),
        fields: vec![
            LayoutField {
                field_id: FieldId(0),
                wire_tag: 1,
                data_type: DataType::Int64,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(1),
                wire_tag: 2,
                data_type: DataType::Float64,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(2),
                wire_tag: 3,
                data_type: DataType::Bool,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(3),
                wire_tag: 4,
                data_type: DataType::String,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(4),
                wire_tag: 5,
                data_type: DataType::String,
                encoding: FieldEncoding::DefraCborScalar,
            },
            LayoutField {
                field_id: FieldId(5),
                wire_tag: 6,
                data_type: DataType::Int64,
                encoding: FieldEncoding::DefraCborScalar,
            },
        ],
    }
}

struct MemoryHost {
    schema: CollectionSchema,
    rows: Vec<Vec<ScalarValue>>,
}

impl ReferenceHost for MemoryHost {
    fn scan_collection(
        &self,
        collection: CollectionId,
        projection: &[FieldId],
        reverse: bool,
        include_meta: bool,
    ) -> sagax::Result<Vec<Vec<ScalarValue>>> {
        assert_eq!(collection, self.schema.id);
        let mut out = Vec::with_capacity(self.rows.len());
        let iter: Box<dyn Iterator<Item = (usize, &Vec<ScalarValue>)>> = if reverse {
            Box::new(self.rows.iter().enumerate().rev())
        } else {
            Box::new(self.rows.iter().enumerate())
        };
        for (idx, row) in iter {
            let mut projected: Vec<ScalarValue> = projection
                .iter()
                .map(|fid| {
                    let pos = self
                        .schema
                        .fields
                        .iter()
                        .position(|f| f.id == *fid)
                        .expect("field exists");
                    row[pos].clone()
                })
                .collect();
            if include_meta {
                projected.push(ScalarValue::String(format!("doc-{idx}")));
                projected.push(ScalarValue::Bool(false));
                projected.push(ScalarValue::Int64(idx as i64));
            }
            out.push(projected);
        }
        Ok(out)
    }

    fn scan_index(
        &self,
        _: CollectionId,
        _: sagax::IndexId,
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

    fn host_source(&self, _: sagax::SourceId) -> sagax::Result<Vec<Vec<ScalarValue>>> {
        Ok(Vec::new())
    }

    fn host_step(
        &self,
        _: sagax::HostStepId,
        rows: &[Vec<ScalarValue>],
    ) -> sagax::Result<Vec<Vec<ScalarValue>>> {
        Ok(vec![vec![ScalarValue::Null]; rows.len()])
    }
}

struct ChunkCollector {
    rows: Vec<Vec<ScalarValue>>,
}

impl RowSink for ChunkCollector {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        for pos in 0..chunk.selection.len() {
            let phys = chunk.selection.get(pos) as usize;
            let row = chunk
                .columns
                .iter()
                .map(|c| {
                    let _keep = matches!(&c.data, ColumnData::Null);
                    unsafe { c.get_scalar(phys) }
                })
                .collect();
            self.rows.push(row);
        }
        Ok(Some(chunk.selection.len()))
    }

    fn emit_row(&mut self, row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows.push(row.to_vec());
        Ok(SinkStatus::Ok)
    }
}

proptest! {
    #[test]
    fn pbt_dfv1_encode_and_staged_decode_preserves_all_fields(
        rows in prop::collection::vec(dfv1_row_strategy(), 1..40)
    ) {
        let spec = dfv1_test_spec();
        let expected_rows: Vec<Vec<ScalarValue>> = rows
            .iter()
            .map(|r| vec![
                ScalarValue::Int64(r.id),
                r.score.map(ScalarValue::Float64).unwrap_or(ScalarValue::Null),
                ScalarValue::Bool(r.active),
                r.tag.clone().map(ScalarValue::String).unwrap_or(ScalarValue::Null),
                ScalarValue::String(r.bio.clone()),
                ScalarValue::Int64(r.flag),
            ])
            .collect();

        let mut blobs = Vec::with_capacity(expected_rows.len());
        for vals in &expected_rows {
            let mut buf = Vec::new();
            LayoutEncoder::encode_row(&spec, vals, &mut buf).unwrap();
            blobs.push(buf);
        }
        let entries: Vec<RowEntry<'_>> = blobs
            .iter()
            .enumerate()
            .map(|(i, b)| RowEntry {
                key: &[],
                value: b.as_slice(),
                doc_id: None,
                deleted: false,
                version: i as u64,
            })
            .collect();

        // Stage 1: decode predicate columns [active, flag]
        let pred_fields = [FieldId(2), FieldId(5)];
        let mut pred_chunk = sagax_data::layout::empty_chunk_for_fields(&spec, &pred_fields, entries.len()).unwrap();
        LayoutDecoder::decode_stage(
            &spec,
            &entries,
            &pred_fields,
            None,
            &mut pred_chunk.columns,
            &mut pred_chunk.arena,
            None,
        ).unwrap();

        let mut kept_indices = Vec::new();
        for (idx, exp) in expected_rows.iter().enumerate() {
            prop_assert_eq!(unsafe { pred_chunk.columns[0].get_scalar(idx) }, exp[2].clone());
            prop_assert_eq!(unsafe { pred_chunk.columns[1].get_scalar(idx) }, exp[5].clone());
            if rows[idx].active {
                kept_indices.push(idx as u16);
            }
        }

        // Stage 2: decode out columns [id, score, tag, bio] only on kept rows
        let mut sel = SelectionVector::new_flat(entries.len());
        sel.set_indices(&kept_indices);
        let out_fields = [FieldId(0), FieldId(1), FieldId(3), FieldId(4)];
        let mut out_chunk = sagax_data::layout::empty_chunk_for_fields(&spec, &out_fields, kept_indices.len().max(1)).unwrap();
        LayoutDecoder::decode_stage(
            &spec,
            &entries,
            &out_fields,
            Some(&sel),
            &mut out_chunk.columns,
            &mut out_chunk.arena,
            None,
        ).unwrap();

        for (out_pos, &row_idx) in kept_indices.iter().enumerate() {
            let exp = &expected_rows[row_idx as usize];
            prop_assert_eq!(unsafe { out_chunk.columns[0].get_scalar(out_pos) }, exp[0].clone());
            prop_assert_eq!(unsafe { out_chunk.columns[1].get_scalar(out_pos) }, exp[1].clone());
            prop_assert_eq!(unsafe { out_chunk.columns[2].get_scalar(out_pos) }, exp[3].clone());
            prop_assert_eq!(unsafe { out_chunk.columns[3].get_scalar(out_pos) }, exp[4].clone());
        }
    }

    #[test]
    fn pbt_bounded_topk_would_accept_matches_full_sort(
        vals in prop::collection::vec(any::<i64>(), 0..80),
        limit in 0usize..25,
        offset in 0usize..15,
        desc in any::<bool>(),
    ) {
        let dir = if desc { SortDir::Desc } else { SortDir::Asc };
        let mut topk = BoundedTopK::new(limit, offset);
        let mut key_buf = Vec::new();
        for (seq, &v) in vals.iter().enumerate() {
            key_buf.clear();
            SortKeyEncoder::encode_one(&ScalarValue::Int64(v), dir, NullOrder::NullsLast, &mut key_buf);
            if topk.would_accept(&key_buf, &[]) {
                topk.push_full(key_buf.clone(), Vec::new(), vec![ScalarValue::Int64(v), ScalarValue::Int64(seq as i64)]).unwrap();
            }
        }
        let got: Vec<i64> = topk
            .finish()
            .into_iter()
            .map(|r| match r[0] {
                ScalarValue::Int64(v) => v,
                _ => unreachable!(),
            })
            .collect();

        let mut expected = vals;
        expected.sort_by(|a, b| if desc { b.cmp(a) } else { a.cmp(b) });
        let expected: Vec<i64> = expected.into_iter().skip(offset).take(limit).collect();
        prop_assert_eq!(got, expected);
    }

    #[test]
    fn pbt_ungrouped_and_borrowed_groupby_match_reference(
        rows in prop::collection::vec(
            (prop_oneof![Just("alpha"), Just("beta"), Just("gamma")], any::<i32>()),
            1..50,
        ),
        threshold in -1_000_000i64..1_000_000i64,
    ) {
        let schema = CollectionSchema {
            id: CollectionId(1),
            name: "Items".to_owned(),
            fields: vec![
                FieldSchema { id: FieldId(0), name: "grp".to_owned(), data_type: DataType::String, nullable: false },
                FieldSchema { id: FieldId(1), name: "val".to_owned(), data_type: DataType::Int64, nullable: false },
            ],
        };
        let mut catalog = MemoryCatalog::new(1);
        catalog.insert_collection(schema.clone());
        let mut layouts = LayoutRegistry::new();
        let spec = LayoutSpec {
            id: LayoutId::CollectionValue(CollectionId(1)),
            encoding: LayoutEncoding::DefraDfv1(vec!["grp".to_owned(), "val".to_owned()]),
            fields: vec![
                LayoutField { field_id: FieldId(0), wire_tag: 1, data_type: DataType::String, encoding: FieldEncoding::DefraCborScalar },
                LayoutField { field_id: FieldId(1), wire_tag: 2, data_type: DataType::Int64, encoding: FieldEncoding::DefraCborScalar },
            ],
        };
        layouts.register(spec.clone());

        let scalar_rows: Vec<Vec<ScalarValue>> = rows
            .iter()
            .map(|(g, v)| vec![ScalarValue::String((*g).to_owned()), ScalarValue::Int64(i64::from(*v))])
            .collect();
        let mut blobs = Vec::with_capacity(scalar_rows.len());
        for r in &scalar_rows {
            let mut buf = Vec::new();
            LayoutEncoder::encode_row(&spec, r, &mut buf).unwrap();
            blobs.push(buf);
        }
        let entries: Vec<RowEntry<'_>> = blobs
            .iter()
            .enumerate()
            .map(|(i, b)| RowEntry { key: &[], value: b.as_slice(), doc_id: None, deleted: false, version: i as u64 })
            .collect();

        let host = MemoryHost { schema, rows: scalar_rows };
        let dialect = Arc::new(StandardDialect::new());
        let engine = SagaxEngine::builder()
            .catalog(Arc::new(catalog.clone()))
            .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::new(layouts))
            .cache(CacheConfig::memory().max_memory(4 * 1024 * 1024).build().unwrap())
            .build()
            .unwrap();
        let mut ws = engine.workspace();
        let reference = ReferenceEvaluator::new(&*dialect, &host);

        let grouped_plan = PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Sort {
                input: Box::new(PlanNode::Aggregate {
                    input: Box::new(PlanNode::Filter {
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
                    group_by: vec![Expr::Column(0)],
                    aggs: vec![
                        AggSpec { kind: AggregateKind::Count, expr: None, filter: None },
                        AggSpec { kind: AggregateKind::Sum, expr: Some(Expr::Column(1)), filter: None },
                    ],
                    keep_group_members: false,
                }),
                keys: vec![SortKeySpec { expr: Expr::Column(0), dir: SortDir::Asc, nulls: NullOrder::NullsLast }],
                prefix_sorted_len: 0,
            },
        };
        let params = [ParamValue::Int64(threshold)];
        let ref_out = reference.eval(&grouped_plan, &params, None).unwrap();

        let mut pb = Vec::new();
        sagax::encode_plan(&grouped_plan, &mut pb).unwrap();
        let mut prep = engine.prepare(&mut ws, &pb).unwrap();
        let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
        let mut sink = ChunkCollector { rows: Vec::new() };
        let mut current: Option<RowPage<'_>> = None;
        let mut answer: Option<sagax::ResumeInput<'_>> = None;
        let mut sent = false;
        loop {
            let input = answer.take().or_else(|| current.map(sagax::ResumeInput::Page));
            match run.resume(input, 4096, &mut sink).unwrap() {
                Step::NeedPage(_) => {
                    if !sent {
                        sent = true;
                        current = Some(RowPage {
                            page_id: 0,
                            entries: &entries,
                        });
                    } else {
                        current = None;
                        answer = Some(sagax::ResumeInput::DecodedRows {
                            rows: Vec::new(),
                            eof: true,
                        });
                    }
                }
                Step::Yield => {}
                Step::Done => break,
                other => prop_assert!(false, "unexpected step {other:?}"),
            }
        }
        run.recycle_into(&mut ws);
        prop_assert_eq!(sink.rows, ref_out);
    }

    #[test]
    fn pbt_plan_artifact_encode_decode_and_tamper_detection(
        payload in prop::collection::vec(any::<u8>(), 1..128),
        key_bytes in any::<[u8; 32]>(),
        flip_idx in 0usize..128,
        flip_bit in 0u8..8,
    ) {
        let art = PlanArtifact::build(
            PlanKey::from_bytes(b"pbt-key"),
            payload.clone(),
            Some(payload.clone()),
            None,
            Some(&key_bytes),
        );

        let mut wire = art.encode();
        prop_assert_eq!(&wire[..4], PLAN_ARTIFACT_MAGIC);

        let decoded = PlanArtifact::decode(&wire).unwrap();
        prop_assert!(decoded.verify(Some(&key_bytes)).is_ok());
        prop_assert_eq!(decoded.plan_bytes, payload);

        let idx = 8 + (flip_idx % (wire.len() - 8));
        wire[idx] ^= 1u8 << flip_bit;
        if let Ok(tampered) = PlanArtifact::decode(&wire) {
            prop_assert!(tampered.verify(Some(&key_bytes)).is_err());
        }
    }
}
