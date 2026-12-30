use std::sync::Arc;

use rapidhash::RapidHashMap;
use sagax_core::{
    AggregateKind, CappedLedger, CollectionId, CollectionSchema, DataType, FieldId, FieldSchema,
    HostStepId, IndexId, Ledger, MemoryCatalog, MemorySpillStore, NullOrder, ParamValue, Result,
    ScalarValue, SortDir, SourceId, SpillStore, StandardDialect,
};
use sagax_data::{
    ColumnBatch, ColumnBufferRef, FieldEncoding, LayoutEncoder, LayoutEncoding, LayoutField,
    LayoutId, LayoutRegistry, LayoutSpec, RowEntry, RowPage, TaggedPartHeader,
};
use sagax_plan::{
    AggSpec, BinaryOp, Expr, JoinKind, PlanNode, PlanSpec, ReferenceEvaluator, ReferenceHost,
    SortKeySpec, TypeChecker, UnnestMode,
};
use sagax_simd::SimdTable;
use sagax_vm::{
    BytecodeProgram, BytecodeVerifier, MemoryRowSink, PipelineDriver, PlanLowerer, ResumeInput,
    Step,
    state::{ExecutionKnobs, NativeHooks},
};

struct DualHost {
    rows: Vec<Vec<ScalarValue>>,
    encoded_rows: Vec<Vec<u8>>,
    layout: LayoutSpec,
}

impl DualHost {
    fn new(rows: Vec<Vec<ScalarValue>>) -> Self {
        let layout = LayoutSpec {
            id: LayoutId::CollectionValue(CollectionId(1)),
            encoding: LayoutEncoding::TaggedPartList(TaggedPartHeader {
                magic: b"DFV\x01".to_vec(),
                has_priority: true,
                has_name: false,
            }),
            fields: vec![
                LayoutField {
                    field_id: FieldId(0),
                    wire_tag: 1,
                    data_type: DataType::String,
                    encoding: FieldEncoding::LengthPrefixedString,
                },
                LayoutField {
                    field_id: FieldId(1),
                    wire_tag: 2,
                    data_type: DataType::Int64,
                    encoding: FieldEncoding::VarIntSigned,
                },
                LayoutField {
                    field_id: FieldId(2),
                    wire_tag: 3,
                    data_type: DataType::String,
                    encoding: FieldEncoding::LengthPrefixedString,
                },
            ],
        };
        let mut encoded_rows = Vec::with_capacity(rows.len());
        for r in &rows {
            let mut buf = Vec::new();
            LayoutEncoder::encode_row(&layout, r, &mut buf).unwrap();
            encoded_rows.push(buf);
        }
        Self {
            rows,
            encoded_rows,
            layout,
        }
    }
}

impl ReferenceHost for DualHost {
    fn scan_collection(
        &self,
        _collection: CollectionId,
        projection: &[FieldId],
        reverse: bool,
        _include_meta: bool,
    ) -> Result<Vec<Vec<ScalarValue>>> {
        let iter: Box<dyn Iterator<Item = &Vec<ScalarValue>>> = if reverse {
            Box::new(self.rows.iter().rev())
        } else {
            Box::new(self.rows.iter())
        };
        Ok(iter
            .map(|r| {
                projection
                    .iter()
                    .map(|fid| r[fid.0 as usize].clone())
                    .collect()
            })
            .collect())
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

fn drive_row_host(
    driver: &mut PipelineDriver,
    host: &DualHost,
    budget: usize,
    sink: &mut MemoryRowSink,
) -> Result<()> {
    let entries: Vec<RowEntry<'_>> = host
        .encoded_rows
        .iter()
        .enumerate()
        .map(|(i, bytes)| RowEntry {
            key: &[],
            value: bytes,
            doc_id: None,
            deleted: false,
            version: i as u64,
        })
        .collect();
    // The page stays with the host and is passed on every call until the next request, except on a
    // call that answers a lookup or a host step.
    let mut current: Option<RowPage<'_>> = None;
    let mut answer: Option<ResumeInput<'_>> = None;
    loop {
        let input = answer.take().or_else(|| current.map(ResumeInput::Page));
        match driver.resume(input, budget, sink)? {
            Step::NeedPage(req) => {
                if req.cursor == 0 {
                    current = Some(RowPage {
                        page_id: 1,
                        entries: &entries,
                    });
                } else {
                    current = None;
                    answer = Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                }
            }
            Step::NeedKeys(kreq) => {
                let pairs = host.lookup_keys(kreq.collection, &kreq.keys, &kreq.projection)?;
                answer = Some(ResumeInput::Keys(pairs));
            }
            Step::Host(hreq) => {
                let extra = host.host_step(hreq.step_id, &hreq.rows)?;
                answer = Some(ResumeInput::HostColumns(extra));
            }
            Step::NeedAccessMask(areq) => {
                let mask = vec![u64::MAX; areq.row_count.div_ceil(64)];
                // Re-answer directly with an all-allow mask in generic test harness.
                match driver.resume(Some(ResumeInput::AccessMask(&mask)), budget, sink)? {
                    Step::Done => return Ok(()),
                    Step::Yield => {}
                    Step::NeedPage(_) => current = None,
                    other => panic!("unexpected step after AccessMask: {other:?}"),
                }
            }
            Step::Yield => {}
            Step::Done => return Ok(()),
            other => panic!("unexpected step: {other:?}"),
        }
    }
}

#[test]
fn bytecode_roundtrip_and_verifier_rejects_bad_slot() {
    let cat = test_catalog();
    let dialect = StandardDialect::new();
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
                op: BinaryOp::Gt,
                left: Box::new(Expr::Column(1)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    };
    let mut prog = PlanLowerer::lower(&plan, &cat, &dialect).unwrap();
    let mut encoded = Vec::new();
    prog.encode(&mut encoded).unwrap();
    let decoded = BytecodeProgram::decode(&encoded).unwrap();
    assert_eq!(prog, decoded);
    BytecodeVerifier::verify(&decoded).unwrap();

    prog.pipelines[0].stages.push(sagax_vm::StageOp::Limit {
        op_index: 99,
        limit_param: 0,
        offset_param: 0,
    });
    assert!(BytecodeVerifier::verify(&prog).is_err());
}

#[test]
fn interpreter_matches_reference_for_row_and_column_inputs_with_spill() {
    let cat = test_catalog();
    let dialect = Arc::new(StandardDialect::new());
    let rows = vec![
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
        vec![
            ScalarValue::String("u4".to_owned()),
            ScalarValue::Int64(42),
            ScalarValue::String("sales".to_owned()),
        ],
    ];
    let host = DualHost::new(rows);
    let mut reg = LayoutRegistry::new();
    reg.register(host.layout.clone());
    let layouts = Arc::new(reg);

    let plan = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Sort {
            input: Box::new(PlanNode::Aggregate {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1), FieldId(2)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: vec![Expr::Binary {
                        op: BinaryOp::Ge,
                        left: Box::new(Expr::Column(1)),
                        right: Box::new(Expr::Param(0)),
                    }],
                }),
                group_by: vec![Expr::Column(2)],
                aggs: vec![AggSpec {
                    kind: AggregateKind::Sum,
                    expr: Some(Expr::Column(1)),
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

    TypeChecker::check(&plan, &cat, &*dialect).unwrap();
    let prog = Arc::new(PlanLowerer::lower(&plan, &cat, &*dialect).unwrap());

    let reference = ReferenceEvaluator::new(&*dialect, &host);
    let expected = reference
        .eval(&plan, &[ParamValue::Int64(20)], None)
        .unwrap();

    // Run on row host with tight soft_spill_budget to force spilling and yield every 1 row.
    let ledger: Arc<dyn Ledger> = Arc::new(CappedLedger::new(64 * 1024));
    let spill: Arc<dyn SpillStore> = Arc::new(MemorySpillStore::new());
    let mut driver = PipelineDriver::new(
        Arc::clone(&prog),
        &[ParamValue::Int64(20)],
        Arc::clone(&dialect) as Arc<dyn sagax_core::Dialect>,
        Arc::clone(&layouts),
        None,
        Arc::clone(&ledger),
        Arc::clone(&spill),
        SimdTable::detect(sagax_core::SimdTier::Avx512),
        ExecutionKnobs {
            chunk_cap: 2,
            ..ExecutionKnobs::default()
        },
        NativeHooks::default(),
        128,
    )
    .unwrap();
    let mut row_sink = MemoryRowSink::with_yield_every(1);
    drive_row_host(&mut driver, &host, 1, &mut row_sink).unwrap();
    assert_eq!(row_sink.rows, expected);
    assert_eq!(ledger.used_bytes(), 0);

    // Run same program over lent ColumnBatch!
    let offsets_id = [0i32, 2, 4, 6, 8];
    let data_id = b"u1u2u3u4";
    let ages = [25i64, 35, 19, 42];
    let offsets_dept = [0i32, 3, 6, 11, 16];
    let data_dept = b"engengsalessales";
    let cols = [
        (
            FieldId(0),
            ColumnBufferRef::Utf8 {
                offsets: &offsets_id,
                data: data_id,
                validity: &[],
            },
        ),
        (
            FieldId(1),
            ColumnBufferRef::Int64 {
                values: &ages,
                validity: &[],
            },
        ),
        (
            FieldId(2),
            ColumnBufferRef::Utf8 {
                offsets: &offsets_dept,
                data: data_dept,
                validity: &[],
            },
        ),
    ];
    let batch = ColumnBatch {
        columns: &cols,
        len: 4,
    };
    let mut col_driver = PipelineDriver::new(
        prog,
        &[ParamValue::Int64(20)],
        dialect,
        layouts,
        None,
        ledger,
        spill,
        SimdTable::scalar(),
        ExecutionKnobs::default(),
        NativeHooks::default(),
        4096,
    )
    .unwrap();
    let mut col_sink = MemoryRowSink::new();
    let Step::NeedPage(_) = col_driver.resume(None, 100, &mut col_sink).unwrap() else {
        panic!("expected NeedPage");
    };
    assert!(matches!(
        col_driver
            .resume(Some(ResumeInput::Batch(batch)), 100, &mut col_sink)
            .unwrap(),
        Step::NeedPage(_)
    ));
    let step = col_driver
        .resume(
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true,
            }),
            100,
            &mut col_sink,
        )
        .unwrap();
    assert!(matches!(step, Step::Done));
    assert_eq!(col_sink.rows, expected);
}

#[test]
fn lookup_join_and_unnest_match_reference() {
    let cat = test_catalog();
    let dialect = Arc::new(StandardDialect::new());
    let rows = vec![
        vec![
            ScalarValue::String("u1".to_owned()),
            ScalarValue::Int64(25),
            ScalarValue::String("eng".to_owned()),
        ],
        vec![
            ScalarValue::String("u2".to_owned()),
            ScalarValue::Int64(35),
            ScalarValue::String("sales".to_owned()),
        ],
    ];
    let host = DualHost::new(rows);
    let mut reg = LayoutRegistry::new();
    reg.register(host.layout.clone());
    let layouts = Arc::new(reg);

    let plan = PlanSpec {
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
    let prog = Arc::new(PlanLowerer::lower(&plan, &cat, &*dialect).unwrap());
    let expected = ReferenceEvaluator::new(&*dialect, &host)
        .eval(&plan, &[], None)
        .unwrap();

    let mut driver = PipelineDriver::new(
        prog,
        &[],
        dialect,
        layouts,
        None,
        Arc::new(CappedLedger::new(64 * 1024)),
        Arc::new(MemorySpillStore::new()),
        SimdTable::scalar(),
        ExecutionKnobs::default(),
        NativeHooks::default(),
        4096,
    )
    .unwrap();
    let mut sink = MemoryRowSink::new();
    drive_row_host(&mut driver, &host, 64, &mut sink).unwrap();
    assert_eq!(sink.rows, expected);

    // KeptInput + Unnest
    let unnest_plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Unnest {
            input: Box::new(PlanNode::KeptInput {
                schema: vec![DataType::List(Box::new(DataType::Int64))],
            }),
            col_idx: 0,
            mode: UnnestMode::List,
        },
    };
    let uprog = Arc::new(PlanLowerer::lower(&unnest_plan, &cat, &StandardDialect::new()).unwrap());
    let mut udriver = PipelineDriver::new(
        uprog,
        &[],
        Arc::new(StandardDialect::new()),
        Arc::new(LayoutRegistry::new()),
        None,
        Arc::new(CappedLedger::new(64 * 1024)),
        Arc::new(MemorySpillStore::new()),
        SimdTable::scalar(),
        ExecutionKnobs::default(),
        NativeHooks::default(),
        4096,
    )
    .unwrap();
    let mut usink = MemoryRowSink::new();
    assert!(matches!(
        udriver.resume(None, 100, &mut usink).unwrap(),
        Step::NeedPage(_)
    ));
    let step = udriver
        .resume(
            Some(ResumeInput::DecodedRows {
                rows: vec![vec![ScalarValue::List(vec![
                    ScalarValue::Int64(10),
                    ScalarValue::Int64(20),
                ])]],
                eof: true,
            }),
            100,
            &mut usink,
        )
        .unwrap();
    assert!(matches!(step, Step::Done));
    assert_eq!(
        usink.rows,
        vec![vec![ScalarValue::Int64(10)], vec![ScalarValue::Int64(20)]]
    );
}

#[test]
fn direct_chunk_sink_topk_and_fast_groupby_paths() {
    use sagax_data::vector::ColumnData;
    use sagax_vm::blocking::BoundedTopK;
    use sagax_vm::{RowSink, SinkStatus};

    struct ChunkCountSink {
        chunk_calls: usize,
        rows_out: Vec<i64>,
    }
    impl RowSink for ChunkCountSink {
        fn emit_chunk(&mut self, chunk: &sagax_data::DataChunk) -> Result<Option<usize>> {
            self.chunk_calls += 1;
            let ColumnData::Int64(vals) = &chunk.columns[0].data else {
                return Ok(None);
            };
            for pos in 0..chunk.selection.len() {
                let phys = chunk.selection.get(pos) as usize;
                self.rows_out.push(vals[phys]);
            }
            Ok(Some(chunk.selection.len()))
        }
        fn emit_row(&mut self, _row: &[ScalarValue]) -> Result<SinkStatus> {
            panic!("emit_chunk should bypass emit_row");
        }
    }

    let mut topk = BoundedTopK::new(2, 0);
    assert!(topk.would_accept(&[0, 5], &[]));
    topk.push(vec![0, 5], vec![ScalarValue::Int64(5)]).unwrap();
    topk.push(vec![0, 2], vec![ScalarValue::Int64(2)]).unwrap();
    assert!(!topk.would_accept(&[0, 9], &[]));
    assert!(topk.would_accept(&[0, 1], &[]));
    topk.push(vec![0, 1], vec![ScalarValue::Int64(1)]).unwrap();
    let kept = topk.finish();
    assert_eq!(
        kept,
        vec![vec![ScalarValue::Int64(1)], vec![ScalarValue::Int64(2)]]
    );

    let cat = test_catalog();
    let dialect = Arc::new(StandardDialect::new());
    let rows = vec![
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
            ScalarValue::Int64(45),
            ScalarValue::String("sales".to_owned()),
        ],
    ];
    let host = DualHost::new(rows);
    let mut layouts = LayoutRegistry::new();
    layouts.register(host.layout.clone());
    let layouts = Arc::new(layouts);

    let scan_plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(1)],
            reverse: false,
            include_meta: false,
        },
    };
    let prog = Arc::new(PlanLowerer::lower(&scan_plan, &cat, &*dialect).unwrap());
    let mut driver = PipelineDriver::new(
        prog,
        &[],
        Arc::clone(&dialect) as Arc<dyn sagax_core::Dialect>,
        Arc::clone(&layouts),
        None,
        Arc::new(sagax_core::UnlimitedLedger::new()),
        Arc::new(MemorySpillStore::new()),
        SimdTable::detect(sagax_core::SimdTier::Scalar),
        ExecutionKnobs::default(),
        NativeHooks::default(),
        1024 * 1024,
    )
    .unwrap();
    let mut csink = ChunkCountSink {
        chunk_calls: 0,
        rows_out: Vec::new(),
    };
    let entries: Vec<RowEntry<'_>> = host
        .encoded_rows
        .iter()
        .map(|b| RowEntry {
            key: &[],
            value: b.as_slice(),
            doc_id: None,
            deleted: false,
            version: 1,
        })
        .collect();
    assert!(matches!(
        driver.resume(None, 100, &mut csink).unwrap(),
        Step::NeedPage(_)
    ));
    let step = driver
        .resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 0,
                entries: &entries,
            })),
            100,
            &mut csink,
        )
        .unwrap();
    assert!(matches!(step, Step::NeedPage(_)));
    let done = driver
        .resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 1,
                entries: &[],
            })),
            100,
            &mut csink,
        )
        .unwrap();
    assert!(matches!(done, Step::Done));
    assert_eq!(csink.chunk_calls, 1);
    assert_eq!(csink.rows_out, vec![25, 35, 45]);

    let reference = ReferenceEvaluator::new(&*dialect, &host);

    // Ungrouped COUNT/SUM/AVG vectorized fast path vs ReferenceEvaluator
    let ungrouped_plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Aggregate {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1)],
                reverse: false,
                include_meta: false,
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
                AggSpec {
                    kind: AggregateKind::Avg,
                    expr: Some(Expr::Column(0)),
                    filter: None,
                },
            ],
            keep_group_members: false,
        },
    };
    let ref_rows = reference.eval(&ungrouped_plan, &[], None).unwrap();
    let uprog = Arc::new(PlanLowerer::lower(&ungrouped_plan, &cat, &*dialect).unwrap());
    let mut udrv = PipelineDriver::new(
        uprog,
        &[],
        Arc::clone(&dialect) as Arc<dyn sagax_core::Dialect>,
        Arc::clone(&layouts),
        None,
        Arc::new(sagax_core::UnlimitedLedger::new()),
        Arc::new(MemorySpillStore::new()),
        SimdTable::detect(sagax_core::SimdTier::Avx512),
        ExecutionKnobs::default(),
        NativeHooks::default(),
        1024 * 1024,
    )
    .unwrap();
    let mut usink = MemoryRowSink::new();
    drive_row_host(&mut udrv, &host, 100, &mut usink).unwrap();
    assert_eq!(usink.rows, ref_rows);

    // Single UTF-8 GroupBy borrowed-key fast path vs ReferenceEvaluator
    let grouped_plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Sort {
            input: Box::new(PlanNode::Aggregate {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(2)],
                    reverse: false,
                    include_meta: false,
                }),
                group_by: vec![Expr::Column(1)],
                aggs: vec![AggSpec {
                    kind: AggregateKind::Count,
                    expr: None,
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
    let g_ref = reference.eval(&grouped_plan, &[], None).unwrap();
    let gprog = Arc::new(PlanLowerer::lower(&grouped_plan, &cat, &*dialect).unwrap());
    let mut gdrv = PipelineDriver::new(
        gprog,
        &[],
        Arc::clone(&dialect) as Arc<dyn sagax_core::Dialect>,
        Arc::clone(&layouts),
        None,
        Arc::new(sagax_core::UnlimitedLedger::new()),
        Arc::new(MemorySpillStore::new()),
        SimdTable::detect(sagax_core::SimdTier::Avx512),
        ExecutionKnobs::default(),
        NativeHooks::default(),
        1024 * 1024,
    )
    .unwrap();
    let mut gsink = MemoryRowSink::new();
    drive_row_host(&mut gdrv, &host, 100, &mut gsink).unwrap();
    assert_eq!(gsink.rows, g_ref);
}
