//! A plan handle keeps the dialect it was prepared under: after `update_dialect`, a held plan
//! still answers as the reference evaluator does under the old dialect, on the run path and on
//! the single-document path.

use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, CostClass, DataType, Engine, Expr,
    FieldEncoding, FieldId, FieldSchema, FuncId, FuncMeta, LayoutEncoder, LayoutEncoding,
    LayoutField, LayoutId, LayoutRegistry, LayoutSpec, MemoryCatalog, MemoryRowSink, ParamValue,
    PlanNode, PlanSpec, ReferenceEvaluator, ReferenceHost, Result, ResumeInput, RowEntry, RowPage,
    ScalarValue, SourceId, StandardDialect, Step, TaggedPartHeader,
};
use sagax::{HostStepId, IndexId};

const BUMP: FuncId = FuncId(900_001);

/// A dialect whose `bump` function adds `by`; the name carries `by`, so each `by` has its own digest.
fn dialect(by: i64) -> Arc<StandardDialect> {
    let mut d = StandardDialect::new();
    d.register_fn(
        FuncMeta {
            id: BUMP,
            name: format!("bump_{by}"),
            arg_types: vec![DataType::Int64],
            return_type: DataType::Int64,
            cost: CostClass::Cheap,
            fallible: false,
            strict_null: true,
        },
        Arc::new(move |args: &[ScalarValue]| match &args[0] {
            ScalarValue::Int64(v) => Ok(ScalarValue::Int64(v + by)),
            other => Ok(other.clone()),
        }),
    );
    Arc::new(d)
}

struct Rows(Vec<i64>);

impl ReferenceHost for Rows {
    fn scan_collection(
        &self,
        _: CollectionId,
        _: &[FieldId],
        _: bool,
        _: bool,
    ) -> Result<Vec<Vec<ScalarValue>>> {
        Ok(self
            .0
            .iter()
            .map(|v| vec![ScalarValue::Int64(*v)])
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
    ) -> Result<Vec<Vec<ScalarValue>>> {
        Ok(Vec::new())
    }
    fn lookup_keys(
        &self,
        _: CollectionId,
        _: &[ScalarValue],
        _: &[FieldId],
    ) -> Result<Vec<(ScalarValue, Vec<ScalarValue>)>> {
        Ok(Vec::new())
    }
    fn host_source(&self, _: SourceId) -> Result<Vec<Vec<ScalarValue>>> {
        Ok(Vec::new())
    }
    fn host_step(&self, _: HostStepId, _: &[Vec<ScalarValue>]) -> Result<Vec<Vec<ScalarValue>>> {
        Ok(Vec::new())
    }
}

fn layout() -> LayoutSpec {
    LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: b"DFV\x01".to_vec(),
            has_priority: true,
            has_name: false,
        }),
        fields: vec![LayoutField {
            field_id: FieldId(0),
            wire_tag: 1,
            data_type: DataType::Int64,
            encoding: FieldEncoding::VarIntSigned,
        }],
    }
}

fn plan_spec() -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Eq,
                left: Box::new(Expr::Call {
                    func: BUMP,
                    args: vec![Expr::Column(0)],
                }),
                right: Box::new(Expr::Param(0)),
            }],
        },
    }
}

#[test]
fn a_held_plan_keeps_the_dialect_it_was_prepared_under() {
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "t".to_owned(),
        fields: vec![FieldSchema {
            id: FieldId(0),
            name: "v".to_owned(),
            data_type: DataType::Int64,
            nullable: false,
        }],
    });
    let mut reg = LayoutRegistry::new();
    reg.register(layout());
    let old = dialect(1);
    let engine = Engine::builder()
        .catalog(Arc::new(cat))
        .dialect(old.clone())
        .layouts(Arc::new(reg))
        .cache(CacheConfig::memory().max_memory(1 << 20).build().unwrap())
        .build()
        .unwrap();
    let mut ws = engine.workspace();
    let spec = plan_spec();
    let node = spec.root.clone();
    ws.plan_builder(&spec.param_types)
        .unwrap()
        .finish_node(&node)
        .unwrap();
    let bytes = ws.plan_bytes().to_vec();
    let held = engine.prepare(&mut ws, &bytes).unwrap().keep();

    // bump_1 matches the row 2 (2 + 1 == 3); bump_2 would match the row 1 instead.
    let host = Rows(vec![1, 2, 3]);
    let params = [ParamValue::Int64(3)];
    let under_old = ReferenceEvaluator::new(&*old, &host)
        .eval(&spec, &params, None)
        .unwrap();
    let new = dialect(2);
    let under_new = ReferenceEvaluator::new(&*new, &host)
        .eval(&spec, &params, None)
        .unwrap();
    assert_eq!(under_old, vec![vec![ScalarValue::Int64(2)]]);
    assert_ne!(
        under_old, under_new,
        "the two dialects must differ on this plan"
    );

    engine.update_dialect(new);
    while engine.run_job() {}

    // Run path.
    let rows: Vec<Vec<u8>> = [1i64, 2, 3]
        .iter()
        .map(|v| {
            let mut buf = Vec::new();
            LayoutEncoder::encode_row(&layout(), &[ScalarValue::Int64(*v)], &mut buf).unwrap();
            buf
        })
        .collect();
    let entries: Vec<RowEntry<'_>> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| RowEntry {
            key: &[],
            value: r,
            doc_id: None,
            deleted: false,
            version: i as u64 + 1,
        })
        .collect();
    let mut run = held.start(&ws, &params).unwrap();
    let mut sink = MemoryRowSink::new();
    assert!(matches!(
        run.resume(None, 100, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run.resume(
            Some(ResumeInput::Page(RowPage {
                page_id: 1,
                entries: &entries
            })),
            100,
            &mut sink
        )
        .unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run.resume(
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true
            }),
            100,
            &mut sink
        )
        .unwrap(),
        Step::Done
    ));
    assert_eq!(sink.rows, under_old);
    drop(run);

    // Single-document path: each row against the reference over that one row.
    for (entry, v) in entries.iter().zip([1i64, 2, 3]) {
        let expected = !ReferenceEvaluator::new(&*old, &Rows(vec![v]))
            .eval(&spec, &params, None)
            .unwrap()
            .is_empty();
        assert_eq!(
            held.eval_single_doc(&mut ws, &params, entry).unwrap(),
            expected
        );
    }
}
