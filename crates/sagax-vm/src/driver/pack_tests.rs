//! A call never returns while the pack holds a view into the host's input.

use std::sync::Arc;

use sagax_core::{
    CappedLedger, CollectionId, CollectionSchema, DataType, FieldId, FieldSchema, Ledger,
    MemoryCatalog, MemorySpillStore, NullOrder, ParamValue, ScalarValue, SortDir, SpillStore,
    StandardDialect,
};
use sagax_data::{
    FieldEncoding, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry,
    LayoutSpec, RowEntry, RowPage,
};
use sagax_plan::{BinaryOp, Expr, PlanNode, PlanSpec, SortKeySpec, TypeChecker};
use sagax_simd::SimdTable;

use super::{MemoryRowSink, PipelineDriver, ResumeInput, Step};
use crate::PlanLowerer;
use crate::state::{ExecutionKnobs, NativeHooks};

const COLLECTION: CollectionId = CollectionId(7);
const PAGE: usize = 250;

#[test]
fn a_yield_leaves_no_view_into_the_input_in_the_pack() {
    let n = 2000usize;
    let field = |fid: u32, data_type| LayoutField {
        field_id: FieldId(fid),
        wire_tag: fid,
        data_type,
        encoding: FieldEncoding::DefraCborScalar,
    };
    let layout = LayoutSpec {
        id: LayoutId::CollectionValue(COLLECTION),
        encoding: LayoutEncoding::DefraDfv1(vec!["a".to_owned(), "b".to_owned()]),
        fields: vec![field(1, DataType::Int64), field(2, DataType::String)],
    };
    let docs: Vec<Vec<u8>> = (0..n)
        .map(|i| {
            let k = (i * 7919 % n) as i64;
            let row = vec![
                ScalarValue::Int64(k),
                ScalarValue::String(format!("long-string-value-{k:06}")),
            ];
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&layout, &row, &mut raw).unwrap();
            raw
        })
        .collect();
    let mut cat = MemoryCatalog::new(1);
    let schema_field = |id: u32, name: &str, data_type| FieldSchema {
        id: FieldId(id),
        name: name.to_owned(),
        data_type,
        nullable: false,
    };
    cat.insert_collection(CollectionSchema {
        id: COLLECTION,
        name: "strings".to_owned(),
        fields: vec![
            schema_field(1, "a", DataType::Int64),
            schema_field(2, "b", DataType::String),
        ],
    });
    let plan = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Sort {
            input: Box::new(PlanNode::Project {
                input: Box::new(PlanNode::Filter {
                    input: Box::new(PlanNode::Scan {
                        collection: COLLECTION,
                        projection: vec![FieldId(1), FieldId(2)],
                        reverse: false,
                        include_meta: false,
                    }),
                    predicates: vec![Expr::Binary {
                        op: BinaryOp::Lt,
                        left: Box::new(Expr::Column(0)),
                        right: Box::new(Expr::Param(0)),
                    }],
                }),
                exprs: vec![Expr::Column(1), Expr::Column(0)],
            }),
            keys: vec![SortKeySpec {
                expr: Expr::Column(0),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsLast,
            }],
            prefix_sorted_len: 0,
        },
    };
    let dialect = Arc::new(StandardDialect::new());
    TypeChecker::check(&plan, &cat, &*dialect).unwrap();
    let prog = Arc::new(PlanLowerer::lower(&plan, &cat, &*dialect).unwrap());
    let mut reg = LayoutRegistry::new();
    reg.register(layout);
    let ledger: Arc<dyn Ledger> = Arc::new(CappedLedger::new(8 * 1024 * 1024));
    let spill: Arc<dyn SpillStore> = Arc::new(MemorySpillStore::new());
    let params = [ParamValue::Int64(100)];
    let mut driver = PipelineDriver::new(
        prog,
        &params,
        dialect,
        Arc::new(reg),
        None,
        ledger,
        spill,
        SimdTable::scalar(),
        ExecutionKnobs {
            chunk_cap: 16,
            ..ExecutionKnobs::default()
        },
        NativeHooks::default(),
        1 << 20,
    )
    .unwrap();

    let entries: Vec<RowEntry<'_>> = docs
        .iter()
        .enumerate()
        .map(|(i, raw)| RowEntry {
            key: &[],
            value: raw,
            doc_id: None,
            deleted: false,
            version: i as u64 + 1,
        })
        .collect();
    let mut sink = MemoryRowSink::default();
    let mut page: Option<RowPage<'_>> = None;
    let mut answer: Option<ResumeInput<'_>> = None;
    let mut yields = 0;
    loop {
        let input = answer.take().or_else(|| page.map(ResumeInput::Page));
        match driver.resume(input, 1, &mut sink).unwrap() {
            Step::NeedPage(req) => {
                let at = (req.cursor as usize * PAGE).min(n);
                let end = (at + PAGE).min(n);
                page = (at < end).then(|| RowPage {
                    page_id: req.cursor + 1,
                    entries: &entries[at..end],
                });
                if page.is_none() {
                    answer = Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                }
            }
            Step::Yield => {
                yields += 1;
                assert!(!driver.core.scratch.pack_input_views);
            }
            Step::Done => break,
            other => panic!("unexpected step: {other:?}"),
        }
    }
    assert!(yields > 0);
    assert_eq!(sink.rows.len(), 100);
}
