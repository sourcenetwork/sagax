//! A single-document call reads its own heap arguments, not the copies a preceding run on the same
//! workspace left in the argument cache.
use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataChunk, DataType, Engine, Expr,
    FieldEncoding, FieldId, FieldSchema, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId,
    LayoutRegistry, LayoutSpec, MemoryCatalog, ParamValue, PlanNode, PlanSpec, ResumeInput,
    RowEntry, RowPage, RowSink, ScalarValue, SinkStatus, StandardDialect, Step, std_func,
};

#[derive(Default)]
struct CountSink(usize);

impl RowSink for CountSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        let n = chunk.selection.len();
        self.0 += n;
        Ok(Some(n))
    }
    fn emit_row(&mut self, _: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.0 += 1;
        Ok(SinkStatus::Ok)
    }
}

#[test]
fn single_doc_after_a_run_reads_the_new_heap_argument() {
    let docs = CollectionId(9);
    let name = FieldId(3);
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: docs,
        name: "Docs".to_owned(),
        fields: vec![FieldSchema {
            id: name,
            name: "name".to_owned(),
            data_type: DataType::String,
            nullable: true,
        }],
    });
    let layout = LayoutSpec {
        id: LayoutId::CollectionValue(docs),
        encoding: LayoutEncoding::DefraDfv1(vec!["name".to_owned()]),
        fields: vec![LayoutField {
            field_id: name,
            wire_tag: name.0,
            data_type: DataType::String,
            encoding: FieldEncoding::DefraCborScalar,
        }],
    };
    let mut layouts = LayoutRegistry::new();
    layouts.register(layout.clone());
    let engine = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(4 << 20)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let spec = PlanSpec {
        param_types: vec![DataType::String, DataType::String],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: docs,
                projection: vec![name],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Eq,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Call {
                    func: std_func::STR_CONCAT,
                    args: vec![Expr::Param(0), Expr::Param(1)],
                }),
            }],
        },
    };
    let mut bytes = Vec::new();
    sagax::encode_plan(&spec, &mut bytes).unwrap();
    let names: Vec<String> = (0..10).map(|i| format!("doc-{i}")).collect();
    let encoded: Vec<Vec<u8>> = names
        .iter()
        .map(|n| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&layout, &[ScalarValue::String(n.clone())], &mut raw)
                .unwrap();
            raw
        })
        .collect();
    let entries: Vec<RowEntry<'_>> = encoded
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

    let mut ws = engine.workspace();
    let prepared = engine.prepare(&mut ws, &bytes).unwrap();
    let run_args = [ParamValue::String("doc-"), ParamValue::String("7")];
    let mut sink = CountSink::default();
    let mut run = prepared.start_in_workspace(&mut ws, &run_args).unwrap();
    let mut pages = 0u64;
    let mut cur: Option<RowPage<'_>> = None;
    loop {
        match run
            .resume(cur.map(ResumeInput::Page), 1 << 20, &mut sink)
            .unwrap()
        {
            Step::NeedPage(_) => {
                let page: &[RowEntry<'_>] = if pages > 0 { &[] } else { &entries };
                pages += 1;
                cur = Some(RowPage {
                    page_id: pages,
                    entries: page,
                });
            }
            Step::Yield => {}
            Step::Done => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    run.recycle_into(&mut ws);
    assert_eq!(sink.0, 1, "the run keeps doc-7");

    let doc_args = [ParamValue::String("doc-"), ParamValue::String("3")];
    let got: Vec<bool> = entries
        .iter()
        .map(|e| prepared.eval_single_doc(&mut ws, &doc_args, e).unwrap())
        .collect();
    let want: Vec<bool> = names.iter().map(|n| n == "doc-3").collect();
    assert_eq!(got, want, "single doc reads the arguments of this call");
}
