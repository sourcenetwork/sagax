//! A sink accepting only part of a chunk through `emit_chunk` must still receive every row once, in order.

mod common;

use std::sync::Arc;

use sagax::{
    CacheConfig, CollectionId, CollectionSchema, DataType, Engine, Expr, FieldId, FieldSchema,
    MemoryCatalog, PlanNode, PlanSpec, ResumeInput, RowSink, ScalarValue, SinkStatus,
    StandardDialect, Step,
};
use sagax_data::DataChunk;

const N: i64 = 3000;

/// Sink accepting at most `take` rows of each chunk through `emit_chunk`.
struct PartialChunkSink {
    take: usize,
    rows: Vec<Vec<ScalarValue>>,
}

impl RowSink for PartialChunkSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        let n = chunk.selection.len().min(self.take);
        for pos in 0..n {
            let phys = chunk.selection.get(pos) as usize;
            self.rows.push(
                chunk
                    .columns
                    .iter()
                    .map(|c| unsafe { c.get_scalar(phys) })
                    .collect(),
            );
        }
        Ok(Some(n))
    }

    fn emit_row(&mut self, row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows.push(row.to_vec());
        Ok(SinkStatus::Ok)
    }
}

fn run(take: usize) -> Vec<Vec<ScalarValue>> {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "T".to_owned(),
        fields: vec![FieldSchema {
            id: FieldId(1),
            name: "id".to_owned(),
            data_type: DataType::Int64,
            nullable: false,
        }],
    });
    let eng = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    let spec = PlanSpec {
        param_types: vec![],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(1)],
                reverse: false,
                include_meta: false,
            }),
            exprs: vec![Expr::Column(0)],
        },
    };
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(&spec);
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, &[]).unwrap();
    let mut sink = PartialChunkSink {
        take,
        rows: Vec::new(),
    };
    let mut rows = Some(
        (0..N)
            .map(|i| vec![ScalarValue::Int64(i)])
            .collect::<Vec<_>>(),
    );
    let mut input = None;
    for _ in 0..1_000_000 {
        match run.resume(input.take(), 4096, &mut sink).unwrap() {
            Step::NeedPage(_) => {
                input = Some(match rows.take() {
                    Some(rows) => ResumeInput::DecodedRows { rows, eof: false },
                    None => ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    },
                });
            }
            Step::Yield => {}
            Step::Done => return sink.rows,
            other => panic!("unexpected step {other:?}"),
        }
    }
    panic!("did not finish");
}

#[test]
fn partial_emit_chunk_acceptance_loses_no_rows() {
    let want: Vec<Vec<ScalarValue>> = (0..N).map(|i| vec![ScalarValue::Int64(i)]).collect();
    for take in [1usize, 10, 300] {
        assert_eq!(run(take), want, "partial take {take}");
    }
}
