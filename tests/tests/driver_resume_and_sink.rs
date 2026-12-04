//! Mid-batch yields of a lent column batch must neither lose, repeat, nor reorder rows.

mod common;

use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, ColumnData, DataChunk, DataType, Engine,
    ExecutionKnobs, Expr, FieldId, FieldSchema, MemoryCatalog, MemoryRowSink, NullOrder,
    ParamValue, PlanNode, PlanSpec, ReferenceEvaluator, ResumeInput, RowSink, ScalarValue,
    SelectionMode, SinkStatus, SortDir, SortKeySpec, StandardDialect, Step,
};
use sagax_data::{ColumnBatch, ColumnBufferRef};

const N: usize = 5000;

fn catalog() -> Arc<MemoryCatalog> {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "T".to_owned(),
        fields: [1u32, 2]
            .into_iter()
            .map(|i| FieldSchema {
                id: FieldId(i),
                name: format!("c{i}"),
                data_type: DataType::Int64,
                nullable: false,
            })
            .collect(),
    });
    Arc::new(catalog)
}

fn engine() -> Engine {
    engine_with(ExecutionKnobs::default())
}

fn engine_with(knobs: ExecutionKnobs) -> Engine {
    Engine::builder()
        .knobs(knobs)
        .catalog(catalog() as Arc<dyn sagax::Catalog>)
        .dialect(Arc::new(StandardDialect::new()))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .build()
                .unwrap(),
        )
        .compile_threshold_ns(u64::MAX)
        .build()
        .unwrap()
}

fn data() -> (Vec<i64>, Vec<i64>) {
    let ids: Vec<i64> = (0..N as i64).collect();
    let vs = ids.iter().map(|i| (i * 7) % 100).collect();
    (ids, vs)
}

fn expected(spec: &PlanSpec, params: &[ParamValue<'_>]) -> Vec<Vec<ScalarValue>> {
    let (ids, vs) = data();
    let mut host = common::FixtureHost::default();
    host.col_schemas
        .insert(CollectionId(1), vec![FieldId(1), FieldId(2)]);
    host.collections.insert(
        CollectionId(1),
        ids.iter()
            .zip(&vs)
            .map(|(a, b)| vec![ScalarValue::Int64(*a), ScalarValue::Int64(*b)])
            .collect(),
    );
    ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(spec, params, None)
        .unwrap()
}

fn scan() -> PlanNode {
    PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(1), FieldId(2)],
        reverse: false,
        include_meta: false,
    }
}

fn filtered() -> PlanNode {
    PlanNode::Filter {
        input: Box::new(scan()),
        predicates: vec![Expr::Binary {
            op: BinaryOp::Lt,
            left: Box::new(Expr::Column(1)),
            right: Box::new(Expr::Param(0)),
        }],
    }
}

/// One lent batch of `N` rows, then end of input; every other resume continues without input.
fn run_batch(spec: &PlanSpec, params: &[ParamValue<'_>], budget: usize, sink: &mut dyn RowSink) {
    run_batch_with(spec, params, budget, sink, ExecutionKnobs::default());
}

fn run_batch_with(
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
    budget: usize,
    sink: &mut dyn RowSink,
    knobs: ExecutionKnobs,
) {
    let (ids, vs) = data();
    let cols = [
        (
            FieldId(1),
            ColumnBufferRef::Int64 {
                values: &ids,
                validity: &[],
            },
        ),
        (
            FieldId(2),
            ColumnBufferRef::Int64 {
                values: &vs,
                validity: &[],
            },
        ),
    ];
    let eng = engine_with(knobs);
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(spec);
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, params).unwrap();
    let mut sent = false;
    // The batch stays with the host and is passed on every call until the next request.
    let mut current: Option<ColumnBatch<'_>> = None;
    let mut answer = None;
    for _ in 0..1_000_000 {
        let input = answer.take().or_else(|| current.map(ResumeInput::Batch));
        match run.resume(input, budget, sink).unwrap() {
            Step::NeedPage(_) if !sent => {
                sent = true;
                current = Some(ColumnBatch {
                    columns: &cols,
                    len: N,
                });
            }
            Step::NeedPage(_) => {
                current = None;
                answer = Some(ResumeInput::DecodedRows {
                    rows: Vec::new(),
                    eof: true,
                });
            }
            Step::Yield => {}
            Step::Done => return,
            other => panic!("unexpected step {other:?}"),
        }
    }
    panic!("did not finish");
}

fn check_batch(spec: PlanSpec, params: &[ParamValue<'_>]) {
    let want = expected(&spec, params);
    for budget in [7usize, 100, 4096] {
        let mut sink = MemoryRowSink::default();
        run_batch(&spec, params, budget, &mut sink);
        assert_eq!(sink.rows, want, "small budget {budget}");
    }
    for every in [1usize, 37, 1500] {
        let mut sink = MemoryRowSink::with_yield_every(every);
        run_batch(&spec, params, 4096, &mut sink);
        assert_eq!(sink.rows, want, "sink full every {every}");
    }
}

fn spec(root: PlanNode) -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Int64],
        root,
    }
}

#[test]
fn lent_batch_resumes_remainder_staged_filter_path() {
    // Predicate column 1 is not projected out: exercises the staged path with a dropped column.
    let root = PlanNode::Project {
        input: Box::new(filtered()),
        exprs: vec![Expr::Column(0)],
    };
    check_batch(spec(root), &[ParamValue::Int64(50)]);
}

#[test]
fn lent_batch_resumes_remainder_projecting_the_predicate_column() {
    // Column 1 is read by the predicate and emitted: its values must survive a mid-batch stop.
    let root = PlanNode::Project {
        input: Box::new(filtered()),
        exprs: vec![Expr::Column(1), Expr::Column(0)],
    };
    check_batch(spec(root), &[ParamValue::Int64(50)]);
}

#[test]
fn lent_batch_resumes_remainder_plain_project_path() {
    let root = PlanNode::Project {
        input: Box::new(scan()),
        exprs: vec![Expr::Column(1), Expr::Column(0)],
    };
    check_batch(spec(root), &[ParamValue::Int64(0)]);
}

#[test]
fn lent_batch_resumes_remainder_with_blocking_sink() {
    let root = PlanNode::Sort {
        input: Box::new(PlanNode::Project {
            input: Box::new(filtered()),
            exprs: vec![Expr::Column(1), Expr::Column(0)],
        }),
        keys: vec![
            SortKeySpec {
                expr: Expr::Column(0),
                dir: SortDir::Desc,
                nulls: NullOrder::NullsLast,
            },
            SortKeySpec {
                expr: Expr::Column(1),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsFirst,
            },
        ],
        prefix_sorted_len: 0,
    };
    check_batch(spec(root), &[ParamValue::Int64(50)]);
}

/// Takes at most `take` rows of each chunk and checks that every chunk it is handed carries a
/// flat or index selection, never bits.
struct IndexOnlySink {
    firsts: Vec<i64>,
    take: usize,
    chunks: usize,
}

impl RowSink for IndexOnlySink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        assert!(
            chunk.selection.is_flat() || chunk.selection.indices().is_some(),
            "a sink was handed a bits selection"
        );
        self.chunks += 1;
        let n = chunk.selection.len().min(self.take);
        let ColumnData::Int64(values) = &chunk.columns[0].data else {
            panic!("column 0 is Int64");
        };
        for pos in 0..n {
            self.firsts.push(values[chunk.selection.get(pos) as usize]);
        }
        Ok(Some(n))
    }

    fn emit_row(&mut self, row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        let ScalarValue::Int64(v) = row[0] else {
            panic!("column 0 is Int64");
        };
        self.firsts.push(v);
        Ok(SinkStatus::Ok)
    }
}

#[test]
fn a_bits_selection_reaches_the_sink_and_a_held_chunk_as_indices() {
    let spec = spec(filtered());
    let params = [ParamValue::Int64(50)];
    let want: Vec<i64> = expected(&spec, &params)
        .into_iter()
        .map(|r| match r[0] {
            ScalarValue::Int64(v) => v,
            _ => panic!("column 0 is Int64"),
        })
        .collect();
    let knobs = ExecutionKnobs {
        bitmap_threshold: 0.0,
        selection_mode: SelectionMode::Bitmap,
        ..ExecutionKnobs::default()
    };
    // `take` 3 stops inside every chunk, so the rest is delivered from a held chunk on later resumes.
    for take in [usize::MAX, 3] {
        let mut sink = IndexOnlySink {
            firsts: Vec::new(),
            take,
            chunks: 0,
        };
        run_batch_with(&spec, &params, 4096, &mut sink, knobs);
        assert!(sink.chunks > 0, "take {take}: the chunk path was not used");
        assert_eq!(sink.firsts, want, "take {take}");
    }
}
