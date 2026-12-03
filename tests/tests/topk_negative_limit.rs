//! A `TopK` with a negative limit keeps every row after the offset, as the reference evaluator
//! does; the engine used to clamp the limit to zero and return nothing.
mod common;

use std::sync::Arc;

use sagax::{
    CacheConfig, CollectionId, CollectionSchema, DataType, Engine, Expr, FieldId, FieldSchema,
    LayoutRegistry, MemoryCatalog, MemoryRowSink, NullOrder, ParamValue, PlanNode, PlanSpec,
    ReferenceEvaluator, ResumeInput, ScalarValue, SortDir, SortKeySpec, StandardDialect, Step,
};

const COLL: CollectionId = CollectionId(3);
const FIELDS: [FieldId; 2] = [FieldId(0), FieldId(1)];

type Rows = Vec<Vec<ScalarValue>>;

fn engine() -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    let field = |id: u32, name: &str| FieldSchema {
        id: FieldId(id),
        name: name.to_owned(),
        data_type: DataType::Int64,
        nullable: false,
    };
    catalog.insert_collection(CollectionSchema {
        id: COLL,
        name: "t".to_owned(),
        fields: vec![field(0, "k"), field(1, "v")],
    });
    Engine::builder()
        .catalog(Arc::new(catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::new(StandardDialect::new()) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::new(LayoutRegistry::new()))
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

fn spec() -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::TopK {
            input: Box::new(PlanNode::Scan {
                collection: COLL,
                projection: FIELDS.to_vec(),
                reverse: false,
                include_meta: false,
            }),
            keys: vec![SortKeySpec {
                expr: Expr::Column(0),
                dir: SortDir::Desc,
                nulls: NullOrder::NullsLast,
            }],
            limit_param: 0,
            offset_param: 1,
        },
    }
}

fn data() -> Rows {
    [5, 3, 9, 1, 7, 3, 8]
        .iter()
        .enumerate()
        .map(|(i, &k)| vec![ScalarValue::Int64(k), ScalarValue::Int64(i as i64)])
        .collect()
}

fn run_engine(rows: &Rows, params: &[ParamValue<'_>]) -> Rows {
    let eng = engine();
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(&spec());
    let mut prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, params).unwrap();
    let mut sink = MemoryRowSink::default();
    let mut input = None;
    loop {
        match run.resume(input.take(), 256, &mut sink).unwrap() {
            Step::NeedPage(req) => {
                let page = if req.cursor == 0 {
                    rows.clone()
                } else {
                    Vec::new()
                };
                input = Some(ResumeInput::DecodedRows {
                    rows: page,
                    eof: true,
                });
            }
            Step::Yield => {}
            Step::Done => return sink.rows,
            other => panic!("unexpected step: {other:?}"),
        }
    }
}

fn check(limit: i64, offset: i64) {
    let rows = data();
    let params = [ParamValue::Int64(limit), ParamValue::Int64(offset)];
    let mut host = common::FixtureHost::default();
    host.col_schemas.insert(COLL, FIELDS.to_vec());
    host.collections.insert(COLL, rows.clone());
    let expected = ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(&spec(), &params, None)
        .expect("reference eval");
    assert_eq!(
        run_engine(&rows, &params),
        expected,
        "limit {limit} offset {offset}"
    );
}

#[test]
fn negative_limit_keeps_every_row() {
    check(-1, 0);
    check(-7, 0);
}

#[test]
fn negative_limit_with_offset_skips_then_keeps_the_rest() {
    check(-1, 2);
    check(-1, 100);
}

#[test]
fn non_negative_limits_still_match() {
    check(0, 0);
    check(3, 1);
}
