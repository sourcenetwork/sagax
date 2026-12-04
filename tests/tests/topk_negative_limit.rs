//! A `TopK` with a negative limit keeps every row after the offset, in reference order, sorts
//! through the spill store instead of holding every row under the ledger, and spends its
//! resume budget on skipped rows too.
mod common;

use std::sync::Arc;

use sagax::{
    CacheConfig, CappedLedger, CollectionId, CollectionSchema, DataType, Engine, Expr, FieldId,
    FieldSchema, LayoutRegistry, MemoryCatalog, MemoryRowSink, MemorySpillStore, NullOrder,
    ParamValue, PlanNode, PlanSpec, ReferenceEvaluator, ResumeInput, ScalarValue, SortDir,
    SortKeySpec, StandardDialect, Step,
};

const COLL: CollectionId = CollectionId(3);
const FIELDS: [FieldId; 2] = [FieldId(0), FieldId(1)];

type Rows = Vec<Vec<ScalarValue>>;

fn engine() -> Engine {
    engine_with(None)
}

fn engine_with(tight: Option<(Arc<CappedLedger>, Arc<MemorySpillStore>)>) -> Engine {
    engine_typed(tight, [DataType::Int64, DataType::Int64])
}

fn engine_typed(
    tight: Option<(Arc<CappedLedger>, Arc<MemorySpillStore>)>,
    types: [DataType; 2],
) -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    let field = |id: u32, name: &str, data_type: DataType, nullable: bool| FieldSchema {
        id: FieldId(id),
        name: name.to_owned(),
        data_type,
        nullable,
    };
    let [t0, t1] = types;
    catalog.insert_collection(CollectionSchema {
        id: COLL,
        name: "t".to_owned(),
        fields: vec![field(0, "k", t0, true), field(1, "v", t1, true)],
    });
    let mut builder = Engine::builder();
    if let Some((ledger, spill)) = tight {
        builder = builder
            .ledger(ledger as Arc<dyn sagax::Ledger>)
            .spill_store(spill as Arc<dyn sagax::SpillStore>)
            .soft_spill_budget(4096);
    }
    builder
        .catalog(Arc::new(catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::new(StandardDialect::new()) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::new(LayoutRegistry::new()))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap()
}

fn spec() -> PlanSpec {
    spec_keys(vec![SortKeySpec {
        expr: Expr::Column(0),
        dir: SortDir::Desc,
        nulls: NullOrder::NullsLast,
    }])
}

fn spec_keys(keys: Vec<SortKeySpec>) -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: PlanNode::TopK {
            input: Box::new(PlanNode::Scan {
                collection: COLL,
                projection: FIELDS.to_vec(),
                reverse: false,
                include_meta: false,
            }),
            keys,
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
    run_on(&engine(), rows, params)
}

fn run_on(eng: &Engine, rows: &Rows, params: &[ParamValue<'_>]) -> Rows {
    run_spec(eng, &spec(), rows, params).0
}

/// Runs `sp` at a resume budget of 256 rows; returns the rows and the count of `Step::Yield`.
fn run_spec(eng: &Engine, sp: &PlanSpec, rows: &Rows, params: &[ParamValue<'_>]) -> (Rows, usize) {
    let mut yields = 0;
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(sp);
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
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
            Step::Yield => yields += 1,
            Step::Done => return (sink.rows, yields),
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

#[test]
fn negative_limit_spills_instead_of_holding_every_row() {
    let rows: Rows = (0..3000i64)
        .map(|i| vec![ScalarValue::Int64((i * 7919) % 211), ScalarValue::Int64(i)])
        .collect();
    let mut host = common::FixtureHost::default();
    host.col_schemas.insert(COLL, FIELDS.to_vec());
    host.collections.insert(COLL, rows.clone());
    for offset in [0, 40] {
        let params = [ParamValue::Int64(-1), ParamValue::Int64(offset)];
        let expected = ReferenceEvaluator::new(&StandardDialect::new(), &host)
            .eval(&spec(), &params, None)
            .expect("reference eval");
        let ledger = Arc::new(CappedLedger::new(160 * 1024));
        let spill = Arc::new(MemorySpillStore::new());
        let eng = engine_with(Some((ledger, Arc::clone(&spill))));
        assert_eq!(run_on(&eng, &rows, &params), expected, "offset {offset}");
    }
}

fn reference(sp: &PlanSpec, host: &common::FixtureHost, params: &[ParamValue<'_>]) -> Rows {
    ReferenceEvaluator::new(&StandardDialect::new(), host)
        .eval(sp, params, None)
        .expect("reference eval")
}

fn tight_engine(types: [DataType; 2]) -> Engine {
    let ledger = Arc::new(CappedLedger::new(160 * 1024));
    engine_typed(Some((ledger, Arc::new(MemorySpillStore::new()))), types)
}

#[test]
fn a_large_offset_yields_while_skipping() {
    let rows: Rows = (0..3000i64)
        .map(|i| vec![ScalarValue::Int64((i * 7919) % 211), ScalarValue::Int64(i)])
        .collect();
    let mut host = common::FixtureHost::default();
    host.col_schemas.insert(COLL, FIELDS.to_vec());
    host.collections.insert(COLL, rows.clone());
    let params = [ParamValue::Int64(-1), ParamValue::Int64(2900)];
    let eng = tight_engine([DataType::Int64, DataType::Int64]);
    let (got, yields) = run_spec(&eng, &spec(), &rows, &params);
    assert_eq!(got, reference(&spec(), &host, &params));
    // The final resume exhausts the cursor and finishes, so it does not yield.
    assert!(yields >= 3000 / 256, "yields {yields}");
}

#[test]
fn negative_limit_spills_long_string_keys_with_nulls_and_two_keys() {
    let rows: Rows = (0..2000i64)
        .map(|i| {
            let k = if i % 13 == 0 {
                ScalarValue::Null
            } else {
                ScalarValue::String(format!(
                    "a-long-shared-string-key-prefix-{:03}",
                    (i * 31) % 97
                ))
            };
            let j = if i % 11 == 0 {
                ScalarValue::Null
            } else {
                ScalarValue::Int64(i % 5)
            };
            vec![k, j]
        })
        .collect();
    let keys = vec![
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
    ];
    let sp = spec_keys(keys);
    let mut host = common::FixtureHost::default();
    host.col_schemas.insert(COLL, FIELDS.to_vec());
    host.collections.insert(COLL, rows.clone());
    for offset in [0, 40] {
        let params = [ParamValue::Int64(-1), ParamValue::Int64(offset)];
        let eng = tight_engine([DataType::String, DataType::Int64]);
        let (got, _) = run_spec(&eng, &sp, &rows, &params);
        assert_eq!(got, reference(&sp, &host, &params), "offset {offset}");
    }
}
