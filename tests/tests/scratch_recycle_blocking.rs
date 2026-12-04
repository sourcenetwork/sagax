//! A workspace reused after a run was recycled with a blocking sink active, or ended in an error,
//! returns the right rows on its next run and holds no ledger bytes after each recycle.
mod common;

use std::sync::Arc;

use sagax::{
    CacheConfig, CappedLedger, CollectionId, CollectionSchema, DataType, Engine, Expr,
    FieldEncoding, FieldId, FieldSchema, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId,
    LayoutRegistry, LayoutSpec, Ledger, MemoryCatalog, MemoryRowSink, NullOrder, ParamValue,
    PlanNode, PlanSpec, ReferenceEvaluator, ResumeInput, RowEntry, RowPage, ScalarValue, SortDir,
    SortKeySpec, StandardDialect, Step,
};

const COLL: CollectionId = CollectionId(20);
const FIELDS: [FieldId; 2] = [FieldId(1), FieldId(2)];
const ROWS: usize = 600;
const PAGE: usize = 250;

type Rows = Vec<Vec<ScalarValue>>;

fn layout() -> LayoutSpec {
    let field = |fid: u32, data_type| LayoutField {
        field_id: FieldId(fid),
        wire_tag: fid,
        data_type,
        encoding: FieldEncoding::DefraCborScalar,
    };
    LayoutSpec {
        id: LayoutId::CollectionValue(COLL),
        encoding: LayoutEncoding::DefraDfv1(vec!["a".to_owned(), "b".to_owned()]),
        fields: vec![field(1, DataType::Int64), field(2, DataType::String)],
    }
}

fn engine(ledger: &Arc<CappedLedger>) -> Engine {
    let field = |fid: u32, n: &str, data_type| FieldSchema {
        id: FieldId(fid),
        name: n.to_owned(),
        data_type,
        nullable: false,
    };
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: COLL,
        name: "strings".to_owned(),
        fields: vec![
            field(1, "a", DataType::Int64),
            field(2, "b", DataType::String),
        ],
    });
    let mut layouts = LayoutRegistry::new();
    layouts.register(layout());
    Engine::builder()
        .catalog(Arc::new(catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::new(StandardDialect::new()) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::new(layouts))
        .ledger(Arc::clone(ledger) as Arc<dyn Ledger>)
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

fn data() -> Rows {
    (0..ROWS)
        .map(|i| {
            let k = ((i * 7919) % ROWS) as i64;
            vec![
                ScalarValue::Int64(k),
                ScalarValue::String(format!("value-{k:06}")),
            ]
        })
        .collect()
}

fn spec() -> PlanSpec {
    PlanSpec {
        param_types: Vec::new(),
        root: PlanNode::Sort {
            input: Box::new(PlanNode::Scan {
                collection: COLL,
                projection: FIELDS.to_vec(),
                reverse: false,
                include_meta: false,
            }),
            keys: vec![SortKeySpec {
                expr: Expr::Column(0),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsLast,
            }],
            prefix_sorted_len: 0,
        },
    }
}

fn docs(rows: &Rows) -> Vec<Vec<u8>> {
    rows.iter()
        .map(|r| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&layout(), r, &mut raw).unwrap();
            raw
        })
        .collect()
}

fn entries(docs: &[Vec<u8>]) -> Vec<RowEntry<'_>> {
    docs.iter()
        .enumerate()
        .map(|(i, raw)| RowEntry {
            key: &[],
            value: raw,
            doc_id: None,
            deleted: false,
            version: i as u64 + 1,
        })
        .collect()
}

fn page<'a>(id: u64, entries: &'a [RowEntry<'a>]) -> Option<ResumeInput<'a>> {
    Some(ResumeInput::Page(RowPage {
        page_id: id,
        entries,
    }))
}

/// Which way the first run on the workspace stops early.
enum Stop {
    /// Recycled with the sort fed and not finished.
    Recycled,
    /// Ended by a host protocol error on a repeated page id.
    Error,
}

fn first_run_then_full_run(stop: Stop) {
    let ledger = Arc::new(CappedLedger::new(64 * 1024 * 1024));
    let eng = engine(&ledger);
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(&spec());
    let rows = data();
    let docs = docs(&rows);
    let all = entries(&docs);
    let params: [ParamValue<'static>; 0] = [];
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let base = ledger.used_bytes();

    {
        let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
        let mut sink = MemoryRowSink::default();
        assert!(matches!(
            run.resume(None, 64, &mut sink).unwrap(),
            Step::NeedPage(_)
        ));
        // The whole first page is sorted in; the run now waits for the next one.
        let step = run.resume(page(1, &all), 256, &mut sink).unwrap();
        assert!(matches!(step, Step::NeedPage(_)), "{step:?}");
        assert!(ledger.used_bytes() > base, "the sort holds rows");
        if matches!(stop, Stop::Error) {
            // A document that does not decode ends the run in an error.
            let bad = [RowEntry {
                key: &[],
                value: &[0xff, 0xff, 0xff],
                doc_id: None,
                deleted: false,
                version: 1,
            }];
            let r = run.resume(page(2, &bad), 256, &mut sink);
            assert!(r.is_err(), "{r:?}");
        }
        run.recycle_into(&mut ws);
    }
    assert_eq!(ledger.used_bytes(), base, "a recycled run holds no bytes");

    let mut run = prep.start_in_workspace(&mut ws, &params).unwrap();
    let mut sink = MemoryRowSink::default();
    let mut step = run.resume(None, 256, &mut sink).unwrap();
    let mut page_id = 0;
    loop {
        step = match step {
            Step::NeedPage(req) => {
                page_id = req.cursor + 1;
                let at = (req.cursor as usize * PAGE).min(all.len());
                let end = (at + PAGE).min(all.len());
                run.resume(page(page_id, &all[at..end]), 256, &mut sink)
                    .unwrap()
            }
            Step::Yield => {
                let at = ((page_id - 1) as usize * PAGE).min(all.len());
                let end = (at + PAGE).min(all.len());
                run.resume(page(page_id, &all[at..end]), 256, &mut sink)
                    .unwrap()
            }
            Step::Done => break,
            other => panic!("unexpected step: {other:?}"),
        };
    }
    run.recycle_into(&mut ws);
    assert_eq!(ledger.used_bytes(), base, "a finished run holds no bytes");

    let mut host = common::FixtureHost::default();
    host.col_schemas.insert(COLL, FIELDS.to_vec());
    host.collections.insert(COLL, rows);
    let expected = ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(&spec(), &params, None)
        .expect("reference eval");
    assert_eq!(sink.rows, expected);
}

#[test]
fn workspace_reused_after_recycle_with_a_sort_active() {
    first_run_then_full_run(Stop::Recycled);
}

#[test]
fn workspace_reused_after_a_run_that_ended_in_an_error() {
    first_run_then_full_run(Stop::Error);
}
