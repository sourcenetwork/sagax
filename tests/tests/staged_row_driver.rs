//! The staged row driver against the reference evaluator and against hosts that mangle bytes:
//! DFV1 and fixed-tuple layouts over several chunk caps and page sizes, one host fallback call per
//! mangled row, the meta columns, and views into a page that is overwritten after the driver asks
//! for the next one (contract P: nothing may keep a view past the page).

mod common;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use sagax::ExecutionKnobs;
use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataType, Engine, Expr, FallbackDecoder,
    FieldEncoding, FieldId, FieldSchema, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId,
    LayoutRegistry, LayoutSpec, MemoryCatalog, MemoryRowSink, NullOrder, ParamValue, PlanNode,
    ReferenceEvaluator, ResumeInput, RowEntry, RowPage, ScalarValue, SortDir, SortKeySpec,
    StandardDialect, Step,
};

const COLL: CollectionId = CollectionId(9);
/// Rows of the fixture: age, name, score.
type Row = Vec<ScalarValue>;

fn row(i: i64) -> Row {
    vec![
        ScalarValue::Int64(i % 5),
        ScalarValue::String(format!("n{i}")),
        ScalarValue::Int64(i * 3),
    ]
}

fn spec(dfv: bool) -> LayoutSpec {
    let f = |id: u32, ty: DataType, enc: FieldEncoding| LayoutField {
        field_id: FieldId(id),
        wire_tag: id,
        data_type: ty,
        encoding: enc,
    };
    let (int, string) = if dfv {
        (
            FieldEncoding::DefraCborScalar,
            FieldEncoding::DefraCborScalar,
        )
    } else {
        (
            FieldEncoding::FixedI64Le,
            FieldEncoding::LengthPrefixedString,
        )
    };
    LayoutSpec {
        id: LayoutId::CollectionValue(COLL),
        encoding: if dfv {
            LayoutEncoding::DefraDfv1(vec![
                "age".to_owned(),
                "name".to_owned(),
                "score".to_owned(),
            ])
        } else {
            LayoutEncoding::FixedTuple
        },
        fields: vec![
            f(1, DataType::Int64, int),
            f(2, DataType::String, string),
            f(3, DataType::Int64, int),
        ],
    }
}

fn schema(id: u32, name: &str, ty: DataType) -> FieldSchema {
    FieldSchema {
        id: FieldId(id),
        name: name.to_owned(),
        data_type: ty,
        nullable: true,
    }
}

/// Answers from a table keyed by the address of the row bytes, counting its calls.
struct TruthFallback {
    truth: HashMap<usize, Row>,
    calls: AtomicUsize,
}

impl FallbackDecoder for TruthFallback {
    fn decode_fallback(
        &self,
        _layout_id: LayoutId,
        entry: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> sagax::Result<Vec<ScalarValue>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let row = self
            .truth
            .get(&(entry.value.as_ptr() as usize))
            .ok_or_else(|| sagax::SagaxError::Layout("unknown row".to_owned()))?;
        Ok(wanted
            .iter()
            .map(|f| {
                row.get(f.0 as usize - 1)
                    .cloned()
                    .unwrap_or(ScalarValue::Null)
            })
            .collect())
    }
}

fn engine(dfv: bool, cap: usize, fallback: Option<Arc<TruthFallback>>) -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: COLL,
        name: "Docs".to_owned(),
        fields: vec![
            schema(1, "age", DataType::Int64),
            schema(2, "name", DataType::String),
            schema(3, "score", DataType::Int64),
        ],
    });
    let mut layouts = LayoutRegistry::new();
    layouts.register(spec(dfv));
    let mut b = Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(layouts))
        .knobs(ExecutionKnobs {
            chunk_cap: cap,
            ..ExecutionKnobs::default()
        })
        .cache(
            CacheConfig::memory()
                .max_memory(4 << 20)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        );
    if let Some(fb) = fallback {
        b = b.fallback_decoder(fb);
    }
    b.build().unwrap()
}

fn scan(include_meta: bool) -> PlanNode {
    PlanNode::Scan {
        collection: COLL,
        projection: vec![FieldId(1), FieldId(2), FieldId(3)],
        reverse: false,
        include_meta,
    }
}

/// Project[name, score, age] over Filter(age >= param) over the scan.
fn plan(sort: bool) -> PlanNode {
    let p = PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(scan(false)),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Ge,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        }),
        exprs: vec![Expr::Column(1), Expr::Column(2), Expr::Column(0)],
    };
    if !sort {
        return p;
    }
    PlanNode::Sort {
        input: Box::new(p),
        keys: vec![SortKeySpec {
            expr: Expr::Column(1),
            dir: SortDir::Desc,
            nulls: NullOrder::NullsLast,
        }],
        prefix_sorted_len: 0,
    }
}

fn reference(plan_root: &PlanNode, rows: Vec<Row>, include_meta: bool) -> Vec<Row> {
    let _ = include_meta;
    let mut host = common::FixtureHost::default();
    host.col_schemas
        .insert(COLL, vec![FieldId(1), FieldId(2), FieldId(3)]);
    host.collections.insert(COLL, rows);
    let spec = sagax::PlanSpec {
        param_types: vec![DataType::Int64, DataType::Int64],
        root: plan_root.clone(),
    };
    ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(&spec, &[ParamValue::Int64(3), ParamValue::Int64(130)], None)
        .expect("reference eval")
}

/// Runs the plan over `pages` of entries (one page at a time), returning the emitted rows.
fn run(
    engine: &Engine,
    plan_root: &PlanNode,
    pages: &[Vec<RowEntry<'_>>],
    yield_every: Option<usize>,
) -> Vec<Row> {
    let mut ws = engine.workspace();
    {
        let pb = ws
            .plan_builder(&[DataType::Int64, DataType::Int64])
            .unwrap();
        let _ = pb.finish_node(plan_root).unwrap();
    }
    let prepared = engine.prepare_workspace(&mut ws).unwrap();
    let params = [ParamValue::Int64(3), ParamValue::Int64(130)];
    let mut run = prepared.start_in_workspace(&mut ws, &params).unwrap();
    let mut sink = MemoryRowSink::default();
    sink.yield_every = yield_every;
    let mut fed = 0usize;
    let mut input: Option<RowPage<'_>> = None;
    loop {
        match run
            .resume(input.map(ResumeInput::Page), 1 << 20, &mut sink)
            .unwrap()
        {
            Step::NeedPage(_) => {
                let entries: &[RowEntry<'_>] = pages.get(fed).map_or(&[], Vec::as_slice);
                fed += 1;
                input = Some(RowPage {
                    page_id: fed as u64,
                    entries,
                });
            }
            Step::Yield => {}
            Step::Done => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    run.recycle_into(&mut ws);
    sink.rows
}

fn encode(dfv: bool, rows: &[Row]) -> Vec<Vec<u8>> {
    let layout = spec(dfv);
    rows.iter()
        .map(|r| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&layout, r, &mut raw).unwrap();
            raw
        })
        .collect()
}

fn paged<'a>(bytes: &'a [Vec<u8>], page: usize) -> Vec<Vec<RowEntry<'a>>> {
    bytes
        .chunks(page)
        .enumerate()
        .map(|(p, c)| {
            c.iter()
                .enumerate()
                .map(|(i, raw)| RowEntry {
                    key: &[],
                    value: raw,
                    doc_id: None,
                    deleted: false,
                    version: (p * page + i) as u64 + 1,
                })
                .collect()
        })
        .collect()
}

#[test]
fn differential_against_the_reference() {
    let rows: Vec<Row> = (0..100).map(row).collect();
    for dfv in [true, false] {
        let bytes = encode(dfv, &rows);
        for sort in [false, true] {
            let root = plan(sort);
            let expected = reference(&root, rows.clone(), false);
            for cap in [1usize, 2, 3, 7, 64, 1024] {
                let eng = engine(dfv, cap, None);
                for page in [1usize, 5, 33, 100] {
                    let got = run(&eng, &root, &paged(&bytes, page), None);
                    assert_eq!(got, expected, "dfv {dfv} sort {sort} cap {cap} page {page}");
                }
            }
        }
    }
}

#[test]
fn fallback_is_called_once_per_mangled_row() {
    let rows: Vec<Row> = (0..60).map(row).collect();
    let root = plan(false);
    let expected = reference(&root, rows.clone(), false);
    for mode in 0..2 {
        let mut bytes = encode(true, &rows);
        let mut mangled = 0usize;
        for (i, raw) in bytes.iter_mut().enumerate() {
            if i % 4 == 1 {
                if mode == 0 {
                    raw.pop();
                } else {
                    raw.push(0xFF);
                }
                mangled += 1;
            }
        }
        let truth = bytes
            .iter()
            .zip(&rows)
            .map(|(b, r)| (b.as_ptr() as usize, r.clone()))
            .collect();
        let fb = Arc::new(TruthFallback {
            truth,
            calls: AtomicUsize::new(0),
        });
        let eng = engine(true, 16, Some(fb.clone()));
        let got = run(&eng, &root, &paged(&bytes, 20), None);
        assert_eq!(got, expected, "mode {mode}");
        assert_eq!(fb.calls.load(Ordering::SeqCst), mangled, "mode {mode}");
    }
}

#[test]
fn a_row_wrong_in_two_columns_is_one_fallback_call() {
    // The score is encoded as a string, so both stages would miss on the same row.
    let mut wrong = spec(false);
    wrong.fields[2].data_type = DataType::String;
    wrong.fields[2].encoding = FieldEncoding::LengthPrefixedString;
    let rows: Vec<Row> = (0..30).map(row).collect();
    let mut bytes = encode(false, &rows);
    let mut mangled = 0;
    for (i, raw) in bytes.iter_mut().enumerate() {
        if i % 3 == 0 {
            let mut r = row(i as i64);
            r[2] = ScalarValue::String("x".to_owned());
            raw.clear();
            LayoutEncoder::encode_row(&wrong, &r, raw).unwrap();
            mangled += 1;
        }
    }
    let truth = bytes
        .iter()
        .zip(&rows)
        .map(|(b, r)| (b.as_ptr() as usize, r.clone()))
        .collect();
    let fb = Arc::new(TruthFallback {
        truth,
        calls: AtomicUsize::new(0),
    });
    let eng = engine(false, 8, Some(fb.clone()));
    let root = plan(false);
    let got = run(&eng, &root, &paged(&bytes, 10), None);
    assert_eq!(got, reference(&root, rows, false));
    assert_eq!(fb.calls.load(Ordering::SeqCst), mangled);
}

#[test]
fn meta_columns_follow_the_fields() {
    let rows: Vec<Row> = (0..40).map(row).collect();
    for dfv in [true, false] {
        let bytes = encode(dfv, &rows);
        let ids: Vec<Vec<u8>> = (0..40).map(|i| format!("doc{i}").into_bytes()).collect();
        let pages: Vec<Vec<RowEntry<'_>>> = bytes
            .chunks(8)
            .zip(ids.chunks(8))
            .enumerate()
            .map(|(p, (bs, is))| {
                bs.iter()
                    .zip(is)
                    .enumerate()
                    .map(|(i, (b, id))| RowEntry {
                        key: &[],
                        value: b,
                        doc_id: Some(id),
                        deleted: (p * 8 + i) % 10 == 0,
                        version: (p * 8 + i) as u64 + 100,
                    })
                    .collect()
            })
            .collect();
        // Filter on the age field and on the version, forward doc id, flag, version, name.
        let root = PlanNode::Project {
            input: Box::new(PlanNode::Filter {
                input: Box::new(scan(true)),
                predicates: vec![
                    Expr::Binary {
                        op: BinaryOp::Ge,
                        left: Box::new(Expr::Column(0)),
                        right: Box::new(Expr::Param(0)),
                    },
                    Expr::Binary {
                        op: BinaryOp::Lt,
                        left: Box::new(Expr::Column(5)),
                        right: Box::new(Expr::Param(1)),
                    },
                ],
            }),
            exprs: vec![
                Expr::Column(3),
                Expr::Column(4),
                Expr::Column(5),
                Expr::Column(1),
            ],
        };
        let expected: Vec<Row> = (0..40usize)
            .filter(|i| (*i as i64) % 5 >= 3 && (*i as u64) + 100 < 130)
            .map(|i| {
                vec![
                    ScalarValue::Bytes(format!("doc{i}").into_bytes()),
                    ScalarValue::Bool(i % 10 == 0),
                    ScalarValue::Int64(i as i64 + 100),
                    ScalarValue::String(format!("n{i}")),
                ]
            })
            .collect();
        for cap in [1usize, 7, 1024] {
            let eng = engine(dfv, cap, None);
            assert_eq!(
                run(&eng, &root, &pages, None),
                expected,
                "dfv {dfv} cap {cap}"
            );
        }
    }
}

/// Like `run`, but the page bytes live in one reused buffer that is overwritten with garbage and
/// then with the next page right after the driver asks for the next page.
fn run_poisoned(
    engine: &Engine,
    plan_root: &PlanNode,
    pages: &[Vec<Vec<u8>>],
    ids: bool,
    yield_every: Option<usize>,
) -> Vec<Row> {
    let mut ws = engine.workspace();
    {
        let pb = ws
            .plan_builder(&[DataType::Int64, DataType::Int64])
            .unwrap();
        let _ = pb.finish_node(plan_root).unwrap();
    }
    let prepared = engine.prepare_workspace(&mut ws).unwrap();
    let params = [ParamValue::Int64(3), ParamValue::Int64(130)];
    let mut run = prepared.start_in_workspace(&mut ws, &params).unwrap();
    let mut sink = MemoryRowSink::default();
    sink.yield_every = yield_every;
    let mut buf: Vec<Vec<u8>> = Vec::new();
    let mut id_buf: Vec<Vec<u8>> = Vec::new();
    let mut next = 0usize;
    let mut done = false;
    let mut first = true;
    while !done {
        // The previous page is gone here: nothing borrows `buf` outside this iteration.
        buf.iter_mut().for_each(|b| b.fill(0xA5));
        id_buf.iter_mut().for_each(|b| b.fill(0xA5));
        buf = pages.get(next).cloned().unwrap_or_default();
        id_buf = (0..buf.len())
            .map(|i| format!("doc{}", next * 1000 + i).into_bytes())
            .collect();
        let entries: Vec<RowEntry<'_>> = buf
            .iter()
            .zip(&id_buf)
            .enumerate()
            .map(|(i, (raw, id))| RowEntry {
                key: &[],
                value: raw,
                doc_id: ids.then_some(id.as_slice()),
                deleted: false,
                version: i as u64 + 1,
            })
            .collect();
        let page = RowPage {
            page_id: next as u64 + 1,
            entries: &entries,
        };
        next += 1;
        if first {
            first = false;
            assert!(matches!(
                run.resume(None, 1 << 20, &mut sink).unwrap(),
                Step::NeedPage(_)
            ));
        }
        loop {
            match run
                .resume(Some(ResumeInput::Page(page)), 1 << 20, &mut sink)
                .unwrap()
            {
                Step::NeedPage(_) => break,
                Step::Yield => {}
                Step::Done => {
                    done = true;
                    break;
                }
                other => panic!("unexpected {other:?}"),
            }
        }
    }
    run.recycle_into(&mut ws);
    sink.rows
}

#[test]
fn views_do_not_outlive_the_page() {
    let rows: Vec<Row> = (0..90).map(row).collect();
    let id_plan = PlanNode::Project {
        input: Box::new(scan(true)),
        exprs: vec![Expr::Column(3), Expr::Column(1)],
    };
    for dfv in [true, false] {
        let bytes = encode(dfv, &rows);
        let pages: Vec<Vec<Vec<u8>>> = bytes.chunks(10).map(<[Vec<u8>]>::to_vec).collect();
        let clean = paged(&bytes, 10);
        for (root, ids) in [
            (plan(false), false),
            (plan(true), false),
            (id_plan.clone(), true),
        ] {
            for yield_every in [None, Some(3)] {
                let eng = engine(dfv, 4, None);
                let got = run_poisoned(&eng, &root, &pages, ids, yield_every);
                if !ids {
                    assert_eq!(got, run(&eng, &root, &clean, yield_every), "dfv {dfv}");
                } else {
                    let want: Vec<Row> = (0..pages.len())
                        .flat_map(|p| {
                            pages[p].iter().enumerate().map(move |(i, _)| {
                                let n = p * 10 + i;
                                vec![
                                    ScalarValue::Bytes(format!("doc{}", p * 1000 + i).into_bytes()),
                                    ScalarValue::String(format!("n{n}")),
                                ]
                            })
                        })
                        .collect();
                    assert_eq!(got, want, "dfv {dfv} doc ids");
                }
            }
        }
    }
}
