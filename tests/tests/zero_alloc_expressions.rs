//! Dedicated integration binary asserting that a warm Filter and a Project with computed
//! columns allocate the same number of times for 4 pages as for 32 pages, so evaluating
//! expressions allocates nothing per chunk or per row, and that the emitted values equal the
//! reference evaluator's. Covers DFV row pages and a lent `ColumnBatch`.
mod common;

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;
use std::sync::{Arc, Mutex};

use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, ColumnBatch, ColumnBufferRef, DataChunk,
    DataType, Engine, Expr, FieldEncoding, FieldId, FieldSchema, LayoutEncoder, LayoutEncoding,
    LayoutField, LayoutId, LayoutRegistry, LayoutSpec, ListPredKind, MemoryCatalog, MemoryRowSink,
    ParamValue, PlanNode, PlanSpec, ReferenceEvaluator, ResumeInput, RowEntry, RowPage, RowSink,
    ScalarValue, SinkStatus, StandardDialect, Step,
};

struct CountingAlloc;

thread_local! {
    /// Set on the thread that measures. The test harness allocates on its own thread while a
    /// test runs, so a process-wide switch would count that as the measured code's.
    static COUNTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
static ALLOC_OPS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.try_with(std::cell::Cell::get).unwrap_or(false) {
            ALLOC_OPS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// The counters are process-wide, so the counting tests run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const PAGE_DOCS: usize = 256;
const DOCS: CollectionId = CollectionId(9);
const FIELDS: [FieldId; 3] = [FieldId(1), FieldId(2), FieldId(3)];

#[derive(Default)]
struct ChunkSink {
    rows: u64,
}

impl RowSink for ChunkSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        let n = chunk.selection.len();
        self.rows += n as u64;
        Ok(Some(n))
    }

    fn emit_row(&mut self, _row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows += 1;
        Ok(SinkStatus::Ok)
    }
}

/// Short names stay inline in a view; long ones live in the page.
fn name(i: usize) -> String {
    if i.is_multiple_of(2) {
        format!("doc-{i:03}")
    } else {
        format!("document-number-{i:04}")
    }
}

fn doc(i: usize) -> Vec<ScalarValue> {
    vec![
        ScalarValue::Int64(i as i64 % 4),
        ScalarValue::Int64(i as i64),
        ScalarValue::String(name(i)),
    ]
}

fn schema(id: u32, tag: u32, name: &str, ty: DataType) -> (FieldSchema, LayoutField) {
    (
        FieldSchema {
            id: FieldId(id),
            name: name.to_owned(),
            data_type: ty.clone(),
            nullable: true,
        },
        LayoutField {
            field_id: FieldId(id),
            wire_tag: tag,
            data_type: ty,
            encoding: FieldEncoding::DefraCborScalar,
        },
    )
}

fn col(c: u16) -> Expr {
    Expr::Column(c)
}

fn bin(op: BinaryOp, l: Expr, r: Expr) -> Expr {
    Expr::Binary {
        op,
        left: Box::new(l),
        right: Box::new(r),
    }
}

/// Filter `age >= $0 AND name >= $1`, then forward `name` and compute `score + age` and
/// `score * $2`.
fn plan() -> PlanNode {
    PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: DOCS,
                projection: FIELDS.to_vec(),
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![
                bin(BinaryOp::Ge, col(0), Expr::Param(0)),
                bin(BinaryOp::Ge, col(2), Expr::Param(1)),
                bin(
                    BinaryOp::Ge,
                    bin(BinaryOp::Add, col(1), col(0)),
                    Expr::Param(0),
                ),
            ],
        }),
        exprs: vec![
            col(2),
            bin(BinaryOp::Add, col(1), col(0)),
            bin(BinaryOp::Mul, col(1), Expr::Param(2)),
        ],
    }
}

fn param_types() -> Vec<DataType> {
    vec![DataType::Int64, DataType::String, DataType::Int64]
}

fn engine(layout: &LayoutSpec, fields: Vec<FieldSchema>) -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: DOCS,
        name: "Docs".to_owned(),
        fields,
    });
    let mut layouts = LayoutRegistry::new();
    layouts.register(layout.clone());
    Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .layouts(Arc::new(layouts))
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

fn reference(pages: usize, params: &[ParamValue<'_>]) -> Vec<Vec<ScalarValue>> {
    let mut host = common::FixtureHost::default();
    host.col_schemas.insert(DOCS, FIELDS.to_vec());
    host.collections.insert(
        DOCS,
        (0..pages * PAGE_DOCS).map(|i| doc(i % PAGE_DOCS)).collect(),
    );
    let spec = PlanSpec {
        param_types: param_types(),
        root: plan(),
    };
    ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(&spec, params, None)
        .unwrap()
}

#[test]
fn warm_filter_and_computed_project_allocation_count_does_not_grow_with_pages() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (age_schema, age_layout) = schema(1, 1, "age", DataType::Int64);
    let (score_schema, score_layout) = schema(2, 2, "score", DataType::Int64);
    let (name_schema, name_layout) = schema(3, 3, "name", DataType::String);
    let layout = LayoutSpec {
        id: LayoutId::CollectionValue(DOCS),
        encoding: LayoutEncoding::DefraDfv1(vec![
            "age".to_owned(),
            "score".to_owned(),
            "name".to_owned(),
        ]),
        fields: vec![age_layout, score_layout, name_layout],
    };
    let engine = engine(&layout, vec![age_schema, score_schema, name_schema]);

    let encoded: Vec<Vec<u8>> = (0..PAGE_DOCS)
        .map(|i| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&layout, &doc(i), &mut raw).unwrap();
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

    let max = 32 * PAGE_DOCS;
    let ages: Vec<i64> = (0..max).map(|i| (i % PAGE_DOCS) as i64 % 4).collect();
    let scores: Vec<i64> = (0..max).map(|i| (i % PAGE_DOCS) as i64).collect();
    let mut offsets = vec![0i32];
    let mut bytes = Vec::new();
    for i in 0..max {
        bytes.extend_from_slice(name(i % PAGE_DOCS).as_bytes());
        offsets.push(bytes.len() as i32);
    }
    let cols = [
        (
            FIELDS[0],
            ColumnBufferRef::Int64 {
                values: &ages,
                validity: &[],
            },
        ),
        (
            FIELDS[1],
            ColumnBufferRef::Int64 {
                values: &scores,
                validity: &[],
            },
        ),
        (
            FIELDS[2],
            ColumnBufferRef::Utf8 {
                offsets: &offsets,
                data: &bytes,
                validity: &[],
            },
        ),
    ];

    let plan_root = plan();
    let mut ws = engine.workspace();
    {
        let pb = ws.plan_builder(&param_types()).unwrap();
        let _ = pb.finish_node(&plan_root).unwrap();
    }
    let _ = engine.prepare_workspace(&mut ws).unwrap();
    while engine.run_job() {}

    let params = [
        ParamValue::Int64(2),
        ParamValue::String("doc-100"),
        ParamValue::Int64(3),
    ];
    let mut chunk_sink = ChunkSink::default();
    let mut mem_sink = MemoryRowSink::default();
    let mut run_pages =
        |pages: usize, count: bool, lent: bool, collect: bool| -> (u64, Vec<Vec<ScalarValue>>) {
            let pb = ws.plan_builder(&param_types()).unwrap();
            let _ = pb.finish_node(&plan_root).unwrap();
            let prepared = engine.prepare_workspace(&mut ws).unwrap();
            let mut run = prepared.start_in_workspace(&mut ws, &params).unwrap();
            let sink: &mut dyn RowSink = if collect {
                &mut mem_sink
            } else {
                &mut chunk_sink
            };
            ALLOC_OPS.store(0, Ordering::SeqCst);
            COUNTING.with(|c| c.set(count));
            let mut fed = 0usize;
            let mut batch: Option<ColumnBatch<'_>> = None;
            let mut page: Option<RowPage<'_>> = None;
            loop {
                let input = batch
                    .map(ResumeInput::Batch)
                    .or_else(|| page.map(ResumeInput::Page));
                match run.resume(input, 1 << 20, &mut *sink).unwrap() {
                    Step::NeedPage(_) if lent => {
                        let len = if fed == 0 { pages * PAGE_DOCS } else { 0 };
                        fed += 1;
                        batch = Some(ColumnBatch {
                            columns: &cols,
                            len,
                        });
                    }
                    Step::NeedPage(_) => {
                        let entries: &[RowEntry<'_>] = if fed < pages { &entries } else { &[] };
                        fed += 1;
                        page = Some(RowPage {
                            page_id: fed as u64,
                            entries,
                        });
                    }
                    Step::Yield => {}
                    Step::Done => break,
                    other => panic!("unexpected {other:?}"),
                }
            }
            COUNTING.with(|c| c.set(false));
            run.recycle_into(&mut ws);
            let ops = ALLOC_OPS.load(Ordering::SeqCst);
            (ops, core::mem::take(&mut mem_sink.rows))
        };

    // Values first: both inputs equal the reference evaluator, in order.
    for lent in [false, true] {
        for pages in [3, 32] {
            let (_, got) = run_pages(pages, false, lent, true);
            assert!(!got.is_empty());
            assert_eq!(
                got,
                reference(pages, &params),
                "lent = {lent}, pages = {pages}: rows differ from the reference evaluator"
            );
        }
    }

    for lent in [false, true] {
        // Warm-up runs size every pooled buffer for the largest input.
        for _ in 0..3 {
            run_pages(32, false, lent, false);
        }
        let (few, _) = run_pages(4, true, lent, false);
        let (many, _) = run_pages(32, true, lent, false);
        eprintln!("lent = {lent}: allocation ops 4 pages = {few}, 32 pages = {many}");
        assert_eq!(few, 0, "lent = {lent}: a warm run must not allocate");
        assert_eq!(
            few, many,
            "lent = {lent}: allocations must not grow with pages"
        );
    }
}

fn in_like_plan() -> PlanNode {
    let in_list = || Expr::InList {
        expr: Box::new(col(2)),
        list_param: 0,
    };
    PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: DOCS,
                projection: FIELDS.to_vec(),
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![
                in_list(),
                Expr::Like {
                    expr: Box::new(col(2)),
                    pattern_param: 1,
                    case_insensitive: false,
                },
            ],
        }),
        exprs: vec![col(2), in_list()],
    }
}

fn in_like_param_types() -> Vec<DataType> {
    vec![DataType::List(Box::new(DataType::String)), DataType::String]
}

fn in_like_reference(pages: usize, params: &[ParamValue<'_>]) -> Vec<Vec<ScalarValue>> {
    let mut host = common::FixtureHost::default();
    host.col_schemas.insert(DOCS, FIELDS.to_vec());
    host.collections.insert(
        DOCS,
        (0..pages * PAGE_DOCS).map(|i| doc(i % PAGE_DOCS)).collect(),
    );
    let spec = PlanSpec {
        param_types: in_like_param_types(),
        root: in_like_plan(),
    };
    ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(&spec, params, None)
        .unwrap()
}

/// A Filter with IN over a String list and LIKE with an argument pattern, then a Project that
/// uses IN again: no allocation per chunk or row, each table built once per run.
#[test]
fn warm_in_and_like_allocation_count_does_not_grow_with_pages() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (age_schema, age_layout) = schema(1, 1, "age", DataType::Int64);
    let (score_schema, score_layout) = schema(2, 2, "score", DataType::Int64);
    let (name_schema, name_layout) = schema(3, 3, "name", DataType::String);
    let layout = LayoutSpec {
        id: LayoutId::CollectionValue(DOCS),
        encoding: LayoutEncoding::DefraDfv1(vec![
            "age".to_owned(),
            "score".to_owned(),
            "name".to_owned(),
        ]),
        fields: vec![age_layout, score_layout, name_layout],
    };
    let engine = engine(&layout, vec![age_schema, score_schema, name_schema]);

    let encoded: Vec<Vec<u8>> = (0..PAGE_DOCS)
        .map(|i| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&layout, &doc(i), &mut raw).unwrap();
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

    let mut list: Vec<ScalarValue> = (0..PAGE_DOCS)
        .filter(|i| i % 3 != 1)
        .map(|i| ScalarValue::String(name(i)))
        .collect();
    list.push(ScalarValue::Null);
    list.push(ScalarValue::String("zzz".to_owned()));
    let params = [ParamValue::List(&list), ParamValue::String("%1%")];

    let plan_root = in_like_plan();
    let types = in_like_param_types();
    let mut ws = engine.workspace();
    {
        let pb = ws.plan_builder(&types).unwrap();
        let _ = pb.finish_node(&plan_root).unwrap();
    }
    let _ = engine.prepare_workspace(&mut ws).unwrap();
    while engine.run_job() {}

    let mut chunk_sink = ChunkSink::default();
    let mut mem_sink = MemoryRowSink::default();
    let mut run_pages =
        |pages: usize, count: bool, collect: bool| -> (u64, u64, Vec<Vec<ScalarValue>>) {
            let pb = ws.plan_builder(&types).unwrap();
            let _ = pb.finish_node(&plan_root).unwrap();
            let prepared = engine.prepare_workspace(&mut ws).unwrap();
            let mut run = prepared.start_in_workspace(&mut ws, &params).unwrap();
            let sink: &mut dyn RowSink = if collect {
                &mut mem_sink
            } else {
                &mut chunk_sink
            };
            ALLOC_OPS.store(0, Ordering::SeqCst);
            COUNTING.with(|c| c.set(count));
            let mut fed = 0usize;
            let mut page: Option<RowPage<'_>> = None;
            loop {
                match run
                    .resume(page.map(ResumeInput::Page), 1 << 20, &mut *sink)
                    .unwrap()
                {
                    Step::NeedPage(_) => {
                        let entries: &[RowEntry<'_>] = if fed < pages { &entries } else { &[] };
                        fed += 1;
                        page = Some(RowPage {
                            page_id: fed as u64,
                            entries,
                        });
                    }
                    Step::Yield => {}
                    Step::Done => break,
                    other => panic!("unexpected {other:?}"),
                }
            }
            COUNTING.with(|c| c.set(false));
            let builds = run.param_table_builds();
            run.recycle_into(&mut ws);
            let ops = ALLOC_OPS.load(Ordering::SeqCst);
            (ops, builds, core::mem::take(&mut mem_sink.rows))
        };

    for pages in [3, 32] {
        let (_, builds, got) = run_pages(pages, false, true);
        assert!(!got.is_empty());
        assert_eq!(got, in_like_reference(pages, &params), "pages = {pages}");
        assert_eq!(builds, 2, "one IN table and one LIKE table per run");
    }

    for _ in 0..3 {
        run_pages(32, false, false);
    }
    let (few, few_builds, _) = run_pages(4, true, false);
    let (many, many_builds, _) = run_pages(32, true, false);
    eprintln!("IN and LIKE: allocation ops 4 pages = {few}, 32 pages = {many}");
    assert_eq!((few_builds, many_builds), (2, 2));
    assert_eq!(few, many, "allocations must not grow with pages");
    assert_eq!(few, 0, "a warm run must not allocate");
}

fn nested_param_types() -> Vec<DataType> {
    vec![DataType::Int64, DataType::List(Box::new(DataType::Int64))]
}

/// `CASE` with two arms over Int64 or Bool values, an AND and an OR whose right side can fail
/// (a remainder by the column), and list predicates over a list argument.
fn nested_plan() -> PlanNode {
    let p0 = || Expr::Param(0);
    let case_int = Expr::Case {
        when_then: vec![
            (
                bin(BinaryOp::Eq, col(0), p0()),
                bin(BinaryOp::Add, col(1), p0()),
            ),
            (
                bin(BinaryOp::Gt, col(0), p0()),
                bin(BinaryOp::Mul, col(1), p0()),
            ),
        ],
        else_expr: Box::new(bin(BinaryOp::Sub, col(1), col(0))),
    };
    let case_bool = Expr::Case {
        when_then: vec![
            (
                bin(BinaryOp::Eq, col(0), p0()),
                bin(BinaryOp::Ge, col(1), p0()),
            ),
            (
                bin(BinaryOp::Gt, col(0), p0()),
                bin(BinaryOp::Ge, col(1), col(0)),
            ),
        ],
        else_expr: Box::new(Expr::Null(DataType::Bool)),
    };
    let rem_ge = || bin(BinaryOp::Ge, bin(BinaryOp::Rem, col(1), col(0)), p0());
    let and = bin(BinaryOp::And, bin(BinaryOp::Ge, col(0), p0()), rem_ge());
    let or = bin(BinaryOp::Or, bin(BinaryOp::Lt, col(0), p0()), rem_ge());
    let list_pred = |kind| Expr::ListPred {
        kind,
        list_expr: Box::new(Expr::Param(1)),
        item_pred: Box::new(bin(BinaryOp::Ge, col(0), p0())),
    };
    PlanNode::Project {
        input: Box::new(PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: DOCS,
                projection: FIELDS.to_vec(),
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![
                case_bool,
                and.clone(),
                or.clone(),
                list_pred(ListPredKind::Any),
            ],
        }),
        exprs: vec![
            col(2),
            case_int,
            and,
            or,
            list_pred(ListPredKind::All),
            list_pred(ListPredKind::None),
        ],
    }
}

fn nested_reference(
    pages: usize,
    root: &PlanNode,
    types: &[DataType],
    params: &[ParamValue<'_>],
) -> Vec<Vec<ScalarValue>> {
    let mut host = common::FixtureHost::default();
    host.col_schemas.insert(DOCS, FIELDS.to_vec());
    host.collections.insert(
        DOCS,
        (0..pages * PAGE_DOCS).map(|i| doc(i % PAGE_DOCS)).collect(),
    );
    let spec = PlanSpec {
        param_types: types.to_vec(),
        root: root.clone(),
    };
    ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(&spec, params, None)
        .unwrap()
}

/// A Filter and a Project with `CASE`, a failing-right AND and OR, and list predicates: no
/// allocation per chunk or row, and the rows equal the reference evaluator's.
#[test]
fn warm_nested_expressions_allocation_count_does_not_grow_with_pages() {
    let list = [
        ScalarValue::Int64(1),
        ScalarValue::Null,
        ScalarValue::Int64(3),
    ];
    check_nested(
        nested_plan(),
        nested_param_types(),
        &[ParamValue::Int64(2), ParamValue::List(&list)],
    );
}

/// Two list predicates over different element types in one expression keep their own scratch.
#[test]
fn warm_list_predicates_of_two_element_types_do_not_allocate() {
    let ints = [ScalarValue::Int64(1), ScalarValue::Int64(3)];
    let strs = [
        ScalarValue::String("a".to_owned()),
        ScalarValue::String("bbbbbbbbbbbbbbbbbbbbbbbb".to_owned()),
    ];
    let any_int = Expr::ListPred {
        kind: ListPredKind::Any,
        list_expr: Box::new(Expr::Param(1)),
        item_pred: Box::new(bin(BinaryOp::Ge, col(0), Expr::Param(0))),
    };
    let any_str = Expr::ListPred {
        kind: ListPredKind::Any,
        list_expr: Box::new(Expr::Param(2)),
        item_pred: Box::new(bin(BinaryOp::Eq, col(0), Expr::Param(3))),
    };
    check_nested(
        PlanNode::Project {
            input: Box::new(PlanNode::Scan {
                collection: DOCS,
                projection: FIELDS.to_vec(),
                reverse: false,
                include_meta: false,
            }),
            exprs: vec![col(2), bin(BinaryOp::Or, any_int, any_str)],
        },
        vec![
            DataType::Int64,
            DataType::List(Box::new(DataType::Int64)),
            DataType::List(Box::new(DataType::String)),
            DataType::String,
        ],
        &[
            ParamValue::Int64(9),
            ParamValue::List(&ints),
            ParamValue::List(&strs),
            ParamValue::String("zz"),
        ],
    );
}

/// A `CASE` that returns strings copies each row without building an owned value.
#[test]
fn warm_case_returning_strings_does_not_allocate() {
    let case_str = Expr::Case {
        when_then: vec![(bin(BinaryOp::Eq, col(0), Expr::Param(0)), col(2))],
        else_expr: Box::new(col(2)),
    };
    check_nested(
        PlanNode::Project {
            input: Box::new(PlanNode::Scan {
                collection: DOCS,
                projection: FIELDS.to_vec(),
                reverse: false,
                include_meta: false,
            }),
            exprs: vec![col(1), case_str],
        },
        vec![DataType::Int64],
        &[ParamValue::Int64(2)],
    );
}

/// Int64 Div and Rem filters among plain numeric parts, and a Div in the Project, run through
/// the primitives: the divisor `age + 1` is never zero, and a warm run allocates nothing.
#[test]
fn warm_div_rem_filter_and_three_numeric_parts_do_not_allocate() {
    let divisor = || bin(BinaryOp::Add, col(0), Expr::Param(3));
    check_nested(
        PlanNode::Project {
            input: Box::new(PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: DOCS,
                    projection: FIELDS.to_vec(),
                    reverse: false,
                    include_meta: false,
                }),
                predicates: vec![
                    bin(BinaryOp::Ge, col(0), Expr::Param(0)),
                    bin(
                        BinaryOp::Ge,
                        bin(BinaryOp::Div, col(1), divisor()),
                        Expr::Param(1),
                    ),
                    bin(
                        BinaryOp::Lt,
                        bin(BinaryOp::Rem, col(1), divisor()),
                        Expr::Param(2),
                    ),
                ],
            }),
            exprs: vec![col(1), bin(BinaryOp::Div, col(1), divisor())],
        },
        vec![DataType::Int64; 4],
        &[
            ParamValue::Int64(1),
            ParamValue::Int64(2),
            ParamValue::Int64(3),
            ParamValue::Int64(1),
        ],
    );
}

fn check_nested(plan_root: PlanNode, types: Vec<DataType>, params: &[ParamValue<'_>]) {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (age_schema, age_layout) = schema(1, 1, "age", DataType::Int64);
    let (score_schema, score_layout) = schema(2, 2, "score", DataType::Int64);
    let (name_schema, name_layout) = schema(3, 3, "name", DataType::String);
    let layout = LayoutSpec {
        id: LayoutId::CollectionValue(DOCS),
        encoding: LayoutEncoding::DefraDfv1(vec![
            "age".to_owned(),
            "score".to_owned(),
            "name".to_owned(),
        ]),
        fields: vec![age_layout, score_layout, name_layout],
    };
    let engine = engine(&layout, vec![age_schema, score_schema, name_schema]);

    let encoded: Vec<Vec<u8>> = (0..PAGE_DOCS)
        .map(|i| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&layout, &doc(i), &mut raw).unwrap();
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

    let max = 32 * PAGE_DOCS;
    let ages: Vec<i64> = (0..max).map(|i| (i % PAGE_DOCS) as i64 % 4).collect();
    let scores: Vec<i64> = (0..max).map(|i| (i % PAGE_DOCS) as i64).collect();
    let mut offsets = vec![0i32];
    let mut bytes = Vec::new();
    for i in 0..max {
        bytes.extend_from_slice(name(i % PAGE_DOCS).as_bytes());
        offsets.push(bytes.len() as i32);
    }
    let cols = [
        (
            FIELDS[0],
            ColumnBufferRef::Int64 {
                values: &ages,
                validity: &[],
            },
        ),
        (
            FIELDS[1],
            ColumnBufferRef::Int64 {
                values: &scores,
                validity: &[],
            },
        ),
        (
            FIELDS[2],
            ColumnBufferRef::Utf8 {
                offsets: &offsets,
                data: &bytes,
                validity: &[],
            },
        ),
    ];

    let mut ws = engine.workspace();
    {
        let pb = ws.plan_builder(&types).unwrap();
        let _ = pb.finish_node(&plan_root).unwrap();
    }
    let _ = engine.prepare_workspace(&mut ws).unwrap();
    while engine.run_job() {}

    let mut chunk_sink = ChunkSink::default();
    let mut mem_sink = MemoryRowSink::default();
    let mut run_pages =
        |pages: usize, count: bool, lent: bool, collect: bool| -> (u64, Vec<Vec<ScalarValue>>) {
            let pb = ws.plan_builder(&types).unwrap();
            let _ = pb.finish_node(&plan_root).unwrap();
            let prepared = engine.prepare_workspace(&mut ws).unwrap();
            let mut run = prepared.start_in_workspace(&mut ws, params).unwrap();
            let sink: &mut dyn RowSink = if collect {
                &mut mem_sink
            } else {
                &mut chunk_sink
            };
            ALLOC_OPS.store(0, Ordering::SeqCst);
            COUNTING.with(|c| c.set(count));
            let mut fed = 0usize;
            let mut batch: Option<ColumnBatch<'_>> = None;
            let mut page: Option<RowPage<'_>> = None;
            loop {
                let input = batch
                    .map(ResumeInput::Batch)
                    .or_else(|| page.map(ResumeInput::Page));
                match run.resume(input, 1 << 20, &mut *sink).unwrap() {
                    Step::NeedPage(_) if lent => {
                        let len = if fed == 0 { pages * PAGE_DOCS } else { 0 };
                        fed += 1;
                        batch = Some(ColumnBatch {
                            columns: &cols,
                            len,
                        });
                    }
                    Step::NeedPage(_) => {
                        let entries: &[RowEntry<'_>] = if fed < pages { &entries } else { &[] };
                        fed += 1;
                        page = Some(RowPage {
                            page_id: fed as u64,
                            entries,
                        });
                    }
                    Step::Yield => {}
                    Step::Done => break,
                    other => panic!("unexpected {other:?}"),
                }
            }
            COUNTING.with(|c| c.set(false));
            run.recycle_into(&mut ws);
            let ops = ALLOC_OPS.load(Ordering::SeqCst);
            (ops, core::mem::take(&mut mem_sink.rows))
        };

    for lent in [false, true] {
        for pages in [3, 32] {
            let (_, got) = run_pages(pages, false, lent, true);
            assert!(!got.is_empty());
            assert_eq!(
                got,
                nested_reference(pages, &plan_root, &types, params),
                "lent = {lent}, pages = {pages}: rows differ from the reference evaluator"
            );
        }
    }

    for lent in [false, true] {
        for _ in 0..3 {
            run_pages(32, false, lent, false);
        }
        let (few, _) = run_pages(4, true, lent, false);
        let (many, _) = run_pages(32, true, lent, false);
        eprintln!("nested, lent = {lent}: allocation ops 4 pages = {few}, 32 pages = {many}");
        assert_eq!(
            few, many,
            "lent = {lent}: allocations must not grow with pages"
        );
        assert_eq!(few, 0, "lent = {lent}: a warm run must not allocate");
    }
}
