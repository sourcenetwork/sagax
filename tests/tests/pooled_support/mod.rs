//! Fixtures of the pooled-chunk tests: collections of two columns, plan builders, and a host
//! that feeds row pages or decoded rows to a run and compares nothing itself.
#![allow(dead_code)]

use std::sync::Arc;

use sagax::ExecutionKnobs;
use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataType, Engine, Expr, FieldEncoding,
    FieldId, FieldSchema, JoinKind, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId,
    LayoutRegistry, LayoutSpec, MemoryCatalog, MemoryRowSink, NullOrder, ParamValue, PlanNode,
    PlanSpec, ReferenceEvaluator, ResumeInput, RowEntry, RowPage, RowSink, RunStats, ScalarValue,
    SortDir, SortKeySpec, StandardDialect, Step,
};

pub type Rows = Vec<Vec<ScalarValue>>;

pub const STRINGS: CollectionId = CollectionId(20);
pub const LISTS: CollectionId = CollectionId(21);
pub const RIGHT: CollectionId = CollectionId(22);
pub const PAIRS: CollectionId = CollectionId(23);
pub const RIGHT2: CollectionId = CollectionId(24);
pub const STR_LISTS: CollectionId = CollectionId(25);
pub const FIELDS: [FieldId; 2] = [FieldId(1), FieldId(2)];
pub const PAGE: usize = 250;

pub fn schema(id: CollectionId, name: &str, second: DataType) -> CollectionSchema {
    let field = |fid: u32, n: &str, data_type| FieldSchema {
        id: FieldId(fid),
        name: n.to_owned(),
        data_type,
        nullable: false,
    };
    CollectionSchema {
        id,
        name: name.to_owned(),
        fields: vec![field(1, "a", DataType::Int64), field(2, "b", second)],
    }
}

pub fn layout(id: CollectionId, second: DataType) -> LayoutSpec {
    let field = |fid: u32, data_type| LayoutField {
        field_id: FieldId(fid),
        wire_tag: fid,
        data_type,
        encoding: FieldEncoding::DefraCborScalar,
    };
    LayoutSpec {
        id: LayoutId::CollectionValue(id),
        encoding: LayoutEncoding::DefraDfv1(vec!["a".to_owned(), "b".to_owned()]),
        fields: vec![field(1, DataType::Int64), field(2, second)],
    }
}

pub fn engine() -> Engine {
    engine_with(ExecutionKnobs::default())
}

pub fn engine_with(knobs: ExecutionKnobs) -> Engine {
    engine_with_spill(knobs, None)
}

pub fn engine_with_spill(knobs: ExecutionKnobs, soft_spill_budget: Option<usize>) -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(schema(STRINGS, "strings", DataType::String));
    catalog.insert_collection(schema(
        LISTS,
        "lists",
        DataType::List(Box::new(DataType::Int64)),
    ));
    catalog.insert_collection(schema(RIGHT, "right", DataType::Int64));
    catalog.insert_collection(schema(PAIRS, "pairs", DataType::Int64));
    catalog.insert_collection(schema(RIGHT2, "right2", DataType::Int64));
    catalog.insert_collection(schema(
        STR_LISTS,
        "str_lists",
        DataType::List(Box::new(DataType::String)),
    ));
    let mut layouts = LayoutRegistry::new();
    layouts.register(layout(STRINGS, DataType::String));
    layouts.register(layout(PAIRS, DataType::Int64));
    let mut builder = Engine::builder()
        .catalog(Arc::new(catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::new(StandardDialect::new()) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::new(layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .knobs(knobs);
    if let Some(budget) = soft_spill_budget {
        builder = builder.soft_spill_budget(budget);
    }
    builder.build().unwrap()
}

pub fn int(v: i64) -> ScalarValue {
    ScalarValue::Int64(v)
}

pub fn scan(collection: CollectionId) -> PlanNode {
    PlanNode::Scan {
        collection,
        projection: FIELDS.to_vec(),
        reverse: false,
        include_meta: false,
    }
}

pub fn col(c: u16) -> Expr {
    Expr::Column(c)
}

pub fn bin(op: BinaryOp, l: Expr, r: Expr) -> Expr {
    Expr::Binary {
        op,
        left: Box::new(l),
        right: Box::new(r),
    }
}

/// `Filter(input; col(c) < Param(0))`.
pub fn below(input: PlanNode, c: u16) -> PlanNode {
    PlanNode::Filter {
        input: Box::new(input),
        predicates: vec![bin(BinaryOp::Lt, col(c), Expr::Param(0))],
    }
}

pub fn hash_join(left: PlanNode, right: PlanNode, lk: u16, rk: u16, kind: JoinKind) -> PlanNode {
    PlanNode::HashJoin {
        left: Box::new(left),
        right: Box::new(right),
        left_keys: vec![col(lk)],
        right_keys: vec![col(rk)],
        on_filter: None,
        kind,
    }
}

pub fn sort(input: PlanNode, keys: &[u16]) -> PlanNode {
    PlanNode::Sort {
        input: Box::new(input),
        keys: keys
            .iter()
            .map(|&c| SortKeySpec {
                expr: col(c),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsLast,
            })
            .collect(),
        prefix_sorted_len: 0,
    }
}

pub fn top_k(input: PlanNode, keys: &[u16]) -> PlanNode {
    PlanNode::TopK {
        input: Box::new(input),
        keys: keys
            .iter()
            .map(|&c| SortKeySpec {
                expr: col(c),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsLast,
            })
            .collect(),
        limit_param: 1,
        offset_param: 2,
    }
}

pub fn spec(root: PlanNode) -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Int64; 3],
        root,
    }
}

/// How one collection reaches the engine.
pub enum Feed<'a> {
    /// Encoded row pages of `PAGE` documents.
    Pages(Vec<Vec<u8>>),
    /// Decoded rows in pages of `PAGE`.
    Decoded(&'a Rows),
}

pub fn encode(collection: CollectionId, second: DataType, rows: &Rows) -> Vec<Vec<u8>> {
    let layout = layout(collection, second);
    rows.iter()
        .map(|r| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&layout, r, &mut raw).unwrap();
            raw
        })
        .collect()
}

pub fn run(spec: &PlanSpec, params: &[ParamValue<'_>], feeds: &[(CollectionId, Feed<'_>)]) -> Rows {
    run_with(spec, params, feeds, 256, false)
}

/// `run` with a work budget of `budget` rows per call and, when `poison` is set, a host that
/// overwrites the bytes of its page as soon as the run asks for the next one: a view the run
/// still held into the released page would read garbage.
pub fn run_with(
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
    feeds: &[(CollectionId, Feed<'_>)],
    budget: usize,
    poison: bool,
) -> Rows {
    run_on(&engine(), spec, params, feeds, budget, poison)
}

pub fn run_on(
    eng: &Engine,
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
    feeds: &[(CollectionId, Feed<'_>)],
    budget: usize,
    poison: bool,
) -> Rows {
    run_on_with_stats(eng, spec, params, feeds, budget, poison).0
}

pub fn run_on_with_stats(
    eng: &Engine,
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
    feeds: &[(CollectionId, Feed<'_>)],
    budget: usize,
    poison: bool,
) -> (Rows, RunStats) {
    let mut sink = MemoryRowSink::default();
    let stats = run_into(eng, spec, params, feeds, budget, poison, &mut sink);
    (sink.rows, stats)
}

/// `run_on_with_stats` delivering to `sink`.
pub fn run_into(
    eng: &Engine,
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
    feeds: &[(CollectionId, Feed<'_>)],
    budget: usize,
    poison: bool,
    sink: &mut dyn RowSink,
) -> RunStats {
    let mut ws = eng.workspace();
    let bytes = crate::common::encode_spec(spec);
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, params).unwrap();
    let mut step = run.resume(None, budget, sink).unwrap();
    // The page the host holds: passed again on every call until the next request.
    let mut held: Vec<Vec<u8>> = Vec::new();
    let mut entries: Vec<RowEntry<'_>> = Vec::new();
    let mut page_id: Option<u64> = None;
    loop {
        step = match step {
            Step::NeedPage(req) => {
                let cid = req.collection.expect("collection scan");
                let feed = &feeds.iter().find(|(c, _)| *c == cid).expect("feed").1;
                let at = req.cursor as usize * PAGE;
                page_id = None;
                entries = Vec::new();
                if poison {
                    held.iter_mut().for_each(|raw| raw.fill(0xA5));
                }
                match feed {
                    Feed::Pages(docs) => {
                        let end = (at + PAGE).min(docs.len());
                        held = docs[at.min(end)..end].to_vec();
                        entries = held
                            .iter()
                            .enumerate()
                            .map(|(i, raw)| RowEntry {
                                key: &[],
                                value: raw.as_slice(),
                                doc_id: None,
                                deleted: false,
                                version: (at + i) as u64 + 1,
                            })
                            .collect();
                        page_id = Some(req.cursor + 1);
                        let page = RowPage {
                            page_id: req.cursor + 1,
                            entries: &entries,
                        };
                        run.resume(Some(ResumeInput::Page(page)), budget, sink)
                    }
                    Feed::Decoded(rows) => {
                        let end = (at + PAGE).min(rows.len());
                        let input = ResumeInput::DecodedRows {
                            rows: rows[at.min(end)..end].to_vec(),
                            eof: end == rows.len(),
                        };
                        run.resume(Some(input), budget, sink)
                    }
                }
                .unwrap()
            }
            Step::Yield => run
                .resume(
                    page_id.map(|page_id| {
                        ResumeInput::Page(RowPage {
                            page_id,
                            entries: &entries,
                        })
                    }),
                    budget,
                    sink,
                )
                .unwrap(),
            Step::Done => return run.stats().clone(),
            other => panic!("unexpected step: {other:?}"),
        };
    }
}

pub fn reference(
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
    data: &[(CollectionId, &Rows)],
) -> Rows {
    let mut host = crate::common::FixtureHost::default();
    for (cid, rows) in data {
        host.col_schemas.insert(*cid, FIELDS.to_vec());
        host.collections.insert(*cid, (*rows).clone());
    }
    ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(spec, params, None)
        .expect("reference eval")
}

pub fn params(below: i64) -> [ParamValue<'static>; 3] {
    [
        ParamValue::Int64(below),
        ParamValue::Int64(15),
        ParamValue::Int64(3),
    ]
}

/// Keys that are a permutation of `0..n`, so a low threshold keeps rows from every page.
pub fn spread(i: usize, n: usize) -> i64 {
    ((i * 7919) % n) as i64
}

pub fn string_rows(n: usize) -> Rows {
    (0..n)
        .map(|i| {
            let k = spread(i, n);
            vec![
                int(k),
                ScalarValue::String(format!("long-string-value-{k:06}")),
            ]
        })
        .collect()
}
